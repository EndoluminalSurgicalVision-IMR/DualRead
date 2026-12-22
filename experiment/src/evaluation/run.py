"""Zero-touch evaluation runner.

Greedy inference over a frozen manifest, then parse + grade every completion with
the SHARED parser and correct_v2, writing one prediction record per QA with the
the frozen prediction schema. The CLI uses the frozen-SDPA HF Qwen3-VL engine; generation is
behind an ``Engine`` protocol so the parse/grade/write path remains fully usable
offline with CPU fake engines and saved-completion tests.

    OMP_NUM_THREADS=1 python -m src.evaluation.run \\
        --checkpoint /path/to/merged_selected_hf \\
        --manifest manifests/slake_test.jsonl \\
        --repo-root /path/to/dualread-repro \\
        --decoder greedy \\
        --output raw_predictions/RUN_ID__slake_test.parquet

Evaluation discipline: decode greedy (temp 0); do NOT retry invalid
outputs; do NOT change parser/grader/family map/prompt based on results.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeAlias

from ..data.parser import parse_output, parse_vl_native
from ..data.correct_v2 import canonicalize, correct_v2
from ..data.schema import ManifestRecord, read_manifest


RecordLike: TypeAlias = ManifestRecord | Mapping[str, Any]


class EvaluationIntegrityError(RuntimeError):
    """Fail-closed error for malformed or misaligned evaluation inputs/outputs."""


def record_get(record: RecordLike, key: str) -> Any:
    """Read one manifest field from either a ``ManifestRecord`` or raw mapping.

    Production manifests are materialised as ``ManifestRecord`` objects, while a
    few inference utilities and tests use their JSON-dict representation.  Keep the
    adaptation in one place so the engine and scorer cannot silently disagree.
    """
    if isinstance(record, ManifestRecord):
        return getattr(record, key)
    if isinstance(record, Mapping):
        if key not in record:
            raise EvaluationIntegrityError(f"record is missing required field {key!r}")
        return record[key]
    raise EvaluationIntegrityError(
        f"unsupported record type {type(record).__name__}; expected ManifestRecord or mapping")


@dataclass(frozen=True)
class GeneratedCompletion:
    """One generated completion explicitly bound to its durable QA id."""

    qa_id: str
    completion: str


class Engine(Protocol):
    def generate(self, records: Sequence[RecordLike], *, greedy: bool = True
                 ) -> Sequence[GeneratedCompletion]:
        """Return exactly one QA-id-keyed completion per manifest record."""
        ...


def _manifest_qa_ids(records: Sequence[RecordLike]) -> list[str]:
    """Validate and return the ordered, unique durable ids of a manifest."""
    ids: list[str] = []
    for i, rec in enumerate(records):
        qa_id = record_get(rec, "qa_id")
        if not isinstance(qa_id, str) or not qa_id.strip():
            raise EvaluationIntegrityError(
                f"manifest row {i} has invalid qa_id={qa_id!r}; expected non-empty string")
        ids.append(qa_id)
    if not ids:
        raise EvaluationIntegrityError("empty evaluation manifest")
    dup = sorted(k for k, n in Counter(ids).items() if n > 1)
    if dup:
        raise EvaluationIntegrityError(f"duplicate manifest qa_id(s): {dup[:10]}")
    return ids


def align_completions(records: Sequence[RecordLike], completions: Iterable[GeneratedCompletion]
                      ) -> list[GeneratedCompletion]:
    """Validate generated outputs and align them to immutable manifest order.

    Missing, extra, duplicate, malformed, or wrongly keyed outputs fail before any
    prediction file is written.  Output order itself is not trusted: a complete
    keyed set is safely reordered by ``qa_id``.
    """
    expected = _manifest_qa_ids(records)
    try:
        outputs = list(completions)
    except TypeError as exc:
        raise EvaluationIntegrityError(
            "engine.generate must return an iterable of GeneratedCompletion") from exc

    actual_ids: list[str] = []
    by_id: dict[str, GeneratedCompletion] = {}
    for i, item in enumerate(outputs):
        if not isinstance(item, GeneratedCompletion):
            raise EvaluationIntegrityError(
                f"engine output {i} has type {type(item).__name__}; "
                "expected GeneratedCompletion")
        if not isinstance(item.qa_id, str) or not item.qa_id.strip():
            raise EvaluationIntegrityError(
                f"engine output {i} has invalid qa_id={item.qa_id!r}")
        if not isinstance(item.completion, str):
            raise EvaluationIntegrityError(
                f"engine output for qa_id={item.qa_id!r} has non-string completion "
                f"of type {type(item.completion).__name__}")
        actual_ids.append(item.qa_id)
        if item.qa_id in by_id:
            raise EvaluationIntegrityError(f"duplicate output qa_id: {item.qa_id!r}")
        by_id[item.qa_id] = item

    expected_set, actual_set = set(expected), set(actual_ids)
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    if missing or extra:
        raise EvaluationIntegrityError(
            "completion/manifest QA-id mismatch: "
            f"expected={len(expected)} actual={len(actual_ids)} "
            f"missing={missing[:10]} extra={extra[:10]}")
    if len(outputs) != len(expected):
        # Normally implied by the unique exact-set checks; retain an explicit
        # cardinality guard so future output types cannot weaken the invariant.
        raise EvaluationIntegrityError(
            f"completion count {len(outputs)} != manifest count {len(expected)}")
    return [by_id[qa_id] for qa_id in expected]


def prediction_record(rec: RecordLike, completion: str,
                      provenance: Mapping[str, Any] | None, vl_native: bool) -> dict:
    """Parse + grade one completion into the frozen prediction schema."""
    answer_type = record_get(rec, "answer_type")
    if vl_native:
        p = parse_vl_native(completion)
        c = p.confidence_for_reward()
        raw_conf = None if not p.confidence_valid else p.confidence
    else:
        p = parse_output(completion)
        c = p.confidence_for_reward()
        raw_conf = p.raw_confidence
    gold = record_get(rec, "gold_raw")
    z = correct_v2(p.answer, gold, answer_type) if p.answer_valid else 0
    return {
        "qa_id": record_get(rec, "qa_id"),
        "image_id": record_get(rec, "image_id"),
        "question": record_get(rec, "question_raw"),
        "gold": gold,
        "raw_completion": completion,
        "parsed_answer": p.answer,
        "parsed_answer_canon": canonicalize(p.answer, answer_type) if p.answer_valid else "",
        "confidence_raw": raw_conf,
        "c": c,
        "z": int(z),
        "answer_type": answer_type,
        "family": record_get(rec, "family"),
        "format_valid": bool(p.format_valid),
        # Provenance is deliberately nested: caller-supplied metadata can never
        # overwrite qa_id/z/c or any other scientific field.
        "provenance": dict(provenance or {}),
    }


def predict_from_completions(records: Sequence[RecordLike],
                             completions: Iterable[GeneratedCompletion],
                             provenance: Mapping[str, Any] | None,
                             vl_native: bool = False) -> list[dict]:
    """Strictly align and score precomputed keyed completions."""
    aligned = align_completions(records, completions)
    return [prediction_record(rec, generated.completion, provenance, vl_native)
            for rec, generated in zip(records, aligned)]


def generate_and_score(records: Sequence[RecordLike], engine: Engine,
                       provenance: Mapping[str, Any] | None,
                       *, greedy: bool = True, vl_native: bool = False) -> list[dict]:
    """Single shared generation/alignment/scoring boundary for validation and test."""
    # Reject malformed manifests before invoking a potentially expensive engine.
    _manifest_qa_ids(records)
    completions = engine.generate(records, greedy=greedy)
    return predict_from_completions(records, completions, provenance, vl_native)


def write_predictions(rows: list[dict], output: str) -> None:
    """Atomically publish a complete prediction file."""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.tmp.{os.getpid()}{out.suffix}")
    try:
        if out.suffix == ".parquet":
            import pandas as pd
            pd.DataFrame(rows).to_parquet(tmp, index=False)
        else:
            with open(tmp, "w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()


def run(checkpoint: str, manifest: str, output: str, decoder: str = "greedy",
        vl_native: bool = False, *, engine: Engine,
        provenance: Mapping[str, Any] | None = None):
    records = read_manifest(manifest)
    prov = dict(provenance or {"checkpoint": checkpoint})
    rows = generate_and_score(records, engine, prov,
                              greedy=(decoder == "greedy"), vl_native=vl_native)
    write_predictions(rows, output)
    return output


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zero-touch evaluation runner")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--decoder", default="greedy", choices=["greedy"])
    ap.add_argument("--repo-root", required=True,
                    help="repository root used to resolve manifest image paths")
    ap.add_argument("--prompt", default=None,
                    help="frozen evaluation prompt (defaults to shared prompt)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vl-native", action="store_true",
                    help="use VL-Calibration native dual-confidence parser")
    args = ap.parse_args(argv)

    # Local import keeps the parse/align/score path torch-free for CPU unit tests.
    from .hf_engine import HFQwen3VLEngine
    engine = HFQwen3VLEngine(
        args.checkpoint, args.repo_root, device=args.device,
        attn_implementation="sdpa", prompt_path=args.prompt)
    provenance = {
        "checkpoint": args.checkpoint,
        "manifest": args.manifest,
        "decoder": "greedy",
        "attention": "sdpa",
        "prompt": args.prompt,
    }
    run(args.checkpoint, args.manifest, args.output, args.decoder, args.vl_native,
        engine=engine, provenance=provenance)


if __name__ == "__main__":
    main()
