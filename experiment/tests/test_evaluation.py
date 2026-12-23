"""CPU-only integrity tests for validation and zero-touch evaluation plumbing."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.data.schema import ManifestRecord, write_manifest
from src.evaluation import checkpoint_eval as CE
from src.evaluation import run as E
from src.evaluation.hf_engine import HFQwen3VLEngine


GOOD_YES = "<answer>yes</answer><confidence>80</confidence>"
GOOD_NO = "<answer>no</answer><confidence>20</confidence>"


def _rec(qa_id: str, *, gold: str = "yes", image_id: str | None = None) -> ManifestRecord:
    return ManifestRecord(
        qa_id=qa_id,
        image_id=image_id or f"img-{qa_id}",
        image_path=f"data/images/{qa_id}.jpg",
        image_sha256=f"sha-{qa_id}",
        question_raw=f"Question {qa_id}?",
        question_norm=f"question {qa_id}?",
        gold_raw=gold,
        gold_norm=gold,
        answer_type="closed",
        family="presence",
        modality=None,
        body_region=None,
        split="validation",
    )


class _FakeEngine:
    def __init__(self, outputs):
        self.outputs = outputs
        self.greedy = None

    def generate(self, records, *, greedy=True):
        self.greedy = greedy
        return list(self.outputs)


def _raises_integrity(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except E.EvaluationIntegrityError:
        return
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(
            f"expected EvaluationIntegrityError, got {type(exc).__name__}: {exc}")
    raise AssertionError("expected EvaluationIntegrityError, nothing raised")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_recordlike_getter_and_hf_messages_match_for_dataclass_and_dict():
    rec = _rec("q1")
    raw = rec.to_json_dict()
    assert E.record_get(rec, "qa_id") == E.record_get(raw, "qa_id") == "q1"

    # Bypass __init__: this test exercises only the CPU record-to-message contract.
    engine = object.__new__(HFQwen3VLEngine)
    engine.repo_root = "/repo"
    engine.instruction = "frozen instruction"
    assert engine._messages(rec) == engine._messages(raw)
    msg = engine._messages(rec)[0]["content"]
    assert Path(msg[0]["image"]).as_posix() == "/repo/data/images/q1.jpg"
    assert "Question q1?" in msg[1]["text"]

    no_image = dict(raw, omit_image=True)
    content = engine._messages(no_image)[0]["content"]
    assert content == [{"type": "text", "text": "frozen instruction\n\nQuestion: Question q1?"}]


def test_hf_generate_returns_qa_keyed_completions_without_loading_model():
    records = [_rec("q1"), _rec("q2").to_json_dict()]
    engine = object.__new__(HFQwen3VLEngine)
    engine.generate_one = lambda record, **kwargs: [GOOD_YES]
    outputs = engine.generate(records, greedy=True)
    assert outputs == [
        E.GeneratedCompletion("q1", GOOD_YES),
        E.GeneratedCompletion("q2", GOOD_YES),
    ]


def test_shuffled_keyed_outputs_are_reordered_and_provenance_cannot_overwrite():
    records = [_rec("q1", gold="yes"), _rec("q2", gold="no")]
    engine = _FakeEngine([
        E.GeneratedCompletion("q2", GOOD_NO),
        E.GeneratedCompletion("q1", GOOD_YES),
    ])
    rows = E.generate_and_score(
        records, engine, {"qa_id": "evil", "z": 999, "checkpoint": "ckpt"})
    assert engine.greedy is True
    assert [r["qa_id"] for r in rows] == ["q1", "q2"]
    assert [r["raw_completion"] for r in rows] == [GOOD_YES, GOOD_NO]
    assert [r["z"] for r in rows] == [1, 1]
    assert rows[0]["provenance"]["qa_id"] == "evil"
    assert rows[0]["provenance"]["z"] == 999


def test_missing_completion_fails_closed():
    records = [_rec("q1"), _rec("q2")]
    outputs = [E.GeneratedCompletion("q1", GOOD_YES)]
    _raises_integrity(E.generate_and_score, records, _FakeEngine(outputs), {})


def test_extra_or_wrong_completion_id_fails_closed():
    records = [_rec("q1"), _rec("q2")]
    outputs = [E.GeneratedCompletion("q1", GOOD_YES),
               E.GeneratedCompletion("wrong", GOOD_YES)]
    _raises_integrity(E.generate_and_score, records, _FakeEngine(outputs), {})


def test_duplicate_completion_id_fails_closed():
    records = [_rec("q1"), _rec("q2")]
    outputs = [E.GeneratedCompletion("q1", GOOD_YES),
               E.GeneratedCompletion("q1", GOOD_YES)]
    _raises_integrity(E.generate_and_score, records, _FakeEngine(outputs), {})


def test_non_string_completion_fails_closed():
    records = [_rec("q1")]
    outputs = [E.GeneratedCompletion("q1", None)]  # type: ignore[arg-type]
    _raises_integrity(E.generate_and_score, records, _FakeEngine(outputs), {})


def test_unkeyed_positional_string_output_fails_closed():
    records = [_rec("q1")]
    _raises_integrity(E.generate_and_score, records, _FakeEngine([GOOD_YES]), {})


def test_duplicate_manifest_id_fails_before_engine_call():
    class NeverCalled:
        def generate(self, records, *, greedy=True):
            raise AssertionError("engine must not run for an invalid manifest")

    _raises_integrity(E.generate_and_score, [_rec("q1"), _rec("q1")], NeverCalled(), {})


def test_empty_string_is_scored_as_invalid_not_retried():
    records = [_rec("q1")]
    engine = _FakeEngine([E.GeneratedCompletion("q1", "")])
    rows = E.generate_and_score(records, engine, {})
    assert len(rows) == 1
    assert rows[0]["raw_completion"] == ""
    assert rows[0]["z"] == 0 and rows[0]["format_valid"] is False


def test_run_alignment_failure_leaves_no_prediction_file():
    with TemporaryDirectory() as td:
        root = Path(td)
        manifest = root / "mini_validation.jsonl"
        output = root / "predictions.jsonl"
        write_manifest([_rec("q1"), _rec("q2")], manifest)
        bad = _FakeEngine([E.GeneratedCompletion("q1", GOOD_YES)])
        _raises_integrity(
            E.run, "ckpt", str(manifest), str(output), engine=bad, provenance={})
        assert not output.exists()
        assert not list(root.glob(".*.tmp.*"))


def test_run_writes_complete_jsonl_atomically():
    with TemporaryDirectory() as td:
        root = Path(td)
        manifest = root / "mini_validation.jsonl"
        output = root / "predictions.jsonl"
        write_manifest([_rec("q1"), _rec("q2", gold="no")], manifest)
        engine = _FakeEngine([
            E.GeneratedCompletion("q2", GOOD_NO),
            E.GeneratedCompletion("q1", GOOD_YES),
        ])
        E.run("ckpt", str(manifest), str(output), engine=engine,
              provenance={"checkpoint_sha256": "abc"})
        rows = _read_jsonl(output)
        assert [r["qa_id"] for r in rows] == ["q1", "q2"]
        assert all(r["provenance"]["checkpoint_sha256"] == "abc" for r in rows)
        assert not list(root.glob(".*.tmp.*"))


def test_cli_constructs_hf_engine_with_sdpa_on_cpu():
    constructed = {}

    class FakeHF:
        def __init__(self, model_path, repo_root, **kwargs):
            constructed.update(model_path=model_path, repo_root=repo_root, **kwargs)

        def generate(self, records, *, greedy=True):
            return [E.GeneratedCompletion(E.record_get(r, "qa_id"), GOOD_YES)
                    for r in records]

    with TemporaryDirectory() as td:
        root = Path(td)
        manifest = root / "mini_validation.jsonl"
        output = root / "predictions.jsonl"
        write_manifest([_rec("q1")], manifest)
        with patch("src.evaluation.hf_engine.HFQwen3VLEngine", FakeHF):
            E.main([
                "--checkpoint", str(root / "merged-hf"),
                "--manifest", str(manifest),
                "--output", str(output),
                "--repo-root", str(root),
                "--device", "cpu",
            ])
        assert output.exists()
        assert constructed["device"] == "cpu"
        assert constructed["attn_implementation"] == "sdpa"
        assert constructed["model_path"] == str(root / "merged-hf")


def test_checkpoint_eval_reuses_shared_alignment_and_writes_manifest_order():
    with TemporaryDirectory() as td:
        root = Path(td)
        manifest = root / "mini_validation.jsonl"
        output = root / "checkpoint_predictions.jsonl"
        actor = root / "actor"
        actor.mkdir()
        write_manifest([_rec("q1", gold="yes"), _rec("q2", gold="no")], manifest)
        engine = _FakeEngine([
            E.GeneratedCompletion("q2", GOOD_YES),  # deliberately wrong answer
            E.GeneratedCompletion("q1", GOOD_YES),
        ])
        result = CE.evaluate_checkpoint(
            actor, engine, manifest=manifest, predictions_out=output)
        rows = _read_jsonl(output)
        assert result["n"] == 2
        assert result["metrics"]["accuracy"] == 0.5
        assert [r["qa_id"] for r in rows] == ["q1", "q2"]


def test_checkpoint_eval_misalignment_fails_before_prediction_write():
    with TemporaryDirectory() as td:
        root = Path(td)
        manifest = root / "mini_validation.jsonl"
        output = root / "checkpoint_predictions.jsonl"
        actor = root / "actor"
        actor.mkdir()
        write_manifest([_rec("q1"), _rec("q2")], manifest)
        bad = _FakeEngine([
            E.GeneratedCompletion("q1", GOOD_YES),
            E.GeneratedCompletion("wrong", GOOD_YES),
        ])
        _raises_integrity(
            CE.evaluate_checkpoint, actor, bad, manifest=manifest,
            predictions_out=output)
        assert not output.exists()
