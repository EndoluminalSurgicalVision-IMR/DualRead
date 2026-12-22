#!/usr/bin/env python3
"""Re-grade OmniMedVQA predictions under the multiple-choice answer contract.

The generation scripts grade with the frozen ``correct_v2`` on the raw parsed
answer.  That is right for SLAKE and VQA-RAD, where the gold is a short free-text
string, but OmniMedVQA presents options and a model may legitimately reply with
a bare letter ("D") instead of the option text ("Fundus imaging").

This step substitutes a bare letter with the corresponding option text and then
calls the same frozen grader.  The grader is untouched; only the string handed to
it changes, and only when the reply is a bare option letter.  Everything else --
including invalid or empty answers -- flows through unchanged.

Predictions are rewritten in place with the recomputed ``z`` plus an audit of how
many rows the substitution actually affected.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

from src.data.correct_v2 import correct_v2, normalize_text  # noqa: E402

# A leading option label, with or without the option text after it:
#   "D"  "D."  "(D)"  "D)"  "D. Fundus imaging"  "(B) Optic nerve damage"
# Models answer in all of these forms, and which form they prefer differs by
# training method, so a rule that only accepted a bare letter would penalise
# some methods far more than others.
OPTION_LABEL = re.compile(r"^\s*\(?\s*([A-H])\s*[\.\):,]?\s*(.*)$", re.IGNORECASE | re.DOTALL)


def load_options(manifest: Path) -> dict[str, dict]:
    out = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["qa_id"])] = {
            "options": row["option_letters"],
            "gold": row["gold_raw"],
            "answer_type": row["answer_type"],
        }
    return out


def resolve(answer: str | None, options: dict[str, str]) -> tuple[str, bool]:
    """Return the string to grade, and whether a label substitution happened.

    A reply is treated as an option selection when it starts with a valid option
    label and the remainder is either empty or (a prefix of) that option's text.
    If the remainder names a *different* option, the reply is left alone so the
    grader can mark it wrong rather than silently rescuing it.
    """
    if not answer:
        return answer or "", False
    match = OPTION_LABEL.match(answer)
    if match is None:
        return answer, False
    letter = match.group(1).upper()
    if letter not in options:
        return answer, False
    remainder = (match.group(2) or "").strip(" .:,)-\t\n")
    if not remainder:
        return options[letter], True
    canonical = normalize_text(remainder)
    if canonical and canonical == normalize_text(options[letter]):
        return options[letter], True
    return answer, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--answer-field", default="pred",
                        help="field holding the parsed answer; the Track-B generator names it 'pred'")
    args = parser.parse_args()

    meta = load_options(args.manifest)
    rows = [
        json.loads(line)
        for line in args.predictions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    substituted = changed = 0
    for row in rows:
        key = str(row["qa_id"])
        if key not in meta:
            raise KeyError(f"{key} absent from {args.manifest}")
        entry = meta[key]
        graded, did = resolve(row.get(args.answer_field), entry["options"])
        substituted += int(did)
        z = int(correct_v2(graded, entry["gold"], entry["answer_type"]))
        if z != int(row.get("z", -1)):
            changed += 1
        row["z"] = z
        row["graded_answer"] = graded
        row["letter_substituted"] = did

    temporary = args.predictions.with_suffix(".regraded.tmp")
    temporary.write_text(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.predictions)
    audit = {
        "schema": "omnimedvqa_multiple_choice_regrade_v1",
        "predictions": str(args.predictions.resolve()),
        "rows": len(rows),
        "letter_substitutions": substituted,
        "labels_changed_by_substitution": changed,
        "accuracy_after": sum(r["z"] for r in rows) / len(rows) if rows else None,
        "rule": ("a leading option label (with or without its own option text) is replaced by that option text; a label followed by a different option's text is left alone; frozen grader unchanged"),
    }
    args.predictions.with_suffix(".regrade.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
