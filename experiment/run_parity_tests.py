"""Phase -1 parity + unit-test harness.

Runs every ``test_*`` function in ``tests/``. Works with or without pytest installed
(uses a minimal built-in runner), so the gate can run in the pure-logic environment
before the GPU environments exist.

    OMP_NUM_THREADS=1 python experiment/run_parity_tests.py

Exit code is non-zero if any test fails; NO real training may start until this
report is all-green.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TESTS = ROOT / "tests"
sys.path.insert(0, str(ROOT))


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    # ensure conftest sys.path shim runs first
    conftest = TESTS / "conftest.py"
    if conftest.exists():
        _load_module(conftest)

    results = []
    n_pass = n_fail = n_skip = 0
    for test_file in sorted(TESTS.glob("test_*.py")):
        try:
            mod = _load_module(test_file)
        except Exception:
            results.append({"module": test_file.name, "test": "<import>",
                            "status": "error", "traceback": traceback.format_exc()})
            n_fail += 1
            continue
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith("test_") or fn.__module__ != mod.__name__:
                continue
            # Tests guarded by the in-test skipif shim (used when pytest is absent) carry
            # ``__skip__``; a skipped test is neither a pass nor a failure.
            if getattr(fn, "__skip__", False):
                results.append({"module": test_file.name, "test": name, "status": "skip"})
                n_skip += 1
                continue
            try:
                # The only pytest fixture used in this suite is ``tmp_path``; supply it so
                # the built-in runner covers the same tests pytest does.
                if "tmp_path" in inspect.signature(fn).parameters:
                    with tempfile.TemporaryDirectory() as tmp:
                        fn(tmp_path=Path(tmp))
                else:
                    fn()
                results.append({"module": test_file.name, "test": name, "status": "pass"})
                n_pass += 1
            except Exception:
                results.append({"module": test_file.name, "test": name, "status": "fail",
                                "traceback": traceback.format_exc()})
                n_fail += 1

    print(f"\n{'='*60}\nParity/unit tests: {n_pass} passed, {n_fail} failed, {n_skip} skipped")
    for r in results:
        if r["status"] in {"fail", "error"}:
            print(f"\n[{r['status'].upper()}] {r['module']}::{r['test']}")
            print(r.get("traceback", ""))
    all_green = n_fail == 0
    print("\nALL GREEN" if all_green else "\nNOT GREEN -- do not start training")
    return 0 if all_green else 1


if __name__ == "__main__":
    raise SystemExit(main())
