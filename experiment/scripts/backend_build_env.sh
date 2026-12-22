#!/bin/bash
# Build the SEPARATE dualread-backend env (verl/vLLM/Ray). Never touches dualread-inference.
# Record package versions and check the training stack before launch.
set -o pipefail
CONDA="${CONDA_EXE:-conda}"
PREFIX="${DUALREAD_ENV_PREFIX:?set DUALREAD_ENV_PREFIX to the conda prefix to create}"
FORK="${VLCAL_FORK:?set VLCAL_FORK to the pinned VL-Calibration checkout}"
REP="${DUALREAD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/experiment/reports/backend"
mkdir -p $REP
export REP   # read by the embedded python check below
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

$CONDA create -y -p $PREFIX python=3.11 || { echo "conda create FAILED" > $REP/STOP.txt; exit 10; }
PY=$PREFIX/bin/python
PIP="$PY -m pip"
$PIP install --upgrade pip setuptools wheel || exit 11

# 1) freeze torch first
$PIP install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || { echo "torch install FAILED" > $REP/STOP.txt; exit 12; }
# 2) vLLM (must keep torch 2.8.0) + transformers 4.57.0 + Ray
$PIP install "vllm==0.11.0" || { echo "vllm install FAILED" > $REP/STOP.txt; exit 13; }
$PIP install "transformers==4.57.0" "ray==2.56.0" "qwen-vl-utils==0.0.14" || { echo "tf/ray install FAILED" > $REP/STOP.txt; exit 14; }
# 3) the VL-Calibration verl fork (common backbone)
$PIP install -e "$FORK" || exit 15

# STOP check: torch / transformers must remain frozen
$PY - <<'PY'
import json, os, sys
import torch, transformers
ok = True; notes=[]
if torch.__version__.split("+")[0] != "2.8.0":
    ok=False; notes.append(f"torch changed to {torch.__version__}")
if transformers.__version__ != "4.57.0":
    ok=False; notes.append(f"transformers changed to {transformers.__version__}")
open(os.environ["REP"] + "/_frozen_check.json","w").write(
    json.dumps({"ok":ok,"notes":notes,"torch":torch.__version__,"transformers":transformers.__version__}))
sys.exit(0 if ok else 42)
PY
if [ $? -ne 0 ]; then echo "FROZEN torch/transformers changed by install -> STOP" > $REP/STOP.txt; exit 42; fi

# Use SDPA throughout the training runs.
echo "sdpa" > "$REP/kernel.txt"

# Record everything
$PIP freeze > $REP/pip_freeze.txt
FORK_COMMIT=$(git -C $FORK rev-parse HEAD 2>/dev/null || echo "unknown")
$PY - <<PY || exit 43
import json, hashlib, os
import torch
try: import vllm; vv=vllm.__version__
except Exception as e: vv=f"ERR:{e}"
try: import ray; rv=ray.__version__
except Exception as e: rv=f"ERR:{e}"
try: import transformers; tv=transformers.__version__
except Exception as e: tv=f"ERR:{e}"
try: import verl; verlv=getattr(verl,'__version__','installed')
except Exception as e: verlv=f"ERR:{e}"
import sys
open("$REP/versions.json","w").write(json.dumps({
  "python": sys.version, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
  "cudnn": torch.backends.cudnn.version(), "transformers": tv, "vllm": vv, "ray": rv,
  "verl": verlv, "vl_calibration_fork_commit": "$FORK_COMMIT", "kernel": "sdpa",
}, indent=2))
print(open("$REP/versions.json").read())
assert (tv, vv, rv, verlv) == ("4.57.0", "0.11.0", "2.56.0", "0.3.3.dev0"), (tv, vv, rv, verlv)
PY
echo "BACKEND_ENV_DONE"
