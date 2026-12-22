"""Make ``src`` and ``experiment`` importable when tests run from anywhere."""
import sys
from pathlib import Path

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENT_ROOT.parent
# ``src.*`` resolves from the experiment dir; a few tests import a script through the
# ``experiment.scripts.*`` path, which resolves from the repository root.
for entry in (EXPERIMENT_ROOT, REPO_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))
