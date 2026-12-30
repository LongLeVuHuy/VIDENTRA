"""Compatibility entry point forwarding to ``experiments.ablations.run_corrected_relocalization_ablation``."""
from __future__ import annotations

import importlib
from pathlib import Path
import runpy
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_TARGET = "experiments.ablations.run_corrected_relocalization_ablation"
if __name__ == "__main__":
    runpy.run_module(_TARGET, run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module(_TARGET)
