"""Compatibility import for videntra.ops.modal_worker."""
import importlib
import sys
from pathlib import Path

_TARGET = "videntra.ops.modal_worker"
_src = str(Path(__file__).resolve().parents[1] / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)
sys.modules[__name__] = importlib.import_module(_TARGET)
