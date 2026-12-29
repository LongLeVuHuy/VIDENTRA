"""Evaluation package for offline ranking and localization benchmark metrics."""
from __future__ import annotations

from typing import Any

__all__ = ["EvaluationReport", "evaluate_predictions"]


def __getattr__(name: str) -> Any:
    if name in ("EvaluationReport", "evaluate_predictions"):
        from . import evaluator

        return getattr(evaluator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
