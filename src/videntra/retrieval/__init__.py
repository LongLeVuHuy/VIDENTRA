"""Retrieval engines for visual, text, and multimodal moments."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .visual import RankedMoment, VisualRetrievalEngine, temporal_iou

if TYPE_CHECKING:
    from .unified_pipeline import UnifiedMultimodalSearchPipeline

__all__ = ["RankedMoment", "VisualRetrievalEngine", "temporal_iou", "UnifiedMultimodalSearchPipeline"]


def __getattr__(name: str) -> Any:
    if name == "UnifiedMultimodalSearchPipeline":
        try:
            from .unified_pipeline import UnifiedMultimodalSearchPipeline
        except ModuleNotFoundError as exc:
            # Allow minimal worker bundles (e.g., Kaggle feature extractors) that omit
            # unified_pipeline.py or faiss to import videntra.retrieval.visual cleanly.
            if exc.name not in {"videntra.retrieval.unified_pipeline", "faiss"}:
                raise
            return None
        return UnifiedMultimodalSearchPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
