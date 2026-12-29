"""Backward-compatible re-export shim for ``videntra.fusion.multimodal``."""
from __future__ import annotations

from videntra.fusion.multimodal import (
    MultimodalCluster,
    MultimodalMomentFusion,
    aggregate_video_moments,
)
from videntra.retrieval.visual import RankedMoment

__all__ = [
    "MultimodalCluster",
    "MultimodalMomentFusion",
    "RankedMoment",
    "aggregate_video_moments",
]
