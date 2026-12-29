"""Multimodal evidence fusion, clustering, and moment aggregation."""
from __future__ import annotations

from typing import Any

__all__ = [
    "CandidateClusteringOutput",
    "FusionStageOutput",
    "MultimodalCluster",
    "MultimodalMomentFusion",
    "aggregate_video_moments",
    "cluster_multimodal_candidates",
    "fuse_lexical_visual_clusters",
]

_EXPORTS = {
    "CandidateClusteringOutput": "candidate_fusion",
    "FusionStageOutput": "candidate_fusion",
    "cluster_multimodal_candidates": "candidate_fusion",
    "fuse_lexical_visual_clusters": "candidate_fusion",
    "MultimodalCluster": "multimodal",
    "MultimodalMomentFusion": "multimodal",
    "aggregate_video_moments": "multimodal",
}


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is not None:
        from importlib import import_module

        mod = import_module(f".{mod_name}", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
