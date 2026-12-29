"""Multimodal evidence fusion, clustering, and moment aggregation."""
from __future__ import annotations

from .candidate_fusion import (
    CandidateClusteringOutput,
    FusionStageOutput,
    cluster_multimodal_candidates,
    fuse_lexical_visual_clusters,
)
from .multimodal import (
    MultimodalCluster,
    MultimodalMomentFusion,
    aggregate_video_moments,
)

__all__ = [
    "CandidateClusteringOutput",
    "FusionStageOutput",
    "MultimodalCluster",
    "MultimodalMomentFusion",
    "aggregate_video_moments",
    "cluster_multimodal_candidates",
    "fuse_lexical_visual_clusters",
]
