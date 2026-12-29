"""Track 2 TVR Round 2 retrieval, grounding, and zero-starvation post-processing."""

from videntra.benchmarks.tvr.bm25_subtitle import (
    SubtitleBM25Index,
    fuse_vr_score_maps,
    query_adaptive_vr_bm25_fusion,
    rank_calibrated_hero_own_fusion,
    rrf_fuse_vr_and_bm25,
)
from videntra.benchmarks.tvr.postprocess_vcmr import (
    compute_calibrated_span_scores,
    rerank_from_raw_cache,
    validate_vr_shortlist_path,
    zero_starvation_per_video_nms,
)

__all__ = [
    "SubtitleBM25Index",
    "compute_calibrated_span_scores",
    "query_adaptive_vr_bm25_fusion",
    "rank_calibrated_hero_own_fusion",
    "rerank_from_raw_cache",
    "rrf_fuse_vr_and_bm25",
    "validate_vr_shortlist_path",
    "zero_starvation_per_video_nms",
]
