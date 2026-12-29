"""Typed dataclasses passed between decomposed search pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from videntra.query.rules import EventClause
from videntra.query.schemas import ModalityRoutingPlan
from videntra.retrieval.alignment import EventChainLocalizationResult
from videntra.retrieval.videoprism_branch import VideoPrismRetrievalResult


@dataclass(slots=True)
class QueryAnalysisResult:
    """Output of Stage 1 query understanding and lexical token analysis."""

    routing_plan: ModalityRoutingPlan | None
    active_event_chain: list[EventClause]
    temporal_edges: list[dict[str, Any]]
    event_chain_source: str
    obj_reqs: list[dict[str, Any]]
    fts_query: str
    quoted_phrases: list[str]
    high_spec_tokens: set[str]
    low_spec_tokens: set[str]
    proper_nouns_lower: set[str]
    p1: str
    p2: str
    sub_clauses: list[str]
    sub_clause_ids: list[str]
    sub_clause_rels: list[str]
    t_parse_end: float


@dataclass(slots=True)
class VisualRetrievalStageOutput:
    """Output of Stage 2 (FAISS/alignment/VPG prefetch) and Stage 2b (VideoPrism)."""

    visual_candidates: list[dict[str, Any]]
    video_anchor_windows: dict[str, tuple[float, float]]
    video_event_chains: dict[str, EventChainLocalizationResult]
    vpg_rerank_signals: dict[str, tuple[float, float]]
    video_min_clause_sim: dict[str, float]
    stage2_retrieval_path: str
    prefetched_vpg: dict[str, EventChainLocalizationResult]
    active_sims_768_all: np.ndarray | None
    active_sims_864_all: np.ndarray | None
    active_sims_comb_all: np.ndarray | None
    clause_sims_all: np.ndarray | None
    sub_vecs_768_mat: np.ndarray | None
    video_proposal_stats: dict[str, Any]
    vp_retrieval_res: VideoPrismRetrievalResult | None
    vp_rank_map: dict[str, int]
    grounder_traces: dict[str, dict[str, Any]] = field(default_factory=dict)
    grounder_backend_telemetry: list[dict[str, Any]] = field(default_factory=list)
    viterbi_availability: dict[str, dict[str, str]] = field(default_factory=dict)
    video_curve_cache: dict[str, tuple[list[float], np.ndarray]] = field(default_factory=dict)
    t_faiss_end: float = 0.0


@dataclass(slots=True)
class LexicalRetrievalStageOutput:
    """Output of Stage 3 (FTS5 OCR/ASR, dense E5, and provenance-separated captions)."""

    ocr_candidates: list[dict[str, Any]]
    asr_candidates: list[dict[str, Any]]
    caption_ordered_vids: list[str]
    caption_only_candidates: list[dict[str, Any]]
    per_video_cap_sources: dict[str, set[str]]
    visual_frame_depth: int
    visual_candidate_ids: list[str]
    visual_distinct_videos: int
    pre_fusion_vis_map: dict[str, float]
    vlm_caption_lexical_hits: int
    vlm_caption_dense_hits: int
    vlm_caption_dense_source: str
    t_e5_encode_ms: float
    t_fts5_end: float
    cap_only_by_fid: dict[int, dict[str, Any]] = field(default_factory=dict)
    cap_only_by_vid: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
