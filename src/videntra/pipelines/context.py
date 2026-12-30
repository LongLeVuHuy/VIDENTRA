"""Typed narrow dataclasses passed between decoupled search pipeline stages (P9)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    import sqlite3

    import faiss

    from videntra.localization.span_grounder import JointMultiEventGrounder
    from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
    from videntra.query.llm import AdaptiveQueryDecomposer
    from videntra.ranking.fast_reranker import LightGBMLambdaRankReranker
    from videntra.ranking.learned_ranker import LearnedRankerLTR
    from videntra.relations.spatial_action_verifier import SpatialActionVerifier
    from videntra.retrieval.videoprism_branch import VideoPrismClipRetriever

from videntra.query.rules import EventClause
from videntra.query.schemas import ModalityRoutingPlan
from videntra.retrieval.alignment import EventChainLocalizationResult
from videntra.retrieval.clip_branch import ClipBranchScoreResult
from videntra.retrieval.videoprism_branch import VideoPrismRetrievalResult
from videntra.retrieval.visual import RankedMoment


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
class FastSearchOutput:
    """Output of fast visual-only search exit (no mutation of orchestrator state)."""

    moments: list[RankedMoment]
    evidence_pool: dict[str, Any]
    timings: dict[str, float]


@dataclass(frozen=True, slots=True)
class VisualStageConfig:
    """Read-only configuration knobs for Stage 2 / Stage 2b."""

    search_depth: int
    enable_grounder_v2: bool
    enable_grounder_trace: bool
    grounder_v2_top_k_videos: int
    multibackbone_features_dir: str | Path | None
    video_proposal_mode: str
    stage2_selection_mode: str
    enable_videoprism: bool
    videoprism_top_n: int


@dataclass(frozen=True, slots=True)
class VisualStageIndexView:
    """Read-only index and metadata view consumed by Stage 2 / Stage 2b."""

    aug_index: faiss.Index | None
    index: faiss.Index | None
    augmented_embeddings: np.ndarray | None
    all_embeddings: np.ndarray | None
    coco_idf_map: Mapping[str, float]
    keyframe_map: Mapping[int, Mapping[str, Any]]
    video_keyframes: Mapping[str, Sequence[Mapping[str, Any]]]
    video_kf_fids: Mapping[str, Sequence[int]]
    video_kf_pts: Mapping[str, Sequence[float]]
    video_kf_matrix: Mapping[str, np.ndarray]
    video_durations: Mapping[str, float]
    detector_covered_videos: set[str] | frozenset[str]
    keyframe_obj_summary: Mapping[int, Any]
    keyframe_obj_window: Mapping[int, Any]
    video_objects: Mapping[str, Sequence[Mapping[str, Any]]]
    video_obj_pts: Mapping[str, Sequence[float]]
    videoprism_retriever: VideoPrismClipRetriever | None


@dataclass(frozen=True, slots=True)
class VisualStageCallbacks:
    """Narrow callbacks owned by the orchestrator for Stage 2 / Stage 2b."""

    compute_768_and_864_sims_fn: Callable[..., tuple[np.ndarray, np.ndarray]]
    build_stage2_valid_mask_fn: Callable[..., np.ndarray]
    select_topk_valid_frames_fn: Callable[..., tuple[list[int], list[float]]]
    build_video_level_visual_proposals_fn: Callable[..., tuple[list[tuple[int, float]], dict[str, Any]]]
    deduplicate_burst_visual_hits_fn: Callable[..., list[tuple[int, float]]]
    batch_localize_grounder_v2_fn: Callable[..., dict[str, EventChainLocalizationResult]]
    localize_grounder_v2_fn: Callable[..., EventChainLocalizationResult | None]
    build_clause_multimodal_curves_fn: Callable[..., tuple[Any, Any, dict[str, str]]]
    video_passes_filters_fn: Callable[[str, dict[str, Any] | None], bool]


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
    active_query_sims: dict[str, Any] | None = None
    t_faiss_end: float = 0.0


@dataclass(frozen=True, slots=True)
class LexicalStageDeps:
    """Narrow dependencies consumed by Stage 3 lexical/E5/caption retrieval."""

    db_conn: sqlite3.Connection | None
    e5_text_index: faiss.Index | None
    e5_caption_index: faiss.Index | None
    has_vlm_caption_fts: bool
    is_vlm_caption_dense_enabled_fn: Callable[[str], tuple[bool, str]]
    is_vlm_caption_lexical_enabled_fn: Callable[[str], tuple[bool, str]]
    compute_lexical_quality_fn: Callable[..., tuple[float, float]]
    encode_e5_query_fn: Callable[[str], np.ndarray | None]
    search_e5_text_index_fn: Callable[..., list[dict[str, Any]]]
    search_e5_caption_index_fn: Callable[..., list[dict[str, Any]]]
    lookup_true_visual_sim_fn: Callable[..., float]
    video_passes_filters_fn: Callable[[str, dict[str, Any] | None], bool]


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


@dataclass(frozen=True, slots=True)
class Stage6CandidateDeps:
    """Narrow dependencies consumed by Stage 6 candidate feature assembly."""

    all_embeddings: np.ndarray | None
    all_embeddings_unit_norm: bool
    augmented_embeddings: np.ndarray | None
    temporal_context_768: np.ndarray | None
    spatial_patches: np.ndarray | None
    video_keyframes: Mapping[str, Sequence[Mapping[str, Any]]]
    video_kf_pts: Mapping[str, Sequence[float]]
    video_kf_fids_arr: Mapping[str, np.ndarray]
    video_durations: Mapping[str, float]
    dedup_video_objects: Mapping[str, Sequence[Mapping[str, Any]]]
    dedup_video_obj_pts: Mapping[str, Sequence[float]]
    detector_covered_videos: set[str] | frozenset[str]
    videoprism_retriever: VideoPrismClipRetriever | None
    spatial_action_verifier: SpatialActionVerifier
    stage5_seq_blend_weight: float
    is_spatial_patches_enabled_fn: Callable[[str], tuple[bool, str]]
    video_passes_filters_fn: Callable[[str, dict[str, Any] | None], bool]
    count_spaced_adjacent_pairs_fn: Callable[..., int]
    video_top2_visual_scores_fn: Callable[..., tuple[float, float] | None]
    score_late_interaction_window_fn: Callable[..., float]


@dataclass(frozen=True, slots=True)
class Stage6RerankDeps:
    """Narrow dependencies consumed by Stage 6 multi-signal reranking."""

    enable_videoprism: bool
    videoprism_retriever: VideoPrismClipRetriever | None
    videoprism_rerank_top_k: int
    videoprism_rerank_weight: float
    ltr_ranker: LearnedRankerLTR
    ltr_blend_weight: float
    skip_ltr_on_multievent: bool
    enable_grounder_v2: bool
    enable_clip_consensus_boost: bool
    enable_clip_branch: bool
    all_embeddings_unit_norm: bool
    temporal_rerank_lambda: float
    temporal_rerank_top_k: int
    grounder_dp_rerank_weight: float
    grounder_vpg_rerank_weight: float
    grounder_vpg_alpha: float
    grounder_vpg_beta: float
    is_temporal_rerank_enabled_fn: Callable[[str], tuple[bool, str]]
    build_ranked_videos_fn: Callable[..., list[RankedMoment]]
    apply_clip_consensus_boost_fn: Callable[..., tuple[list[RankedMoment], ClipBranchScoreResult | None, dict[str, Any]]]
    apply_clip_reserve_stage_fn: Callable[..., tuple[list[RankedMoment], list[str], list[str], dict[str, Any]]]
    apply_temporal_rerank_fn: Callable[..., tuple[list[RankedMoment], dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class FinalizeStageConfig:
    """Read-only configuration & flag snapshot for Stage 6 finalization & diagnostics."""

    enable_grounder_v2: bool
    enable_grounder_trace: bool
    grounder_stage6_fallback_top_k: int
    multibackbone_features_dir: str | Path | None
    enable_videoprism: bool
    p85_coverage_mode: str
    stage2_selection_mode: str
    video_proposal_mode: str
    video_proposal_top_n: int
    video_proposal_anchors_per_video: int
    video_proposal_min_pts_gap: float
    video_proposal_clip_reserve_ratio: float
    disable_pure_visual_lexical_bonus: bool
    enable_spatial_patches: bool
    enable_vlm_caption_lexical: bool
    enable_vlm_caption_dense: bool
    enable_temporal_rerank: bool
    temporal_rerank_mode: str
    temporal_rerank_lambda: float
    temporal_rerank_top_k: int
    temporal_rerank_window_sec: float
    temporal_rerank_max_frames: int
    temporal_rerank_tau: float
    enable_clip_branch: bool
    enable_clip_consensus_boost: bool
    clip_reserve_k: int
    clip_window_size: int
    ltr_blend_weight: float
    fast_reranker_mode: str
    has_frame_object_runs: bool
    detector_covered_videos_count: int
    vlm_rerank_enabled: bool
    last_translation_info: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class FinalizeStageDeps:
    """Narrow dependencies and callbacks consumed by Stage 6 finalization."""

    db_conn: sqlite3.Connection | None
    video_keyframes: Mapping[str, Sequence[Mapping[str, Any]]]
    video_durations: Mapping[str, float]
    video_kf_pts: Mapping[str, Sequence[float]]
    video_kf_fids_arr: Mapping[str, np.ndarray]
    all_embeddings: np.ndarray | None
    videoprism_retriever: VideoPrismClipRetriever | None
    query_decomposer: AdaptiveQueryDecomposer
    batch_localize_grounder_v2_fn: Callable[..., dict[str, EventChainLocalizationResult]]
    localize_grounder_v2_fn: Callable[..., EventChainLocalizationResult | None]
    compute_video_visual_curve_fn: Callable[..., tuple[list[float], np.ndarray]]
    apply_vlm_reranker_fn: Callable[..., tuple[list[RankedMoment], list[RankedMoment], dict[str, Any]]]
    build_ranked_videos_fn: Callable[..., list[RankedMoment]]
    build_degraded_diagnostics_fn: Callable[[str], dict[str, dict[str, str]]]


@dataclass(slots=True)
class FinalizeMomentsOutput:
    """Output of Stage 6 refinement and Stage 7 diversity aggregation."""

    moments: list[RankedMoment]
    timings: dict[str, float]
    diagnostics: dict[str, Any]
    active_query_sims: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class LeanCascadeConfig:
    """Read-only configuration snapshot for the lean 3-stage VPG cascade."""

    enable_grounder_v2: bool
    multibackbone_features_dir: str | Path | None
    defer_768_encode_mode: str
    coarse_to_fine_top_k: int
    c2f_multiscale_fusion: bool
    c2f_base_fine_weight: float
    c2f_fusion_temp: float
    c2f_k4_fine_bonus: float
    fast_reranker_mode: str
    fast_reranker_dir: str | Path | None
    grounder_vpg_alpha: float
    grounder_vpg_rerank_weight: float
    grounder_calibrate_overlength: bool
    vprg_ground_top_k: bool
    p85_coverage_mode: str
    capture_vpg_signals: bool
    capture_reloc_inputs: bool
    selective_reloc_config: Mapping[str, Any] | None
    db_path: Path | str | None
    original_query: str
    last_translation_info: dict[str, Any] | None
    vlm_rerank_enabled: bool


@dataclass(frozen=True, slots=True)
class LeanCascadeDeps:
    """Narrow dependencies and lazy resource loaders for the lean 3-stage VPG cascade."""

    db_conn: sqlite3.Connection | None
    aug_index: faiss.Index | None
    keyframe_map: Mapping[int, Mapping[str, Any]]
    video_durations: Mapping[str, float]
    video_keyframes: Mapping[str, Sequence[Mapping[str, Any]]]
    video_kf_matrix: Mapping[str, np.ndarray]
    query_decomposer: AdaptiveQueryDecomposer
    ensure_mb_store_fn: Callable[[], dict[str, Any] | None]
    ensure_mb_dense128_store_fn: Callable[[], dict[str, Any] | None]
    ensure_mb_packed_and_hubness_fn: Callable[[Mapping[str, Any]], dict[str, Any] | None]
    ensure_grounder_v2_fn: Callable[[], JointMultiEventGrounder | JointVPGTransformerGrounder | None]
    ensure_fast_reranker_fn: Callable[..., LightGBMLambdaRankReranker | None]
    resolve_or_encode_mb_clauses_fn: Callable[..., tuple[dict[str, np.ndarray] | None, tuple[str, ...], bool]]
    shortlist_3bb_candidates_fn: Callable[..., list[tuple[str, float]]]
    query_lexical_candidates_fn: Callable[[str, ModalityRoutingPlan | None, dict[str, Any] | None], tuple[dict[str, dict[str, Any]], dict[str, int]]]
    batch_localize_grounder_v2_fn: Callable[..., dict[str, EventChainLocalizationResult]]
    apply_selective_relocalization_fn: Callable[..., dict[str, Any]]
    select_matching_frame_data_fn: Callable[..., Mapping[str, Any] | None]
    build_reloc_payload_fn: Callable[..., dict[str, Any] | None]
    apply_vlm_reranker_fn: Callable[..., tuple[list[RankedMoment], list[RankedMoment], dict[str, Any]]]
    build_degraded_diagnostics_fn: Callable[[str], dict[str, dict[str, str]]]
    video_passes_filters_fn: Callable[[str, dict[str, Any] | None], bool]


@dataclass(slots=True)
class LeanCascadeOutput:
    """Output of a successful lean cascade run (orchestrator commits state updates)."""

    moments: list[RankedMoment]
    timings: dict[str, float]
    diagnostics: dict[str, Any]
    rf_state: dict[str, Any] | None = None
    captured_reloc_inputs: dict[str, dict[str, Any]] | None = None
    selective_reloc_stats: dict[str, Any] | None = None
