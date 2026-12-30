"""Single Source of Truth (SSOT) Unified Multimodal Search Pipeline for VIDENTRA.

Implements the end-to-end 7-stage multimodal retrieval pipeline:
- Stage 1: Text Embedding & Query Vector Construction (864d with B5, B6, C1).
- Stage 2: FAISS IP Retrieval & Multi-Clause Sequential Alignment (B4 exact full score fallback, B11 same-frame penalty 0.92).
- Stage 3: Specificity-Sorted Lexical FTS5 Search (B7 quoted/proper nouns/length-sorted, C2 persistent read-only connection).
- Stage 4: Multimodal Temporal Clustering (B2 per-cluster matched texts, B3 order-invariant RRF fusion).
- Stage 5: Gated Lexical-Visual Fusion (B1 temporal-local visual lookup, B9 pure-ASR false positive gate).
- Stage 6: Anchor-Aware Boundary Expansion (B10 anchor_idx & anchor_window).
- Stage 7: Video Diversity Aggregation & RankedMoment Formatting.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, OrderedDict
from dataclasses import replace as dataclass_replace
import hashlib
import heapq
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import time
import threading
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence
import unicodedata
import warnings

if TYPE_CHECKING:
    from videntra.localization.span_grounder import JointMultiEventGrounder

import faiss
import numpy as np
import torch

from videntra.query.rules import (
    COCO_SYNONYM_MAP,
    EventClause,
    decompose_query_clauses,
    decompose_query_event_chain,
    extract_object_requirements,
    normalize_object_requirements,
)
from videntra.query.llm import (
    AdaptiveQueryDecomposer,
    LocalSmallLLMBackend,
    is_redundant_visual_clause,
)
from videntra.query.schemas import ModalityRoutingPlan
from videntra.retrieval.visual import (
    RankedMoment,
    ensemble_clause_scores,
)
from videntra.indexing.text_store import (
    build_fts5_query,
    GENERIC_VISUAL_WORDS,
    ALL_STOPWORDS,
    split_compound_tokens,
)
from videntra.indexing.augmented_vector import (
    build_augmented_864d_embeddings,
    build_query_864d_vector,
    compute_late_interaction_maxsim,
    compute_multiscale_temporal_context,
    deduplicate_and_filter_frame_objects,
)
from videntra.retrieval.alignment import (
    EventChainLocalizationResult,
    align_sequential_keyframe_clauses,
    compute_temporal_pool_score,
    localize_event_chain_dp,
    query_guided_temporal_attention_score,
    temporal_sinkhorn_alignment_score,
)
from videntra.retrieval.clip_branch import (
    ClipBranchIndex,
    ClipBranchScoreResult,
    build_clip_branch_index,
    build_clip_reserve_pool,
    score_clip_branch,
)
from videntra.retrieval.videoprism_branch import (
    VideoPrismClipRetriever,
    VideoPrismRetrievalResult,
)
from videntra.evidence.normalize import contains_text_phrase
from videntra.config.device import preferred_cuda_dtype, resolve_device
from videntra.config.paths import (
    DEFAULT_E5_QUERY_CACHE_PATH,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_SIGLIP2_QUERY_CACHE_PATH,
    DEFAULT_VIDEOPRISM_QUERY_CACHE_PATH,
    resolve_artifact_path,
    resolve_env_db_path,
    resolve_env_faiss_path,
    resolve_processed_root,
)
from videntra.relations.entities import compute_object_verification_boost
from videntra.relations.spatial_action_verifier import SpatialActionVerifier
from videntra.localization.refine import (
    expand_boundary_contrast,
    localize_moments_multimodal_dp,
    propose_soft_nms_secondary_windows,
)
from videntra.ranking.calibration import calibrate_asr_confidence
from videntra.ranking.features import (
    LTR_FEATURE_NAMES,
    LTR_FEATURE_NAMES_V2,
    compute_query_z_scores,
)
from videntra.ranking.learned_ranker import DEFAULT_LTR_MODEL_PATH, LearnedRankerLTR
from videntra.ranking.vlm_reranker import Qwen25VLReranker
from videntra.retrieval.diagnostics_support import (
    build_degraded_diagnostics,
    check_ablation_flag,
    extract_tensor_features,
    infer_video_dataset_family,
    table_columns as _table_columns,
)
from videntra.retrieval.lexical_evidence import (
    collect_moment_evidence as _collect_moment_evidence_impl,
    query_lexical_candidates_for_lean as _query_lexical_candidates_for_lean_impl,
)
from videntra.retrieval.query_understanding import (
    DOMAIN_LEXICAL_SYNONYMS,
    _COCO_VOCAB_WORDS,
    _COMMON_INITIAL_OPENERS,
    _HUMAN_SUBJECT_LOW_WORDS,
    _MID_SENTENCE_COMMON_WORDS,
    _SPEECH_ONLY_CUE_WORDS,
    _VALID_COCO_CLASSES,
    _VISUAL_ONLY_CUE_WORDS,
    analyze_query_lexical_tokens,
    apply_domain_synonyms as _apply_domain_synonyms,
    build_routed_fts5_queries as _build_routed_fts5_queries,
    classify_modality_intent,
    extract_event_chain_from_plan,
    filter_fts5_cue_tokens as _filter_fts5_cue_tokens,
    generate_morphological_stems as _generate_morphological_stems,
    is_common_sentence_initial_word as _is_common_sentence_initial_word,
    normalize_temporal_operator,
    prepare_fts5_query_and_tokens_text,
)
from videntra.fusion.candidate_fusion import (
    cluster_multimodal_candidates,
    fuse_lexical_visual_clusters,
)
from videntra.pipelines.lean_cascade import run_lean_vpg_cascade
from videntra.pipelines.lexical_stage import run_lexical_stage
from videntra.pipelines.localization_finalize_stage import refine_and_finalize_moments
from videntra.pipelines.query_stage import (
    analyze_query_stage,
    apply_relation_rerank,
    execute_fast_search,
)
from videntra.pipelines.rerank_stage import (
    build_stage6_candidates,
    rerank_stage6_candidates,
)
from videntra.pipelines.visual_stage import run_visual_and_videoprism_stage
from videntra.retrieval.result_assembly import (
    build_ranked_videos,
    compute_order_invariant_rrf,
    fast_object_boost_from_summary as _fast_object_boost_from_summary,
    resolve_moment_frame_indices as _resolve_moment_frame_indices,
    select_best_scoring_keyframe as _select_best_scoring_keyframe,
    unified_result_dict,
)

logger = logging.getLogger(__name__)
_WORD_TOK_RE = re.compile(r"\b[a-z0-9à-ỹ]+\b")
_LEX_TOK_RE = re.compile(r"[a-z0-9à-ỹ]{2,}")


class TextEmbeddingDiskCache:
    """C1: Deterministic disk cache for 768d text embeddings keyed by SHA256 of NFC-normalized text + optional namespace."""

    def __init__(self, cache_file: Path | str = DEFAULT_SIGLIP2_QUERY_CACHE_PATH, *, namespace: str = ""):
        self.cache_file = Path(cache_file)
        self.namespace = str(namespace)
        self._memory_cache: dict[str, np.ndarray] = {}
        self._dirty = False
        self.last_error: str | None = None
        self._load()

    @staticmethod
    def normalize_key(text: str, *, namespace: str = "") -> str:
        nfc_text = unicodedata.normalize("NFC", text.strip())
        payload = f"{namespace}\n{nfc_text}" if namespace else nfc_text
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _load(self) -> None:
        if self.cache_file.exists():
            try:
                with np.load(str(self.cache_file)) as data:
                    for k in data.files:
                        self._memory_cache[k] = data[k]
            except Exception as exc:
                self.last_error = str(exc)
                logger.warning("Failed to load text embedding cache %s: %s", self.cache_file, exc, exc_info=True)

    def get(self, text: str) -> np.ndarray | None:
        k = self.normalize_key(text, namespace=self.namespace)
        return self._memory_cache.get(k)

    def set(self, text: str, vec: np.ndarray) -> None:
        k = self.normalize_key(text, namespace=self.namespace)
        self._memory_cache[k] = np.asarray(vec, dtype=np.float32).flatten()
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(self.cache_file), **self._memory_cache)
            self._dirty = False
        except Exception as exc:
            self.last_error = str(exc)
            logger.warning("Failed to save text embedding cache %s: %s", self.cache_file, exc, exc_info=True)

    def __len__(self) -> int:
        return len(self._memory_cache)


def canonicalize_captured_frame_ledger(
    entry: Mapping[str, Any],
    *,
    frame_ordinals: Sequence[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Map padded grid signals onto unique decoded presentation-order frames without FPS interpolation.

    For short videos where `unique_frames < grid_len` (e.g. 15->48 or 78->128), consecutive slots
    repeat the same decoded frame ordinal and `pts_sec = PTS * time_base`. This builds an explicit
    `valid_frame_mask` selecting the first occurrence of each strictly advancing decoded frame and
    pools boundary probability mass (`p_start_global`, `p_end_global`) onto those unique frames.
    """
    out = dict(entry)
    ts_raw = np.asarray(entry.get("timestamps_sec", ()), dtype=np.float64)
    m_raw = int(ts_raw.shape[0]) if ts_raw.ndim == 1 else 0
    if m_raw == 0:
        out["valid_frame_mask"] = np.zeros((0,), dtype=bool)
        out["raw_grid_len"] = 0
        out["unique_frame_count"] = 0
        out["duplicate_pts_pairs_masked"] = 0
        return out

    ords_src = frame_ordinals if frame_ordinals is not None else entry.get("frame_ordinals")
    ords_raw: np.ndarray | None = None
    if ords_src is not None:
        ords_cand = np.asarray(ords_src, dtype=np.int64)
        if ords_cand.ndim == 1 and ords_cand.shape[0] == m_raw:
            ords_raw = ords_cand

    valid_mask = np.zeros((m_raw,), dtype=bool)
    slot_to_u = np.zeros((m_raw,), dtype=np.int64)
    last_valid_idx = -1
    u_idx = -1
    for i in range(m_raw):
        t_i = float(ts_raw[i])
        if not math.isfinite(t_i):
            slot_to_u[i] = max(0, u_idx)
            continue
        ord_ok = True
        if ords_raw is not None:
            o_i = int(ords_raw[i])
            ord_ok = (o_i >= 0) and (last_valid_idx < 0 or o_i > int(ords_raw[last_valid_idx]))
        pts_ok = (last_valid_idx < 0) or (t_i > float(ts_raw[last_valid_idx]))
        if ord_ok and pts_ok:
            valid_mask[i] = True
            u_idx += 1
            last_valid_idx = i
        slot_to_u[i] = max(0, u_idx)

    u_count = int(np.sum(valid_mask))
    out["valid_frame_mask"] = valid_mask
    out["raw_grid_len"] = m_raw
    out["unique_frame_count"] = u_count
    out["duplicate_pts_pairs_masked"] = max(0, m_raw - u_count)

    if u_count == 0:
        return out
    if u_count == m_raw:
        out["timestamps_sec"] = ts_raw
        if ords_raw is not None:
            out["frame_ordinals"] = ords_raw
        return out

    out["timestamps_sec"] = ts_raw[valid_mask]
    if ords_raw is not None:
        out["frame_ordinals"] = ords_raw[valid_mask]

    def _slice_valid_2d(val: Any) -> Any:
        if val is None:
            return None
        arr = np.asarray(val)
        if arr.ndim == 2 and arr.shape[1] == m_raw:
            return arr[:, valid_mask]
        return val

    def _pool_prob_2d(val: Any) -> Any:
        if val is None:
            return None
        arr = np.asarray(val, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != m_raw:
            return val
        pooled = np.zeros((arr.shape[0], u_count), dtype=np.float64)
        for k_row in range(arr.shape[0]):
            np.add.at(pooled[k_row], slot_to_u, arr[k_row])
        row_sums = pooled.sum(axis=1, keepdims=True)
        valid_rows = row_sums[:, 0] > 1e-12
        if np.any(valid_rows):
            pooled[valid_rows] /= row_sums[valid_rows]
        return pooled

    def _mean_2d(val: Any) -> Any:
        if val is None:
            return None
        arr = np.asarray(val, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != m_raw:
            return val
        sums = np.zeros((arr.shape[0], u_count), dtype=np.float64)
        cnts = np.bincount(slot_to_u, minlength=u_count).astype(np.float64)
        for k_row in range(arr.shape[0]):
            np.add.at(sums[k_row], slot_to_u, arr[k_row])
        return sums / np.maximum(1.0, cnts)[None, :]

    if "dense_curve" in out:
        out["dense_curve"] = _slice_valid_2d(out["dense_curve"])
    if isinstance(out.get("bb_curves"), Mapping):
        out["bb_curves"] = {b: _slice_valid_2d(mat) for b, mat in out["bb_curves"].items()}
    if out.get("frame_embeddings") is not None:
        fe_arr = np.asarray(out["frame_embeddings"])
        if fe_arr.ndim == 2 and fe_arr.shape[0] == m_raw:
            out["frame_embeddings"] = fe_arr[valid_mask]
    if "inside_probs" in out:
        out["inside_probs"] = _mean_2d(out["inside_probs"])
    if "p_start_global" in out:
        out["p_start_global"] = _pool_prob_2d(out["p_start_global"])
    if "p_end_global" in out:
        out["p_end_global"] = _pool_prob_2d(out["p_end_global"])
    return out


class UnifiedMultimodalSearchPipeline:
    """Single Source of Truth (SSOT) 7-Stage Multimodal Search Pipeline."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        faiss_path: Path | str | None = None,
        model_dir: Path | str | None = None,
        device: str | None = None,
        use_disk_cache: bool = False,
        memory_cache_size: int = 512,
        cache_path: Path | str = DEFAULT_SIGLIP2_QUERY_CACHE_PATH,
        e5_cache_path: Path | str = DEFAULT_E5_QUERY_CACHE_PATH,
        alpha_obj: float = 0.25,
        alpha_meta: float = 0.15,
        beta_hub: float = 0.08,
        search_depth: int = 120,
        lazy_load: bool = False,
        ltr_model_path: Path | str | None = DEFAULT_LTR_MODEL_PATH,
        ltr_blend_weight: float = 0.015,
        enable_spatial_patches: bool = True,
        enable_vlm_caption_lexical: bool = False,
        enable_vlm_caption_dense: bool = False,
        domain_synonyms: Mapping[str, Any] | None = None,
        enable_temporal_rerank: bool = False,
        temporal_rerank_mode: str = "attention",
        temporal_rerank_lambda: float = 0.0,
        temporal_rerank_top_k: int = 10,
        temporal_rerank_window_sec: float = 3.0,
        temporal_rerank_max_frames: int = 5,
        temporal_rerank_tau: float = 12.0,
        enable_clip_branch: bool = False,
        enable_clip_consensus_boost: bool = True,
        clip_reserve_k: int = 10,
        clip_window_size: int | None = None,
        stage2_selection_mode: str = "exact",
        video_proposal_mode: str = "frame_topk",
        video_proposal_top_n: int = 60,
        video_proposal_anchors_per_video: int = 2,
        video_proposal_min_pts_gap: float = 1.0,
        video_proposal_clip_reserve_ratio: float = 0.0,
        disable_pure_visual_lexical_bonus: bool = False,
        detector_covered_videos: Iterable[str] | None = None,
        # Optional pre-injected objects for lightweight testing or server sharing:
        tokenizer: Any | None = None,
        text_model: Any | None = None,
        index: faiss.Index | None = None,
        augmented_embeddings: np.ndarray | None = None,
        coco_idf_map: dict[str, float] | None = None,
        keyframe_map: dict[int, dict] | None = None,
        video_keyframes: dict[str, list[dict]] | None = None,
        video_durations: dict[str, float] | None = None,
        video_objects: dict[str, list[dict]] | None = None,
        query_decomposer: AdaptiveQueryDecomposer | None = None,
        query_plan_cache: Path | str | None = None,
        query_plan_revision: str | None = None,
        query_plan_prompt_version: str = "compact-v1",
        rules_only: bool = False,
        llm_enabled: bool | None = None,
        enable_videoprism: bool = True,
        videoprism_retriever: VideoPrismClipRetriever | None = None,
        videoprism_cache_path: Path | str | None = None,
        videoprism_top_n: int = 80,
        videoprism_union_k: int = 30,
        videoprism_rerank_top_k: int = 20,
        videoprism_rerank_weight: float = 0.08,
        vlm_reranker: Qwen25VLReranker | None = None,
        vlm_rerank_enabled: bool | None = None,
        vlm_score_cache_path: Path | str | None = None,
        enable_grounder_v2: bool = True,
        grounder_v2_dir: Path | str | None = None,
        grounder_v2_grid_m: int = 128,
        grounder_v2_top_k_videos: int = 12,
        grounder_k_scale_overlap: bool = True,
        stage5_seq_blend_weight: float = 0.25,
        grounder_dp_rerank_weight: float = 0.08,
        skip_ltr_on_multievent: bool = True,
        multibackbone_features_dir: Path | str | None = None,
        enable_grounder_trace: bool = False,
        grounder_direct_high_res: bool = False,
        grounder_use_pts_space: bool = False,
        grounder_local_max_ov_ratio: float | None = None,
        grounder_w_frame_bound: float = 0.0,
        grounder_w_frame_in: float = 0.0,
        grounder_lgb_refine_radius: int = 0,
        grounder_pts_uniform_sampling: bool = True,
        grounder_w_edge_override: float | None = None,
        grounder_w_gap_override: float | None = None,
        grounder_max_ov_ratio_override: float | None = None,
        grounder_dp_cfg_overrides: Mapping[str, Any] | None = None,
        grounder_vpg_rerank_weight: float = 0.0,
        grounder_vpg_alpha: float = 0.25,
        grounder_vpg_beta: float = 1.0,
        grounder_stage6_fallback_top_k: int = 5,
        lean_vpg_cascade: bool = False,
        multibackbone_dense128_dir: Path | str | None = None,
        coarse_to_fine_top_k: int = 0,
        c2f_multiscale_fusion: bool = False,
        c2f_fusion_temp: float = 4.0,
        c2f_base_fine_weight: float = 0.5,
        c2f_k4_fine_bonus: float = 0.0,
        span2d_mode: str = "off",
        span2d_gain_thresh: float = 0.10,
        span2d_blend: float = 1.0,
        vlm_refine_weakest: bool = False,
        grounder_calibrate_overlength: bool = False,
        online_mb_text_encoder: Any | None = None,
        disable_mb_text_store_lookup: bool = False,
        grounder_vpg_abrr_weight: float = 0.0,
        text_encoder_device: str | None = None,
        translator: Any | None = None,
        fast_reranker_mode: str = "lgbm_lambdarank",
        fast_reranker_dir: Path | str | None = None,
        query_bank_path: Path | str | None = None,
        enable_train_only_hubcal: bool = False,
        hubcal_stats_path: Path | str | None = None,
        hubcal_alpha: float = 0.5,
        selective_reloc_config: Mapping[str, Any] | None = None,
        defer_768_encode_mode: str = "deferred",
        capture_vpg_signals: bool = False,
        vprg_ground_top_k: bool = False,
        evidence_calibrator: Mapping[str, Any] | None = None,
    ):
        self.db_path = resolve_env_db_path(db_path)
        self.faiss_path = resolve_env_faiss_path(faiss_path)
        self.processed_dir = resolve_processed_root(self.db_path)
        self.model_dir = Path(model_dir if model_dir is not None else os.environ.get("VIDENTRA_MODEL_DIR", "models/siglip2"))
        self.device = resolve_device(device, default="auto")
        self.text_encoder_device = resolve_device(text_encoder_device, default=self.device) if text_encoder_device is not None else self.device
        self.use_disk_cache = use_disk_cache
        if memory_cache_size < 0:
            raise ValueError("memory_cache_size must be non-negative")
        self.memory_cache_size = memory_cache_size
        self._text_memory_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.cache_path = Path(cache_path)
        self._e5_memory_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.e5_cache_path = Path(e5_cache_path)
        self.alpha_obj = alpha_obj
        self.alpha_meta = alpha_meta
        self.beta_hub = beta_hub
        self.search_depth = search_depth

        self.tokenizer = tokenizer
        self.text_model = text_model
        self.index = index
        self.augmented_embeddings = augmented_embeddings
        self.all_embeddings: np.ndarray = np.zeros((0, 768), dtype=np.float32)
        self.coco_idf_map = coco_idf_map or {}
        self.keyframe_map = keyframe_map or {}
        self.video_keyframes = video_keyframes or defaultdict(list)
        self.video_durations = video_durations or {}
        self.video_datasets: dict[str, str] = {}
        self.video_objects = video_objects or defaultdict(list)
        self.video_kf_pts: dict[str, list[float]] = {}
        self.video_kf_fids: dict[str, list[int]] = {}
        self.video_kf_matrix: dict[str, np.ndarray] = {}
        self.keyframe_obj_window: dict[int, list[dict[str, Any]]] = {}
        self.keyframe_obj_summary: dict[int, dict[str, tuple[float, int]]] = {}
        self.video_obj_pts: dict[str, list[float]] = {}
        self._dedup_video_objects: dict[str, list[dict[str, Any]]] = {}
        self._dedup_video_obj_pts: dict[str, list[float]] = {}
        self.video_classes_set: dict[str, set[str]] = {}

        self.db_conn: sqlite3.Connection | None = None
        if use_disk_cache:
            warnings.warn("Legacy text cache is not model-namespaced; do not use it for evaluation", RuntimeWarning)
        self.cache: TextEmbeddingDiskCache | None = TextEmbeddingDiskCache(self.cache_path) if use_disk_cache else None
        self.e5_cache: TextEmbeddingDiskCache | None = TextEmbeddingDiskCache(self.e5_cache_path) if use_disk_cache else None
        self._degraded_channels: dict[str, str] = {}
        self._channel_mismatches: dict[str, str] = {}
        self._spatial_patch_row_by_fid: dict[int, int] | None = None
        if self.cache is not None and self.cache.last_error:
            self._degraded_channels["text_cache"] = self.cache.last_error
        if self.e5_cache is not None and self.e5_cache.last_error:
            self._degraded_channels["e5_cache"] = self.e5_cache.last_error
        self.last_timings: dict[str, float] = {}
        self.last_diagnostics: dict[str, Any] = {}
        self._search_lock = threading.RLock()

        # Feature flags & Section 3.1 temporal reranker config
        if temporal_rerank_mode not in ("mean", "mean_top2", "mean_top3", "attention"):
            raise ValueError(f"Unsupported temporal_rerank_mode: {temporal_rerank_mode!r}")
        if temporal_rerank_top_k < 1:
            raise ValueError("temporal_rerank_top_k must be >= 1")
        if temporal_rerank_max_frames < 1:
            raise ValueError("temporal_rerank_max_frames must be >= 1")
        if temporal_rerank_window_sec < 0.0:
            raise ValueError("temporal_rerank_window_sec must be >= 0.0")
        self.enable_spatial_patches = bool(enable_spatial_patches)
        self.enable_vlm_caption_lexical = bool(enable_vlm_caption_lexical)
        self.enable_vlm_caption_dense = bool(enable_vlm_caption_dense)
        self.domain_synonyms: dict[str, Any] = dict(domain_synonyms) if domain_synonyms is not None else dict(DOMAIN_LEXICAL_SYNONYMS)
        self.enable_temporal_rerank = bool(enable_temporal_rerank)
        self.temporal_rerank_mode = str(temporal_rerank_mode)
        self.temporal_rerank_lambda = float(temporal_rerank_lambda)
        self.temporal_rerank_top_k = int(temporal_rerank_top_k)
        self.temporal_rerank_window_sec = float(temporal_rerank_window_sec)
        self.temporal_rerank_max_frames = int(temporal_rerank_max_frames)
        self.temporal_rerank_tau = float(temporal_rerank_tau)

        if clip_reserve_k < 2:
            raise ValueError("clip_reserve_k must be >= 2")
        if clip_window_size is not None and clip_window_size < 1:
            raise ValueError("clip_window_size must be >= 1 when provided")
        if stage2_selection_mode not in ("exact", "legacy_union"):
            raise ValueError(f"Unsupported stage2_selection_mode: {stage2_selection_mode!r}")
        if video_proposal_mode not in ("frame_topk", "video_max", "video_mean_top2_pts", "video_rrf_max_top2"):
            raise ValueError(f"Unsupported video_proposal_mode: {video_proposal_mode!r}")
        if video_proposal_top_n < 1:
            raise ValueError("video_proposal_top_n must be >= 1")
        if video_proposal_anchors_per_video < 1:
            raise ValueError("video_proposal_anchors_per_video must be >= 1")
        if video_proposal_min_pts_gap < 0.0:
            raise ValueError("video_proposal_min_pts_gap must be >= 0.0")
        if not (0.0 <= float(video_proposal_clip_reserve_ratio) < 1.0):
            raise ValueError("video_proposal_clip_reserve_ratio must be in [0.0, 1.0)")
        self.enable_clip_branch = bool(enable_clip_branch)
        self.enable_clip_consensus_boost = bool(enable_clip_consensus_boost)
        self.clip_reserve_k = int(clip_reserve_k)
        self.clip_window_size = int(clip_window_size) if clip_window_size is not None else None
        self.stage2_selection_mode = str(stage2_selection_mode)
        self.video_proposal_mode = str(video_proposal_mode)
        self.video_proposal_top_n = int(video_proposal_top_n)
        self.video_proposal_anchors_per_video = int(video_proposal_anchors_per_video)
        self.video_proposal_min_pts_gap = float(video_proposal_min_pts_gap)
        self.video_proposal_clip_reserve_ratio = float(video_proposal_clip_reserve_ratio)
        self.disable_pure_visual_lexical_bonus = bool(disable_pure_visual_lexical_bonus)
        self.p85_coverage_mode: str | None = None
        self._clip_branch_index: ClipBranchIndex | None = None
        self._clip_index_lock = threading.RLock()
        self._snapshot_clip_token: int = 0
        self._clip_index_built_token: int = -1
        self._clip_index_emb_id: int | None = None
        self._clip_index_emb_shape: tuple[int, ...] | None = None
        self._clip_index_map_state: tuple[int, int, int, int] | None = None
        self._last_clip_score_res: ClipBranchScoreResult | None = None
        self._last_primary_q_768: np.ndarray | None = None
        self._all_embeddings_unit_norm: bool = False
        self._active_query_sims: dict[str, Any] | None = None
        self._rank1_864_ready: bool = False
        self._rank1_864_sig: tuple[int, tuple[int, ...], int, tuple[int, ...], float, float, float] | None = None
        self._rank1_mu_768: np.ndarray | None = None
        self._rank1_h: np.ndarray | None = None
        self._rank1_gamma: np.ndarray | None = None
        self._rank1_aug_96: np.ndarray | None = None
        self._video_kf_fids_arr: dict[str, np.ndarray] = {}
        self._unfiltered_stage2_mask: np.ndarray | None = None
        self._unfiltered_stage2_sig: tuple[int, int] | None = None
        self._initial_detector_covered_videos: set[str] | None = (
            {str(v) for v in detector_covered_videos} if detector_covered_videos is not None else None
        )
        d768_mode = str(defer_768_encode_mode or "deferred").strip().lower()
        if d768_mode not in ("deferred", "always", "conditional_fallback"):
            raise ValueError(f"Unsupported defer_768_encode_mode={defer_768_encode_mode!r}; expected 'deferred', 'always', or 'conditional_fallback'")
        self.defer_768_encode_mode = d768_mode
        self.detector_covered_videos: set[str] = (
            set(self._initial_detector_covered_videos)
            if self._initial_detector_covered_videos is not None
            else {str(v) for v in self.video_objects.keys()}
        )
        self._has_frame_object_runs: bool = False

        # Phase 7.2 / 7.3 / 7.4 components (fail-safe when local models/artifacts are absent)
        if (query_plan_cache is None) != (query_plan_revision is None):
            raise ValueError("query_plan_cache and query_plan_revision must be provided together")
        if rules_only and query_plan_cache is not None:
            raise ValueError("rules_only and query_plan_cache are mutually exclusive")
        if query_decomposer is not None and (
            query_plan_cache is not None or query_plan_revision is not None or rules_only or llm_enabled is not None
        ):
            raise ValueError(
                "Cannot combine explicit query_decomposer with query_plan_cache, query_plan_revision, rules_only, or llm_enabled"
            )
        if not str(query_plan_prompt_version).strip():
            raise ValueError("query_plan_prompt_version must be non-empty")
        self.query_plan_cache: Path | None = Path(query_plan_cache) if query_plan_cache is not None else None
        self.query_plan_revision: str | None = query_plan_revision
        self.query_plan_prompt_version: str = str(query_plan_prompt_version)
        self.rules_only = bool(rules_only)
        if query_decomposer is not None:
            self.query_decomposer = query_decomposer
        elif self.query_plan_cache is not None and self.query_plan_revision is not None:
            self.query_decomposer = AdaptiveQueryDecomposer.from_frozen_llm_cache(
                self.query_plan_cache,
                self.query_plan_revision,
                query_plan_prompt_version=self.query_plan_prompt_version,
            )
        elif self.rules_only:
            self.query_decomposer = AdaptiveQueryDecomposer(
                rules_only=True,
                enable_disk_cache=False,
                query_plan_prompt_version=self.query_plan_prompt_version,
            )
        else:
            env_llm = os.environ.get("VIDENTRA_LLM_ENABLED", "").strip().lower()
            if llm_enabled is not None:
                resolved_llm_flag: bool | None = bool(llm_enabled)
            elif env_llm in ("1", "true", "yes", "on"):
                resolved_llm_flag = True
            elif env_llm in ("0", "false", "no", "off"):
                resolved_llm_flag = False
            else:
                # "auto" or unset: enable only when CUDA and local weights are both available.
                resolved_llm_flag = None
            probe_llm = LocalSmallLLMBackend(
                enabled=resolved_llm_flag,
                prompt_version=self.query_plan_prompt_version,
            )
            if probe_llm.enabled:
                self.query_decomposer = AdaptiveQueryDecomposer(
                    llm_backend=probe_llm,
                    enable_disk_cache=use_disk_cache,
                    query_plan_prompt_version=self.query_plan_prompt_version,
                )
            else:
                self.query_decomposer = AdaptiveQueryDecomposer(
                    rules_only=True,
                    enable_disk_cache=False,
                    query_plan_prompt_version=self.query_plan_prompt_version,
                )
        self.ltr_blend_weight = float(ltr_blend_weight)
        self.ltr_ranker = LearnedRankerLTR(model_path=ltr_model_path)
        self.spatial_patches: np.ndarray | None = None
        self.temporal_context_768: np.ndarray | None = None
        self.e5_text_index: faiss.Index | None = None
        self.e5_text_manifest: list[dict[str, Any]] = []
        self.has_vlm_caption_fts: bool = False
        self.e5_caption_index: faiss.Index | None = None
        self.e5_caption_manifest: list[dict[str, Any]] = []
        self.e5_tokenizer: Any | None = None
        self.e5_model: Any | None = None
        self.last_routing_plan: ModalityRoutingPlan | None = None
        self._last_event_intervals: dict[str, dict[str, tuple[float, float]]] = {}
        self.enable_videoprism = bool(enable_videoprism)
        self.videoprism_top_n = max(1, int(videoprism_top_n))
        self.videoprism_union_k = max(0, int(videoprism_union_k))
        self.videoprism_rerank_top_k = max(1, int(videoprism_rerank_top_k))
        self.videoprism_rerank_weight = float(videoprism_rerank_weight)
        self.videoprism_cache_path = Path(videoprism_cache_path) if videoprism_cache_path else DEFAULT_VIDEOPRISM_QUERY_CACHE_PATH
        if videoprism_retriever is not None:
            self.videoprism_retriever: VideoPrismClipRetriever | None = videoprism_retriever
        elif self.enable_videoprism:
            self.videoprism_retriever = VideoPrismClipRetriever(
                processed_dir=self.processed_dir,
                cache_path=self.videoprism_cache_path,
            )
        else:
            self.videoprism_retriever = None
        self.ocr_conf_lookup: dict[tuple[str, int], float] = {}
        self.asr_conf_lookup: dict[tuple[str, int, int], float] = {}
        self._lexical_doc_freq: dict[str, int] = {}
        self._total_lexical_docs: int = 0
        self._token_idf_cache: dict[str, float] = {}
        self._default_token_idf: float = 1.0
        self.spatial_action_verifier = SpatialActionVerifier(window_pad_sec=2.0)
        self.vlm_reranker: Qwen25VLReranker | None = (
            vlm_reranker
            if vlm_reranker is not None
            else Qwen25VLReranker(
                enabled=vlm_rerank_enabled,
                score_cache_path=vlm_score_cache_path,
                device=device,
            )
        )
        self.enable_grounder_v2 = bool(enable_grounder_v2)
        self.grounder_v2_grid_m = max(8, int(grounder_v2_grid_m))
        self.grounder_v2_top_k_videos = max(1, int(grounder_v2_top_k_videos))
        self.grounder_k_scale_overlap = bool(grounder_k_scale_overlap)
        self.stage5_seq_blend_weight = float(stage5_seq_blend_weight)
        self.grounder_dp_rerank_weight = float(grounder_dp_rerank_weight)
        self.skip_ltr_on_multievent = bool(skip_ltr_on_multievent)
        self.enable_grounder_trace = bool(enable_grounder_trace)
        self.grounder_direct_high_res = bool(grounder_direct_high_res)
        self.grounder_use_pts_space = bool(grounder_use_pts_space)
        self.grounder_local_max_ov_ratio: float | None = (
            float(grounder_local_max_ov_ratio) if grounder_local_max_ov_ratio is not None else None
        )
        self.grounder_w_frame_bound = float(grounder_w_frame_bound)
        self.grounder_w_frame_in = float(grounder_w_frame_in)
        self.grounder_lgb_refine_radius = max(0, int(grounder_lgb_refine_radius))
        self.grounder_pts_uniform_sampling = bool(grounder_pts_uniform_sampling)
        self.grounder_w_edge_override: float | None = (
            float(grounder_w_edge_override) if grounder_w_edge_override is not None else None
        )
        self.grounder_w_gap_override: float | None = (
            float(grounder_w_gap_override) if grounder_w_gap_override is not None else None
        )
        self.grounder_max_ov_ratio_override: float | None = (
            float(grounder_max_ov_ratio_override) if grounder_max_ov_ratio_override is not None else None
        )
        self.grounder_dp_cfg_overrides: dict[str, Any] = (
            {str(k): v for k, v in grounder_dp_cfg_overrides.items()} if grounder_dp_cfg_overrides else {}
        )
        self.grounder_vpg_rerank_weight = float(grounder_vpg_rerank_weight)
        self.grounder_vpg_alpha = float(grounder_vpg_alpha)
        self.grounder_vpg_beta = float(grounder_vpg_beta)
        self.grounder_stage6_fallback_top_k = max(0, int(grounder_stage6_fallback_top_k))
        self.lean_vpg_cascade = bool(lean_vpg_cascade)
        self.coarse_to_fine_top_k = max(0, int(coarse_to_fine_top_k))
        self.c2f_multiscale_fusion = bool(c2f_multiscale_fusion)
        self.c2f_fusion_temp = float(c2f_fusion_temp)
        self.c2f_base_fine_weight = float(c2f_base_fine_weight)
        self.c2f_k4_fine_bonus = float(c2f_k4_fine_bonus)
        self.span2d_mode = str(span2d_mode).strip().lower()
        self.span2d_gain_thresh = float(span2d_gain_thresh)
        self.span2d_blend = float(span2d_blend)
        self.vlm_refine_weakest = bool(vlm_refine_weakest)
        self.grounder_calibrate_overlength = bool(grounder_calibrate_overlength)
        self.online_mb_text_encoder = online_mb_text_encoder
        self.disable_mb_text_store_lookup = bool(disable_mb_text_store_lookup)
        self.grounder_vpg_abrr_weight = float(grounder_vpg_abrr_weight)
        self.translator = translator
        self.last_translation_info: dict[str, Any] | None = None
        self.fast_reranker_mode: str = str(fast_reranker_mode or "off").strip().lower()
        self.fast_reranker_dir: Path = (
            Path(fast_reranker_dir)
            if fast_reranker_dir is not None
            else Path("work/activitynet_videocomp_20261124/fast_rerankers")
        )
        self.query_bank_path: Path = (
            Path(query_bank_path)
            if query_bank_path is not None
            else Path("work/activitynet_videocomp_20261124/query_bank_train_clean.npz")
        )
        if not (0.0 <= float(hubcal_alpha) <= 1.0):
            raise ValueError(f"hubcal_alpha must be in [0.0, 1.0], got {hubcal_alpha!r}")
        self.enable_train_only_hubcal: bool = bool(enable_train_only_hubcal)
        self.hubcal_stats_path: Path | None = Path(hubcal_stats_path) if hubcal_stats_path is not None else None
        self.hubcal_alpha: float = float(hubcal_alpha)
        self._hubcal_cache: dict[tuple[Any, ...], dict[str, tuple[np.ndarray, np.ndarray]] | None] = {}
        self.selective_reloc_config: dict[str, Any] | None = (
            dict(selective_reloc_config) if selective_reloc_config else None
        )
        self.capture_vpg_signals: bool = bool(capture_vpg_signals)
        self._capture_reloc_inputs: bool = bool(capture_vpg_signals)
        self.vprg_ground_top_k: bool = bool(vprg_ground_top_k)
        self.evidence_calibrator: dict[str, Any] | None = (
            dict(evidence_calibrator) if evidence_calibrator is not None else None
        )
        self._selective_u_est: Any | None = None
        self._selective_c_scorer: Any | None = None
        self._fast_reranker: Any | None = None
        self._fast_reranker_attempted: bool = False
        self._last_rf_state: dict[str, Any] | None = None
        self.multibackbone_features_dir: Path | None = (
            Path(multibackbone_features_dir) if multibackbone_features_dir is not None else None
        )
        self.multibackbone_dense128_dir: Path | None = (
            Path(multibackbone_dense128_dir) if multibackbone_dense128_dir is not None else None
        )
        self._mb_store: dict[str, Any] | None = None
        self._mb_store_attempted: bool = False
        self._mb_dense128_store: dict[str, Any] | None = None
        self._mb_dense128_attempted: bool = False
        if grounder_v2_dir is not None:
            self.grounder_v2_dir: Path | None = Path(grounder_v2_dir)
        else:
            default_gv4 = Path("work/activitynet_videocomp_20261124/grounder_v4_3bb_rank")
            default_gv3 = Path("work/activitynet_videocomp_20261124/grounder_v3")
            default_gv2 = Path("work/activitynet_videocomp_20261124/grounder_v2")
            def _has_grounder(p: Path) -> bool:
                return p.is_dir() and (
                    any(p.glob("cross_event_span_net*.pt")) or (p / "lgbm_iou_reg.txt").is_file()
                )
            # Local 1-bb serving promotes v4-3bb ChainRank; 3-bb shard mode retains v3 Champion
            if self.multibackbone_features_dir is None and _has_grounder(default_gv4):
                self.grounder_v2_dir = default_gv4
            elif _has_grounder(default_gv3):
                self.grounder_v2_dir = default_gv3
            elif _has_grounder(default_gv2):
                self.grounder_v2_dir = default_gv2
            else:
                self.grounder_v2_dir = None
        self._grounder_v2: JointMultiEventGrounder | None = None
        self._grounder_v2_load_attempted: bool = False

        if not lazy_load:
            self._initialize()
            self.load_optional_phase74_artifacts(self.processed_dir)

    def _initialize(self) -> None:
        """Initialize SQLite, FAISS index, 864d embeddings, and encoder model."""
        # 1. C2: Persistent Read-Only SQLite Connection
        if self.db_path.exists():
            resolved_uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
            self.db_conn = sqlite3.connect(resolved_uri, uri=True, check_same_thread=False)

            try:
                cur_fts = self.db_conn.cursor()
                cur_fts.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fts_vlm_caption' LIMIT 1;"
                )
                self.has_vlm_caption_fts = cur_fts.fetchone() is not None
            except sqlite3.Error:
                self.has_vlm_caption_fts = False

            if not self.keyframe_map:
                cursor = self.db_conn.cursor()
                cursor.execute("SELECT faiss_id, video_id, pts_time, source_frame_index, keyframe_path FROM KeyframeMap;")
                self.keyframe_map = {
                    int(row[0]): {
                        "video_id": row[1],
                        "pts_time": float(row[2]),
                        "source_frame_index": row[3],
                        "keyframe_path": row[4],
                    }
                    for row in cursor.fetchall()
                }

                vid_cols = _table_columns(cursor, "Videos")
                if "dataset" in vid_cols:
                    cursor.execute("SELECT video_id, duration_ms, dataset FROM Videos;")
                    for row in cursor.fetchall():
                        if row[1] is not None:
                            self.video_durations[row[0]] = float(row[1]) / 1000.0
                        if row[2]:
                            self.video_datasets[str(row[0])] = str(row[2]).strip().lower()
                else:
                    cursor.execute("SELECT video_id, duration_ms FROM Videos;")
                    for row in cursor.fetchall():
                        if row[1] is not None:
                            self.video_durations[row[0]] = float(row[1]) / 1000.0

                self.video_keyframes = defaultdict(list)
                for fid, kinfo in self.keyframe_map.items():
                    self.video_keyframes[kinfo["video_id"]].append({
                        "faiss_id": fid,
                        "pts_time": kinfo["pts_time"],
                        "source_frame_index": kinfo["source_frame_index"],
                    })
                for vid in self.video_keyframes:
                    self.video_keyframes[vid].sort(key=lambda x: x["pts_time"])

                fo_cols = _table_columns(cursor, "FrameObjects")
                has_fo_spatial = {"keyframe_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"}.issubset(fo_cols)
                if has_fo_spatial:
                    cursor.execute(
                        "SELECT video_id, class_name, timestamp_ms, confidence, "
                        "keyframe_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2 FROM FrameObjects;"
                    )
                    for vid, cls_name, ts_ms, conf, kf_id, x1, y1, x2, y2 in cursor.fetchall():
                        raw_c = str(cls_name).lower() if cls_name else ""
                        obj_rec: dict[str, Any] = {
                            "class_name": cls_name,
                            "canonical_class": COCO_SYNONYM_MAP.get(raw_c, raw_c),
                            "pts_sec": float(ts_ms) / 1000.0 if ts_ms is not None else 0.0,
                            "confidence": float(conf) if conf is not None else 1.0,
                        }
                        if kf_id is not None:
                            obj_rec["keyframe_id"] = kf_id
                        if None not in (x1, y1, x2, y2):
                            obj_rec["bbox"] = (float(x1), float(y1), float(x2), float(y2))
                        self.video_objects[vid].append(obj_rec)
                elif fo_cols:
                    cursor.execute("SELECT video_id, class_name, timestamp_ms, confidence FROM FrameObjects;")
                    for vid, cls_name, ts_ms, conf in cursor.fetchall():
                        raw_c = str(cls_name).lower() if cls_name else ""
                        self.video_objects[vid].append({
                            "class_name": cls_name,
                            "canonical_class": COCO_SYNONYM_MAP.get(raw_c, raw_c),
                            "pts_sec": float(ts_ms) / 1000.0 if ts_ms is not None else 0.0,
                            "confidence": float(conf) if conf is not None else 1.0,
                        })
                for vid in self.video_objects:
                    self.video_objects[vid].sort(key=lambda x: x["pts_sec"])

                ocr_cols = _table_columns(cursor, "OCRObservations")
                asr_cols = _table_columns(cursor, "ASRSegments")
                vid_lex_tokens: dict[str, set[str]] = defaultdict(set)

                self.ocr_data: dict[str, list[float]] = defaultdict(list)
                self.ocr_conf_lookup = {}
                if ocr_cols:
                    ocr_text_col = "normalized_text" if "normalized_text" in ocr_cols else ("raw_text" if "raw_text" in ocr_cols else None)
                    has_ocr_conf = "confidence" in ocr_cols
                    sel_ocr = ["video_id", "timestamp_ms"]
                    if has_ocr_conf:
                        sel_ocr.append("confidence")
                    if ocr_text_col:
                        sel_ocr.append(ocr_text_col)
                    cursor.execute(f"SELECT {', '.join(sel_ocr)} FROM OCRObservations;")
                    for row in cursor.fetchall():
                        vid_s = str(row[0])
                        ts_ms_i = int(row[1]) if row[1] is not None else 0
                        self.ocr_data[vid_s].append(float(ts_ms_i) / 1000.0)
                        pos = 2
                        raw_conf = 0.75
                        if has_ocr_conf:
                            raw_conf = float(row[pos]) if row[pos] is not None else 0.75
                            pos += 1
                        self.ocr_conf_lookup[(vid_s, ts_ms_i)] = min(1.0, max(0.05, raw_conf))
                        if ocr_text_col and row[pos]:
                            for tok in re.findall(r"[a-z0-9à-ỹ]{2,}", str(row[pos]).lower()):
                                vid_lex_tokens[vid_s].add(tok)

                self.asr_data: dict[str, list[tuple[float, float]]] = defaultdict(list)
                self.asr_conf_lookup = {}
                if asr_cols:
                    asr_text_col = "normalized_text" if "normalized_text" in asr_cols else ("raw_text" if "raw_text" in asr_cols else None)
                    has_asr_conf = "confidence" in asr_cols
                    sel_asr = ["video_id", "start_ms", "end_ms"]
                    if has_asr_conf:
                        sel_asr.append("confidence")
                    if asr_text_col:
                        sel_asr.append(asr_text_col)
                    cursor.execute(f"SELECT {', '.join(sel_asr)} FROM ASRSegments;")
                    for row in cursor.fetchall():
                        vid_s = str(row[0])
                        st_ms_i = int(row[1]) if row[1] is not None else 0
                        et_ms_i = int(row[2]) if row[2] is not None else st_ms_i
                        self.asr_data[vid_s].append((float(st_ms_i) / 1000.0, float(et_ms_i) / 1000.0))
                        pos = 3
                        cal_conf = 0.70
                        if has_asr_conf and row[pos] is not None:
                            rc = float(row[pos])
                            cal_conf = float(calibrate_asr_confidence(rc)) if rc <= 0.0 else min(1.0, max(0.05, rc))
                        if has_asr_conf:
                            pos += 1
                        self.asr_conf_lookup[(vid_s, st_ms_i, et_ms_i)] = cal_conf
                        if asr_text_col and row[pos]:
                            for tok in _LEX_TOK_RE.findall(str(row[pos]).lower()):
                                vid_lex_tokens[vid_s].add(tok)

                doc_freq: dict[str, int] = defaultdict(int)
                for tok_set in vid_lex_tokens.values():
                    for tok in tok_set:
                        doc_freq[tok] += 1
                self._lexical_doc_freq = dict(doc_freq)
                self._total_lexical_docs = len(vid_lex_tokens)
                if self._total_lexical_docs > 1:
                    n_docs_f = float(self._total_lexical_docs)
                    self._default_token_idf = float(min(1.65, max(0.35, (math.log(1.0 + n_docs_f) + 1.0) / 2.5)))
                    self._token_idf_cache = {
                        tok: float(min(1.65, max(0.35, (math.log((1.0 + n_docs_f) / (1.0 + float(df))) + 1.0) / 2.5)))
                        for tok, df in self._lexical_doc_freq.items()
                    }

                for_cols = _table_columns(cursor, "FrameObjectRuns")
                if for_cols:
                    self._has_frame_object_runs = True
                    cursor.execute("SELECT DISTINCT video_id FROM FrameObjectRuns;")
                    covered_from_db = {str(row[0]) for row in cursor.fetchall() if row[0] is not None}
                    if self._initial_detector_covered_videos is None:
                        self.detector_covered_videos = covered_from_db
                    else:
                        self.detector_covered_videos |= covered_from_db
        else:
            self.ocr_data = defaultdict(list)
            self.asr_data = defaultdict(list)

        self.video_obj_pts: dict[str, list[float]] = {}
        self._dedup_video_objects: dict[str, list[dict[str, Any]]] = {}
        self._dedup_video_obj_pts: dict[str, list[float]] = {}
        self.video_classes_set: dict[str, set[str]] = {}
        for vid, objs in self.video_objects.items():
            for o in objs:
                if "canonical_class" not in o:
                    raw_c = str(o.get("class_name", "")).lower()
                    o["canonical_class"] = COCO_SYNONYM_MAP.get(raw_c, raw_c)
            objs.sort(key=lambda x: x["pts_sec"])
            self.video_obj_pts[vid] = [o["pts_sec"] for o in objs]
            self.video_classes_set[vid] = {o["class_name"] for o in objs}
        self._rebuild_dedup_video_objects()
        if self._initial_detector_covered_videos is None:
            self.detector_covered_videos.update(str(v) for v in self.video_objects.keys())

        # 2. FAISS Index & 864d Subspace
        if self.index is None and self.faiss_path.exists():
            self.index = faiss.read_index(str(self.faiss_path))

        if self.index is not None and self.index.ntotal > 0:
            all_vecs = self.index.reconstruct_n(0, self.index.ntotal)
            self.all_embeddings = all_vecs
            if self.augmented_embeddings is None or not self.coco_idf_map:
                self.augmented_embeddings, self.mean_vec_768, self.coco_idf_map = build_augmented_864d_embeddings(
                    raw_embeddings=all_vecs,
                    keyframe_map=self.keyframe_map,
                    frame_objects=self.video_objects,
                    videos_duration=self.video_durations,
                    ocr_data=getattr(self, "ocr_data", defaultdict(list)),
                    asr_data=getattr(self, "asr_data", defaultdict(list)),
                    alpha_obj=self.alpha_obj,
                    alpha_meta=self.alpha_meta,
                    beta_hub=self.beta_hub,
                )
            self.augmented_embeddings = np.ascontiguousarray(self.augmented_embeddings, dtype=np.float32)
            self.all_embeddings = np.ascontiguousarray(self.all_embeddings, dtype=np.float32)
            self._ensure_rank1_864_cache()
            self.aug_index = faiss.IndexFlatIP(864)
            self.aug_index.add(self.augmented_embeddings)
            if self.keyframe_map:
                self.temporal_context_768 = compute_multiscale_temporal_context(
                    self.all_embeddings, self.keyframe_map
                )
            else:
                self.temporal_context_768 = None
        else:
            self.all_embeddings = np.zeros((0, 768), dtype=np.float32)
            self.augmented_embeddings = np.zeros((0, 864), dtype=np.float32)
            self.aug_index = faiss.IndexFlatIP(864)
            self.mean_vec_768 = np.zeros(768, dtype=np.float32)
            self.temporal_context_768 = None

        # Precompute per-video keyframe matrices and timestamp lists for fast O(1) lookup
        self.video_kf_pts: dict[str, list[float]] = {}
        self.video_kf_fids: dict[str, list[int]] = {}
        self._video_kf_fids_arr: dict[str, np.ndarray] = {}
        self.video_kf_matrix: dict[str, np.ndarray] = {}
        self.keyframe_obj_window: dict[int, list[dict[str, Any]]] = {}
        self.keyframe_obj_summary: dict[int, dict[str, tuple[float, int]]] = {}
        if self.all_embeddings is not None and len(self.all_embeddings) > 0:
            emb_norms = np.linalg.norm(self.all_embeddings, axis=1)
            self._all_embeddings_unit_norm = bool(np.allclose(emb_norms, 1.0, atol=1e-3))
        else:
            self._all_embeddings_unit_norm = False
        if self.augmented_embeddings is not None and len(self.augmented_embeddings) > 0:
            n_aug = len(self.augmented_embeddings)
            for vid, kf_list in self.video_keyframes.items():
                fids = [int(kf["faiss_id"]) for kf in kf_list if int(kf["faiss_id"]) < n_aug]
                pts = [float(kf["pts_time"]) for kf in kf_list if int(kf["faiss_id"]) < n_aug]
                if fids:
                    self.video_kf_fids[vid] = fids
                    self._video_kf_fids_arr[vid] = np.asarray(fids, dtype=np.int64)
                    self.video_kf_pts[vid] = pts
                    self.video_kf_matrix[vid] = np.ascontiguousarray(self.augmented_embeddings[fids])
                v_objs = self.video_objects.get(vid, [])
                pts_arr = self.video_obj_pts.get(vid)
                if v_objs and pts_arr is not None:
                    for kf in kf_list:
                        fid = int(kf["faiss_id"])
                        t_sec = float(kf["pts_time"])
                        lo_idx = bisect_left(pts_arr, t_sec - 3.5)
                        hi_idx = bisect_right(pts_arr, t_sec + 3.5)
                        win_objs = v_objs[lo_idx:hi_idx]
                        self.keyframe_obj_window[fid] = win_objs
                        summary_map: dict[str, tuple[float, int]] = {}
                        if win_objs:
                            by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
                            for obj in win_objs:
                                c_cls = obj.get("canonical_class") or COCO_SYNONYM_MAP.get(str(obj.get("class_name", "")).lower(), str(obj.get("class_name", "")).lower())
                                by_cls[c_cls].append(obj)
                            for c_cls, matched_list in by_cls.items():
                                b_conf = max(float(o.get("confidence", 1.0)) for o in matched_list)
                                c_by_frame: dict[Any, int] = {}
                                for o in matched_list:
                                    f_k = o.get("keyframe_id", o.get("pts_sec"))
                                    if f_k is not None:
                                        c_by_frame[f_k] = c_by_frame.get(f_k, 0) + 1
                                max_cnt = max(c_by_frame.values()) if c_by_frame else len(matched_list)
                                summary_map[c_cls] = (b_conf, max_cnt)
                        self.keyframe_obj_summary[fid] = summary_map
                else:
                    for kf in kf_list:
                        fid = int(kf["faiss_id"])
                        self.keyframe_obj_window[fid] = []
                        self.keyframe_obj_summary[fid] = {}

        with self._clip_index_lock:
            self._snapshot_clip_token += 1
            self._clip_branch_index = None
            self._clip_index_built_token = -1
            self._clip_index_emb_id = None
            self._clip_index_emb_shape = None
            self._clip_index_map_state = None
        if (
            (self.enable_clip_branch or self.enable_clip_consensus_boost)
            and self.all_embeddings is not None
            and len(self.all_embeddings) > 0
            and self.keyframe_map
        ):
            self._ensure_clip_branch_index()

        # 3. Text Encoder (Lazy-loaded on first cache miss to save RAM and startup latency)
        pass

    def _ensure_text_encoder(self) -> None:
        """Lazy-load SigLIP 2 text encoder, pruning vision_model on CPU before GPU move."""
        if self.tokenizer is None and self.text_model is None and self.model_dir.exists():
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            full_model = AutoModel.from_pretrained(str(self.model_dir))
            # Drop image tower before moving to CUDA to save ~1 GB VRAM on 6 GB GPUs
            if hasattr(full_model, "vision_model"):
                del full_model.vision_model
            target_dev = self.text_encoder_device
            target_dtype = preferred_cuda_dtype(target_dev)
            try:
                full_model = full_model.to(device=target_dev, dtype=target_dtype)
            except TypeError:
                full_model = full_model.to(target_dev)
            full_model.eval()
            self.text_model = full_model

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode NFC texts with fixed padding and a bounded per-instance RAM cache."""
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        n = len(texts)
        result = np.zeros((n, 768), dtype=np.float32)
        missing: dict[str, list[int]] = {}

        for i, text in enumerate(texts):
            text = unicodedata.normalize("NFC", text)
            cached = self._text_memory_cache.get(text)
            if cached is not None:
                self._text_memory_cache.move_to_end(text)
                result[i] = cached
                continue
            if self.cache is not None:
                cached = self.cache.get(text)
                if cached is not None and cached.shape == (768,):
                    result[i] = cached
                    continue
            missing.setdefault(text, []).append(i)

        if missing:
            self._ensure_text_encoder()
            if self.tokenizer is not None and self.text_model is not None:
                # SigLIP 2 requires fixed max_length=64 padding for pooling alignment at index 63
                inputs = self.tokenizer(
                    list(missing),
                    padding="max_length",
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                ).to(self.text_encoder_device)

                with torch.inference_mode():
                    if hasattr(self.text_model, "get_text_features"):
                        raw = self.text_model.get_text_features(**inputs)
                    else:
                        raw = self.text_model(**inputs)
                    feats = extract_tensor_features(raw).float()
                    feats = feats / (feats.norm(p=2, dim=-1, keepdim=True) + 1e-8)
                    arr = feats.cpu().numpy()

                if (arr.shape != (len(missing), 768) or not np.isfinite(arr).all()
                        or np.any(np.linalg.norm(arr, axis=1) < 1e-8)):
                    raise ValueError("Text encoder returned invalid embeddings")
                for j, (text, indices) in enumerate(missing.items()):
                    vec = arr[j].astype(np.float32)
                    for orig_idx in indices:
                        result[orig_idx] = vec
                    if self.memory_cache_size:
                        self._text_memory_cache[text] = vec.copy()
                        self._text_memory_cache.move_to_end(text)
                        while len(self._text_memory_cache) > self.memory_cache_size:
                            self._text_memory_cache.popitem(last=False)
                    if self.cache is not None:
                        self.cache.set(text, vec)

                if self.cache is not None:
                    self.cache.save()
            else:
                raise RuntimeError(f"Text encoder unavailable: {self.model_dir}")

        return result

    def encode_augmented_query(self, query: str) -> np.ndarray:
        """Encode query using dual-prompt ensemble (0.75 raw + 0.25 frame prompt)."""
        p1 = query
        p2 = f"a video frame showing {query}"
        vecs = self.encode_texts([p1, p2])
        ens = 0.75 * vecs[0] + 0.25 * vecs[1]
        ens /= (np.linalg.norm(ens) + 1e-8)
        return ens.reshape(1, -1)

    def prepare_fts5_query_and_tokens(self, query: str) -> tuple[str, list[str], set[str], set[str], set[str]]:
        """B7: Generates specificity-sorted FTS5 query capped at 14 tokens."""
        syn_map = getattr(self, "domain_synonyms", DOMAIN_LEXICAL_SYNONYMS)
        return prepare_fts5_query_and_tokens_text(query, synonyms_map=syn_map)

    def _compute_video_visual_curve(
        self,
        vid: str,
        primary_q_864: np.ndarray,
        primary_q_768: np.ndarray | None = None,
        blend_768_864: bool = True,
    ) -> tuple[list[float], np.ndarray]:
        """Compute per-keyframe visual similarity curve for a video, blending 768d+864d when aligned."""
        kf_list = self.video_keyframes.get(vid, [])
        if not kf_list:
            return [], np.zeros(0, dtype=np.float32)

        kf_pts = self.video_kf_pts.get(vid)
        fids_arr = self._video_kf_fids_arr.get(vid)
        fids = self.video_kf_fids.get(vid)

        active = self._active_query_sims
        if (
            active is not None
            and active.get("q_864") is primary_q_864
            and (primary_q_768 is None or active.get("q_768") is primary_q_768)
            and kf_pts is not None
            and (fids_arr is not None or fids is not None)
        ):
            idx_obj = fids_arr if fids_arr is not None else fids
            if blend_768_864 and active.get("sims_comb_all") is not None:
                return kf_pts, active["sims_comb_all"][idx_obj]
            if (not blend_768_864) and active.get("sims_864_all") is not None:
                return kf_pts, active["sims_864_all"][idx_obj]

        kf_matrix = self.video_kf_matrix.get(vid)
        if kf_pts is None or kf_matrix is None:
            n_aug = len(self.augmented_embeddings) if self.augmented_embeddings is not None else 0
            valid_kfs = [kf for kf in kf_list if int(kf["faiss_id"]) < n_aug]
            if not valid_kfs:
                return [], np.zeros(0, dtype=np.float32)
            fids = [int(kf["faiss_id"]) for kf in valid_kfs]
            kf_pts = [float(kf["pts_time"]) for kf in valid_kfs]
            kf_matrix = self.augmented_embeddings[fids]
        elif fids is None:
            fids = [int(kf["faiss_id"]) for kf in kf_list]

        sims_864 = (kf_matrix @ primary_q_864.reshape(-1)).astype(np.float32).flatten()
        if (
            blend_768_864
            and primary_q_768 is not None
            and fids
            and self.all_embeddings is not None
            and self.augmented_embeddings is not None
            and len(self.all_embeddings) == len(self.augmented_embeddings)
            and len(self.all_embeddings) > 0
        ):
            sims_768 = (self.all_embeddings[fids] @ primary_q_768.reshape(-1)).astype(np.float32).flatten()
            sims = (0.70 * sims_768 + 0.30 * sims_864).astype(np.float32)
        else:
            sims = sims_864
        return kf_pts, sims

    def _video_top2_visual_scores(
        self,
        vid: str,
        primary_q_864: np.ndarray,
        primary_q_768: np.ndarray | None = None,
    ) -> tuple[float, float] | None:
        """Return (top1, top2) visual similarities via O(K) partition."""
        if primary_q_864 is None:
            return None
        _, sims = self._compute_video_visual_curve(
            vid,
            primary_q_864=primary_q_864,
            primary_q_768=primary_q_768,
            blend_768_864=True,
        )
        n_s = len(sims)
        if n_s < 2:
            return None
        if n_s == 2:
            a, b = float(sims[0]), float(sims[1])
            return (a, b) if a >= b else (b, a)
        top2 = np.partition(sims, -2)[-2:]
        a, b = float(top2[0]), float(top2[1])
        return (a, b) if a >= b else (b, a)

    def lookup_true_visual_sim(
        self,
        vid: str,
        ts: float,
        start_sec: float | None = None,
        end_sec: float | None = None,
        primary_q_864: np.ndarray | None = None,
        primary_q_768: np.ndarray | None = None,
        curve_cache: dict[str, tuple[list[float], np.ndarray]] | None = None,
    ) -> float:
        """B1: Temporal-local visual similarity lookup restricted to [ts-3.5, ts+3.5] or nearest <= 6.0s."""
        if vid not in self.video_keyframes or len(self.video_keyframes[vid]) == 0 or primary_q_864 is None:
            return 0.0

        if curve_cache is not None and vid in curve_cache:
            kf_pts, sims = curve_cache[vid]
        else:
            kf_pts, sims = self._compute_video_visual_curve(
                vid,
                primary_q_864=primary_q_864,
                primary_q_768=primary_q_768,
                blend_768_864=True,
            )
            if len(sims) == 0:
                return 0.0
            if curve_cache is not None:
                curve_cache[vid] = (kf_pts, sims)

        kf_fids = self.video_kf_fids.get(vid)

        w_start = (start_sec - 3.5) if start_sec is not None else (ts - 3.5)
        w_end = (end_sec + 3.5) if end_sec is not None else (ts + 3.5)
        w_start = max(0.0, w_start)

        lo_i = bisect_left(kf_pts, w_start)
        hi_i = bisect_right(kf_pts, w_end)
        if lo_i < hi_i:
            return float(np.max(sims[lo_i:hi_i]))

        # Nearest keyframe search via binary search
        pos = bisect_left(kf_pts, ts)
        if pos == 0:
            nearest_idx = 0
        elif pos >= len(kf_pts):
            nearest_idx = len(kf_pts) - 1
        else:
            nearest_idx = pos if (kf_pts[pos] - ts) < (ts - kf_pts[pos - 1]) else (pos - 1)
        if abs(kf_pts[nearest_idx] - ts) <= 6.0:
            return float(sims[nearest_idx])

        # Beyond 6.0s: baseline 35th percentile of video to close visual gate (B1)
        return float(np.percentile(sims, 35))

    def search_with_metadata(
        self,
        *,
        snapshot_id: str,
        verify_relations: bool = False,
        rerank_with_relations: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Serialize access to the shared SQLite connection and return request-local metadata."""
        t_wait0 = time.perf_counter()
        with self._search_lock:
            t_lock_acq = time.perf_counter()
            lock_wait_ms = round((t_lock_acq - t_wait0) * 1000.0, 2)
            self.last_timings = {}
            self.last_diagnostics = {}
            self._last_evidence_pool = {}
            moments = self.search(**kwargs)
            verify_start = time.perf_counter()
            relation_assessments = self._verify_relations(kwargs["query"], moments) if verify_relations else []
            if verify_relations and rerank_with_relations and len(moments) == len(relation_assessments) and moments:
                moments, relation_assessments = apply_relation_rerank(moments, relation_assessments)
            timings = dict(self.last_timings)
            if verify_relations:
                timings["t_relation_ms"] = (time.perf_counter() - verify_start) * 1000.0
            timings["lock_wait_ms"] = lock_wait_ms
            timings["inference_ms"] = round((time.perf_counter() - t_lock_acq) * 1000.0, 2)
            cand_moments = self.last_diagnostics.get("all_candidate_moments", ())
            top_k = int(kwargs.get("top_k", 10))
            ranked_videos = self._build_ranked_videos(moments, cand_moments, top_k=top_k)
            diagnostics = dict(self.last_diagnostics)
            diagnostics["ranked_videos"] = ranked_videos
            if self.last_diagnostics:
                diagnostics["ranked_video_ids"] = [m.video_id for m in ranked_videos]
            routing_plan = getattr(self, "last_routing_plan", None)
            qg_obj = getattr(routing_plan, "query_graph", None) if routing_plan is not None else None
            parser_status = str(
                diagnostics.get("parser_status")
                or getattr(getattr(qg_obj, "parser", None), "status", None)
                or "validated"
            )
            return {
                "snapshot_id": snapshot_id,
                "moments": moments,
                "ranked_moments": moments,
                "ranked_videos": ranked_videos,
                "timings": timings,
                "diagnostics": diagnostics,
                "evidence_pool": dict(getattr(self, "_last_evidence_pool", {}) or {}),
                "query_graph": qg_obj.to_dict() if qg_obj is not None else None,
                "parser_status": parser_status,
                "relation_assessments": relation_assessments,
            }

    def apply_relevance_feedback(
        self,
        *,
        query: str,
        positive_video_ids: Sequence[str] = (),
        negative_video_ids: Sequence[str] = (),
        candidate_video_ids: Sequence[str] | None = None,
        top_k: int = 10,
        diversity_lambda: float | None = None,
    ) -> dict[str, Any]:
        """Instantaneous CPU Rocchio/Bayesian relevance feedback reranking over candidate pool."""
        from videntra.ranking.relevance_feedback import apply_mmr_rerank, apply_rocchio_bayesian_feedback
        from videntra.ranking.vedje_reranker import l2_normalize_np

        t0 = time.perf_counter()
        state = self._last_rf_state or {}
        moments_by_vid: dict[str, RankedMoment] = dict(state.get("moments_by_vid") or {})
        base_scores: dict[str, float] = dict(state.get("base_scores") or {})
        vid_embs: dict[str, np.ndarray] = dict(state.get("video_embs") or {})
        q_vec = state.get("query_vec")

        pool_vids = list(candidate_video_ids) if candidate_video_ids else list(base_scores.keys())
        for idx, vid in enumerate(pool_vids):
            if vid not in base_scores:
                base_scores[vid] = max(0.0, 1.0 - 0.02 * float(idx))
            if vid not in vid_embs and vid in self.video_kf_matrix and self.video_kf_matrix[vid].shape[0] > 0:
                vid_embs[vid] = l2_normalize_np(self.video_kf_matrix[vid].mean(axis=0))

        if q_vec is None or getattr(q_vec, "size", 0) == 0:
            first_emb = next((vid_embs[v] for v in pool_vids if v in vid_embs), None)
            q_vec = first_emb if first_emb is not None else np.ones((1,), dtype=np.float32)

        sub_scores = {v: base_scores[v] for v in pool_vids if v in base_scores}
        rf_ranked = apply_rocchio_bayesian_feedback(
            sub_scores,
            q_vec,
            vid_embs,
            positive_ids=list(positive_video_ids),
            negative_ids=list(negative_video_ids),
        )
        rf_score_map = {v: float(sc) for v, sc in rf_ranked}
        ordered_vids = [v for v, _ in rf_ranked]
        if diversity_lambda is not None and 0.0 <= float(diversity_lambda) < 1.0 and ordered_vids:
            ordered_vids = apply_mmr_rerank(
                ordered_vids,
                rf_score_map,
                vid_embs,
                diversity_lambda=float(diversity_lambda),
                top_k=max(1, int(top_k)),
            )

        snap_id = str(state.get("snapshot_id") or "corpus_current")
        results_out: list[dict[str, Any]] = []
        for idx, vid in enumerate(ordered_vids[: max(1, int(top_k))]):
            sc_val = round(float(rf_score_map.get(vid, 0.0)), 5)
            mom = moments_by_vid.get(vid)
            if mom is not None:
                mom_adj = dataclass_replace(
                    mom,
                    ranking_score=sc_val,
                    score_type="rocchio_bayesian_feedback",
                    match_status="feedback_reranked",
                )
                results_out.append(unified_result_dict(mom_adj, snap_id))
            else:
                v_dur = float(self.video_durations.get(vid, 60.0))
                results_out.append({
                    "moment_id": f"{vid}_0.0_{round(min(v_dur, 10.0), 1)}",
                    "video_id": vid,
                    "moment_start_seconds": 0.0,
                    "moment_end_seconds": round(min(v_dur, 10.0), 2),
                    "representative_timestamp_seconds": round(min(v_dur * 0.5, 5.0), 2),
                    "ranking_score": sc_val,
                    "score_type": "rocchio_bayesian_feedback",
                    "match_status": "feedback_reranked",
                    "event_spans": [],
                })

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query": query,
            "results": results_out,
            "latency_ms": lat_ms,
            "positive_count": len(positive_video_ids),
            "negative_count": len(negative_video_ids),
        }

    @staticmethod
    @staticmethod
    def _build_ranked_videos(
        moments: Sequence[RankedMoment],
        candidate_moments: Sequence[RankedMoment] = (),
        top_k: int | None = None,
    ) -> list[RankedMoment]:
        """Deduplicate scored moments by video_id keeping each video's best score with stable tie-break."""
        return build_ranked_videos(moments, candidate_moments=candidate_moments, top_k=top_k)

    @staticmethod
    def _check_ablation_flag(enabled: bool, ablation_config: str, blocked: tuple[str, ...]) -> tuple[bool, str]:
        return check_ablation_flag(enabled, ablation_config, blocked)

    def _is_spatial_patches_enabled(self, ablation_config: str) -> tuple[bool, str]:
        return self._check_ablation_flag(self.enable_spatial_patches, ablation_config, ("A0", "A1", "A2", "A3"))

    def _is_vlm_caption_lexical_enabled(self, ablation_config: str) -> tuple[bool, str]:
        return self._check_ablation_flag(self.enable_vlm_caption_lexical, ablation_config, ("A0", "A1", "A2"))

    def _is_vlm_caption_dense_enabled(self, ablation_config: str) -> tuple[bool, str]:
        return self._check_ablation_flag(self.enable_vlm_caption_dense, ablation_config, ("A0", "A1", "A2"))

    def _is_temporal_rerank_enabled(self, ablation_config: str) -> tuple[bool, str]:
        return self._check_ablation_flag(self.enable_temporal_rerank, ablation_config, ("A0", "A1"))

    def _build_degraded_diagnostics(self, ablation_config: str) -> dict[str, dict[str, str]]:
        """Build structured channel -> {status, reason} diagnostics."""
        return build_degraded_diagnostics(self, ablation_config)

    def _build_clause_multimodal_curves(
        self,
        video_id: str,
        cand_ts: Sequence[float],
        sub_clauses: Sequence[str],
        ocr_phrases: Sequence[str],
        asr_phrases: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
        """Build per-clause OCR and ASR alignment curves over keyframe ledger timestamps."""
        k_clauses = len(sub_clauses)
        m_frames = len(cand_ts)
        ocr_curves = np.zeros((k_clauses, m_frames), dtype=np.float32)
        asr_curves = np.zeros((k_clauses, m_frames), dtype=np.float32)
        availability: dict[str, str] = {
            "visual": "available" if m_frames > 0 else "missing",
            "ocr": "missing",
            "asr": "missing",
        }
        if self.db_conn is None or k_clauses == 0 or m_frames == 0:
            return ocr_curves, asr_curves, availability
        if not ocr_phrases and not asr_phrases:
            return ocr_curves, asr_curves, availability

        # Map each clause to phrases it mentions (fall back to all phrases if none match a clause)
        clause_ocr_phrases: list[list[str]] = []
        for c in sub_clauses:
            matched = [p for p in ocr_phrases if p and contains_text_phrase(c, p)]
            clause_ocr_phrases.append(matched)
        if ocr_phrases and not any(clause_ocr_phrases):
            clause_ocr_phrases = [list(ocr_phrases) for _ in sub_clauses]

        clause_asr_phrases: list[list[str]] = []
        for c in sub_clauses:
            matched = [p for p in asr_phrases if p and contains_text_phrase(c, p)]
            clause_asr_phrases.append(matched)
        if asr_phrases and not any(clause_asr_phrases):
            clause_asr_phrases = [list(asr_phrases) for _ in sub_clauses]

        ts_arr = np.asarray(cand_ts, dtype=np.float64)
        try:
            cursor = self.db_conn.cursor()
            if ocr_phrases and _table_columns(cursor, "OCRObservations"):
                ocr_rows = cursor.execute(
                    "SELECT raw_text, timestamp_ms FROM OCRObservations WHERE video_id=?",
                    (video_id,),
                ).fetchall()
                if ocr_rows:
                    availability["ocr"] = "available"
                    for raw_text, ts_ms in ocr_rows:
                        if raw_text is None or ts_ms is None:
                            continue
                        t_obs = float(ts_ms) / 1000.0
                        text_str = str(raw_text)
                        for k_idx, phrases in enumerate(clause_ocr_phrases):
                            if any(contains_text_phrase(text_str, ph) for ph in phrases):
                                diffs = np.abs(ts_arr - t_obs)
                                near_mask = diffs <= 2.5
                                if np.any(near_mask):
                                    scores = np.exp(-0.5 * (diffs[near_mask] / 1.5) ** 2).astype(np.float32)
                                    ocr_curves[k_idx, near_mask] = np.maximum(ocr_curves[k_idx, near_mask], scores)

            if asr_phrases and _table_columns(cursor, "ASRSegments"):
                asr_rows = cursor.execute(
                    "SELECT raw_text, start_ms, end_ms FROM ASRSegments WHERE video_id=? AND end_ms>start_ms",
                    (video_id,),
                ).fetchall()
                if asr_rows:
                    availability["asr"] = "available"
                    for raw_text, s_ms, e_ms in asr_rows:
                        if raw_text is None or s_ms is None or e_ms is None:
                            continue
                        s_sec = float(s_ms) / 1000.0
                        e_sec = float(e_ms) / 1000.0
                        text_str = str(raw_text)
                        for k_idx, phrases in enumerate(clause_asr_phrases):
                            if any(contains_text_phrase(text_str, ph) for ph in phrases):
                                in_span = (ts_arr >= (s_sec - 0.5)) & (ts_arr <= (e_sec + 0.5))
                                if np.any(in_span):
                                    asr_curves[k_idx, in_span] = 1.0
        except sqlite3.Error as exc:
            availability["ocr"] = "failed"
            availability["asr"] = "failed"
            self._degraded_channels["viterbi_multimodal_curves"] = str(exc)
            logger.warning("Failed to build multimodal Viterbi curves for %s: %s", video_id, exc)

        return ocr_curves, asr_curves, availability

    _GROUNDER_V2_LOCKED_CFG: dict[str, Any] = {
        "w_net_iou": 0.45,
        "w_net_logp": 0.10,
        "w_lgb_iou": 0.55,
        "w_lgb_logp": 0.10,
        "w_pair_net": 0.08,
        "w_gap": 1.00,
        "w_ov": 0.80,
        "w_edge": 0.25,
        "max_ov_ratio": 0.35,
        "enforce_end_order": True,
    }

    _GROUNDER_LOCAL_1BB_DEFAULT_CFG: dict[str, Any] = {
        **_GROUNDER_V2_LOCKED_CFG,
        "w_net_iou": 0.25,
        "w_net_logp": 0.30,
        "w_lgb_iou": 0.35,
        "w_lgb_logp": 0.30,
    }

    def _ensure_grounder_v2(self) -> Any | None:
        """Lazy-load `JointVPGTransformerGrounder` or `JointMultiEventGrounder` once when enabled."""
        if not self.enable_grounder_v2 or self.grounder_v2_dir is None:
            return None
        if self._grounder_v2 is not None:
            return self._grounder_v2
        if self._grounder_v2_load_attempted:
            return None
        self._grounder_v2_load_attempted = True
        try:
            g_dev = "cuda:0" if str(self.device).startswith("cuda") and torch.cuda.is_available() else "cpu"
            if self.grounder_v2_dir.is_dir() and any(self.grounder_v2_dir.glob("vpg_transformer*.pt")):
                from videntra.localization.vpg_transformer import JointVPGTransformerGrounder

                self._grounder_v2 = JointVPGTransformerGrounder.from_dir(
                    self.grounder_v2_dir,
                    device=g_dev,
                    span2d_mode=self.span2d_mode,
                    span2d_gain_thresh=self.span2d_gain_thresh,
                    span2d_blend=self.span2d_blend,
                )
                return self._grounder_v2

            from videntra.localization.span_grounder import JointMultiEventGrounder

            self._grounder_v2 = JointMultiEventGrounder.from_dir(self.grounder_v2_dir, device=g_dev)
            return self._grounder_v2
        except Exception as exc:
            self._degraded_channels["grounder_v2"] = str(exc)
            logger.warning("Failed to load Grounder v2 from %s: %s", self.grounder_v2_dir, exc)
            return None

    def _load_mb_store_from_dir(
        self,
        fdir: Path,
        *,
        fallback_tvecs_dir: Path | None = None,
    ) -> dict[str, Any] | None:
        """Load precomputed 3-backbone `.npz` shards + text_vocab from `fdir` with hoisted slice reads."""
        if not fdir.is_dir():
            return None
        vocab_p = fdir / "text_vocab.json"
        if not vocab_p.is_file() and fallback_tvecs_dir is not None and (fallback_tvecs_dir / "text_vocab.json").is_file():
            vocab_p = fallback_tvecs_dir / "text_vocab.json"
        if not vocab_p.is_file():
            parent_vocab = fdir.parent / "tune" / "text_vocab.json"
            vocab_p = parent_vocab if parent_vocab.is_file() else vocab_p
        if not vocab_p.is_file():
            return None
        vocab_list = json.loads(vocab_p.read_text(encoding="utf-8"))

        def _norm_txt(s: str) -> str:
            out = re.sub(r"\s+", " ", str(s).strip())
            out = re.sub(r"[\s.?!,;]+$", "", out).lower()
            return re.sub(r"^(?:next|then|afterwards|afterward|finally)[,:\s]+", "", out).strip()

        def _alnum_txt(s: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", _norm_txt(s)).strip()

        shards = sorted(fdir.glob("*.npz"))
        if not shards:
            return None
        frame_data: dict[str, dict[str, Any]] = {}
        tvecs: dict[str, np.ndarray] = {}
        text_ids_loaded: list[str] = []
        for sp in shards:
            d = np.load(sp, allow_pickle=False)
            if not tvecs and "pe_bigg_texts" in d.files and d["pe_bigg_texts"].shape[0] > 0:
                for b in ("pe_bigg", "pe_l", "sig400"):
                    tvecs[b] = d[f"{b}_texts"].astype(np.float32)
                if "text_ids" in d.files:
                    text_ids_loaded = [str(tid) for tid in d["text_ids"]]
            vids_arr = d["video_item_ids"]
            fc_arr = d["video_frame_counts"].astype(np.int64)
            durs_arr = d["video_durations_sec"].astype(np.float64)
            ords_arr = d["video_frame_ordinals"]
            pts_arr = d["video_frame_pts_sec"]
            pb_frames_all = d["pe_bigg_frames"]
            pl_frames_all = d["pe_l_frames"]
            sg_frames_all = d["sig400_frames"]
            is_2d_frames = pb_frames_all.ndim == 2
            off = 0
            for idx_v, vid_raw in enumerate(vids_arr):
                vkey = str(vid_raw)
                m_fc = int(fc_arr[idx_v])
                if is_2d_frames:
                    pb_f = pb_frames_all[off : off + m_fc]
                    pl_f = pl_frames_all[off : off + m_fc]
                    sg_f = sg_frames_all[off : off + m_fc]
                else:
                    pb_f = pb_frames_all[idx_v, :m_fc]
                    pl_f = pl_frames_all[idx_v, :m_fc]
                    sg_f = sg_frames_all[idx_v, :m_fc]
                off += m_fc
                frame_data[vkey] = {
                    "duration": float(durs_arr[idx_v]),
                    "ordinals": ords_arr[idx_v, :m_fc].astype(np.int64),
                    "pts_sec": pts_arr[idx_v, :m_fc].astype(np.float64),
                    "pe_bigg": pb_f.astype(np.float32),
                    "pe_l": pl_f.astype(np.float32),
                    "sig400": sg_f.astype(np.float32),
                }
            d.close()
        if not tvecs and fallback_tvecs_dir is not None:
            fb_shards = sorted(fallback_tvecs_dir.glob("*.npz"))
            for sp0 in fb_shards:
                d0 = np.load(sp0, allow_pickle=False)
                if "pe_bigg_texts" in d0.files and d0["pe_bigg_texts"].shape[0] > 0:
                    for b in ("pe_bigg", "pe_l", "sig400"):
                        tvecs[b] = d0[f"{b}_texts"].astype(np.float32)
                    if "text_ids" in d0.files:
                        text_ids_loaded = [str(tid) for tid in d0["text_ids"]]
                    d0.close()
                    break
                d0.close()
        if not tvecs:
            tune_shards = sorted((fdir.parent / "tune").glob("*.npz"))
            if tune_shards:
                d0 = np.load(tune_shards[0], allow_pickle=False)
                for b in ("pe_bigg", "pe_l", "sig400"):
                    tvecs[b] = d0[f"{b}_texts"].astype(np.float32)
                if "text_ids" in d0.files:
                    text_ids_loaded = [str(tid) for tid in d0["text_ids"]]
                d0.close()
        if not tvecs or not frame_data:
            return None

        tid_to_row = {tid: idx for idx, tid in enumerate(text_ids_loaded)}
        tmap: dict[str, int] = {}
        norm_tmap: dict[str, int] = {}
        alnum_tmap: dict[str, int] = {}
        for i, item in enumerate(vocab_list):
            if isinstance(item, dict):
                txt = str(item.get("text") or "")
                tid = item.get("text_id")
                row_idx = int(tid_to_row[str(tid)]) if (tid is not None and str(tid) in tid_to_row) else i
            else:
                txt = str(item)
                row_idx = i
            if not txt:
                continue
            tmap.setdefault(txt, row_idx)
            norm_tmap.setdefault(_norm_txt(txt), row_idx)
            alnum_k = _alnum_txt(txt)
            if alnum_k:
                alnum_tmap.setdefault(alnum_k, row_idx)

        return {
            "frame_data": frame_data,
            "tmap": tmap,
            "norm_tmap": norm_tmap,
            "alnum_tmap": alnum_tmap,
            "norm_fn": _norm_txt,
            "alnum_fn": _alnum_txt,
            "tvecs": tvecs,
        }

    def _ensure_fast_reranker(self, variant: str = "3bb") -> Any | None:
        """Lazily load LightGBM LambdaRank reranker checkpoint (`3bb` or `1bb`) if present."""
        if self.fast_reranker_mode != "lgbm_lambdarank":
            return None
        v_key = str(variant or "3bb").lower()
        cache_map = getattr(self, "_fast_rerankers_by_variant", None)
        if cache_map is None:
            cache_map = {}
            self._fast_rerankers_by_variant = cache_map
        attempted_set = getattr(self, "_fast_rerankers_attempted", None)
        if attempted_set is None:
            attempted_set = set()
            self._fast_rerankers_attempted = attempted_set

        if v_key == "3bb" and self._fast_reranker is not None:
            return self._fast_reranker
        if v_key in cache_map:
            return cache_map[v_key]
        if v_key in attempted_set:
            return None
        attempted_set.add(v_key)

        fname = "lgbm_lambdarank.txt" if v_key == "3bb" else f"lgbm_lambdarank_{v_key}.txt"
        ckpt = self.fast_reranker_dir / fname
        if not ckpt.is_file():
            return None
        try:
            from videntra.ranking.fast_reranker import LightGBMLambdaRankReranker

            mdl = LightGBMLambdaRankReranker.load(ckpt)
            cache_map[v_key] = mdl
            if v_key == "3bb":
                self._fast_reranker = mdl
                self._fast_reranker_attempted = True
            return mdl
        except Exception as exc:
            self._degraded_channels[f"fast_reranker_{v_key}"] = str(exc)
            logger.warning("Failed to load fast reranker from %s: %s", ckpt, exc)
            return None

    def _ensure_mb_packed_and_hubness(self, mb: Mapping[str, Any]) -> dict[str, Any] | None:
        """Ensure packed gallery arrays include hubness radii & mean vectors for fast reranking."""
        cache = mb.get("_packed_cache")
        if cache is None or not cache.get("vids"):
            return None
        if cache.get("_hub_ready"):
            return cache

        from videntra.ranking.fast_reranker import compute_gallery_hubness_radii
        from videntra.ranking.vedje_reranker import l2_normalize_np

        fd_map = mb["frame_data"]
        starts = list(cache["reduce_starts"].tolist())
        n_rows = int(next(iter(cache[b].shape[0] for b in ("pe_bigg", "pe_l", "sig400") if b in cache), 0))
        lengths: list[int] = []
        for idx_s, st in enumerate(starts):
            nxt = starts[idx_s + 1] if (idx_s + 1) < len(starts) else n_rows
            lengths.append(max(0, int(nxt - st)))

        pts_list: list[np.ndarray] = []
        for cvid in cache["vids"]:
            fd_mb = fd_map.get(f"full::{cvid}") or fd_map.get(cvid) or {}
            pts_raw = fd_mb.get("pts_sec")
            pts_list.append(np.asarray([] if pts_raw is None else pts_raw, dtype=np.float64))

        frames_dict = {b: cache[b] for b in ("pe_bigg", "pe_l", "sig400") if b in cache}
        vid_means: dict[str, np.ndarray] = {}
        for b, f_mat in frames_dict.items():
            v_chunks = [l2_normalize_np(f_mat[st: st + ln].mean(axis=0)) for st, ln in zip(starts, lengths)]
            vid_means[b] = np.ascontiguousarray(np.vstack(v_chunks)) if v_chunks else np.zeros((0, 1), dtype=np.float32)

        hub_radii: dict[str, dict[str, np.ndarray]] = {}
        if self.query_bank_path is not None and self.query_bank_path.is_file():
            try:
                qb_npz = np.load(str(self.query_bank_path), allow_pickle=False)
                for b, f_mat in frames_dict.items():
                    q_key = next(
                        (k for k in (f"{b}_clauses", f"{b}_queries", b) if k in qb_npz.files),
                        None,
                    )
                    if q_key is not None and f_mat.shape[0] > 0:
                        hub_radii[b] = compute_gallery_hubness_radii(
                            f_mat, qb_npz[q_key], k_hub=20, tau=0.05
                        )
            except Exception as exc:
                self._degraded_channels["query_bank_hubness"] = str(exc)

        cache["vid_to_idx"] = {str(v): i for i, v in enumerate(cache["vids"])}
        cache["lengths"] = np.asarray(lengths, dtype=np.int64)
        cache["pts_list"] = pts_list
        cache["frames"] = frames_dict
        cache["vid_means"] = vid_means
        cache["hub_radii"] = hub_radii
        cache["_hub_ready"] = True
        return cache

    def _ensure_multibackbone_store(self) -> dict[str, Any] | None:
        """Lazily load optional precomputed 3-backbone feature shards (`pe_bigg`, `pe_l`, `sig400`)."""
        if self.multibackbone_features_dir is None:
            return None
        if self._mb_store is not None:
            return self._mb_store
        if self._mb_store_attempted:
            return None
        self._mb_store_attempted = True
        try:
            self._mb_store = self._load_mb_store_from_dir(self.multibackbone_features_dir)
            return self._mb_store
        except Exception as exc:
            self._degraded_channels["multibackbone_store"] = str(exc)
            logger.warning("Failed to load multibackbone features from %s: %s", self.multibackbone_features_dir, exc)
            return None

    def _ensure_multibackbone_dense128_store(self) -> dict[str, Any] | None:
        """Lazily load optional dense-128f 3-backbone shards for long-chain `K >= 4` grounding."""
        if self.multibackbone_dense128_dir is None:
            return None
        if self._mb_dense128_store is not None:
            return self._mb_dense128_store
        if self._mb_dense128_attempted:
            return None
        self._mb_dense128_attempted = True
        try:
            self._mb_dense128_store = self._load_mb_store_from_dir(
                self.multibackbone_dense128_dir,
                fallback_tvecs_dir=self.multibackbone_features_dir,
            )
            return self._mb_dense128_store
        except Exception as exc:
            self._degraded_channels["multibackbone_dense128_store"] = str(exc)
            logger.warning("Failed to load dense128 features from %s: %s", self.multibackbone_dense128_dir, exc)
            return None

    @staticmethod
    def _resolve_mb_clause_indices(mb: Mapping[str, Any], sub_clauses: Sequence[str]) -> tuple[list[int], list[str]]:
        """Map clause strings to row indices in the precomputed multi-backbone text store."""
        t_idxs: list[int] = []
        missing_clauses: list[str] = []
        for cl in sub_clauses:
            s_raw = str(cl).strip()
            ti = mb["tmap"].get(s_raw)
            if ti is None:
                ti = mb["norm_tmap"].get(mb["norm_fn"](s_raw))
            if ti is None and "alnum_tmap" in mb:
                ti = mb["alnum_tmap"].get(mb["alnum_fn"](s_raw))
            if ti is None:
                missing_clauses.append(s_raw)
            else:
                t_idxs.append(int(ti))
        return t_idxs, missing_clauses

    def _resolve_or_encode_mb_clauses(
        self,
        mb: Mapping[str, Any],
        sub_clauses: Sequence[str],
    ) -> tuple[dict[str, np.ndarray] | None, tuple[str, ...], bool]:
        """Resolve cached 3-BB clause vectors or fall back to online open-vocabulary encoding."""
        if not self.disable_mb_text_store_lookup:
            t_idxs, missing_clauses = self._resolve_mb_clause_indices(mb, sub_clauses)
            if not missing_clauses and len(t_idxs) >= 1:
                tvecs = mb.get("tvecs") or {}
                cl_embs = {b: tvecs[b][t_idxs] for b in ("pe_bigg", "pe_l", "sig400") if b in tvecs}
                if cl_embs:
                    return cl_embs, tuple(cl_embs.keys()), False
        if self.online_mb_text_encoder is not None and len(sub_clauses) >= 1:
            try:
                enc_map = self.online_mb_text_encoder.encode_clauses(sub_clauses)
            except Exception as exc:
                self._degraded_channels["online_mb_text_encode"] = str(exc)
                return None, (), False
            if enc_map:
                fd_map = mb.get("frame_data") or {}
                sample_fd = next(iter(fd_map.values()), {})
                valid_map = {
                    str(b): np.asarray(v, dtype=np.float32)
                    for b, v in enc_map.items()
                    if str(b) in sample_fd
                }
                if valid_map:
                    return valid_map, tuple(valid_map.keys()), True
        return None, (), False

    def _batch_localize_with_grounder_v2(
        self,
        cvids: Sequence[str],
        sub_clause_ids: Sequence[str],
        sub_clauses: Sequence[str],
        sub_clause_rels: Sequence[str],
        *,
        vpg_signals_out: dict[str, tuple[float, float]] | None = None,
        telemetry_list_out: list[dict[str, Any]] | None = None,
        grounder_traces_out: dict[str, dict[str, Any]] | None = None,
        rank_hints: Mapping[str, int] | None = None,
        stage_tag: str = "stage2",
        mb_store_override: Mapping[str, Any] | None = None,
        fallback_mb_store: Mapping[str, Any] | None = None,
        cl_embs_override: Mapping[str, np.ndarray] | None = None,
        active_backbones: Sequence[str] | None = None,
        seed_consensus_out: dict[str, np.ndarray] | None = None,
        extra_signals_out: dict[str, dict[str, float]] | None = None,
        event_signals_out: dict[str, dict[str, np.ndarray]] | None = None,
    ) -> dict[str, EventChainLocalizationResult]:
        """Batch-localize multiple candidate videos in one GPU pass via `JointVPGTransformerGrounder`."""
        if not cvids or len(sub_clauses) < 1 or self.multibackbone_features_dir is None:
            return {}
        grounder = self._ensure_grounder_v2()
        if grounder is None or not hasattr(grounder, "localize_batch_with_signals"):
            return {}
        mb = mb_store_override if mb_store_override is not None else self._ensure_multibackbone_store()
        if mb is None:
            return {}
        if cl_embs_override is not None:
            req_bbs = tuple(active_backbones) if active_backbones else tuple(cl_embs_override.keys())
            cl_embs_mb = {b: np.asarray(cl_embs_override[b], dtype=np.float32) for b in req_bbs if b in cl_embs_override}
        else:
            t_idxs, missing_clauses = self._resolve_mb_clause_indices(mb, sub_clauses)
            if missing_clauses or len(t_idxs) < 1:
                return {}
            req_bbs = tuple(active_backbones) if active_backbones else ("pe_bigg", "pe_l", "sig400")
            cl_embs_mb = {b: mb["tvecs"][b][t_idxs] for b in req_bbs if b in mb.get("tvecs", {})}
        if not cl_embs_mb:
            return {}
        eff_bbs = tuple(cl_embs_mb.keys())
        batch_items: list[dict[str, Any]] = []
        valid_vids: list[str] = []
        m_counts: list[int] = []
        density_tags: list[str] = []
        for cvid in cvids:
            fd_mb = mb["frame_data"].get(f"full::{cvid}") or mb["frame_data"].get(cvid)
            density_tag = "dense128" if (mb_store_override is not None and mb_store_override is not self._mb_store) else "48f"
            if fd_mb is None and fallback_mb_store is not None:
                fd_mb = fallback_mb_store["frame_data"].get(f"full::{cvid}") or fallback_mb_store["frame_data"].get(cvid)
                if fd_mb is not None:
                    density_tag = "48f_fallback"
            if fd_mb is None or len(fd_mb["pts_sec"]) < 8:
                continue
            ts_mb = fd_mb["pts_sec"].astype(np.float64)
            dur_mb = max(float(fd_mb.get("duration", 0.0)), float(ts_mb[-1]))
            batch_items.append({
                "timestamps_sec": ts_mb,
                "duration_sec": dur_mb,
                "frame_embeddings_by_backbone": {b: fd_mb[b] for b in eff_bbs if b in fd_mb},
                "frame_ordinals": fd_mb["ordinals"].tolist(),
            })
            valid_vids.append(str(cvid))
            m_counts.append(len(ts_mb))
            density_tags.append(density_tag)

        if not batch_items:
            return {}

        try:
            extra_batch: list[dict[str, float]] = []
            batch_out = grounder.localize_batch_with_signals(
                batch_items,
                cl_embs_mb,
                clause_ids=sub_clause_ids,
                clause_texts=sub_clauses,
                relations_to_prev=sub_clause_rels,
                extra_signals_out=extra_batch,
            )
        except Exception as exc:
            self._degraded_channels["grounder_mb_batch_infer"] = str(exc)
            return {}

        batch_cons_list = list(getattr(grounder, "last_batch_seed_consensus", []) or [])
        batch_ev_sig_list = list(getattr(grounder, "last_batch_event_signals", []) or [])
        out_map: dict[str, EventChainLocalizationResult] = {}
        for idx_v, (cvid, m_len, d_tag, (res_mb, v_match, sp_align)) in enumerate(zip(valid_vids, m_counts, density_tags, batch_out)):
            out_map[cvid] = res_mb
            if vpg_signals_out is not None:
                vpg_signals_out[cvid] = (float(v_match), float(sp_align))
            if seed_consensus_out is not None and idx_v < len(batch_cons_list):
                seed_consensus_out[cvid] = batch_cons_list[idx_v]
            if event_signals_out is not None and idx_v < len(batch_ev_sig_list):
                event_signals_out[cvid] = batch_ev_sig_list[idx_v]
            if extra_signals_out is not None and idx_v < len(extra_batch):
                extra_signals_out[cvid] = dict(extra_batch[idx_v])
            tel_entry = {
                "stage": stage_tag,
                "rank_hint": int(rank_hints[cvid]) if (rank_hints and cvid in rank_hints) else -1,
                "video_id": cvid,
                "backend": "multibackbone_3bb_vpg",
                "reason": "multibackbone_3bb_vpg_ok",
                "m_available": int(m_len),
                "m_used": int(m_len),
                "density_source": d_tag,
                "fallback_used": False,
                "n_clauses": len(sub_clauses),
                "vpg_vid_match": float(v_match),
                "vpg_span_align": float(sp_align),
            }
            if telemetry_list_out is not None:
                telemetry_list_out.append(tel_entry)
            if grounder_traces_out is not None:
                grounder_traces_out[cvid] = {
                    "video_id": cvid,
                    "backend": "multibackbone_3bb_vpg",
                    "backend_reason": "multibackbone_3bb_vpg_ok",
                    "m_available": int(m_len),
                    "m_used": int(m_len),
                    "density_source": d_tag,
                    "fallback_used": False,
                    "n_clauses": len(sub_clauses),
                    "vpg_vid_match": float(v_match),
                    "vpg_span_align": float(sp_align),
                }
        return out_map

    @staticmethod
    def _select_matching_frame_data(
        cvid: str,
        event_sigs_map: Mapping[str, Mapping[str, np.ndarray]],
        mb48: Mapping[str, Any],
        mb128: Mapping[str, Any] | None,
    ) -> Mapping[str, Any] | None:
        """Select the 48f or 128f frame_data entry whose grid length matches `event_sigs_map[cvid]`."""
        fd_128 = (
            (mb128["frame_data"].get(f"full::{cvid}") or mb128["frame_data"].get(cvid))
            if mb128 is not None
            else None
        )
        fd_48 = mb48["frame_data"].get(f"full::{cvid}") or mb48["frame_data"].get(cvid)
        ev_sig = event_sigs_map.get(cvid) or {}
        ps = ev_sig.get("p_start_global")
        if ps is not None and getattr(ps, "ndim", 0) >= 2:
            sig_m = int(ps.shape[1])
            if fd_128 is not None and len(fd_128.get("pts_sec", ())) == sig_m:
                return fd_128
            if fd_48 is not None and len(fd_48.get("pts_sec", ())) == sig_m:
                return fd_48
        return fd_128 if fd_128 is not None else fd_48

    @staticmethod
    def _build_reloc_payload_from_frame_data(
        *,
        fd: Mapping[str, Any],
        chain: EventChainLocalizationResult,
        ev_sig: Mapping[str, Any],
        cl_embs_mb: Mapping[str, np.ndarray],
        active_bbs: Sequence[str],
        sub_clause_rels: Sequence[str],
        duration_sec: float,
    ) -> dict[str, Any] | None:
        """Assemble and canonicalize a relocalization/capture payload onto unique decoded PTS ledger."""
        ts = np.asarray(fd["pts_sec"], dtype=np.float64)
        bb_curves: dict[str, np.ndarray] = {}
        sim_sum = None
        f_embs_used: dict[str, np.ndarray] = {}
        for b in active_bbs:
            if b in fd and b in cl_embs_mb:
                fe = np.asarray(fd[b], dtype=np.float32)
                f_embs_used[b] = fe
                fe_n = fe / np.maximum(1e-6, np.linalg.norm(fe, axis=-1, keepdims=True))
                ce_n = np.asarray(cl_embs_mb[b], dtype=np.float32)
                ce_n = ce_n / np.maximum(1e-6, np.linalg.norm(ce_n, axis=-1, keepdims=True))
                sb = (ce_n @ fe_n.T).astype(np.float64)
                bb_curves[b] = sb
                sim_sum = sb if sim_sum is None else (sim_sum + sb)
        if sim_sum is None or not bb_curves:
            return None
        f_rep = f_embs_used["sig400"] if "sig400" in f_embs_used else next(iter(f_embs_used.values()))
        raw_entry: dict[str, Any] = {
            "base_spans": np.array([[sp.start_sec, sp.end_sec] for sp in chain.spans], dtype=np.float64),
            "dense_curve": sim_sum / float(len(bb_curves)),
            "bb_curves": bb_curves,
            "frame_embeddings": f_rep,
            "timestamps_sec": ts,
            "duration_sec": float(duration_sec),
            "relations_to_prev": list(sub_clause_rels),
            "seed_spans": ev_sig.get("seed_spans"),
            "p_start_global": ev_sig.get("p_start_global"),
            "p_end_global": ev_sig.get("p_end_global"),
            "inside_probs": ev_sig.get("inside_probs"),
        }
        return canonicalize_captured_frame_ledger(raw_entry, frame_ordinals=fd.get("ordinals"))

    def _apply_selective_relocalization_to_chains(
        self,
        *,
        vpg_chains: dict[str, EventChainLocalizationResult],
        event_sigs_map: Mapping[str, Mapping[str, np.ndarray]],
        vpg_signals: dict[str, tuple[float, float]],
        cand_vids: Sequence[str],
        sub_clauses: Sequence[str],
        sub_clause_rels: Sequence[str],
        cl_embs_mb: Mapping[str, np.ndarray],
        active_bbs: Sequence[str],
        mb48: Mapping[str, Any],
        mb128: Mapping[str, Any] | None,
    ) -> None:
        """Apply opt-in Phase 4 Uncertainty-Guided Selective Re-localization to top-N chains."""
        from videntra.localization.selective_relocalization import (
            CandidateSpanQualityScorer,
            EventUncertaintyEstimator,
            selective_relocalize_chain,
        )
        from videntra.localization.vpg_transformer import JointVPGTransformerGrounder

        cfg = self.selective_reloc_config or {}
        top_n = max(1, int(cfg.get("top_n_videos", 5)))
        mode = str(cfg.get("mode", "full_selective"))
        u_mode = str(cfg.get("uncertainty_mode", "standardized_z"))
        u_path = str(cfg.get("uncertainty_model_path") or "")
        u_cal = dict(cfg.get("uncertainty_calibrator") or {})
        u_sig = (u_mode, u_path, tuple(sorted((str(k), float(v)) if isinstance(v, (int, float)) else (str(k), str(v)) for k, v in u_cal.items())))
        c_mode = str(cfg.get("scorer_mode", "training_free"))
        c_path = str(cfg.get("candidate_model_path") or "")
        c_schema = str(cfg.get("candidate_feature_schema", "legacy"))
        c_sig = (c_mode, c_path, c_schema)
        if self._selective_u_est is None or getattr(self, "_selective_u_sig", None) != u_sig:
            self._selective_u_est = EventUncertaintyEstimator(
                mode=u_mode,
                booster_path=cfg.get("uncertainty_model_path"),
                calibrator=cfg.get("uncertainty_calibrator"),
            )
            self._selective_u_sig = u_sig
        if self._selective_c_scorer is None or getattr(self, "_selective_c_sig", None) != c_sig:
            self._selective_c_scorer = CandidateSpanQualityScorer(
                mode=c_mode,
                booster_path=cfg.get("candidate_model_path"),
                feature_schema=c_schema,
            )
            self._selective_c_sig = c_sig

        use_ot_cands = bool(cfg.get("use_ot_candidates", False))
        use_ot_feats = cfg.get("use_ot_features")
        reloc_stats: dict[str, Any] = {
            "videos_processed": 0,
            "videos_relocated": 0,
            "events_relocated": 0,
            "videos_prediction_changed": 0,
            "use_ot_candidates": use_ot_cands,
            "use_ot_features": use_ot_feats,
            "ot_flag_true_calls": 0,
            "ot_generator_calls": 0,
            "ot_unique_proposals_added": 0,
            "ot_proposals_selected": 0,
            "ot_videos_changed": 0,
        }
        for cvid in list(cand_vids)[:top_n]:
            chain = vpg_chains.get(cvid)
            if chain is None or not chain.spans:
                continue
            fd = self._select_matching_frame_data(cvid, event_sigs_map, mb48, mb128)
            if fd is None or "pts_sec" not in fd:
                continue
            ts_raw = np.asarray(fd["pts_sec"], dtype=np.float64)
            dur = float(self.video_durations.get(cvid, fd.get("duration", ts_raw[-1] if ts_raw.size else 60.0)))
            ev_sig = event_sigs_map.get(cvid) or {}
            payload = self._build_reloc_payload_from_frame_data(
                fd=fd,
                chain=chain,
                ev_sig=ev_sig,
                cl_embs_mb=cl_embs_mb,
                active_bbs=active_bbs,
                sub_clause_rels=sub_clause_rels,
                duration_sec=dur,
            )
            if payload is None:
                continue

            if use_ot_cands:
                reloc_stats["ot_flag_true_calls"] += 1
            new_spans, meta = selective_relocalize_chain(
                base_spans=payload["base_spans"],
                dense_curve=payload["dense_curve"],
                frame_embeddings=payload["frame_embeddings"],
                timestamps_sec=payload["timestamps_sec"],
                duration_sec=payload["duration_sec"],
                relations_to_prev=payload["relations_to_prev"],
                seed_spans=payload.get("seed_spans"),
                p_start_global=payload.get("p_start_global"),
                p_end_global=payload.get("p_end_global"),
                inside_probs=payload.get("inside_probs"),
                backbone_curves=payload.get("bb_curves"),
                uncertainty_estimator=self._selective_u_est,
                candidate_scorer=self._selective_c_scorer,
                mode=mode,
                max_events_to_refine=int(cfg.get("max_events_to_refine", 2)),
                uncertainty_thresh=float(cfg.get("uncertainty_thresh", 0.35)),
                delta_accept=float(cfg.get("delta_accept", 0.06)),
                anchor_weight=float(cfg.get("anchor_weight", 0.20)),
                use_chain_dp=bool(cfg.get("use_chain_dp", True)),
                budget_strategy=str(cfg.get("budget_strategy", "fixed")),
                budget_alpha=float(cfg.get("budget_alpha", 0.5)),
                uncertainty_mass_target=float(cfg.get("uncertainty_mass_target", 1.5)),
                strict_overlap_penalty=float(cfg.get("strict_overlap_penalty", 0.0)),
                use_ot_candidates=use_ot_cands,
                use_ot_features=use_ot_feats,
            )
            reloc_stats["videos_processed"] += 1
            ot_tel = meta.get("ot_telemetry") or {}
            reloc_stats["ot_generator_calls"] += int(ot_tel.get("ot_generator_calls", 0))
            reloc_stats["ot_unique_proposals_added"] += int(ot_tel.get("ot_unique_proposals_added", 0))
            reloc_stats["ot_proposals_selected"] += int(ot_tel.get("ot_proposals_selected", 0))
            if ot_tel.get("ot_prediction_changed"):
                reloc_stats["ot_videos_changed"] += 1
            if meta.get("applied"):
                reloc_stats["videos_relocated"] += 1
                reloc_stats["videos_prediction_changed"] += 1
                reloc_stats["events_relocated"] += int(meta.get("n_relocated", 0))
                ts = np.asarray(payload["timestamps_sec"], dtype=np.float64)
                f_ords = payload.get("frame_ordinals")
                if f_ords is None:
                    f_ords = fd.get("ordinals")
                updated_objs = []
                for idx_sp, sp_old in enumerate(chain.spans):
                    ns = float(new_spans[idx_sp, 0])
                    ne = float(new_spans[idx_sp, 1])
                    mid = 0.5 * (ns + ne)
                    a_idx = int(np.argmin(np.abs(ts - ns))) if ts.size else sp_old.anchor_index
                    b_idx = int(np.argmin(np.abs(ts - ne))) if ts.size else sp_old.anchor_index
                    anc_idx = int(np.argmin(np.abs(ts - mid))) if ts.size else sp_old.anchor_index
                    b_idx = max(a_idx, b_idx)
                    s_ord = int(f_ords[a_idx]) if (f_ords is not None and a_idx < len(f_ords)) else sp_old.start_frame_index
                    e_ord = int(f_ords[b_idx]) if (f_ords is not None and b_idx < len(f_ords)) else sp_old.end_frame_index
                    updated_objs.append(
                        dataclass_replace(
                            sp_old,
                            start_sec=round(ns, 4),
                            end_sec=round(ne, 4),
                            anchor_index=anc_idx,
                            anchor_sec=round(float(ts[anc_idx]) if ts.size else mid, 4),
                            start_frame_index=s_ord,
                            end_frame_index=e_ord,
                        )
                    )
                vpg_chains[cvid] = dataclass_replace(
                    chain,
                    spans=tuple(updated_objs),
                    overall_start_sec=min(s.start_sec for s in updated_objs),
                    overall_end_sec=max(s.end_sec for s in updated_objs),
                )
                if cvid in vpg_signals:
                    vmask = payload.get("valid_frame_mask")
                    f_embs_valid = {
                        b: (
                            np.asarray(fd[b], dtype=np.float32)[vmask]
                            if (vmask is not None and len(vmask) == len(fd[b]))
                            else np.asarray(fd[b], dtype=np.float32)
                        )
                        for b in active_bbs
                        if b in fd
                    }
                    sa_new = JointVPGTransformerGrounder._compute_span_align_score(
                        ts,
                        tuple(updated_objs),
                        f_embs_valid,
                        cl_embs_mb,
                        tuple(active_bbs),
                    )
                    vpg_signals[cvid] = (vpg_signals[cvid][0], float(sa_new))
        self._last_selective_reloc_stats = reloc_stats
        return reloc_stats

    def _ensure_hubcal_arrays_for_cache(
        self,
        cache: Mapping[str, Any],
        eff_bbs: Sequence[str],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        """Load & cache flat train-only frame hubness `(mu, sigma)` arrays aligned to `cache` rows."""
        if not self.enable_train_only_hubcal:
            return None
        if self.hubcal_stats_path is None or not self.hubcal_stats_path.is_file():
            self._degraded_channels["train_only_hubcal"] = f"missing_stats:{self.hubcal_stats_path}"
            logger.warning("Train-only hubcal enabled but stats file is missing: %s (falling back to raw)", self.hubcal_stats_path)
            return None

        n_rows = int(cache[eff_bbs[0]].shape[0])
        vids_sig = tuple(cache["vids"]) if len(cache["vids"]) <= 64 else (len(cache["vids"]), cache["vids"][0], cache["vids"][-1])
        ckey = (str(self.hubcal_stats_path), n_rows, vids_sig, tuple(eff_bbs))
        if ckey in self._hubcal_cache:
            return self._hubcal_cache[ckey]

        from videntra.retrieval.hubcal_alignment import load_per_backbone_hubness_stats

        try:
            stats_by_bb = load_per_backbone_hubness_stats(self.hubcal_stats_path)
            with np.load(str(self.hubcal_stats_path), allow_pickle=False) as z:
                saved_vids = [str(x) for x in z["video_ids"].tolist()] if "video_ids" in z.files else None
            vid_to_row = {v: i for i, v in enumerate(saved_vids)} if saved_vids is not None else None
            starts = cache["reduce_starts"]
            ends = cache["vid_ends"]
            aligned: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for b in eff_bbs:
                st_b = stats_by_bb.get(b)
                if st_b is None:
                    raise KeyError(f"missing backbone {b} in {self.hubcal_stats_path}")
                if st_b.mu.ndim == 1 and st_b.mu.shape[0] == n_rows:
                    mu_flat = np.ascontiguousarray(st_b.mu, dtype=np.float32)
                    sd_flat = np.ascontiguousarray(np.maximum(st_b.eps, st_b.sigma), dtype=np.float32)
                elif st_b.mu.ndim == 2 and vid_to_row is not None:
                    mu_flat = np.empty((n_rows,), dtype=np.float32)
                    sd_flat = np.empty((n_rows,), dtype=np.float32)
                    for cvid, s0, e0 in zip(cache["vids"], starts.tolist(), ends.tolist()):
                        if cvid not in vid_to_row:
                            raise KeyError(f"video_id {cvid} missing from hubcal stats")
                        ri = vid_to_row[cvid]
                        ln = int(e0 - s0)
                        if ln > st_b.mu.shape[1]:
                            raise ValueError(f"video {cvid} len {ln} > stats width {st_b.mu.shape[1]}")
                        mu_flat[s0:e0] = st_b.mu[ri, :ln]
                        sd_flat[s0:e0] = np.maximum(st_b.eps, st_b.sigma[ri, :ln])
                elif st_b.mu.ndim == 2 and st_b.mu.size == n_rows:
                    mu_flat = np.ascontiguousarray(st_b.mu.reshape(-1), dtype=np.float32)
                    sd_flat = np.ascontiguousarray(np.maximum(st_b.eps, st_b.sigma.reshape(-1)), dtype=np.float32)
                else:
                    raise ValueError(f"hubcal shape mismatch for {b}: {st_b.mu.shape} vs n_rows={n_rows}")
                if not (np.all(np.isfinite(mu_flat)) and np.all(np.isfinite(sd_flat))):
                    raise ValueError(f"non-finite hubcal stats for {b}")
                aligned[b] = (mu_flat, sd_flat)
            self._hubcal_cache[ckey] = aligned
            return aligned
        except ValueError as exc:
            if "Zero-leakage" in str(exc):
                raise
            self._degraded_channels["train_only_hubcal"] = str(exc)
            logger.warning("Train-only hubcal alignment failed (%s); falling back to raw scores", exc)
            self._hubcal_cache[ckey] = None
            return None
        except Exception as exc:
            self._degraded_channels["train_only_hubcal"] = str(exc)
            logger.warning("Train-only hubcal load failed (%s); falling back to raw scores", exc)
            self._hubcal_cache[ckey] = None
            return None

    def _shortlist_3bb_candidates(
        self,
        mb: Mapping[str, Any],
        t_idxs: Sequence[int],
        filters: dict[str, Any] | None,
        *,
        cl_embs_override: Mapping[str, np.ndarray] | None = None,
        active_backbones: Sequence[str] | None = None,
        top_k: int = 24,
        prefilter_top_k: int = 600,
        prefilter_min_videos: int = 5000,
    ) -> list[tuple[str, float]]:
        """Score videos via vectorized multi-backbone frame-to-clause cosine similarity (<2ms)."""
        if not t_idxs and not cl_embs_override:
            return []
        fd_map = mb["frame_data"]
        cache = mb.get("_packed_cache")
        if cache is None or cache.get("n_entries") != len(fd_map) or "vid_means" not in cache:
            vids_list: list[str] = []
            reduce_starts: list[int] = []
            vid_ends: list[int] = []
            pb_chunks: list[np.ndarray] = []
            pl_chunks: list[np.ndarray] = []
            sg_chunks: list[np.ndarray] = []
            pb_means: list[np.ndarray] = []
            pl_means: list[np.ndarray] = []
            sg_means: list[np.ndarray] = []
            cur_row = 0
            seen_cvids: set[str] = set()
            for vkey, fd_mb in fd_map.items():
                cvid = vkey[6:] if vkey.startswith("full::") else vkey
                if cvid in seen_cvids:
                    continue
                pts = fd_mb.get("pts_sec")
                if pts is None or len(pts) < 1:
                    continue
                seen_cvids.add(cvid)
                vids_list.append(cvid)
                reduce_starts.append(cur_row)
                m_f = len(pts)
                for chunk_list, mean_list, key_b in (
                    (pb_chunks, pb_means, "pe_bigg"),
                    (pl_chunks, pl_means, "pe_l"),
                    (sg_chunks, sg_means, "sig400"),
                ):
                    arr = np.asarray(fd_mb[key_b], dtype=np.float32)
                    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
                    normed = arr / norms
                    chunk_list.append(normed)
                    vm = np.mean(normed, axis=0)
                    vm_n = float(np.linalg.norm(vm))
                    mean_list.append((vm / vm_n) if vm_n > 1e-8 else vm)
                cur_row += m_f
                vid_ends.append(cur_row)
            cache = {
                "n_entries": len(fd_map),
                "vids": vids_list,
                "reduce_starts": np.asarray(reduce_starts, dtype=np.int64),
                "vid_ends": np.asarray(vid_ends, dtype=np.int64),
                "pe_bigg": np.ascontiguousarray(np.vstack(pb_chunks)) if pb_chunks else np.zeros((0, 1), dtype=np.float32),
                "pe_l": np.ascontiguousarray(np.vstack(pl_chunks)) if pl_chunks else np.zeros((0, 1), dtype=np.float32),
                "sig400": np.ascontiguousarray(np.vstack(sg_chunks)) if sg_chunks else np.zeros((0, 1), dtype=np.float32),
                "vid_means": {
                    "pe_bigg": np.ascontiguousarray(np.vstack(pb_means)) if pb_means else np.zeros((0, 1), dtype=np.float32),
                    "pe_l": np.ascontiguousarray(np.vstack(pl_means)) if pl_means else np.zeros((0, 1), dtype=np.float32),
                    "sig400": np.ascontiguousarray(np.vstack(sg_means)) if sg_means else np.zeros((0, 1), dtype=np.float32),
                },
            }
            if isinstance(mb, dict):
                mb["_packed_cache"] = cache

        if not cache["vids"]:
            return []
        req_bbs = tuple(active_backbones) if active_backbones else ("pe_bigg", "pe_l", "sig400")
        if cl_embs_override is not None:
            eff_bbs = [b for b in req_bbs if b in cl_embs_override and b in cache]
            n_q = int(cl_embs_override[eff_bbs[0]].shape[0]) if eff_bbs else 0
        else:
            tvecs = mb.get("tvecs") or {}
            eff_bbs = [b for b in req_bbs if b in tvecs and b in cache]
            n_q = len(t_idxs)
        if not eff_bbs or n_q == 0:
            return []

        t_idx_list = [int(i) for i in t_idxs]
        q_norm_by_b: dict[str, np.ndarray] = {}
        for b in eff_bbs:
            q_src = cl_embs_override[b] if cl_embs_override is not None else mb["tvecs"][b][t_idx_list]
            q_b = np.atleast_2d(np.asarray(q_src, dtype=np.float32))
            q_b = q_b / np.maximum(np.linalg.norm(q_b, axis=1, keepdims=True), 1e-8)
            q_norm_by_b[b] = q_b

        inv_b = np.float32(1.0 / float(len(eff_bbs)))
        hubcal_arrays = self._ensure_hubcal_arrays_for_cache(cache, eff_bbs) if self.enable_train_only_hubcal else None
        enforce_kf_gallery = bool(self.video_keyframes)
        n_vids = len(cache["vids"])
        eff_pre_k = max(int(top_k), int(prefilter_top_k))
        if n_vids > int(prefilter_min_videos) and n_vids > eff_pre_k:
            c_sum = np.zeros((n_vids, n_q), dtype=np.float32)
            for b in eff_bbs:
                c_sum += cache["vid_means"][b] @ q_norm_by_b[b].T
            c_mean = c_sum * inv_b
            c_scores = 0.70 * c_mean.mean(axis=1) + 0.30 * c_mean.min(axis=1)
            if enforce_kf_gallery:
                allowed = np.array([cv in self.video_keyframes for cv in cache["vids"]], dtype=bool)
                c_scores = np.where(allowed, c_scores, -1e9)
            sel_idx = np.sort(np.argpartition(-c_scores, eff_pre_k - 1)[:eff_pre_k])
            sel_starts = cache["reduce_starts"][sel_idx]
            sel_ends = cache["vid_ends"][sel_idx]
            lengths = sel_ends - sel_starts
            row_idx = np.concatenate([np.arange(int(s), int(e), dtype=np.int64) for s, e in zip(sel_starts, sel_ends)])
            local_starts = np.empty(len(lengths), dtype=np.int64)
            local_starts[0] = 0
            if len(lengths) > 1:
                local_starts[1:] = np.cumsum(lengths[:-1], dtype=np.int64)
            if hubcal_arrays is not None:
                from videntra.retrieval.hubcal_alignment import blend_raw_and_hubcal_scores

                vid_scores_acc = np.zeros((len(lengths),), dtype=np.float64)
                for b in eff_bbs:
                    raw_b = cache[b][row_idx] @ q_norm_by_b[b].T
                    mu_b, sd_b = hubcal_arrays[b]
                    cal_b = (raw_b - mu_b[row_idx, None]) / sd_b[row_idx, None]
                    r_max = np.maximum.reduceat(raw_b, local_starts, axis=0)
                    c_max = np.maximum.reduceat(cal_b, local_starts, axis=0)
                    r_v = 0.70 * r_max.mean(axis=1) + 0.30 * r_max.min(axis=1)
                    c_v = 0.70 * c_max.mean(axis=1) + 0.30 * c_max.min(axis=1)
                    vid_scores_acc += float(inv_b) * blend_raw_and_hubcal_scores(r_v, c_v, alpha=self.hubcal_alpha)
                vid_scores = vid_scores_acc
            else:
                s_sum = np.zeros((int(row_idx.size), n_q), dtype=np.float32)
                for b in eff_bbs:
                    s_sum += cache[b][row_idx] @ q_norm_by_b[b].T
                vid_clause_max = np.maximum.reduceat(s_sum * inv_b, local_starts, axis=0)
                vid_scores = 0.70 * vid_clause_max.mean(axis=1) + 0.30 * vid_clause_max.min(axis=1)
            cand_vids_iter = [cache["vids"][int(i)] for i in sel_idx]
            cache["_last_used_centroid_prefilter"] = True
        else:
            if hubcal_arrays is not None:
                from videntra.retrieval.hubcal_alignment import blend_raw_and_hubcal_scores

                vid_scores_acc = np.zeros((n_vids,), dtype=np.float64)
                r_starts = cache["reduce_starts"]
                for b in eff_bbs:
                    raw_b = cache[b] @ q_norm_by_b[b].T
                    mu_b, sd_b = hubcal_arrays[b]
                    cal_b = (raw_b - mu_b[:, None]) / sd_b[:, None]
                    r_max = np.maximum.reduceat(raw_b, r_starts, axis=0)
                    c_max = np.maximum.reduceat(cal_b, r_starts, axis=0)
                    r_v = 0.70 * r_max.mean(axis=1) + 0.30 * r_max.min(axis=1)
                    c_v = 0.70 * c_max.mean(axis=1) + 0.30 * c_max.min(axis=1)
                    vid_scores_acc += float(inv_b) * blend_raw_and_hubcal_scores(r_v, c_v, alpha=self.hubcal_alpha)
                vid_scores = vid_scores_acc
            else:
                n_rows = int(cache[eff_bbs[0]].shape[0])
                s_sum = np.zeros((n_rows, n_q), dtype=np.float32)
                for b in eff_bbs:
                    s_sum += cache[b] @ q_norm_by_b[b].T
                s_mean = s_sum * inv_b
                vid_clause_max = np.maximum.reduceat(s_mean, cache["reduce_starts"], axis=0)
                vid_scores = 0.70 * vid_clause_max.mean(axis=1) + 0.30 * vid_clause_max.min(axis=1)
            cand_vids_iter = cache["vids"]
            cache["_last_used_centroid_prefilter"] = False

        scored: list[tuple[str, float]] = []
        for cvid, sc in zip(cand_vids_iter, vid_scores.tolist()):
            if enforce_kf_gallery and cvid not in self.video_keyframes:
                continue
            if not self._video_passes_filters(cvid, filters):
                continue
            scored.append((cvid, float(sc)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[: max(1, int(top_k))]

    def _query_lexical_candidates_for_lean(
        self,
        query: str,
        routing_plan: ModalityRoutingPlan | None,
        filters: dict[str, Any] | None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
        """Query OCR/ASR FTS5 (and E5 when explicit intent exists) for Lean VPG Cascade."""
        return _query_lexical_candidates_for_lean_impl(self, query, routing_plan, filters)

    def _apply_vlm_reranker(
        self,
        query: str,
        final_results: list[RankedMoment],
        cand_moments: list[RankedMoment],
        video_event_chains: Mapping[str, EventChainLocalizationResult],
        ablation_config: str,
    ) -> tuple[list[RankedMoment], list[RankedMoment], dict[str, Any]]:
        """Run optional margin-gated VLM reranking with weakest-event storyboard focus."""
        vlm_rerank_stats: dict[str, Any] = {"enabled": False, "applied": False}
        if not (
            self.vlm_reranker is not None
            and self.vlm_reranker.enabled
            and ablation_config not in ("A0", "A1", "A2")
            and len(final_results) >= 2
        ):
            return final_results, cand_moments, vlm_rerank_stats

        ordered_vid_scores: list[tuple[str, float]] = []
        seen_vlm_vids: set[str] = set()
        for mom in final_results:
            vid_s = str(mom.video_id)
            if vid_s not in seen_vlm_vids:
                seen_vlm_vids.add(vid_s)
                ordered_vid_scores.append((vid_s, float(mom.ranking_score)))

        k_lim = max(2, int(self.vlm_reranker.fusion_config.top_k_rerank))
        head_vids = [v for v, _ in ordered_vid_scores[:k_lim]]
        vid_paths: dict[str, Path] = {}
        if self.db_conn is not None and head_vids:
            placeholders = ",".join("?" for _ in head_vids)
            for row_vid, row_fp in self.db_conn.execute(
                f"SELECT video_id, file_path FROM Videos WHERE video_id IN ({placeholders});",
                head_vids,
            ).fetchall():
                if row_fp:
                    vid_paths[str(row_vid)] = Path(str(row_fp))

        focus_intervals_by_id: dict[str, list[tuple[float, float]]] = {}
        focus_weights_by_id: dict[str, list[float]] = {}
        keyframes_by_id: dict[str, list[dict[str, Any]]] = {}
        for vid_s in head_vids:
            chain_v = video_event_chains.get(vid_s)
            if chain_v is not None and chain_v.spans:
                focus_intervals_by_id[vid_s] = [(float(sp.start_sec), float(sp.end_sec)) for sp in chain_v.spans]
                if len(chain_v.spans) > 1:
                    raw_w = [max(0.25, 1.0 - max(0.0, min(1.0, float(sp.score)))) for sp in chain_v.spans]
                    if max(raw_w) > min(raw_w) + 1e-4:
                        focus_weights_by_id[vid_s] = raw_w
            kfs_v: list[dict[str, Any]] = []
            for kf in self.video_keyframes.get(vid_s, ()):
                fid = int(kf["faiss_id"])
                kinfo = self.keyframe_map.get(fid, {})
                kp = kinfo.get("keyframe_path") or kf.get("keyframe_path") or ""
                if kp:
                    kfs_v.append({
                        "pts_time": kf.get("pts_time"),
                        "source_frame_index": kf.get("source_frame_index"),
                        "keyframe_path": kp,
                    })
            if kfs_v:
                keyframes_by_id[vid_s] = kfs_v

        new_vid_order, vlm_rerank_stats = self.vlm_reranker.rerank_video_scores(
            query,
            ordered_vid_scores,
            vid_paths,
            focus_intervals_by_id=focus_intervals_by_id or None,
            focus_weights_by_id=focus_weights_by_id or None,
            keyframes_by_id=keyframes_by_id or None,
        )
        out_final = list(final_results)
        out_cand = list(cand_moments)
        if vlm_rerank_stats.get("applied"):
            k_rerank = max(2, int(vlm_rerank_stats.get("top_k_rerank") or self.vlm_reranker.fusion_config.top_k_rerank))
            reranked_head = [str(v) for v in new_vid_order[: min(len(new_vid_order), k_rerank)]]
            head_set = set(reranked_head)
            tail_max = max(
                [float(m.ranking_score) for m in final_results if str(m.video_id) not in head_set]
                + [float(m.ranking_score) for m in cand_moments if str(m.video_id) not in head_set],
                default=0.0,
            )
            pre_head_max = max(
                [float(m.ranking_score) for m in final_results if str(m.video_id) in head_set],
                default=tail_max,
            )
            step_delta = 0.05
            ceiling_score = max(tail_max + step_delta * len(reranked_head), pre_head_max + 0.01)
            post_vlm_score_by_vid = {
                vid_s: round(ceiling_score - rank_i * step_delta, 5)
                for rank_i, vid_s in enumerate(reranked_head)
            }

            def _rewrite_moments_post_vlm(seq: Sequence[RankedMoment]) -> list[RankedMoment]:
                out_seq: list[RankedMoment] = []
                for m in seq:
                    vid_s = str(m.video_id)
                    if vid_s in post_vlm_score_by_vid:
                        base_vlm_sc = post_vlm_score_by_vid[vid_s]
                        is_sec = "+multi_window" in str(m.match_status)
                        adj_sc = round(base_vlm_sc - (1e-4 if is_sec else 0.0), 5)
                        out_seq.append(dataclass_replace(m, ranking_score=adj_sc, score_type="vlm_reranked"))
                    else:
                        out_seq.append(m)
                out_seq.sort(key=lambda m: (-float(m.ranking_score), str(m.video_id), float(m.moment_start_seconds)))
                return out_seq

            out_final = _rewrite_moments_post_vlm(final_results)
            out_cand = _rewrite_moments_post_vlm(cand_moments)

        if self.vlm_refine_weakest and out_final and out_final[0].event_spans:
            top_mom = out_final[0]
            t_vid = str(top_mom.video_id)
            t_vpath = vid_paths.get(t_vid)
            if t_vpath is None and self.db_conn is not None:
                row_fp = self.db_conn.execute(
                    "SELECT file_path FROM Videos WHERE video_id = ?;", (t_vid,)
                ).fetchone()
                if row_fp and row_fp[0]:
                    t_vpath = Path(str(row_fp[0]))
            t_kfs = keyframes_by_id.get(t_vid)
            if t_kfs is None:
                t_kfs = [
                    {
                        "pts_time": kf.get("pts_time"),
                        "source_frame_index": kf.get("source_frame_index"),
                        "keyframe_path": self.keyframe_map.get(int(kf["faiss_id"]), {}).get("keyframe_path") or kf.get("keyframe_path") or "",
                    }
                    for kf in self.video_keyframes.get(t_vid, ())
                    if (self.keyframe_map.get(int(kf["faiss_id"]), {}).get("keyframe_path") or kf.get("keyframe_path"))
                ]
            ref_spans, ref_info = self.vlm_reranker.refine_event_chain_boundaries(
                top_mom.event_spans,
                video_path=t_vpath,
                duration_sec=float(self.video_durations.get(t_vid, 60.0)),
                keyframe_entries=t_kfs or None,
            )
            vlm_rerank_stats["boundary_refinement"] = ref_info
            if ref_info.get("applied"):
                new_s = round(min(float(sp["start_sec"]) for sp in ref_spans), 2)
                new_e = round(max(float(sp["end_sec"]) for sp in ref_spans), 2)
                upd_mom = dataclass_replace(
                    top_mom,
                    moment_start_seconds=new_s,
                    moment_end_seconds=new_e,
                    event_spans=tuple(dict(sp) for sp in ref_spans),
                )
                out_final[0] = upd_mom
                out_cand = [
                    upd_mom if (m.moment_id == top_mom.moment_id and m.video_id == top_mom.video_id) else m
                    for m in out_cand
                ]

        return out_final, out_cand, vlm_rerank_stats

    @staticmethod
    def _normalize_temporal_operator(op: str | None) -> str:
        """Normalize temporal predicate operator into canonical grounder vocabulary."""
        return normalize_temporal_operator(op)

    @classmethod
    def _extract_event_chain_from_plan(
        cls,
        query: str,
        routing_plan: ModalityRoutingPlan | None,
        *,
        ablation_config: str = "A5",
    ) -> tuple[list[EventClause], list[dict[str, Any]], str]:
        """Extract one authoritative `(event_chain, temporal_edges, source)` from routing_plan or rules."""
        return extract_event_chain_from_plan(query, routing_plan, ablation_config=ablation_config)

    def _run_lean_vpg_cascade(
        self,
        *,
        query: str,
        top_k: int,
        ranking_mode: str,
        filters: dict[str, Any] | None,
        ablation_config: str,
        routing_plan: ModalityRoutingPlan | None,
        modality_intent: str,
        sub_clauses: Sequence[str],
        sub_clause_ids: Sequence[str],
        sub_clause_rels: Sequence[str],
        temporal_edges: Sequence[Mapping[str, Any]] = (),
        event_chain_source: str = "rule_event_chain",
        fallback_reason_out: list[str] | None = None,
        primary_q_864_mat: np.ndarray | None,
        t_start: float,
        t_parse_end: float,
        t_encode_end: float,
        stage_callback: Callable[[str, dict[str, Any]], None] | None = None,
        diversity_lambda: float | None = None,
        lazy_864_fn: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
        ground_full_top_k: bool | None = None,
    ) -> list[RankedMoment] | None:
        """Delegate lean 3-stage VPG cascade to ``videntra.pipelines.lean_cascade``."""
        from videntra.pipelines.context import LeanCascadeConfig, LeanCascadeDeps

        cfg = LeanCascadeConfig(
            enable_grounder_v2=self.enable_grounder_v2,
            multibackbone_features_dir=self.multibackbone_features_dir,
            defer_768_encode_mode=self.defer_768_encode_mode,
            coarse_to_fine_top_k=self.coarse_to_fine_top_k,
            c2f_multiscale_fusion=self.c2f_multiscale_fusion,
            c2f_base_fine_weight=self.c2f_base_fine_weight,
            c2f_fusion_temp=self.c2f_fusion_temp,
            c2f_k4_fine_bonus=self.c2f_k4_fine_bonus,
            fast_reranker_mode=self.fast_reranker_mode,
            fast_reranker_dir=self.fast_reranker_dir,
            grounder_vpg_alpha=self.grounder_vpg_alpha,
            grounder_vpg_rerank_weight=self.grounder_vpg_rerank_weight,
            grounder_calibrate_overlength=self.grounder_calibrate_overlength,
            vprg_ground_top_k=self.vprg_ground_top_k,
            p85_coverage_mode=self.p85_coverage_mode,
            capture_vpg_signals=self.capture_vpg_signals,
            capture_reloc_inputs=bool(getattr(self, "_capture_reloc_inputs", False)),
            selective_reloc_config=self.selective_reloc_config,
            db_path=self.db_path,
            original_query=getattr(self, "_last_original_query", query),
            last_translation_info=self.last_translation_info,
            vlm_rerank_enabled=bool(self.vlm_reranker is not None and self.vlm_reranker.enabled),
        )
        deps = LeanCascadeDeps(
            db_conn=self.db_conn,
            aug_index=self.aug_index,
            keyframe_map=self.keyframe_map,
            video_durations=self.video_durations,
            video_keyframes=self.video_keyframes,
            video_kf_matrix=self.video_kf_matrix,
            query_decomposer=self.query_decomposer,
            ensure_mb_store_fn=self._ensure_multibackbone_store,
            ensure_mb_dense128_store_fn=self._ensure_multibackbone_dense128_store,
            ensure_mb_packed_and_hubness_fn=self._ensure_mb_packed_and_hubness,
            ensure_grounder_v2_fn=self._ensure_grounder_v2,
            ensure_fast_reranker_fn=self._ensure_fast_reranker,
            resolve_or_encode_mb_clauses_fn=self._resolve_or_encode_mb_clauses,
            shortlist_3bb_candidates_fn=self._shortlist_3bb_candidates,
            query_lexical_candidates_fn=self._query_lexical_candidates_for_lean,
            batch_localize_grounder_v2_fn=self._batch_localize_with_grounder_v2,
            apply_selective_relocalization_fn=self._apply_selective_relocalization_to_chains,
            select_matching_frame_data_fn=self._select_matching_frame_data,
            build_reloc_payload_fn=self._build_reloc_payload_from_frame_data,
            apply_vlm_reranker_fn=self._apply_vlm_reranker,
            build_degraded_diagnostics_fn=self._build_degraded_diagnostics,
            video_passes_filters_fn=self._video_passes_filters,
        )
        lean_res = run_lean_vpg_cascade(
            cfg,
            deps,
            query=query,
            top_k=top_k,
            ranking_mode=ranking_mode,
            filters=filters,
            ablation_config=ablation_config,
            routing_plan=routing_plan,
            modality_intent=modality_intent,
            sub_clauses=sub_clauses,
            sub_clause_ids=sub_clause_ids,
            sub_clause_rels=sub_clause_rels,
            temporal_edges=temporal_edges,
            event_chain_source=event_chain_source,
            fallback_reason_out=fallback_reason_out,
            primary_q_864_mat=primary_q_864_mat,
            t_start=t_start,
            t_parse_end=t_parse_end,
            t_encode_end=t_encode_end,
            stage_callback=stage_callback,
            diversity_lambda=diversity_lambda,
            lazy_864_fn=lazy_864_fn,
            ground_full_top_k=ground_full_top_k,
        )
        if lean_res is None:
            return None
        self.last_timings = lean_res.timings
        self.last_diagnostics = lean_res.diagnostics
        if lean_res.rf_state is not None:
            self._last_rf_state = lean_res.rf_state
        if lean_res.captured_reloc_inputs is not None:
            self._last_captured_reloc_inputs = lean_res.captured_reloc_inputs
        if lean_res.selective_reloc_stats is not None:
            self._last_selective_reloc_stats = lean_res.selective_reloc_stats
        return lean_res.moments

    def _localize_with_grounder_v2(
        self,
        cvid: str,
        cand_ts: Sequence[float],
        cand_ords: Sequence[int],
        clause_frame_sims: np.ndarray,
        sub_clause_ids: Sequence[str],
        sub_clauses: Sequence[str],
        sub_clause_rels: Sequence[str],
        frame_embs_768: np.ndarray | None = None,
        clause_embeddings: np.ndarray | None = None,
        *,
        trace_out: dict[str, Any] | None = None,
        telemetry_out: dict[str, Any] | None = None,
    ) -> EventChainLocalizationResult | None:
        """Run `Grounder v2/v3` multi-event span localization over up to `grounder_v2_grid_m` frames."""
        def _record_tel(backend: str, reason: str, m_avail: int, m_used: int, fallback_used: bool, **extra: Any) -> None:
            if telemetry_out is not None:
                telemetry_out.update({
                    "video_id": str(cvid),
                    "backend": backend,
                    "reason": reason,
                    "m_available": int(m_avail),
                    "m_used": int(m_used),
                    "fallback_used": bool(fallback_used),
                    **extra,
                })
            if trace_out is not None:
                trace_out.update({
                    "video_id": str(cvid),
                    "backend": backend,
                    "backend_reason": reason,
                    "m_available": int(m_avail),
                    "m_used": int(m_used),
                    "fallback_used": bool(fallback_used),
                    **extra,
                })

        grounder = self._ensure_grounder_v2()
        if grounder is None:
            _record_tel("none", "grounder_not_loaded", len(cand_ts), 0, True)
            return None

        mb_reason = "config_disabled"
        missing_clauses: list[str] = []
        # Optional 3-backbone precomputed shard path when configured
        if self.multibackbone_features_dir is not None:
            mb = self._ensure_multibackbone_store()
            if mb is None:
                mb_reason = "missing_multibackbone_store"
            else:
                fd_mb = mb["frame_data"].get(f"full::{cvid}") or mb["frame_data"].get(cvid)
                if fd_mb is None:
                    mb_reason = "missing_video_shard"
                elif len(fd_mb["pts_sec"]) < 8:
                    mb_reason = "insufficient_frames"
                else:
                    t_idxs, missing_clauses = self._resolve_mb_clause_indices(mb, sub_clauses)
                    if missing_clauses:
                        mb_reason = "missing_clause_text"
                    elif len(t_idxs) >= 2:
                        ts_mb = fd_mb["pts_sec"].astype(np.float64)
                        ords_mb = fd_mb["ordinals"].tolist()
                        dur_mb = max(float(fd_mb.get("duration", 0.0)), float(ts_mb[-1]))
                        curves_mb: dict[str, np.ndarray] = {}
                        embs_mb: dict[str, np.ndarray] = {}
                        for b in ("pe_bigg", "pe_l", "sig400"):
                            t_mat = mb["tvecs"][b][t_idxs]
                            curves_mb[b] = (t_mat @ fd_mb[b].T).astype(np.float32)
                            embs_mb[b] = fd_mb[b]
                        loc_cfg = dict(self._GROUNDER_V2_LOCKED_CFG)
                        if self.grounder_dp_cfg_overrides:
                            loc_cfg.update(self.grounder_dp_cfg_overrides)
                        if self.grounder_w_edge_override is not None:
                            loc_cfg["w_edge"] = float(self.grounder_w_edge_override)
                        if self.grounder_w_gap_override is not None:
                            loc_cfg["w_gap"] = float(self.grounder_w_gap_override)
                        if self.grounder_max_ov_ratio_override is not None:
                            loc_cfg["max_ov_ratio"] = float(self.grounder_max_ov_ratio_override)
                        try:
                            if hasattr(grounder, "localize_with_signals"):
                                cl_embs_mb = {b: mb["tvecs"][b][t_idxs] for b in ("pe_bigg", "pe_l", "sig400")}
                                res_mb, v_match, sp_align = grounder.localize_with_signals(
                                    ts_mb,
                                    dur_mb,
                                    embs_mb,
                                    cl_embs_mb,
                                    clause_ids=sub_clause_ids,
                                    clause_texts=sub_clauses,
                                    relations_to_prev=sub_clause_rels,
                                    frame_ordinals=ords_mb,
                                )
                                _record_tel(
                                    "multibackbone_3bb_vpg",
                                    "multibackbone_3bb_vpg_ok",
                                    len(ts_mb),
                                    len(ts_mb),
                                    False,
                                    n_clauses=len(sub_clauses),
                                    vpg_vid_match=float(v_match),
                                    vpg_span_align=float(sp_align),
                                )
                                return res_mb
                            mb_cl_embs = mb["tvecs"]["sig400"][t_idxs]
                            res_mb = grounder.localize(
                                ts_mb,
                                dur_mb,
                                curves_mb,
                                clause_ids=sub_clause_ids,
                                clause_texts=sub_clauses,
                                relations_to_prev=sub_clause_rels,
                                clause_embeddings=mb_cl_embs,
                                frame_ordinals=ords_mb,
                                frame_embeddings_by_backbone=embs_mb,
                                k_scale_overlap=self.grounder_k_scale_overlap,
                                use_pts_space=self.grounder_use_pts_space,
                                local_max_ov_ratio=self.grounder_local_max_ov_ratio,
                                w_frame_bound=self.grounder_w_frame_bound,
                                w_frame_in=self.grounder_w_frame_in,
                                lgb_coarse_to_fine_radius=self.grounder_lgb_refine_radius,
                                direct_high_res=self.grounder_direct_high_res,
                                trace_out=trace_out,
                                **loc_cfg,
                            )
                            _record_tel(
                                "multibackbone_3bb",
                                "multibackbone_3bb_ok",
                                len(ts_mb),
                                len(ts_mb),
                                False,
                                n_clauses=len(sub_clauses),
                            )
                            return res_mb
                        except Exception as exc:
                            mb_reason = "inference_error"
                            self._degraded_channels["grounder_mb_infer"] = str(exc)

        if hasattr(grounder, "localize_with_signals"):
            _record_tel("vpg_transformer", "missing_multibackbone_3bb", len(cand_ts), 0, True, mb_attempt_reason=mb_reason)
            return None

        m_v = len(cand_ts)
        if m_v < 8 or clause_frame_sims.ndim != 2 or clause_frame_sims.shape[0] < 2 or clause_frame_sims.shape[1] != m_v:
            _record_tel("none", "insufficient_frames", m_v, 0, True, mb_attempt_reason=mb_reason)
            return None
        if m_v > self.grounder_v2_grid_m:
            if self.grounder_pts_uniform_sampling:
                ts_np = np.asarray(cand_ts, dtype=np.float64)
                targets = np.linspace(ts_np[0], ts_np[-1], self.grounder_v2_grid_m, dtype=np.float64)
                pick = np.unique(np.argmin(np.abs(ts_np[:, None] - targets[None, :]), axis=0))
            else:
                pick = np.unique(np.linspace(0, m_v - 1, self.grounder_v2_grid_m, dtype=int))
        else:
            pick = np.arange(m_v, dtype=int)
        ts_sub = [float(cand_ts[i]) for i in pick]
        ords_sub = [int(cand_ords[i]) for i in pick]
        curve_sub = np.asarray(clause_frame_sims[:, pick], dtype=np.float32)
        emb_sub = (
            np.asarray(frame_embs_768[pick], dtype=np.float32)
            if frame_embs_768 is not None and len(frame_embs_768) == m_v
            else None
        )
        v_dur = float(self.video_durations.get(cvid, (ts_sub[-1] + 1.0) if ts_sub else 1.0))
        loc_cfg_local = dict(self._GROUNDER_LOCAL_1BB_DEFAULT_CFG)
        if self.grounder_dp_cfg_overrides:
            loc_cfg_local.update(self.grounder_dp_cfg_overrides)
        if self.grounder_w_edge_override is not None:
            loc_cfg_local["w_edge"] = float(self.grounder_w_edge_override)
        if self.grounder_w_gap_override is not None:
            loc_cfg_local["w_gap"] = float(self.grounder_w_gap_override)
        if self.grounder_max_ov_ratio_override is not None:
            loc_cfg_local["max_ov_ratio"] = float(self.grounder_max_ov_ratio_override)
        try:
            res_local = grounder.localize(
                ts_sub,
                v_dur,
                {"sig400": curve_sub},
                clause_ids=sub_clause_ids,
                clause_texts=sub_clauses,
                relations_to_prev=sub_clause_rels,
                clause_embeddings=clause_embeddings,
                frame_ordinals=ords_sub,
                frame_embeddings_by_backbone={"sig400": emb_sub} if emb_sub is not None else None,
                k_scale_overlap=self.grounder_k_scale_overlap,
                use_pts_space=self.grounder_use_pts_space,
                local_max_ov_ratio=self.grounder_local_max_ov_ratio,
                w_frame_bound=self.grounder_w_frame_bound,
                w_frame_in=self.grounder_w_frame_in,
                lgb_coarse_to_fine_radius=self.grounder_lgb_refine_radius,
                direct_high_res=self.grounder_direct_high_res,
                trace_out=trace_out,
                **loc_cfg_local,
            )
            tel_reason = mb_reason if self.multibackbone_features_dir is not None else "local_siglip2_1bb_ok"
            _record_tel(
                "local_siglip2_1bb",
                tel_reason,
                m_v,
                len(ts_sub),
                bool(self.multibackbone_features_dir is not None),
                n_clauses=len(sub_clauses),
                missing_clauses=missing_clauses,
            )
            return res_local
        except Exception as exc:
            self._degraded_channels["grounder_v2_infer"] = str(exc)
            logger.warning("Grounder v2 localization failed on %s: %s", cvid, exc)
            _record_tel("local_siglip2_1bb", "inference_error", m_v, len(ts_sub), True, error=str(exc))
            return None

    def _collect_moment_evidence(self, video_id: str, start_ms: float, end_ms: float) -> list[dict[str, Any]]:
        """Collect schema-safe interval-contained OCR, calibrated ASR, and 2D FrameObjects evidence."""
        return _collect_moment_evidence_impl(self.db_conn, video_id, start_ms, end_ms)

    class _ArtifactMismatchError(Exception):
        """Raised when an optional artifact fails snapshot/sidecar/receipt verification."""

    @staticmethod
    def _sha256_file(path: Path) -> str:
        with path.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()

    def load_optional_phase74_artifacts(self, base_dir: Path | str = DEFAULT_PROCESSED_DIR) -> dict[str, bool]:
        """Load optional Phase 7.4 / P8-5 offline artifacts (spatial patches, E5 text & caption indexes) if present."""
        import json as _json

        root = resolve_processed_root(base_dir)
        loaded = {"spatial_patches": False, "e5_text_index": False}
        self._spatial_patch_row_by_fid = None
        self.p85_coverage_mode = None
        p85_receipt: dict[str, Any] = {}
        receipt_path = root / "p85_receipt.json"
        if receipt_path.is_file():
            try:
                p85_receipt = _json.loads(receipt_path.read_text(encoding="utf-8"))
                cov_mode = p85_receipt.get("p85_coverage_mode")
                self.p85_coverage_mode = str(cov_mode) if cov_mode is not None else None
            except Exception as exc:
                self._degraded_channels["p85_receipt"] = str(exc)
                p85_receipt = {}

        patches_path = root / "spatial_patches_fp16.npy"
        if patches_path.is_file():
            try:
                patches = np.load(str(patches_path), mmap_mode="r")
                if patches.ndim != 3 or patches.shape[1:] != (9, 768) or patches.dtype != np.float16:
                    raise self._ArtifactMismatchError(
                        f"spatial_patches shape/dtype mismatch: got shape={patches.shape}, dtype={patches.dtype}"
                    )
                if not bool(np.isfinite(patches).all()):
                    raise self._ArtifactMismatchError("spatial_patches contains non-finite values")

                sidecar_path = root / "spatial_patches_map.jsonl"
                if p85_receipt:
                    expected_patch_sha = p85_receipt.get("spatial_patches_sha256") or p85_receipt.get("patches_sha256")
                    if expected_patch_sha and self._sha256_file(patches_path) != str(expected_patch_sha):
                        raise self._ArtifactMismatchError("spatial_patches_sha256 mismatch against p85_receipt.json")
                    expected_map_sha = p85_receipt.get("spatial_patches_map_sha256") or p85_receipt.get("map_sha256")
                    if expected_map_sha:
                        if not sidecar_path.is_file():
                            raise self._ArtifactMismatchError("spatial_patches_map.jsonl missing while required by p85_receipt.json")
                        if self._sha256_file(sidecar_path) != str(expected_map_sha):
                            raise self._ArtifactMismatchError("spatial_patches_map_sha256 mismatch against p85_receipt.json")
                    expected_idx_sha = p85_receipt.get("visual_index_sha256")
                    if expected_idx_sha and self.faiss_path.is_file():
                        if self._sha256_file(self.faiss_path) != str(expected_idx_sha):
                            raise self._ArtifactMismatchError("visual_index_sha256 mismatch against p85_receipt.json")

                if sidecar_path.is_file():
                    row_by_fid: dict[int, int] = {}
                    rows_count = 0
                    with sidecar_path.open("r", encoding="utf-8") as fh:
                        for idx, line in enumerate(fh):
                            line = line.strip()
                            if not line:
                                continue
                            rec = _json.loads(line)
                            row_idx = int(rec.get("row_index", idx))
                            if row_idx != idx:
                                raise self._ArtifactMismatchError(f"spatial_patches_map row_index mismatch at {idx}: {row_idx}")
                            fid = int(rec["faiss_id"])
                            if fid in row_by_fid:
                                raise self._ArtifactMismatchError(f"duplicate faiss_id {fid} in spatial_patches_map.jsonl")
                            if self.keyframe_map and fid in self.keyframe_map:
                                expected_vid = str(self.keyframe_map[fid].get("video_id", ""))
                                got_vid = str(rec.get("video_id", ""))
                                if got_vid and expected_vid and got_vid != expected_vid:
                                    raise self._ArtifactMismatchError(
                                        f"spatial_patches_map video_id mismatch for faiss_id={fid}: "
                                        f"got {got_vid!r}, expected {expected_vid!r}"
                                    )
                            row_by_fid[fid] = row_idx
                            rows_count += 1
                    if rows_count != patches.shape[0]:
                        raise self._ArtifactMismatchError(
                            f"spatial_patches_map row count {rows_count} != patches rows {patches.shape[0]}"
                        )
                    self._spatial_patch_row_by_fid = row_by_fid
                elif self.keyframe_map and max(self.keyframe_map) >= patches.shape[0]:
                    raise self._ArtifactMismatchError(
                        f"spatial_patches rows {patches.shape[0]} < max keyframe_map faiss_id {max(self.keyframe_map)}"
                    )

                if patches.nbytes <= 256 * 1024 * 1024:
                    self.spatial_patches = np.ascontiguousarray(patches, dtype=np.float16)
                else:
                    self.spatial_patches = patches
                self._channel_mismatches.pop("spatial_patches", None)
                loaded["spatial_patches"] = True
            except self._ArtifactMismatchError as exc:
                self.spatial_patches = None
                self._spatial_patch_row_by_fid = None
                self._channel_mismatches["spatial_patches"] = str(exc)
                logger.warning("Spatial patches verification mismatch %s: %s", patches_path, exc)
            except Exception as exc:
                self.spatial_patches = None
                self._spatial_patch_row_by_fid = None
                self._degraded_channels["spatial_patches"] = str(exc)
                logger.warning("Failed to load spatial patches %s: %s", patches_path, exc, exc_info=True)

        e5_idx_path = resolve_artifact_path(root, "text_evidence/e5_ocr_asr_384d.faiss", "faiss_text_e5_384.bin")
        e5_manifest_path = resolve_artifact_path(root, "text_evidence/e5_ocr_asr_manifest.json", "e5_text_manifest.json")
        if e5_idx_path.is_file() and e5_manifest_path.is_file():
            try:
                self.e5_text_index = faiss.read_index(str(e5_idx_path))
                self.e5_text_manifest = _json.loads(e5_manifest_path.read_text(encoding="utf-8"))
                loaded["e5_text_index"] = True
            except Exception as exc:
                self.e5_text_index = None
                self.e5_text_manifest = []
                self._degraded_channels["e5_text_index"] = str(exc)
                logger.warning("Failed to load E5 text index %s: %s", e5_idx_path, exc, exc_info=True)

        cap_idx_path = resolve_artifact_path(root, "text_evidence/e5_captions_384d.faiss", "faiss_e5_caption_384.bin")
        cap_manifest_path = resolve_artifact_path(root, "text_evidence/e5_captions_manifest.json", "e5_caption_manifest.json")
        if cap_idx_path.is_file() and cap_manifest_path.is_file():
            try:
                if p85_receipt:
                    exp_cap_idx = p85_receipt.get("e5_caption_index_sha256")
                    if exp_cap_idx and self._sha256_file(cap_idx_path) != str(exp_cap_idx):
                        raise self._ArtifactMismatchError("e5_caption_index_sha256 mismatch against p85_receipt.json")
                    exp_cap_man = p85_receipt.get("e5_caption_manifest_sha256")
                    if exp_cap_man and self._sha256_file(cap_manifest_path) != str(exp_cap_man):
                        raise self._ArtifactMismatchError("e5_caption_manifest_sha256 mismatch against p85_receipt.json")
                self.e5_caption_index = faiss.read_index(str(cap_idx_path))
                self.e5_caption_manifest = _json.loads(cap_manifest_path.read_text(encoding="utf-8"))
                self._channel_mismatches.pop("e5_caption_index", None)
                loaded["e5_caption_index"] = True
            except self._ArtifactMismatchError as exc:
                self.e5_caption_index = None
                self.e5_caption_manifest = []
                self._channel_mismatches["e5_caption_index"] = str(exc)
                logger.warning("E5 caption index verification mismatch %s: %s", cap_idx_path, exc)
            except Exception as exc:
                self.e5_caption_index = None
                self.e5_caption_manifest = []
                self._degraded_channels["e5_caption_index"] = str(exc)
                logger.warning("Failed to load E5 caption index %s: %s", cap_idx_path, exc, exc_info=True)
        return loaded

    def _score_late_interaction_window(
        self,
        vid: str,
        start_sec: float,
        end_sec: float,
        query_vec_768: np.ndarray | None,
    ) -> float:
        """Compute QAT-LateInteraction MaxSim over 3x3 spatial patches in [start_sec, end_sec]."""
        if self.spatial_patches is None or query_vec_768 is None or len(self.spatial_patches) == 0:
            return 0.0
        kf_list = self.video_keyframes.get(vid, [])
        if not kf_list:
            return 0.0
        fids: list[int] = []
        for k in kf_list:
            if start_sec <= float(k.get("pts_time", 0.0)) <= end_sec:
                fid = int(k["faiss_id"])
                row_idx = self._spatial_patch_row_by_fid.get(fid) if self._spatial_patch_row_by_fid is not None else fid
                if row_idx is not None and 0 <= row_idx < len(self.spatial_patches):
                    fids.append(row_idx)
        if not fids:
            return 0.0
        try:
            window_patches = np.asarray(self.spatial_patches[fids], dtype=np.float32)
            return float(compute_late_interaction_maxsim(query_vec_768, None, window_patches))
        except Exception as exc:
            self._degraded_channels["late_interaction"] = str(exc)
            logger.warning("Late interaction scoring failed for video %s: %s", vid, exc, exc_info=True)
            return 0.0

    def invalidate_clip_branch_index(self) -> int:
        """Invalidate the cached ClipBranchIndex so the next search rebuilds and validates it."""
        with self._clip_index_lock:
            self._snapshot_clip_token += 1
            self._clip_branch_index = None
            self._clip_index_built_token = -1
            self._clip_index_emb_id = None
            self._clip_index_emb_shape = None
            self._clip_index_map_state = None
        return self._snapshot_clip_token

    def publish_snapshot(
        self,
        *,
        all_embeddings: np.ndarray | None = None,
        augmented_embeddings: np.ndarray | None = None,
        keyframe_map: dict[int, dict[str, Any]] | None = None,
        video_keyframes: dict[str, list[dict[str, Any]]] | None = None,
        video_kf_fids: dict[str, list[int]] | None = None,
        video_kf_pts: dict[str, list[float]] | None = None,
        video_durations: dict[str, float] | None = None,
        video_objects: dict[str, list[dict[str, Any]]] | None = None,
        detector_covered_videos: Iterable[str] | None = None,
    ) -> int:
        """Atomically publish updated index snapshot data and invalidate the ClipBranch cache."""
        with self._search_lock, self._clip_index_lock:
            if all_embeddings is not None:
                self.all_embeddings = np.ascontiguousarray(all_embeddings, dtype=np.float32)
            if augmented_embeddings is not None:
                self.augmented_embeddings = np.ascontiguousarray(augmented_embeddings, dtype=np.float32)
            if keyframe_map is not None:
                self.keyframe_map = keyframe_map
            if video_keyframes is not None:
                self.video_keyframes = video_keyframes
            if video_kf_fids is not None:
                self.video_kf_fids = video_kf_fids
            if video_kf_pts is not None:
                self.video_kf_pts = video_kf_pts
            if video_durations is not None:
                self.video_durations = video_durations
            if video_objects is not None:
                self.video_objects = video_objects
                self._rebuild_dedup_video_objects()
                if detector_covered_videos is None and self._initial_detector_covered_videos is None:
                    self.detector_covered_videos.update(str(v) for v in video_objects.keys())
            if detector_covered_videos is not None:
                self.detector_covered_videos = {str(v) for v in detector_covered_videos}
            if all_embeddings is not None or augmented_embeddings is not None:
                self._rank1_864_sig = None
                self._rank1_864_ready = False
                self._ensure_rank1_864_cache()
            return self.invalidate_clip_branch_index()

    def _ensure_rank1_864_cache(self) -> bool:
        """Cache rank-1 hubness decomposition parameters for exact 864d similarity without a second full GEMM."""
        all_e = self.all_embeddings
        aug_e = self.augmented_embeddings
        if (
            all_e is None
            or aug_e is None
            or all_e.ndim != 2
            or aug_e.ndim != 2
            or all_e.shape[0] == 0
            or all_e.shape[1] != 768
            or aug_e.shape != (all_e.shape[0], 864)
        ):
            self._rank1_864_ready = False
            return False

        sig = (
            id(all_e),
            tuple(all_e.shape),
            id(aug_e),
            tuple(aug_e.shape),
            float(self.beta_hub),
            float(self.alpha_obj),
            float(self.alpha_meta),
        )
        if self._rank1_864_sig == sig:
            return self._rank1_864_ready

        n = int(all_e.shape[0])
        mean_raw = np.mean(all_e, axis=0, keepdims=True)
        norm_mean = float(np.linalg.norm(mean_raw)) + 1e-8
        mu = (mean_raw / norm_mean).astype(np.float32).reshape(-1)
        h = (all_e @ mu).astype(np.float32)
        z_const = float(math.sqrt(1.0 + float(self.alpha_obj) ** 2 + float(self.alpha_meta) ** 2))
        row_sq = np.einsum("ij,ij->i", all_e, all_e, dtype=np.float64)
        h_f64 = h.astype(np.float64)
        bh = float(self.beta_hub) * h_f64
        dehub_sq = np.maximum(0.0, row_sq - 2.0 * bh * h_f64 + bh * bh)
        sem_norms = (np.sqrt(dehub_sq) + 1e-8).astype(np.float32)
        gamma = (1.0 / (sem_norms * z_const)).astype(np.float32)

        sample_idx = np.linspace(0, n - 1, min(64, n), dtype=np.int64)
        dehub_s = all_e[sample_idx] - float(self.beta_hub) * np.outer(h[sample_idx], mu)
        recon_s = gamma[sample_idx, None] * dehub_s
        max_err = (
            float(np.max(np.abs(aug_e[sample_idx, :768] - recon_s)))
            if np.isfinite(recon_s).all() and np.isfinite(aug_e[sample_idx, :768]).all()
            else float("inf")
        )
        self._rank1_864_sig = sig
        if math.isfinite(max_err) and max_err <= 1e-4:
            self._rank1_mu_768 = mu
            self._rank1_h = h
            self._rank1_gamma = gamma
            self._rank1_aug_96 = np.ascontiguousarray(aug_e[:, 768:], dtype=np.float32)
            self._rank1_864_ready = True
        else:
            self._rank1_mu_768 = None
            self._rank1_h = None
            self._rank1_gamma = None
            self._rank1_aug_96 = None
            self._rank1_864_ready = False
        return self._rank1_864_ready

    def _compute_768_and_864_sims(
        self,
        q_768_rows: np.ndarray,
        q_864_rows: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact 768d and 864d similarities reusing the 768d GEMM via rank-1 identity when exact."""
        q7_arr = np.asarray(q_768_rows, dtype=np.float32)
        q8_arr = np.asarray(q_864_rows, dtype=np.float32)
        if q7_arr.ndim == 1:
            q7 = q7_arr.reshape(-1)
            q8 = q8_arr.reshape(-1)
            s768 = (self.all_embeddings @ q7).astype(np.float32)
            if self._ensure_rank1_864_cache():
                assert self._rank1_mu_768 is not None and self._rank1_aug_96 is not None
                assert self._rank1_gamma is not None and self._rank1_h is not None
                c_q = float(np.dot(q8[:768], q7))
                if float(np.max(np.abs(q8[:768] - c_q * q7))) <= 1e-4:
                    mu_dot = float(np.dot(q8[:768], self._rank1_mu_768))
                    s96 = (self._rank1_aug_96 @ q8[768:]).astype(np.float32)
                    s864 = (
                        self._rank1_gamma * (c_q * s768 - (float(self.beta_hub) * mu_dot) * self._rank1_h) + s96
                    ).astype(np.float32)
                    return s768, s864
            s864 = (self.augmented_embeddings @ q8).astype(np.float32)
            return s768, s864

        q7_t = np.ascontiguousarray(q7_arr.T, dtype=np.float32)
        q8_t = np.ascontiguousarray(q8_arr.T, dtype=np.float32)
        s768 = (self.all_embeddings @ q7_t).T.astype(np.float32)
        if self._ensure_rank1_864_cache():
            assert self._rank1_mu_768 is not None and self._rank1_aug_96 is not None
            assert self._rank1_gamma is not None and self._rank1_h is not None
            c_qs = np.sum(q8_t[:768, :] * q7_t, axis=0)
            if float(np.max(np.abs(q8_t[:768, :] - q7_t * c_qs[None, :]))) <= 1e-4:
                mu_dots = (self._rank1_mu_768 @ q8_t[:768, :]).astype(np.float32)
                s96 = (self._rank1_aug_96 @ q8_t[768:, :]).T.astype(np.float32)
                s864 = (
                    (c_qs[:, None] * s768 - (float(self.beta_hub) * mu_dots)[:, None] * self._rank1_h[None, :])
                    * self._rank1_gamma[None, :]
                    + s96
                ).astype(np.float32)
                return s768, s864
        s864 = (self.augmented_embeddings @ q8_t).T.astype(np.float32)
        return s768, s864

    def _rebuild_dedup_video_objects(self) -> None:
        """Precompute deduplicated sorted frame objects and PTS arrays per video."""
        dedup_objs: dict[str, list[dict[str, Any]]] = {}
        dedup_pts: dict[str, list[float]] = {}
        for vid, objs in self.video_objects.items():
            cleaned = deduplicate_and_filter_frame_objects(objs)
            cleaned.sort(key=lambda x: float(x.get("pts_sec", 0.0)))
            dedup_objs[vid] = cleaned
            dedup_pts[vid] = [float(o.get("pts_sec", 0.0)) for o in cleaned]
        self._dedup_video_objects = dedup_objs
        self._dedup_video_obj_pts = dedup_pts

    def _ensure_clip_branch_index(self) -> ClipBranchIndex | None:
        """Lazily build and cache the SigLIP 2 frame+clip index for the active snapshot."""
        with self._clip_index_lock:
            if self.all_embeddings is not None and len(self.all_embeddings) > 0:
                emb_source = self.all_embeddings
                emb_mat = self.all_embeddings
            elif (
                self.augmented_embeddings is not None
                and len(self.augmented_embeddings) > 0
                and self.augmented_embeddings.shape[1] >= 768
            ):
                emb_source = self.augmented_embeddings
                emb_mat = self.augmented_embeddings[:, :768]
            else:
                return None

            if not (self.video_keyframes or self.video_kf_fids or self.keyframe_map):
                return None

            emb_id = id(emb_source)
            emb_shape = tuple(emb_mat.shape)
            if (
                self._clip_branch_index is not None
                and self._clip_index_built_token == self._snapshot_clip_token
                and self._clip_index_emb_id == emb_id
                and self._clip_index_emb_shape == emb_shape
                and self._clip_index_map_state is not None
                and self._clip_index_map_state[0] == len(self.video_keyframes)
                and self._clip_index_map_state[2] == len(self.video_kf_fids)
                and self._clip_index_map_state[3] == len(self.keyframe_map)
            ):
                return self._clip_branch_index

            map_state = (
                len(self.video_keyframes),
                sum(len(v) for v in self.video_keyframes.values()),
                len(self.video_kf_fids),
                len(self.keyframe_map),
            )
            if (
                self._clip_branch_index is not None
                and self._clip_index_built_token == self._snapshot_clip_token
                and self._clip_index_emb_id == emb_id
                and self._clip_index_emb_shape == emb_shape
                and self._clip_index_map_state == map_state
            ):
                return self._clip_branch_index

            try:
                built = build_clip_branch_index(
                    emb_mat,
                    video_keyframes=self.video_keyframes,
                    video_kf_fids=self.video_kf_fids,
                    keyframe_map=self.keyframe_map,
                )
            except Exception as exc:
                self._degraded_channels["clip_branch"] = str(exc)
                logger.warning("ClipBranchIndex build/validation failed: %s", exc, exc_info=True)
                self._clip_branch_index = None
                self._clip_index_built_token = -1
                self._clip_index_emb_id = None
                self._clip_index_emb_shape = None
                self._clip_index_map_state = None
                return None

            self._clip_branch_index = built
            self._clip_index_built_token = self._snapshot_clip_token
            self._clip_index_emb_id = emb_id
            self._clip_index_emb_shape = emb_shape
            self._clip_index_map_state = map_state
            return self._clip_branch_index

    def _apply_clip_consensus_boost(
        self,
        cand_moments: list[RankedMoment],
        primary_q_768: np.ndarray | None,
        filters: dict[str, Any] | None,
        precomputed_frame_dots: np.ndarray | None = None,
    ) -> tuple[list[RankedMoment], ClipBranchScoreResult | None, dict[str, Any]]:
        """Promote top Frame+Clip consensus candidate when both ranks agree within safe margin."""
        pre_top_k = [
            m.video_id for m in self._build_ranked_videos(cand_moments, cand_moments, top_k=10)
        ] if cand_moments else []
        base_diag: dict[str, Any] = {
            "enabled": bool(self.enable_clip_consensus_boost),
            "applied": False,
            "reason": None,
            "rule": None,
            "pre_consensus_top_k": pre_top_k,
            "post_consensus_top_k": list(pre_top_k),
            "top1_changed": False,
            "a5_top1_video_id": pre_top_k[0] if pre_top_k else None,
            "branch_top1_video_id": None,
            "rank_frame": None,
            "rank_clip": None,
            "f_diff": None,
            "c_diff": None,
            "a5_gap": None,
            "boost": 0.0,
            "valid_gallery_count": 0,
        }
        if len(cand_moments) < 2 or primary_q_768 is None:
            base_diag["reason"] = "insufficient_candidates_or_query"
            return cand_moments, None, base_diag
        if not self.enable_clip_branch:
            top1_m: RankedMoment | None = None
            top2_sc = -float("inf")
            for m_cur in cand_moments:
                sc_cur = float(m_cur.ranking_score)
                if top1_m is None or sc_cur > float(top1_m.ranking_score) or (sc_cur == float(top1_m.ranking_score) and str(m_cur.video_id) < str(top1_m.video_id)):
                    if top1_m is not None:
                        top2_sc = max(top2_sc, float(top1_m.ranking_score))
                    top1_m = m_cur
                elif sc_cur > top2_sc:
                    top2_sc = sc_cur
            if top1_m is not None and top2_sc > -float("inf") and (float(top1_m.ranking_score) - top2_sc) > 0.045:
                base_diag["reason"] = "gate_not_met"
                return cand_moments, None, base_diag

        q_arr = np.asarray(primary_q_768, dtype=np.float32).reshape(-1)
        if q_arr.size == 0 or not np.isfinite(q_arr).all() or float(np.linalg.norm(q_arr)) <= 1e-8:
            base_diag["reason"] = "invalid_query_norm"
            return cand_moments, None, base_diag

        clip_idx = self._ensure_clip_branch_index()
        if clip_idx is None or len(clip_idx.video_ids) < 5:
            base_diag["reason"] = "small_or_missing_gallery"
            return cand_moments, None, base_diag

        if filters:
            valid_gallery: list[str] | None = [vid for vid in clip_idx.video_ids if self._video_passes_filters(vid, filters)]
            gallery_count = len(valid_gallery)
        else:
            valid_gallery = None
            gallery_count = len(clip_idx.video_ids)
        base_diag["valid_gallery_count"] = gallery_count
        if gallery_count < 5:
            base_diag["reason"] = "filtered_gallery_too_small"
            return cand_moments, None, base_diag

        a5_top1_hint = base_diag["a5_top1_video_id"]
        score_res = score_clip_branch(
            clip_idx,
            q_arr,
            valid_video_ids=valid_gallery,
            window_size=self.clip_window_size,
            precomputed_frame_dots=precomputed_frame_dots,
            consensus_only_a5_vid=(a5_top1_hint if (not self.enable_clip_branch and not filters) else None),
        )
        if not score_res.branch_order:
            base_diag["reason"] = "empty_branch_order"
            return cand_moments, score_res, base_diag

        b_v1 = score_res.branch_order[0]
        rf_b = int(score_res.rank_frame.get(b_v1, 999))
        rc_b = int(score_res.rank_clip.get(b_v1, 999))
        top_m = min(cand_moments, key=lambda m: (-float(m.ranking_score), str(m.video_id)))
        a5_v1 = top_m.video_id
        base_diag["a5_top1_video_id"] = a5_v1
        base_diag["branch_top1_video_id"] = b_v1
        base_diag["rank_frame"] = rf_b
        base_diag["rank_clip"] = rc_b
        if a5_v1 == b_v1 or a5_v1 not in score_res.frame_scores or b_v1 not in score_res.frame_scores:
            base_diag["reason"] = "already_top1_or_unscored"
            return cand_moments, score_res, base_diag

        b_idx = next((i for i, m in enumerate(cand_moments) if m.video_id == b_v1), None)
        if b_idx is None:
            base_diag["reason"] = "candidate_absent"
            return cand_moments, score_res, base_diag

        b_moment = cand_moments[b_idx]
        a5_gap = float(top_m.ranking_score) - float(b_moment.ranking_score)
        f_diff = float(score_res.frame_scores[b_v1]) - float(score_res.frame_scores[a5_v1])
        c_diff = float(score_res.clip_scores[b_v1]) - float(score_res.clip_scores[a5_v1])
        base_diag["a5_gap"] = round(a5_gap, 6)
        base_diag["f_diff"] = round(f_diff, 6)
        base_diag["c_diff"] = round(c_diff, 6)

        dur_a5 = float(self.video_durations.get(a5_v1, 0.0))
        dur_b = float(self.video_durations.get(b_v1, 0.0))
        if dur_a5 > 0.0 and dur_b > 0.0 and dur_a5 > 1.5 * dur_b:
            base_diag["reason"] = "duration_mismatch_guard"
            return cand_moments, score_res, base_diag

        cond1 = rf_b == 1 and rc_b == 1 and f_diff >= 0.008 and c_diff >= 0.0 and 0.0 < a5_gap <= 0.045
        cond2 = rf_b <= 2 and rc_b == 1 and f_diff >= 0.005 and c_diff >= 0.015 and 0.0 < a5_gap <= 0.030
        if not (cond1 or cond2):
            base_diag["reason"] = "gate_not_met"
            return cand_moments, score_res, base_diag

        boost = a5_gap + 0.002
        updated = list(cand_moments)
        updated[b_idx] = RankedMoment(
            moment_id=b_moment.moment_id,
            video_id=b_moment.video_id,
            moment_start_seconds=b_moment.moment_start_seconds,
            moment_end_seconds=b_moment.moment_end_seconds,
            start_original_frame_index=b_moment.start_original_frame_index,
            end_original_frame_index=b_moment.end_original_frame_index,
            representative_original_frame_index=b_moment.representative_original_frame_index,
            representative_timestamp_seconds=b_moment.representative_timestamp_seconds,
            ranking_score=float(b_moment.ranking_score) + boost,
            score_type=b_moment.score_type,
            match_status=b_moment.match_status,
            evidence_frame_indices=b_moment.evidence_frame_indices,
            unresolved_predicates=b_moment.unresolved_predicates,
            structural_score=b_moment.structural_score,
        )
        post_top_k = [
            m.video_id for m in self._build_ranked_videos(updated, updated, top_k=10)
        ]
        return updated, score_res, {
            **base_diag,
            "applied": True,
            "reason": "promoted",
            "rule": "cond1" if cond1 else "cond2",
            "post_consensus_top_k": post_top_k,
            "top1_changed": bool(pre_top_k and post_top_k and pre_top_k[0] != post_top_k[0]),
            "promoted_video_id": b_v1,
            "previous_top1_video_id": a5_v1,
            "boost": round(boost, 6),
        }

    def _apply_clip_reserve_stage(
        self,
        cand_moments: list[RankedMoment],
        primary_q_768: np.ndarray | None,
        filters: dict[str, Any] | None,
        precomputed_score_res: ClipBranchScoreResult | None = None,
    ) -> tuple[list[RankedMoment], list[str], list[str], dict[str, Any]]:
        """Capture A5 pool and apply opt-in SigLIP 2 clip reserve pool."""
        a5_ranked = self._build_ranked_videos(cand_moments, cand_moments, top_k=None)
        a5_pool_ids = [m.video_id for m in a5_ranked[: self.clip_reserve_k]]
        clip_idx = self._ensure_clip_branch_index()
        if clip_idx is None or primary_q_768 is None:
            return cand_moments, a5_pool_ids, list(a5_pool_ids), {
                "status": "skipped",
                "reason": "missing_index_or_query",
            }

        valid_gallery = [vid for vid in clip_idx.video_ids if self._video_passes_filters(vid, filters)]
        if not valid_gallery:
            return cand_moments, a5_pool_ids, list(a5_pool_ids), {
                "status": "skipped",
                "reason": "empty_filtered_gallery",
                "valid_gallery_count": 0,
            }

        score_res = precomputed_score_res or score_clip_branch(
            clip_idx,
            primary_q_768,
            valid_video_ids=valid_gallery,
            window_size=self.clip_window_size,
        )
        self._last_clip_score_res = score_res
        reserve_res = build_clip_reserve_pool(
            a5_pool=a5_pool_ids,
            branch_order=score_res.branch_order,
            k=self.clip_reserve_k,
            valid_gallery=valid_gallery,
        )
        clip_pool_ids = list(reserve_res.clip_pool)

        best_by_vid: dict[str, RankedMoment] = {}
        for m in cand_moments:
            prev = best_by_vid.get(m.video_id)
            if prev is None or float(m.ranking_score) > float(prev.ranking_score):
                best_by_vid[m.video_id] = m

        protected_scores = [
            float(best_by_vid[v].ranking_score)
            for v in reserve_res.protected
            if v in best_by_vid
        ]
        min_protected_score = min(protected_scores) if protected_scores else 1.0

        tail = reserve_res.added_video
        if tail is not None:
            if tail not in best_by_vid:
                rep_t = float(score_res.best_frame_pts.get(tail, 0.0))
                kf_list = self.video_keyframes.get(tail, [])
                v_dur = self.video_durations.get(
                    tail,
                    (max(float(kf["pts_time"]) for kf in kf_list) + 2.0) if kf_list else 300.0,
                )
                best_st = max(0.0, rep_t - 1.5)
                best_et = min(float(v_dur), rep_t + 1.5)
                tail_score = round(max(1e-6, min_protected_score - 1e-4), 5)
                best_by_vid[tail] = RankedMoment(
                    moment_id=f"{tail}_{round(rep_t, 1)}",
                    video_id=tail,
                    moment_start_seconds=best_st,
                    moment_end_seconds=best_et,
                    start_original_frame_index=0,
                    end_original_frame_index=0,
                    representative_original_frame_index=0,
                    representative_timestamp_seconds=rep_t,
                    ranking_score=tail_score,
                    match_status="clip_branch",
                )
            else:
                existing_tail = best_by_vid[tail]
                if float(existing_tail.ranking_score) >= min_protected_score and protected_scores:
                    clamped_sc = round(max(1e-6, min_protected_score - 1e-4), 5)
                    best_by_vid[tail] = RankedMoment(
                        moment_id=existing_tail.moment_id,
                        video_id=existing_tail.video_id,
                        moment_start_seconds=existing_tail.moment_start_seconds,
                        moment_end_seconds=existing_tail.moment_end_seconds,
                        start_original_frame_index=existing_tail.start_original_frame_index,
                        end_original_frame_index=existing_tail.end_original_frame_index,
                        representative_original_frame_index=existing_tail.representative_original_frame_index,
                        representative_timestamp_seconds=existing_tail.representative_timestamp_seconds,
                        ranking_score=clamped_sc,
                        match_status=existing_tail.match_status,
                        evidence_frame_indices=existing_tail.evidence_frame_indices,
                        unresolved_predicates=existing_tail.unresolved_predicates,
                        structural_score=existing_tail.structural_score,
                    )

        pool_set = set(clip_pool_ids)
        pool_moments = [best_by_vid[v] for v in clip_pool_ids if v in best_by_vid]
        min_pool_score = min((float(m.ranking_score) for m in pool_moments), default=1.0)
        other_moments: list[RankedMoment] = []
        for m in cand_moments:
            if m.video_id in pool_set:
                continue
            if float(m.ranking_score) >= min_pool_score:
                other_moments.append(RankedMoment(
                    moment_id=m.moment_id,
                    video_id=m.video_id,
                    moment_start_seconds=m.moment_start_seconds,
                    moment_end_seconds=m.moment_end_seconds,
                    start_original_frame_index=m.start_original_frame_index,
                    end_original_frame_index=m.end_original_frame_index,
                    representative_original_frame_index=m.representative_original_frame_index,
                    representative_timestamp_seconds=m.representative_timestamp_seconds,
                    ranking_score=round(max(1e-6, min_pool_score - 1e-4), 5),
                    match_status=m.match_status,
                    evidence_frame_indices=m.evidence_frame_indices,
                    unresolved_predicates=m.unresolved_predicates,
                    structural_score=m.structural_score,
                ))
            else:
                other_moments.append(m)

        stats = {
            "status": "applied",
            "added_video": reserve_res.added_video,
            "displaced_video": reserve_res.displaced_video,
            "duplicate_skipped": reserve_res.duplicate_skipped,
            "branch_rank": reserve_res.branch_rank,
            "fallback_reason": reserve_res.fallback_reason,
            "pool_size": reserve_res.pool_size,
            "requested_k": reserve_res.requested_k,
            "valid_gallery_count": score_res.valid_gallery_count,
            "invalid_videos_skipped": len(score_res.invalid_videos_skipped),
            "window_size": self.clip_window_size,
        }
        return pool_moments + other_moments, a5_pool_ids, clip_pool_ids, stats

    def _apply_temporal_rerank(
        self,
        cand_moments: list[RankedMoment],
        query_vec_768: np.ndarray | None,
        top_k_override: int | None = None,
    ) -> tuple[list[RankedMoment], dict[str, Any]]:
        """Apply Section 3.1 NumPy temporal rerank challenger to Top-K base videos."""
        if not cand_moments or query_vec_768 is None:
            return cand_moments, {"scored_count": 0, "reason": "missing_query_or_candidates"}

        if self.all_embeddings is not None and len(self.all_embeddings) > 0:
            emb_mat = self.all_embeddings
        elif self.augmented_embeddings is not None and len(self.augmented_embeddings) > 0 and self.augmented_embeddings.shape[1] >= 768:
            emb_mat = self.augmented_embeddings[:, :768]
        else:
            return cand_moments, {"scored_count": 0, "reason": "missing_embeddings"}

        q_vec = np.asarray(query_vec_768, dtype=np.float32).reshape(-1)
        effective_k = self.temporal_rerank_top_k if top_k_override is None else int(top_k_override)
        top_k = min(effective_k, len(cand_moments))
        head_moments = cand_moments[:top_k]

        raw_pools: list[tuple[int, float, float, bool, int]] = []
        per_video_stats: dict[str, dict[str, Any]] = {}
        for idx, m in enumerate(head_moments):
            vid = m.video_id
            anchor_t = float(m.representative_timestamp_seconds)
            kf_list = self.video_keyframes.get(vid, [])
            if not kf_list:
                per_video_stats[vid] = {"used_fallback": True, "num_frames": 0, "skipped": True}
                continue
            in_win = [
                k for k in kf_list
                if abs(float(k.get("pts_time", 0.0)) - anchor_t) <= self.temporal_rerank_window_sec
            ]
            if in_win:
                selected_kfs = sorted(
                    in_win,
                    key=lambda k: (abs(float(k.get("pts_time", 0.0)) - anchor_t), int(k["faiss_id"])),
                )[: self.temporal_rerank_max_frames]
                used_fallback = False
            else:
                selected_kfs = sorted(
                    kf_list,
                    key=lambda k: (abs(float(k.get("pts_time", 0.0)) - anchor_t), int(k["faiss_id"])),
                )[: self.temporal_rerank_max_frames]
                used_fallback = True

            valid_fids = [int(k["faiss_id"]) for k in selected_kfs if 0 <= int(k["faiss_id"]) < len(emb_mat)]
            if not valid_fids:
                per_video_stats[vid] = {"used_fallback": used_fallback, "num_frames": 0, "skipped": True}
                continue
            pool_sc, spike_gap = compute_temporal_pool_score(
                q_vec,
                emb_mat[valid_fids],
                mode=self.temporal_rerank_mode,
                tau=self.temporal_rerank_tau,
            )
            raw_pools.append((idx, pool_sc, spike_gap, used_fallback, len(valid_fids)))

        if len(raw_pools) < 2:
            return cand_moments, {"scored_count": len(raw_pools), "reason": "insufficient_pool_candidates", "per_video": per_video_stats}

        base_scores = np.array([float(m.ranking_score) for m in head_moments], dtype=np.float64)
        scale_base = float(np.std(base_scores))
        pool_arr = np.array([row[1] for row in raw_pools], dtype=np.float64)
        mu_pool = float(np.mean(pool_arr))
        std_pool = float(np.std(pool_arr))
        if scale_base <= 1e-9 or std_pool <= 1e-9:
            return cand_moments, {"scored_count": len(raw_pools), "reason": "degenerate_variance", "per_video": per_video_stats}

        updated = list(cand_moments)
        lam = float(self.temporal_rerank_lambda)
        for idx, pool_sc, spike_gap, used_fallback, n_frames in raw_pools:
            m = updated[idx]
            z_pool = (pool_sc - mu_pool) / std_pool
            z_clipped = float(np.clip(z_pool, -2.0, 2.0))
            base_sc = float(m.ranking_score)
            new_sc = base_sc + lam * scale_base * z_clipped
            per_video_stats[m.video_id] = {
                "pool_score": round(pool_sc, 6),
                "z_pool": round(z_pool, 6),
                "z_clipped": round(z_clipped, 6),
                "spike_gap": round(spike_gap, 6),
                "used_fallback": used_fallback,
                "num_frames": n_frames,
                "base_score": round(base_sc, 6),
                "new_score": round(new_sc, 6),
            }
            updated[idx] = RankedMoment(
                moment_id=m.moment_id,
                video_id=m.video_id,
                moment_start_seconds=m.moment_start_seconds,
                moment_end_seconds=m.moment_end_seconds,
                start_original_frame_index=m.start_original_frame_index,
                end_original_frame_index=m.end_original_frame_index,
                representative_original_frame_index=m.representative_original_frame_index,
                representative_timestamp_seconds=m.representative_timestamp_seconds,
                ranking_score=new_sc,
                score_type=m.score_type,
                match_status=m.match_status,
                evidence_frame_indices=m.evidence_frame_indices,
                unresolved_predicates=m.unresolved_predicates,
                structural_score=m.structural_score,
            )

        return updated, {
            "scored_count": len(raw_pools),
            "scale_base": round(scale_base, 6),
            "mode": self.temporal_rerank_mode,
            "lambda": lam,
            "per_video": per_video_stats,
        }

    def _ensure_e5_encoder(self) -> bool:
        """Lazy-load intfloat/multilingual-e5-small locally without network calls."""
        if self.e5_tokenizer is not None and self.e5_model is not None:
            return True
        try:
            from transformers import AutoModel, AutoTokenizer

            e5_id = os.environ.get("VIDENTRA_E5_MODEL_ID", "intfloat/multilingual-e5-small")
            e5_rev = os.environ.get("VIDENTRA_E5_REVISION", "c007d7ef6fd86656326059b28395a7a03a7c5846")
            local_e5 = Path("models/text/multilingual-e5-small")
            if e5_id == "intfloat/multilingual-e5-small" and (local_e5 / "config.json").is_file():
                self.e5_tokenizer = AutoTokenizer.from_pretrained(str(local_e5), local_files_only=True)
                model = AutoModel.from_pretrained(str(local_e5), local_files_only=True)
            else:
                self.e5_tokenizer = AutoTokenizer.from_pretrained(e5_id, revision=e5_rev, local_files_only=True)
                model = AutoModel.from_pretrained(e5_id, revision=e5_rev, local_files_only=True)
            target_dtype = preferred_cuda_dtype(self.device)
            try:
                model = model.to(device=self.device, dtype=target_dtype)
            except TypeError:
                model = model.to(self.device)
            model.eval()
            self.e5_model = model
            return True
        except Exception as exc:
            self.e5_tokenizer = None
            self.e5_model = None
            self._degraded_channels["e5_encoder"] = str(exc)
            logger.warning("Failed to load E5 encoder: %s", exc, exc_info=True)
            return False

    def encode_e5_query(self, query: str) -> np.ndarray | None:
        """Encode a query into an L2-normalized 384d float32 E5 vector with RAM LRU + disk cache."""
        q_norm = unicodedata.normalize("NFC", query.strip())
        if not q_norm:
            return None
        prefixed = q_norm if q_norm.startswith("query: ") else f"query: {q_norm}"

        cached = self._e5_memory_cache.get(prefixed)
        if cached is not None:
            self._e5_memory_cache.move_to_end(prefixed)
            return cached.copy()

        if self.e5_cache is not None:
            disk_vec = self.e5_cache.get(prefixed)
            if disk_vec is not None and disk_vec.shape == (384,):
                if self.memory_cache_size:
                    self._e5_memory_cache[prefixed] = disk_vec.copy()
                    self._e5_memory_cache.move_to_end(prefixed)
                    while len(self._e5_memory_cache) > self.memory_cache_size:
                        self._e5_memory_cache.popitem(last=False)
                return disk_vec.copy()

        if not self._ensure_e5_encoder():
            return None

        try:
            enc = self.e5_tokenizer(
                [prefixed],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                out = self.e5_model(**enc)
                hidden = out.last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
                summed = (hidden * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                emb = summed / counts
                emb = emb / emb.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                vec = emb[0].detach().cpu().numpy().astype(np.float32)

            if vec.shape != (384,) or not np.isfinite(vec).all():
                return None

            if self.memory_cache_size:
                self._e5_memory_cache[prefixed] = vec.copy()
                self._e5_memory_cache.move_to_end(prefixed)
                while len(self._e5_memory_cache) > self.memory_cache_size:
                    self._e5_memory_cache.popitem(last=False)
            if self.e5_cache is not None:
                self.e5_cache.set(prefixed, vec)
                self.e5_cache.save()
                if self.e5_cache.last_error:
                    self._degraded_channels["e5_cache"] = self.e5_cache.last_error
            return vec
        except Exception as exc:
            self._degraded_channels["e5_encode"] = str(exc)
            logger.warning("E5 query encoding failed: %s", exc, exc_info=True)
            return None

    def _token_lexical_idf(self, token: str) -> float:
        """Compute normalized corpus IDF multiplier in [0.35, 1.65] for an OCR/ASR token."""
        if self._total_lexical_docs <= 1:
            return 1.0
        t_low = token.lower()
        if self._token_idf_cache:
            return self._token_idf_cache.get(t_low, self._default_token_idf)
        df = int(self._lexical_doc_freq.get(t_low, 0))
        raw_idf = math.log((1.0 + float(self._total_lexical_docs)) / (1.0 + float(df))) + 1.0
        return float(min(1.65, max(0.35, raw_idf / 2.5)))

    def _compute_lexical_quality(
        self,
        branch: str,
        video_id: str,
        ts_key: Any,
        matched_text: str,
        query_tokens: set[str],
    ) -> tuple[float, float]:
        """Return (reliability_score, mean_idf) from calibrated confidence, IDF & specificity."""
        if branch == "ocr":
            raw_conf = float(self.ocr_conf_lookup.get((video_id, int(ts_key)), 0.75))
        else:
            st_i, et_i = ts_key
            raw_conf = float(self.asr_conf_lookup.get((video_id, int(st_i), int(et_i)), 0.70))

        matched_toks = set(_LEX_TOK_RE.findall(matched_text.lower())) if matched_text else set()
        overlap = (query_tokens & matched_toks) if query_tokens else matched_toks
        if not overlap:
            overlap = matched_toks
        if overlap:
            idfs = [self._token_lexical_idf(tok) for tok in overlap]
            mean_idf = float(sum(idfs) / len(idfs))
            avg_len = float(sum(len(tok) for tok in overlap) / len(overlap))
            len_spec = 0.65 + 0.35 * min(1.0, avg_len / 5.0)
        else:
            mean_idf = 1.0
            len_spec = 0.85
        reliability = float(min(1.5, max(0.15, raw_conf * mean_idf * len_spec)))
        return reliability, mean_idf

    @staticmethod
    def _search_e5_faiss_index(
        index: faiss.Index | None,
        manifest: list[dict[str, Any]],
        query_vec_384: np.ndarray | None,
        top_k: int = 20,
    ) -> list[dict[str, Any]]:
        """Shared dense E5 FAISS search helper returning manifest dicts with similarity score."""
        if index is None or not manifest or query_vec_384 is None:
            return []
        try:
            q = np.asarray(query_vec_384, dtype=np.float32).reshape(1, -1)
            k = min(int(top_k), int(index.ntotal))
            if k <= 0:
                return []
            scores, ids = index.search(q, k)
            out: list[dict[str, Any]] = []
            for idx, sc in zip(ids[0].tolist(), scores[0].tolist()):
                if 0 <= idx < len(manifest):
                    item = dict(manifest[idx])
                    item["score"] = float(sc)
                    out.append(item)
            return out
        except Exception as exc:
            logger.warning("E5 FAISS index search failed: %s", exc, exc_info=True)
            return []

    def _search_e5_text_index(self, query_vec_384: np.ndarray | None, top_k: int = 20) -> list[dict[str, Any]]:
        """Optional Phase 7.4 dense E5 speech/OCR search hook (no-op when absent)."""
        return self._search_e5_faiss_index(self.e5_text_index, self.e5_text_manifest, query_vec_384, top_k=top_k)

    def _search_e5_caption_index(self, query_vec_384: np.ndarray | None, top_k: int = 30) -> list[dict[str, Any]]:
        """Optional P8-5 dense E5 VLM keyframe caption search hook (no-op when absent)."""
        return self._search_e5_faiss_index(self.e5_caption_index, self.e5_caption_manifest, query_vec_384, top_k=top_k)

    def _verify_relations(self, query: str, moments: list[RankedMoment]) -> list[dict[str, Any]]:
        """Assess shortlist using interval-contained OCR, ASR, and 2D FrameObjects evidence."""
        from videntra.relations.matcher import GraphMatcher
        if self.last_routing_plan is not None and self.last_routing_plan.original_query.strip() == query.strip():
            graph = self.last_routing_plan.query_graph
        else:
            graph = self.query_decomposer.decompose(query, mode="accurate").query_graph
        matcher = GraphMatcher()
        assessments = []
        for moment in moments:
            start_ms = moment.moment_start_seconds * 1000.0
            end_ms = moment.moment_end_seconds * 1000.0
            evidence = self._collect_moment_evidence(moment.video_id, start_ms, end_ms)
            match = matcher.match(
                graph,
                evidence,
                video_id=moment.video_id,
                moment_window=(moment.moment_start_seconds, moment.moment_end_seconds),
            )
            referenced = {ref for value in match.predicate_evaluations.values() for ref in value.evidence_refs}
            assessments.append({"status": match.overall_status,
                "structural_score": match.structural_score,
                "unresolved_predicates": match.unresolved_predicates,
                "predicates": {key: {"status": value.state.value, "reason": value.reason,
                                     "evidence_refs": value.evidence_refs}
                               for key, value in match.predicate_evaluations.items()},
                "evidence": [{**item, "generator_type": "model", "timestamp_basis": "clip_relative_unverified"}
                             for item in evidence if item["evidence_id"] in referenced],
                "limitations": ["Model observations are not human truth.",
                                "Timestamp mapping and model revision are unverified."]})
        return assessments

    def _video_passes_filters(self, vid: str, filters: dict[str, Any] | None) -> bool:
        """Check whether a video satisfies optional search filters."""
        if not filters:
            return True
        video_ids = filters.get("video_ids")
        if video_ids is not None and vid not in set(video_ids):
            return False
        dataset_filter = filters.get("dataset")
        if dataset_filter:
            allowed_ds = (
                {str(d).strip().lower() for d in dataset_filter if str(d).strip()}
                if isinstance(dataset_filter, (list, tuple, set))
                else {str(dataset_filter).strip().lower()}
            )
            allowed_ds.discard("")
            if allowed_ds and "all" not in allowed_ds:
                vid_ds = self.video_datasets.get(vid) or infer_video_dataset_family(vid)
                if vid_ds not in allowed_ds:
                    return False
        dataset_prefix = filters.get("dataset_prefix")
        if dataset_prefix:
            if isinstance(dataset_prefix, (list, tuple, set)):
                if not any(vid.startswith(str(p)) for p in dataset_prefix):
                    return False
            elif not vid.startswith(str(dataset_prefix)):
                return False
        min_duration = filters.get("min_duration")
        max_duration = filters.get("max_duration")
        if min_duration is not None or max_duration is not None:
            v_dur = self.video_durations.get(vid)
            if v_dur is None:
                kf_list = self.video_keyframes.get(vid, [])
                v_dur = (max(float(kf["pts_time"]) for kf in kf_list) + 2.0) if kf_list else None
            if min_duration is not None and (v_dur is None or v_dur < float(min_duration)):
                return False
            if max_duration is not None and (v_dur is None or v_dur > float(max_duration)):
                return False
        return True

    def _build_stage2_valid_mask(
        self,
        n_total: int,
        filters: dict[str, Any] | None,
    ) -> np.ndarray:
        """Build a boolean mask over FAISS frame IDs passing keyframe and filter checks."""
        if n_total <= 0:
            return np.zeros(0, dtype=bool)
        if n_total >= 128 and not filters:
            sig = (int(n_total), len(self.keyframe_map))
            if self._unfiltered_stage2_mask is not None and self._unfiltered_stage2_sig == sig:
                return self._unfiltered_stage2_mask
            mask = np.zeros(n_total, dtype=bool)
            if self.keyframe_map:
                fids_arr = np.fromiter(
                    (int(fid) for fid in self.keyframe_map if 0 <= int(fid) < n_total),
                    dtype=np.int64,
                )
                if fids_arr.size > 0:
                    mask[fids_arr] = True
            self._unfiltered_stage2_mask = mask
            self._unfiltered_stage2_sig = sig
            return mask
        mask = np.zeros(n_total, dtype=bool)
        vid_pass_cache: dict[str, bool] = {}
        for fid, info in self.keyframe_map.items():
            if not (0 <= fid < n_total):
                continue
            vid = info["video_id"]
            passed = vid_pass_cache.get(vid)
            if passed is None:
                passed = self._video_passes_filters(vid, filters)
                vid_pass_cache[vid] = passed
            if passed:
                mask[fid] = True
        return mask

    @staticmethod
    def _select_topk_valid_frames(
        scores: np.ndarray,
        valid_mask: np.ndarray,
        k: int,
    ) -> tuple[list[int], list[float]]:
        """Select top-K valid frames with deterministic (-score, fid) tie-breaking."""
        if k <= 0 or scores.size == 0 or valid_mask.size == 0:
            return [], []
        usable_mask = valid_mask & np.isfinite(scores)
        valid_fids = np.flatnonzero(usable_mask)
        if valid_fids.size == 0:
            return [], []
        valid_scores = scores[valid_fids].astype(np.float64, copy=False)
        if valid_fids.size <= k:
            order = np.lexsort((valid_fids, -valid_scores))
        else:
            part_idx = np.argpartition(valid_scores, -k)[-k:]
            kth_val = float(np.min(valid_scores[part_idx]))
            # Fall back to exact tie-aware selection on the cutoff boundary if ties exist
            if int(np.count_nonzero(valid_scores >= kth_val)) > k:
                ge_sub = np.flatnonzero(valid_scores >= kth_val)
                sub_order = np.lexsort((valid_fids[ge_sub], -valid_scores[ge_sub]))[:k]
                order = ge_sub[sub_order]
            else:
                order = part_idx[np.lexsort((valid_fids[part_idx], -valid_scores[part_idx]))]
        sel_fids = valid_fids[order].tolist()
        sel_scores = [float(s) for s in scores[valid_fids[order]].tolist()]
        return sel_fids, sel_scores

    @staticmethod
    def _deduplicate_burst_visual_hits(
        vis_hits: Sequence[tuple[int, float]],
        keyframe_map: Mapping[int, Mapping[str, Any]],
        target_depth: int,
        min_pts_gap: float = 0.55,
    ) -> list[tuple[int, float]]:
        """Deduplicate sub-second same-video visual hits up to target_depth, backfilling if sparse."""
        if len(vis_hits) <= target_depth:
            return list(vis_hits)
        dedup_hits: list[tuple[int, float]] = []
        skipped_hits: list[tuple[int, float]] = []
        per_vid_ts: dict[str, list[float]] = defaultdict(list)
        for fid_hit, sc_hit in vis_hits:
            info_hit = keyframe_map.get(fid_hit)
            if info_hit is None:
                continue
            vid_hit = str(info_hit["video_id"])
            t_hit = float(info_hit.get("pts_time", 0.0))
            if all(abs(t_hit - prev_t) >= min_pts_gap for prev_t in per_vid_ts[vid_hit]):
                per_vid_ts[vid_hit].append(t_hit)
                dedup_hits.append((int(fid_hit), float(sc_hit)))
                if len(dedup_hits) >= target_depth:
                    return dedup_hits
            else:
                skipped_hits.append((int(fid_hit), float(sc_hit)))
        if len(dedup_hits) < target_depth and skipped_hits:
            need = target_depth - len(dedup_hits)
            dedup_hits.extend(skipped_hits[:need])
        return dedup_hits

    @staticmethod
    def _count_spaced_adjacent_pairs(
        vid_items: Sequence[tuple[float, float, float, float, str]],
        min_spacing_sec: float = 1.5,
        max_gap_sec: float = 6.0,
    ) -> int:
        """Count temporally distinct adjacent hit pairs without rewarding sub-second burst density."""
        if len(vid_items) <= 1:
            return 0
        sorted_by_time = sorted(vid_items, key=lambda x: x[1])
        spaced = [sorted_by_time[0]]
        last_rep = float(sorted_by_time[0][3])
        for item in sorted_by_time[1:]:
            rep_t = float(item[3])
            if (rep_t - last_rep) >= min_spacing_sec:
                spaced.append(item)
                last_rep = rep_t
        return sum(1 for i in range(len(spaced) - 1) if (spaced[i + 1][1] - spaced[i][2]) <= max_gap_sec)

    def _build_video_level_visual_proposals(
        self,
        frame_scores: np.ndarray | Sequence[tuple[int, float]],
        valid_mask: np.ndarray | None,
        primary_q_768: np.ndarray | None,
        filters: dict[str, Any] | None,
    ) -> tuple[list[tuple[int, float]], dict[str, Any]]:
        """Aggregate valid frame scores to video-level proposals and emit >=1 anchor/video."""
        by_vid: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
        if isinstance(frame_scores, np.ndarray):
            usable = (
                valid_mask & np.isfinite(frame_scores)
                if valid_mask is not None
                else np.isfinite(frame_scores)
            )
            for fid in np.flatnonzero(usable).tolist():
                info = self.keyframe_map.get(fid)
                if info is None:
                    continue
                by_vid[info["video_id"]].append(
                    (int(fid), float(frame_scores[fid]), float(info.get("pts_time", 0.0)))
                )
        else:
            for fid, sc in frame_scores:
                if not math.isfinite(float(sc)):
                    continue
                info = self.keyframe_map.get(int(fid))
                if info is None:
                    continue
                vid = info["video_id"]
                if filters and not self._video_passes_filters(vid, filters):
                    continue
                by_vid[vid].append(
                    (int(fid), float(sc), float(info.get("pts_time", 0.0)))
                )

        if not by_vid:
            return [], {
                "mode": self.video_proposal_mode,
                "selected_videos_count": 0,
                "clip_reserved_count": 0,
                "anchors_emitted": 0,
                "top10_videos": [],
            }

        min_gap = float(self.video_proposal_min_pts_gap)
        vid_max_score: dict[str, float] = {}
        vid_top2_score: dict[str, float] = {}
        for vid, items in by_vid.items():
            # Sort deterministically by (-score, fid)
            items.sort(key=lambda item: (-item[1], item[0]))
            s0 = items[0][1]
            t0 = items[0][2]
            vid_max_score[vid] = s0
            second_score = None
            for _, s_i, t_i in items[1:]:
                if abs(t_i - t0) >= min_gap:
                    second_score = s_i
                    break
            vid_top2_score[vid] = (
                0.5 * (s0 + second_score) if second_score is not None else s0
            )

        if self.video_proposal_mode == "video_max":
            vid_prop_scores = vid_max_score
        elif self.video_proposal_mode == "video_mean_top2_pts":
            vid_prop_scores = vid_top2_score
        elif self.video_proposal_mode == "video_rrf_max_top2":
            rank_max_vids = sorted(vid_max_score, key=lambda v: (-vid_max_score[v], v))
            rank_top2_vids = sorted(vid_top2_score, key=lambda v: (-vid_top2_score[v], v))
            rank_max_map = {v: r for r, v in enumerate(rank_max_vids, 1)}
            rank_top2_map = {v: r for r, v in enumerate(rank_top2_vids, 1)}
            vid_prop_scores = {
                v: (1.0 / (60.0 + rank_max_map[v])) + (1.0 / (60.0 + rank_top2_map[v]))
                for v in by_vid
            }
        else:
            vid_prop_scores = vid_max_score

        ranked_vids = sorted(vid_prop_scores, key=lambda v: (-vid_prop_scores[v], v))
        top_n = min(self.video_proposal_top_n, len(ranked_vids))

        clip_reserved_count = 0
        selected_vids: list[str]
        if self.video_proposal_clip_reserve_ratio > 0.0 and top_n > 0 and primary_q_768 is not None:
            n_reserve = max(1, int(round(top_n * float(self.video_proposal_clip_reserve_ratio))))
            n_reserve = min(n_reserve, max(0, top_n - 1))
            clip_idx = self._ensure_clip_branch_index() if n_reserve > 0 else None
            clip_order: list[str] = []
            if clip_idx is not None and clip_idx.video_ids:
                valid_gallery = [
                    v for v in clip_idx.video_ids if v in by_vid and self._video_passes_filters(v, filters)
                ]
                if valid_gallery:
                    q_arr = np.asarray(primary_q_768, dtype=np.float32).reshape(-1)
                    if q_arr.size > 0 and np.isfinite(q_arr).all() and float(np.linalg.norm(q_arr)) > 1e-8:
                        c_res = score_clip_branch(
                            clip_idx,
                            q_arr,
                            valid_video_ids=valid_gallery,
                            window_size=self.clip_window_size,
                        )
                        clip_order = list(c_res.branch_order)
            n_vis = top_n - len(clip_order[:n_reserve]) if clip_order else top_n
            selected_vids = ranked_vids[:max(n_vis, 0)]
            seen_sel = set(selected_vids)
            for cv in clip_order:
                if len(selected_vids) >= top_n:
                    break
                if cv not in seen_sel and cv in by_vid:
                    selected_vids.append(cv)
                    seen_sel.add(cv)
                    clip_reserved_count += 1
            for rv in ranked_vids:
                if len(selected_vids) >= top_n:
                    break
                if rv not in seen_sel:
                    selected_vids.append(rv)
                    seen_sel.add(rv)
        else:
            selected_vids = ranked_vids[:top_n]

        anchors_per_video = max(1, int(self.video_proposal_anchors_per_video))
        emitted: list[tuple[int, float]] = []
        for vid in selected_vids:
            chosen_ts: list[float] = []
            for fid, sc, t_sec in by_vid[vid]:
                if not chosen_ts or all(abs(t_sec - ct) >= min_gap for ct in chosen_ts):
                    emitted.append((fid, sc))
                    chosen_ts.append(t_sec)
                    if len(chosen_ts) >= anchors_per_video:
                        break
        emitted.sort(key=lambda item: (-item[1], item[0]))
        stats = {
            "mode": self.video_proposal_mode,
            "selected_videos_count": len(selected_vids),
            "clip_reserved_count": clip_reserved_count,
            "anchors_emitted": len(emitted),
            "top10_videos": selected_vids[:10],
        }
        return emitted, stats

    @staticmethod
    def _classify_modality_intent(
        query: str,
        routing_plan: ModalityRoutingPlan | None,
        quoted_phrases: list[str],
    ) -> str:
        """Classify query modality intent into explicit_ocr, explicit_asr, mixed_multimodal, or pure_visual."""
        return classify_modality_intent(query, routing_plan, quoted_phrases)

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "accurate",
        ranking_mode: str = "diverse_video",
        filters: dict[str, Any] | None = None,
        ablation_config: str = "A5",
        lean_vpg: bool | None = None,
        stage_callback: Callable[[str, dict[str, Any]], None] | None = None,
        translate_vi: bool = True,
        diversity_lambda: float | None = None,
        ground_full_top_k: bool | None = None,
    ) -> list[RankedMoment]:
        """Execute full 7-stage multimodal search pipeline."""
        if not query.strip() or self.augmented_embeddings is None or len(self.augmented_embeddings) == 0:
            self.last_timings = {}
            self.last_diagnostics = {}
            self.last_translation_info = None
            self._last_clip_score_res = None
            self._last_primary_q_768 = None
            return []

        t_start = time.perf_counter()
        original_query = query
        self._last_original_query = original_query
        self.last_translation_info = None
        if translate_vi and self.translator is not None:
            tr_res = self.translator.translate_query(original_query)
            self.last_translation_info = tr_res.to_dict()
            if tr_res.applied and tr_res.translated_text:
                query = tr_res.translated_text

        video_curve_cache: dict[str, tuple[list[float], np.ndarray]] = {}
        viterbi_availability: dict[str, dict[str, str]] = {}
        grounder_traces: dict[str, dict[str, Any]] = {}
        grounder_backend_telemetry: list[dict[str, Any]] = []
        self._last_event_intervals = {}
        self._last_clip_score_res = None
        self._last_primary_q_768 = None

        # =========================================================================
        # Stage 1: Query Analysis & Vector Construction (864d with B5, B6, C1)
        # =========================================================================
        from videntra.pipelines.context import (
            FinalizeStageConfig,
            FinalizeStageDeps,
            LexicalStageDeps,
            Stage6CandidateDeps,
            Stage6RerankDeps,
            VisualStageCallbacks,
            VisualStageConfig,
            VisualStageIndexView,
        )

        qa = analyze_query_stage(
            query_decomposer=self.query_decomposer,
            extract_event_chain_fn=self._extract_event_chain_from_plan,
            prepare_fts5_fn=self.prepare_fts5_query_and_tokens,
            original_query=original_query,
            query=query,
            mode=mode,
            ablation_config=ablation_config,
        )
        self.last_routing_plan = qa.routing_plan
        routing_plan = qa.routing_plan
        active_event_chain = qa.active_event_chain
        temporal_edges = qa.temporal_edges
        event_chain_source = qa.event_chain_source
        obj_reqs = qa.obj_reqs
        fts_query = qa.fts_query
        quoted_phrases = qa.quoted_phrases
        high_spec_tokens = qa.high_spec_tokens
        low_spec_tokens = qa.low_spec_tokens
        proper_nouns_lower = qa.proper_nouns_lower
        p1 = qa.p1
        p2 = qa.p2
        sub_clauses = qa.sub_clauses
        sub_clause_ids = qa.sub_clause_ids
        sub_clause_rels = qa.sub_clause_rels
        t_parse_end = qa.t_parse_end

        use_lean_cascade = self.lean_vpg_cascade if lean_vpg is None else bool(lean_vpg)
        should_try_lean = bool(
            mode != "fast"
            and use_lean_cascade
            and ablation_config not in ("A0", "A1")
            and self.enable_grounder_v2
            and self.multibackbone_features_dir is not None
        )

        def _compute_768_and_864() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            vecs = self.encode_texts([p1, p2] + sub_clauses)
            ens_v = 0.75 * vecs[0] + 0.25 * vecs[1]
            ens_v /= (np.linalg.norm(ens_v) + 1e-8)
            pq_768 = ens_v.reshape(1, -1)
            self._last_primary_q_768 = pq_768.copy()
            pq_864 = build_query_864d_vector(
                pq_768,
                query,
                self.coco_idf_map,
                precomputed_obj_reqs=obj_reqs,
            )
            return vecs, pq_768, pq_864, pq_864.reshape(1, -1)

        batch_vecs: np.ndarray | None = None
        primary_q_768: np.ndarray | None = None
        primary_q_864: np.ndarray | None = None
        primary_q_864_mat: np.ndarray | None = None
        if (not should_try_lean) or (self.defer_768_encode_mode == "always"):
            batch_vecs, primary_q_768, primary_q_864, primary_q_864_mat = _compute_768_and_864()
        t_encode_end = time.perf_counter()
        modality_intent = self._classify_modality_intent(query, routing_plan, quoted_phrases)

        # Fast mode exit: visual vector search only
        if mode == "fast":
            fast_out = execute_fast_search(
                aug_index=self.aug_index,
                keyframe_map=self.keyframe_map,
                video_durations=self.video_durations,
                search_depth=self.search_depth,
                video_passes_filters_fn=self._video_passes_filters,
                original_query=original_query,
                primary_q_864_mat=primary_q_864_mat,
                top_k=top_k,
                ranking_mode=ranking_mode,
                filters=filters,
                t_start=t_start,
                t_parse_end=t_parse_end,
                t_encode_end=t_encode_end,
            )
            self._last_evidence_pool = fast_out.evidence_pool
            self.last_timings = fast_out.timings
            return fast_out.moments

        lean_fallback_reasons: list[str] = []
        if should_try_lean:
            lean_clauses = list(sub_clauses) if sub_clauses else [query]
            lean_clause_ids = list(sub_clause_ids) if sub_clause_ids else ["e0"]
            lean_clause_rels = list(sub_clause_rels) if sub_clause_rels else ["start"]
            lean_out = self._run_lean_vpg_cascade(
                query=query,
                top_k=top_k,
                ranking_mode=ranking_mode,
                filters=filters,
                ablation_config=ablation_config,
                routing_plan=routing_plan,
                modality_intent=modality_intent,
                sub_clauses=lean_clauses,
                sub_clause_ids=lean_clause_ids,
                sub_clause_rels=lean_clause_rels,
                temporal_edges=temporal_edges,
                event_chain_source=event_chain_source,
                fallback_reason_out=lean_fallback_reasons,
                primary_q_864_mat=primary_q_864_mat,
                t_start=t_start,
                t_parse_end=t_parse_end,
                t_encode_end=t_encode_end,
                stage_callback=stage_callback,
                diversity_lambda=diversity_lambda,
                lazy_864_fn=_compute_768_and_864,
                ground_full_top_k=ground_full_top_k,
            )
            if lean_out is not None:
                return lean_out
        if batch_vecs is None or primary_q_768 is None or primary_q_864 is None or primary_q_864_mat is None:
            t_laz0 = time.perf_counter()
            batch_vecs, primary_q_768, primary_q_864, primary_q_864_mat = _compute_768_and_864()
            t_encode_end += time.perf_counter() - t_laz0
        stage2_fallback_reason = lean_fallback_reasons[0] if lean_fallback_reasons else None

        # Stages 2 & 2b: Visual FAISS / multi-clause alignment + parallel VideoPrism
        vis_cfg = VisualStageConfig(
            search_depth=self.search_depth,
            enable_grounder_v2=self.enable_grounder_v2,
            enable_grounder_trace=self.enable_grounder_trace,
            grounder_v2_top_k_videos=self.grounder_v2_top_k_videos,
            multibackbone_features_dir=self.multibackbone_features_dir,
            video_proposal_mode=self.video_proposal_mode,
            stage2_selection_mode=self.stage2_selection_mode,
            enable_videoprism=self.enable_videoprism,
            videoprism_top_n=self.videoprism_top_n,
        )
        vis_idx = VisualStageIndexView(
            aug_index=self.aug_index,
            index=self.index,
            augmented_embeddings=self.augmented_embeddings,
            all_embeddings=self.all_embeddings,
            coco_idf_map=self.coco_idf_map,
            keyframe_map=self.keyframe_map,
            video_keyframes=self.video_keyframes,
            video_kf_fids=self.video_kf_fids,
            video_kf_pts=self.video_kf_pts,
            video_kf_matrix=self.video_kf_matrix,
            video_durations=self.video_durations,
            detector_covered_videos=self.detector_covered_videos,
            keyframe_obj_summary=self.keyframe_obj_summary,
            keyframe_obj_window=self.keyframe_obj_window,
            video_objects=self.video_objects,
            video_obj_pts=self.video_obj_pts,
            videoprism_retriever=self.videoprism_retriever,
        )
        vis_cbs = VisualStageCallbacks(
            compute_768_and_864_sims_fn=self._compute_768_and_864_sims,
            build_stage2_valid_mask_fn=self._build_stage2_valid_mask,
            select_topk_valid_frames_fn=self._select_topk_valid_frames,
            build_video_level_visual_proposals_fn=self._build_video_level_visual_proposals,
            deduplicate_burst_visual_hits_fn=self._deduplicate_burst_visual_hits,
            batch_localize_grounder_v2_fn=self._batch_localize_with_grounder_v2,
            localize_grounder_v2_fn=self._localize_with_grounder_v2,
            build_clause_multimodal_curves_fn=self._build_clause_multimodal_curves,
            video_passes_filters_fn=self._video_passes_filters,
        )
        self._active_query_sims = None
        vis_out, video_seq_scores = run_visual_and_videoprism_stage(
            vis_cfg,
            vis_idx,
            vis_cbs,
            query=query,
            ablation_config=ablation_config,
            filters=filters,
            routing_plan=routing_plan,
            sub_clauses=sub_clauses,
            sub_clause_ids=sub_clause_ids,
            sub_clause_rels=sub_clause_rels,
            obj_reqs=obj_reqs,
            batch_vecs=batch_vecs,
            primary_q_768=primary_q_768,
            primary_q_864=primary_q_864,
            primary_q_864_mat=primary_q_864_mat,
        )
        self._active_query_sims = vis_out.active_query_sims

        # Stage 3: Specificity-sorted FTS5 (OCR/ASR), dense E5, and caption recall
        lex_deps = LexicalStageDeps(
            db_conn=self.db_conn,
            e5_text_index=self.e5_text_index,
            e5_caption_index=self.e5_caption_index,
            has_vlm_caption_fts=self.has_vlm_caption_fts,
            is_vlm_caption_dense_enabled_fn=self._is_vlm_caption_dense_enabled,
            is_vlm_caption_lexical_enabled_fn=self._is_vlm_caption_lexical_enabled,
            compute_lexical_quality_fn=self._compute_lexical_quality,
            encode_e5_query_fn=self.encode_e5_query,
            search_e5_text_index_fn=self._search_e5_text_index,
            search_e5_caption_index_fn=self._search_e5_caption_index,
            lookup_true_visual_sim_fn=self.lookup_true_visual_sim,
            video_passes_filters_fn=self._video_passes_filters,
        )
        lex_out = run_lexical_stage(
            lex_deps,
            query=query,
            ablation_config=ablation_config,
            filters=filters,
            routing_plan=routing_plan,
            fts_query=fts_query,
            quoted_phrases=quoted_phrases,
            high_spec_tokens=high_spec_tokens,
            low_spec_tokens=low_spec_tokens,
            visual_candidates=vis_out.visual_candidates,
            primary_q_864=primary_q_864,
            primary_q_768=primary_q_768,
            video_curve_cache=vis_out.video_curve_cache,
        )

        # Stage 4: Multimodal temporal clustering & order-invariant RRF
        clustering = cluster_multimodal_candidates(
            videoprism_union_k=self.videoprism_union_k,
            video_keyframes=self.video_keyframes,
            lookup_true_visual_sim_fn=self.lookup_true_visual_sim,
            visual_candidates=vis_out.visual_candidates,
            ocr_candidates=lex_out.ocr_candidates,
            asr_candidates=lex_out.asr_candidates,
            caption_only_candidates=lex_out.caption_only_candidates,
            caption_ordered_vids=lex_out.caption_ordered_vids,
            vp_retrieval_res=vis_out.vp_retrieval_res,
            vp_rank_map=vis_out.vp_rank_map,
            primary_q_864=primary_q_864,
            primary_q_768=primary_q_768,
            video_curve_cache=vis_out.video_curve_cache,
        )

        # Stage 5: Gated lexical-visual fusion (Case A/B/C & pure-ASR/OCR suppression)
        fusion = fuse_lexical_visual_clusters(
            clustering.clusters,
            high_spec_tokens=high_spec_tokens,
            low_spec_tokens=low_spec_tokens,
            proper_nouns_lower=proper_nouns_lower,
            quoted_phrases=quoted_phrases,
            modality_intent=modality_intent,
            routing_plan=routing_plan,
            disable_pure_visual_lexical_bonus=self.disable_pure_visual_lexical_bonus,
        )

        # Stage 6: Candidate feature assembly & multi-signal reranking
        s6_cand_deps = Stage6CandidateDeps(
            all_embeddings=self.all_embeddings,
            all_embeddings_unit_norm=self._all_embeddings_unit_norm,
            augmented_embeddings=self.augmented_embeddings,
            temporal_context_768=self.temporal_context_768,
            spatial_patches=self.spatial_patches,
            video_keyframes=self.video_keyframes,
            video_kf_pts=self.video_kf_pts,
            video_kf_fids_arr=self._video_kf_fids_arr,
            video_durations=self.video_durations,
            dedup_video_objects=self._dedup_video_objects,
            dedup_video_obj_pts=self._dedup_video_obj_pts,
            detector_covered_videos=self.detector_covered_videos,
            videoprism_retriever=self.videoprism_retriever,
            spatial_action_verifier=self.spatial_action_verifier,
            stage5_seq_blend_weight=self.stage5_seq_blend_weight,
            is_spatial_patches_enabled_fn=self._is_spatial_patches_enabled,
            video_passes_filters_fn=self._video_passes_filters,
            count_spaced_adjacent_pairs_fn=self._count_spaced_adjacent_pairs,
            video_top2_visual_scores_fn=self._video_top2_visual_scores,
            score_late_interaction_window_fn=self._score_late_interaction_window,
        )
        s6_cands = build_stage6_candidates(
            s6_cand_deps,
            query=query,
            ablation_config=ablation_config,
            filters=filters,
            routing_plan=routing_plan,
            sub_clauses=sub_clauses,
            high_spec_tokens=high_spec_tokens,
            proper_nouns_lower=proper_nouns_lower,
            quoted_phrases=quoted_phrases,
            visual_candidates=vis_out.visual_candidates,
            clusters=clustering.clusters,
            clusters_by_video=clustering.clusters_by_video,
            by_video_raw=fusion.by_video_raw,
            video_seq_scores=video_seq_scores,
            video_min_clause_sim=vis_out.video_min_clause_sim,
            active_sims_768_all=vis_out.active_sims_768_all,
            clause_sims_all=vis_out.clause_sims_all,
            primary_q_768=primary_q_768,
            primary_q_864=primary_q_864,
        )
        s6_rerank_deps = Stage6RerankDeps(
            enable_videoprism=self.enable_videoprism,
            videoprism_retriever=self.videoprism_retriever,
            videoprism_rerank_top_k=self.videoprism_rerank_top_k,
            videoprism_rerank_weight=self.videoprism_rerank_weight,
            ltr_ranker=self.ltr_ranker,
            ltr_blend_weight=self.ltr_blend_weight,
            skip_ltr_on_multievent=self.skip_ltr_on_multievent,
            enable_grounder_v2=self.enable_grounder_v2,
            enable_clip_consensus_boost=self.enable_clip_consensus_boost,
            enable_clip_branch=self.enable_clip_branch,
            all_embeddings_unit_norm=self._all_embeddings_unit_norm,
            temporal_rerank_lambda=self.temporal_rerank_lambda,
            temporal_rerank_top_k=self.temporal_rerank_top_k,
            grounder_dp_rerank_weight=self.grounder_dp_rerank_weight,
            grounder_vpg_rerank_weight=self.grounder_vpg_rerank_weight,
            grounder_vpg_alpha=self.grounder_vpg_alpha,
            grounder_vpg_beta=self.grounder_vpg_beta,
            is_temporal_rerank_enabled_fn=self._is_temporal_rerank_enabled,
            build_ranked_videos_fn=self._build_ranked_videos,
            apply_clip_consensus_boost_fn=self._apply_clip_consensus_boost,
            apply_clip_reserve_stage_fn=self._apply_clip_reserve_stage,
            apply_temporal_rerank_fn=self._apply_temporal_rerank,
        )
        s6_rerank = rerank_stage6_candidates(
            s6_rerank_deps,
            query=query,
            top_k=top_k,
            ablation_config=ablation_config,
            filters=filters,
            sub_clauses=sub_clauses,
            cand_moments=s6_cands.cand_moments,
            cand_ltr_features=s6_cands.cand_ltr_features,
            vid_ltr_eligible=fusion.vid_ltr_eligible,
            per_video_exact_span=fusion.per_video_exact_span,
            vp_retrieval_res=vis_out.vp_retrieval_res,
            vp_rank_map=vis_out.vp_rank_map,
            video_event_chains=vis_out.video_event_chains,
            vpg_rerank_signals=vis_out.vpg_rerank_signals,
            active_sims_768_all=vis_out.active_sims_768_all,
            primary_q_768=primary_q_768,
        )
        self._last_clip_score_res = s6_rerank.clip_score_res
        t_fusion_end = time.perf_counter()

        # Stage 6 refinement (DP/Soft-NMS/VLM/diagnostics) & Stage 7 diversity output
        fin_cfg = FinalizeStageConfig(
            enable_grounder_v2=self.enable_grounder_v2,
            enable_grounder_trace=self.enable_grounder_trace,
            grounder_stage6_fallback_top_k=self.grounder_stage6_fallback_top_k,
            multibackbone_features_dir=self.multibackbone_features_dir,
            enable_videoprism=self.enable_videoprism,
            p85_coverage_mode=self.p85_coverage_mode,
            stage2_selection_mode=self.stage2_selection_mode,
            video_proposal_mode=self.video_proposal_mode,
            video_proposal_top_n=self.video_proposal_top_n,
            video_proposal_anchors_per_video=self.video_proposal_anchors_per_video,
            video_proposal_min_pts_gap=self.video_proposal_min_pts_gap,
            video_proposal_clip_reserve_ratio=self.video_proposal_clip_reserve_ratio,
            disable_pure_visual_lexical_bonus=self.disable_pure_visual_lexical_bonus,
            enable_spatial_patches=self.enable_spatial_patches,
            enable_vlm_caption_lexical=self.enable_vlm_caption_lexical,
            enable_vlm_caption_dense=self.enable_vlm_caption_dense,
            enable_temporal_rerank=self.enable_temporal_rerank,
            temporal_rerank_mode=self.temporal_rerank_mode,
            temporal_rerank_lambda=self.temporal_rerank_lambda,
            temporal_rerank_top_k=self.temporal_rerank_top_k,
            temporal_rerank_window_sec=self.temporal_rerank_window_sec,
            temporal_rerank_max_frames=self.temporal_rerank_max_frames,
            temporal_rerank_tau=self.temporal_rerank_tau,
            enable_clip_branch=self.enable_clip_branch,
            enable_clip_consensus_boost=self.enable_clip_consensus_boost,
            clip_reserve_k=self.clip_reserve_k,
            clip_window_size=self.clip_window_size,
            ltr_blend_weight=self.ltr_blend_weight,
            fast_reranker_mode=self.fast_reranker_mode,
            has_frame_object_runs=self._has_frame_object_runs,
            detector_covered_videos_count=len(self.detector_covered_videos),
            vlm_rerank_enabled=bool(self.vlm_reranker is not None and self.vlm_reranker.enabled),
            last_translation_info=self.last_translation_info,
        )
        fin_deps = FinalizeStageDeps(
            db_conn=self.db_conn,
            video_keyframes=self.video_keyframes,
            video_durations=self.video_durations,
            video_kf_pts=self.video_kf_pts,
            video_kf_fids_arr=self._video_kf_fids_arr,
            all_embeddings=self.all_embeddings,
            videoprism_retriever=self.videoprism_retriever,
            query_decomposer=self.query_decomposer,
            batch_localize_grounder_v2_fn=self._batch_localize_with_grounder_v2,
            localize_grounder_v2_fn=self._localize_with_grounder_v2,
            compute_video_visual_curve_fn=self._compute_video_visual_curve,
            apply_vlm_reranker_fn=self._apply_vlm_reranker,
            build_ranked_videos_fn=self._build_ranked_videos,
            build_degraded_diagnostics_fn=self._build_degraded_diagnostics,
        )
        fin_out = refine_and_finalize_moments(
            fin_cfg,
            fin_deps,
            original_query=original_query,
            query=query,
            top_k=top_k,
            ranking_mode=ranking_mode,
            ablation_config=ablation_config,
            modality_intent=modality_intent,
            qa=qa,
            vis_out=vis_out,
            lex_out=lex_out,
            clustering=clustering,
            fusion=fusion,
            s6_cands=s6_cands,
            s6_rerank=s6_rerank,
            stage2_fallback_reason=stage2_fallback_reason,
            primary_q_768=primary_q_768,
            primary_q_864=primary_q_864,
            t_start=t_start,
            t_encode_end=t_encode_end,
            t_fusion_end=t_fusion_end,
        )
        self._active_query_sims = fin_out.active_query_sims
        self.last_timings = fin_out.timings
        self.last_diagnostics = fin_out.diagnostics
        return fin_out.moments

    def close(self) -> None:
        """Close SQLite persistent connection and persist any dirty disk cache."""
        self._active_query_sims = None
        self._text_memory_cache.clear()
        self._e5_memory_cache.clear()
        if self.cache is not None:
            self.cache.save()
        if self.e5_cache is not None:
            self.e5_cache.save()
        if self.db_conn is not None:
            try:
                self.db_conn.close()
            except Exception as exc:
                self._degraded_channels["db_close"] = str(exc)
                logger.warning("Failed to close SQLite connection: %s", exc, exc_info=True)
            self.db_conn = None
        if self._grounder_v2 is not None:
            self._grounder_v2 = None
            self._grounder_v2_load_attempted = False
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        if hasattr(self.query_decomposer, "unload"):
            try:
                self.query_decomposer.unload()
            except Exception:
                pass

    def __enter__(self) -> UnifiedMultimodalSearchPipeline:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
