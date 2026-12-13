"""Result assembly, keyframe index mapping, and ranking fusion helpers."""
from __future__ import annotations

import heapq
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.query.rules import COCO_SYNONYM_MAP
from videntra.retrieval.visual import RankedMoment

__all__ = [
    "unified_result_dict",
    "resolve_moment_frame_indices",
    "select_best_scoring_keyframe",
    "compute_order_invariant_rrf",
    "fast_object_boost_from_summary",
    "build_ranked_videos",
]


def unified_result_dict(
    moment: RankedMoment,
    snapshot_id: str,
    *,
    video_duration_seconds: float | None = None,
) -> dict[str, Any]:
    """Serialize RankedMoment without inventing ledger, model, or snapshot provenance."""
    result = moment.to_result_dict()
    result["source_video_id"] = None
    if video_duration_seconds is not None and video_duration_seconds > 0.0:
        result["video_duration_seconds"] = round(float(video_duration_seconds), 3)
    result["timing_metadata"].update(
        {
            "time_base": None,
            "timeline_revision": None,
            "boundary_uncertainty_seconds": None,
        }
    )
    for evidence in result["evidence"]:
        if evidence["original_decoded_frame_index"] != moment.representative_original_frame_index:
            evidence["timestamp_us"] = None
    result["provenance"] = {
        "synthetic": None,
        "index_snapshot": snapshot_id,
        "snapshot_verified": False,
        "model_manifest": None,
        "query_graph_version": None,
        "media_sha256": None,
        "run_id": None,
    }
    return result


def resolve_moment_frame_indices(
    kf_list: list[dict[str, Any]],
    start_sec: float,
    end_sec: float,
    best_kf_pos: int,
) -> tuple[int, int, int, tuple[int, ...]]:
    """Resolve decoded source_frame_index values for start, end, representative, and evidence frames."""
    if not kf_list:
        return 0, 0, 0, ()
    pos = max(0, min(int(best_kf_pos), len(kf_list) - 1))
    raw_rep = kf_list[pos].get("source_frame_index")
    rep_orig_idx = int(raw_rep) if raw_rep is not None else 0
    in_win = [
        k for k in kf_list
        if start_sec <= float(k.get("pts_time", 0.0)) <= end_sec
    ]
    if not in_win:
        in_win = [kf_list[pos]]
    raw_start = in_win[0].get("source_frame_index")
    raw_end = in_win[-1].get("source_frame_index")
    start_orig_idx = int(raw_start) if raw_start is not None else rep_orig_idx
    end_orig_idx = int(raw_end) if raw_end is not None else rep_orig_idx
    evidence_indices = tuple(
        int(k["source_frame_index"]) if k.get("source_frame_index") is not None else 0
        for k in in_win[:5]
    )
    return start_orig_idx, end_orig_idx, rep_orig_idx, evidence_indices


def select_best_scoring_keyframe(
    kf_list: Sequence[Mapping[str, Any]],
    start_sec: float,
    end_sec: float,
    *,
    mb_pts: np.ndarray | None = None,
    mb_frame_scores: np.ndarray | None = None,
    kf_matrix: np.ndarray | None = None,
    query_vec_768: np.ndarray | None = None,
) -> tuple[int, float, float]:
    """Select the highest-scoring representative keyframe within [start_sec, end_sec]."""
    if not kf_list:
        return 0, 0.5 * (float(start_sec) + float(end_sec)), 0.0

    win_indices = [
        i for i, k in enumerate(kf_list)
        if float(start_sec) - 1e-6 <= float(k.get("pts_time", 0.0)) <= float(end_sec) + 1e-6
    ]
    if not win_indices:
        mid_t = 0.5 * (float(start_sec) + float(end_sec))
        best_i = min(range(len(kf_list)), key=lambda i: abs(float(kf_list[i].get("pts_time", 0.0)) - mid_t))
        win_indices = [best_i]

    has_mb = (
        mb_pts is not None
        and mb_frame_scores is not None
        and len(mb_pts) > 0
        and len(mb_frame_scores) == len(mb_pts)
    )
    has_768 = (
        kf_matrix is not None
        and query_vec_768 is not None
        and len(kf_matrix) == len(kf_list)
        and query_vec_768.shape[-1] == kf_matrix.shape[-1]
    )
    sims_768 = (kf_matrix @ query_vec_768) if has_768 else None  # type: ignore[operator]

    if not has_mb and sims_768 is None:
        mid_t = 0.5 * (float(start_sec) + float(end_sec))
        best_i = min(win_indices, key=lambda i: abs(float(kf_list[i].get("pts_time", 0.0)) - mid_t))
        return best_i, float(kf_list[best_i].get("pts_time", mid_t)), 0.0

    best_i = win_indices[0]
    best_sc = -1e18
    for idx in win_indices:
        pts_k = float(kf_list[idx].get("pts_time", 0.0))
        sc = 0.0
        if has_mb:
            nearest_mb = int(np.argmin(np.abs(mb_pts - pts_k)))  # type: ignore[operator]
            sc += float(mb_frame_scores[nearest_mb])  # type: ignore[index]
        if sims_768 is not None:
            sc += 0.35 * float(sims_768[idx]) if has_mb else float(sims_768[idx])
        if sc > best_sc:
            best_sc = sc
            best_i = idx
    return best_i, float(kf_list[best_i].get("pts_time", 0.0)), float(best_sc)


def compute_order_invariant_rrf(rrf_list: list[float]) -> float:
    """Compute order-invariant RRF fusion score: r_1 + 0.35 * sum(r_j for j in 2..min(M,3))."""
    if not rrf_list:
        return 0.0
    sorted_r = sorted(rrf_list, reverse=True)
    r1 = sorted_r[0]
    tail_sum = sum(sorted_r[1:min(len(sorted_r), 3)])
    return float(r1 + 0.35 * tail_sum)


def fast_object_boost_from_summary(
    object_requirements: Sequence[dict[str, Any]],
    summary_dict: dict[str, tuple[float, int]],
    base_match_boost: float = 0.15,
    cardinality_boost: float = 0.10,
    no_object_penalty: float = 0.10,
    *,
    detector_ran: bool = True,
) -> float:
    """O(1) per-requirement calculation using pre-grouped FrameObjects summary."""
    if not object_requirements:
        return 0.0
    if not summary_dict:
        if not detector_ran:
            return 0.0
        only_person = all(
            (r.get("canonical_class") or COCO_SYNONYM_MAP.get(str(r.get("class_name", "")).lower(), str(r.get("class_name", "")).lower())) == "person"
            for r in object_requirements
        )
        return -0.02 if only_person else -float(no_object_penalty)

    total_boost = 0.0
    has_any_target_match = False
    for req in object_requirements:
        canonical_class = req.get("canonical_class") or COCO_SYNONYM_MAP.get(str(req.get("class_name", "")).lower(), str(req.get("class_name", "")).lower())
        entry = summary_dict.get(canonical_class)
        if entry is not None:
            has_any_target_match = True
            best_conf, max_frame_count = entry
            req_count = int(req.get("cardinality", req.get("count", 1)))
            is_satisfied = max_frame_count >= req_count
            if canonical_class == "person":
                match_boost = 0.04 * best_conf
                card_boost = (0.14 if req_count >= 2 else 0.02) if is_satisfied else (-0.04 if req_count >= 2 else 0.0)
            else:
                match_boost = base_match_boost * best_conf
                card_boost = cardinality_boost if is_satisfied else 0.0
            total_boost += (match_boost + card_boost)

    if not has_any_target_match:
        only_person = all(
            (r.get("canonical_class") or COCO_SYNONYM_MAP.get(str(r.get("class_name", "")).lower(), str(r.get("class_name", "")).lower())) == "person"
            for r in object_requirements
        )
        return -0.02 if only_person else -float(no_object_penalty)
    return float(round(total_boost, 4))


def build_ranked_videos(
    moments: Sequence[RankedMoment],
    candidate_moments: Sequence[RankedMoment] = (),
    top_k: int | None = None,
) -> list[RankedMoment]:
    """Deduplicate scored moments by video_id keeping each video's best score with stable tie-break."""
    best_by_vid: dict[str, RankedMoment] = {}
    for m in moments:
        prev = best_by_vid.get(m.video_id)
        if prev is None or float(m.ranking_score) > float(prev.ranking_score):
            best_by_vid[m.video_id] = m
    if candidate_moments and candidate_moments is not moments:
        seen_in_primary = set(best_by_vid)
        for m in candidate_moments:
            if m.video_id in seen_in_primary:
                continue
            prev = best_by_vid.get(m.video_id)
            if prev is None or float(m.ranking_score) > float(prev.ranking_score):
                best_by_vid[m.video_id] = m
    vals = best_by_vid.values()
    if top_k is not None and 0 < top_k * 2 < len(best_by_vid):
        return heapq.nsmallest(
            top_k,
            vals,
            key=lambda m: (-float(m.ranking_score), str(m.video_id), float(m.moment_start_seconds)),
        )
    ranked = sorted(
        vals,
        key=lambda m: (-float(m.ranking_score), str(m.video_id), float(m.moment_start_seconds)),
    )
    return ranked[:top_k] if top_k is not None else ranked
