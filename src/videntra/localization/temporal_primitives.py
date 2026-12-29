"""Low-level temporal DP and Voronoi edge primitives shared across localization and retrieval.

Kept strictly free of ``videntra.retrieval`` and ``torch`` imports to maintain an acyclic DAG:
``localization.temporal_primitives -> localization.refine -> retrieval.alignment``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

__all__ = [
    "ViterbiLocalizationResult",
    "viterbi_subevent_localization",
    "voronoi_frame_edges",
    "_voronoi_frame_edges",
    "solve_pairwise_soft_dp",
    "_solve_pairwise_soft_dp",
]


@dataclass(frozen=True)
class ViterbiLocalizationResult:
    """Output of Sub-Event Viterbi Chronological Localization (SE-Viterbi)."""

    best_score: float
    avg_score: float
    selected_indices: tuple[int, ...]
    start_sec: float
    end_sec: float


def voronoi_frame_edges(
    ts: Sequence[float],
    v_dur_sec: float | None = None,
) -> tuple[list[float], list[float]]:
    """Compute contiguous non-overlapping ``[left_i, right_i]`` intervals around sorted timestamps."""
    m_v = len(ts)
    if m_v == 0:
        return [], []
    eff_dur = float(v_dur_sec) if v_dur_sec is not None else max(float(ts[-1]) + 2.0, 2.0)
    if m_v == 1:
        half = min(2.0, max(0.5, 0.25 * eff_dur))
        return [max(0.0, float(ts[0]) - half)], [min(eff_dur, max(float(ts[0]) + 0.1, float(ts[0]) + half))]

    mids = [0.5 * (float(ts[i]) + float(ts[i + 1])) for i in range(m_v - 1)]
    first_half = max(0.25, 0.5 * (float(ts[1]) - float(ts[0])))
    last_half = max(0.25, 0.5 * (float(ts[-1]) - float(ts[-2])))
    lefts = [max(0.0, float(ts[0]) - first_half)] + mids
    rights = mids + [min(eff_dur, max(float(ts[-1]) + 0.1, float(ts[-1]) + last_half))]
    return lefts, rights


def viterbi_subevent_localization(
    timestamps_sec: Sequence[float],
    event_vis_curves: Sequence[Sequence[float] | np.ndarray],
    *,
    event_ocr_curves: Sequence[Sequence[float] | np.ndarray] | None = None,
    event_asr_curves: Sequence[Sequence[float] | np.ndarray] | None = None,
    event_weights: Sequence[tuple[float, float, float]] | None = None,
    max_gap_sec: float = 35.0,
    lambda_gap: float = 0.02,
    lambda_same: float = 0.08,
) -> ViterbiLocalizationResult | None:
    """Multi-modal Sub-Event Viterbi Chronological Localization (SE-Viterbi).

    Solves monotonic DP over K ordered sub-events across M_v keyframes using
    fused per-event curves:
        Phi_k(t_i) = w_vis * S_vis(e_k, t_i) + w_ocr * S_ocr(e_k, t_i) + w_asr * S_asr(e_k, t_i)
    """
    ts = [float(t) for t in timestamps_sec]
    m_v = len(ts)
    k_events = len(event_vis_curves)
    if m_v == 0 or k_events == 0:
        return None

    vis_mat = np.asarray(event_vis_curves, dtype=np.float32)
    if vis_mat.shape != (k_events, m_v):
        raise ValueError(
            f"event_vis_curves must have shape ({k_events}, {m_v}), got {vis_mat.shape}"
        )

    ocr_mat = (
        np.asarray(event_ocr_curves, dtype=np.float32)
        if event_ocr_curves is not None
        else np.zeros((k_events, m_v), dtype=np.float32)
    )
    asr_mat = (
        np.asarray(event_asr_curves, dtype=np.float32)
        if event_asr_curves is not None
        else np.zeros((k_events, m_v), dtype=np.float32)
    )
    if ocr_mat.shape != (k_events, m_v) or asr_mat.shape != (k_events, m_v):
        raise ValueError("OCR/ASR event curve shapes must match event_vis_curves")

    phi = np.empty((k_events, m_v), dtype=np.float32)
    for k in range(k_events):
        w_vis, w_ocr, w_asr = (
            event_weights[k] if event_weights is not None else (1.0, 0.6, 0.5)
        )
        phi[k] = float(w_vis) * vis_mat[k] + float(w_ocr) * ocr_mat[k] + float(w_asr) * asr_mat[k]

    if k_events == 1:
        best_idx = int(np.argmax(phi[0]))
        best_sc = float(phi[0, best_idx])
        return ViterbiLocalizationResult(
            best_score=best_sc,
            avg_score=best_sc,
            selected_indices=(best_idx,),
            start_sec=ts[best_idx],
            end_sec=ts[best_idx],
        )

    dp = np.full((k_events, m_v), -np.inf, dtype=np.float64)
    parent = np.full((k_events, m_v), -1, dtype=np.int32)
    dp[0] = phi[0].astype(np.float64)

    for k in range(1, k_events):
        for i in range(m_v):
            t_curr = ts[i]
            emit = float(phi[k, i])
            best_val = -np.inf
            best_prev = -1
            for j in range(i + 1):
                prev_val = dp[k - 1, j]
                if prev_val == -np.inf:
                    continue
                dt = max(0.0, t_curr - ts[j])
                excess_gap = max(0.0, dt - float(max_gap_sec))
                same_pen = float(lambda_same) if (m_v >= 2 and j == i) else 0.0
                cand = prev_val + emit - float(lambda_gap) * excess_gap - same_pen
                if cand > best_val:
                    best_val = cand
                    best_prev = j
            dp[k, i] = best_val
            parent[k, i] = best_prev

    best_last = int(np.argmax(dp[k_events - 1]))
    best_total = float(dp[k_events - 1, best_last])
    if not np.isfinite(best_total):
        return None

    path = [best_last]
    curr = best_last
    for k in range(k_events - 1, 0, -1):
        curr = int(parent[k, curr])
        path.append(curr)
    path.reverse()

    return ViterbiLocalizationResult(
        best_score=best_total,
        avg_score=best_total / float(k_events),
        selected_indices=tuple(path),
        start_sec=ts[path[0]],
        end_sec=ts[path[-1]],
    )


def solve_pairwise_soft_dp(
    emit_scores: np.ndarray,
    *,
    timestamps_sec: Sequence[float] | None = None,
    v_dur_sec: float | None = None,
    use_pts_space: bool = False,
    local_max_ov_ratio: float | None = None,
    relations_to_prev: Sequence[str] | None = None,
    pair_transition_bonus: np.ndarray | None = None,
    w_gap: float = 0.8,
    w_ov: float = 0.6,
    w_edge: float = 0.2,
    max_ov_ratio: float = 0.5,
    enforce_end_order: bool = True,
    k_scale_overlap: bool = False,
) -> tuple[float, list[tuple[int, int]]] | None:
    """Solve exact O(K*M^2) Soft-Overlap Semi-Markov DP (``a_k >= a_{k-1}``, bounded overlap)."""
    k_events, m_v, m_v2 = emit_scores.shape
    if k_events == 0 or m_v == 0 or m_v != m_v2:
        return None

    eff_w_gap = float(w_gap)
    eff_w_ov = float(w_ov)
    eff_max_ov_ratio = float(max_ov_ratio)
    if k_scale_overlap and k_events >= 4:
        eff_max_ov_ratio = min(eff_max_ov_ratio, max(0.08, 1.5 / float(k_events)))
        eff_w_ov = eff_w_ov * (1.0 + 0.15 * float(k_events - 3))
        eff_w_gap = eff_w_gap / (1.0 + 0.08 * float(k_events - 3))

    tri_mask = np.triu(np.ones((m_v, m_v), dtype=bool))
    idx = np.arange(m_v, dtype=np.int32)
    pts_mode = bool(use_pts_space and timestamps_sec is not None and len(timestamps_sec) == m_v)
    if pts_mode:
        le_l, re_l = voronoi_frame_edges(list(timestamps_sec), v_dur_sec=v_dur_sec)  # type: ignore[arg-type]
        le = np.asarray(le_l, dtype=np.float64)
        re = np.asarray(re_l, dtype=np.float64)
        dur = max(1e-6, float(re[-1] - le[0]), float(v_dur_sec or 0.0))
        edge_start = le / dur
        edge_end = (dur - re) / dur
        gap_f = np.maximum(0.0, le[:, None] - re[None, :]) / dur
        ov_abs = np.maximum(0.0, re[None, :] - le[:, None])
        ov_f = ov_abs / dur
        if local_max_ov_ratio is not None:
            dur_ab = np.maximum(1e-6, re[None, :] - le[:, None])
            bp_lim = (
                np.searchsorted(re, le[:, None] + float(local_max_ov_ratio) * dur_ab + 1e-6, side="right") - 1
            ).astype(np.int32)
        else:
            bp_lim = None
    else:
        edge_start = idx / float(m_v)
        edge_end = (m_v - 1 - idx) / float(m_v)
        a_grid = idx[:, None]
        bp_grid = idx[None, :]
        gap_f = np.maximum(0, a_grid - bp_grid - 1) / float(m_v)
        ov_abs = np.maximum(0, bp_grid - a_grid + 1).astype(np.float64)
        ov_f = ov_abs / float(m_v)
        if local_max_ov_ratio is not None:
            dur_ab_i = np.maximum(1.0, (idx[None, :] - idx[:, None] + 1).astype(np.float64))
            bp_lim = np.floor(idx[:, None] + float(local_max_ov_ratio) * dur_ab_i - 1.0 + 1e-9).astype(np.int32)
        else:
            bp_lim = None

    e0 = np.where(tri_mask, emit_scores[0].astype(np.float64), -np.inf)
    if k_events >= 2 and float(w_edge) != 0.0:
        e0 = e0 - float(w_edge) * edge_start[:, None]

    if k_events == 1:
        flat0 = int(np.argmax(e0))
        a0, b0 = divmod(flat0, m_v)
        val0 = float(e0[a0, b0])
        if not np.isfinite(val0):
            return None
        return val0, [(int(a0), int(b0))]

    def _build_trans(cap_glob: float, w_ov_k: float) -> tuple[np.ndarray, np.ndarray]:
        if cap_glob <= 0.0:
            v_mask = idx[None, :] < idx[:, None]
        elif pts_mode:
            v_mask = ov_abs <= cap_glob * dur + 1e-6
        else:
            v_mask = ov_abs <= float(max(0, int(round(cap_glob * float(m_v)))))
        return v_mask, np.where(v_mask, -eff_w_gap * gap_f - w_ov_k * ov_f, -np.inf)

    base_valid_abp, base_trans = _build_trans(eff_max_ov_ratio, eff_w_ov)

    dp = np.full((k_events, m_v, m_v), -np.inf, dtype=np.float64)
    pa = np.full((k_events, m_v, m_v), -1, dtype=np.int32)
    pb = np.full((k_events, m_v, m_v), -1, dtype=np.int32)
    dp[0] = e0

    for k in range(1, k_events):
        prev = dp[k - 1]
        pref_v = np.maximum.accumulate(prev, axis=0)
        is_new_a = np.empty((m_v, m_v), dtype=bool)
        is_new_a[0] = True
        is_new_a[1:] = prev[1:] > pref_v[:-1]
        pref_pa = np.maximum.accumulate(np.where(is_new_a, idx[:, None], 0), axis=0)

        is_sim = bool(
            relations_to_prev is not None
            and k < len(relations_to_prev)
            and str(relations_to_prev[k]) == "simultaneous"
        )
        if is_sim:
            valid_abp, trans_k = _build_trans(max(eff_max_ov_ratio, 0.75), eff_w_ov * 0.25)
        else:
            valid_abp, trans_k = base_valid_abp, base_trans

        if pair_transition_bonus is not None and (k - 1) < pair_transition_bonus.shape[0]:
            trans_k = np.where(valid_abp, trans_k + pair_transition_bonus[k - 1].T, -np.inf)

        cand_a_bp = pref_v + trans_k
        ek = np.where(tri_mask, emit_scores[k].astype(np.float64), -np.inf)
        if k == k_events - 1 and float(w_edge) != 0.0:
            ek = ek - float(w_edge) * edge_end[None, :]

        if enforce_end_order or (bp_lim is not None and not is_sim):
            row_max = np.maximum.accumulate(cand_a_bp, axis=1)
            is_new_b = np.empty((m_v, m_v), dtype=bool)
            is_new_b[:, 0] = True
            is_new_b[:, 1:] = cand_a_bp[:, 1:] > row_max[:, :-1]
            row_pb = np.maximum.accumulate(np.where(is_new_b, idx[None, :], 0), axis=1)
            if bp_lim is not None and not is_sim:
                b_cap = np.minimum(idx[None, :], bp_lim) if enforce_end_order else np.minimum(m_v - 1, bp_lim)
            else:
                b_cap = np.broadcast_to(idx[None, :], (m_v, m_v))
            cap_ok = b_cap >= 0
            b_clip = np.maximum(0, b_cap)
            sel_max = np.where(cap_ok, row_max[idx[:, None], b_clip], -np.inf)
            sel_pb = np.where(cap_ok, row_pb[idx[:, None], b_clip], -1)
            valid = tri_mask & np.isfinite(sel_max) & np.isfinite(ek)
            dp[k] = np.where(valid, sel_max + ek, -np.inf)
            pb[k] = np.where(valid, sel_pb, -1)
            pa[k] = np.where(valid, pref_pa[idx[:, None], np.maximum(0, sel_pb)], -1)
        else:
            best_bp_a = np.argmax(cand_a_bp, axis=1)
            best_v_a = cand_a_bp[idx, best_bp_a]
            valid = tri_mask & np.isfinite(best_v_a[:, None]) & np.isfinite(ek)
            dp[k] = np.where(valid, best_v_a[:, None] + ek, -np.inf)
            pb[k] = np.where(valid, best_bp_a[:, None], -1)
            pa[k] = np.where(valid, pref_pa[idx, best_bp_a][:, None], -1)

    flat = int(np.argmax(dp[k_events - 1]))
    ca, cb = divmod(flat, m_v)
    best_total = float(dp[k_events - 1, ca, cb])
    if not np.isfinite(best_total):
        return None
    spans_idx: list[tuple[int, int]] = [(int(ca), int(cb))]
    for k in range(k_events - 1, 0, -1):
        na, nb = int(pa[k, ca, cb]), int(pb[k, ca, cb])
        if na < 0 or nb < 0:
            return None
        spans_idx.append((na, nb))
        ca, cb = na, nb
    spans_idx.reverse()
    return best_total, spans_idx


_voronoi_frame_edges = voronoi_frame_edges
_solve_pairwise_soft_dp = solve_pairwise_soft_dp
