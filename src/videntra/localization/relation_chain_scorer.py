"""Directed relation-chain candidate span scoring and joint selection (Experiment 1)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.localization.vpg_transformer import enforce_monotonic_start_order
from videntra.localization.temporal_primitives import voronoi_frame_edges as _voronoi_frame_edges


@dataclass(frozen=True)
class CandidateSpan:
    """Single event span candidate with unary support score."""

    start_sec: float
    end_sec: float
    unary_score: float
    is_base: bool = False


def _tiou_1d(a: tuple[float, float], b: tuple[float, float]) -> float:
    sa, ea = float(a[0]), float(a[1])
    sb, eb = float(b[0]), float(b[1])
    inter = max(0.0, min(ea, eb) - max(sa, sb))
    union = max(1e-6, (ea - sa) + (eb - sb) - inter)
    return inter / union


def extract_candidate_spans_from_2d_map(
    base_span: Sequence[float],
    tiou_2d_probs_k: np.ndarray,
    p05_2d_probs_k: np.ndarray,
    ta: np.ndarray,
    tb: np.ndarray,
    timestamps_sec: np.ndarray | Sequence[float],
    duration_sec: float,
    *,
    top_n: int = 6,
    nms_tiou_thresh: float = 0.75,
    p05_weight: float = 0.5,
    min_dur_sec: float = 0.5,
) -> list[CandidateSpan]:
    """Extract non-redundant top-`N` candidate spans for one event with Champion base span as candidate 0."""
    dur = max(float(min_dur_sec) + 0.1, float(duration_sec))
    bs = float(np.clip(base_span[0], 0.0, dur - float(min_dur_sec)))
    be = float(np.clip(max(bs + float(min_dur_sec), float(base_span[1])), float(min_dur_sec), dur))

    ts = np.asarray(timestamps_sec, dtype=np.float64)
    t2d = np.asarray(tiou_2d_probs_k, dtype=np.float64)
    p05 = np.asarray(p05_2d_probs_k, dtype=np.float64)
    ta_i = np.asarray(ta, dtype=np.int64)
    tb_i = np.asarray(tb, dtype=np.int64)
    if ts.size == 0 or ta_i.size == 0 or t2d.size != ta_i.size or p05.size != ta_i.size:
        return [CandidateSpan(start_sec=bs, end_sec=be, unary_score=0.5, is_base=True)]

    pw = float(np.clip(p05_weight, 0.0, 1.0))
    q = (1.0 - pw) * t2d + pw * p05
    le_l, re_l = _voronoi_frame_edges(ts.tolist(), v_dur_sec=dur)
    le = np.asarray(le_l, dtype=np.float64)
    re = np.asarray(re_l, dtype=np.float64)
    cell_starts = le[ta_i]
    cell_ends = np.maximum(cell_starts + float(min_dur_sec), re[tb_i])

    inter = np.maximum(0.0, np.minimum(be, cell_ends) - np.maximum(bs, cell_starts))
    union = np.maximum(1e-6, (be - bs) + (cell_ends - cell_starts) - inter)
    dist2 = (cell_starts - bs) ** 2 + (cell_ends - be) ** 2
    base_idx = int(np.argmax((inter / union) - 1e-6 * dist2))
    out: list[CandidateSpan] = [
        CandidateSpan(start_sec=round(bs, 4), end_sec=round(be, 4), unary_score=float(q[base_idx]), is_base=True)
    ]

    limit = max(1, int(top_n))
    order = np.argsort(-q, kind="mergesort")
    for idx in order:
        if len(out) >= limit:
            break
        cs = round(float(cell_starts[int(idx)]), 4)
        ce = round(float(min(dur, max(cs + float(min_dur_sec), float(cell_ends[int(idx)])))), 4)
        if any(_tiou_1d((cs, ce), (c.start_sec, c.end_sec)) > float(nms_tiou_thresh) for c in out):
            continue
        out.append(CandidateSpan(start_sec=cs, end_sec=ce, unary_score=float(q[int(idx)]), is_base=False))
    return out


def compute_directed_edge_compatibility(
    span_u: tuple[float, float],
    span_v: tuple[float, float],
    operator: str,
    duration_sec: float,
    *,
    evidence_u: float = 1.0,
    evidence_v: float = 1.0,
    min_evidence: float = 0.15,
) -> float:
    """Score temporal compatibility of `(span_u, span_v)` for directed QueryGraph operator."""
    op = str(operator or "").strip().lower()
    if min(float(evidence_u), float(evidence_v)) < float(min_evidence):
        return 0.0
    if op == "after":
        return compute_directed_edge_compatibility(
            span_v,
            span_u,
            "before",
            duration_sec,
            evidence_u=evidence_v,
            evidence_v=evidence_u,
            min_evidence=min_evidence,
        )

    dur = max(1.0, float(duration_sec))
    su, eu = float(span_u[0]), float(span_u[1])
    sv, ev = float(span_v[0]), float(span_v[1])
    cu = 0.5 * (su + eu)
    cv = 0.5 * (sv + ev)

    if op == "before":
        center_score = math.tanh(3.0 * (cv - cu) / dur)
        if sv >= su - 0.02 * dur:
            start_term = 0.5
        else:
            start_term = -0.8 * min(1.0, (su - sv) / (0.15 * dur))
        return float(center_score + start_term)

    if op == "simultaneous":
        inter = max(0.0, min(eu, ev) - max(su, sv))
        union = max(1e-6, (eu - su) + (ev - sv) - inter)
        du = max(1e-6, eu - su)
        dv = max(1e-6, ev - sv)
        tiou = inter / union
        ov_min = inter / min(du, dv)
        center_prox = max(0.0, 1.0 - abs(cu - cv) / (0.35 * dur))
        disjoint_pen = 0.5 if inter <= 0.0 else 0.0
        return float(0.6 * ov_min + 0.4 * tiou + 0.3 * center_prox - disjoint_pen)

    # "unknown" or unrecognized operator -> neutral / skipped
    return 0.0


def select_relation_consistent_spans(
    candidates_per_event: Sequence[Sequence[CandidateSpan]],
    temporal_edges: Sequence[Mapping[str, Any]],
    duration_sec: float,
    *,
    lambda_rel: float = 0.0,
    evidence_per_event: Sequence[float] | None = None,
    min_evidence: float = 0.15,
    apply_order_projection: bool = True,
    relations_to_prev: Sequence[str] | None = None,
    beam_width: int = 32,
    min_dur_sec: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select joint candidate spans maximizing unary score + `lambda_rel * directed_edge_compat`."""
    k_ev = len(candidates_per_event)
    if k_ev == 0:
        return np.zeros((0, 2), dtype=np.float64), {
            "lambda_rel": float(lambda_rel),
            "selected_candidate_indices": [],
            "active_edges_count": 0,
            "skipped_edges_count": 0,
            "relation_compat_score": 0.0,
        }

    dur = max(float(min_dur_sec) + 0.1, float(duration_sec))
    base_spans = np.array(
        [[cands[0].start_sec, cands[0].end_sec] for cands in candidates_per_event],
        dtype=np.float64,
    )
    if abs(float(lambda_rel)) <= 1e-12:
        return base_spans.copy(), {
            "lambda_rel": float(lambda_rel),
            "selected_candidate_indices": [0] * k_ev,
            "active_edges_count": 0,
            "skipped_edges_count": 0,
            "relation_compat_score": 0.0,
        }

    ev_scores = [
        float(evidence_per_event[k]) if (evidence_per_event is not None and k < len(evidence_per_event)) else 1.0
        for k in range(k_ev)
    ]

    raw_edges: list[tuple[int, int, str]] = []
    if temporal_edges:
        for e in temporal_edges:
            u = int(e.get("src_idx", -1))
            v = int(e.get("dst_idx", -1))
            op = str(e.get("operator", "unknown") or "unknown").strip().lower()
            pol = str(e.get("polarity", "positive") or "positive").strip().lower()
            if 0 <= u < k_ev and 0 <= v < k_ev and u != v and pol != "negative":
                raw_edges.append((u, v, op))
    elif relations_to_prev is not None:
        for k in range(1, min(k_ev, len(relations_to_prev))):
            raw_edges.append((k - 1, k, str(relations_to_prev[k] or "unknown").strip().lower()))

    active_edges: list[tuple[int, int, str]] = []
    skipped_edges = 0
    for u, v, op in raw_edges:
        if op not in ("before", "after", "simultaneous"):
            skipped_edges += 1
            continue
        if min(ev_scores[u], ev_scores[v]) < float(min_evidence):
            skipped_edges += 1
            continue
        active_edges.append((u, v, op))

    edges_by_max_idx: dict[int, list[tuple[int, int, str]]] = {}
    for u, v, op in active_edges:
        edges_by_max_idx.setdefault(max(u, v), []).append((u, v, op))

    # Incremental beam search (exact whenever total paths <= beam_width)
    eff_beam = max(4, int(beam_width))
    # State: (score, compat_sum, tuple_of_chosen_indices)
    beam: list[tuple[float, float, tuple[int, ...]]] = [(0.0, 0.0, ())]
    lam = float(lambda_rel)
    for k in range(k_ev):
        cands_k = candidates_per_event[k]
        inc_edges = edges_by_max_idx.get(k, [])
        next_beam: list[tuple[float, float, tuple[int, ...]]] = []
        for prev_sc, prev_comp, prev_path in beam:
            for ci, c in enumerate(cands_k):
                path = prev_path + (ci,)
                comp_add = 0.0
                for u, v, op in inc_edges:
                    cu = candidates_per_event[u][path[u]]
                    cv = candidates_per_event[v][path[v]]
                    comp_add += compute_directed_edge_compatibility(
                        (cu.start_sec, cu.end_sec),
                        (cv.start_sec, cv.end_sec),
                        op,
                        dur,
                        evidence_u=ev_scores[u],
                        evidence_v=ev_scores[v],
                        min_evidence=min_evidence,
                    )
                next_beam.append((prev_sc + float(c.unary_score) + lam * comp_add, prev_comp + comp_add, path))
        next_beam.sort(key=lambda item: (-item[0], item[2]))
        beam = next_beam[:eff_beam]

    best_score, best_comp, best_path = beam[0]
    chosen = np.array(
        [[candidates_per_event[k][best_path[k]].start_sec, candidates_per_event[k][best_path[k]].end_sec] for k in range(k_ev)],
        dtype=np.float64,
    )
    if apply_order_projection and relations_to_prev is not None:
        chosen = enforce_monotonic_start_order(
            chosen,
            dur,
            min_dur_sec=min_dur_sec,
            relations_to_prev=relations_to_prev,
        )
    return chosen, {
        "lambda_rel": lam,
        "selected_candidate_indices": list(best_path),
        "changed_events_count": sum(1 for idx in best_path if idx != 0),
        "active_edges_count": len(active_edges),
        "skipped_edges_count": skipped_edges,
        "relation_compat_score": round(float(best_comp), 4),
        "joint_score": round(float(best_score), 4),
    }
