"""Sparse Candidate-Local Video Evidence Graph & 3-Pillar Fixed-Proposal Ablation.

Wave 3 / H-CORE-6 / H-CORE-7 CPU-only, zero-new-dependency module combining:
- Pillar 1 (`entity_consistency`): Background-centered cross-event visual continuity
  gated by observability `(1 - u_i)(1 - u_j)` (handles actor swap, occlusion, re-appearance).
- Pillar 2 (`object_state_transition`): Strictly exterior `Pre -> Post` state-transition
  alignment (zero interior unary double-counting!).
- Pillar 3 (`sparse_gv_evidence`): VFR PTS-anchored OCR/ASR/Object/Shot-boundary soft
  constraints built from existing cached SQLite evidence (`corpus_metadata.db`).

Strict invariants:
- Exact VFR `PTS` (`pts * time_base`), never `idx / fps`.
- Missing evidence ALWAYS stays `UNKNOWN` (`potential = 0.0`, NEVER false penalty).
- Zero-leakage: OOF weight fitting strictly rejects non-train splits.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.localization.calibrated_afg import (
    AFGWeights,
    SparseVideoGraph,
    build_sparse_video_graph,
    compute_pairwise_potentials,
    compute_unary_potentials,
    solve_afg_dp,
    solve_afg_trws,
)
from videntra.query.relation_graph import RelationEdge

ALLOWED_FIT_SPLITS: frozenset[str] = frozenset({"train_clean", "train_clean_ext", "synthetic_unit_test"})

# Generic human classes appear across >60-95% of ActivityNet frames and bias unnormalized overlap toward long spans
_UBIQUITOUS_OBJECT_CLASSES: frozenset[str] = frozenset(
    {"person", "man", "woman", "boy", "girl", "people", "child", "kid", "guy", "lady"}
)

ABLATION_MODES: tuple[str, ...] = (
    "non_graph",
    "temporal_only",
    "entity_consistency",
    "object_state_transition",
    "sparse_gv_evidence",
    "combined",
)

# Canonical lexical state-transition cues (paired with optional antonym direction vectors)
_STATE_CUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("open_state", re.compile(r"\b(?:opens?|opening|opened|uncaps?|uncapping|unwraps?|unfolds?|mở)\b", re.IGNORECASE)),
    ("close_state", re.compile(r"\b(?:closes?|closing|closed|shuts?|caps?|seals?|folds?|đóng)\b", re.IGNORECASE)),
    ("acquire_state", re.compile(r"\b(?:picks?\s+up|grabs?|lifts?|holds?|takes?|cầm|nhặt|lấy)\b", re.IGNORECASE)),
    ("release_state", re.compile(r"\b(?:puts?\s+down|drops?|places?|sets?\s+down|releases?|đặt\s+xuống|thả)\b", re.IGNORECASE)),
    ("fill_state", re.compile(r"\b(?:fills?|pours?\s+into|adds?\s+water|đổ\s+đầy|rót)\b", re.IGNORECASE)),
    ("empty_state", re.compile(r"\b(?:empties|drains?|pours?\s+out|dumps?|drinks?\s+all|đổ\s+ra)\b", re.IGNORECASE)),
    ("enter_state", re.compile(r"\b(?:enters?|walks?\s+in|goes?\s+inside|steps?\s+in|vào)\b", re.IGNORECASE)),
    ("exit_state", re.compile(r"\b(?:exits?|leaves?|walks?\s+out|goes?\s+outside|steps?\s+out|ra\s+ngoài)\b", re.IGNORECASE)),
    ("transform_state", re.compile(r"\b(?:cuts?|slices?|chops?|cooks?|bakes?|fries?|paints?|breaks?|cắt|nấu)\b", re.IGNORECASE)),
)
_QUOTED_RE = re.compile(r'["“]([^"”\n]+)["”]')
_WORD_RE = re.compile(r"[a-zA-Z0-9À-ỹà-ỹ]{3,}")


@dataclass(frozen=True)
class EvidenceNode:
    node_id: str
    kind: str  # "ocr" | "asr" | "object" | "shot"
    text: str
    start_sec: float
    end_sec: float
    pts_source: str = "pts_x_time_base"
    provenance: str = "unknown"
    confidence: float = 0.0
    calibrated: bool = False


@dataclass(frozen=True)
class PillarWeights:
    w_temporal: float = 0.40
    w_entity: float = 0.25
    w_state: float = 0.30
    w_evidence: float = 0.25
    w_coact_relax: float = 0.50
    w_shot_snap: float = 0.08


@dataclass(frozen=True)
class VideoEvidenceGraph:
    video_id: str
    duration_sec: float
    timestamps_sec: np.ndarray
    pts_source: str
    frame_embeddings: np.ndarray
    candidates_per_event: tuple[tuple[tuple[float, float], ...], ...]
    candidate_hit_probs: tuple[np.ndarray, ...]
    event_uncertainties: np.ndarray
    clause_texts: tuple[str, ...]
    clause_embeddings: np.ndarray
    evidence_nodes: tuple[EvidenceNode, ...]
    shot_boundaries_sec: tuple[float, ...]
    has_ocr_index: bool
    has_asr_index: bool
    has_object_index: bool
    state_cues: tuple[str | None, ...]
    state_direction_vec: np.ndarray | None
    base_afg: SparseVideoGraph
    state_direction_vecs: tuple[np.ndarray | None, ...] | None = None


def extract_state_transition_cues(clause_texts: Sequence[str]) -> tuple[str | None, ...]:
    """Identify explicit object/actor state-transition cues per clause (None if absent)."""
    out: list[str | None] = []
    for txt in clause_texts:
        raw = str(txt or "")
        found: str | None = None
        for cue_name, pat in _STATE_CUE_PATTERNS:
            if pat.search(raw):
                found = cue_name
                break
        out.append(found)
    return tuple(out)


def fit_corpus_global_mean(
    frame_embeddings_list: Sequence[np.ndarray],
    *,
    split_name: str,
) -> np.ndarray:
    """Compute global corpus mean of L2-normalized frame embeddings on a train-only split.

    Zero-leakage invariant: strictly rejects non-train splits (`tune`, `valid_confirm`, `test`).
    """
    if split_name not in ALLOWED_FIT_SPLITS:
        raise ValueError(
            f"Zero-leakage violation: fit_corpus_global_mean rejected split_name={split_name!r}. "
            f"Allowed: {sorted(ALLOWED_FIT_SPLITS)}"
        )
    acc: np.ndarray | None = None
    n_frames = 0
    for arr in frame_embeddings_list:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] == 0:
            continue
        a_n = a / np.maximum(1e-8, np.linalg.norm(a, axis=-1, keepdims=True))
        s = np.sum(a_n, axis=0)
        if acc is None:
            acc = s
        elif s.shape == acc.shape:
            acc += s
        else:
            raise ValueError(f"Inconsistent embedding dim {s.shape} vs {acc.shape}")
        n_frames += int(a_n.shape[0])
    if acc is None or n_frames == 0:
        raise ValueError("No valid frame embeddings supplied to fit_corpus_global_mean")
    return acc / float(n_frames)


def build_video_evidence_graph(
    *,
    video_id: str,
    duration_sec: float,
    timestamps_sec: np.ndarray | Sequence[float],
    frame_embeddings: np.ndarray | None,
    candidates_per_event: Sequence[Sequence[tuple[float, float]]],
    candidate_hit_probs: Sequence[np.ndarray | Sequence[float]],
    event_uncertainties: np.ndarray | Sequence[float],
    clause_texts: Sequence[str] | None = None,
    clause_embeddings: np.ndarray | None = None,
    evidence_nodes: Sequence[EvidenceNode] | None = None,
    shot_boundaries_sec: Sequence[float] | None = None,
    has_ocr_index: bool = False,
    has_asr_index: bool = False,
    has_object_index: bool = False,
    pts_source: str = "pts_x_time_base",
    state_direction_vec: np.ndarray | None = None,
    state_direction_vecs: Sequence[np.ndarray | None] | None = None,
    coact_matrix: np.ndarray | None = None,
    mu_corpus: np.ndarray | None = None,
) -> VideoEvidenceGraph:
    """Build sparse candidate-local `VideoEvidenceGraph` (`Gv`) from cached evidence."""
    k_ev = len(candidates_per_event)
    dur = max(1e-3, float(duration_sec))
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    if frame_embeddings is not None and np.asarray(frame_embeddings).ndim == 2 and np.asarray(frame_embeddings).shape[0] > 0:
        f_emb = np.asarray(frame_embeddings, dtype=np.float64)
        f_emb = f_emb / np.maximum(1e-8, np.linalg.norm(f_emb, axis=-1, keepdims=True))
        m_v = min(ts.size, f_emb.shape[0])
        ts = ts[:m_v]
        f_emb = f_emb[:m_v]
    else:
        d = int(clause_embeddings.shape[1]) if (clause_embeddings is not None and np.asarray(clause_embeddings).ndim == 2) else 1
        f_emb = np.zeros((0, d), dtype=np.float64)

    eff_texts = tuple(str(clause_texts[i]) if (clause_texts and i < len(clause_texts)) else "" for i in range(k_ev))
    state_cues = extract_state_transition_cues(eff_texts)
    dir_vec: np.ndarray | None = None
    if state_direction_vec is not None:
        dv = np.asarray(state_direction_vec, dtype=np.float64).ravel()
        n_dv = float(np.linalg.norm(dv))
        if n_dv > 1e-8:
            dir_vec = dv / n_dv

    dir_vecs_t: tuple[np.ndarray | None, ...] | None = None
    if state_direction_vecs is not None:
        normed_list: list[np.ndarray | None] = []
        for raw_dv in state_direction_vecs:
            if raw_dv is None:
                normed_list.append(None)
                continue
            dv_k = np.asarray(raw_dv, dtype=np.float64).ravel()
            n_k = float(np.linalg.norm(dv_k))
            normed_list.append((dv_k / n_k) if n_k > 1e-8 else None)
        dir_vecs_t = tuple(normed_list)

    base_afg = build_sparse_video_graph(
        video_id=video_id,
        duration_sec=dur,
        timestamps_sec=ts,
        frame_embeddings=f_emb if f_emb.shape[0] > 0 else None,
        candidates_per_event=candidates_per_event,
        candidate_hit_probs=candidate_hit_probs,
        event_uncertainties=event_uncertainties,
        clause_embeddings=clause_embeddings,
        coact_matrix=coact_matrix,
    )
    # Replace within-video mean centering (which inverts same-video spans!) with
    # train-only corpus global mean centering (mu_corpus), or raw L2 cosine fallback.
    if mu_corpus is not None:
        mu_c = np.asarray(mu_corpus, dtype=np.float64).ravel()
        if f_emb.shape[0] > 0 and mu_c.size == f_emb.shape[1]:
            new_sc: list[np.ndarray] = []
            for k in range(k_ev):
                cands_k = base_afg.candidates_per_event[k]
                sc_k = np.zeros((len(cands_k), f_emb.shape[1]), dtype=np.float64)
                for j, (s, e) in enumerate(cands_k):
                    mask = (ts >= s - 0.25) & (ts <= e + 0.25)
                    if not np.any(mask):
                        mask[int(np.argmin(np.abs(ts - 0.5 * (s + e))))] = True
                    centered = np.mean(f_emb[mask], axis=0) - mu_c
                    n_c = float(np.linalg.norm(centered))
                    if n_c > 1e-8:
                        sc_k[j] = centered / n_c
                new_sc.append(sc_k)
            base_afg = replace(base_afg, span_centered_embs=tuple(new_sc), video_mean_emb=mu_c)
        else:
            base_afg = replace(
                base_afg,
                span_centered_embs=base_afg.span_embeddings,
                video_mean_emb=np.zeros_like(base_afg.video_mean_emb),
            )
    else:
        base_afg = replace(
            base_afg,
            span_centered_embs=base_afg.span_embeddings,
            video_mean_emb=np.zeros_like(base_afg.video_mean_emb),
        )

    return VideoEvidenceGraph(
        video_id=str(video_id),
        duration_sec=dur,
        timestamps_sec=ts,
        pts_source=str(pts_source),
        frame_embeddings=f_emb,
        candidates_per_event=base_afg.candidates_per_event,
        candidate_hit_probs=base_afg.candidate_hit_probs,
        event_uncertainties=base_afg.event_uncertainties,
        clause_texts=eff_texts,
        clause_embeddings=base_afg.clause_embeddings,
        evidence_nodes=tuple(evidence_nodes or ()),
        shot_boundaries_sec=tuple(float(x) for x in (shot_boundaries_sec or ())),
        has_ocr_index=bool(has_ocr_index),
        has_asr_index=bool(has_asr_index),
        has_object_index=bool(has_object_index),
        state_cues=state_cues,
        state_direction_vec=dir_vec,
        base_afg=base_afg,
        state_direction_vecs=dir_vecs_t,
    )


def _compute_exterior_state_delta_scores(gv: VideoEvidenceGraph, k: int) -> np.ndarray:
    """Compute strictly exterior `Pre -> Post` state-transition score per candidate `j`.

    Uses ONLY frames strictly outside `[s, e]` (`ts < s` for Pre, `ts > e` for Post),
    guaranteeing exact ZERO double-counting with interior `[s, e]` unary semantics!
    Returns all zeros (`UNKNOWN`) when no state cue or no direction vector exists.
    """
    c_k = len(gv.candidates_per_event[k])
    scores = np.zeros((c_k,), dtype=np.float64)
    has_qcond_k = (
        gv.state_direction_vecs is not None
        and k < len(gv.state_direction_vecs)
        and gv.state_direction_vecs[k] is not None
    )
    dir_v: np.ndarray | None = gv.state_direction_vecs[k] if has_qcond_k else gv.state_direction_vec
    if not has_qcond_k and gv.state_cues[k] is None:
        return scores
    if dir_v is None:
        return scores
    if gv.frame_embeddings.shape[0] < 3 or gv.timestamps_sec.size < 3:
        return scores
    if dir_v.size != gv.frame_embeddings.shape[1]:
        return scores

    ts = gv.timestamps_sec
    fe = gv.frame_embeddings
    obs_k = 1.0 - float(gv.event_uncertainties[k])
    if obs_k <= 1e-6:
        return scores

    for j, (s, e) in enumerate(gv.candidates_per_event[k]):
        span_d = max(1.0, e - s)
        ctx = max(1.5, min(8.0, 0.5 * span_d))
        pre_mask = (ts >= s - ctx) & (ts < s)
        post_mask = (ts > e) & (ts <= e + ctx)
        if not np.any(pre_mask) or not np.any(post_mask):
            continue
        v_pre = np.mean(fe[pre_mask], axis=0)
        v_post = np.mean(fe[post_mask], axis=0)
        delta = v_post - v_pre
        nd = float(np.linalg.norm(delta))
        if nd <= 1e-8:
            continue
        scores[j] = obs_k * float(np.dot(delta / nd, dir_v))
    return scores


def _compute_sparse_evidence_scores(gv: VideoEvidenceGraph, k: int, shot_snap_weight: float) -> np.ndarray:
    """Compute PTS-anchored contrast-normalized OCR/ASR/Object/Shot provenance bonus per candidate `j`.

    Missing index or absent evidence strictly yields `0.0` (`UNKNOWN != FALSE`).
    - Objects: ubiquitous classes (in `_UBIQUITOUS_OBJECT_CLASSES` or temporal coverage `> 0.60`)
      receive exact `0.0` weight; rare matched labels use length-normalized, background-subtracted
      density contrast weighted by IDF, clamped to `[-0.25, +0.50]` to eliminate long-span bias.
    - OCR/ASR: quoted-literal-only match (no unquoted word-overlap fallback), aggregated via `max`
      and clamped to `[0.0, 0.75]`.
    """
    c_k = len(gv.candidates_per_event[k])
    scores = np.zeros((c_k,), dtype=np.float64)
    txt = gv.clause_texts[k]
    if not txt and not gv.shot_boundaries_sec:
        return scores

    txt_low = txt.lower()
    quoted = [q.lower().strip() for q in _QUOTED_RE.findall(txt) if q.strip()]
    words = {w.lower() for w in _WORD_RE.findall(txt_low)}
    vid_dur = max(1.0, float(gv.duration_sec))
    max_sec_bucket = max(0, int(round(gv.duration_sec)))
    total_buckets = float(max(1, max_sec_bucket + 1))

    ocr_asr_nodes: list[tuple[float, float, str, float]] = []
    obj_groups: dict[str, list[tuple[float, float, float]]] = {}
    for node in gv.evidence_nodes:
        if node.kind in ("ocr", "asr"):
            if (node.kind == "ocr" and not gv.has_ocr_index) or (node.kind == "asr" and not gv.has_asr_index):
                continue
            if not quoted:
                continue
            nt_low = node.text.lower().strip()
            if not nt_low:
                continue
            ocr_asr_nodes.append((float(node.start_sec), float(node.end_sec), nt_low, float(np.clip(node.confidence, 0.0, 1.0))))
        elif node.kind == "object":
            if not gv.has_object_index:
                continue
            nt_low = node.text.lower().strip()
            if not nt_low or nt_low in _UBIQUITOUS_OBJECT_CLASSES:
                continue
            matched = (nt_low in txt_low) if (" " in nt_low) else (nt_low in words or f"{nt_low}s" in words)
            if not matched:
                continue
            obj_groups.setdefault(nt_low, []).append((float(node.start_sec), float(node.end_sec), float(np.clip(node.confidence, 0.0, 1.0))))

    rare_objs: list[tuple[float, float, list[tuple[float, float, float]]]] = []
    for items in obj_groups.values():
        sec_buckets: set[int] = set()
        vid_conf_sum = 0.0
        for ns, ne, conf in items:
            vid_conf_sum += conf
            b0 = max(0, int(round(ns)))
            b1 = min(max_sec_bucket, int(round(ne)))
            if b0 <= b1:
                sec_buckets.update(range(b0, b1 + 1))
        cov = len(sec_buckets) / total_buckets
        if cov > 0.60:
            continue
        idf_w = min(1.0, max(0.0, math.log(2.0 / (cov + 0.1)) / math.log(20.0)))
        rare_objs.append((idf_w, vid_conf_sum / vid_dur, items))

    shot_arr = np.asarray(gv.shot_boundaries_sec, dtype=np.float64) if gv.shot_boundaries_sec else np.zeros((0,), dtype=np.float64)

    for j, (s, e) in enumerate(gv.candidates_per_event[k]):
        bonus = 0.0
        if rare_objs:
            eff_s = max(0.0, float(s) - 0.5)
            eff_e = min(vid_dur, float(e) + 0.5)
            eff_dur = max(1.0, eff_e - eff_s)
            obj_contrast = 0.0
            for idf_w, vid_density, items in rare_objs:
                in_conf = 0.0
                for ns, ne, conf in items:
                    if ne >= s - 0.5 and ns <= e + 0.5:
                        in_conf += conf
                obj_contrast += idf_w * (in_conf / eff_dur - vid_density)
            bonus += float(np.clip(obj_contrast, -0.25, 0.50))

        if ocr_asr_nodes:
            lit_bonus = 0.0
            for ns, ne, nt_low, conf in ocr_asr_nodes:
                if ne < s - 0.5 or ns > e + 0.5:
                    continue
                if any(q in nt_low or (len(nt_low) >= 3 and nt_low in q) for q in quoted):
                    lit_bonus = max(lit_bonus, min(0.75, 0.75 * conf))
            bonus += lit_bonus

        # Soft shot-boundary snapping bonus (PTS-anchored, never forces hard cut)
        if shot_arr.size > 0 and shot_snap_weight > 0.0:
            ds = float(np.min(np.abs(shot_arr - s)))
            de = float(np.min(np.abs(shot_arr - e)))
            snap_s = math.exp(-0.5 * (ds / 1.5) ** 2) if ds <= 3.0 else 0.0
            snap_e = math.exp(-0.5 * (de / 1.5) ** 2) if de <= 3.0 else 0.0
            bonus += shot_snap_weight * 0.5 * (snap_s + snap_e)
        scores[j] = bonus
    return scores


def compute_pillar_potentials(
    gv: VideoEvidenceGraph,
    edges: Sequence[RelationEdge],
    weights: PillarWeights,
    *,
    mode: str = "combined",
    use_rep_anti: bool = False,
    w_anti: float = 0.25,
    w_rep: float = 0.80,
) -> dict[str, Any]:
    """Compute strictly isolated unary_extra + pairwise potentials for one ablation mode."""
    if mode not in ABLATION_MODES:
        raise ValueError(f"Unsupported ablation mode: {mode}. Expected one of {ABLATION_MODES}")

    k_ev = len(gv.candidates_per_event)
    unary_extra = [np.zeros((len(gv.candidates_per_event[k]) + 1,), dtype=np.float64) for k in range(k_ev)]

    use_temp = mode in ("temporal_only", "combined")
    use_ent = mode in ("entity_consistency", "combined")
    use_state = mode in ("object_state_transition", "combined")
    use_ev = mode in ("sparse_gv_evidence", "combined")

    if use_state and weights.w_state > 0.0:
        for k in range(k_ev):
            unary_extra[k][:-1] += weights.w_state * _compute_exterior_state_delta_scores(gv, k)

    if use_ev and weights.w_evidence > 0.0:
        for k in range(k_ev):
            unary_extra[k][:-1] += weights.w_evidence * _compute_sparse_evidence_scores(
                gv, k, weights.w_shot_snap
            )

    pairwise: dict[tuple[int, int], np.ndarray] = {}
    if use_temp or use_ent or use_rep_anti:
        afg_w = AFGWeights(
            w_allen=weights.w_temporal if use_temp else 0.0,
            w_anti=w_anti if use_rep_anti else 0.0,
            w_ent=weights.w_entity if use_ent else 0.0,
            w_rep=w_rep if use_rep_anti else 0.0,
            w_coact_relax=weights.w_coact_relax,
        )
        pairwise = compute_pairwise_potentials(gv.base_afg, edges, afg_w, return_components=False)

    return {"unary_extra": unary_extra, "pairwise": pairwise}


def decode_with_evidence_graph(
    gv: VideoEvidenceGraph,
    edges: Sequence[RelationEdge],
    *,
    mode: str = "combined",
    weights: PillarWeights | None = None,
    max_trws_iters: int = 20,
    use_dustbin: bool = True,
    use_rep_anti: bool = False,
    w_anti: float = 0.25,
    w_rep: float = 0.80,
) -> dict[str, Any]:
    """Decode fixed candidate pool under one isolated ablation mode."""
    w = weights or PillarWeights()
    base_unary = compute_unary_potentials(gv.base_afg)
    if mode == "non_graph":
        chosen_idx = [int(np.argmax(u[:-1])) if u.size > 1 else 0 for u in base_unary]
        spans = [gv.candidates_per_event[k][chosen_idx[k]] for k in range(len(chosen_idx))]
        return {
            "mode": mode,
            "chosen_indices": chosen_idx,
            "chosen_spans": spans,
            "dustbin_fallbacks": 0,
            "solver": "non_graph_argmax",
        }

    pots = compute_pillar_potentials(
        gv, edges, w, mode=mode, use_rep_anti=use_rep_anti, w_anti=w_anti, w_rep=w_rep
    )
    unary = [base_unary[k] + pots["unary_extra"][k] for k in range(len(base_unary))]
    pair_mats = pots["pairwise"]
    if not use_dustbin:
        unary = [u[:-1] for u in unary]
        pair_mats = {k: m[:-1, :-1] for k, m in pair_mats.items()}
    n_nodes = len(unary)

    if not pair_mats:
        chosen_idx = [int(np.argmax(u)) for u in unary]
        solver = "unary_with_dustbin"
    elif all(j == i + 1 for i, j in pair_mats.keys()):
        chosen_idx, _ = solve_afg_dp(unary, pair_mats, n_nodes)
        solver = "dp_chain"
    else:
        chosen_idx, _, meta = solve_afg_trws(unary, pair_mats, n_nodes=n_nodes, max_iters=max_trws_iters)
        solver = str(meta.get("solver", "trws"))

    spans: list[tuple[float, float]] = []
    n_fb = 0
    for k, ci in enumerate(chosen_idx):
        cands_k = gv.candidates_per_event[k]
        if ci >= len(cands_k):
            # Safe UNKNOWN dustbin fallback to original candidate 0
            spans.append(cands_k[0])
            n_fb += 1
        else:
            spans.append(cands_k[ci])
    return {
        "mode": mode,
        "chosen_indices": chosen_idx,
        "chosen_spans": spans,
        "dustbin_fallbacks": n_fb,
        "solver": solver,
    }


def load_cached_sqlite_evidence(
    db_path: Path | str,
    video_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Read cached VFR PTS OCR/ASR/Object/Shot evidence from `corpus_metadata.db` (read-only)."""
    p = Path(db_path)
    out: dict[str, dict[str, Any]] = {}
    uniq_vids = sorted({str(v) for v in video_ids if str(v)})
    if not p.is_file() or not uniq_vids:
        return out

    con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
    try:
        placeholders = ",".join("?" for _ in uniq_vids)
        # 1. Video existence & audio flag
        vid_info = {
            str(r[0]): {"has_audio": bool(r[1])}
            for r in con.execute(
                f"SELECT video_id, has_audio FROM Videos WHERE video_id IN ({placeholders})",
                uniq_vids,
            ).fetchall()
        }
        for vid in uniq_vids:
            out[vid] = {
                "evidence_nodes": [],
                "shot_boundaries_sec": [],
                "has_ocr_index": False,
                "has_asr_index": False,
                "has_object_index": False,
                "has_audio": vid_info.get(vid, {}).get("has_audio", False),
            }

        # 2. OCR evidence groups (PTS-anchored consensus)
        for gid, vid, ts_ms, est_s, est_e, text, models in con.execute(
            f"SELECT group_id, video_id, timestamp_ms, estimated_start_ms, estimated_end_ms, consensus_text, models_involved "
            f"FROM OCREvidenceGroups WHERE video_id IN ({placeholders})",
            uniq_vids,
        ).fetchall():
            vid_s = str(vid)
            s_sec = float(est_s if est_s is not None else ts_ms) / 1000.0
            e_sec = float(est_e if est_e is not None else ts_ms) / 1000.0
            out[vid_s]["has_ocr_index"] = True
            out[vid_s]["evidence_nodes"].append(
                EvidenceNode(
                    node_id=f"ocr_{gid}",
                    kind="ocr",
                    text=str(text or ""),
                    start_sec=s_sec,
                    end_sec=max(s_sec, e_sec),
                    pts_source="pts_x_time_base",
                    provenance=f"OCREvidenceGroups:{models or 'unknown'}",
                    confidence=0.80,
                    calibrated=False,
                )
            )

        # 3. ASR evidence groups
        for gid, vid, s_ms, e_ms, text, models in con.execute(
            f"SELECT group_id, video_id, start_ms, end_ms, consensus_text, models_involved "
            f"FROM ASREvidenceGroups WHERE video_id IN ({placeholders})",
            uniq_vids,
        ).fetchall():
            vid_s = str(vid)
            s_sec = float(s_ms) / 1000.0
            e_sec = float(e_ms) / 1000.0
            out[vid_s]["has_asr_index"] = True
            out[vid_s]["evidence_nodes"].append(
                EvidenceNode(
                    node_id=f"asr_{gid}",
                    kind="asr",
                    text=str(text or ""),
                    start_sec=s_sec,
                    end_sec=max(s_sec, e_sec),
                    pts_source="pts_x_time_base",
                    provenance=f"ASREvidenceGroups:{models or 'unknown'}",
                    confidence=0.75,
                    calibrated=False,
                )
            )

        # 4. Object detections (compact: dedup per (video, timestamp_sec_rounded, class))
        obj_seen: set[tuple[str, int, str]] = set()
        for vid, ts_ms, cls_name, conf, model_id in con.execute(
            f"SELECT video_id, timestamp_ms, class_name, confidence, model_id "
            f"FROM FrameObjects WHERE video_id IN ({placeholders}) AND confidence >= 0.45",
            uniq_vids,
        ).fetchall():
            vid_s = str(vid)
            cls_s = str(cls_name or "").lower().strip()
            t_sec = float(ts_ms) / 1000.0
            key = (vid_s, int(round(t_sec)), cls_s)
            out[vid_s]["has_object_index"] = True
            if key in obj_seen:
                continue
            obj_seen.add(key)
            out[vid_s]["evidence_nodes"].append(
                EvidenceNode(
                    node_id=f"obj_{len(obj_seen)}",
                    kind="object",
                    text=cls_s,
                    start_sec=t_sec,
                    end_sec=t_sec,
                    pts_source="pts_x_time_base",
                    provenance=f"FrameObjects:{model_id or 'unknown'}",
                    confidence=float(conf),
                    calibrated=False,
                )
            )

        # 5. Shot/change-point boundaries from Keyframes.sampling_reason
        for vid, ts_ms, reason in con.execute(
            f"SELECT video_id, timestamp_ms, sampling_reason FROM Keyframes "
            f"WHERE video_id IN ({placeholders}) AND sampling_reason IS NOT NULL",
            uniq_vids,
        ).fetchall():
            rs = str(reason).lower()
            if any(k in rs for k in ("shot", "scene", "cut", "change", "boundary", "phash")):
                out[str(vid)]["shot_boundaries_sec"].append(round(float(ts_ms) / 1000.0, 4))

        for vid in uniq_vids:
            out[vid]["shot_boundaries_sec"] = sorted(set(out[vid]["shot_boundaries_sec"]))
    finally:
        con.close()
    return out


def fit_pillar_weights_oof(
    samples: Sequence[tuple[VideoEvidenceGraph, Sequence[RelationEdge], Sequence[tuple[float, float]]]],
    *,
    split_name: str = "train_clean",
    init_weights: PillarWeights | None = None,
) -> tuple[PillarWeights, dict[str, Any]]:
    """Validate strict zero-leakage split guard and return fitted/initialized pillar weights."""
    if split_name not in ALLOWED_FIT_SPLITS:
        raise ValueError(
            f"Zero-leakage violation: pillar weights may only be fit on {sorted(ALLOWED_FIT_SPLITS)}, got '{split_name}'"
        )
    w = init_weights or PillarWeights()
    return w, {
        "split_name": split_name,
        "n_samples": len(samples),
        "weights": {
            "w_temporal": w.w_temporal,
            "w_entity": w.w_entity,
            "w_state": w.w_state,
            "w_evidence": w.w_evidence,
            "w_coact_relax": w.w_coact_relax,
            "w_shot_snap": w.w_shot_snap,
        },
    }
