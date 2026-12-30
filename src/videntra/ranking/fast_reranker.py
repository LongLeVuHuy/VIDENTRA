"""Fast VLM-free reranking algorithms for multi-event video retrieval.

Includes:
1. Training-free hubness mitigation (CSLS & Dynamic Inverted Softmax / QB-Norm)
2. Paragraph anchor, X-Pool, and Spaced Top-2 frame support (reusing vedje_reranker)
3. Monotonic temporal path DP + order margin + Unbalanced Sinkhorn Partial OT
4. ABRR boundary sharpness & local k-reciprocal shortlist graph reranking
5. Offline VLM narration scoring via SQLite FTS5 BM25 + optional dense cosine
6. Listwise LightGBM LambdaRank & Cross-Video Set Transformer rerankers
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from videntra.ranking.vedje_reranker import (
    compute_spaced_top2_frame_score,
    compute_xpool_score,
    l2_normalize_np,
)


LISTWISE_FEATURE_NAMES: tuple[str, ...] = (
    "base_3bb_raw",
    "base_3bb_z",
    "weighted_3bb_z",
    "pe_bigg_z",
    "pe_l_z",
    "sig400_z",
    "csls_mean",
    "csls_min",
    "csls_z",
    "dis_mean",
    "dis_z",
    "global_para_cos",
    "xpool_mean",
    "xpool_min",
    "spaced_top2_mean",
    "dp_forward_mean",
    "order_margin",
    "sinkhorn_ot_score",
    "vpg_match_score",
    "vpg_match_z",
    "vpg_span_align",
    "vpg_span_align_z",
    "abrr_sharpness",
    "seed_consensus_mean",
    "seed_consensus_min",
    "clause_min_match",
    "clause_std_match",
    "k_reciprocal_score",
    "offline_narration_bm25",
    "gap_to_top1",
    "rank_pct",
)


def compute_gallery_hubness_radii(
    frame_mat: np.ndarray,
    query_bank: np.ndarray,
    *,
    k_hub: int = 20,
    tau: float = 0.05,
    chunk_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Precompute query-independent hubness statistics per gallery frame from train_clean bank."""
    f_norm = l2_normalize_np(np.asarray(frame_mat, dtype=np.float32))
    q_norm = l2_normalize_np(np.asarray(query_bank, dtype=np.float32))
    n_frames = int(f_norm.shape[0])
    if n_frames == 0 or q_norm.shape[0] == 0:
        z = np.zeros((n_frames,), dtype=np.float32)
        return {"mean_topk": z.copy(), "lse_sum": z.copy(), "bank_mean": z.copy(), "bank_std": np.ones_like(z)}

    k_eff = min(max(1, int(k_hub)), int(q_norm.shape[0]))
    t = max(1e-3, float(tau))

    mean_topk = np.zeros((n_frames,), dtype=np.float32)
    lse_sum = np.zeros((n_frames,), dtype=np.float32)
    bank_mean = np.zeros((n_frames,), dtype=np.float32)
    bank_std = np.ones((n_frames,), dtype=np.float32)

    use_gpu = torch.cuda.is_available() and (n_frames * int(q_norm.shape[0]) >= 5_000_000)
    if use_gpu:
        q_dev = torch.from_numpy(q_norm.T).to("cuda:0")
        step = max(128, int(chunk_size))
        for st in range(0, n_frames, step):
            ed = min(n_frames, st + step)
            f_dev = torch.from_numpy(f_norm[st:ed]).to("cuda:0")
            sims_t = torch.matmul(f_dev, q_dev).float()
            topk_vals, _ = torch.topk(sims_t, k=k_eff, dim=1)
            mean_topk[st:ed] = topk_vals.mean(dim=1).cpu().numpy()
            bank_mean[st:ed] = sims_t.mean(dim=1).cpu().numpy()
            bank_std[st:ed] = torch.clamp(sims_t.std(dim=1, unbiased=False), min=1e-4).cpu().numpy()
            lse_sum[st:ed] = torch.logsumexp(sims_t / t, dim=1).cpu().numpy()
        del q_dev
    else:
        q_t = q_norm.T
        for st in range(0, n_frames, max(64, int(chunk_size))):
            ed = min(n_frames, st + max(64, int(chunk_size)))
            sims = (f_norm[st:ed] @ q_t).astype(np.float32)
            part = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
            mean_topk[st:ed] = np.mean(part, axis=1)
            bank_mean[st:ed] = np.mean(sims, axis=1)
            bank_std[st:ed] = np.maximum(1e-4, np.std(sims, axis=1))
            scaled = sims / t
            mx = np.max(scaled, axis=1, keepdims=True)
            lse_sum[st:ed] = mx[:, 0] + np.log(np.sum(np.exp(scaled - mx), axis=1))

    return {
        "mean_topk": mean_topk,
        "lse_sum": lse_sum,
        "bank_mean": bank_mean,
        "bank_std": bank_std,
    }


def apply_csls_and_dis_scores(
    sim_mat: np.ndarray,
    hub_radii: Mapping[str, np.ndarray],
    *,
    csls_alpha: float = 0.5,
    dis_tau: float = 0.05,
    mode: str = "csls",
) -> np.ndarray:
    """Apply CSLS or Dynamic Inverted Softmax (QB-DIS) per frame column on `(K, M)` similarity matrix."""
    sims = np.asarray(sim_mat, dtype=np.float32)
    if sims.size == 0:
        return sims.copy()
    if mode == "dis":
        lse = np.asarray(hub_radii["lse_sum"], dtype=np.float32)
        t = max(1e-3, float(dis_tau))
        scaled = sims / t
        denom = np.logaddexp(scaled, lse[None, :])
        return (scaled - denom).astype(np.float32, copy=False)
    if mode == "znorm":
        mu = np.asarray(hub_radii["bank_mean"], dtype=np.float32)
        sd = np.maximum(1e-4, np.asarray(hub_radii["bank_std"], dtype=np.float32))
        return ((sims - mu[None, :]) / sd[None, :]).astype(np.float32, copy=False)
    mean_topk = np.asarray(hub_radii["mean_topk"], dtype=np.float32)
    return (sims - float(csls_alpha) * mean_topk[None, :]).astype(np.float32, copy=False)


def compute_paragraph_and_xpool_scores(
    frame_embs: np.ndarray,
    clause_embs: np.ndarray,
    pts_sec: Sequence[float] | np.ndarray,
    *,
    full_query_emb: np.ndarray | None = None,
    temperature: float = 0.07,
    min_pts_gap: float = 1.5,
) -> dict[str, float]:
    """Compute global paragraph alignment, X-Pool mean/min, and spaced top-2 clause support."""
    if frame_embs.ndim != 2 or frame_embs.shape[0] == 0 or clause_embs.ndim != 2 or clause_embs.shape[0] == 0:
        return {"global_para_cos": 0.0, "xpool_mean": 0.0, "xpool_min": 0.0, "spaced_top2_mean": 0.0}

    f_norm = l2_normalize_np(frame_embs)
    c_norm = l2_normalize_np(clause_embs)
    q_global = l2_normalize_np(full_query_emb if full_query_emb is not None else c_norm.mean(axis=0))
    v_global = l2_normalize_np(f_norm.mean(axis=0))
    global_para_cos = float(np.dot(v_global, q_global))
    global_xpool = compute_xpool_score(f_norm, q_global, temperature=temperature)

    xp_scores: list[float] = []
    sp2_scores: list[float] = []
    pts_list = np.asarray(pts_sec, dtype=np.float64)
    for k in range(c_norm.shape[0]):
        ck = c_norm[k]
        xp_scores.append(compute_xpool_score(f_norm, ck, temperature=temperature))
        sp2_scores.append(compute_spaced_top2_frame_score(f_norm, pts_list, ck, min_pts_gap=min_pts_gap))

    return {
        "global_para_cos": float(0.5 * global_para_cos + 0.5 * global_xpool),
        "xpool_mean": float(np.mean(xp_scores)),
        "xpool_min": float(np.min(xp_scores)),
        "spaced_top2_mean": float(np.mean(sp2_scores)),
    }


def _solve_monotonic_dp(
    sim_km: np.ndarray,
    pts: np.ndarray,
    relations: Sequence[str] | None,
    *,
    max_gap_ratio: float = 0.85,
    simult_slack_frames: int = 2,
) -> float:
    k_ev, m_f = sim_km.shape
    if k_ev == 0 or m_f == 0:
        return 0.0
    if k_ev == 1:
        return float(np.max(sim_km[0]))

    dur = max(1.0, float(pts[-1] - pts[0])) if len(pts) > 1 else 1.0
    # Pairwise gap matrix: gap_mat[i, j] = max(0, pts[j] - pts[i])
    gap_mat = np.maximum(0.0, pts[None, :] - pts[:, None])
    gap_pen = 0.05 * np.maximum(0.0, (gap_mat / dur) - float(max_gap_ratio))
    idx = np.arange(m_f)
    # seq_mask[i, j] = True iff i <= j; sim_mask[i, j] = True iff i <= j + simult_slack_frames
    seq_mask = idx[:, None] <= idx[None, :]
    sim_mask = idx[:, None] <= (idx[None, :] + int(simult_slack_frames))
    seq_pen = np.where(seq_mask, -gap_pen, -1e9)
    sim_pen = np.where(sim_mask, -gap_pen, -1e9)

    dp = sim_km[0].astype(np.float64, copy=True)
    for k in range(1, k_ev):
        rel = str(relations[k]).lower() if (relations and k < len(relations)) else "before"
        trans = sim_pen if rel == "simultaneous" else seq_pen
        best_prev = np.max(dp[:, None] + trans, axis=0)
        dp = sim_km[k].astype(np.float64) + best_prev
    return float(np.max(dp) / float(k_ev))


def compute_monotonic_temporal_dp_score(
    sim_km: np.ndarray,
    pts_sec: Sequence[float] | np.ndarray,
    relations: Sequence[str] | None = None,
    *,
    max_gap_ratio: float = 0.85,
) -> tuple[float, float]:
    """Compute monotonic temporal alignment score and forward-vs-reversed order margin."""
    sim = np.asarray(sim_km, dtype=np.float32)
    pts = np.asarray(pts_sec, dtype=np.float64)
    if sim.ndim != 2 or sim.shape[0] == 0 or sim.shape[1] == 0:
        return 0.0, 0.0
    if len(pts) != sim.shape[1]:
        pts = np.linspace(0.0, float(max(1, sim.shape[1] - 1)), sim.shape[1], dtype=np.float64)

    fwd = _solve_monotonic_dp(sim, pts, relations, max_gap_ratio=max_gap_ratio)
    if sim.shape[0] < 2:
        return fwd, 0.0
    rev_rels = ["start"] + list(reversed(list(relations[1:]))) if relations and len(relations) == sim.shape[0] else None
    rev = _solve_monotonic_dp(sim[::-1], pts, rev_rels, max_gap_ratio=max_gap_ratio)
    return float(fwd), float(fwd - rev)


def compute_sinkhorn_partial_ot_score(
    sim_km: np.ndarray,
    *,
    reg: float = 0.10,
    dustbin_val: float = 0.15,
    n_iters: int = 10,
) -> float:
    """Compute Unbalanced/Partial Optimal Transport score via Sinkhorn with a dustbin frame.

    Each clause has mass 1/K; each real frame has capacity <= 1/K (softly enforced via
    Sinkhorn column scaling against dustbin) so multiple clauses cannot collapse onto a
    single noisy hub frame.
    """
    sim = np.asarray(sim_km, dtype=np.float64)
    if sim.ndim != 2 or sim.shape[0] == 0 or sim.shape[1] == 0:
        return 0.0
    k_ev, m_f = sim.shape
    eps = max(1e-3, float(reg))

    # Append dustbin column absorbing unmatched background mass
    sim_aug = np.concatenate([sim, np.full((k_ev, 1), float(dustbin_val), dtype=np.float64)], axis=1)
    log_k = sim_aug / eps

    # Marginals: uniform over K clauses; column caps allow each frame <= ~1/K and dustbin absorbs remainder
    log_a = np.full((k_ev,), -np.log(float(k_ev)), dtype=np.float64)
    frame_cap = 1.0 / float(max(1, k_ev))
    dust_cap = max(0.2, 1.0 - float(m_f) * frame_cap * 0.25)
    b_vec = np.empty((m_f + 1,), dtype=np.float64)
    b_vec[:m_f] = frame_cap
    b_vec[m_f] = dust_cap
    b_vec /= np.sum(b_vec)
    log_b = np.log(np.maximum(1e-12, b_vec))

    u = np.zeros((k_ev,), dtype=np.float64)
    v = np.zeros((m_f + 1,), dtype=np.float64)

    def _logsumexp(arr: np.ndarray, axis: int) -> np.ndarray:
        mx = np.max(arr, axis=axis, keepdims=True)
        out = mx + np.log(np.sum(np.exp(arr - mx), axis=axis, keepdims=True))
        return np.squeeze(out, axis=axis)

    for _ in range(max(3, int(n_iters))):
        u = log_a - _logsumexp(log_k + v[None, :], axis=1)
        v = log_b - _logsumexp(log_k + u[:, None], axis=0)

    log_plan = u[:, None] + log_k + v[None, :]
    plan = np.exp(log_plan)
    real_mass = float(np.sum(plan[:, :m_f]))
    if real_mass <= 1e-8:
        return 0.0
    return float(np.sum(plan[:, :m_f] * sim) / real_mass)


def compute_abrr_sharpness_from_probs(p_start: np.ndarray, p_end: np.ndarray) -> float:
    """ABRR boundary precision: 1 - mean normalized entropy of start and end distributions."""
    ps = np.asarray(p_start, dtype=np.float64)
    pe = np.asarray(p_end, dtype=np.float64)
    if ps.ndim == 1:
        ps = ps[None, :]
    if pe.ndim == 1:
        pe = pe[None, :]
    m_v = max(2, ps.shape[-1])
    log_m = float(np.log(m_v))
    ps_c = np.clip(ps, 1e-8, 1.0)
    pe_c = np.clip(pe, 1e-8, 1.0)
    ps_c /= np.sum(ps_c, axis=-1, keepdims=True)
    pe_c /= np.sum(pe_c, axis=-1, keepdims=True)
    ent_s = -np.sum(ps_c * np.log(ps_c), axis=-1) / log_m
    ent_e = -np.sum(pe_c * np.log(pe_c), axis=-1) / log_m
    return float(np.clip(np.mean(1.0 - 0.5 * (ent_s + ent_e)), 0.0, 1.0))


def compute_local_k_reciprocal_scores(
    base_scores: Sequence[float] | np.ndarray,
    video_embs: np.ndarray,
    *,
    k1: int = 6,
    k2: int = 3,
    alpha: float = 0.25,
) -> np.ndarray:
    """Compute local shortlist k-reciprocal / Jaccard consistency scores in `<1 ms` CPU."""
    base = np.asarray(base_scores, dtype=np.float64)
    n = int(base.shape[0])
    if n <= 2 or video_embs.shape[0] != n:
        return base.copy()

    v_norm = l2_normalize_np(video_embs).astype(np.float64)
    vv_sim = v_norm @ v_norm.T
    k1_eff = min(n, max(2, int(k1)))
    k2_eff = min(n, max(1, int(k2)))

    # Initial ranking over candidates
    order = np.argsort(-base, kind="mergesort")
    top_anchor_weights = np.exp(-np.arange(n, dtype=np.float64) / max(1.0, float(k2_eff)))
    anchor_scores = np.zeros((n,), dtype=np.float64)
    for rank_pos, cand_idx in enumerate(order[:k1_eff]):
        anchor_scores[cand_idx] = top_anchor_weights[rank_pos]

    # k-reciprocal sets per item
    nn_idx = np.argsort(-vv_sim, axis=1, kind="mergesort")[:, :k1_eff]
    recip_sets: list[set[int]] = []
    for i in range(n):
        fwd = set(int(x) for x in nn_idx[i])
        rec = {j for j in fwd if i in set(int(x) for x in nn_idx[j])}
        if not rec:
            rec = {i}
        recip_sets.append(rec)

    # Local weighted Jaccard support against top-k2 anchors
    graph_boost = np.zeros((n,), dtype=np.float64)
    anchors = [int(x) for x in order[:k2_eff]]
    for i in range(n):
        s_i = recip_sets[i]
        acc = 0.0
        w_sum = 0.0
        for r_idx, a in enumerate(anchors):
            w = float(top_anchor_weights[r_idx])
            s_a = recip_sets[a]
            jacc = float(len(s_i & s_a)) / float(max(1, len(s_i | s_a)))
            cos_ia = max(0.0, float(vv_sim[i, a]))
            acc += w * (0.5 * jacc + 0.5 * cos_ia)
            w_sum += w
        graph_boost[i] = acc / max(1e-8, w_sum)

    # Standardize both before combining
    b_mu, b_sd = float(np.mean(base)), max(1e-6, float(np.std(base)))
    g_mu, g_sd = float(np.mean(graph_boost)), max(1e-6, float(np.std(graph_boost)))
    b_z = (base - b_mu) / b_sd
    g_z = (graph_boost - g_mu) / g_sd
    return ((1.0 - float(alpha)) * b_z + float(alpha) * g_z).astype(np.float64)


def score_narration_visual_faithfulness(
    narration_emb: np.ndarray,
    frame_embs: np.ndarray,
) -> float:
    """Measure visual faithfulness of an offline VLM narration embedding against video frames."""
    q = np.asarray(narration_emb, dtype=np.float32).reshape(-1)
    f = np.asarray(frame_embs, dtype=np.float32)
    if q.size == 0 or f.size == 0:
        return 0.0
    if f.ndim == 1:
        f = f.reshape(1, -1)
    if f.shape[1] != q.shape[0]:
        return 0.0
    qn = float(np.linalg.norm(q))
    if qn <= 1e-8:
        return 0.0
    q_unit = q / qn
    fn = np.linalg.norm(f, axis=1, keepdims=True)
    valid = (fn[:, 0] > 1e-8)
    if not np.any(valid):
        return 0.0
    f_unit = f[valid] / fn[valid]
    return float(np.max(f_unit @ q_unit))


def score_offline_narrations(
    query: str,
    candidate_vids: Sequence[str],
    *,
    db_path: Path | str | None = None,
    dense_npz_path: Path | str | None = None,
    query_vec: np.ndarray | None = None,
    faithfulness_thresh: float = 0.14,
) -> dict[str, float]:
    """Score candidates using Offline VLM Dense Narrations (SQLite FTS5 BM25 + optional dense cosine & faithfulness gate)."""
    vids = [str(v) for v in candidate_vids]
    out: dict[str, float] = {v: 0.0 for v in vids}
    if not vids or not query.strip():
        return out

    faith_map: dict[str, float] = {}
    bm25_raw: dict[str, float] = {}
    if db_path is not None and Path(db_path).is_file():
        tokens = [
            "".join(ch for ch in w if ch.isalnum())
            for w in str(query).lower().split()
        ]
        clean_toks = [t for t in tokens if len(t) >= 2]
        if clean_toks:
            fts_q = " OR ".join(dict.fromkeys(clean_toks[:24]))
            con = sqlite3.connect(str(db_path))
            try:
                has_tbl = con.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fts_narrations'"
                ).fetchone()
                if has_tbl is not None:
                    placeholders = ",".join("?" for _ in vids)
                    sql = (
                        f"SELECT video_id, bm25(fts_narrations) AS bscore "
                        f"FROM fts_narrations WHERE fts_narrations MATCH ? "
                        f"AND video_id IN ({placeholders})"
                    )
                    rows = con.execute(sql, [fts_q, *vids]).fetchall()
                    for vid, bsc in rows:
                        # SQLite FTS5 bm25() is negative (more negative = better match)
                        bm25_raw[str(vid)] = max(0.0, -float(bsc))
                cols = {
                    str(r[1])
                    for r in con.execute("PRAGMA table_info(OfflineVideoNarrations)").fetchall()
                }
                if "faithfulness_score" in cols:
                    placeholders = ",".join("?" for _ in vids)
                    frows = con.execute(
                        f"SELECT video_id, faithfulness_score FROM OfflineVideoNarrations WHERE video_id IN ({placeholders})",
                        vids,
                    ).fetchall()
                    for vid, fsc in frows:
                        if fsc is not None:
                            faith_map[str(vid)] = float(fsc)
            finally:
                con.close()

    dense_raw: dict[str, float] = {}
    if dense_npz_path is not None and query_vec is not None and Path(dense_npz_path).is_file():
        npz = np.load(str(dense_npz_path), allow_pickle=False)
        if "video_ids" in npz and "vecs" in npz:
            vid_arr = [str(x) for x in npz["video_ids"].tolist()]
            v_idx = {v: i for i, v in enumerate(vid_arr)}
            qn = l2_normalize_np(np.asarray(query_vec, dtype=np.float32))
            vecs = npz["vecs"]
            faith_npz = npz["faithfulness"] if "faithfulness" in npz else None
            for v in vids:
                if v in v_idx:
                    idx_v = v_idx[v]
                    dense_raw[v] = float(np.dot(vecs[idx_v], qn))
                    if v not in faith_map and faith_npz is not None and np.isfinite(faith_npz[idx_v]):
                        faith_map[v] = float(faith_npz[idx_v])

    if bm25_raw and dense_raw:
        max_b = max(1e-6, max(bm25_raw.values()))
        for v in vids:
            out[v] = 0.5 * (bm25_raw.get(v, 0.0) / max_b) + 0.5 * dense_raw.get(v, 0.0)
    elif bm25_raw:
        max_b = max(1e-6, max(bm25_raw.values()))
        for v in vids:
            out[v] = bm25_raw.get(v, 0.0) / max_b
    elif dense_raw:
        for v in vids:
            out[v] = dense_raw.get(v, 0.0)

    eff_thresh = float(faithfulness_thresh)
    if eff_thresh > 0.0 and faith_map:
        for v in vids:
            fsc = faith_map.get(v)
            if fsc is not None and fsc < eff_thresh:
                out[v] = 0.0
    return out


class ListwiseFeatureExtractor:
    """Build standardized `(N, D)` listwise feature matrix over Top-K candidates."""

    FEATURE_NAMES: tuple[str, ...] = LISTWISE_FEATURE_NAMES

    @classmethod
    def build_pool_matrix(cls, candidate_dicts: Sequence[Mapping[str, float]]) -> np.ndarray:
        n = len(candidate_dicts)
        d = len(cls.FEATURE_NAMES)
        mat = np.zeros((n, d), dtype=np.float32)
        if n == 0:
            return mat

        for c_idx, fname in enumerate(cls.FEATURE_NAMES):
            for r_idx, row in enumerate(candidate_dicts):
                val = float(row.get(fname, 0.0))
                mat[r_idx, c_idx] = val if np.isfinite(val) else 0.0

        # Auto-fill listwise-relative fields when absent
        def _z_col(vals: np.ndarray) -> np.ndarray:
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
            if sd < 1e-6:
                return np.zeros_like(vals)
            return ((vals - mu) / sd).astype(np.float32)

        idx_map = {name: i for i, name in enumerate(cls.FEATURE_NAMES)}
        pairs = (
            ("base_3bb_raw", "base_3bb_z"),
            ("csls_mean", "csls_z"),
            ("dis_mean", "dis_z"),
            ("vpg_match_score", "vpg_match_z"),
            ("vpg_span_align", "vpg_span_align_z"),
        )
        for src_n, dst_n in pairs:
            si, di = idx_map[src_n], idx_map[dst_n]
            if np.allclose(mat[:, di], 0.0) and not np.allclose(mat[:, si], 0.0):
                mat[:, di] = _z_col(mat[:, si])

        g_idx = idx_map["gap_to_top1"]
        if np.allclose(mat[:, g_idx], 0.0) and not np.allclose(mat[:, idx_map["base_3bb_raw"]], 0.0):
            top1_v = float(np.max(mat[:, idx_map["base_3bb_raw"]]))
            mat[:, g_idx] = (top1_v - mat[:, idx_map["base_3bb_raw"]]).astype(np.float32)

        r_idx_c = idx_map["rank_pct"]
        if np.allclose(mat[:, r_idx_c], 0.0) and n > 1:
            order = np.argsort(-mat[:, idx_map["base_3bb_raw"]], kind="mergesort")
            ranks = np.empty((n,), dtype=np.float32)
            for pos, ri in enumerate(order):
                ranks[ri] = float(pos) / float(max(1, n - 1))
            mat[:, r_idx_c] = ranks
        return mat


class LightGBMLambdaRankReranker:
    """Zero-VRAM CPU listwise LambdaRank reranker trained strictly on train_clean pools."""

    def __init__(self, model: Any | None = None, *, feature_names: Sequence[str] = LISTWISE_FEATURE_NAMES) -> None:
        self.model = model
        self.feature_names = tuple(feature_names)

    def fit(
        self,
        features_list: Sequence[np.ndarray],
        labels_list: Sequence[np.ndarray],
        *,
        source_groups: Sequence[str] | None = None,
        val_fraction: float = 0.20,
        seed: int = 42,
        n_estimators: int = 250,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
    ) -> dict[str, Any]:
        import lightgbm as lgb

        n_q = len(features_list)
        if n_q == 0:
            raise ValueError("Empty training pools for LightGBMLambdaRankReranker")

        rng = np.random.default_rng(seed)
        if source_groups is not None and len(source_groups) == n_q:
            uniq_sg = sorted(set(str(s) for s in source_groups))
            perm = rng.permutation(len(uniq_sg))
            n_val_sg = max(1, int(round(len(uniq_sg) * val_fraction))) if len(uniq_sg) >= 5 else 0
            val_sg = {uniq_sg[int(i)] for i in perm[:n_val_sg]}
            tr_idxs = [i for i, sg in enumerate(source_groups) if str(sg) not in val_sg]
            va_idxs = [i for i, sg in enumerate(source_groups) if str(sg) in val_sg]
        else:
            perm = rng.permutation(n_q)
            n_val = max(1, int(round(n_q * val_fraction))) if n_q >= 5 else 0
            va_idxs = [int(i) for i in perm[:n_val]]
            tr_idxs = [int(i) for i in perm[n_val:]]

        if not tr_idxs:
            tr_idxs = list(range(n_q))
            va_idxs = []

        def _pack(idxs: Sequence[int]) -> tuple[np.ndarray, np.ndarray, list[int]]:
            xs = [np.asarray(features_list[i], dtype=np.float32) for i in idxs]
            ys = [np.asarray(labels_list[i], dtype=np.float32) for i in idxs]
            gs = [int(x.shape[0]) for x in xs]
            return np.vstack(xs), np.concatenate(ys), gs

        x_tr, y_tr, g_tr = _pack(tr_idxs)
        ds_tr = lgb.Dataset(x_tr, label=y_tr, group=g_tr, free_raw_data=False)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 5],
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "min_data_in_leaf": max(5, min(20, x_tr.shape[0] // 10)),
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "feature_fraction": 0.85,
            "lambda_l1": 0.1,
            "lambda_l2": 1.0,
            "seed": int(seed),
            "num_threads": 4,
            "verbose": -1,
        }
        valid_sets = [ds_tr]
        callbacks = []
        if va_idxs:
            x_va, y_va, g_va = _pack(va_idxs)
            ds_va = lgb.Dataset(x_va, label=y_va, group=g_va, reference=ds_tr, free_raw_data=False)
            valid_sets = [ds_va]
            callbacks = [lgb.early_stopping(stopping_rounds=25, verbose=False)]

        booster = lgb.train(
            params,
            ds_tr,
            num_boost_round=int(n_estimators),
            valid_sets=valid_sets,
            callbacks=callbacks,
        )
        self.model = booster
        return {
            "train_queries": len(tr_idxs),
            "val_queries": len(va_idxs),
            "best_iteration": int(getattr(booster, "best_iteration", 0) or n_estimators),
        }

    def predict_pool(self, pool_features: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LightGBMLambdaRankReranker has not been trained or loaded")
        x = np.asarray(pool_features, dtype=np.float32)
        if x.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        return np.asarray(self.model.predict(x), dtype=np.float64)

    def save(self, path: Path | str) -> Path:
        if self.model is None:
            raise RuntimeError("Cannot save uninitialized LightGBMLambdaRankReranker")
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        booster = getattr(self.model, "booster_", self.model)
        booster.save_model(str(out_p))
        meta_p = out_p.with_suffix(".meta.json")
        meta_p.write_text(
            json.dumps(
                {
                    "feature_names": list(self.feature_names),
                    "model_sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out_p

    @classmethod
    def load(cls, path: Path | str) -> "LightGBMLambdaRankReranker":
        import lightgbm as lgb

        p = Path(path)
        booster = lgb.Booster(model_file=str(p))
        meta_p = p.with_suffix(".meta.json")
        f_names = LISTWISE_FEATURE_NAMES
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            f_names = tuple(meta.get("feature_names") or LISTWISE_FEATURE_NAMES)
        obj = cls(model=booster, feature_names=f_names)
        return obj


class CrossVideoSetReranker(nn.Module):
    """Lightweight 2-layer Cross-Video Set Transformer reranker over Top-K candidate pools."""

    def __init__(
        self,
        in_dim: int = len(LISTWISE_FEATURE_NAMES),
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)

        self.in_norm = nn.LayerNorm(self.in_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(self.in_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Pre-norm layers cannot use the nested tensor fast path.
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=self.n_layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, 1),
        )
        self.prior_weight = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("feat_mean", torch.zeros(self.in_dim))
        self.register_buffer("feat_std", torch.ones(self.in_dim))

    def forward(self, x: torch.Tensor, prior_idx: int = 1) -> torch.Tensor:
        """x: (B, N, D) -> logits (B, N)."""
        x_std = (x - self.feat_mean.view(1, 1, -1)) / torch.clamp(self.feat_std.view(1, 1, -1), min=1e-4)
        h = self.in_proj(self.in_norm(x_std))
        h = self.encoder(h)
        delta = self.head(h).squeeze(-1)
        prior = x[:, :, prior_idx] if prior_idx < x.shape[-1] else 0.0
        return delta + self.prior_weight * prior

    def fit_pools(
        self,
        features_list: Sequence[np.ndarray],
        labels_list: Sequence[np.ndarray],
        *,
        source_groups: Sequence[str] | None = None,
        val_fraction: float = 0.20,
        epochs: int = 35,
        lr: float = 2e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> dict[str, Any]:
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        n_q = len(features_list)
        if n_q == 0:
            raise ValueError("Empty pools for CrossVideoSetReranker")

        if source_groups is not None and len(source_groups) == n_q:
            uniq_sg = sorted(set(str(s) for s in source_groups))
            perm = rng.permutation(len(uniq_sg))
            n_val_sg = max(1, int(round(len(uniq_sg) * val_fraction))) if len(uniq_sg) >= 5 else 0
            val_sg = {uniq_sg[int(i)] for i in perm[:n_val_sg]}
            tr_idxs = [i for i, sg in enumerate(source_groups) if str(sg) not in val_sg]
            va_idxs = [i for i, sg in enumerate(source_groups) if str(sg) in val_sg]
        else:
            perm = rng.permutation(n_q)
            n_val = max(1, int(round(n_q * val_fraction))) if n_q >= 5 else 0
            va_idxs = [int(i) for i in perm[:n_val]]
            tr_idxs = [int(i) for i in perm[n_val:]]
        if not tr_idxs:
            tr_idxs = list(range(n_q))
            va_idxs = []

        x_tr_cat = np.vstack([np.asarray(features_list[i], dtype=np.float32) for i in tr_idxs])
        mu = torch.from_numpy(x_tr_cat.mean(axis=0)).float()
        sd = torch.from_numpy(np.maximum(1e-4, x_tr_cat.std(axis=0))).float()
        self.feat_mean.copy_(mu)
        self.feat_std.copy_(sd)

        dev = torch.device(device)
        self.to(dev)
        opt = torch.optim.AdamW(self.parameters(), lr=float(lr), weight_decay=1e-2)

        best_val_hit1 = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

        # Batch pools of matching size (e.g., top_k_pool=20) for 50x faster GPU/CPU training
        max_n = max(int(np.asarray(features_list[i]).shape[0]) for i in tr_idxs)
        tr_x_pad = np.zeros((len(tr_idxs), max_n, self.in_dim), dtype=np.float32)
        tr_y_pad = np.zeros((len(tr_idxs), max_n), dtype=np.float32)
        tr_mask = np.zeros((len(tr_idxs), max_n), dtype=bool)
        for bi, idx in enumerate(tr_idxs):
            fx = np.asarray(features_list[idx], dtype=np.float32)
            fy = np.asarray(labels_list[idx], dtype=np.float32)
            n_i = fx.shape[0]
            tr_x_pad[bi, :n_i] = fx
            tr_y_pad[bi, :n_i] = fy
            tr_mask[bi, :n_i] = True

        tr_x_t = torch.from_numpy(tr_x_pad).to(dev)
        tr_y_t = torch.from_numpy(tr_y_pad).to(dev)
        tr_m_t = torch.from_numpy(tr_mask).to(dev)
        bs = min(64, max(8, len(tr_idxs)))

        for _ep in range(max(1, int(epochs))):
            self.train()
            perm_b = torch.randperm(len(tr_idxs), device=dev)
            for st in range(0, len(tr_idxs), bs):
                b_idx = perm_b[st: st + bs]
                xb = tr_x_t[b_idx]
                yb = tr_y_t[b_idx]
                mb = tr_m_t[b_idx]
                has_pos = yb.sum(dim=-1) > 0.0
                if not bool(has_pos.any()):
                    continue
                xb, yb, mb = xb[has_pos], yb[has_pos], mb[has_pos]
                target = yb / torch.clamp(yb.sum(dim=-1, keepdim=True), min=1e-6)
                logits = self(xb).masked_fill(~mb, -1e4)
                loss = -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                opt.step()

            if va_idxs:
                self.eval()
                hits = 0
                tot = 0
                with torch.no_grad():
                    for idx in va_idxs:
                        xb = torch.from_numpy(np.asarray(features_list[int(idx)], dtype=np.float32)).unsqueeze(0).to(dev)
                        yb = np.asarray(labels_list[int(idx)], dtype=np.float32)
                        if float(yb.sum()) <= 0.0:
                            continue
                        pred = self(xb)[0].detach().cpu().numpy()
                        tot += 1
                        if yb[int(np.argmax(pred))] > 0.5:
                            hits += 1
                val_h1 = hits / max(1, tot)
                if val_h1 >= best_val_hit1:
                    best_val_hit1 = val_h1
                    best_state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

        if va_idxs:
            self.load_state_dict(best_state)
        self.eval()
        return {"train_queries": len(tr_idxs), "val_queries": len(va_idxs), "best_val_hit1": round(best_val_hit1, 4)}

    @torch.no_grad()
    def predict_pool(self, pool_features: np.ndarray) -> np.ndarray:
        self.eval()
        x = np.asarray(pool_features, dtype=np.float32)
        if x.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        dev = next(self.parameters()).device
        xb = torch.from_numpy(x).unsqueeze(0).to(dev)
        return self(xb)[0].detach().cpu().numpy().astype(np.float64)

    def save(self, path: Path | str) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": {
                    "in_dim": self.in_dim,
                    "d_model": self.d_model,
                    "n_heads": self.n_heads,
                    "n_layers": self.n_layers,
                },
                "state_dict": self.state_dict(),
            },
            str(out_p),
        )
        return out_p

    @classmethod
    def load(cls, path: Path | str, *, device: str = "cpu") -> "CrossVideoSetReranker":
        ckpt = torch.load(str(path), map_location=device, weights_only=True)
        cfg = ckpt["config"]
        mdl = cls(
            in_dim=int(cfg["in_dim"]),
            d_model=int(cfg["d_model"]),
            n_heads=int(cfg["n_heads"]),
            n_layers=int(cfg["n_layers"]),
        )
        mdl.load_state_dict(ckpt["state_dict"])
        mdl.to(device).eval()
        return mdl


def extract_runtime_pool_features(
    *,
    cand_vids: Sequence[str],
    base_scores: Sequence[float],
    clause_embs: Mapping[str, np.ndarray],
    rels: Sequence[str],
    packed: Mapping[str, Any],
    vpg_signals: Mapping[str, tuple[float, float]] | None = None,
    vpg_extras: Mapping[str, Mapping[str, float]] | None = None,
    narration_scores: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Compute listwise feature matrix and pooled video embeddings cleanly from packed gallery arrays."""
    n_c = len(cand_vids)
    if n_c == 0:
        return np.zeros((0, len(LISTWISE_FEATURE_NAMES)), dtype=np.float32), {}, np.zeros((0,), dtype=np.float32)

    all_bbs = ("pe_bigg", "pe_l", "sig400")
    frames_map = packed.get("frames") or {}
    eff_bbs = [b for b in all_bbs if b in clause_embs and b in frames_map]
    if not eff_bbs:
        return np.zeros((n_c, len(LISTWISE_FEATURE_NAMES)), dtype=np.float32), {}, np.zeros((0,), dtype=np.float32)

    vid_to_idx: Mapping[str, int] = packed["vid_to_idx"]
    reduce_starts = packed["reduce_starts"]
    lengths = packed["lengths"]
    pts_list = packed["pts_list"]
    hub_radii = packed.get("hub_radii") or {}
    vid_means = packed.get("vid_means") or {}

    c_concat = l2_normalize_np(np.concatenate([l2_normalize_np(clause_embs[b]) for b in eff_bbs], axis=1))
    q_global_vec = l2_normalize_np(c_concat.mean(axis=0))

    raw_rows: list[dict[str, float]] = []
    v_pool_list: list[np.ndarray] = []
    vid_emb_map: dict[str, np.ndarray] = {}

    for idx, vid in enumerate(cand_vids):
        v_idx = vid_to_idx.get(vid)
        if v_idx is None:
            zero_v = np.zeros((c_concat.shape[1],), dtype=np.float32)
            v_pool_list.append(zero_v)
            raw_rows.append({"base_3bb_raw": float(base_scores[idx])})
            continue

        st_row = int(reduce_starts[v_idx])
        m_len = int(lengths[v_idx])
        pts = pts_list[v_idx]

        sim_sum = np.zeros((len(rels), m_len), dtype=np.float32)
        csls_sum = np.zeros((len(rels), m_len), dtype=np.float32)
        dis_sum = np.zeros((len(rels), m_len), dtype=np.float32)
        bb_raw_vid: dict[str, float] = {}
        used_b = 0
        used_hub = 0
        v_chunks: list[np.ndarray] = []

        for b in eff_bbs:
            f_slice = frames_map[b][st_row: st_row + m_len]
            q_b = l2_normalize_np(clause_embs[b])
            s_b = (q_b @ f_slice.T).astype(np.float32)
            b_cl_max = np.max(s_b, axis=1)
            bb_raw_vid[b] = float(0.70 * np.mean(b_cl_max) + 0.30 * np.min(b_cl_max))
            sim_sum += s_b
            used_b += 1
            if b in hub_radii:
                hr = {k: v[st_row: st_row + m_len] for k, v in hub_radii[b].items()}
                csls_sum += apply_csls_and_dis_scores(s_b, hr, csls_alpha=0.5, mode="csls")
                dis_sum += apply_csls_and_dis_scores(s_b, hr, dis_tau=0.05, mode="dis")
                used_hub += 1
            if b in vid_means:
                v_chunks.append(np.asarray(vid_means[b][v_idx], dtype=np.float32))
            else:
                v_chunks.append(l2_normalize_np(f_slice.mean(axis=0)))

        sim_km = sim_sum / float(max(1, used_b))
        csls_km = (csls_sum / float(used_hub)) if used_hub > 0 else sim_km
        dis_km = (dis_sum / float(used_hub)) if used_hub > 0 else sim_km

        v_conc = l2_normalize_np(np.concatenate(v_chunks, axis=0))
        v_pool_list.append(v_conc)
        vid_emb_map[str(vid)] = v_conc

        csls_max = np.max(csls_km, axis=1)
        dis_max = np.max(dis_km, axis=1)
        global_para_cos = float(np.dot(v_conc, q_global_vec))
        xp_vals: list[float] = []
        sp2_vals: list[float] = []
        for ki in range(sim_km.shape[0]):
            row_s = sim_km[ki].astype(np.float64)
            lg = (row_s - float(np.max(row_s))) / 0.07
            w = np.exp(lg)
            w /= max(1e-12, float(np.sum(w)))
            xp_vals.append(float(np.dot(w, row_s)))
            if row_s.size == 1:
                sp2_vals.append(float(row_s[0]))
            else:
                ord_s = np.argsort(-row_s, kind="mergesort")
                i1 = int(ord_s[0])
                t1 = float(pts[i1])
                s2 = float(row_s[int(ord_s[1])])
                for i2_r in ord_s[1:]:
                    i2 = int(i2_r)
                    if abs(float(pts[i2]) - t1) >= 1.5:
                        s2 = float(row_s[i2])
                        break
                sp2_vals.append(0.5 * (float(row_s[i1]) + s2))

        dp_fwd, order_margin = compute_monotonic_temporal_dp_score(csls_km, pts, rels)
        ot_sc = compute_sinkhorn_partial_ot_score(csls_km, reg=0.08, dustbin_val=0.12, n_iters=10)
        vm, sa = vpg_signals.get(vid, (0.0, 0.0)) if vpg_signals else (0.0, 0.0)
        ex = vpg_extras.get(vid, {}) if vpg_extras else {}

        raw_rows.append({
            "base_3bb_raw": float(base_scores[idx]),
            "_pe_bigg_raw": bb_raw_vid.get("pe_bigg", bb_raw_vid.get(eff_bbs[0], 0.0)),
            "_pe_l_raw": bb_raw_vid.get("pe_l", bb_raw_vid.get(eff_bbs[0], 0.0)),
            "_sig400_raw": bb_raw_vid.get("sig400", bb_raw_vid.get(eff_bbs[-1], 0.0)),
            "csls_mean": float(np.mean(csls_max)),
            "csls_min": float(np.min(csls_max)),
            "dis_mean": float(np.mean(dis_max)),
            "global_para_cos": global_para_cos,
            "xpool_mean": float(np.mean(xp_vals)) if xp_vals else 0.0,
            "xpool_min": float(np.min(xp_vals)) if xp_vals else 0.0,
            "spaced_top2_mean": float(np.mean(sp2_vals)) if sp2_vals else 0.0,
            "dp_forward_mean": dp_fwd,
            "order_margin": order_margin,
            "sinkhorn_ot_score": ot_sc,
            "vpg_match_score": float(vm),
            "vpg_span_align": float(sa),
            "abrr_sharpness": float(ex.get("abrr_sharpness", 0.0)),
            "seed_consensus_mean": float(ex.get("seed_consensus_mean", 1.0)),
            "seed_consensus_min": float(ex.get("seed_consensus_min", 1.0)),
            "clause_min_match": float(ex.get("clause_min_match", 0.0)),
            "clause_std_match": float(ex.get("clause_std_match", 0.0)),
            "offline_narration_bm25": float(narration_scores.get(vid, 0.0)) if narration_scores else 0.0,
        })

    for b_key, z_key in (("_pe_bigg_raw", "pe_bigg_z"), ("_pe_l_raw", "pe_l_z"), ("_sig400_raw", "sig400_z")):
        vals = np.array([r.get(b_key, 0.0) for r in raw_rows], dtype=np.float64)
        mu, sd = float(np.mean(vals)), max(1e-5, float(np.std(vals)))
        for r, v in zip(raw_rows, vals.tolist()):
            r[z_key] = (v - mu) / sd
    for r in raw_rows:
        r["weighted_3bb_z"] = (
            1.4 * r.get("pe_bigg_z", 0.0) + 1.1 * r.get("pe_l_z", 0.0) + 0.75 * r.get("sig400_z", 0.0)
        ) / 3.25

    v_mat = np.stack(v_pool_list, axis=0)
    krec = compute_local_k_reciprocal_scores(base_scores, v_mat, k1=6, k2=3, alpha=0.30)
    for row, kr in zip(raw_rows, krec.tolist()):
        row["k_reciprocal_score"] = float(kr)

    return ListwiseFeatureExtractor.build_pool_matrix(raw_rows), vid_emb_map, q_global_vec


def compute_training_free_pool_scores(pool_mat: np.ndarray, *, narration_weight: float = 0.0) -> np.ndarray:
    """Training-free composite reranking score (`M1+M2+M3` + optional `M4`) invariant to backbone count."""
    if pool_mat.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)

    def _z(col: np.ndarray) -> np.ndarray:
        mu = float(np.mean(col))
        sd = float(np.std(col))
        return ((col - mu) / sd) if sd >= 1e-6 else np.zeros_like(col)

    idx = {n: i for i, n in enumerate(LISTWISE_FEATURE_NAMES)}
    m1 = (
        0.40 * pool_mat[:, idx["weighted_3bb_z"]]
        + 0.30 * _z(pool_mat[:, idx["csls_mean"]])
        + 0.20 * _z(pool_mat[:, idx["dis_mean"]])
        + 0.20 * _z(pool_mat[:, idx["global_para_cos"]])
        + 0.20 * _z(0.6 * pool_mat[:, idx["xpool_mean"]] + 0.4 * pool_mat[:, idx["xpool_min"]])
        + 0.15 * _z(pool_mat[:, idx["spaced_top2_mean"]])
    )
    m2 = (
        0.35 * _z(pool_mat[:, idx["dp_forward_mean"]])
        + 0.15 * _z(pool_mat[:, idx["order_margin"]])
        + 0.30 * _z(pool_mat[:, idx["sinkhorn_ot_score"]])
    )
    m3 = (
        0.20 * pool_mat[:, idx["vpg_match_z"]]
        + 0.25 * pool_mat[:, idx["vpg_span_align_z"]]
        + 0.15 * _z(pool_mat[:, idx["abrr_sharpness"]])
        + 0.10 * _z(0.6 * pool_mat[:, idx["seed_consensus_mean"]] + 0.4 * pool_mat[:, idx["seed_consensus_min"]])
        + 0.20 * _z(pool_mat[:, idx["k_reciprocal_score"]])
    )
    sc = (m1 + 0.60 * m2 + 0.75 * m3).astype(np.float64)
    if narration_weight > 0.0:
        sc = _z(sc) + float(narration_weight) * _z(pool_mat[:, idx["offline_narration_bm25"]])
    return sc
