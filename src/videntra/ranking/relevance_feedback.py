"""MMR diversity reranking and zero-latency Rocchio/Bayesian relevance feedback (VBS-style)."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from videntra.ranking.vedje_reranker import l2_normalize_np


def apply_mmr_rerank(
    ranked_ids: Sequence[str],
    rel_scores: Mapping[str, float],
    video_embs: Mapping[str, np.ndarray],
    *,
    diversity_lambda: float = 0.85,
    top_k: int = 20,
) -> list[str]:
    """Maximal Marginal Relevance reranking to surface diverse top candidates without hiding Top-1."""
    cands = [str(v) for v in dict.fromkeys(ranked_ids)]
    if len(cands) <= 2:
        return cands[: max(1, int(top_k))]

    lam = float(np.clip(diversity_lambda, 0.0, 1.0))
    if lam >= 0.999:
        return cands[: max(1, int(top_k))]

    rel_arr = np.array([float(rel_scores.get(v, 0.0)) for v in cands], dtype=np.float64)
    r_min, r_max = float(np.min(rel_arr)), float(np.max(rel_arr))
    r_span = max(1e-6, r_max - r_min)
    rel_norm = {v: (float(rel_scores.get(v, 0.0)) - r_min) / r_span for v in cands}

    emb_norm = {
        v: l2_normalize_np(np.asarray(video_embs[v], dtype=np.float32))
        for v in cands
        if v in video_embs and np.asarray(video_embs[v]).size > 0
    }

    limit = min(len(cands), max(1, int(top_k)))
    selected: list[str] = []
    remaining = list(cands)

    # Always keep the strongest relevance item at rank 1 unless rel_scores was unsorted
    best_first = max(remaining, key=lambda v: (rel_norm[v], -cands.index(v)))
    selected.append(best_first)
    remaining.remove(best_first)

    while remaining and len(selected) < limit:
        best_vid = remaining[0]
        best_mmr = -1e9
        for v in remaining:
            ev = emb_norm.get(v)
            if ev is not None:
                max_sim = max(
                    (float(np.dot(ev, emb_norm[s])) for s in selected if s in emb_norm and emb_norm[s].shape == ev.shape),
                    default=0.0,
                )
            else:
                max_sim = 0.0
            mmr = lam * rel_norm[v] - (1.0 - lam) * max(0.0, max_sim)
            if mmr > best_mmr:
                best_mmr = mmr
                best_vid = v
        selected.append(best_vid)
        remaining.remove(best_vid)

    return selected


def apply_rocchio_bayesian_feedback(
    base_scores: Mapping[str, float],
    query_vec: np.ndarray | None,
    video_embs: Mapping[str, np.ndarray],
    *,
    positive_ids: Sequence[str] = (),
    negative_ids: Sequence[str] = (),
    alpha: float = 1.0,
    beta: float = 0.65,
    gamma: float = 0.45,
    bayesian_temp: float = 0.08,
) -> list[tuple[str, float]]:
    """Zero-latency Rocchio + Bayesian posterior update over cached video embeddings (<5 ms)."""
    cands = [str(v) for v in base_scores.keys()]
    if not cands:
        return []

    pos_set = {str(v) for v in positive_ids if str(v) in video_embs}
    neg_set = {str(v) for v in negative_ids if str(v) in video_embs} - pos_set
    if not pos_set and not neg_set:
        return sorted(((v, float(base_scores[v])) for v in cands), key=lambda kv: (-kv[1], kv[0]))

    dim = None
    for v in cands:
        if v in video_embs and np.asarray(video_embs[v]).size > 0:
            dim = int(np.asarray(video_embs[v]).shape[-1])
            break
    if dim is None:
        return sorted(((v, float(base_scores[v])) for v in cands), key=lambda kv: (-kv[1], kv[0]))

    q_mod = (
        l2_normalize_np(np.asarray(query_vec, dtype=np.float32)).astype(np.float64) * float(alpha)
        if (query_vec is not None and np.asarray(query_vec).shape[-1] == dim)
        else np.zeros((dim,), dtype=np.float64)
    )
    if pos_set:
        pos_mean = np.mean(
            np.stack([l2_normalize_np(np.asarray(video_embs[v], dtype=np.float32)) for v in sorted(pos_set)], axis=0),
            axis=0,
        ).astype(np.float64)
        q_mod = q_mod + float(beta) * pos_mean
    if neg_set:
        neg_mean = np.mean(
            np.stack([l2_normalize_np(np.asarray(video_embs[v], dtype=np.float32)) for v in sorted(neg_set)], axis=0),
            axis=0,
        ).astype(np.float64)
        q_mod = q_mod - float(gamma) * neg_mean

    q_norm = max(1e-8, float(np.linalg.norm(q_mod)))
    q_dir = (q_mod / q_norm).astype(np.float32)

    base_arr = np.array([float(base_scores[v]) for v in cands], dtype=np.float64)
    b_mu, b_sd = float(np.mean(base_arr)), max(1e-5, float(np.std(base_arr)))
    temp = max(1e-3, float(bayesian_temp))

    updated: list[tuple[str, float]] = []
    for v in cands:
        sc = (float(base_scores[v]) - b_mu) / b_sd
        ev_raw = video_embs.get(v)
        if ev_raw is not None and np.asarray(ev_raw).shape[-1] == dim:
            ev = l2_normalize_np(np.asarray(ev_raw, dtype=np.float32))
            rocchio_sim = float(np.dot(ev, q_dir))
            bayes_delta = 0.0
            if pos_set:
                bayes_delta += float(
                    np.mean([np.exp(np.dot(ev, l2_normalize_np(video_embs[p])) / temp) for p in pos_set])
                )
            if neg_set:
                bayes_delta -= float(
                    np.mean([np.exp(np.dot(ev, l2_normalize_np(video_embs[n])) / temp) for n in neg_set])
                )
            bayes_term = float(np.tanh(0.05 * bayes_delta))
            final_sc = 0.35 * sc + 1.50 * rocchio_sim + 0.50 * bayes_term
        else:
            final_sc = sc
        if v in pos_set:
            final_sc += 2.0
        elif v in neg_set:
            final_sc -= 5.0
        updated.append((v, float(final_sc)))

    updated.sort(key=lambda kv: (-kv[1], kv[0]))
    return updated
