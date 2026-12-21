"""H-CORE-1 (ALGO-2): HubCal-SoftDrop — Non-Graph Retrieval & Alignment.

Implements strictly single-query-invariant (zero transductive leakage):
1. Train-only frame hubness calibration (`mu_hub`, `sigma_hub` fit ONLY on `train_clean` / `train_clean_ext`).
2. Multi-scale windowed Clause-MaxSim (Video-ColBERT style over cached frame embeddings).
3. Concurrence-aware Drop-DTW (log-domain softmin, handling background outliers, CE-1 reversed
   narratives, and CE-2 simultaneous co-occurrence).
4. Shift-invariant log-softmax pool rerank fusion.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ALLOWED_HUB_SPLITS: frozenset[str] = frozenset(
    {"train_clean", "train_clean_ext", "synthetic_unit_test"}
)


@dataclass(frozen=True)
class FrameHubnessStats:
    """Offline frame-wise hubness statistics computed strictly from a training query bank."""

    mu: np.ndarray        # (N_v, M) float32
    sigma: np.ndarray     # (N_v, M) float32 (> 0)
    n_queries: int
    seed: int
    split_name: str
    backbone: str = ""
    eps: float = 1e-6
    query_bank_sha256: str = ""


@dataclass(frozen=True)
class DropDTWResult:
    """Result of concurrence-aware Drop-DTW alignment for one `(K, M)` similarity matrix."""

    total_cost: float
    normalized_score: float
    drop_rate: float
    used_mode: str


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    norms = np.maximum(eps, np.linalg.norm(arr, axis=-1, keepdims=True))
    return arr / norms


def fit_frame_hubness_stats(
    frame_embs: np.ndarray,
    query_bank_embs: np.ndarray,
    *,
    split_name: str,
    backbone: str = "",
    max_queries: int = 2000,
    seed: int = 20261213,
    eps: float = 1e-6,
    video_chunk_size: int = 256,
) -> FrameHubnessStats:
    """Fit per-video, per-frame `(mu, sigma)` strictly on an allowed training query bank.

    Raises `ValueError` if `split_name` is not in `ALLOWED_HUB_SPLITS` to prevent any
    eval/transductive leakage.
    """
    norm_split = str(split_name or "").strip().lower()
    if norm_split not in ALLOWED_HUB_SPLITS:
        raise ValueError(
            f"Zero-leakage violation: hubness stats split_name={split_name!r} is forbidden; "
            f"allowed={sorted(ALLOWED_HUB_SPLITS)}"
        )

    frames = np.asarray(frame_embs, dtype=np.float32)
    if frames.ndim != 3:
        raise ValueError(f"Expected 3D frame_embs (N_v, M, D), got shape {frames.shape}")
    qbank = np.asarray(query_bank_embs, dtype=np.float32)
    if qbank.ndim != 2 or qbank.shape[1] != frames.shape[2]:
        raise ValueError(
            f"query_bank_embs shape {qbank.shape} incompatible with frame_embs shape {frames.shape}"
        )
    if qbank.shape[0] < 2:
        raise ValueError("query_bank_embs must contain at least 2 queries")

    n_v, m_f, dim = frames.shape
    if max_queries > 0 and qbank.shape[0] > max_queries:
        rng = np.random.default_rng(int(seed))
        pick = np.sort(rng.choice(qbank.shape[0], size=int(max_queries), replace=False))
        q_sub = qbank[pick]
    else:
        q_sub = qbank

    q_sub = _l2_normalize(q_sub)
    qb_sha = hashlib.sha256(np.ascontiguousarray(q_sub, dtype=np.float32).tobytes()).hexdigest()
    n_q = int(q_sub.shape[0])

    # Precompute bank mean & covariance moments for exact fast per-frame mean/std:
    #   E_q[q^T v] = v^T mu_q
    #   E_q[(q^T v)^2] = v^T (Q^T Q / N_q) v
    # For high D with N_q <= 2000, chunked GEMM over videos uses O(chunk * M * N_q) RAM.
    mu_out = np.empty((n_v, m_f), dtype=np.float32)
    sd_out = np.empty((n_v, m_f), dtype=np.float32)
    q_t = np.ascontiguousarray(q_sub.T, dtype=np.float32)  # (D, N_q)
    chk = max(1, int(video_chunk_size))

    for st in range(0, n_v, chk):
        en = min(n_v, st + chk)
        f_chk = _l2_normalize(frames[st:en]).reshape((en - st) * m_f, dim)
        sims = f_chk @ q_t  # (chk*M, N_q)
        mu = sims.mean(axis=1, dtype=np.float64)
        var = np.maximum(0.0, sims.var(axis=1, dtype=np.float64))
        mu_out[st:en] = mu.reshape(en - st, m_f).astype(np.float32)
        sd_out[st:en] = np.maximum(float(eps), np.sqrt(var)).reshape(en - st, m_f).astype(np.float32)

    return FrameHubnessStats(
        mu=mu_out,
        sigma=sd_out,
        n_queries=n_q,
        seed=int(seed),
        split_name=norm_split,
        backbone=str(backbone),
        eps=float(eps),
        query_bank_sha256=qb_sha,
    )


def blend_raw_and_hubcal_scores(
    raw_scores: np.ndarray,
    cal_scores: np.ndarray,
    *,
    alpha: float = 0.5,
    eps: float = 1e-6,
) -> np.ndarray:
    """Single-query z-score blend of raw and train-only hubness-calibrated gallery scores (`D1-1b`)."""
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"hubcal alpha must be in [0.0, 1.0], got {alpha!r}")
    r = np.asarray(raw_scores, dtype=np.float64)
    c = np.asarray(cal_scores, dtype=np.float64)
    if r.shape != c.shape:
        raise ValueError(f"raw_scores shape {r.shape} != cal_scores shape {c.shape}")
    r_mu = np.mean(r, axis=-1, keepdims=True)
    r_sd = np.maximum(float(eps), np.std(r, axis=-1, keepdims=True))
    c_mu = np.mean(c, axis=-1, keepdims=True)
    c_sd = np.maximum(float(eps), np.std(c, axis=-1, keepdims=True))
    return (1.0 - a) * ((r - r_mu) / r_sd) + a * ((c - c_mu) / c_sd)


def load_per_backbone_hubness_stats(
    path: Path | str,
) -> dict[str, FrameHubnessStats]:
    """Load saved per-backbone train-only `FrameHubnessStats` from an `.npz` file.

    Strictly rejects any `split_name` outside `ALLOWED_HUB_SPLITS` (zero transductive leakage).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Hubness stats file not found: {p}")
    with np.load(str(p), allow_pickle=False) as z:
        split_name = str(np.asarray(z["split_name"]).item()).strip().lower() if "split_name" in z.files else ""
        if split_name not in ALLOWED_HUB_SPLITS:
            raise ValueError(
                f"Zero-leakage violation: loaded hubness stats split_name={split_name!r} is forbidden; "
                f"allowed={sorted(ALLOWED_HUB_SPLITS)}"
            )
        n_q = int(np.asarray(z["n_queries"]).item()) if "n_queries" in z.files else 0
        seed = int(np.asarray(z["seed"]).item()) if "seed" in z.files else 0
        eps = float(np.asarray(z["eps"]).item()) if "eps" in z.files else 1e-6
        qb_sha = str(np.asarray(z["query_bank_sha256"]).item()) if "query_bank_sha256" in z.files else ""

        out: dict[str, FrameHubnessStats] = {}
        for k in z.files:
            if k.endswith("_mu"):
                bb = k[:-3]
                sig_k = f"{bb}_sigma"
                if sig_k in z.files:
                    mu = np.asarray(z[k], dtype=np.float32)
                    sd = np.maximum(eps, np.asarray(z[sig_k], dtype=np.float32))
                    out[bb] = FrameHubnessStats(
                        mu=mu,
                        sigma=sd,
                        n_queries=n_q,
                        seed=seed,
                        split_name=split_name,
                        backbone=bb,
                        eps=eps,
                        query_bank_sha256=qb_sha,
                    )
        if not out and "mu" in z.files and "sigma" in z.files:
            bb = str(np.asarray(z["backbone"]).item()) if "backbone" in z.files else "default"
            mu = np.asarray(z["mu"], dtype=np.float32)
            sd = np.maximum(eps, np.asarray(z["sigma"], dtype=np.float32))
            out[bb] = FrameHubnessStats(
                mu=mu,
                sigma=sd,
                n_queries=n_q,
                seed=seed,
                split_name=split_name,
                backbone=bb,
                eps=eps,
                query_bank_sha256=qb_sha,
            )
    return out


def apply_frame_hubness_calibration(
    raw_sim: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Apply elementwise train-only frame z-score calibration (100% single-query invariant).

    Supports:
    - `raw_sim` shape `(K, M)` with `mu, sigma` shape `(M,)`
    - `raw_sim` shape `(N_v, K, M)` with `mu, sigma` shape `(N_v, M)`
    """
    s = np.asarray(raw_sim, dtype=np.float32)
    mu_a = np.asarray(mu, dtype=np.float32)
    sd_a = np.maximum(float(eps), np.asarray(sigma, dtype=np.float32))
    if s.ndim == 2 and mu_a.ndim == 1:
        return (s - mu_a[None, :]) / sd_a[None, :]
    if s.ndim == 3 and mu_a.ndim == 2:
        return (s - mu_a[:, None, :]) / sd_a[:, None, :]
    return (s - mu_a) / sd_a


def compute_multiscale_clause_maxsim(
    sim_km: np.ndarray,
    *,
    windows: Sequence[int] = (1, 3, 7),
    clause_weights: Sequence[float] | None = None,
) -> tuple[float, np.ndarray]:
    """Compute order-free multi-scale windowed Clause-MaxSim on `(K, M)` similarity matrix.

    Preserves 1-frame flash events (CE-4) via `w=1` while rewarding sustained actions via wider windows.
    """
    sim = np.asarray(sim_km, dtype=np.float64)
    if sim.ndim == 1:
        sim = sim.reshape(1, -1)
    k_ev, m_f = sim.shape
    if k_ev == 0 or m_f == 0:
        return 0.0, np.zeros((k_ev,), dtype=np.float64)

    pref = np.concatenate([np.zeros((k_ev, 1), dtype=np.float64), np.cumsum(sim, axis=1)], axis=1)
    best_per_clause = np.full((k_ev,), -np.inf, dtype=np.float64)
    for w_raw in windows:
        w = max(1, min(m_f, int(w_raw)))
        win_means = (pref[:, w:] - pref[:, : m_f - w + 1]) / float(w)
        best_per_clause = np.maximum(best_per_clause, np.max(win_means, axis=1))

    if clause_weights is not None:
        cw = np.asarray(clause_weights, dtype=np.float64).reshape(-1)
        if cw.shape[0] != k_ev:
            raise ValueError(f"clause_weights len {cw.shape[0]} != K {k_ev}")
        cw_sum = max(1e-8, float(np.sum(np.maximum(0.0, cw))))
        score = float(np.sum(np.maximum(0.0, cw) * best_per_clause) / cw_sum)
    else:
        score = float(np.mean(best_per_clause))
    return score, best_per_clause


def score_gallery_multiscale_maxsim(
    sim_nkm: np.ndarray,
    *,
    windows: Sequence[int] = (1, 3, 7),
) -> np.ndarray:
    """Vectorized multi-scale Clause-MaxSim over `(N_v, K, M)` returning `(N_v,)`."""
    sim = np.asarray(sim_nkm, dtype=np.float32)
    if sim.ndim != 3:
        raise ValueError(f"Expected 3D (N_v, K, M), got {sim.shape}")
    n_v, k_ev, m_f = sim.shape
    if n_v == 0 or k_ev == 0 or m_f == 0:
        return np.zeros((n_v,), dtype=np.float32)

    pref = np.concatenate(
        [np.zeros((n_v, k_ev, 1), dtype=np.float32), np.cumsum(sim, axis=2)],
        axis=2,
    )
    best = np.full((n_v, k_ev), -np.inf, dtype=np.float32)
    for w_raw in windows:
        w = max(1, min(m_f, int(w_raw)))
        win_means = (pref[:, :, w:] - pref[:, :, : m_f - w + 1]) / float(w)
        best = np.maximum(best, np.max(win_means, axis=2))
    return np.mean(best, axis=1).astype(np.float64)


def _softmin2(a: float, b: float, gamma: float) -> float:
    m = a if a < b else b
    if m >= 1e17:
        return 1e18
    return m - gamma * math.log(
        math.exp(-max(0.0, (a - m) / gamma)) + math.exp(-max(0.0, (b - m) / gamma))
    )


def _softmin_list(vals: Sequence[float], gamma: float) -> float:
    m = min(vals)
    if m >= 1e17:
        return 1e18
    s = 0.0
    for v in vals:
        if v < 1e17:
            d = (v - m) / gamma
            if d < 50.0:
                s += math.exp(-d)
    return m - gamma * math.log(max(1e-300, s))


def _drop_dtw_core(
    sim_km: np.ndarray,
    drop_costs_m: np.ndarray,
    c_conc: Sequence[float],
    *,
    gamma: float = 0.10,
) -> tuple[float, float]:
    """Run concurrence-aware forward Drop-DTW in log domain.

    Returns `(total_cost, estimated_drop_rate)`.
    """
    k_ev, m_f = sim_km.shape
    cost = -sim_km
    g = max(1e-4, float(gamma))
    big = 1e18

    d_match = np.full((k_ev, m_f), big, dtype=np.float64)
    d_drop = np.full((k_ev, m_f), big, dtype=np.float64)

    # Track hard-argmin drop count on exact DP proxy for diagnostic drop_rate
    hard_match = np.full((k_ev, m_f), big, dtype=np.float64)
    hard_drop = np.full((k_ev, m_f), big, dtype=np.float64)
    drop_cnt_m = np.zeros((k_ev, m_f), dtype=np.int32)
    drop_cnt_d = np.zeros((k_ev, m_f), dtype=np.int32)

    prefix_drop = np.cumsum(drop_costs_m)

    # First clause (k = 0)
    d_match[0, 0] = float(cost[0, 0])
    hard_match[0, 0] = float(cost[0, 0])
    for m in range(1, m_f):
        prev_drop_all = float(prefix_drop[m - 1])
        d_match[0, m] = float(cost[0, m]) + _softmin2(prev_drop_all, float(d_match[0, m - 1]), g)
        d_drop[0, m] = float(drop_costs_m[m]) + _softmin2(float(d_match[0, m - 1]), float(d_drop[0, m - 1]), g)

        # Hard proxy for drop_rate (tie-break toward dropping background frames)
        if prev_drop_all <= hard_match[0, m - 1]:
            hard_match[0, m] = float(cost[0, m]) + prev_drop_all
            drop_cnt_m[0, m] = m
        else:
            hard_match[0, m] = float(cost[0, m]) + float(hard_match[0, m - 1])
            drop_cnt_m[0, m] = drop_cnt_m[0, m - 1]
        if hard_drop[0, m - 1] <= hard_match[0, m - 1]:
            hard_drop[0, m] = float(drop_costs_m[m]) + float(hard_drop[0, m - 1])
            drop_cnt_d[0, m] = drop_cnt_d[0, m - 1] + 1
        else:
            hard_drop[0, m] = float(drop_costs_m[m]) + float(hard_match[0, m - 1])
            drop_cnt_d[0, m] = drop_cnt_m[0, m - 1] + 1

    # Subsequent clauses (k >= 1)
    for k in range(1, k_ev):
        cc = float(c_conc[k])
        # m = 0: only reachable via simultaneous co-occurrence transition from (k-1, 0)
        if cc < 1e8:
            d_match[k, 0] = float(cost[k, 0]) + float(d_match[k - 1, 0]) + cc
            hard_match[k, 0] = float(cost[k, 0]) + float(hard_match[k - 1, 0]) + cc
            drop_cnt_m[k, 0] = drop_cnt_m[k - 1, 0]

        for m in range(1, m_f):
            cands = (
                float(d_match[k - 1, m - 1]),
                float(d_drop[k - 1, m - 1]),
                float(d_match[k, m - 1]),
                (float(d_match[k - 1, m]) + cc) if cc < 1e8 else big,
            )
            d_match[k, m] = float(cost[k, m]) + _softmin_list(cands, g)
            d_drop[k, m] = float(drop_costs_m[m]) + _softmin2(float(d_match[k, m - 1]), float(d_drop[k, m - 1]), g)

            h_cands = (
                (float(hard_match[k - 1, m - 1]), int(drop_cnt_m[k - 1, m - 1])),
                (float(hard_drop[k - 1, m - 1]), int(drop_cnt_d[k - 1, m - 1])),
                (float(hard_match[k, m - 1]), int(drop_cnt_m[k, m - 1])),
                (
                    (float(hard_match[k - 1, m]) + cc) if cc < 1e8 else big,
                    int(drop_cnt_m[k - 1, m]),
                ),
            )
            best_h, best_dc = min(h_cands, key=lambda pair: pair[0])
            hard_match[k, m] = float(cost[k, m]) + best_h
            drop_cnt_m[k, m] = best_dc

            if hard_drop[k, m - 1] <= hard_match[k, m - 1]:
                hard_drop[k, m] = float(drop_costs_m[m]) + float(hard_drop[k, m - 1])
                drop_cnt_d[k, m] = drop_cnt_d[k, m - 1] + 1
            else:
                hard_drop[k, m] = float(drop_costs_m[m]) + float(hard_match[k, m - 1])
                drop_cnt_d[k, m] = drop_cnt_m[k, m - 1] + 1

    total = _softmin2(float(d_match[k_ev - 1, m_f - 1]), float(d_drop[k_ev - 1, m_f - 1]), g)
    if hard_drop[k_ev - 1, m_f - 1] <= hard_match[k_ev - 1, m_f - 1]:
        dc_final = int(drop_cnt_d[k_ev - 1, m_f - 1])
    else:
        dc_final = int(drop_cnt_m[k_ev - 1, m_f - 1])
    drop_rate = float(np.clip(dc_final / float(max(1, m_f)), 0.0, 1.0))
    return float(total), drop_rate


def concurrence_drop_dtw(
    sim_km: np.ndarray,
    *,
    relations_to_prev: Sequence[str] | None = None,
    gamma: float = 0.10,
    drop_cost: float | np.ndarray | None = None,
    drop_quantile: float = 0.50,
    c_conc_default: float = 0.30,
    c_conc_simultaneous: float = 0.0,
    c_conc_explicit_before: float = 1e9,
) -> DropDTWResult:
    """Concurrence-aware Drop-DTW handling outliers, CE-1 ('after'), and CE-2 ('simultaneous')."""
    sim = np.asarray(sim_km, dtype=np.float64)
    if sim.ndim == 1:
        sim = sim.reshape(1, -1)
    k_ev, m_f = sim.shape
    if k_ev == 0 or m_f == 0:
        return DropDTWResult(total_cost=0.0, normalized_score=0.0, drop_rate=0.0, used_mode="empty")

    if k_ev == 1:
        best = float(np.max(sim[0]))
        return DropDTWResult(
            total_cost=-best,
            normalized_score=best,
            drop_rate=float((m_f - 1) / max(1, m_f)),
            used_mode="single_clause",
        )

    score_offset = 0.0
    if drop_cost is None:
        # Center similarities around the video background quantile so dropped outliers incur ~0 cost
        # instead of accumulating a duration-dependent penalty proportional to M.
        ref = float(np.quantile(sim, float(np.clip(drop_quantile, 0.0, 1.0))))
        sim_eff = sim - ref
        d_arr = np.zeros((m_f,), dtype=np.float64)
        score_offset = ref
    elif np.ndim(drop_cost) == 0:
        sim_eff = sim
        d_arr = np.full((m_f,), float(drop_cost), dtype=np.float64)
    else:
        sim_eff = sim
        d_arr = np.asarray(drop_cost, dtype=np.float64).reshape(-1)
        if d_arr.shape[0] != m_f:
            raise ValueError(f"drop_cost len {d_arr.shape[0]} != M {m_f}")

    if relations_to_prev is None:
        rels = ["start"] + ["unknown"] * (k_ev - 1)
    else:
        rels = [
            "start" if i == 0 else str(relations_to_prev[i] if i < len(relations_to_prev) else "unknown").strip().lower()
            for i in range(k_ev)
        ]

    non_start = [r for r in rels[1:] if r not in ("simultaneous", "unknown")]
    has_after = any(r == "after" for r in non_start)
    has_before = any(r == "before" for r in non_start)

    def _build_conc(r_list: Sequence[str]) -> list[float]:
        out = [0.0]
        for r in r_list[1:]:
            if r == "simultaneous":
                out.append(float(c_conc_simultaneous))
            elif r in ("before", "after"):
                out.append(float(c_conc_explicit_before))
            else:
                out.append(float(c_conc_default))
        return out

    if has_after and not has_before:
        # Reverse narrative ("A after B"): run in reverse chronological order
        sim_rev = sim_eff[::-1].copy()
        conc_rev = _build_conc(["start"] + list(reversed(rels[1:])))
        total, dr = _drop_dtw_core(sim_rev, d_arr, conc_rev, gamma=gamma)
        return DropDTWResult(
            total_cost=total,
            normalized_score=float(-total / float(k_ev) + score_offset),
            drop_rate=dr,
            used_mode="reverse_after",
        )

    if has_after and has_before:
        # Mixed narrative DAG: fall back cleanly to order-free per-clause max (CE-1 safe)
        ms_sc, _ = compute_multiscale_clause_maxsim(sim, windows=(1,))
        return DropDTWResult(
            total_cost=float(-ms_sc * k_ev),
            normalized_score=float(ms_sc),
            drop_rate=float(max(0.0, (m_f - k_ev) / max(1, m_f))),
            used_mode="order_free_mixed_dag",
        )

    conc = _build_conc(rels)
    total, dr = _drop_dtw_core(sim_eff, d_arr, conc, gamma=gamma)
    return DropDTWResult(
        total_cost=total,
        normalized_score=float(-total / float(k_ev) + score_offset),
        drop_rate=dr,
        used_mode="forward_concurrence",
    )


def log_softmax_pool_fusion(
    scores_by_channel: Mapping[str, np.ndarray],
    *,
    weights: Mapping[str, float],
    tau: float = 1.0,
) -> np.ndarray:
    """Shift-invariant log-softmax pool fusion across channels for ONE query's candidate pool."""
    if not scores_by_channel:
        raise ValueError("scores_by_channel must be non-empty")
    t = max(1e-4, float(tau))
    acc: np.ndarray | None = None
    for name, raw in scores_by_channel.items():
        w = float(weights.get(name, 0.0))
        if w == 0.0:
            continue
        arr = np.asarray(raw, dtype=np.float64)
        scaled = arr / t
        scaled = scaled - float(np.max(scaled))
        log_sm = scaled - math.log(max(1e-300, float(np.sum(np.exp(np.clip(scaled, -60.0, 0.0))))))
        acc = (w * log_sm) if acc is None else (acc + w * log_sm)
    if acc is None:
        first = next(iter(scores_by_channel.values()))
        return np.zeros_like(np.asarray(first, dtype=np.float64))
    return acc


def score_single_query_hubcal(
    clause_embs: np.ndarray,
    gallery_frame_embs: np.ndarray,
    *,
    hub_stats: FrameHubnessStats | None = None,
    relations_to_prev: Sequence[str] | None = None,
    windows: Sequence[int] = (1, 3, 7),
    alpha_ord: float = 0.25,
    drop_dtw_top_n: int | None = None,
    gamma: float = 0.10,
) -> dict[str, np.ndarray]:
    """Score ONE query against a gallery with strict single-query invariance (0 cross-query leakage)."""
    q = _l2_normalize(np.asarray(clause_embs, dtype=np.float32))
    if q.ndim == 1:
        q = q.reshape(1, -1)
    g = _l2_normalize(np.asarray(gallery_frame_embs, dtype=np.float32))
    n_v = g.shape[0]

    raw_sim = np.einsum("kd,nmd->nkm", q, g, optimize=True).astype(np.float32)
    if hub_stats is not None:
        sim = apply_frame_hubness_calibration(raw_sim, hub_stats.mu, hub_stats.sigma, eps=hub_stats.eps)
    else:
        sim = raw_sim

    ms_li = score_gallery_multiscale_maxsim(sim, windows=windows)
    drop_scores = ms_li.copy()
    if alpha_ord > 0.0:
        if drop_dtw_top_n is not None and 0 < drop_dtw_top_n < n_v:
            top_idxs = np.argpartition(-ms_li, drop_dtw_top_n)[:drop_dtw_top_n]
        else:
            top_idxs = np.arange(n_v)
        for ni in top_idxs:
            res = concurrence_drop_dtw(sim[int(ni)], relations_to_prev=relations_to_prev, gamma=gamma)
            drop_scores[int(ni)] = res.normalized_score

    combined = (1.0 - float(alpha_ord)) * ms_li + float(alpha_ord) * drop_scores
    return {
        "ms_li": ms_li.astype(np.float64),
        "drop_dtw": drop_scores.astype(np.float64),
        "combined": combined.astype(np.float64),
    }
