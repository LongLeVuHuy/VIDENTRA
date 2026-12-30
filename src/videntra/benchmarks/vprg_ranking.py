"""Shared VPRG ranking, normalization, and hubness-calibrated evaluation helpers."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_VPRG_MANIFEST_PATH = Path("work/external_benchmarks/vprg_dev/dev_4885_manifest.json")
DEFAULT_VPRG_BASELINES_DIR = Path("work/external_benchmarks/vprg_dev/baselines")
DEFAULT_TUNE_FEAT_DIR = Path("work/activitynet_videocomp_20261124/features/tune")
DEFAULT_QUERY_BANK_PATH = Path("work/activitynet_videocomp_20261124/query_bank_train_clean.npz")


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D/ND float array with safe epsilon floor."""
    arr = np.asarray(mat, dtype=np.float32)
    return arr / np.maximum(1e-8, np.linalg.norm(arr, axis=-1, keepdims=True))


def row_zscore(s: np.ndarray) -> np.ndarray:
    """Standardize array to zero mean and unit variance with safe std floor."""
    mu = float(np.mean(s))
    sd = max(1e-6, float(np.std(s)))
    return (s - mu) / sd


def rank_single_query(scores: np.ndarray, gallery_ids: Sequence[str]) -> list[str]:
    """Return gallery IDs sorted descending by score with deterministic mergesort ties."""
    order = np.argsort(-scores, kind="mergesort")
    return [str(gallery_ids[int(i)]) for i in order]


def precompute_per_backbone_vprg_stats(
    blinded_queries: Sequence[Mapping[str, Any]],
    frames_by_bb: Mapping[str, np.ndarray],
    hub_stats: Mapping[str, Any],
    text_embs: Mapping[str, Mapping[str, np.ndarray]],
    backbones: Sequence[str],
    *,
    sent_chunk: int = 256,
    windows: Sequence[int] = (1, 3, 7),
) -> dict[str, Any]:
    """Compute exact per-sentence stats via chunked BLAS (equivalent to single-query)."""
    all_sents: list[str] = []
    sent_to_idx: dict[str, int] = {}
    q_sent_idxs: list[list[int]] = []
    for q in blinded_queries:
        idxs = []
        for s in q["sentences"]:
            st = str(s).strip()
            if st not in sent_to_idx:
                sent_to_idx[st] = len(all_sents)
                all_sents.append(st)
            idxs.append(sent_to_idx[st])
        q_sent_idxs.append(idxs)

    n_sents = len(all_sents)
    n_g, m_f, _ = frames_by_bb[backbones[0]].shape
    k_top = min(6, m_f)

    bb_data: dict[str, dict[str, np.ndarray]] = {}
    for b in backbones:
        tb0 = perf_counter()
        f_flat = frames_by_bb[b].reshape(n_g * m_f, -1)
        t_mat = np.stack([text_embs[b][s] for s in all_sents], axis=0).astype(np.float32)
        mu_f = hub_stats[b].mu[:, :, None]
        sd_f = np.maximum(1e-6, hub_stats[b].sigma[:, :, None])

        raw_max = np.empty((n_g, n_sents), dtype=np.float32)
        raw_top = np.empty((n_g, n_sents), dtype=np.float32)
        raw_msli = np.empty((n_g, n_sents), dtype=np.float32)
        cal_max = np.empty((n_g, n_sents), dtype=np.float32)
        cal_top = np.empty((n_g, n_sents), dtype=np.float32)
        cal_msli = np.empty((n_g, n_sents), dtype=np.float32)

        for s_st in range(0, n_sents, sent_chunk):
            s_en = min(n_sents, s_st + sent_chunk)
            c_sz = s_en - s_st
            raw_blk = (f_flat @ t_mat[s_st:s_en].T).reshape(n_g, m_f, c_sz)

            raw_max[:, s_st:s_en] = raw_blk.max(axis=1)
            rp = np.partition(raw_blk, m_f - k_top, axis=1)[:, m_f - k_top :, :]
            raw_top[:, s_st:s_en] = rp.mean(axis=1)

            pref_r = np.concatenate([np.zeros((n_g, 1, c_sz), dtype=np.float32), np.cumsum(raw_blk, axis=1)], axis=1)
            best_r = np.full((n_g, c_sz), -np.inf, dtype=np.float32)
            for w_raw in windows:
                w = max(1, min(m_f, int(w_raw)))
                wm = (pref_r[:, w:, :] - pref_r[:, : m_f - w + 1, :]) / float(w)
                best_r = np.maximum(best_r, wm.max(axis=1))
            raw_msli[:, s_st:s_en] = best_r

            cal_blk = (raw_blk - mu_f) / sd_f
            cal_max[:, s_st:s_en] = cal_blk.max(axis=1)
            cp = np.partition(cal_blk, m_f - k_top, axis=1)[:, m_f - k_top :, :]
            cal_top[:, s_st:s_en] = cp.mean(axis=1)

            pref_c = np.concatenate([np.zeros((n_g, 1, c_sz), dtype=np.float32), np.cumsum(cal_blk, axis=1)], axis=1)
            best_c = np.full((n_g, c_sz), -np.inf, dtype=np.float32)
            for w_raw in windows:
                w = max(1, min(m_f, int(w_raw)))
                wm = (pref_c[:, w:, :] - pref_c[:, : m_f - w + 1, :]) / float(w)
                best_c = np.maximum(best_c, wm.max(axis=1))
            cal_msli[:, s_st:s_en] = best_c

        bb_data[b] = {
            "raw_max": raw_max,
            "raw_top": raw_top,
            "raw_msli": raw_msli,
            "cal_max": cal_max,
            "cal_top": cal_top,
            "cal_msli": cal_msli,
        }
        print(f"  [precompute] bb={b} n_sents={n_sents} in {perf_counter()-tb0:.2f}s", flush=True)

    return {
        "q_sent_idxs": q_sent_idxs,
        "all_sents": all_sents,
        "bb_data": bb_data,
    }
