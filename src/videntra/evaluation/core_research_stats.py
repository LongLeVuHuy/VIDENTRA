"""Shared statistical verification and receipt helpers for VIDENTRA Core Research.

Zero-leakage, CPU-only, deterministic utilities shared across Wave 2/3 tracks:
- `paired_cluster_bootstrap`: paired cluster bootstrap (default 10,000 resamples, seed=20261213)
- `exact_mcnemar_pvalue`: two-sided exact binomial McNemar p-value for paired binary outcomes
- `holm_bonferroni_adjust`: step-down Holm-Bonferroni multiplicity correction (e.g. M=6 family)
- `build_experiment_receipt`: standardized provenance receipt with git HEAD, diff SHA-256, and telemetry
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_SEED = 20261213
DEFAULT_N_RESAMPLES = 10_000
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _to_1d_float(values: Sequence[float | int | bool], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def paired_cluster_bootstrap(
    base_hits: Sequence[float | int | bool],
    cand_hits: Sequence[float | int | bool],
    group_ids: Sequence[str | int],
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute paired cluster bootstrap CI95 (percentage points) of `(cand - base)`.

    Args:
        base_hits: Baseline per-query outcomes (typically binary 0/1 or rates in [0, 1]).
        cand_hits: Candidate per-query outcomes aligned 1:1 with `base_hits`.
        group_ids: Cluster identifier per query (e.g., `source_group_id` or `vid_name`).
        n_resamples: Number of bootstrap resamples (default `10_000`).
        seed: Deterministic RNG seed (default `20261213`).

    Returns:
        Dictionary with `delta_pp`, `ci95_low`, `ci95_high` (all in percentage points),
        `wins`, `losses`, `ties`, `n_queries`, `n_groups`, `delta` (raw scale),
        and `significant_gt_zero` (`ci95_low > 0.0`).
    """
    base_arr = _to_1d_float(base_hits, "base_hits")
    cand_arr = _to_1d_float(cand_hits, "cand_hits")
    n = int(base_arr.size)
    if cand_arr.size != n or len(group_ids) != n:
        raise ValueError(
            f"base_hits ({n}), cand_hits ({cand_arr.size}), and group_ids ({len(group_ids)}) must have equal length"
        )
    if int(n_resamples) <= 0:
        raise ValueError("n_resamples must be positive")

    diffs = cand_arr - base_arr
    wins = int(np.sum(diffs > 1e-12))
    losses = int(np.sum(diffs < -1e-12))
    ties = int(n - wins - losses)
    delta_obs = float(np.mean(diffs))

    grp_sums: dict[str, float] = defaultdict(float)
    grp_cnts: dict[str, int] = defaultdict(int)
    for i, gid in enumerate(group_ids):
        gs = str(gid)
        grp_sums[gs] += float(diffs[i])
        grp_cnts[gs] += 1
    groups = sorted(grp_cnts.keys())
    g_sum_arr = np.asarray([grp_sums[g] for g in groups], dtype=np.float64)
    g_cnt_arr = np.asarray([grp_cnts[g] for g in groups], dtype=np.float64)
    n_groups = len(groups)

    rng = np.random.default_rng(int(seed))
    boot_deltas = np.empty(int(n_resamples), dtype=np.float64)
    # Chunked vectorized sampling keeps RAM tiny even for large N_groups
    chunk = 1000
    for start in range(0, int(n_resamples), chunk):
        stop = min(int(n_resamples), start + chunk)
        idx = rng.integers(0, n_groups, size=(stop - start, n_groups))
        boot_deltas[start:stop] = g_sum_arr[idx].sum(axis=1) / np.maximum(1.0, g_cnt_arr[idx].sum(axis=1))

    ci_low_raw, ci_high_raw = np.percentile(boot_deltas, [2.5, 97.5])
    delta_pp = 100.0 * delta_obs
    ci95_low_pp = 100.0 * float(ci_low_raw)
    ci95_high_pp = 100.0 * float(ci_high_raw)

    return {
        "n_queries": n,
        "n_groups": n_groups,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "delta": round(delta_obs, 6),
        "delta_pp": round(delta_pp, 4),
        "ci95_low": round(ci95_low_pp, 4),
        "ci95_high": round(ci95_high_pp, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "net": wins - losses,
        "significant_gt_zero": bool(ci95_low_pp > 0.0),
    }


def exact_mcnemar_pvalue(
    base_hits: Sequence[float | int | bool],
    cand_hits: Sequence[float | int | bool],
) -> float:
    """Return two-sided exact binomial McNemar p-value for paired binary outcomes."""
    base_arr = _to_1d_float(base_hits, "base_hits")
    cand_arr = _to_1d_float(cand_hits, "cand_hits")
    if base_arr.size != cand_arr.size:
        raise ValueError(f"base_hits ({base_arr.size}) and cand_hits ({cand_arr.size}) must have equal length")

    for arr, name in ((base_arr, "base_hits"), (cand_arr, "cand_hits")):
        if not np.all((arr == 0.0) | (arr == 1.0)):
            raise ValueError(f"{name} must be binary (0/1 or bool) for exact McNemar test")

    wins = int(np.sum((cand_arr == 1.0) & (base_arr == 0.0)))
    losses = int(np.sum((cand_arr == 0.0) & (base_arr == 1.0)))
    n_disc = wins + losses
    if n_disc == 0:
        return 1.0

    try:
        from scipy.stats import binomtest

        return float(binomtest(wins, n_disc, p=0.5, alternative="two-sided").pvalue)
    except Exception:
        # Exact binomial tail fallback without SciPy
        k_min = min(wins, losses)
        tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5 ** n_disc)
        return float(min(1.0, 2.0 * tail))


def holm_bonferroni_adjust(
    pvalues_by_id: Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Apply step-down Holm-Bonferroni multiplicity correction across a family of hypotheses.

    Returns a dictionary keyed by hypothesis ID containing `raw_p`, `adjusted_p`,
    `rank` (1-indexed smallest to largest), `reject`, and `alpha`.
    """
    if not pvalues_by_id:
        raise ValueError("pvalues_by_id must not be empty")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    items: list[tuple[str, float]] = []
    for hid, pv in pvalues_by_id.items():
        pf = float(pv)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            raise ValueError(f"p-value for '{hid}' must be in [0, 1], got {pv}")
        items.append((str(hid), pf))

    items.sort(key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    results: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True
    for idx, (hid, raw_p) in enumerate(items):
        rank = idx + 1
        mult = m - idx
        adj_p = min(1.0, max(running_max, raw_p * mult))
        running_max = adj_p
        thresh = float(alpha) / float(mult)
        if still_rejecting and raw_p <= thresh:
            rej = True
        else:
            still_rejecting = False
            rej = False
        results[hid] = {
            "raw_p": float(raw_p),
            "adjusted_p": float(adj_p),
            "rank": rank,
            "reject": bool(rej),
            "alpha": float(alpha),
            "family_size": m,
        }
    return results


def _git_info() -> tuple[str, str]:
    def _run(args: list[str]) -> bytes:
        try:
            return subprocess.check_output(args, cwd=_REPO_ROOT, stderr=subprocess.DEVNULL)
        except Exception:
            return b""

    head = _run(["git", "rev-parse", "HEAD"]).decode("utf-8", errors="replace").strip() or "unknown"
    diff_bytes = _run(["git", "diff", "HEAD"])
    diff_sha = hashlib.sha256(diff_bytes).hexdigest()
    return head, diff_sha


def build_experiment_receipt(
    *,
    experiment_id: str,
    hypothesis_id: str,
    split: str,
    n_queries: int,
    seed: int = DEFAULT_SEED,
    metrics: Mapping[str, Any],
    stats: Mapping[str, Any] | None = None,
    compute_telemetry: Mapping[str, Any] | None = None,
    artifact_paths: Mapping[str, str] | None = None,
    zero_leakage_note: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standardized, reproducible experiment receipt dictionary."""
    git_head, git_diff_sha256 = _git_info()
    receipt: dict[str, Any] = {
        "experiment_id": str(experiment_id),
        "hypothesis_id": str(hypothesis_id),
        "git_head": git_head,
        "git_diff_sha256": git_diff_sha256,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "split": str(split),
        "n_queries": int(n_queries),
        "seed": int(seed),
        "metrics": dict(metrics),
        "stats": dict(stats) if stats is not None else {},
        "compute_telemetry": dict(compute_telemetry) if compute_telemetry is not None else {},
        "artifact_paths": dict(artifact_paths) if artifact_paths is not None else {},
        "zero_leakage_note": (
            zero_leakage_note
            if zero_leakage_note is not None
            else "Permitted split only; Valid-Confirm, Test, fresh_test, tvr_val, val_2 untouched."
        ),
    }
    if extra:
        receipt["extra"] = dict(extra)
    return receipt


__all__ = [
    "DEFAULT_N_RESAMPLES",
    "DEFAULT_SEED",
    "build_experiment_receipt",
    "exact_mcnemar_pvalue",
    "holm_bonferroni_adjust",
    "paired_cluster_bootstrap",
]
