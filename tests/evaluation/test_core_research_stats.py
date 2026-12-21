"""TDD tests for src/videntra/evaluation/core_research_stats.py."""
from __future__ import annotations

import numpy as np
import pytest

from videntra.evaluation.core_research_stats import (
    build_experiment_receipt,
    exact_mcnemar_pvalue,
    holm_bonferroni_adjust,
    paired_cluster_bootstrap,
)


def test_paired_cluster_bootstrap_exact_counts_and_determinism() -> None:
    base = [1, 0, 0, 1, 0, 0, 0, 0]
    cand = [1, 1, 1, 0, 1, 1, 0, 0]
    gids = ["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3"]

    r1 = paired_cluster_bootstrap(base, cand, gids, n_resamples=2000, seed=20261213)
    r2 = paired_cluster_bootstrap(base, cand, gids, n_resamples=2000, seed=20261213)

    assert r1 == r2
    assert r1["n_queries"] == 8
    assert r1["n_groups"] == 4
    assert r1["wins"] == 4
    assert r1["losses"] == 1
    assert r1["ties"] == 3
    assert r1["delta_pp"] == pytest.approx(37.5, abs=1e-4)
    assert r1["ci95_low"] <= r1["delta_pp"] <= r1["ci95_high"]


def test_paired_cluster_bootstrap_zero_diff_and_validation() -> None:
    res = paired_cluster_bootstrap([1, 0, 1], [1, 0, 1], ["a", "b", "c"], n_resamples=500, seed=42)
    assert res["delta_pp"] == 0.0
    assert res["ci95_low"] == 0.0
    assert res["ci95_high"] == 0.0
    assert res["wins"] == 0
    assert res["losses"] == 0
    assert res["ties"] == 3
    assert res["significant_gt_zero"] is False

    with pytest.raises(ValueError, match="equal length"):
        paired_cluster_bootstrap([1, 0], [1], ["a", "b"])
    with pytest.raises(ValueError, match="empty"):
        paired_cluster_bootstrap([], [], [])


def test_exact_mcnemar_pvalue_known_values() -> None:
    # No discordant pairs -> p = 1.0
    assert exact_mcnemar_pvalue([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    # 10 wins, 0 losses -> 2 * (0.5 ** 10) = 2 / 1024 = 0.001953125
    base = [0] * 10 + [1] * 5
    cand = [1] * 10 + [1] * 5
    assert exact_mcnemar_pvalue(base, cand) == pytest.approx(2.0 / 1024.0, rel=1e-6)
    # Symmetric 5 wins, 5 losses -> p = 1.0
    base_s = [0] * 5 + [1] * 5
    cand_s = [1] * 5 + [0] * 5
    assert exact_mcnemar_pvalue(base_s, cand_s) == pytest.approx(1.0, abs=1e-9)

    with pytest.raises(ValueError, match="binary"):
        exact_mcnemar_pvalue([0.5, 1.0], [0.0, 1.0])


def test_holm_bonferroni_adjust_family_m6() -> None:
    pvals = {
        "H-CORE-1": 0.005,
        "H-CORE-2": 0.012,
        "H-CORE-3": 0.020,
        "H-CORE-4": 0.040,
        "H-CORE-5": 0.150,
        "H-CORE-6": 0.800,
    }
    adj = holm_bonferroni_adjust(pvals, alpha=0.05)
    assert set(adj.keys()) == set(pvals.keys())
    # Rank 1: 0.005 * 6 = 0.030 -> reject True
    assert adj["H-CORE-1"]["adjusted_p"] == pytest.approx(0.030, abs=1e-9)
    assert adj["H-CORE-1"]["reject"] is True
    # Rank 2: max(0.030, 0.012 * 5=0.060) = 0.060 -> reject False
    assert adj["H-CORE-2"]["adjusted_p"] == pytest.approx(0.060, abs=1e-9)
    assert adj["H-CORE-2"]["reject"] is False
    # Step-down stopping: ranks 3..6 must all be reject False even if raw_p < 0.05
    for hid in ("H-CORE-3", "H-CORE-4", "H-CORE-5", "H-CORE-6"):
        assert adj[hid]["reject"] is False
    # Monotonicity in rank order
    ordered = sorted(adj.values(), key=lambda x: x["rank"])
    for i in range(len(ordered) - 1):
        assert ordered[i]["adjusted_p"] <= ordered[i + 1]["adjusted_p"]


def test_build_experiment_receipt_schema_and_leakage_guard() -> None:
    rcpt = build_experiment_receipt(
        experiment_id="hcore1_smoke",
        hypothesis_id="H-CORE-1",
        split="Tune 200q",
        n_queries=200,
        seed=20261213,
        metrics={"fc_mono": 0.30, "fc_strict": 0.13},
        stats={"delta_pp": 0.5, "ci95_low": -1.0, "ci95_high": 2.0},
        compute_telemetry={"device": "cpu_only", "peak_vram_mib": 0.0, "latency_p50_ms": 12.3},
    )
    for key in (
        "git_head",
        "git_diff_sha256",
        "utc_timestamp",
        "experiment_id",
        "hypothesis_id",
        "split",
        "n_queries",
        "seed",
        "metrics",
        "stats",
        "compute_telemetry",
    ):
        assert key in rcpt
    assert rcpt["n_queries"] == 200
    assert rcpt["seed"] == 20261213
    assert rcpt["metrics"]["fc_mono"] == 0.30
    assert len(rcpt["git_diff_sha256"]) == 64
