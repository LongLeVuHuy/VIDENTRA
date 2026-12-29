"""TDD tests for H-CORE-1 (ALGO-2): HubCal-SoftDrop non-graph retrieval & alignment."""
from __future__ import annotations

import numpy as np
import pytest

from videntra.retrieval.hubcal_alignment import (
    apply_frame_hubness_calibration,
    compute_multiscale_clause_maxsim,
    concurrence_drop_dtw,
    fit_frame_hubness_stats,
    log_softmax_pool_fusion,
    score_single_query_hubcal,
)


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def test_fit_frame_hubness_stats_rejects_non_train_splits() -> None:
    rng = np.random.default_rng(7)
    frames = _l2(rng.standard_normal((4, 8, 16)).astype(np.float32))
    qbank = _l2(rng.standard_normal((20, 16)).astype(np.float32))

    for forbidden in ("tune", "valid_confirm", "val_2", "test", "fresh_test", "tvr_val", "eval"):
        with pytest.raises(ValueError, match="Zero-leakage"):
            fit_frame_hubness_stats(frames, qbank, split_name=forbidden, max_queries=16, seed=20261213)

    stats = fit_frame_hubness_stats(frames, qbank, split_name="train_clean", max_queries=16, seed=20261213)
    assert stats.mu.shape == (4, 8)
    assert stats.sigma.shape == (4, 8)
    assert stats.n_queries == 16
    assert np.all(np.isfinite(stats.mu))
    assert np.all(stats.sigma > 0.0)


def test_single_query_invariance_exact() -> None:
    """score(q_i in batch) must match score(q_i alone) to atol=1e-6 (zero transductive leakage)."""
    rng = np.random.default_rng(123)
    n_vid, m_frames, dim = 12, 16, 24
    gallery_frames = _l2(rng.standard_normal((n_vid, m_frames, dim)).astype(np.float32))
    qbank = _l2(rng.standard_normal((64, dim)).astype(np.float32))
    stats = fit_frame_hubness_stats(gallery_frames, qbank, split_name="train_clean", max_queries=50, seed=42)

    q_a = _l2(rng.standard_normal((3, dim)).astype(np.float32))
    q_b = _l2(rng.standard_normal((4, dim)).astype(np.float32))
    q_c = _l2(rng.standard_normal((2, dim)).astype(np.float32))

    solo_a = score_single_query_hubcal(q_a, gallery_frames, hub_stats=stats)

    # Simulate batch processing in arbitrary order with totally different neighbor queries
    batch_results_1 = [score_single_query_hubcal(q, gallery_frames, hub_stats=stats) for q in (q_b, q_a, q_c)]
    batch_results_2 = [score_single_query_hubcal(q, gallery_frames, hub_stats=stats) for q in (q_c, q_a)]

    for key in ("ms_li", "drop_dtw", "combined"):
        np.testing.assert_allclose(solo_a[key], batch_results_1[1][key], atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(solo_a[key], batch_results_2[1][key], atol=1e-6, rtol=0.0)

    # Verify hubness calibration actually shifts scores relative to raw uncalibrated frame cosine
    raw_a = score_single_query_hubcal(q_a, gallery_frames, hub_stats=None)
    assert not np.allclose(solo_a["ms_li"], raw_a["ms_li"])


def test_frame_hubness_suppresses_hub_frame() -> None:
    """A generic hub frame similar to all train_clean queries must be down-ranked vs a specific match."""
    rng = np.random.default_rng(99)
    dim = 32
    hub_dir = np.zeros(dim, dtype=np.float32)
    hub_dir[0] = 1.0
    spec_dir = np.zeros(dim, dtype=np.float32)
    spec_dir[1] = 1.0

    # Query bank mostly aligns with hub_dir + tiny noise
    qbank = _l2(hub_dir[None, :] + 0.25 * rng.standard_normal((120, dim)).astype(np.float32))
    # Video 0 has hub_dir frames; Video 1 has spec_dir frame (rare)
    frames = np.zeros((2, 6, dim), dtype=np.float32)
    frames[0] = _l2(hub_dir[None, :] + 0.05 * rng.standard_normal((6, dim)).astype(np.float32))
    frames[1] = _l2(rng.standard_normal((6, dim)).astype(np.float32) * 0.1)
    frames[1, 3] = spec_dir

    stats = fit_frame_hubness_stats(frames, qbank, split_name="train_clean", seed=1)
    q = _l2(0.72 * hub_dir + 0.69 * spec_dir)[None, :]  # raw cos slightly favors hub_dir!
    raw_sim = np.einsum("kd,nmd->nkm", q, frames)
    cal_sim = apply_frame_hubness_calibration(raw_sim, stats.mu, stats.sigma)

    # Under raw cosine, hub video wins slightly; after hubness calibration, specific match dominates
    assert float(raw_sim[0].max()) > float(raw_sim[1].max())
    assert float(cal_sim[1].max()) > float(cal_sim[0].max())


def test_multiscale_clause_maxsim_preserves_flash_event_ce4() -> None:
    """CE-4: 1-frame flash spike must not be diluted away by wide window w=7."""
    k, m = 2, 16
    sim = np.zeros((k, m), dtype=np.float32)
    sim[0, 5] = 4.0  # sharp 1-frame flash event
    sim[1, 10:15] = 1.5  # sustained 5-frame event

    ms_score, per_clause = compute_multiscale_clause_maxsim(sim, windows=(1, 3, 7))
    assert per_clause[0] == pytest.approx(4.0, abs=1e-5)
    assert per_clause[1] == pytest.approx(1.5, abs=1e-5)
    assert ms_score == pytest.approx(2.75, abs=1e-5)

    # Must handle short video M < max window cleanly
    short_sim = np.array([[1.0, 3.0]], dtype=np.float32)
    s_short, pc_short = compute_multiscale_clause_maxsim(short_sim, windows=(1, 3, 7))
    assert pc_short[0] == pytest.approx(3.0, abs=1e-5)
    assert s_short == pytest.approx(3.0, abs=1e-5)


def test_ce1_reversed_order_invariance_and_after_relation() -> None:
    """CE-1: Reversed narrative order must not destroy MS-LI or 'after'-aware Drop-DTW."""
    # Clause 0 occurs at t=10..12, Clause 1 occurs at t=2..4 (reverse chronological: "A after B")
    m = 16
    sim_rev = np.full((2, m), -0.5, dtype=np.float64)
    sim_rev[0, 10:13] = 3.0
    sim_rev[1, 2:5] = 3.0

    # Distractor video where neither clause matches strongly
    sim_bad = np.full((2, m), -0.5, dtype=np.float64)
    sim_bad[0, 10:13] = 0.5
    sim_bad[1, 2:5] = 0.5

    ms_rev, _ = compute_multiscale_clause_maxsim(sim_rev)
    ms_rev_swapped, _ = compute_multiscale_clause_maxsim(sim_rev[::-1])
    assert ms_rev == pytest.approx(ms_rev_swapped, abs=1e-6)

    d_after = concurrence_drop_dtw(sim_rev, relations_to_prev=("start", "after"), gamma=0.1)
    d_strict_fwd = concurrence_drop_dtw(sim_rev, relations_to_prev=("start", "before"), gamma=0.1)
    d_bad = concurrence_drop_dtw(sim_bad, relations_to_prev=("start", "after"), gamma=0.1)

    # 'after'-aware Drop-DTW must strongly beat rigid forward-only and distractor
    assert d_after.normalized_score > d_strict_fwd.normalized_score + 0.5
    assert d_after.normalized_score > d_bad.normalized_score + 1.0


def test_ce2_simultaneous_events_share_frames_without_penalty() -> None:
    """CE-2: Simultaneous clauses peaking at the EXACT same frame must match cleanly when rel=simultaneous."""
    m = 12
    sim_sim = np.full((2, m), -0.5, dtype=np.float64)
    sim_sim[0, 6] = 3.0
    sim_sim[1, 6] = 3.0  # co-occurring at exact same frame t=6!

    d_simul = concurrence_drop_dtw(sim_sim, relations_to_prev=("start", "simultaneous"), gamma=0.05)
    d_disj = concurrence_drop_dtw(
        sim_sim,
        relations_to_prev=("start", "before"),
        gamma=0.05,
        c_conc_explicit_before=2.0,
    )
    assert d_simul.normalized_score > d_disj.normalized_score + 0.5
    assert np.isfinite(d_simul.normalized_score)
    assert d_simul.drop_rate > 0.5  # irrelevant background frames are dropped


def test_drop_dtw_handles_outliers_and_log_softmax_shift_invariance() -> None:
    """Adding irrelevant background frames (outliers) should not collapse Drop-DTW score."""
    clean = np.full((2, 6), -0.2, dtype=np.float64)
    clean[0, 1] = 2.5
    clean[1, 4] = 2.5
    with_outliers = np.concatenate(
        [np.full((2, 10), -1.0), clean, np.full((2, 10), -1.0)],
        axis=1,
    )
    d_clean = concurrence_drop_dtw(clean, relations_to_prev=("start", "before"), drop_cost=0.0, gamma=0.05)
    d_out = concurrence_drop_dtw(with_outliers, relations_to_prev=("start", "before"), drop_cost=0.0, gamma=0.05)
    assert d_out.drop_rate > d_clean.drop_rate
    # Because outliers are dropped at cost 0.0, aligned total score stays essentially identical!
    assert abs(d_out.normalized_score - d_clean.normalized_score) < 0.15

    # Log-softmax pool fusion must be strictly invariant to additive constant shifts per channel
    s1 = np.array([1.0, 2.0, 0.5, -1.0])
    s2 = np.array([0.2, 0.9, -0.3, 0.1])
    f1 = log_softmax_pool_fusion({"a": s1, "b": s2}, weights={"a": 0.6, "b": 0.4}, tau=0.5)
    f2 = log_softmax_pool_fusion({"a": s1 + 100.0, "b": s2 - 50.0}, weights={"a": 0.6, "b": 0.4}, tau=0.5)
    np.testing.assert_allclose(f1, f2, atol=1e-9)


def test_blend_raw_and_hubcal_and_npz_split_guard(tmp_path) -> None:
    from videntra.retrieval.hubcal_alignment import (
        blend_raw_and_hubcal_scores,
        load_per_backbone_hubness_stats,
    )

    raw = np.array([0.2, 0.5, 0.1, 0.8], dtype=np.float32)
    cal = np.array([1.5, -0.2, 0.1, 0.9], dtype=np.float32)
    b0 = blend_raw_and_hubcal_scores(raw, cal, alpha=0.0)
    b1 = blend_raw_and_hubcal_scores(raw, cal, alpha=1.0)
    bh = blend_raw_and_hubcal_scores(raw, cal, alpha=0.5)
    np.testing.assert_allclose(bh, 0.5 * b0 + 0.5 * b1, atol=1e-6)
    with pytest.raises(ValueError, match="alpha"):
        blend_raw_and_hubcal_scores(raw, cal, alpha=1.5)

    # Zero-leakage guard on loading saved stats
    bad_path = tmp_path / "bad_stats.npz"
    np.savez(
        bad_path,
        split_name=np.array("tune"),
        n_queries=np.array(100),
        seed=np.array(42),
        sig400_mu=np.zeros((2, 4), dtype=np.float32),
        sig400_sigma=np.ones((2, 4), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Zero-leakage"):
        load_per_backbone_hubness_stats(bad_path)

    good_path = tmp_path / "good_stats.npz"
    np.savez(
        good_path,
        split_name=np.array("train_clean"),
        n_queries=np.array(100),
        seed=np.array(42),
        sig400_mu=np.zeros((2, 4), dtype=np.float32),
        sig400_sigma=np.ones((2, 4), dtype=np.float32),
    )
    loaded = load_per_backbone_hubness_stats(good_path)
    assert "sig400" in loaded
    assert loaded["sig400"].split_name == "train_clean"
    assert loaded["sig400"].mu.shape == (2, 4)


def test_unified_pipeline_train_only_hubcal_flag(tmp_path) -> None:
    """Default OFF = bit-for-bit identity; ON = single-query invariant, <2ms overhead, graceful missing fallback."""
    from time import perf_counter
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    rng = np.random.default_rng(2026)
    n_v, m_f, dim = 16, 12, 32
    vids = [f"v{i:02d}" for i in range(n_v)]
    hub_dir = np.zeros(dim, dtype=np.float32)
    hub_dir[0] = 1.0
    spec_dir = np.zeros(dim, dtype=np.float32)
    spec_dir[1] = 1.0

    # Video 0 is a generic hub; Video 1 has the specific matching frame
    frame_data: dict[str, dict] = {}
    all_frames = np.zeros((n_v, m_f, dim), dtype=np.float32)
    for i, vid in enumerate(vids):
        if i == 0:
            arr = _l2(hub_dir[None, :] + 0.05 * rng.standard_normal((m_f, dim)).astype(np.float32))
        elif i == 1:
            arr = _l2(0.1 * rng.standard_normal((m_f, dim)).astype(np.float32))
            arr[4] = spec_dir
        else:
            arr = _l2(0.3 * hub_dir[None, :] + 0.25 * rng.standard_normal((m_f, dim)).astype(np.float32))
        all_frames[i] = arr
        frame_data[f"full::{vid}"] = {
            "pts_sec": np.linspace(0.0, 10.0, m_f, dtype=np.float32),
            "pe_bigg": arr,
            "pe_l": arr,
            "sig400": arr,
        }

    qbank = _l2(hub_dir[None, :] + 0.20 * rng.standard_normal((80, dim)).astype(np.float32))
    stats = fit_frame_hubness_stats(all_frames, qbank, split_name="train_clean", max_queries=80, seed=42)
    stats_path = tmp_path / "hubcal_train_clean.npz"
    np.savez(
        stats_path,
        split_name=np.array("train_clean"),
        n_queries=np.array(stats.n_queries),
        seed=np.array(stats.seed),
        video_ids=np.array(vids),
        pe_bigg_mu=stats.mu,
        pe_bigg_sigma=stats.sigma,
        pe_l_mu=stats.mu,
        pe_l_sigma=stats.sigma,
        sig400_mu=stats.mu,
        sig400_sigma=stats.sigma,
    )

    q_a = _l2(0.72 * hub_dir + 0.69 * spec_dir)[None, :]
    q_b = _l2(rng.standard_normal((2, dim)).astype(np.float32))
    cl_a = {"pe_bigg": q_a, "pe_l": q_a, "sig400": q_a}
    cl_b = {"pe_bigg": q_b, "pe_l": q_b, "sig400": q_b}

    pipe_default = UnifiedMultimodalSearchPipeline(lazy_load=True)
    pipe_off = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        enable_train_only_hubcal=False,
        hubcal_stats_path=stats_path,
    )
    assert pipe_default.enable_train_only_hubcal is False
    mb_def = {"frame_data": frame_data}
    mb_off = {"frame_data": frame_data}
    res_def = pipe_default._shortlist_3bb_candidates(mb_def, (), None, cl_embs_override=cl_a, top_k=10)
    res_off = pipe_off._shortlist_3bb_candidates(mb_off, (), None, cl_embs_override=cl_a, top_k=10)
    # Exact bit-for-bit identity when OFF
    assert res_def == res_off
    assert res_def[0][0] == "v00"  # raw cosine slightly prefers hub frame v00

    # ON with missing stats path: graceful fallback without crash
    pipe_miss = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        enable_train_only_hubcal=True,
        hubcal_stats_path=tmp_path / "does_not_exist.npz",
    )
    res_miss = pipe_miss._shortlist_3bb_candidates({"frame_data": frame_data}, (), None, cl_embs_override=cl_a, top_k=10)
    assert res_miss == res_def
    assert "train_only_hubcal" in pipe_miss._degraded_channels

    # ON with train-only stats: promotes specific match v01, single-query invariant, <2ms overhead
    pipe_on = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        enable_train_only_hubcal=True,
        hubcal_stats_path=stats_path,
        hubcal_alpha=0.5,
    )
    mb_on = {"frame_data": frame_data}
    res_solo = pipe_on._shortlist_3bb_candidates(mb_on, (), None, cl_embs_override=cl_a, top_k=10)
    assert res_solo[0][0] == "v01"

    # Run another query in between and confirm exact single-query invariance (atol=1e-6)
    _ = pipe_on._shortlist_3bb_candidates(mb_on, (), None, cl_embs_override=cl_b, top_k=10)
    res_after = pipe_on._shortlist_3bb_candidates(mb_on, (), None, cl_embs_override=cl_a, top_k=10)
    assert [v for v, _ in res_solo] == [v for v, _ in res_after]
    np.testing.assert_allclose([s for _, s in res_solo], [s for _, s in res_after], atol=1e-6, rtol=0.0)

    # Overhead check (<2ms per query on warm cache)
    t0 = perf_counter()
    for _ in range(50):
        pipe_default._shortlist_3bb_candidates(mb_def, (), None, cl_embs_override=cl_a, top_k=10)
    base_ms = (perf_counter() - t0) * 1000.0 / 50.0
    t1 = perf_counter()
    for _ in range(50):
        pipe_on._shortlist_3bb_candidates(mb_on, (), None, cl_embs_override=cl_a, top_k=10)
    on_ms = (perf_counter() - t1) * 1000.0 / 50.0
    assert (on_ms - base_ms) < 2.0, f"HubCal overhead too high: {on_ms - base_ms:.3f}ms"
