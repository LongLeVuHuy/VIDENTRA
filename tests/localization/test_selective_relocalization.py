"""TDD tests for Phase 4: Uncertainty-Guided Selective Temporal Re-localization & Multi-Candidate DP."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from videntra.localization.vpg_transformer import (
    CrossModalVPGTransformer,
    JointVPGTransformerGrounder,
    compute_center_regression_loss,
    compute_short_event_boundary_iou_loss,
)


def _make_tiny_grounder() -> JointVPGTransformerGrounder:
    mdl = CrossModalVPGTransformer(
        backbone_dims={"sig400": 8},
        d_model=16,
        n_heads=2,
        n_enc_layers=1,
        n_dec_layers=1,
        dropout=0.0,
    )
    mdl.eval()
    return JointVPGTransformerGrounder([mdl, mdl], device="cpu")


def test_grounder_exposes_per_event_signals_without_breaking_signature():
    g = _make_tiny_grounder()
    ts = np.linspace(0.5, 59.5, 16)
    f_embs = {"sig400": np.random.default_rng(7).normal(size=(16, 8)).astype(np.float32)}
    c_embs = {"sig400": np.random.default_rng(8).normal(size=(3, 8)).astype(np.float32)}

    res, vm, sa = g.localize_with_signals(
        ts, 60.0, f_embs, c_embs,
        clause_ids=["e0", "e1", "e2"],
        clause_texts=["a", "b", "c"],
        relations_to_prev=["start", "before", "before"],
    )
    assert len(res.spans) == 3
    assert isinstance(vm, float) and isinstance(sa, float)
    assert g.last_event_signals is not None
    assert g.last_event_signals["seed_spans"].shape == (2, 3, 2)
    assert g.last_event_signals["seed_consensus"].shape == (3,)
    assert g.last_event_signals["clause_boundary_precision"].shape == (3,)
    assert g.last_event_signals["p_start_global"].shape == (3, 16)
    assert g.last_event_signals["p_end_global"].shape == (3, 16)

    batch_out = g.localize_batch_with_signals(
        [{"timestamps_sec": ts, "duration_sec": 60.0, "frame_embeddings_by_backbone": f_embs}],
        c_embs,
        clause_ids=["e0", "e1", "e2"],
        clause_texts=["a", "b", "c"],
        relations_to_prev=["start", "before", "before"],
    )
    assert len(batch_out) == 1
    assert len(g.last_batch_event_signals) == 1
    assert g.last_batch_event_signals[0]["p_start_global"].shape == (3, 16)


def test_uncertainty_estimation_ranks_disagreed_flat_event_higher():
    from videntra.localization.selective_relocalization import (
        EventUncertaintyEstimator,
        extract_event_uncertainty_features,
    )

    ts = np.linspace(1.0, 99.0, 50)
    # Event 0: sharp peak around 20s, high seed agreement, low entropy
    # Event 1: noisy multi-peak, strong seed disagreement, flat boundary dist, wide span
    rng = np.random.default_rng(42)
    curve0 = 0.1 + 0.7 * np.exp(-0.5 * ((ts - 20.0) / 4.0) ** 2)
    curve1 = 0.25 + 0.15 * np.sin(ts / 5.0) + 0.05 * rng.normal(size=50)
    dense_curve = np.stack([curve0, curve1], axis=0)

    seed_spans = np.array([
        [[14.0, 26.0], [30.0, 80.0]],
        [[15.0, 25.0], [55.0, 90.0]],
        [[14.5, 25.5], [10.0, 50.0]],
    ], dtype=np.float64)
    p_s = np.zeros((2, 50), dtype=np.float64)
    p_s[0, 7] = 0.90
    p_s[0] += 0.10 / 50.0
    p_s[0] /= p_s[0].sum()
    p_s[1] = 1.0 / 50.0

    feats = extract_event_uncertainty_features(
        base_spans=np.array([[14.5, 25.5], [32.0, 73.0]]),
        dense_curve=dense_curve,
        timestamps_sec=ts,
        duration_sec=100.0,
        relations_to_prev=["start", "before"],
        seed_spans=seed_spans,
        p_start_global=p_s,
        p_end_global=p_s,
    )
    assert feats.shape[0] == 2
    scores = EventUncertaintyEstimator(mode="standardized_z").score(feats)
    assert scores[1] > scores[0]


def test_global_peak_and_asymmetric_boundary_recovers_displaced_event_on_vfr_pts():
    from videntra.localization.selective_relocalization import generate_event_span_candidates

    # Non-uniform VFR PTS timestamps (dense early, sparse mid, dense late)
    ts = np.concatenate([
        np.linspace(0.2, 20.0, 20),
        np.linspace(25.0, 65.0, 10),
        np.linspace(66.0, 99.0, 34),
    ])
    m = len(ts)
    # Visual embedding jump at [72s, 82s] (asymmetric event far from base prediction [25s, 55s])
    rng = np.random.default_rng(123)
    f_emb = np.zeros((m, 16), dtype=np.float32)
    in_gt = (ts >= 72.0) & (ts <= 82.0)
    f_emb[~in_gt, 0] = 1.0
    f_emb[in_gt, 1] = 1.0
    f_emb += 0.02 * rng.normal(size=(m, 16)).astype(np.float32)
    f_emb /= np.linalg.norm(f_emb, axis=-1, keepdims=True)

    # Dense cosine curve peaks strongly at [72, 82]
    dense_curve = np.where(in_gt, 0.85, 0.15)[None, :].astype(np.float64)
    base_spans = np.array([[25.0, 55.0]], dtype=np.float64)

    cands = generate_event_span_candidates(
        event_idx=0,
        base_spans=base_spans,
        dense_curve=dense_curve[0],
        frame_embeddings=f_emb,
        timestamps_sec=ts,
        duration_sec=100.0,
        mode="full_selective",
    )
    assert cands[0] == pytest.approx((25.0, 55.0))
    # Must propose a candidate overlapping [72, 82] with tIoU >= 0.65 (far outside ±4s of [25, 55]!)
    ious = []
    for s, e in cands:
        inter = max(0.0, min(e, 82.0) - max(s, 72.0))
        union = max(e, 82.0) - min(s, 72.0)
        ious.append(inter / max(1e-6, union))
    assert max(ious) >= 0.65


def test_multicandidate_dp_respects_before_simultaneous_and_conservative_gate():
    from videntra.localization.selective_relocalization import decode_multicandidate_chain_dp

    # Event 0 has confident original [5, 15]. Event 1 was displaced to [10, 50] (low quality)
    # but has strong candidate [22, 30] and invalid earlier candidate [1, 4].
    cands = [
        [(5.0, 15.0), (20.0, 28.0)],
        [(10.0, 50.0), (1.0, 4.0), (22.0, 30.0)],
    ]
    qual = [
        [0.85, 0.40],
        [0.35, 0.90, 0.80],
    ]
    chosen, meta = decode_multicandidate_chain_dp(
        cands,
        qual,
        relations_to_prev=["start", "before"],
        uncertainties=np.array([0.1, 0.9]),
        duration_sec=60.0,
        delta_accept=0.10,
    )
    assert chosen[0] == pytest.approx((5.0, 15.0))
    # [1, 4] violates "before" ordering with [5, 15], so DP must pick [22, 30]
    assert chosen[1] == pytest.approx((22.0, 30.0))
    assert meta["n_relocated"] == 1

    # With simultaneous relation, overlapping/earlier concurrent candidate [8, 16] is permitted!
    cands_sim = [[(5.0, 15.0)], [(40.0, 50.0), (6.0, 14.0)]]
    qual_sim = [[0.85], [0.30, 0.85]]
    chosen_sim, _ = decode_multicandidate_chain_dp(
        cands_sim,
        qual_sim,
        relations_to_prev=["start", "simultaneous"],
        uncertainties=np.array([0.1, 0.9]),
        duration_sec=60.0,
        delta_accept=0.10,
    )
    assert chosen_sim[1] == pytest.approx((6.0, 14.0))


def test_center_and_short_event_losses_focus_on_short_events():
    pred = torch.tensor([[[0.2, 0.5], [0.5, 0.9]]], dtype=torch.float32, requires_grad=True)
    # Event 0 is short (len 0.05) with displaced center (0.35 vs 0.10)
    # Event 1 is long (len 0.40) with same center error (0.70 vs 0.45 -> wait let's match center error 0.25!)
    gt = torch.tensor([[[0.075, 0.125], [0.25, 0.65]]], dtype=torch.float32)

    l_center = compute_center_regression_loss(pred, gt)
    l_short = compute_short_event_boundary_iou_loss(pred, gt)
    assert torch.isfinite(l_center) and l_center.item() > 0.0
    assert torch.isfinite(l_short) and l_short.item() > 0.0
    l_center.backward()
    # Gradient magnitude on short event 0 must exceed gradient on long event 1
    assert pred.grad[0, 0].abs().sum().item() > pred.grad[0, 1].abs().sum().item()


def test_p0_02_platt_calibration_uses_raw_score_and_validates_booster(tmp_path) -> None:
    import lightgbm as lgb
    from videntra.localization.selective_relocalization import (
        UNCERTAINTY_FEATURE_NAMES,
        EventUncertaintyEstimator,
    )

    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, len(UNCERTAINTY_FEATURE_NAMES)))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.float64)
    dtrain = lgb.Dataset(X, label=y, feature_name=list(UNCERTAINTY_FEATURE_NAMES))
    bst = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 7}, dtrain, num_boost_round=15)
    mdl_path = tmp_path / "u_test.txt"
    bst.save_model(str(mdl_path))

    pa, pb = 1.25, -0.35
    est = EventUncertaintyEstimator(
        mode="learned_lgbm_calibrated",
        booster_path=mdl_path,
        calibrator={"platt_a": pa, "platt_b": pb, "score_space": "raw_margin"},
    )
    preds = est.score(X[:10])
    raw_margins = bst.predict(X[:10], raw_score=True)
    expected = 1.0 / (1.0 + np.exp(-np.clip(pa * raw_margins + pb, -20.0, 20.0)))
    assert np.allclose(preds, expected, atol=1e-6)
    assert est.last_telemetry["used_booster"] is True
    assert est.last_telemetry["score_space"] == "raw_margin"
    assert est.last_telemetry["fallback_reason"] is None

    # Wrong feature count must raise ValueError instead of silently falling back or mis-scoring
    bad_X = rng.normal(size=(5, len(UNCERTAINTY_FEATURE_NAMES) - 1))
    with pytest.raises(ValueError, match="feature"):
        est.score(bad_X)


def test_p0_04_event_selection_budget_and_threshold_edge_cases() -> None:
    from videntra.localization.selective_relocalization import (
        select_events_to_refine,
        selective_relocalize_chain,
    )

    # Budget=0 is always a strict no-op even if all events are uncertain
    assert select_events_to_refine([0.9, 0.8, 0.7], max_events_to_refine=0, uncertainty_thresh=0.0) == []
    assert select_events_to_refine([0.9, 0.8], max_events_to_refine=-1, uncertainty_thresh=0.0) == []

    # Budget >= K must STILL respect uncertainty_thresh (do not ignore threshold!)
    assert select_events_to_refine([0.155, 0.155], max_events_to_refine=2, uncertainty_thresh=1.0) == []
    assert select_events_to_refine([0.155, 0.80, 0.10], max_events_to_refine=6, uncertainty_thresh=0.5) == [1]

    # Deterministic tie-breaking by ascending event index across K=1,2,6,12
    for k in (1, 2, 6, 12):
        tied = [0.60] * k
        assert select_events_to_refine(tied, max_events_to_refine=1, uncertainty_thresh=0.35) == [0]
        assert select_events_to_refine(tied, max_events_to_refine=3, uncertainty_thresh=0.35) == list(range(min(3, k)))
        assert select_events_to_refine(tied, max_events_to_refine=k + 5, uncertainty_thresh=0.0) == list(range(k))
        assert select_events_to_refine(tied, max_events_to_refine=k + 5, uncertainty_thresh=1.0) == []

    # Missing/NaN uncertainty is never selected
    assert select_events_to_refine([float("nan"), 0.75, float("inf")], max_events_to_refine=3, uncertainty_thresh=0.35) == [1]

    # End-to-end budget=0 in selective_relocalize_chain returns exact base_spans unmodified
    ts = np.linspace(1.0, 59.0, 30)
    base = np.array([[5.0, 15.0], [20.0, 40.0]], dtype=np.float64)
    curve = np.ones((2, 30), dtype=np.float64) * 0.2
    out_spans, meta = selective_relocalize_chain(
        base_spans=base,
        dense_curve=curve,
        frame_embeddings=None,
        timestamps_sec=ts,
        duration_sec=60.0,
        max_events_to_refine=0,
        uncertainty_thresh=0.0,
    )
    assert meta["applied"] is False
    assert np.allclose(out_spans, base)


def test_p0_05_directional_dp_and_bruteforce_oracle() -> None:
    import itertools
    from videntra.localization.selective_relocalization import (
        _tiou_1d,
        decode_multicandidate_chain_dp,
    )

    # Exact audit regression case: E0=[10,12], E1 candidates=[2,4] (0.95) and [14,16] (0.40)
    cands = [[(10.0, 12.0)], [(2.0, 4.0), (14.0, 16.0)]]
    quals = [[0.90], [0.95, 0.40]]
    chosen_bef, _ = decode_multicandidate_chain_dp(
        cands, quals, relations_to_prev=["start", "before"], uncertainties=[0.1, 0.9], duration_sec=30.0
    )
    assert chosen_bef[1] == pytest.approx((14.0, 16.0))

    chosen_aft, _ = decode_multicandidate_chain_dp(
        cands, quals, relations_to_prev=["start", "after"], uncertainties=[0.1, 0.9], duration_sec=30.0
    )
    assert chosen_aft[1] == pytest.approx((2.0, 4.0))

    # Unknown must NOT impose chronological inversion penalty against earlier high-quality candidate
    chosen_unk, _ = decode_multicandidate_chain_dp(
        cands, quals, relations_to_prev=["start", "unknown"], uncertainties=[0.1, 0.9], duration_sec=30.0
    )
    assert chosen_unk[1] == pytest.approx((2.0, 4.0))

    # Brute-force oracle check on K=4, C=3 with mixed relations (before, after, simultaneous, unknown)
    rng = np.random.default_rng(101)
    for rels in (
        ["start", "before", "after", "simultaneous"],
        ["start", "unknown", "before", "after"],
        ["start", "simultaneous", "unknown", "before"],
    ):
        bf_cands = [
            [(float(s), float(s + w)) for s, w in zip(rng.uniform(0, 40, 3), rng.uniform(3, 12, 3))]
            for _ in range(4)
        ]
        bf_quals = [rng.uniform(0.1, 0.95, 3).tolist() for _ in range(4)]
        bf_uncs = rng.uniform(0.1, 0.9, 4).tolist()
        dp_chosen, dp_meta = decode_multicandidate_chain_dp(
            bf_cands, bf_quals, relations_to_prev=rels, uncertainties=bf_uncs, duration_sec=60.0
        )

        # Brute-force enumerate all 3^4 = 81 paths under the exact adjacent-pair objective
        best_bf_sc = -1e18
        best_bf_idxs = None
        for idxs in itertools.product(range(3), repeat=4):
            sc = bf_quals[0][idxs[0]] + (0.20 * (1.0 - bf_uncs[0]) + 0.06 if idxs[0] == 0 else 0.0)
            for k in range(1, 4):
                si, ei = bf_cands[k - 1][idxs[k - 1]]
                sj, ej = bf_cands[k][idxs[k]]
                rk = rels[k]
                trans = 0.0
                if rk == "before":
                    if si > sj + 0.5 or ei > ej + 0.5:
                        trans -= 2.5 + 3.0 * (max(0.0, si - sj) + max(0.0, ei - ej)) / 60.0
                    ov_iou = _tiou_1d(si, ei, sj, ej)
                    if ov_iou > 0.75:
                        trans -= 1.2 * (ov_iou - 0.75)
                    elif ei > sj:
                        ov_frac = (min(ei, ej) - max(si, sj)) / max(1e-3, min(ei - si, ej - sj))
                        if ov_frac > 0.45:
                            trans -= 0.25 * (ov_frac - 0.45)
                elif rk == "after":
                    if sj > si + 0.5 or ej > ei + 0.5:
                        trans -= 2.5 + 3.0 * (max(0.0, sj - si) + max(0.0, ej - ei)) / 60.0
                    ov_iou = _tiou_1d(si, ei, sj, ej)
                    if ov_iou > 0.75:
                        trans -= 1.2 * (ov_iou - 0.75)
                    elif ej > si:
                        ov_frac = (min(ei, ej) - max(si, sj)) / max(1e-3, min(ei - si, ej - sj))
                        if ov_frac > 0.45:
                            trans -= 0.25 * (ov_frac - 0.45)
                elif rk == "simultaneous":
                    if min(ei, ej) > max(si, sj):
                        trans += 0.15
                else:
                    ov_iou = _tiou_1d(si, ei, sj, ej)
                    if ov_iou > 0.85:
                        trans -= 0.6 * (ov_iou - 0.85)
                u_k = bf_quals[k][idxs[k]] + (0.20 * (1.0 - bf_uncs[k]) + 0.06 if idxs[k] == 0 else 0.0)
                sc += trans + u_k
            if sc > best_bf_sc:
                best_bf_sc = sc
                best_bf_idxs = list(idxs)
        assert dp_meta["chosen_indices"] == best_bf_idxs
        assert [tuple(c) for c in dp_chosen] == [bf_cands[k][best_bf_idxs[k]] for k in range(4)]


def test_duration_only_and_center_reloc_invariance() -> None:
    from videntra.localization.selective_relocalization import selective_relocalize_chain

    ts = np.linspace(1.0, 59.0, 48)
    base = np.array([[10.0, 30.0], [32.0, 48.0]], dtype=np.float64)  # centers 20.0, 40.0; widths 20.0, 16.0
    # Create sharp peak around 20s for event 0 (width shrinks) and peak at 8s for event 1 (center shifts)
    c0 = np.exp(-0.5 * ((ts - 20.0) / 2.0) ** 2)
    c1 = np.exp(-0.5 * ((ts - 8.0) / 2.0) ** 2)
    curves = np.stack([c0, c1], axis=0)

    out_dur, _ = selective_relocalize_chain(
        base_spans=base,
        dense_curve=curves,
        frame_embeddings=None,
        timestamps_sec=ts,
        duration_sec=60.0,
        mode="duration_only",
        max_events_to_refine=2,
        uncertainty_thresh=0.0,
        delta_accept=-0.5,
        use_chain_dp=False,
    )
    for k in range(2):
        old_c = 0.5 * (base[k, 0] + base[k, 1])
        new_c = 0.5 * (out_dur[k, 0] + out_dur[k, 1])
        assert abs(new_c - old_c) <= 1e-3

    out_ctr, meta_ctr = selective_relocalize_chain(
        base_spans=base,
        dense_curve=curves,
        frame_embeddings=None,
        timestamps_sec=ts,
        duration_sec=60.0,
        mode="center_reloc",
        max_events_to_refine=2,
        uncertainty_thresh=0.0,
        delta_accept=-0.5,
        use_chain_dp=False,
    )
    assert "boundary_clipped_count" in meta_ctr
    for k in range(2):
        old_w = base[k, 1] - base[k, 0]
        new_w = out_ctr[k, 1] - out_ctr[k, 0]
        assert abs(new_w - old_w) <= 1e-3


def test_vpg_exposes_inside_probs_in_event_signals() -> None:
    g = _make_tiny_grounder()
    ts = np.linspace(0.5, 59.5, 16)
    f_embs = {"sig400": np.random.default_rng(17).normal(size=(16, 8)).astype(np.float32)}
    c_embs = {"sig400": np.random.default_rng(18).normal(size=(3, 8)).astype(np.float32)}

    g.localize_with_signals(
        ts, 60.0, f_embs, c_embs,
        clause_ids=["e0", "e1", "e2"],
        clause_texts=["a", "b", "c"],
        relations_to_prev=["start", "before", "before"],
    )
    assert "inside_probs" in g.last_event_signals
    ip = g.last_event_signals["inside_probs"]
    assert ip.shape == (3, 16)
    assert np.all((ip >= 0.0) & (ip <= 1.0))

    g.localize_batch_with_signals(
        [{"timestamps_sec": ts, "duration_sec": 60.0, "frame_embeddings_by_backbone": f_embs}],
        c_embs,
        clause_ids=["e0", "e1", "e2"],
        clause_texts=["a", "b", "c"],
        relations_to_prev=["start", "before", "before"],
    )
    assert "inside_probs" in g.last_batch_event_signals[0]
    assert g.last_batch_event_signals[0]["inside_probs"].shape == (3, 16)


def test_vpg_multihyp_recovers_bimodal_peaks_and_inside_components() -> None:
    from videntra.localization.selective_relocalization import generate_event_span_candidates

    ts = np.linspace(1.0, 99.0, 48)
    # Bimodal p_start/p_end where expectation collapses to middle [45, 55],
    # while actual mode pair is [12, 24] or [76, 88].
    p_s = np.full((48,), 1e-4, dtype=np.float64)
    p_e = np.full((48,), 1e-4, dtype=np.float64)
    p_s[int(np.argmin(np.abs(ts - 12.0)))] = 0.48
    p_s[int(np.argmin(np.abs(ts - 76.0)))] = 0.48
    p_e[int(np.argmin(np.abs(ts - 24.0)))] = 0.48
    p_e[int(np.argmin(np.abs(ts - 88.0)))] = 0.48
    p_s /= p_s.sum()
    p_e /= p_e.sum()

    inside_row = np.where(((ts >= 12.0) & (ts <= 24.0)) | ((ts >= 76.0) & (ts <= 88.0)), 0.85, 0.05)
    seed_sp = np.array([[12.0, 24.0], [45.0, 55.0], [76.0, 88.0]], dtype=np.float64)
    base_spans = np.array([[44.0, 56.0]], dtype=np.float64)
    dense_curve = np.full((48,), 0.2, dtype=np.float64)

    cands = generate_event_span_candidates(
        event_idx=0,
        base_spans=base_spans,
        dense_curve=dense_curve,
        frame_embeddings=None,
        timestamps_sec=ts,
        duration_sec=100.0,
        p_start_row=p_s,
        p_end_row=p_e,
        seed_spans_event=seed_sp,
        inside_prob_row=inside_row,
        mode="vpg_multihyp",
    )
    assert cands[0] == pytest.approx((44.0, 56.0))
    # Must recover both true modes [12, 24] and [76, 88] with high tIoU
    def _max_iou(gs: float, ge: float) -> float:
        return max(max(0.0, min(e, ge) - max(s, gs)) / max(1e-6, max(e, ge) - min(s, gs)) for s, e in cands)

    assert _max_iou(12.0, 24.0) >= 0.70
    assert _max_iou(76.0, 88.0) >= 0.70


def test_adaptive_budget_strategies_and_strict_dp_and_sinkhorn_ot() -> None:
    from videntra.localization.selective_relocalization import (
        compute_event_frame_ot_alignment,
        decode_multicandidate_chain_dp,
        select_events_to_refine,
    )

    uncs = [0.80, 0.70, 0.50, 0.20, 0.40, 0.90]  # K=6, eligible >=0.35: indices [5, 0, 1, 2, 4]
    assert select_events_to_refine(uncs, max_events_to_refine=0, uncertainty_thresh=0.0, budget_strategy="proportional") == []
    assert select_events_to_refine(uncs, max_events_to_refine=6, uncertainty_thresh=0.35, budget_strategy="proportional", budget_alpha=0.5) == [5, 0, 1]
    assert select_events_to_refine(uncs, max_events_to_refine=6, uncertainty_thresh=0.35, budget_strategy="uncertainty_mass", uncertainty_mass_target=2.0) == [5, 0, 1]
    assert select_events_to_refine(uncs, max_events_to_refine=4, uncertainty_thresh=0.35, budget_strategy="threshold_all") == [5, 0, 1, 2]

    # strict_overlap_penalty > 0 prefers disjoint [11, 15] over overlapping [8, 15] for 'before',
    # while keeping overlapping [8, 15] when relation is 'simultaneous'.
    cands = [[(5.0, 10.0)], [(8.0, 15.0), (11.0, 15.0)]]
    quals = [[0.90], [0.82, 0.80]]
    chosen_bef, _ = decode_multicandidate_chain_dp(
        cands, quals, relations_to_prev=["start", "before"], uncertainties=[0.1, 0.9],
        duration_sec=30.0, strict_overlap_penalty=0.8,
    )
    assert chosen_bef[1] == pytest.approx((11.0, 15.0))
    chosen_sim, _ = decode_multicandidate_chain_dp(
        cands, quals, relations_to_prev=["start", "simultaneous"], uncertainties=[0.1, 0.9],
        duration_sec=30.0, strict_overlap_penalty=0.8,
    )
    assert chosen_sim[1] == pytest.approx((8.0, 15.0))

    # Sinkhorn OT alignment test
    ts = np.linspace(1.0, 59.0, 24)
    sim = np.zeros((2, 24), dtype=np.float64)
    sim[0, 2:8] = 1.0
    sim[1, 14:20] = 1.0
    plan, ot_spans = compute_event_frame_ot_alignment(sim, ts, duration_sec=60.0)
    assert plan.shape == (2, 24)
    assert np.all(plan >= 0.0)
    assert len(ot_spans) == 2
    assert ot_spans[0][1] <= ot_spans[1][0] + 1.0
