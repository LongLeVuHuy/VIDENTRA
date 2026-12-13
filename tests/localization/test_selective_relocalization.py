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
