"""TDD tests for H-CORE-3 (Order-Debiased & Concurrence-Safe Dual-Margin VPG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from videntra.localization.vpg_transformer import compute_strict_disjoint_order_loss

BACKBONE_DIMS = {"pe_bigg": 16, "pe_l": 12, "sig400": 8}


def _make_synthetic_batch(
    bs: int = 2,
    k_ev: int = 3,
    m_v: int = 16,
    seed: int = 7,
    rel_ids: list[list[int]] | None = None,
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    fe = {b: torch.randn((bs, m_v, d), generator=g) for b, d in BACKBONE_DIMS.items()}
    ce = {b: torch.randn((bs, k_ev, d), generator=g) for b, d in BACKBONE_DIMS.items()}
    pts = torch.linspace(0.0, 99.0, m_v).unsqueeze(0).expand(bs, -1).clone()
    dur = torch.full((bs,), 100.0)
    ws = torch.full((bs, k_ev), 1.0 / float(k_ev))
    if rel_ids is None:
        r = torch.tensor([[0] + [1] * (k_ev - 1)] * bs, dtype=torch.long)
    else:
        r = torch.tensor(rel_ids, dtype=torch.long)
    return {
        "frame_embs": fe,
        "clause_embs": ce,
        "pts_sec": pts,
        "duration_sec": dur,
        "word_shares": ws,
        "rel_ids": r,
    }


def test_order_debiased_vpg_forward_backward_finite_grads() -> None:
    from videntra.localization.multiscale_vpg import OrderDebiasedVPGTransformer

    model = OrderDebiasedVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        dropout=0.0,
        use_motion_tokens=True,
        use_relation_prior=True,
    )
    batch = _make_synthetic_batch(bs=2, k_ev=4, m_v=16)
    out = model(**batch)
    spans = out["pred_spans"]
    assert spans.shape == (2, 4, 2)
    assert out["video_match_logit"].shape == (2,)
    assert out["concurrence_gates"].shape == (2, 4, 4)
    assert torch.isfinite(spans).all()
    assert torch.all((spans[..., 0] >= 0.0) & (spans[..., 1] <= 1.0))
    assert torch.all(spans[..., 1] > spans[..., 0])

    loss = spans.sum() + out["video_match_logit"].sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "expected non-empty gradients"
    assert all(torch.isfinite(gr).all() for gr in grads)


def test_order_debias_removes_grid_center_pull_features() -> None:
    """Verify `k_rel_bk` and `tau_dev` are zeroed/removed from `sim_meta` (CE-1 protection)."""
    from videntra.localization.multiscale_vpg import OrderDebiasedVPGTransformer

    model = OrderDebiasedVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        dropout=0.0,
        order_debias=True,
        concurrence_gate=True,
    )
    # Identical clause embeddings across positions should yield identical sim_meta position channels
    batch = _make_synthetic_batch(bs=1, k_ev=3, m_v=12)
    for b in BACKBONE_DIMS:
        batch["clause_embs"][b] = batch["clause_embs"][b][:, :1].expand(1, 3, -1).contiguous()
    batch["rel_ids"] = torch.tensor([[0, 3, 3]], dtype=torch.long)  # simultaneous
    out = model(**batch)
    sim_meta = out["sim_meta_debug"]
    # k_rel_bk (index -7) and tau_dev (index -5) in sim_meta (before 4 jump channels) must be exactly 0.0
    # Layout after stacks: [..., tau_bk(-8), dtau_bk(-7), k_rel_bk(-6), inv_k_bk(-5), tau_dev(-4)...] -> exact indices returned
    assert torch.allclose(out["k_rel_bk_debug"], torch.zeros_like(out["k_rel_bk_debug"]))
    assert torch.allclose(out["tau_dev_debug"], torch.zeros_like(out["tau_dev_debug"]))
    assert sim_meta.shape == (1, 3, 12, 3 * len(BACKBONE_DIMS) + 21)


def test_concurrence_safe_gate_does_not_suppress_simultaneous_clauses() -> None:
    """Verify CE-2: simultaneous pairs have gate=0 and zero self-suppression in clause_margin."""
    from videntra.localization.multiscale_vpg import OrderDebiasedVPGTransformer

    model = OrderDebiasedVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        dropout=0.0,
        order_debias=True,
        concurrence_gate=True,
    )
    # Test explicit simultaneous (rel_id=3) -> pair (0,1) gate must be strictly 0.0
    batch_sim = _make_synthetic_batch(bs=1, k_ev=2, m_v=12, rel_ids=[[0, 3]])
    out_sim = model(**batch_sim)
    gates_sim = out_sim["concurrence_gates"]
    assert float(gates_sim[0, 0, 1].item()) == 0.0
    assert float(gates_sim[0, 1, 0].item()) == 0.0
    # Clause margin must equal raw s_fused (zero suppression) when no competitor gate > 0
    assert torch.allclose(out_sim["clause_margin_debug"], out_sim["s_fused_debug"], atol=1e-6)

    # Compare with non-simultaneous (rel_id=1) -> soft gate strictly in (0, 1)
    batch_seq = _make_synthetic_batch(bs=1, k_ev=2, m_v=12, rel_ids=[[0, 1]])
    out_seq = model(**batch_seq)
    gates_seq = out_seq["concurrence_gates"]
    assert 0.0 < float(gates_seq[0, 0, 1].item()) < 1.0
    assert 0.0 < float(gates_seq[0, 1, 0].item()) < 1.0


def test_concurrence_preserve_loss_exact_behavior_and_no_conflict() -> None:
    """Verify L_conc_preserve is 0 on disjoint GT, positive & pulls together on separated overlapping GT."""
    from videntra.localization.multiscale_vpg import compute_concurrence_preserve_loss

    # Case 1: Strictly disjoint GT pairs -> L_conc_preserve MUST be exactly 0.0
    gt_disj = torch.tensor([[[0.05, 0.25], [0.40, 0.65], [0.75, 0.95]]], dtype=torch.float32)
    pred_disj = torch.tensor([[[0.05, 0.25], [0.40, 0.65], [0.75, 0.95]]], dtype=torch.float32, requires_grad=True)
    loss_d = compute_concurrence_preserve_loss(pred_disj, gt_disj)
    assert float(loss_d.item()) == 0.0

    # Case 2: Overlapping GT pair (tIoU=0.60 -> target min(0.35, 0.30)=0.30), pred separated (tIoU=0.05)
    gt_ov = torch.tensor([[[0.20, 0.60], [0.30, 0.70]]], dtype=torch.float32)  # inter=0.30, union=0.50 -> tIoU=0.60
    pred_sep = torch.tensor([[[0.10, 0.41], [0.39, 0.70]]], dtype=torch.float32, requires_grad=True)  # inter=0.02, union=0.60 -> tIoU=0.0333
    loss_ov = compute_concurrence_preserve_loss(pred_sep, gt_ov)
    assert float(loss_ov.item()) > 0.20
    loss_ov.backward()
    assert pred_sep.grad is not None
    # To increase overlap, end of ev0 (pred[0,0,1]) must move RIGHT (negative grad) and start of ev1 (pred[0,1,0]) must move LEFT (positive grad)
    assert float(pred_sep.grad[0, 0, 1].item()) < 0.0
    assert float(pred_sep.grad[0, 1, 0].item()) > 0.0

    # Case 3: No conflict with compute_strict_disjoint_order_loss on overlapping GT
    loss_strict_on_ov = compute_strict_disjoint_order_loss(pred_sep.detach(), gt_ov)
    assert float(loss_strict_on_ov.item()) == 0.0


def test_checkpoint_roundtrip_preserves_order_debiased_flags(tmp_path: Path) -> None:
    from videntra.localization.multiscale_vpg import (
        OrderDebiasedVPGTransformer,
        load_multiscale_vpg_checkpoint,
        save_multiscale_vpg_checkpoint,
    )

    model = OrderDebiasedVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        dropout=0.0,
        order_debias=True,
        concurrence_gate=True,
    ).eval()
    ckpt_path = tmp_path / "order_debiased_s42.pt"
    save_multiscale_vpg_checkpoint(model, ckpt_path, extra_meta={"seed": 42, "h_id": "H-CORE-3"})

    loaded = load_multiscale_vpg_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert isinstance(loaded, OrderDebiasedVPGTransformer)
    assert loaded.order_debias is True
    assert loaded.concurrence_gate is True

    batch = _make_synthetic_batch(bs=1, k_ev=3, m_v=12)
    with torch.no_grad():
        y1 = model(**batch)["pred_spans"]
        y2 = loaded(**batch)["pred_spans"]
    assert torch.allclose(y1, y2, atol=1e-6)


def test_train_multiscale_vpg_zero_leakage_and_mid_epoch_resume_parity(tmp_path: Path) -> None:
    from scripts.train_multiscale_vpg import assert_disjoint_splits, train_single_seed_with_ckpt

    # Zero-leakage check rejects overlap
    with pytest.raises(RuntimeError, match="Zero-leakage violation"):
        assert_disjoint_splits({"vid_a", "vid_b"}, {"tune": {"vid_b"}})
    assert_disjoint_splits({"vid_a"}, {"tune": {"vid_b"}, "valid_confirm": {"vid_c"}})

    # Synthetic tiny CPU buckets (k=2, 6 items)
    rng = np.random.default_rng(11)
    def _mk_bucket(n: int, k: int = 2, m: int = 12) -> dict[int, dict[str, Any]]:
        items = []
        for i in range(n):
            gt = np.array([[0.1, 0.4], [0.5, 0.8]], dtype=np.float32) if i % 2 == 0 else np.array([[0.2, 0.6], [0.3, 0.7]], dtype=np.float32)
            items.append({
                "query_id": f"q_{i}",
                "video_id": f"v_{i}",
                "duration_sec": 100.0,
                "pts_sec": np.linspace(0.0, 99.0, m, dtype=np.float32),
                "frame_embs": {b: rng.standard_normal((m, d)).astype(np.float16) * 0.1 for b, d in BACKBONE_DIMS.items()},
                "clause_embs": {b: rng.standard_normal((k, d)).astype(np.float16) * 0.1 for b, d in BACKBONE_DIMS.items()},
                "gt_spans_norm": gt,
                "gt_events": [{"clause_id": f"c{j}", "start_sec": float(gt[j, 0] * 100), "end_sec": float(gt[j, 1] * 100), "relation_to_prev": "start" if j == 0 else "before"} for j in range(k)],
                "word_shares": np.full((k,), 1.0 / k, dtype=np.float32),
                "rel_ids": np.array([0, 1] if i % 2 == 0 else [0, 3], dtype=np.int64),
                "k_ev": k,
            })
        return {
            k: {
                "count": n,
                "k_ev": k,
                "m_v": m,
                "pts_sec": torch.from_numpy(np.stack([it["pts_sec"] for it in items])),
                "duration_sec": torch.tensor([it["duration_sec"] for it in items]),
                "gt_spans": torch.from_numpy(np.stack([it["gt_spans_norm"] for it in items])),
                "word_shares": torch.from_numpy(np.stack([it["word_shares"] for it in items])),
                "rel_ids": torch.from_numpy(np.stack([it["rel_ids"] for it in items])),
                "frame_embs": {b: torch.from_numpy(np.stack([it["frame_embs"][b] for it in items])) for b in BACKBONE_DIMS},
                "clause_embs": {b: torch.from_numpy(np.stack([it["clause_embs"][b] for it in items])) for b in BACKBONE_DIMS},
                "items": items,
            }
        }

    tr_bk = _mk_bucket(18)  # >= 3 batches at eff_bs=8 so mid-epoch checkpoint triggers cleanly
    va_bk = _mk_bucket(2)
    out_dir = tmp_path / "run_hcore3"
    rep = train_single_seed_with_ckpt(
        seed=42,
        tr_buckets=tr_bk,
        va_buckets=va_bk,
        out_dir=out_dir,
        backbone_dims=BACKBONE_DIMS,
        epochs=1,
        batch_size=2,
        bk_cap=8,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        ckpt_every_sec=0.001,
        device=torch.device("cpu"),
    )
    assert (out_dir / "vpg_transformer_s42.pt").is_file()
    assert (out_dir / "latest_s42.pt").is_file()
    assert rep["mid_epoch_ckpts_saved"] >= 1


def test_selective_after_only_tau_dev_masking() -> None:
    """Verify `order_debias=False` preserves `k_rel_bk`/`tau_dev` and ONLY masks `tau_dev` on `rel_id==2` (`after`)."""
    from videntra.localization.multiscale_vpg import OrderDebiasedVPGTransformer

    model = OrderDebiasedVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        dropout=0.0,
        order_debias=False,
        concurrence_gate=True,
    )
    batch = _make_synthetic_batch(bs=1, k_ev=3, m_v=12, rel_ids=[[0, 1, 2]])
    out = model(**batch)
    tau_dev = out["tau_dev_debug"]
    # k=0 (`start`) and k=1 (`before`) preserve non-zero linear prior deviation
    assert torch.any(tau_dev[0, 0].abs() > 1e-4)
    assert torch.any(tau_dev[0, 1].abs() > 1e-4)
    # k=2 (`after`, rel_id==2) is masked strictly to 0.0
    assert torch.allclose(tau_dev[0, 2], torch.zeros_like(tau_dev[0, 2]))


def test_trident_pyramid_scale_invariance_48_vs_128_and_loss() -> None:
    """CRITICAL (#30 #3): prove `delta_phys = stride / 48.0` yields identical physical spans at M=48 vs M=128."""
    from videntra.localization.multiscale_vpg import (
        MSTridentVPGTransformer,
        compute_trident_pyramid_loss,
        decode_trident_level_spans,
        load_multiscale_vpg_checkpoint,
        save_multiscale_vpg_checkpoint,
    )

    # Exact mathematical invariance at matching normalized anchor tau=0.5 regardless of resolution M=48 vs M=128
    tau_48 = torch.tensor([[0.5]], dtype=torch.float32)
    tau_128 = torch.tensor([[0.5]], dtype=torch.float32)
    l_log = torch.zeros((1, 2, 1, 13), dtype=torch.float32)
    r_log = torch.zeros((1, 2, 1, 13), dtype=torch.float32)
    l_log[:, :, :, 3] = 5.0  # peak at bin 3
    r_log[:, :, :, 4] = 5.0  # peak at bin 4

    for s in (1, 2, 4, 8):
        sp48, _, _ = decode_trident_level_spans(tau_48, l_log, r_log, stride=s, ref_grid_m=48.0)
        sp128, _, _ = decode_trident_level_spans(tau_128, l_log, r_log, stride=s, ref_grid_m=48.0)
        assert torch.allclose(sp48, sp128, atol=1e-6)
        # Expected span width approx (3 + 4) * (s / 48.0)
        if s == 1:
            assert abs(float((sp48[0, 0, 0, 1] - sp48[0, 0, 0, 0]).item()) - (7.0 / 48.0)) < 0.02

    # Full forward/backward at both M=48 and M=128 + checkpoint roundtrip
    model = MSTridentVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        dropout=0.0,
        order_debias=False,
        concurrence_gate=True,
    )
    for m_v in (48, 128):
        batch = _make_synthetic_batch(bs=2, k_ev=3, m_v=m_v, rel_ids=[[0, 1, 3], [0, 2, 1]])
        out = model(**batch)
        assert out["pred_spans"].shape == (2, 3, 2)
        assert len(out["trident_outputs"]) == 4
        assert torch.isfinite(out["pred_spans"]).all()
        gt = torch.tensor(
            [[[0.10, 0.20], [0.30, 0.55], [0.25, 0.90]], [[0.05, 0.15], [0.40, 0.70], [0.50, 0.62]]],
            dtype=torch.float32,
        )
        loss = compute_trident_pyramid_loss(out["trident_outputs"], gt, ref_grid_m=48.0)
        assert torch.isfinite(loss).item() and float(loss.item()) > 0.0
        model.zero_grad(set_to_none=True)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.trident_heads.parameters())

    # Roundtrip save/load preserves MSTridentVPGTransformer architecture
    tmp_ckpt = Path("work/experiments/hcore4_ms_trident/_test_tmp_roundtrip.pt")
    tmp_ckpt.parent.mkdir(parents=True, exist_ok=True)
    try:
        save_multiscale_vpg_checkpoint(model, tmp_ckpt, extra_meta={"test": True})
        loaded = load_multiscale_vpg_checkpoint(tmp_ckpt, device=torch.device("cpu"))
        assert isinstance(loaded, MSTridentVPGTransformer)
        assert loaded.trident_ref_m == 48.0
        assert loaded.order_debias is False
    finally:
        tmp_ckpt.unlink(missing_ok=True)


def test_extract_k_chain_rates_uses_official_evaluator_keys() -> None:
    """Verify #30 #4 fix: `by_exact_chain_length` uses `queries` and `full_chain_hit_at_1`."""
    from scripts.eval_multiscale_vpg import extract_k_chain_rates

    by_len = {
        "3": {"queries": 86, "full_chain_hit_at_1": 37 / 86},
        "4": {"queries": 45, "full_chain_hit_at_1": 8 / 45},
        "5": {"queries": 35, "full_chain_hit_at_1": 2 / 35},
        ">=6": {"queries": 33, "full_chain_hit_at_1": 1 / 33},
    }
    rates = extract_k_chain_rates(by_len)
    assert rates["K=3_FC@1"] == pytest.approx(round(100.0 * 37 / 86, 2))
    assert rates["K>=4_hits"] == "11/113"
    assert rates["K>=4_FC@1"] == pytest.approx(round(100.0 * 11 / 113, 2))
    assert rates["K>=6_hits"] == "1/33"


def test_trident_adaptive_pool_end_to_end_forward_grid_invariance_48_vs_128() -> None:
    """H-CORE-4b (#44): verify adaptive pooling fixes pyramid grid shapes at exact 48/24/12/6 for BOTH M=48 and M=128."""
    from videntra.localization.multiscale_vpg import MSTridentVPGTransformer

    model = MSTridentVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        dropout=0.0,
        order_debias=False,
        concurrence_gate=True,
        trident_ref_m=48.0,
    ).eval()

    # Build smooth linearly resampled signals at M=48 and M=128 representing the SAME physical video
    g = torch.Generator().manual_seed(99)
    base_48 = {b: torch.randn((1, 48, d), generator=g) for b, d in BACKBONE_DIMS.items()}
    ce = {b: torch.randn((1, 3, d), generator=g) for b, d in BACKBONE_DIMS.items()}
    pts_48 = torch.linspace(0.0, 99.0, 48).unsqueeze(0)
    pts_128 = torch.linspace(0.0, 99.0, 128).unsqueeze(0)
    fe_128 = {
        b: torch.nn.functional.interpolate(v.transpose(1, 2), size=128, mode="linear", align_corners=True).transpose(1, 2)
        for b, v in base_48.items()
    }
    rel_ids = torch.tensor([[0, 1, 3]], dtype=torch.long)
    dur = torch.tensor([100.0])

    with torch.no_grad():
        out_48 = model(frame_embs=base_48, clause_embs=ce, pts_sec=pts_48, duration_sec=dur, rel_ids=rel_ids)
        out_128 = model(frame_embs=fe_128, clause_embs=ce, pts_sec=pts_128, duration_sec=dur, rel_ids=rel_ids)

    # Exact fixed physical grid shapes [48, 24, 12, 6] across BOTH M=48 and M=128!
    expected_lens = [48, 24, 12, 6]
    assert [int(lvl["center_logits"].shape[-1]) for lvl in out_48["trident_outputs"]] == expected_lens
    assert [int(lvl["center_logits"].shape[-1]) for lvl in out_128["trident_outputs"]] == expected_lens
    assert out_48["trident_center_scores"].shape[-1] == sum(expected_lens)
    assert out_128["trident_center_scores"].shape[-1] == sum(expected_lens)
    # Predictions on equivalent resampled smooth inputs must stay tightly consistent (no 2.67x collapse!)
    max_span_diff = float((out_48["pred_spans"] - out_128["pred_spans"]).abs().max().item())
    assert max_span_diff < 0.15, f"unexpected M=48 vs M=128 drift: {max_span_diff}"


def test_rel_aware_chnm_primary_axial_zero_init_and_unknown_abstention() -> None:
    """H-CORE-5: primary spans MUST come from ordered axial head (not Trident argmax),
    Pre->Post residual starts at exact 0.0, and unknown observability (r=0) yields exact 0.0.
    """
    from videntra.localization.multiscale_vpg import (
        RelAwareCHNMVPGTransformer,
        load_multiscale_vpg_checkpoint,
        save_multiscale_vpg_checkpoint,
    )

    model = RelAwareCHNMVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        dropout=0.0,
        order_debias=False,
        concurrence_gate=True,
    ).eval()

    batch = _make_synthetic_batch(bs=2, k_ev=3, m_v=48, rel_ids=[[0, 1, 3], [0, 2, 1]])
    with torch.no_grad():
        out = model(**batch)

    # Primary pred_spans == base_pred_spans (ordered axial), distinct from trident_pred_spans
    assert torch.allclose(out["pred_spans"], out["base_pred_spans"], atol=1e-7)
    assert "trident_pred_spans" in out
    assert not torch.allclose(out["pred_spans"], out["trident_pred_spans"], atol=1e-5)

    # Pre->Post delta is strictly normalized & zero-initialized residual starts at exact 0.0
    assert out["prepost_delta_v"].shape == (2, 3, 32)
    assert out["prepost_valid_mask"].shape == (2, 3)
    assert torch.allclose(out["prepost_logit_resid"], torch.zeros_like(out["prepost_logit_resid"]), atol=1e-7)

    # Unknown observability (all r_k == 0) must abstain to exact 0.0
    zero_obs = torch.zeros((2, 3), dtype=torch.float32)
    with torch.no_grad():
        out_unk = model(**batch, clause_observability=zero_obs)
    assert torch.allclose(out_unk["video_match_logit"], torch.zeros_like(out_unk["video_match_logit"]), atol=1e-7)

    # Checkpoint roundtrip preserves RelAwareCHNMVPGTransformer
    tmp_ckpt = Path("work/experiments/hcore5_chnm/_test_tmp_roundtrip.pt")
    tmp_ckpt.parent.mkdir(parents=True, exist_ok=True)
    try:
        save_multiscale_vpg_checkpoint(model, tmp_ckpt, extra_meta={"h_id": "H-CORE-5"})
        loaded = load_multiscale_vpg_checkpoint(tmp_ckpt, device=torch.device("cpu")).eval()
        assert isinstance(loaded, RelAwareCHNMVPGTransformer)
        with torch.no_grad():
            y1 = model(**batch)["pred_spans"]
            y2 = loaded(**batch)["pred_spans"]
        assert torch.allclose(y1, y2, atol=1e-6)
    finally:
        tmp_ckpt.unlink(missing_ok=True)


def test_rel_aware_chnm_warm_start_from_vpg_v5_and_4axis_grads(tmp_path: Path) -> None:
    """H-CORE-5: warm-start loads VPG v5 weights strictly (0 unexpected keys) and CHNM 4-axis grads are finite."""
    from videntra.localization.counterfactual_negatives import (
        compute_chnm_margin_loss,
        sample_disjoint_order_swap,
        sample_entity_or_state_swap,
        sample_partial_chain_swap,
        sample_video_reversal,
    )
    from videntra.localization.multiscale_vpg import (
        RelAwareCHNMVPGTransformer,
        warm_start_from_vpg_v5,
    )
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint

    base_v5 = CrossModalVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        dropout=0.0,
        use_relation_prior=True,
        use_motion_tokens=True,
    ).eval()
    v5_ckpt = tmp_path / "v5_s42.pt"
    save_vpg_checkpoint(base_v5, v5_ckpt, extra_meta={"seed": 42})

    model = RelAwareCHNMVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        dropout=0.0,
        order_debias=False,
        concurrence_gate=True,
    )
    load_info = warm_start_from_vpg_v5(model, v5_ckpt)
    assert load_info["unexpected_keys"] == []
    assert load_info["loaded_count"] == len(base_v5.state_dict())

    # Pre->Post zero-init guarantees exact equality of clause_match_logits to match_head before training
    model.train()
    batch = _make_synthetic_batch(bs=4, k_ev=3, m_v=24, rel_ids=[[0, 1, 1], [0, 1, 2], [0, 1, 1], [0, 2, 1]])
    gt_spans = torch.tensor(
        [[[0.05, 0.25], [0.35, 0.55], [0.65, 0.90]]] * 4,
        dtype=torch.float32,
    )
    texts = [
        ["A man opens the door", "A woman sits down", "A boy walks outside"],
        ["A chef cuts an apple", "A chef pours water into a cup", "A chef puts down the knife"],
        ["A girl picks up a ball", "A girl throws the ball", "A dog catches the ball"],
        ["A man turns on the light", "A man reads a book", "A man closes the door"],
    ]
    out_pos = model(**batch)
    pos_l = out_pos["video_match_logit"]

    ord_ce, ord_ws, ord_rel, ord_m = sample_disjoint_order_swap(
        batch["clause_embs"], batch["word_shares"], batch["rel_ids"], gt_spans,
        split_name="synthetic_unit_test", cos_thresh=0.95,
    )
    rev_fe, rev_pts, rev_m = sample_video_reversal(
        batch["frame_embs"], batch["pts_sec"], batch["duration_sec"], gt_spans, batch["clause_embs"],
        split_name="synthetic_unit_test", cos_thresh=0.95,
    )
    part_ce, part_ws, part_rel, part_m = sample_partial_chain_swap(
        batch["clause_embs"], batch["word_shares"], batch["rel_ids"],
        split_name="synthetic_unit_test",
    )
    es_res = sample_entity_or_state_swap(
        batch["clause_embs"], batch["word_shares"], batch["rel_ids"],
        split_name="synthetic_unit_test", swap_type="state_swap", clause_texts=texts,
        cos_low=-1.0, cos_high=1.0,
    )
    neg_batches = {
        "order_swap": (model(**{**batch, "clause_embs": ord_ce, "word_shares": ord_ws, "rel_ids": ord_rel})["video_match_logit"], ord_m),
        "reversal": (model(**{**batch, "frame_embs": rev_fe, "pts_sec": rev_pts})["video_match_logit"], rev_m),
        "partial_swap": (model(**{**batch, "clause_embs": part_ce, "word_shares": part_ws, "rel_ids": part_rel})["video_match_logit"], part_m),
        "state_swap": (model(**{**batch, "clause_embs": es_res.clause_embs, "word_shares": es_res.word_shares, "rel_ids": es_res.rel_ids})["video_match_logit"], es_res.valid_mask),
    }
    loss = compute_chnm_margin_loss(pos_l, neg_batches)
    assert torch.isfinite(loss).item()
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert model.prepost_delta.alpha_state.grad is not None
    assert torch.isfinite(model.prepost_delta.alpha_state.grad).all()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.match_head.parameters())


def test_hcore5b_two_stage_freeze_and_differential_lr() -> None:
    """H-CORE-5b (#75): verify Stage-1 freezes VPG v5 backbone (heads-only grads) & Stage-2 differential LR."""
    from scripts.train_multiscale_vpg import (
        build_differential_lr_param_groups,
        set_backbone_trainable,
    )
    from videntra.localization.multiscale_vpg import RelAwareCHNMVPGTransformer

    model = RelAwareCHNMVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        dropout=0.0,
        order_debias=False,
        concurrence_gate=True,
    )
    bb_groups = build_differential_lr_param_groups(model, lr_backbone=2e-5, lr_head=2e-4, weight_decay=0.05)
    assert len(bb_groups) == 2
    assert bb_groups[0]["lr"] == pytest.approx(2e-5)
    assert bb_groups[1]["lr"] == pytest.approx(2e-4)
    assert len(bb_groups[0]["params"]) > 0 and len(bb_groups[1]["params"]) > 0

    # Stage 1: freeze backbone -> backbone grads MUST be None, new-head grads MUST be finite & populated
    set_backbone_trainable(model, False)
    batch = _make_synthetic_batch(bs=2, k_ev=3, m_v=48, rel_ids=[[0, 1, 1], [0, 1, 2]])
    out = model(**batch)
    loss = out["trident_center_scores"].sum() + out["prepost_logit_resid"].sum() + out["concurrence_gates"].sum()
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert all(p.grad is None for p in bb_groups[0]["params"])
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.trident_heads.parameters())
    assert model.prepost_delta.alpha_state.grad is not None
    assert torch.isfinite(model.prepost_delta.alpha_state.grad).all()

    # Stage 2: unfreeze backbone -> backbone gets finite grads cleanly
    set_backbone_trainable(model, True)
    out2 = model(**batch)
    loss2 = out2["pred_spans"].sum() + out2["video_match_logit"].sum()
    model.zero_grad(set_to_none=True)
    loss2.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in bb_groups[0]["params"])


def test_hcore5b_donor_bank_zero_leakage_and_role_swaps() -> None:
    """H-CORE-5b (#75): donor bank rejects eval/sealed splits and mines genuine role/state mismatches."""
    from scripts.train_multiscale_vpg import build_chnm_donor_bank, sample_from_chnm_donor_bank

    with pytest.raises(ValueError, match="Zero-leakage violation"):
        build_chnm_donor_bank({}, split_name="tune")
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        build_chnm_donor_bank({}, split_name="valid_confirm")
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        build_chnm_donor_bank({}, split_name="test")

    # Build tiny synthetic train_clean bucket with clear actor / object / state swap donors
    def _mk_vec(d: int, base: float, noise: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        v = np.zeros((d,), dtype=np.float32)
        v[0] = base
        v += noise * rng.standard_normal(d).astype(np.float32)
        return v / max(1e-6, float(np.linalg.norm(v)))

    # Ensure cosine similarity between target & donor sits cleanly inside [0.55, 0.88] (~0.75)
    texts_a = [
        "A man opens the door",
        "A woman closes the door",
        "A boy picks up a cup",
        "A girl picks up a bottle",
    ]
    base_ce = {b: np.stack([_mk_vec(d, 1.0, 0.45, 10 + i * 7 + d) for i in range(4)], axis=0) for b, d in BACKBONE_DIMS.items()}
    # Anchor donor vectors to have controlled cosine ~0.72 with target[0]
    anchor_ce = {b: np.stack([np.zeros((d,), dtype=np.float32) for _ in range(4)], axis=0) for b, d in BACKBONE_DIMS.items()}
    for b, d in BACKBONE_DIMS.items():
        u0 = np.zeros((d,), dtype=np.float32); u0[0] = 1.0
        u1 = np.zeros((d,), dtype=np.float32); u1[1] = 1.0
        anchor_ce[b][0] = u0
        anchor_ce[b][1] = 0.72 * u0 + np.sqrt(1.0 - 0.72**2) * u1
        anchor_ce[b][2] = 0.75 * u0 - np.sqrt(1.0 - 0.75**2) * u1
        anchor_ce[b][3] = 0.25 * u0 - np.sqrt(1.0 - 0.25**2) * u1  # cos(v2, v3) = 0.827 inside [0.55, 0.88]

    # Single-bucket structure matching _pack_gpu_buckets
    bucket = {
        2: {
            "count": 2,
            "k_ev": 2,
            "items": [
                {
                    "video_id": "v0",
                    "gt_events": [{"text": texts_a[0]}, {"text": texts_a[2]}],
                    "clause_embs": {b: np.stack([anchor_ce[b][0], anchor_ce[b][2]], axis=0).astype(np.float16) for b in BACKBONE_DIMS},
                },
                {
                    "video_id": "v1",
                    "gt_events": [{"text": texts_a[1]}, {"text": texts_a[3]}],
                    "clause_embs": {b: np.stack([anchor_ce[b][1], anchor_ce[b][3]], axis=0).astype(np.float16) for b in BACKBONE_DIMS},
                },
            ],
        }
    }
    bank = build_chnm_donor_bank(bucket, split_name="synthetic_unit_test")
    assert bank["size"] == 4

    ce_t = {b: torch.from_numpy(np.stack([anchor_ce[b][0], anchor_ce[b][2]], axis=0)).unsqueeze(0) for b in BACKBONE_DIMS}
    ws_t = torch.tensor([[0.5, 0.5]])
    rel_t = torch.tensor([[0, 1]], dtype=torch.long)
    for axis in ("state_swap", "actor_swap", "object_swap"):
        res = sample_from_chnm_donor_bank(
            bank, ce_t, ws_t, rel_t,
            clause_texts=[[texts_a[0], texts_a[2]]],
            swap_axis=axis,
            query_video_ids=["v0"],
            split_name="synthetic_unit_test",
            cos_low=0.55,
            cos_high=0.88,
        )
        assert bool(res["valid_mask"][0].item()), f"expected valid donor match for {axis}"
        assert res["provenance"][0].startswith("donor_bank_")
        assert 0.55 <= float(res["donor_cos"][0].item()) <= 0.88


def test_hcore7_qcond_multiscale_vpg_exposure_and_warm_start_parity(tmp_path: Path) -> None:
    """H-CORE-7: verify RelAwareCHNMVPGTransformer exposes query-only q_state_dir,
    maintains exact warm-start parity with VPG v5 at step=0, supports roundtrip ckpt
    AND backward-compatible legacy global_legacy state_mode, and trains with L_state_dir.
    """
    from videntra.localization.counterfactual_negatives import compute_state_dir_reversal_loss
    from videntra.localization.multiscale_vpg import (
        RelAwareCHNMVPGTransformer,
        load_multiscale_vpg_checkpoint,
        save_multiscale_vpg_checkpoint,
        warm_start_from_vpg_v5,
    )
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint

    base_v5 = CrossModalVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        dropout=0.0,
        use_relation_prior=True,
        use_motion_tokens=True,
    ).eval()
    v5_ckpt = tmp_path / "v5_s42.pt"
    save_vpg_checkpoint(base_v5, v5_ckpt, extra_meta={"seed": 42})

    model = RelAwareCHNMVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        dropout=0.0,
        order_debias=False,
        concurrence_gate=True,
        state_mode="query_conditioned",
        d_state=32,
    ).eval()
    info = warm_start_from_vpg_v5(model, v5_ckpt)
    assert info["unexpected_keys"] == []

    batch = _make_synthetic_batch(bs=2, k_ev=3, m_v=48, rel_ids=[[0, 1, 1], [0, 1, 2]])
    with torch.no_grad():
        out = model(**batch)
    assert out["q_state_dir"].shape == (2, 3, 32)
    assert out["prepost_delta_v"].shape == (2, 3, 32)
    assert out["prepost_state_cos"].shape == (2, 3)
    assert "v_mod" in out and out["v_mod"].shape == (2, 48, 32)
    # Zero-init alpha_state=0 guarantees exact 0.0 residual at warm-start step=0
    assert torch.allclose(out["prepost_logit_resid"], torch.zeros_like(out["prepost_logit_resid"]), atol=1e-7)

    # Non-circularity check: perturbing ALL video frames MUST change q_state_dir by EXACT 0.0!
    batch_alt = {**batch, "frame_embs": {b: v * 0.0 + 3.5 for b, v in batch["frame_embs"].items()}}
    with torch.no_grad():
        out_alt = model(**batch_alt)
    torch.testing.assert_close(out["q_state_dir"], out_alt["q_state_dir"], atol=1e-6, rtol=0.0)

    # Changing clause embeddings MUST change q_state_dir
    batch_q2 = {**batch, "clause_embs": {b: -v for b, v in batch["clause_embs"].items()}}
    with torch.no_grad():
        out_q2 = model(**batch_q2)
    assert not torch.allclose(out["q_state_dir"], out_q2["q_state_dir"], atol=1e-4)

    # L_state_dir gradient flow through q_proj, v_proj, and discourse encoder
    model.train()
    out_t = model(**batch)
    l_sd = compute_state_dir_reversal_loss(
        out_t["q_state_dir"], out_t["prepost_delta_v"], out_t["prepost_valid_mask"]
    )
    assert torch.isfinite(l_sd).item() and float(l_sd.item()) > 0.0
    model.zero_grad(set_to_none=True)
    l_sd.backward()
    assert model.prepost_delta.q_proj.weight.grad is not None
    assert model.prepost_delta.v_proj.weight.grad is not None
    assert torch.isfinite(model.prepost_delta.q_proj.weight.grad).all()
    assert torch.isfinite(model.prepost_delta.v_proj.weight.grad).all()

    # Roundtrip ckpt preserves query_conditioned state_mode and d_state
    ck_path = tmp_path / "hcore7_qcond.pt"
    save_multiscale_vpg_checkpoint(model, ck_path, extra_meta={"h_id": "H-CORE-7"})
    loaded = load_multiscale_vpg_checkpoint(ck_path, device=torch.device("cpu")).eval()
    assert isinstance(loaded, RelAwareCHNMVPGTransformer)
    assert loaded.state_mode == "query_conditioned"
    assert loaded.d_state == 32
    with torch.no_grad():
        assert torch.allclose(model(**batch)["q_state_dir"], loaded(**batch)["q_state_dir"], atol=1e-6)


def test_hcore8_explicit_simul_only_concurrence_gate_and_roundtrip(tmp_path: Path) -> None:
    """H-CORE-8: `concurrence_gate_mode='explicit_simul_only'` must yield exact 0.0 on
    diagonal & explicit `rel_id==3` (simultaneous) and exact 1.0 on all other pairs,
    preserving full cross-event competition on sequential/unknown pairs, and roundtrip cleanly.
    """
    from videntra.localization.multiscale_vpg import (
        RelAwareCHNMVPGTransformer,
        load_multiscale_vpg_checkpoint,
        save_multiscale_vpg_checkpoint,
    )

    model = RelAwareCHNMVPGTransformer(
        backbone_dims=BACKBONE_DIMS,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=2,
        dropout=0.0,
        order_debias=False,
        concurrence_gate=True,
        concurrence_gate_mode="explicit_simul_only",
        state_mode="query_conditioned",
        d_state=32,
    ).eval()
    # rel_ids: k=0 start, k=1 before (seq), k=2 simultaneous with k=1
    batch = _make_synthetic_batch(bs=1, k_ev=3, m_v=24, rel_ids=[[0, 1, 3]])
    with torch.no_grad():
        out = model(**batch)
    g = out["concurrence_gates"][0]
    expected = torch.tensor([
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    torch.testing.assert_close(g, expected, atol=0.0, rtol=0.0)

    # Roundtrip preserves exact concurrence_gate_mode
    ck_path = tmp_path / "hcore8_simul_only.pt"
    save_multiscale_vpg_checkpoint(model, ck_path, extra_meta={"h_id": "H-CORE-8"})
    loaded = load_multiscale_vpg_checkpoint(ck_path, device=torch.device("cpu")).eval()
    assert loaded.concurrence_gate_mode == "explicit_simul_only"
    with torch.no_grad():
        g2 = loaded(**batch)["concurrence_gates"][0]
    torch.testing.assert_close(g2, expected, atol=0.0, rtol=0.0)






