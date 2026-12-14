"""Tests for CrossModalVPGTransformer, losses, order projection, and JointVPGTransformerGrounder."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from videntra.localization.vpg_transformer import (
    CrossModalVPGTransformer,
    JointVPGTransformerGrounder,
    compute_1d_giou_loss,
    compute_order_margin_loss,
    compute_worst_clause_chain_loss,
    enforce_monotonic_start_order,
    load_vpg_checkpoint,
    save_vpg_checkpoint,
)


def _make_synthetic_inputs(
    *,
    k_events: int,
    m_frames: int,
    backbone_dims: dict[str, int],
    seed: int = 123,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    dur = 120.0
    pts = np.linspace(1.0, dur - 1.0, m_frames, dtype=np.float32)
    frame_embs: dict[str, torch.Tensor] = {}
    clause_embs: dict[str, torch.Tensor] = {}
    for b, dim in backbone_dims.items():
        fe = rng.standard_normal((m_frames, dim)).astype(np.float32)
        fe /= np.maximum(1e-6, np.linalg.norm(fe, axis=-1, keepdims=True))
        ce = rng.standard_normal((k_events, dim)).astype(np.float32)
        ce /= np.maximum(1e-6, np.linalg.norm(ce, axis=-1, keepdims=True))
        frame_embs[b] = torch.from_numpy(fe).unsqueeze(0)  # (1, M, D)
        clause_embs[b] = torch.from_numpy(ce).unsqueeze(0)  # (1, K, D)
    return {
        "frame_embs": frame_embs,
        "clause_embs": clause_embs,
        "pts_sec": torch.from_numpy(pts).unsqueeze(0),
        "duration_sec": torch.tensor([dur], dtype=torch.float32),
        "word_shares": torch.full((1, k_events), 1.0 / float(k_events), dtype=torch.float32),
        "rel_ids": torch.zeros((1, k_events), dtype=torch.long),
    }


@pytest.mark.parametrize("k_events", [2, 3, 5, 8])
@pytest.mark.parametrize("m_frames", [32, 48, 128])
def test_vpg_transformer_forward_backward_variable_k_and_m(k_events: int, m_frames: int) -> None:
    dims = {"pe_bigg": 1280, "pe_l": 1024, "sig400": 1152}
    model = CrossModalVPGTransformer(backbone_dims=dims, d_model=128, n_heads=4, n_dec_layers=2)
    batch = _make_synthetic_inputs(k_events=k_events, m_frames=m_frames, backbone_dims=dims)
    out = model(
        frame_embs=batch["frame_embs"],
        clause_embs=batch["clause_embs"],
        pts_sec=batch["pts_sec"],
        duration_sec=batch["duration_sec"],
        word_shares=batch["word_shares"],
        rel_ids=batch["rel_ids"],
    )
    pred_spans = out["pred_spans"]  # (1, K, 2) normalized [0, 1]
    assert pred_spans.shape == (1, k_events, 2)
    assert out["p_start"].shape == (1, k_events, m_frames)
    assert out["p_end"].shape == (1, k_events, m_frames)
    assert out["video_match_logit"].shape == (1,)
    assert torch.all(pred_spans >= 0.0)
    assert torch.all(pred_spans <= 1.0)
    assert torch.all(pred_spans[:, :, 1] > pred_spans[:, :, 0])

    loss = pred_spans.sum() + out["video_match_logit"].sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0


def test_vpg_transformer_supports_single_backbone_768d() -> None:
    dims = {"siglip2_base": 768}
    model = CrossModalVPGTransformer(backbone_dims=dims, d_model=128, n_heads=4, n_dec_layers=2)
    batch = _make_synthetic_inputs(k_events=4, m_frames=64, backbone_dims=dims)
    out = model(
        frame_embs=batch["frame_embs"],
        clause_embs=batch["clause_embs"],
        pts_sec=batch["pts_sec"],
        duration_sec=batch["duration_sec"],
    )
    assert out["pred_spans"].shape == (1, 4, 2)
    assert out["inside_logits"].shape == (1, 4, 64)
    assert torch.isfinite(out["video_match_logit"]).all()
    tiou_2d, p05_2d, ta, tb = model.predict_2d_span_maps(out["grid"], out["tau"])
    assert tiou_2d.shape == (1, 4, len(ta))
    assert p05_2d.shape == (1, 4, len(tb))


def test_1d_giou_and_worst_clause_chain_and_order_losses() -> None:
    gt = torch.tensor([[[0.10, 0.30], [0.35, 0.65], [0.70, 0.90]]], dtype=torch.float32)
    # Exact match -> GIoU loss == 0
    l_exact, iou_exact = compute_1d_giou_loss(gt, gt)
    assert pytest.approx(float(l_exact.item()), abs=1e-5) == 0.0
    assert torch.allclose(iou_exact, torch.ones_like(iou_exact), atol=1e-5)

    # Disjoint -> GIoU loss > 1.0
    disjoint = torch.tensor([[[0.75, 0.95], [0.05, 0.15], [0.20, 0.30]]], dtype=torch.float32)
    l_disj, _ = compute_1d_giou_loss(disjoint, gt)
    assert float(l_disj.item()) > 1.0

    # Worst-clause loss concentrates gradient on the weakest clause
    pred_mixed = torch.tensor([[[0.10, 0.30], [0.35, 0.65], [0.00, 0.20]]], dtype=torch.float32, requires_grad=True)
    l_chain = compute_worst_clause_chain_loss(pred_mixed, gt, tau=8.0)
    l_chain.backward()
    g_norms = pred_mixed.grad[0].abs().sum(dim=-1)
    assert g_norms[2] > g_norms[0] * 3.0
    assert g_norms[2] > g_norms[1] * 3.0

    # Order margin loss: penalizes reversed non-overlapping pairs, ignores valid overlap pairs
    gt_with_overlap = torch.tensor([[[0.10, 0.45], [0.30, 0.60], [0.65, 0.90]]], dtype=torch.float32)
    pred_bad_order = torch.tensor([[[0.10, 0.45], [0.55, 0.85], [0.40, 0.60]]], dtype=torch.float32)
    l_ord = compute_order_margin_loss(pred_bad_order, gt_with_overlap)
    assert float(l_ord.item()) > 0.0
    l_ord_ok = compute_order_margin_loss(gt_with_overlap, gt_with_overlap)
    assert pytest.approx(float(l_ord_ok.item()), abs=1e-6) == 0.0


def test_enforce_monotonic_start_order_preserves_valid_overlap() -> None:
    # Pair (0, 1) overlaps validly: [10, 45] and [30, 60] (s0 < s1, e0 < e1) -> unchanged
    spans_valid = np.array([[10.0, 45.0], [30.0, 60.0], [65.0, 90.0]], dtype=np.float64)
    proj_valid = enforce_monotonic_start_order(spans_valid, duration_sec=100.0)
    assert np.allclose(proj_valid, spans_valid, atol=1e-6)

    # Reversed starts [50, 70] then [30, 60] -> projected to monotonic non-decreasing starts
    spans_rev = np.array([[50.0, 70.0], [30.0, 60.0]], dtype=np.float64)
    proj_rev = enforce_monotonic_start_order(spans_rev, duration_sec=100.0)
    assert proj_rev[0, 0] <= proj_rev[1, 0] + 1e-6
    assert np.all(proj_rev[:, 1] > proj_rev[:, 0])
    assert np.all(proj_rev >= 0.0) and np.all(proj_rev <= 100.0)


def test_checkpoint_roundtrip_and_joint_grounder_localize(tmp_path: Path) -> None:
    dims = {"pe_bigg": 64, "pe_l": 48, "sig400": 32}
    model = CrossModalVPGTransformer(backbone_dims=dims, d_model=64, n_heads=4, n_dec_layers=2)
    model.eval()
    ckpt_p = tmp_path / "vpg_transformer_s42.pt"
    save_vpg_checkpoint(model, ckpt_p, extra_meta={"seed": 42})
    loaded = load_vpg_checkpoint(ckpt_p, device="cpu")
    loaded.eval()

    batch = _make_synthetic_inputs(k_events=3, m_frames=48, backbone_dims=dims, seed=7)
    with torch.no_grad():
        o1 = model(
            frame_embs=batch["frame_embs"],
            clause_embs=batch["clause_embs"],
            pts_sec=batch["pts_sec"],
            duration_sec=batch["duration_sec"],
        )
        o2 = loaded(
            frame_embs=batch["frame_embs"],
            clause_embs=batch["clause_embs"],
            pts_sec=batch["pts_sec"],
            duration_sec=batch["duration_sec"],
        )
    assert torch.allclose(o1["pred_spans"], o2["pred_spans"], atol=1e-5)

    grounder = JointVPGTransformerGrounder([loaded], device="cpu")
    ts = np.linspace(0.5, 99.5, 48, dtype=np.float64)
    res, vid_score = grounder.localize_with_score(
        timestamps_sec=ts,
        duration_sec=100.0,
        frame_embeddings_by_backbone={b: batch["frame_embs"][b][0].numpy() for b in dims},
        clause_embeddings_by_backbone={b: batch["clause_embs"][b][0].numpy() for b in dims},
        clause_ids=["e0", "e1", "e2"],
        clause_texts=["First event.", "Second event.", "Third event."],
        relations_to_prev=["start", "before", "before"],
        frame_ordinals=list(range(48)),
    )
    assert len(res.spans) == 3
    assert [sp.clause_id for sp in res.spans] == ["e0", "e1", "e2"]
    assert all(0.0 <= sp.start_sec < sp.end_sec <= 100.0 for sp in res.spans)
    assert np.isfinite(vid_score)
    assert np.isfinite(res.avg_score)


def test_v2_bottleneck_peak_window_and_multi_dir_ensemble(tmp_path: Path) -> None:
    dims = {"pe_bigg": 64, "pe_l": 48, "sig400": 32}
    model = CrossModalVPGTransformer(
        backbone_dims=dims,
        d_model=64,
        d_grid=64,
        n_heads=4,
        n_dec_layers=2,
        adapter_bottleneck=16,
        peak_window_radius=4,
        min_span_dur=0.004,
    )
    batch = _make_synthetic_inputs(k_events=5, m_frames=48, backbone_dims=dims, seed=99)
    out = model(
        frame_embs=batch["frame_embs"],
        clause_embs=batch["clause_embs"],
        pts_sec=batch["pts_sec"],
        duration_sec=batch["duration_sec"],
    )
    assert out["pred_spans"].shape == (1, 5, 2)
    assert "p_start_global" in out and "p_end_global" in out
    assert (out["p_start"] > 0).sum(dim=-1).max().item() <= 9  # radius=4 -> at most 2*4+1=9 frames

    loss = out["pred_spans"].sum() + out["video_match_logit"].sum()
    loss.backward()

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    save_vpg_checkpoint(model, dir_a / "vpg_transformer_s42.pt")
    save_vpg_checkpoint(model, dir_b / "vpg_transformer_s102.pt")
    ens = JointVPGTransformerGrounder.from_dirs([dir_a, dir_b], device="cpu")
    assert len(ens.models) == 2

    ts = np.linspace(0.5, 99.5, 48, dtype=np.float64)
    res, vid_sc, align_sc = ens.localize_with_signals(
        timestamps_sec=ts,
        duration_sec=100.0,
        frame_embeddings_by_backbone={b: batch["frame_embs"][b][0].numpy() for b in dims},
        clause_embeddings_by_backbone={b: batch["clause_embs"][b][0].numpy() for b in dims},
        clause_ids=[f"e{i}" for i in range(5)],
        clause_texts=["A.", "B.", "C.", "D.", "E."],
    )
    assert len(res.spans) == 5
    assert np.isfinite(vid_sc) and np.isfinite(align_sc)


def test_temporal_wasserstein_distance_and_reward_properties() -> None:
    from videntra.localization.vpg_transformer import (
        compute_1d_wasserstein_distance,
        compute_temporal_wasserstein_reward,
    )

    gt = torch.tensor([[[0.20, 0.50], [0.20, 0.60], [0.20, 0.40]]], dtype=torch.float32)
    # Exact match, concentric wider span (a=-0.1, b=0.1 -> W1=0.05), near disjoint vs far disjoint
    pred_exact = torch.tensor([[[0.20, 0.50], [0.10, 0.70], [0.55, 0.75]]], dtype=torch.float32, requires_grad=True)
    w_exact = compute_1d_wasserstein_distance(pred_exact, gt)
    assert torch.allclose(w_exact[0, 0], torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(w_exact[0, 1], torch.tensor(0.05), atol=1e-5)

    pred_shift = torch.tensor([[[0.30, 0.60], [0.10, 0.50], [0.80, 1.00]]], dtype=torch.float32)
    w_shift = compute_1d_wasserstein_distance(pred_shift, gt)
    assert torch.allclose(w_shift[0, 0], torch.tensor(0.10), atol=1e-5)
    assert torch.allclose(w_shift[0, 1], torch.tensor(0.10), atol=1e-5)

    # Disjoint near miss (0.55..0.75) strictly outranks far miss (0.80..1.00) even though both have tIoU=0
    r_near = compute_temporal_wasserstein_reward(pred_exact[:, 2:3], gt[:, 2:3])
    r_far = compute_temporal_wasserstein_reward(pred_shift[:, 2:3], gt[:, 2:3])
    assert float(r_near.item()) > float(r_far.item())
    assert 0.0 < float(r_far.item()) < float(r_near.item()) < 1.0
    r_near.sum().backward()
    assert pred_exact.grad is not None and torch.isfinite(pred_exact.grad).all()


def test_vpg_relation_prior_boundary_precision_and_ckpt_compat(tmp_path: Path) -> None:
    dims = {"pe_bigg": 64, "pe_l": 48, "sig400": 32}
    model = CrossModalVPGTransformer(
        backbone_dims=dims,
        d_model=64,
        d_grid=64,
        n_heads=4,
        n_dec_layers=3,
        use_relation_prior=True,
    )
    assert model.use_relation_prior is True and model.rel_prior_proj is not None

    for k_ev in (2, 4, 6):
        batch = _make_synthetic_inputs(k_events=k_ev, m_frames=40, backbone_dims=dims, seed=10 + k_ev)
        out = model(
            frame_embs=batch["frame_embs"],
            clause_embs=batch["clause_embs"],
            pts_sec=batch["pts_sec"],
            duration_sec=batch["duration_sec"],
        )
        assert out["pred_spans"].shape == (1, k_ev, 2)
        assert "boundary_precision" in out
        bp = out["boundary_precision"]
        assert bp.shape == (1,) and torch.isfinite(bp).all()
        assert 0.0 <= float(bp.item()) <= 1.0

    ckpt_p = save_vpg_checkpoint(model, tmp_path / "vpg_rel.pt")
    loaded = load_vpg_checkpoint(ckpt_p, device="cpu")
    assert loaded.use_relation_prior is True

    # Simulate legacy checkpoint without `use_relation_prior` key
    legacy = CrossModalVPGTransformer(backbone_dims=dims, d_model=64, d_grid=64, n_heads=4, n_dec_layers=2)
    leg_p = save_vpg_checkpoint(legacy, tmp_path / "vpg_leg.pt")
    raw = torch.load(leg_p, map_location="cpu", weights_only=False)
    raw.pop("use_relation_prior", None)
    torch.save(raw, leg_p)
    reloaded_leg = load_vpg_checkpoint(leg_p, device="cpu")
    assert reloaded_leg.use_relation_prior is False


def test_joint_vpg_grounder_localize_batch_with_signals_parity() -> None:
    dims = {"pe_bigg": 32, "pe_l": 24, "sig400": 16}
    rng = np.random.default_rng(77)
    m1 = CrossModalVPGTransformer(
        backbone_dims=dims,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_dec_layers=3,
        use_relation_prior=True,
    )
    m2 = CrossModalVPGTransformer(
        backbone_dims=dims,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_dec_layers=3,
        use_relation_prior=True,
    )
    grounder = JointVPGTransformerGrounder([m1, m2], device="cpu", apply_order_projection=True)

    k_ev = 4
    clause_embs = {b: rng.standard_normal((k_ev, d)).astype(np.float32) for b, d in dims.items()}
    clause_ids = [f"c{i}" for i in range(k_ev)]
    clause_texts = ["man enters", "man sits down", "man drinks water", "man leaves"]
    rels = ["start", "before", "simultaneous", "before"]

    # Mixed frame lengths (M=24 for 4 items, M=16 for 1 item) to verify group-by-M batching & order preservation
    lengths = [24, 16, 24, 24, 24]
    items: list[dict[str, object]] = []
    seq_outputs = []
    for idx, m_v in enumerate(lengths):
        dur = 80.0 + idx * 7.5
        ts = np.linspace(0.5, dur - 0.5, m_v, dtype=np.float64)
        ords = list(range(0, m_v * 2, 2))
        f_embs = {b: rng.standard_normal((m_v, d)).astype(np.float32) for b, d in dims.items()}
        items.append({
            "timestamps_sec": ts,
            "duration_sec": dur,
            "frame_embeddings_by_backbone": f_embs,
            "frame_ordinals": ords,
        })
        seq_outputs.append(
            grounder.localize_with_signals(
                ts,
                dur,
                f_embs,
                clause_embs,
                clause_ids=clause_ids,
                clause_texts=clause_texts,
                relations_to_prev=rels,
                frame_ordinals=ords,
            )
        )

    batch_outputs = grounder.localize_batch_with_signals(
        items,
        clause_embs,
        clause_ids=clause_ids,
        clause_texts=clause_texts,
        relations_to_prev=rels,
    )
    assert len(batch_outputs) == len(items)
    for (res_b, vm_b, sa_b), (res_s, vm_s, sa_s) in zip(batch_outputs, seq_outputs):
        assert abs(vm_b - vm_s) < 1e-4
        assert abs(sa_b - sa_s) < 1e-4
        assert len(res_b.spans) == len(res_s.spans) == k_ev
        for sp_b, sp_s in zip(res_b.spans, res_s.spans):
            assert abs(sp_b.start_sec - sp_s.start_sec) < 1e-3
            assert abs(sp_b.end_sec - sp_s.end_sec) < 1e-3
            assert sp_b.start_frame_index == sp_s.start_frame_index
            assert sp_b.end_frame_index == sp_s.end_frame_index


def test_vpg_motion_tokens_and_checkpoint_compat(tmp_path: Path) -> None:
    from videntra.localization.vpg_transformer import (
        CrossModalVPGTransformer,
        load_vpg_checkpoint,
        save_vpg_checkpoint,
    )

    dims = {"pe_bigg": 16, "pe_l": 12, "sig400": 8}
    mdl = CrossModalVPGTransformer(
        backbone_dims=dims,
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_enc_layers=2,
        n_dec_layers=2,
        use_relation_prior=True,
        use_motion_tokens=True,
    )
    rng = np.random.default_rng(77)
    for m_v in (48, 128):
        f_embs = {b: torch.from_numpy(rng.standard_normal((2, m_v, d)).astype(np.float32)) for b, d in dims.items()}
        c_embs = {b: torch.from_numpy(rng.standard_normal((2, 4, d)).astype(np.float32)) for b, d in dims.items()}
        pts = torch.linspace(0.5, 59.5, m_v).unsqueeze(0).expand(2, -1)
        dur = torch.tensor([60.0, 60.0])
        out = mdl(frame_embs=f_embs, clause_embs=c_embs, pts_sec=pts, duration_sec=dur)
        assert out["pred_spans"].shape == (2, 4, 2)
        assert out["clause_boundary_precision"].shape == (2, 4)
        assert torch.all(out["boundary_precision"] >= 0.0) and torch.all(out["boundary_precision"] <= 1.0)

    ckpt_p = save_vpg_checkpoint(mdl, tmp_path / "vpg_motion.pt")
    loaded = load_vpg_checkpoint(ckpt_p, device="cpu")
    assert loaded.use_motion_tokens is True

    # Legacy checkpoint compatibility without motion tokens
    mdl_old = CrossModalVPGTransformer(backbone_dims=dims, d_model=32, d_grid=32, n_heads=4)
    old_p = save_vpg_checkpoint(mdl_old, tmp_path / "vpg_old.pt")
    loaded_old = load_vpg_checkpoint(old_p, device="cpu")
    assert loaded_old.use_motion_tokens is False


def test_temporal_upsample_preserves_monotonic_pts_and_unit_norm() -> None:
    from videntra.localization.vpg_transformer import resample_temporal_features

    rng = np.random.default_rng(91)
    pts = np.linspace(0.4, 79.6, 48, dtype=np.float32)
    dims = {"pe_bigg": 16, "pe_l": 12, "sig400": 8}
    f_embs = {b: rng.standard_normal((48, d)).astype(np.float32) for b, d in dims.items()}
    pts_up, f_up = resample_temporal_features(pts, f_embs, target_m=128)
    assert pts_up.shape == (128,)
    assert np.all(np.diff(pts_up) > 0)
    assert abs(float(pts_up[0]) - float(pts[0])) < 1e-4
    assert abs(float(pts_up[-1]) - float(pts[-1])) < 1e-4
    for b, d in dims.items():
        assert f_up[b].shape == (128, d)
        norms = np.linalg.norm(f_up[b], axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-4)


def test_coarse_to_fine_48f_to_128f_refinement(tmp_path: Path) -> None:
    import json
    import faiss
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    vpg_dir = tmp_path / "vpg_c2f"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 16, "pe_l": 12, "sig400": 8},
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_dec_layers=2,
        use_relation_prior=True,
        use_motion_tokens=True,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_48 = tmp_path / "mb_48"
    mb_128 = tmp_path / "mb_128"
    mb_48.mkdir(parents=True, exist_ok=True)
    mb_128.mkdir(parents=True, exist_ok=True)
    clauses = ["man enters", "man sits", "man drinks"]
    (mb_48 / "text_vocab.json").write_text(
        json.dumps([{"text_id": f"t_{i}", "text": t} for i, t in enumerate(clauses)]),
        encoding="utf-8",
    )

    rng = np.random.default_rng(103)
    t_pb = rng.normal(size=(3, 16)).astype(np.float32)
    t_pl = rng.normal(size=(3, 12)).astype(np.float32)
    t_sg = rng.normal(size=(3, 8)).astype(np.float32)
    for root, n_f in ((mb_48, 16), (mb_128, 32)):
        np.savez(
            root / "shard_s000.npz",
            video_item_ids=np.array(["full::v_a", "full::v_b"]),
            video_frame_counts=np.array([n_f, n_f], dtype=np.int32),
            video_durations_sec=np.array([40.0, 45.0], dtype=np.float32),
            video_frame_ordinals=np.stack([np.arange(n_f, dtype=np.int32), np.arange(n_f, dtype=np.int32)]),
            video_frame_pts_sec=np.stack([
                np.linspace(0.5, 39.5, n_f, dtype=np.float32),
                np.linspace(0.5, 44.5, n_f, dtype=np.float32),
            ]),
            text_ids=np.array([f"t_{i}" for i in range(3)]),
            pe_bigg_frames=rng.normal(size=(2 * n_f, 16)).astype(np.float32),
            pe_l_frames=rng.normal(size=(2 * n_f, 12)).astype(np.float32),
            sig400_frames=rng.normal(size=(2 * n_f, 8)).astype(np.float32),
            pe_bigg_texts=t_pb,
            pe_l_texts=t_pl,
            sig400_texts=t_sg,
        )

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_48,
        multibackbone_dense128_dir=mb_128,
        lean_vpg_cascade=True,
        coarse_to_fine_top_k=1,
        grounder_vpg_rerank_weight=0.35,
        grounder_vpg_alpha=0.25,
    )
    raw_768 = rng.normal(size=(4, 768)).astype(np.float32)
    raw_768 /= np.linalg.norm(raw_768, axis=1, keepdims=True)
    aug_864 = np.zeros((4, 864), dtype=np.float32)
    aug_864[:, :768] = raw_768
    pipe.all_embeddings = raw_768
    pipe.augmented_embeddings = aug_864
    pipe.index = faiss.IndexFlatIP(768); pipe.index.add(raw_768)
    pipe.aug_index = faiss.IndexFlatIP(864); pipe.aug_index.add(aug_864)
    pipe.keyframe_map = {
        0: {"video_id": "v_a", "pts_time": 1.0, "source_frame_index": 0},
        1: {"video_id": "v_a", "pts_time": 20.0, "source_frame_index": 20},
        2: {"video_id": "v_b", "pts_time": 1.0, "source_frame_index": 0},
        3: {"video_id": "v_b", "pts_time": 22.0, "source_frame_index": 22},
    }
    pipe.video_keyframes = {
        "v_a": [{"faiss_id": 0, "pts_time": 1.0, "source_frame_index": 0}, {"faiss_id": 1, "pts_time": 20.0, "source_frame_index": 20}],
        "v_b": [{"faiss_id": 2, "pts_time": 1.0, "source_frame_index": 0}, {"faiss_id": 3, "pts_time": 22.0, "source_frame_index": 22}],
    }
    pipe.video_durations = {"v_a": 40.0, "v_b": 45.0}
    pipe.encode_texts = lambda texts, **kw: np.tile(raw_768[0:1], (len(texts), 1))  # type: ignore[method-assign]

    res = pipe.search_with_metadata(snapshot_id="s", query="man enters. man sits. man drinks.", top_k=5, mode="accurate")
    tels = res["diagnostics"]["grounder_backend_telemetry"]
    stages = [t["stage"] for t in tels]
    assert "lean_stage2_48f" in stages
    refined = [t for t in tels if t["stage"] == "lean_stage2_c2f_128f"]
    assert len(refined) == 1
    assert refined[0]["m_used"] == 32


def test_asymmetric_duration_loss_penalizes_overlength_more_than_underlength() -> None:
    from videntra.localization.vpg_transformer import compute_asymmetric_duration_loss

    gt = torch.tensor([[[0.20, 0.30], [0.50, 0.80]]], dtype=torch.float32)  # short (0.10) & long (0.30)
    pred_exact = gt.clone()
    l_exact = compute_asymmetric_duration_loss(pred_exact, gt)
    assert float(l_exact.item()) < 1e-7

    # Equal magnitude log-ratio perturbation: 2x longer vs 2x shorter around eps=0.01
    pred_over = torch.tensor([[[0.20, 0.41], [0.35, 0.96]]], dtype=torch.float32)
    pred_under = torch.tensor([[[0.20, 0.245], [0.50, 0.645]]], dtype=torch.float32)
    l_over = compute_asymmetric_duration_loss(pred_over, gt, w_over=1.0, w_under=0.25)
    l_under = compute_asymmetric_duration_loss(pred_under, gt, w_over=1.0, w_under=0.25)
    assert float(l_over.item()) > 2.5 * float(l_under.item())

    # Short event error (dur < 0.15) receives boosted gradient over long event error (dur >= 0.15)
    gt_pair = torch.tensor([[[0.10, 0.18], [0.50, 0.74]]], dtype=torch.float32)  # 0.08 vs 0.24
    # Double duration error cleanly on index 0 vs index 1
    p_short_err = torch.tensor([[[0.10, 0.26], [0.50, 0.74]]], dtype=torch.float32)
    p_long_err = torch.tensor([[[0.10, 0.18], [0.50, 0.98]]], dtype=torch.float32)
    l_s = compute_asymmetric_duration_loss(p_short_err, gt_pair, short_thresh=0.15, short_boost=1.5)
    l_l = compute_asymmetric_duration_loss(p_long_err, gt_pair, short_thresh=0.15, short_boost=1.5)
    assert float(l_s.item()) > float(l_l.item())


def test_peak_anchored_boundary_prob_scales_with_resolution() -> None:
    from videntra.localization.vpg_transformer import _peak_anchored_boundary_prob

    # M=48 -> eff_radius = 4 (at most 9 non-zero elements around peak)
    logits_48 = torch.zeros((1, 2, 48), dtype=torch.float32)
    logits_48[0, 0, 20] = 5.0
    logits_48[0, 1, 30] = 5.0
    p48 = _peak_anchored_boundary_prob(logits_48, radius=4)
    assert int((p48[0, 0] > 1e-6).sum().item()) <= 9
    assert float(p48[0, 0, 0].item()) < 1e-6

    # M=128 -> scales proportionally: round(4 * 128 / 48) = 11 -> at most 23 non-zero elements (~18% of video)
    logits_128 = torch.zeros((1, 2, 128), dtype=torch.float32)
    logits_128[0, 0, 60] = 5.0
    logits_128[0, 1, 90] = 5.0
    p128 = _peak_anchored_boundary_prob(logits_128, radius=4)
    nz = int((p128[0, 0] > 1e-6).sum().item())
    assert 15 < nz <= 23
    assert float(p128[0, 0, 0].item()) < 1e-6

    # radius=0 remains global softmax
    p_glob = _peak_anchored_boundary_prob(logits_48, radius=0)
    assert int((p_glob[0, 0] > 1e-6).sum().item()) == 48


def test_attention_alignment_sharp_targets_no_dilation() -> None:
    from videntra.localization.vpg_transformer import compute_attention_alignment_loss

    tau = torch.linspace(0.0, 1.0, 48).unsqueeze(0)
    gt = torch.tensor([[[0.20, 0.25], [0.60, 0.80]]], dtype=torch.float32)
    in_logits = torch.zeros((1, 2, 48), dtype=torch.float32, requires_grad=True)
    ps = torch.full((1, 2, 48), 1.0 / 48.0, dtype=torch.float32, requires_grad=True)
    pe = torch.full((1, 2, 48), 1.0 / 48.0, dtype=torch.float32, requires_grad=True)

    loss_sharp = compute_attention_alignment_loss([], ps, pe, tau, gt, inside_logits=in_logits, sharp_targets=True)
    assert torch.isfinite(loss_sharp) and float(loss_sharp.item()) > 0.0
    loss_sharp.backward()
    assert in_logits.grad is not None and torch.isfinite(in_logits.grad).all()
    assert ps.grad is not None and torch.isfinite(ps.grad).all()


def test_resolve_adjacent_span_overlaps_trims_spurious_bleed_only() -> None:
    from videntra.localization.vpg_transformer import resolve_adjacent_span_overlaps

    ts = np.linspace(0.0, 99.0, 100, dtype=np.float64)
    dur = 100.0
    spans = np.array([[5.0, 65.0], [35.0, 90.0]], dtype=np.float64)

    # Case 1: Low co-activation inside overlap [35, 65] with clear transition at t*=48
    pin_bleed = np.full((2, 100), 0.05, dtype=np.float64)
    pin_bleed[0, ts <= 48.0] = 0.90
    pin_bleed[1, ts > 48.0] = 0.90

    trimmed_half = resolve_adjacent_span_overlaps(
        spans, pin_bleed, ts, dur, alpha=0.5, coactive_thresh=0.55, min_overlap_sec=0.25, min_dur_sec=0.5
    )
    assert trimmed_half[0, 1] < 60.0 and trimmed_half[0, 1] > 50.0
    assert trimmed_half[1, 0] > 38.0 and trimmed_half[1, 0] < 46.0

    trimmed_full = resolve_adjacent_span_overlaps(
        spans, pin_bleed, ts, dur, alpha=1.0, coactive_thresh=0.55, min_overlap_sec=0.25, min_dur_sec=0.5
    )
    assert abs(float(trimmed_full[0, 1]) - 48.0) <= 1.5
    assert abs(float(trimmed_full[1, 0]) - 48.0) <= 1.5
    assert np.all(trimmed_full[:, 0] >= 0.0)
    assert np.all(trimmed_full[:, 1] <= dur)
    assert np.all(trimmed_full[:, 1] - trimmed_full[:, 0] >= 0.5)
    assert np.all(np.diff(trimmed_full[:, 0]) >= -1e-6)

    # Case 2: High co-activation (>= 0.55) in overlap [35, 65] -> preserve true overlap
    pin_coact = np.full((2, 100), 0.05, dtype=np.float64)
    pin_coact[0, (ts >= 5.0) & (ts <= 65.0)] = 0.85
    pin_coact[1, (ts >= 35.0) & (ts <= 90.0)] = 0.85
    preserved_coact = resolve_adjacent_span_overlaps(
        spans, pin_coact, ts, dur, alpha=1.0, coactive_thresh=0.55
    )
    assert np.allclose(preserved_coact, spans, atol=1e-5)

    # Case 3: Simultaneous relation -> preserve overlap even when co-activation is low
    preserved_sim = resolve_adjacent_span_overlaps(
        spans,
        pin_bleed,
        ts,
        dur,
        relations_to_prev=["start", "simultaneous"],
        alpha=1.0,
        coactive_thresh=0.55,
    )
    assert np.allclose(preserved_sim, spans, atol=1e-5)


def test_joint_vpg_grounder_median_and_gated_overlap_decoding() -> None:
    dims = {"sig400": 64}
    batch = _make_synthetic_inputs(k_events=3, m_frames=48, backbone_dims=dims, seed=77)
    models = []
    for seed in (11, 22, 33):
        torch.manual_seed(seed)
        models.append(CrossModalVPGTransformer(backbone_dims=dims, d_model=64, d_grid=32, n_heads=2, n_enc_layers=1, n_dec_layers=1))

    ts_np = batch["pts_sec"][0].numpy().astype(np.float64)
    dur_val = float(batch["duration_sec"][0].item())
    f_np = {"sig400": batch["frame_embs"]["sig400"][0].numpy()}
    c_np = {"sig400": batch["clause_embs"]["sig400"][0].numpy()}
    cids = ["e0", "e1", "e2"]
    txts = ["first event happens", "second event happens", "third event happens"]
    rels = ["start", "before", "before"]

    # Default behavior unchanged (`span_agg="mean"`, `overlap_trim_alpha=0.0`)
    g_default = JointVPGTransformerGrounder(models, device="cpu")
    res_def_1, vm1 = g_default.localize_with_score(
        ts_np, dur_val, f_np, c_np, clause_ids=cids, clause_texts=txts, relations_to_prev=rels
    )
    res_def_b, _, _ = g_default.localize_batch_with_signals(
        [{"timestamps_sec": ts_np, "duration_sec": dur_val, "frame_embeddings_by_backbone": f_np}],
        c_np,
        clause_ids=cids,
        clause_texts=txts,
        relations_to_prev=rels,
    )[0]
    for s1, s2 in zip(res_def_1.spans, res_def_b.spans):
        assert s1.start_sec == pytest.approx(s2.start_sec, abs=1e-4)
        assert s1.end_sec == pytest.approx(s2.end_sec, abs=1e-4)

    # Median + overlap resolution mode matches between single and batch APIs
    g_cons = JointVPGTransformerGrounder(
        models,
        device="cpu",
        span_agg="median",
        overlap_trim_alpha=0.5,
        overlap_coactive_thresh=0.55,
    )
    res_c1, _ = g_cons.localize_with_score(
        ts_np, dur_val, f_np, c_np, clause_ids=cids, clause_texts=txts, relations_to_prev=rels
    )
    res_cb, _, _ = g_cons.localize_batch_with_signals(
        [{"timestamps_sec": ts_np, "duration_sec": dur_val, "frame_embeddings_by_backbone": f_np}],
        c_np,
        clause_ids=cids,
        clause_texts=txts,
        relations_to_prev=rels,
    )[0]
    for sc1, scb in zip(res_c1.spans, res_cb.spans):
        assert sc1.start_sec == pytest.approx(scb.start_sec, abs=1e-4)
        assert sc1.end_sec == pytest.approx(scb.end_sec, abs=1e-4)
        assert 0.0 <= sc1.start_sec < sc1.end_sec <= dur_val
    starts_c = [s.start_sec for s in res_c1.spans]
    assert all(starts_c[i] <= starts_c[i + 1] + 1e-6 for i in range(len(starts_c) - 1))
    assert any(
        abs(a.start_sec - b.start_sec) > 1e-3 or abs(a.end_sec - b.end_sec) > 1e-3
        for a, b in zip(res_def_1.spans, res_c1.spans)
    )


def test_seed_consensus_scores_and_multiscale_fusion_prefers_tighter_agreement() -> None:
    from videntra.localization.vpg_transformer import (
        compute_seed_consensus_scores,
        fuse_multiscale_event_chains,
    )
    from videntra.retrieval.alignment import EventChainLocalizationResult, EventSpanPrediction

    seed_spans = [
        np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64),
        np.array([[10.5, 20.5], [25.0, 60.0]], dtype=np.float64),
        np.array([[9.8, 19.8], [48.0, 72.0]], dtype=np.float64),
    ]
    cons = compute_seed_consensus_scores(seed_spans)
    assert cons.shape == (2,)
    assert float(cons[0]) > 0.85
    assert float(cons[1]) < 0.35

    coarse = EventChainLocalizationResult(
        total_score=1.5,
        avg_score=0.75,
        reverse_avg_score=0.0,
        directional_order_margin=0.1,
        spans=(
            EventSpanPrediction("e0", "a", "start", 10.0, 20.0, 0, 15.0, 0, 1, 0.8, "supported"),
            EventSpanPrediction("e1", "b", "before", 30.0, 60.0, 2, 45.0, 2, 3, 0.7, "supported"),
        ),
        overall_start_sec=10.0,
        overall_end_sec=60.0,
        all_supported=True,
    )
    fine = EventChainLocalizationResult(
        total_score=1.5,
        avg_score=0.75,
        reverse_avg_score=0.0,
        directional_order_margin=0.1,
        spans=(
            EventSpanPrediction("e0", "a", "start", 6.0, 34.0, 0, 20.0, 0, 1, 0.8, "supported"),
            EventSpanPrediction("e1", "b", "before", 42.0, 50.0, 2, 46.0, 2, 3, 0.7, "supported"),
        ),
        overall_start_sec=6.0,
        overall_end_sec=50.0,
        all_supported=True,
    )
    fused = fuse_multiscale_event_chains(
        coarse,
        fine,
        coarse_consensus=[0.95, 0.20],
        fine_consensus=[0.20, 0.95],
        duration_sec=80.0,
        temp=6.0,
        base_fine_weight=0.5,
    )
    # Clause 0 leans toward coarse [10, 20]; Clause 1 leans toward fine [42, 50]
    assert abs(fused.spans[0].start_sec - 10.0) < abs(fused.spans[0].start_sec - 6.0)
    assert abs(fused.spans[0].end_sec - 20.0) < abs(fused.spans[0].end_sec - 34.0)
    assert abs(fused.spans[1].start_sec - 42.0) < abs(fused.spans[1].start_sec - 30.0)
    assert abs(fused.spans[1].end_sec - 50.0) < abs(fused.spans[1].end_sec - 60.0)
    assert 0.0 <= fused.spans[0].start_sec <= fused.spans[1].start_sec


def test_lean_vpg_cascade_c2f_multiscale_fusion_flag(tmp_path: Path) -> None:
    import json
    import faiss
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    vpg_dir = tmp_path / "vpg_c2f_fuse"
    for seed in (42, 102):
        torch.manual_seed(seed)
        mdl = CrossModalVPGTransformer(
            backbone_dims={"pe_bigg": 16, "pe_l": 12, "sig400": 8},
            d_model=32,
            d_grid=32,
            n_heads=4,
            n_dec_layers=2,
            use_relation_prior=True,
            use_motion_tokens=True,
        )
        save_vpg_checkpoint(mdl, vpg_dir / f"vpg_transformer_s{seed}.pt")

    mb_48 = tmp_path / "mb_48"
    mb_128 = tmp_path / "mb_128"
    mb_48.mkdir(parents=True, exist_ok=True)
    mb_128.mkdir(parents=True, exist_ok=True)
    clauses = ["man enters", "man sits", "man drinks"]
    (mb_48 / "text_vocab.json").write_text(
        json.dumps([{"text_id": f"t_{i}", "text": t} for i, t in enumerate(clauses)]),
        encoding="utf-8",
    )
    rng = np.random.default_rng(109)
    t_pb = rng.normal(size=(3, 16)).astype(np.float32)
    t_pl = rng.normal(size=(3, 12)).astype(np.float32)
    t_sg = rng.normal(size=(3, 8)).astype(np.float32)
    for root, n_f, sc_noise in ((mb_48, 16, 0.2), (mb_128, 32, 1.0)):
        np.savez(
            root / "shard_s000.npz",
            video_item_ids=np.array(["full::v_a", "full::v_b"]),
            video_frame_counts=np.array([n_f, n_f], dtype=np.int32),
            video_durations_sec=np.array([40.0, 45.0], dtype=np.float32),
            video_frame_ordinals=np.stack([np.arange(n_f, dtype=np.int32), np.arange(n_f, dtype=np.int32)]),
            video_frame_pts_sec=np.stack([
                np.linspace(0.5, 39.5, n_f, dtype=np.float32),
                np.linspace(0.5, 44.5, n_f, dtype=np.float32),
            ]),
            text_ids=np.array([f"t_{i}" for i in range(3)]),
            pe_bigg_frames=rng.normal(scale=sc_noise, size=(2 * n_f, 16)).astype(np.float32),
            pe_l_frames=rng.normal(scale=sc_noise, size=(2 * n_f, 12)).astype(np.float32),
            sig400_frames=rng.normal(scale=sc_noise, size=(2 * n_f, 8)).astype(np.float32),
            pe_bigg_texts=t_pb,
            pe_l_texts=t_pl,
            sig400_texts=t_sg,
        )

    def _run_pipe(fuse_flag: bool):
        pipe = UnifiedMultimodalSearchPipeline(
            lazy_load=True,
            rules_only=True,
            device="cpu",
            enable_grounder_v2=True,
            grounder_v2_dir=vpg_dir,
            multibackbone_features_dir=mb_48,
            multibackbone_dense128_dir=mb_128,
            lean_vpg_cascade=True,
            coarse_to_fine_top_k=2,
            c2f_multiscale_fusion=fuse_flag,
            c2f_fusion_temp=4.0,
            c2f_base_fine_weight=0.5,
            grounder_vpg_rerank_weight=0.35,
            grounder_vpg_alpha=0.25,
        )
        raw_768 = rng.normal(size=(4, 768)).astype(np.float32)
        raw_768 /= np.linalg.norm(raw_768, axis=1, keepdims=True)
        aug_864 = np.zeros((4, 864), dtype=np.float32)
        aug_864[:, :768] = raw_768
        pipe.all_embeddings = raw_768
        pipe.augmented_embeddings = aug_864
        pipe.index = faiss.IndexFlatIP(768); pipe.index.add(raw_768)
        pipe.aug_index = faiss.IndexFlatIP(864); pipe.aug_index.add(aug_864)
        pipe.keyframe_map = {
            0: {"video_id": "v_a", "pts_time": 1.0, "source_frame_index": 0},
            1: {"video_id": "v_a", "pts_time": 20.0, "source_frame_index": 20},
            2: {"video_id": "v_b", "pts_time": 1.0, "source_frame_index": 0},
            3: {"video_id": "v_b", "pts_time": 22.0, "source_frame_index": 22},
        }
        pipe.video_keyframes = {
            "v_a": [{"faiss_id": 0, "pts_time": 1.0, "source_frame_index": 0}, {"faiss_id": 1, "pts_time": 20.0, "source_frame_index": 20}],
            "v_b": [{"faiss_id": 2, "pts_time": 1.0, "source_frame_index": 0}, {"faiss_id": 3, "pts_time": 22.0, "source_frame_index": 22}],
        }
        pipe.video_durations = {"v_a": 40.0, "v_b": 45.0}
        pipe.encode_texts = lambda texts, **kw: np.tile(raw_768[0:1], (len(texts), 1))  # type: ignore[method-assign]
        return pipe.search_with_metadata(snapshot_id="s", query="man enters. man sits. man drinks.", top_k=5, mode="accurate")

    res_no = _run_pipe(False)
    res_fuse = _run_pipe(True)
    sp_no = res_no["moments"][0].event_spans
    sp_fuse = res_fuse["moments"][0].event_spans
    assert any(abs(a["start_sec"] - b["start_sec"]) > 1e-3 or abs(a["end_sec"] - b["end_sec"]) > 1e-3 for a, b in zip(sp_no, sp_fuse))


def test_refine_spans_with_2d_iou_map_snaps_hedged_span_and_preserves_confident_span() -> None:
    from videntra.localization.vpg_transformer import refine_spans_with_2d_iou_map

    m_v = 10
    dur = 100.0
    ts = np.linspace(5.0, 95.0, m_v, dtype=np.float64)
    ta, tb = np.triu_indices(m_v)
    n_s = len(ta)
    reg_spans = np.array([[10.0, 60.0], [70.0, 90.0]], dtype=np.float64)

    tiou_2d = np.full((2, n_s), 0.15, dtype=np.float64)
    p05_2d = np.full((2, n_s), 0.10, dtype=np.float64)

    # Event 0: hedged reg span (bin 1..5 -> ~[10,60]) has low 2D score (0.20), while tight bin (2,2 -> [20,30]) has high score (0.88)
    idx_reg0 = int(np.where((ta == 1) & (tb == 5))[0][0])
    idx_tight0 = int(np.where((ta == 2) & (tb == 2))[0][0])
    tiou_2d[0, idx_reg0] = 0.25; p05_2d[0, idx_reg0] = 0.15
    tiou_2d[0, idx_tight0] = 0.90; p05_2d[0, idx_tight0] = 0.86

    # Event 1: reg span (bin 7..8 -> ~[70,90]) already has high score (0.80), best cell (0.84) gain <= 0.10 -> preserve reg span
    idx_reg1 = int(np.where((ta == 7) & (tb == 8))[0][0])
    idx_other1 = int(np.where((ta == 6) & (tb == 9))[0][0])
    tiou_2d[1, idx_reg1] = 0.82; p05_2d[1, idx_reg1] = 0.78
    tiou_2d[1, idx_other1] = 0.85; p05_2d[1, idx_other1] = 0.83

    refined = refine_spans_with_2d_iou_map(
        reg_spans, tiou_2d, p05_2d, ta, tb, ts, dur, gain_thresh=0.10, blend_alpha=1.0
    )
    assert refined[0, 1] - refined[0, 0] < 20.0
    assert abs(float(refined[0, 0]) - 20.0) <= 5.0
    assert abs(float(refined[0, 1]) - 30.0) <= 5.0
    assert refined[1, 0] == pytest.approx(70.0, abs=1e-4)
    assert refined[1, 1] == pytest.approx(90.0, abs=1e-4)
    assert 0.0 <= refined[0, 0] <= refined[1, 0] and refined[1, 1] <= dur

    dp_spans = refine_spans_with_2d_iou_map(
        reg_spans, tiou_2d, p05_2d, ta, tb, ts, dur, use_pairwise_dp=True, blend_alpha=1.0
    )
    assert dp_spans.shape == (2, 2)
    assert 0.0 <= dp_spans[0, 0] <= dp_spans[1, 0] and dp_spans[1, 1] <= dur
    assert np.all(dp_spans[:, 1] - dp_spans[:, 0] >= 0.5)


def test_joint_vpg_grounder_span2d_gated_mode_parity() -> None:
    dims = {"sig400": 64}
    batch = _make_synthetic_inputs(k_events=3, m_frames=32, backbone_dims=dims, seed=88)
    models = []
    for seed in (10, 20):
        torch.manual_seed(seed)
        models.append(CrossModalVPGTransformer(backbone_dims=dims, d_model=64, d_grid=32, n_heads=2, n_enc_layers=1, n_dec_layers=1))

    ts_np = batch["pts_sec"][0].numpy().astype(np.float64)
    dur_val = float(batch["duration_sec"][0].item())
    f_np = {"sig400": batch["frame_embs"]["sig400"][0].numpy()}
    c_np = {"sig400": batch["clause_embs"]["sig400"][0].numpy()}
    cids = ["e0", "e1", "e2"]
    txts = ["first event", "second event", "third event"]
    rels = ["start", "before", "before"]

    g_2d = JointVPGTransformerGrounder(
        models, device="cpu", span2d_mode="gated", span2d_gain_thresh=0.0, span2d_blend=1.0
    )
    r_single, _ = g_2d.localize_with_score(ts_np, dur_val, f_np, c_np, clause_ids=cids, clause_texts=txts, relations_to_prev=rels)
    r_batch, _, _ = g_2d.localize_batch_with_signals(
        [{"timestamps_sec": ts_np, "duration_sec": dur_val, "frame_embeddings_by_backbone": f_np}],
        c_np,
        clause_ids=cids,
        clause_texts=txts,
        relations_to_prev=rels,
    )[0]
    for s1, s2 in zip(r_single.spans, r_batch.spans):
        assert s1.start_sec == pytest.approx(s2.start_sec, abs=1e-4)
        assert s1.end_sec == pytest.approx(s2.end_sec, abs=1e-4)
        assert 0.0 <= s1.start_sec < s1.end_sec <= dur_val


def test_cli_serve_defaults_and_span2d_flags() -> None:
    from videntra.cli import build_parser

    parser = build_parser()
    ns_default = parser.parse_args(["serve", "--backend", "unified"])
    assert ns_default.span2d_mode is None
    assert ns_default.span2d_gain_thresh == pytest.approx(0.2)
    assert ns_default.span2d_blend == pytest.approx(1.0)
    assert ns_default.c2f_multiscale_fusion is False
    assert ns_default.vlm_refine_weakest is False
    assert ns_default.preload_all is True
    assert ns_default.vlm_rerank is None
    assert ns_default.llm_quant == "auto"

    ns_custom = parser.parse_args([
        "serve",
        "--backend",
        "unified",
        "--span2d-mode",
        "gated",
        "--span2d-gain-thresh",
        "0.15",
        "--span2d-blend",
        "0.5",
        "--c2f-multiscale-fusion",
        "--no-preload-all",
        "--vlm-rerank",
        "--llm-quant",
        "nf4_4bit",
    ])
    assert ns_custom.span2d_mode == "gated"
    assert ns_custom.span2d_gain_thresh == pytest.approx(0.15)
    assert ns_custom.span2d_blend == pytest.approx(0.5)
    assert ns_custom.c2f_multiscale_fusion is True
    assert ns_custom.preload_all is False
    assert ns_custom.vlm_rerank is True
    assert ns_custom.llm_quant == "nf4_4bit"


def test_refine_single_disagreement_event_disabled_and_high_consensus() -> None:
    from videntra.localization.vpg_transformer import refine_single_disagreement_event_with_dense_pts

    base = np.array([[2.0, 12.0], [14.0, 34.0], [36.0, 50.0]], dtype=np.float64)
    dense_ts = np.linspace(0.5, 59.5, 120, dtype=np.float64)
    dense_scores = np.full((3, 120), 0.1, dtype=np.float64)
    dense_scores[1, 34:42] = 0.9

    # 1. Disabled -> exact baseline preserved
    out_off, meta_off = refine_single_disagreement_event_with_dense_pts(
        base,
        np.array([0.85, 0.25, 0.90]),
        dense_ts,
        dense_scores,
        duration_sec=60.0,
        enabled=False,
    )
    assert np.array_equal(out_off, base)
    assert meta_off["applied"] is False
    assert meta_off["reason"] == "disabled"

    # 2. High consensus across all events -> preserve exact chain
    out_hi, meta_hi = refine_single_disagreement_event_with_dense_pts(
        base,
        np.array([0.82, 0.72, 0.88]),
        dense_ts,
        dense_scores,
        duration_sec=60.0,
        enabled=True,
        consensus_thresh=0.65,
    )
    assert np.array_equal(out_hi, base)
    assert meta_hi["applied"] is False
    assert meta_hi["reason"] == "high_consensus"


def test_refine_single_disagreement_event_insufficient_coverage_and_single_event_update() -> None:
    from videntra.localization.vpg_transformer import refine_single_disagreement_event_with_dense_pts

    base = np.array([[2.0, 12.0], [14.0, 40.0], [42.0, 56.0]], dtype=np.float64)
    consensus = np.array([0.88, 0.30, 0.91], dtype=np.float64)

    # 3. Sparse coverage inside event 1 window -> keep original spans
    sparse_ts = np.array([2.0, 8.0, 25.0, 48.0, 55.0], dtype=np.float64)
    sparse_scores = np.full((3, 5), 0.5, dtype=np.float64)
    out_sparse, meta_sparse = refine_single_disagreement_event_with_dense_pts(
        base,
        consensus,
        sparse_ts,
        sparse_scores,
        duration_sec=60.0,
        enabled=True,
        consensus_thresh=0.60,
        window_margin_sec=2.0,
        min_window_points=4,
    )
    assert np.array_equal(out_sparse, base)
    assert meta_sparse["applied"] is False
    assert meta_sparse["reason"] == "insufficient_dense_coverage"
    assert meta_sparse["window_pts_count"] == 1

    # 4. Dense coverage with concentrated peak inside event 1 -> refine only k*=1, preserve j!=1 & order
    dense_ts = np.linspace(0.5, 59.5, 120, dtype=np.float64)
    dense_scores = np.full((3, 120), 0.15, dtype=np.float64)
    # Peak for event 1 concentrated at 20.0..26.0s (indices ~39..52)
    peak_mask = (dense_ts >= 20.0) & (dense_ts <= 26.0)
    dense_scores[1, peak_mask] = 0.92
    out_ref, meta_ref = refine_single_disagreement_event_with_dense_pts(
        base,
        consensus,
        dense_ts,
        dense_scores,
        duration_sec=60.0,
        enabled=True,
        consensus_thresh=0.60,
        window_margin_sec=4.0,
        min_window_points=4,
        score_quantile=0.70,
        blend_alpha=0.80,
    )
    assert meta_ref["applied"] is True
    assert meta_ref["target_event_index"] == 1
    assert meta_ref["window_pts_count"] >= 4
    assert np.array_equal(out_ref[0], base[0])
    assert np.array_equal(out_ref[2], base[2])
    assert (out_ref[1, 1] - out_ref[1, 0]) < (base[1, 1] - base[1, 0])
    assert out_ref[0, 0] <= out_ref[1, 0] <= out_ref[2, 0]
    assert out_ref[0, 1] <= out_ref[1, 1] <= out_ref[2, 1]


def test_unknown_relation_encoding_and_relation_aware_order_projection() -> None:
    from videntra.localization.vpg_transformer import RELATION_TO_ID, encode_relation_id

    assert RELATION_TO_ID["unknown"] == -1
    assert encode_relation_id("unknown") == -1
    assert encode_relation_id("unseen_rel") == -1
    assert encode_relation_id("before") == 1
    assert encode_relation_id("after") == 2
    assert encode_relation_id("simultaneous") == 3

    # Unknown rel_ids (-1) must run cleanly through CrossModalVPGTransformer without defaulting to 'before'
    dims = {"pe_bigg": 32, "pe_l": 24, "sig400": 16}
    model = CrossModalVPGTransformer(backbone_dims=dims, d_model=32, d_grid=32, n_heads=4, n_dec_layers=2)
    batch = _make_synthetic_inputs(k_events=3, m_frames=24, backbone_dims=dims, seed=11)
    rel_unknown = torch.tensor([[0, -1, 3]], dtype=torch.long)
    out = model(
        frame_embs=batch["frame_embs"],
        clause_embs=batch["clause_embs"],
        pts_sec=batch["pts_sec"],
        duration_sec=batch["duration_sec"],
        rel_ids=rel_unknown,
    )
    assert torch.isfinite(out["pred_spans"]).all()

    # Simultaneous overlap where s0 > s1 must NOT be flattened/reordered
    spans_sim = np.array([[18.0, 32.0], [10.0, 28.0], [35.0, 50.0]], dtype=np.float64)
    proj_sim = enforce_monotonic_start_order(
        spans_sim,
        duration_sec=60.0,
        relations_to_prev=["start", "simultaneous", "before"],
    )
    assert np.allclose(proj_sim, spans_sim, atol=1e-6)

    # Reverse-narrated 'after' (event 1 occurs BEFORE event 0, so s0 > s1) must NOT invert into s0 <= s1
    spans_after = np.array([[30.0, 42.0], [10.0, 22.0]], dtype=np.float64)
    proj_after = enforce_monotonic_start_order(
        spans_after,
        duration_sec=60.0,
        relations_to_prev=["start", "after"],
    )
    assert np.allclose(proj_after, spans_after, atol=1e-6)

    # Unknown edge does not force ordering between unconstrained events
    proj_unk = enforce_monotonic_start_order(
        spans_after,
        duration_sec=60.0,
        relations_to_prev=["start", "unknown"],
    )
    assert np.allclose(proj_unk, spans_after, atol=1e-6)


def test_anchor_frame_boundary_refinement_edge_cases_and_zero_leakage() -> None:
    from videntra.localization.vpg_transformer import (
        compute_anchor_frame_self_similarity,
        refine_single_disagreement_event_anchor_frame,
    )

    base = np.array([[2.0, 12.0], [14.0, 42.0], [44.0, 56.0]], dtype=np.float64)
    consensus = np.array([0.90, 0.35, 0.88], dtype=np.float64)
    dense_ts = np.linspace(0.5, 59.5, 120, dtype=np.float64)

    # 1. Missing dense128 -> unmodified
    out_none, meta_none = refine_single_disagreement_event_anchor_frame(
        base, consensus, np.zeros((0,), dtype=np.float64), np.zeros((3, 0)), None, 60.0, enabled=True
    )
    assert np.array_equal(out_none, base)
    assert meta_none["applied"] is False

    # 2. Flat frame-to-frame embeddings -> flat_or_invalid_scores
    flat_embs = {"pe_bigg": np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (120, 1))}
    clause_scores = np.full((3, 120), 0.1, dtype=np.float64)
    clause_scores[1, 45] = 0.9
    out_flat, meta_flat = refine_single_disagreement_event_anchor_frame(
        base, consensus, dense_ts, clause_scores, flat_embs, 60.0, enabled=True, consensus_thresh=0.60
    )
    assert np.array_equal(out_flat, base)
    assert meta_flat["applied"] is False
    assert meta_flat["reason"] == "flat_or_invalid_scores"

    # 3. Flat clause scores -> flat_or_invalid_scores
    rng = np.random.default_rng(7)
    var_embs = {"sig400": rng.standard_normal((120, 16)).astype(np.float32)}
    out_fc, meta_fc = refine_single_disagreement_event_anchor_frame(
        base, consensus, dense_ts, np.full((3, 120), 0.4, dtype=np.float64), var_embs, 60.0, enabled=True
    )
    assert np.array_equal(out_fc, base)
    assert meta_fc["applied"] is False

    # 4. Anchor at very start (anchor_local == 0) and very end (anchor_local == win_count - 1)
    # Build embeddings where a crisp scene block around 20..26s matches itself, and background is orthogonal
    scene_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    bg_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    f_arr = np.tile(bg_vec, (120, 1))
    # For edge-at-start: make anchor at win_lo
    f_arr[20:30] = scene_vec
    self_sims = compute_anchor_frame_self_similarity({"sig400": f_arr}, anchor_frame_idx=20)
    assert pytest.approx(float(self_sims[20]), abs=1e-5) == 1.0
    assert pytest.approx(float(self_sims[0]), abs=1e-5) == 0.0

    c_start = np.full((3, 120), 0.1, dtype=np.float64)
    win_mask = (dense_ts >= 10.0) & (dense_ts <= 46.0)
    first_in_win = int(np.where(win_mask)[0][0])
    last_in_win = int(np.where(win_mask)[0][-1])

    f_start = np.tile(bg_vec, (120, 1))
    f_start[first_in_win : first_in_win + 6] = scene_vec
    c_start[1, first_in_win] = 0.95
    out_st, meta_st = refine_single_disagreement_event_anchor_frame(
        base, consensus, dense_ts, c_start, {"sig400": f_start}, 60.0, enabled=True, consensus_thresh=0.60, blend_alpha=0.80
    )
    assert 0.0 <= out_st[1, 0] < out_st[1, 1] <= 60.0
    assert np.array_equal(out_st[0], base[0]) and np.array_equal(out_st[2], base[2])
    assert out_st[0, 0] <= out_st[1, 0] <= out_st[2, 0]

    f_end = np.tile(bg_vec, (120, 1))
    f_end[last_in_win - 5 : last_in_win + 1] = scene_vec
    c_end = np.full((3, 120), 0.1, dtype=np.float64)
    c_end[1, last_in_win] = 0.95
    out_en, meta_en = refine_single_disagreement_event_anchor_frame(
        base, consensus, dense_ts, c_end, {"sig400": f_end}, 60.0, enabled=True, consensus_thresh=0.60, blend_alpha=0.80
    )
    assert 0.0 <= out_en[1, 0] < out_en[1, 1] <= 60.0
    assert np.array_equal(out_en[0], base[0]) and np.array_equal(out_en[2], base[2])
    assert out_en[0, 0] <= out_en[1, 0] <= out_en[2, 0]

    # 5. Overlapping simultaneous chain preserves non-target events cleanly
    base_ov = np.array([[10.0, 28.0], [12.0, 44.0], [45.0, 56.0]], dtype=np.float64)
    f_ov = np.tile(bg_vec, (120, 1))
    mid_mask = (dense_ts >= 20.0) & (dense_ts <= 26.0)
    f_ov[mid_mask] = scene_vec
    c_ov = np.full((3, 120), 0.1, dtype=np.float64)
    c_ov[1, int(np.where(mid_mask)[0][2])] = 0.95
    out_ov, meta_ov = refine_single_disagreement_event_anchor_frame(
        base_ov,
        consensus,
        dense_ts,
        c_ov,
        {"sig400": f_ov},
        60.0,
        enabled=True,
        consensus_thresh=0.60,
        blend_alpha=0.80,
        relations_to_prev=["start", "simultaneous", "before"],
    )
    assert meta_ov["applied"] is True
    assert meta_ov["anchor_mode"] == "anchor_frame_cosine"
    assert np.array_equal(out_ov[0], base_ov[0])
    assert np.array_equal(out_ov[2], base_ov[2])


def test_compute_temporal_w1_reward_exact_and_overlength_sensitive() -> None:
    from videntra.localization.vpg_transformer import compute_temporal_w1_reward

    r_same = compute_temporal_w1_reward(0.20, 0.40, 0.20, 0.40)
    assert r_same == pytest.approx(1.0, abs=1e-6)

    # Symmetric & matches closed-form 1D W1 = |dur_p - dur_g| / 4 when centers match (0.35)
    r_wide = compute_temporal_w1_reward(0.10, 0.60, 0.30, 0.40)
    r_sym = compute_temporal_w1_reward(0.30, 0.40, 0.10, 0.60)
    r_mod = compute_temporal_w1_reward(0.25, 0.45, 0.30, 0.40)
    assert r_wide == pytest.approx(r_sym, abs=1e-6)
    assert 0.0 < r_wide < r_mod < 1.0


def test_calibrate_overlength_spans_with_peak_support_preserves_order_and_short_videos() -> None:
    from videntra.localization.vpg_transformer import calibrate_overlength_spans_with_peak_support

    dur = 225.0
    m_pts = 128
    ts = (np.arange(m_pts, dtype=np.float64) + 0.5) * (dur / m_pts)
    curves = np.full((4, m_pts), 0.10, dtype=np.float64)
    # Sharp localized peak for event 1 inside wide [25s, 110s] span
    curves[1, (ts >= 60.0) & (ts <= 66.0)] = 0.92
    # Normal flat-ish event spans elsewhere
    spans = np.array(
        [[5.0, 22.0], [25.0, 110.0], [112.0, 125.0], [140.0, 158.0]],
        dtype=np.float64,
    )

    cal, meta = calibrate_overlength_spans_with_peak_support(
        spans,
        curves,
        dur,
        timestamps_sec=ts,
        relations_to_prev=["start", "before", "before", "before"],
    )
    assert meta["applied"] is True
    assert 1 in meta["calibrated_indices"]
    assert (cal[1, 1] - cal[1, 0]) < 45.0
    assert cal[1, 0] <= 63.0 <= cal[1, 1]
    # Normal-length spans (dur <= 25s) remain unchanged
    assert np.allclose(cal[0], spans[0], atol=1e-3)
    assert np.allclose(cal[2], spans[2], atol=1e-3)
    # Monotonic order preserved
    assert all(cal[i, 0] <= cal[i + 1, 0] + 1e-5 for i in range(3))

    # Short video (<= 90s) is untouched
    short_out, short_meta = calibrate_overlength_spans_with_peak_support(
        np.array([[2.0, 12.0], [10.0, 42.0], [45.0, 58.0]], dtype=np.float64),
        curves[:3],
        60.0,
    )
    assert short_meta["applied"] is False
    assert np.allclose(short_out, [[2.0, 12.0], [10.0, 42.0], [45.0, 58.0]])


def test_refine_single_event_vpg_span_handles_needle_intro_spike_and_sustained_action() -> None:
    """Issue #5: K=1 refinement must snap sharp short needles (NQ04) without clipping sustained actions (NQ14, NQ17)."""
    from videntra.localization.refine import refine_single_event_vpg_span

    # 1. NQ14-like: Sustained weightlifting plateau [12s, 175s] + single intro logo spike at 5s
    dur14 = 198.0
    ts14 = np.linspace(0.0, dur14, 128, dtype=np.float64)
    sc14 = np.full(128, 0.14, dtype=np.float64)
    sc14[(ts14 >= 12.0) & (ts14 <= 175.0)] = 0.24
    sc14[np.argmin(np.abs(ts14 - 5.0))] = 0.31  # intro logo spike
    s14, e14 = refine_single_event_vpg_span(5.0, 180.0, ts14, sc14, dur14)
    inter14 = max(0.0, min(e14, 175.0) - max(s14, 12.0))
    union14 = max(e14, 175.0) - min(s14, 12.0)
    assert (inter14 / union14) >= 0.65, f"Sustained action clipped by intro spike: ({s14}, {e14})"

    # 2. NQ04-like: Uniform surfing video [0, 115s] with sharp 4s aerial jump peak at 68.7s
    dur04 = 115.3
    ts04 = np.linspace(0.0, dur04, 128, dtype=np.float64)
    sc04 = np.full(128, 0.18, dtype=np.float64)
    sc04[(ts04 >= 66.5) & (ts04 <= 71.0)] = 0.255  # sharp localized peak
    s04, e04 = refine_single_event_vpg_span(0.0, 115.0, ts04, sc04, dur04)
    assert (e04 - s04) <= 30.0, f"Short needle stayed hedged: ({s04}, {e04})"
    assert s04 <= 69.0 <= e04

    # 3. NQ17-like: Broad sustained Tai Chi [34s, 218s] in 227.7s video (~80% duration) -> must NOT cap at 0.45*dur
    dur17 = 227.7
    ts17 = np.linspace(0.0, dur17, 128, dtype=np.float64)
    sc17 = np.full(128, 0.10, dtype=np.float64)
    sc17[(ts17 >= 34.0) & (ts17 <= 218.0)] = 0.25
    s17, e17 = refine_single_event_vpg_span(30.0, 215.0, ts17, sc17, dur17)
    assert (e17 - s17) >= 130.0, f"Sustained Tai Chi truncated by 0.45 cap: ({s17}, {e17})"


def test_strict_disjoint_order_loss_and_boundary_focal_loss() -> None:
    """Wave 2A TDD: strict disjoint order loss skips simultaneous/GT-overlap pairs, focal loss peaks on GT boundaries."""
    from videntra.localization.vpg_transformer import (
        compute_boundary_focal_distribution_loss,
        compute_strict_disjoint_order_loss,
    )

    gt = torch.tensor([[[0.10, 0.30], [0.35, 0.60], [0.65, 0.90]]], dtype=torch.float32)
    # Disjoint predictions -> zero strict loss
    pred_ok = torch.tensor([[[0.10, 0.30], [0.32, 0.58], [0.60, 0.88]]], dtype=torch.float32, requires_grad=True)
    l_ok = compute_strict_disjoint_order_loss(pred_ok, gt)
    assert pytest.approx(float(l_ok.item()), abs=1e-6) == 0.0

    # Overlapping predictions where GT is disjoint -> positive differentiable penalty
    pred_ov = torch.tensor([[[0.10, 0.45], [0.30, 0.60], [0.55, 0.90]]], dtype=torch.float32, requires_grad=True)
    l_ov = compute_strict_disjoint_order_loss(pred_ov, gt)
    assert float(l_ov.item()) > 0.0
    l_ov.backward()
    assert pred_ov.grad is not None and torch.isfinite(pred_ov.grad).all()
    assert float(pred_ov.grad.abs().sum().item()) > 0.0

    # Simultaneous rel_ids == 2 must NEVER be penalized for overlapping
    rel_sim = torch.tensor([[0, 2, 0]], dtype=torch.long)
    gt_sim = torch.tensor([[[0.10, 0.50], [0.20, 0.60], [0.65, 0.90]]], dtype=torch.float32)
    pred_sim_ov = torch.tensor([[[0.10, 0.45], [0.25, 0.60], [0.65, 0.90]]], dtype=torch.float32)
    assert pytest.approx(float(compute_strict_disjoint_order_loss(pred_sim_ov, gt_sim, rel_ids=rel_sim).item()), abs=1e-6) == 0.0

    # Boundary focal distribution loss
    tau = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).unsqueeze(0)
    gt_b = torch.tensor([[[0.20, 0.40], [0.60, 0.80]]], dtype=torch.float32)
    q_s_good = torch.exp(-0.5 * ((tau.unsqueeze(1) - gt_b[:, :, 0:1]) / 0.03) ** 2)
    q_s_good = q_s_good / q_s_good.sum(dim=-1, keepdim=True)
    q_e_good = torch.exp(-0.5 * ((tau.unsqueeze(1) - gt_b[:, :, 1:2]) / 0.03) ** 2)
    q_e_good = q_e_good / q_e_good.sum(dim=-1, keepdim=True)

    # Shifted (bad) boundary predictions
    p_s_bad = torch.exp(-0.5 * ((tau.unsqueeze(1) - (gt_b[:, :, 0:1] + 0.18)) / 0.03) ** 2)
    p_s_bad = (p_s_bad / p_s_bad.sum(dim=-1, keepdim=True)).detach().requires_grad_(True)
    p_e_bad = torch.exp(-0.5 * ((tau.unsqueeze(1) - (gt_b[:, :, 1:2] - 0.15)) / 0.03) ** 2)
    p_e_bad = (p_e_bad / p_e_bad.sum(dim=-1, keepdim=True)).detach().requires_grad_(True)

    l_f_good = compute_boundary_focal_distribution_loss(q_s_good, q_e_good, gt_b, tau, gamma=2.0, sigma=0.03)
    l_f_bad = compute_boundary_focal_distribution_loss(p_s_bad, p_e_bad, gt_b, tau, gamma=2.0, sigma=0.03)
    assert pytest.approx(float(l_f_good.item()), abs=1e-5) == 0.0
    assert float(l_f_bad.item()) > 0.2
    l_f_bad.backward()
    assert p_s_bad.grad is not None and torch.isfinite(p_s_bad.grad).all()
    assert p_e_bad.grad is not None and torch.isfinite(p_e_bad.grad).all()


