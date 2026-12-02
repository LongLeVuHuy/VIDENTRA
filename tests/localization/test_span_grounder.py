"""Unit tests for Soft-Overlap Semi-Markov DP, CrossEventSpanNet, and SpanGrounderLGBM."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from videntra.localization.span_grounder import (
    NUM_FRAME_FEATURES,
    NUM_SPAN_FEATURES,
    CrossEventSpanNet,
    JointMultiEventGrounder,
    SpanGrounderLGBM,
    build_span_net_from_checkpoint,
    extract_multievent_frame_features,
    extract_multievent_span_features,
    save_span_net_checkpoint,
)
from videntra.retrieval.alignment import (
    build_zeroshot_soft_dp_emissions,
    localize_exact_segment_chain_dp,
    localize_soft_overlap_segment_dp,
)


def test_soft_overlap_dp_recovers_overlapping_and_nested_chains() -> None:
    ts = np.linspace(0.5, 47.5, 48, dtype=np.float64)
    k_events, m_v = 2, 48
    emit = np.full((k_events, m_v, m_v), -10.0, dtype=np.float64)
    for a in range(m_v):
        emit[:, a, a:] = -0.2

    # Overlapping pair: event 0 at [4, 24], event 1 at [14, 34] (overlap = 11 frames)
    emit[0, 4, 24] = 3.0
    emit[1, 14, 34] = 3.0

    # Strict non-overlapping DP cannot select both [4, 24] and [14, 34] together
    vis = np.zeros((k_events, m_v), dtype=np.float64)
    vis[0, 4:25] = 0.8
    vis[1, 14:35] = 0.8
    strict_res = localize_exact_segment_chain_dp(ts, vis, relations_to_prev=["start", "before"], v_dur_sec=48.0)
    assert strict_res is not None
    assert strict_res.spans[0].end_sec <= strict_res.spans[1].start_sec + 1e-3

    # Soft-Overlap DP recovers exact overlapping pair
    soft_res = localize_soft_overlap_segment_dp(
        ts, emit, clause_ids=["c0", "c1"], v_dur_sec=48.0, w_gap=0.1, w_ov=0.05, w_edge=0.0, max_ov_ratio=0.5
    )
    assert soft_res is not None
    assert soft_res.spans[0].start_frame_index == 4
    assert soft_res.spans[0].end_frame_index == 24
    assert soft_res.spans[1].start_frame_index == 14
    assert soft_res.spans[1].end_frame_index == 34

    # Nested pair: event 0 at [2, 30], event 1 nested at [10, 22] (`enforce_end_order=False`)
    emit2 = np.full((k_events, m_v, m_v), -5.0, dtype=np.float64)
    for a in range(m_v):
        emit2[:, a, a:] = -0.2
    emit2[0, 2, 30] = 4.0
    emit2[1, 10, 22] = 4.0
    nested_res = localize_soft_overlap_segment_dp(
        ts, emit2, clause_ids=["c0", "c1"], v_dur_sec=48.0, w_gap=0.05, w_ov=0.02, w_edge=0.0, max_ov_ratio=0.5, enforce_end_order=False
    )
    assert nested_res is not None
    assert nested_res.spans[0].start_frame_index == 2
    assert nested_res.spans[0].end_frame_index == 30
    assert nested_res.spans[1].start_frame_index == 10
    assert nested_res.spans[1].end_frame_index == 22


def test_multievent_features_and_zeroshot_emissions_resolution_invariant() -> None:
    rng = np.random.default_rng(7)
    for m_v in (48, 128):
        ts = np.linspace(0.5, 99.5, m_v)
        curves = {
            "pe_bigg": rng.normal(0.2, 0.05, size=(3, m_v)).astype(np.float32),
            "pe_l": rng.normal(0.2, 0.05, size=(3, m_v)).astype(np.float32),
            "sig400": rng.normal(0.15, 0.04, size=(3, m_v)).astype(np.float32),
        }
        embs = {"pe_bigg": rng.normal(size=(m_v, 16)).astype(np.float32)}
        fctx = extract_multievent_frame_features(ts, 100.0, curves, frame_embeddings_by_backbone=embs)
        assert fctx["seq_x"].shape == (3, m_v, NUM_FRAME_FEATURES)
        assert np.all(np.isfinite(fctx["seq_x"]))

        x_sp, ta, tb, le_a, re_a = extract_multievent_span_features(ts, 100.0, fctx)
        expected_s = (m_v * (m_v + 1)) // 2
        assert x_sp.shape == (3, expected_s, NUM_SPAN_FEATURES)
        assert len(ta) == expected_s and len(tb) == expected_s
        assert len(le_a) == m_v and len(re_a) == m_v
        assert np.all(np.isfinite(x_sp))

        zs = build_zeroshot_soft_dp_emissions(ts, curves["pe_bigg"], frame_embeddings=embs["pe_bigg"])
        assert zs.shape == (3, m_v, m_v)
        assert np.all(np.isfinite(zs[:, ta, tb]))


def test_cross_event_span_net_forward_backward_save_load(tmp_path: Path) -> None:
    net = CrossEventSpanNet(d_in=NUM_FRAME_FEATURES, d_hid=32, d_sp=24, base_m=48)
    x = torch.randn(3, 48, NUM_FRAME_FEATURES, requires_grad=True)
    iou_l, p05_l, fr_l, pb = net(x)
    assert iou_l.shape == (3, (48 * 49) // 2)
    assert p05_l.shape == iou_l.shape
    assert fr_l.shape == (3, 48, 3)
    assert pb is not None and pb.shape == (2, 48, 48)

    loss = iou_l.mean() + p05_l.mean() + fr_l.mean() + pb.mean()
    loss.backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))

    ckpt = tmp_path / "net.pt"
    save_span_net_checkpoint(net, ckpt)
    loaded = build_span_net_from_checkpoint(ckpt)
    net.eval()
    g1, p1, b1 = net.predict_maps(x.detach().numpy())
    g2, p2, b2 = loaded.predict_maps(x.detach().numpy())
    assert np.allclose(g1, g2, atol=1e-6)
    assert np.allclose(p1, p2, atol=1e-6)
    assert b1 is not None and b2 is not None and np.allclose(b1, b2, atol=1e-6)

    # Also test M=128 bilinear upsampling path
    x128 = np.random.default_rng(3).normal(size=(3, 128, NUM_FRAME_FEATURES)).astype(np.float32)
    g128, p128, b128 = loaded.predict_maps(x128, target_m=128)
    assert g128.shape == (3, 128, 128)
    assert p128.shape == (3, 128, 128)
    assert b128 is not None and b128.shape == (2, 128, 128)


def test_cross_event_span_net_batch_equivalence() -> None:
    net = CrossEventSpanNet(d_in=NUM_FRAME_FEATURES, d_hid=32, d_sp=24, base_m=48)
    net.eval()
    x0 = torch.randn(4, 48, NUM_FRAME_FEATURES)
    x1 = x0 * 0.5
    xb = torch.stack([x0, x1], dim=0)
    with torch.no_grad():
        bi, bp, bf, bpb = net.forward_batch(xb)
        s0 = net(x0)
        s1 = net(x1)
    assert torch.allclose(bi[0], s0[0], atol=1e-4)
    assert torch.allclose(bp[1], s1[1], atol=1e-4)
    assert torch.allclose(bf[0], s0[2], atol=1e-4)
    assert bpb is not None and s0[3] is not None and torch.allclose(bpb[0], s0[3], atol=1e-4)


def test_lgbm_span_grounder_and_joint_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n_rows = 400
    x_tr = rng.normal(size=(n_rows, NUM_SPAN_FEATURES)).astype(np.float32)
    y_tr = (1.0 / (1.0 + np.exp(-x_tr[:, 0]))).astype(np.float32)
    lgb_m = SpanGrounderLGBM.fit(x_tr, y_tr, num_boost_round=15, num_leaves=15, seed=7)
    lgb_m.save(tmp_path)
    loaded_lgb = SpanGrounderLGBM.load(tmp_path)

    ta128, tb128 = np.triu_indices(128)
    x128_sp = rng.normal(size=(2, len(ta128), NUM_SPAN_FEATURES)).astype(np.float32)
    gi128, gp128 = loaded_lgb.predict_span_scores(x128_sp, ta128, tb128, 128)
    assert gi128.shape == (2, 128, 128) and gp128.shape == (2, 128, 128)
    assert np.all((gi128[:, ta128, tb128] >= 0.0) & (gi128[:, ta128, tb128] <= 1.0))
    assert np.all((gp128[:, ta128, tb128] >= 1e-6) & (gp128[:, ta128, tb128] <= 1.0))
    la128, lb128 = np.tril_indices(128, k=-1)
    assert np.all(np.isneginf(gi128[:, la128, lb128])) and np.all(np.isneginf(gp128[:, la128, lb128]))

    net = CrossEventSpanNet(d_in=NUM_FRAME_FEATURES, d_hid=24, d_sp=16, base_m=48)
    save_span_net_checkpoint(net, tmp_path / "cross_event_span_net_s0.pt")

    joint = JointMultiEventGrounder.from_dir(tmp_path)
    assert len(joint.span_nets) == 1
    assert joint.lgbm is not None

    ts = np.linspace(0.5, 47.5, 48)
    curves = {
        "pe_bigg": rng.normal(size=(2, 48)).astype(np.float32),
        "pe_l": rng.normal(size=(2, 48)).astype(np.float32),
        "sig400": rng.normal(size=(2, 48)).astype(np.float32),
    }
    res = joint.localize(ts, 48.0, curves, clause_ids=["c0", "c1"], clause_texts=["a", "b"])
    assert res is not None and len(res.spans) == 2
    assert all(sp.end_sec > sp.start_sec for sp in res.spans)


def _solve_pairwise_soft_dp_oracle(
    emit_scores: np.ndarray,
    *,
    w_gap: float = 0.8,
    w_ov: float = 0.6,
    w_edge: float = 0.2,
    max_ov_ratio: float = 0.5,
    enforce_end_order: bool = True,
) -> tuple[float, list[tuple[int, int]]] | None:
    """Reference loop oracle matching original `_solve_pairwise_soft_dp` tie-breaking."""
    k_events, m_v, _ = emit_scores.shape
    tri_mask = np.triu(np.ones((m_v, m_v), dtype=bool))
    idx = np.arange(m_v)
    e0 = np.where(tri_mask, emit_scores[0].astype(np.float64), -np.inf)
    if k_events >= 2 and w_edge != 0.0:
        e0 = e0 - w_edge * (idx[:, None] / float(m_v))
    if k_events == 1:
        a0, b0 = divmod(int(np.argmax(e0)), m_v)
        v0 = float(e0[a0, b0])
        return (v0, [(a0, b0)]) if np.isfinite(v0) else None
    a_grid, bp_grid = idx[:, None], idx[None, :]
    ov_frames = np.maximum(0, bp_grid - a_grid + 1)
    max_ov = max(0, int(round(max_ov_ratio * m_v)))
    valid_abp = (bp_grid < a_grid) if max_ov_ratio <= 0.0 else (ov_frames <= max_ov)
    base_trans = np.where(valid_abp, -w_gap * (np.maximum(0, a_grid - bp_grid - 1) / m_v) - w_ov * (ov_frames / m_v), -np.inf)
    dp = np.full((k_events, m_v, m_v), -np.inf, dtype=np.float64)
    pa = np.full((k_events, m_v, m_v), -1, dtype=np.int32)
    pb = np.full((k_events, m_v, m_v), -1, dtype=np.int32)
    dp[0] = e0
    for k in range(1, k_events):
        prev = dp[k - 1]
        pref_v = np.maximum.accumulate(prev, axis=0)
        pref_pa = np.zeros((m_v, m_v), dtype=np.int32)
        for a_i in range(1, m_v):
            pref_pa[a_i] = np.where(prev[a_i] > pref_v[a_i - 1], a_i, pref_pa[a_i - 1])
        cand = pref_v + base_trans
        ek = np.where(tri_mask, emit_scores[k].astype(np.float64), -np.inf)
        if k == k_events - 1 and w_edge != 0.0:
            ek = ek - w_edge * ((m_v - 1 - idx[None, :]) / float(m_v))
        if enforce_end_order:
            row_max = np.maximum.accumulate(cand, axis=1)
            row_pb = np.zeros((m_v, m_v), dtype=np.int32)
            for b_i in range(1, m_v):
                row_pb[:, b_i] = np.where(cand[:, b_i] > row_max[:, b_i - 1], b_i, row_pb[:, b_i - 1])
            valid = tri_mask & np.isfinite(row_max) & np.isfinite(ek)
            dp[k] = np.where(valid, row_max + ek, -np.inf)
            pb[k] = np.where(valid, row_pb, -1)
            pa[k] = np.where(valid, pref_pa[idx[:, None], row_pb], -1)
        else:
            best_bp = np.argmax(cand, axis=1)
            best_v = cand[idx, best_bp]
            valid = tri_mask & np.isfinite(best_v[:, None]) & np.isfinite(ek)
            dp[k] = np.where(valid, best_v[:, None] + ek, -np.inf)
            pb[k] = np.where(valid, best_bp[:, None], -1)
            pa[k] = np.where(valid, pref_pa[idx, best_bp][:, None], -1)
    ca, cb = divmod(int(np.argmax(dp[k_events - 1])), m_v)
    best_t = float(dp[k_events - 1, ca, cb])
    if not np.isfinite(best_t):
        return None
    spans = [(ca, cb)]
    for k in range(k_events - 1, 0, -1):
        ca, cb = int(pa[k, ca, cb]), int(pb[k, ca, cb])
        spans.append((ca, cb))
    spans.reverse()
    return best_t, spans


def test_soft_overlap_dp_vectorized_parity_and_compute_reverse() -> None:
    from videntra.retrieval.alignment import _solve_pairwise_soft_dp

    rng = np.random.default_rng(123)
    for m_v in (48, 128):
        emit = rng.choice([-np.inf, -1.5, 0.0, 0.5, 0.5, 1.25], size=(4, m_v, m_v))
        for eeo in (True, False):
            ref = _solve_pairwise_soft_dp_oracle(emit, enforce_end_order=eeo)
            got = _solve_pairwise_soft_dp(emit, enforce_end_order=eeo)
            assert (ref is None) == (got is None)
            if ref is not None and got is not None:
                assert ref[0] == got[0]
                assert ref[1] == got[1]

    ts = np.linspace(0.5, 47.5, 48)
    emit_sm = rng.normal(size=(3, 48, 48))
    res_full = localize_soft_overlap_segment_dp(ts, emit_sm, v_dur_sec=48.0, compute_reverse=True)
    res_fast = localize_soft_overlap_segment_dp(ts, emit_sm, v_dur_sec=48.0, compute_reverse=False)
    assert res_full is not None and res_fast is not None
    assert res_fast.avg_score == res_full.avg_score
    assert res_fast.spans == res_full.spans


def test_extract_span_features_strided_exact_parity() -> None:
    rng = np.random.default_rng(19)
    m_v = 128
    ts = np.linspace(0.5, 127.5, m_v)
    curves = {b: rng.normal(0.2, 0.08, size=(3, m_v)).astype(np.float32) for b in ("pe_bigg", "pe_l", "sig400")}
    embs = {"pe_bigg": rng.normal(size=(m_v, 16)).astype(np.float32)}
    fctx = extract_multievent_frame_features(ts, 128.0, curves, frame_embeddings_by_backbone=embs)

    x_full, ta_full, tb_full, le_f, re_f = extract_multievent_span_features(ts, 128.0, fctx, stride=1)
    mask = (ta_full % 2 == 0) & (tb_full % 2 == 0)
    x_str, ta_str, tb_str, le_s, re_s = extract_multievent_span_features(ts, 128.0, fctx, stride=2)
    assert np.array_equal(ta_str, ta_full[mask])
    assert np.array_equal(tb_str, tb_full[mask])
    assert np.array_equal(le_s, le_f) and np.array_equal(re_s, re_f)
    assert np.allclose(x_str, x_full[:, mask, :], atol=1e-6)


def test_cross_event_span_net_predict_maps_batch_parity() -> None:
    net = CrossEventSpanNet(d_in=NUM_FRAME_FEATURES, d_hid=32, d_sp=24, base_m=48).eval()
    rng = np.random.default_rng(5)
    for m_v in (48, 128):
        bx = rng.normal(size=(4, 3, m_v, NUM_FRAME_FEATURES)).astype(np.float32)
        bi, bp, bpb = net.predict_maps_batch(bx, target_m=m_v)
        for idx in range(bx.shape[0]):
            si, sp, spb = net.predict_maps(bx[idx], target_m=m_v)
            assert np.allclose(bi[idx], si, atol=1e-4)
            assert np.allclose(bp[idx], sp, atol=1e-4)
            assert bpb is not None and spb is not None and np.allclose(bpb[idx], spb, atol=1e-4)


def test_grounder_upgrade_internal_split_and_ablation_resolver() -> None:
    from scripts.run_activitynet_grounder_upgrade import _resolve_ablation_cfg, _split_train_clean_internal

    recs = [
        {
            "query_id": f"q{i}",
            "video_id": f"v{i}",
            "source_group_id": f"g{i}",
            "task_kind": "captions",
            "annotation_source": "train",
        }
        for i in range(40)
    ]
    manifest = {"activitynet": {"records": recs}}
    tr1, va1 = _split_train_clean_internal(manifest, val_count=10, seed=42)
    tr2, va2 = _split_train_clean_internal(manifest, val_count=10, seed=42)
    assert len(tr1["activitynet"]["records"]) == 30
    assert len(va1["activitynet"]["records"]) == 10
    assert set(tr1["activitynet"]["source_groups"]).isdisjoint(set(va1["activitynet"]["source_groups"]))
    assert tr1["activitynet"]["source_groups"] == tr2["activitynet"]["source_groups"]
    assert va1["activitynet"]["source_groups"] == va2["activitynet"]["source_groups"]

    net_only_cfg = {
        "w_net_iou": 1.0,
        "w_net_logp": 0.2,
        "w_lgb_iou": 0.0,
        "w_lgb_logp": 0.0,
        "w_pair_net": 0.08,
        "w_gap": 1.2,
        "w_ov": 0.9,
        "w_edge": 0.25,
        "max_ov_ratio": 0.4,
        "enforce_end_order": True,
        "use_dense128": True,
        "w_dp_rank": 3.0,
    }
    sweep_top = [
        {"obj": 0.36, "cfg": net_only_cfg},
        {
            "obj": 0.31,
            "cfg": {
                **net_only_cfg,
                "w_net_iou": 0.0,
                "w_net_logp": 0.0,
                "w_pair_net": 0.0,
                "w_lgb_iou": 1.0,
                "w_lgb_logp": 0.15,
                "w_gap": 0.8,
            },
        },
    ]
    lgb_resolved = _resolve_ablation_cfg(net_only_cfg, "lgb_only", sweep_top=sweep_top)
    assert lgb_resolved["w_lgb_iou"] == 1.0 and lgb_resolved["w_lgb_logp"] == 0.15
    assert lgb_resolved["w_net_iou"] == 0.0 and lgb_resolved["w_pair_net"] == 0.0
    assert lgb_resolved["w_gap"] == 0.8

    lgb_fallback = _resolve_ablation_cfg(net_only_cfg, "lgb_only", sweep_top=[{"obj": 0.36, "cfg": net_only_cfg}])
    assert lgb_fallback["w_lgb_iou"] > 0.0 and lgb_fallback["w_net_iou"] == 0.0


def test_extract_top_emission_spans_nms_and_tiebreak() -> None:
    from videntra.localization.span_grounder import extract_top_emission_spans

    m_v = 10
    emit = np.full((2, m_v, m_v), -np.inf, dtype=np.float64)
    ts = [float(i * 2.0 + 0.5) for i in range(m_v)]
    ords = [i * 10 for i in range(m_v)]
    # Clause 0: two nearly identical spans (tIoU > 0.8), plus tied spans for ordinal tie-break
    emit[0, 1, 8] = 2.0
    emit[0, 1, 7] = 1.9  # high tIoU with [1, 8] -> should be suppressed
    emit[0, 4, 6] = 1.5
    emit[0, 2, 4] = 1.5  # ties with [4, 6]; smaller ordinal comes first!
    emit[0, 0, 1] = 1.0

    # Clause 1: only 2 finite spans
    emit[1, 3, 5] = 0.8
    emit[1, 6, 9] = 1.2

    res = extract_top_emission_spans(emit, ts, v_dur_sec=20.0, frame_ordinals=ords, clause_ids=["c0", "c1"], top_n=5, nms_tiou=0.8)
    assert len(res) == 2
    assert res[0]["clause_id"] == "c0"
    spans0 = res[0]["top_spans"]
    assert len(spans0) == 4  # [1, 7] was suppressed (>0.8 tIoU with [1, 8])
    assert spans0[0]["start_frame_index"] == 10 and spans0[0]["end_frame_index"] == 80
    # Tie-break: ordinal 20..40 strictly before 40..60
    assert spans0[1]["start_frame_index"] == 20 and spans0[2]["start_frame_index"] == 40
    assert res[1]["kept_count"] == 2
    assert res[1]["top_spans"][0]["score"] == 1.2


def test_predict_maps_direct_high_res_non_uniform_and_short_video() -> None:
    from videntra.localization.span_grounder import NUM_FRAME_FEATURES, CrossEventSpanNet, JointMultiEventGrounder

    rng = np.random.default_rng(123)
    net = CrossEventSpanNet(d_in=NUM_FRAME_FEATURES, d_hid=32, d_sp=16, base_m=16, use_span_2d_conv=True)

    # Exact parity at m_v == base_m
    x_eq = rng.normal(size=(3, 16, NUM_FRAME_FEATURES)).astype(np.float32)
    gi0, gp0, pb0 = net.predict_maps(x_eq, direct_high_res=False)
    gi1, gp1, pb1 = net.predict_maps(x_eq, direct_high_res=True)
    assert np.allclose(np.nan_to_num(gi0, neginf=0.0), np.nan_to_num(gi1, neginf=0.0), atol=1e-5)
    assert np.allclose(np.nan_to_num(gp0, neginf=0.0), np.nan_to_num(gp1, neginf=0.0), atol=1e-5)
    assert pb0 is not None and pb1 is not None and np.allclose(pb0, pb1, atol=1e-5)

    # High resolution m_v=64 > base_m=16 (single + batch)
    x_hi = rng.normal(size=(3, 64, NUM_FRAME_FEATURES)).astype(np.float32)
    gi_hi, gp_hi, pb_hi = net.predict_maps(x_hi, direct_high_res=True)
    assert gi_hi.shape == (3, 64, 64) and gp_hi.shape == (3, 64, 64)
    assert pb_hi is not None and pb_hi.shape == (2, 64, 64)
    assert np.isfinite(gi_hi[0, 5, 20]) and np.isneginf(gi_hi[0, 20, 5])

    gi_hb, gp_hb, pb_hb = net.predict_maps_batch(np.stack([x_hi, x_hi], axis=0), direct_high_res=True)
    assert gi_hb.shape == (2, 3, 64, 64) and pb_hb is not None and pb_hb.shape == (2, 2, 64, 64)
    assert np.allclose(np.nan_to_num(gi_hb[0], neginf=0.0), np.nan_to_num(gi_hi, neginf=0.0), atol=1e-5)

    # Short video m_v=12 < base_m=16 with non-uniform PTS
    pts_short = np.array([0.2, 0.7, 1.1, 2.4, 3.0, 4.9, 6.2, 7.5, 9.1, 10.4, 11.2, 13.0], dtype=np.float64)
    dur_short = 14.5
    grounder = JointMultiEventGrounder(span_nets=[net])
    trace_d: dict[str, object] = {}
    res_short = grounder.localize(
        pts_short,
        dur_short,
        {"sig400": rng.normal(size=(2, 12)).astype(np.float32)},
        clause_ids=["a", "b"],
        direct_high_res=True,
        trace_out=trace_d,
    )
    assert res_short is not None and len(res_short.spans) == 2
    for sp in res_short.spans:
        assert 0.0 <= sp.start_sec <= sp.end_sec <= dur_short
    assert trace_d["m_v"] == 12 and len(trace_d["clauses"]) == 2


def test_frame_heads_emission_activation_and_lgbm_coarse_to_fine_exact(tmp_path: Path) -> None:
    from videntra.localization.span_grounder import (
        NUM_FRAME_FEATURES,
        NUM_SPAN_FEATURES,
        CrossEventSpanNet,
        JointMultiEventGrounder,
        SpanGrounderLGBM,
        extract_multievent_frame_features,
        extract_multievent_span_features,
    )

    rng = np.random.default_rng(42)
    net = CrossEventSpanNet(d_in=NUM_FRAME_FEATURES, d_hid=24, d_sp=16, base_m=16)
    x = rng.normal(size=(2, 24, NUM_FRAME_FEATURES)).astype(np.float32)
    out3 = net.predict_maps(x, target_m=24, return_frame_probs=False)
    out4 = net.predict_maps(x, target_m=24, return_frame_probs=True)
    assert len(out3) == 3 and len(out4) == 4
    fr_p = out4[3]
    assert fr_p.shape == (2, 24, 3)
    assert np.all((fr_p >= 0.0) & (fr_p <= 1.0))

    # LGBM coarse-to-fine exact refinement must match full unstrided LGBM at top peak spans
    x_tr = rng.normal(size=(250, NUM_SPAN_FEATURES)).astype(np.float32)
    y_tr = np.clip(0.5 + 0.3 * x_tr[:, 0] - 0.2 * np.abs(x_tr[:, 1]), 0.0, 1.0).astype(np.float32)
    lgb_m = SpanGrounderLGBM.fit(x_tr, y_tr, num_boost_round=15, num_leaves=15, seed=9)

    ts96 = np.linspace(0.5, 95.5, 96)
    curves96 = {"sig400": rng.normal(size=(2, 96)).astype(np.float32)}
    fctx = extract_multievent_frame_features(ts96, 96.0, curves96)
    x_sp, ta, tb, _, _ = extract_multievent_span_features(ts96, 96.0, fctx)

    gi_exact, gp_exact = lgb_m.predict_span_scores(x_sp, ta, tb, 96, stride_above_m=999)
    gi_ctf, gp_ctf = lgb_m.predict_span_scores(x_sp, ta, tb, 96, stride_above_m=32, coarse_to_fine_radius=4, coarse_top_k=16)
    # Every refined top peak in gi_ctf must have exact equality with gi_exact (not interpolated!)
    for k in range(2):
        flat_top = int(np.argmax(np.where(np.isfinite(gi_ctf[k]), gi_ctf[k], -np.inf)))
        a_top, b_top = divmod(flat_top, 96)
        assert abs(gi_ctf[k, a_top, b_top] - gi_exact[k, a_top, b_top]) < 1e-6

    # JointMultiEventGrounder honors w_frame_bound / w_frame_in + lgb_coarse_to_fine_radius
    joint = JointMultiEventGrounder(span_nets=[net], lgbm=lgb_m)
    e_base, _, _ = joint.predict_emissions(ts96, 96.0, curves96)
    e_fr, _, _ = joint.predict_emissions(ts96, 96.0, curves96, w_frame_bound=0.15, w_frame_in=0.15, lgb_coarse_to_fine_radius=3)
    assert not np.allclose(np.nan_to_num(e_base, neginf=0.0), np.nan_to_num(e_fr, neginf=0.0))


def test_grounder_v5_32d_features_checkpoint_roundtrip_and_auto_detection(tmp_path: Path) -> None:
    from videntra.localization.span_grounder import (
        NUM_FRAME_FEATURES,
        NUM_FRAME_FEATURES_V5,
        CrossEventSpanNet,
        JointMultiEventGrounder,
        build_span_net_from_checkpoint,
        extract_multievent_frame_features,
        save_span_net_checkpoint,
    )

    assert NUM_FRAME_FEATURES == 24
    assert NUM_FRAME_FEATURES_V5 == 32

    rng = np.random.default_rng(99)
    m_v = 20
    ts = np.array([0.3, 0.8, 1.5, 2.9, 4.0, 6.5, 9.0, 10.2, 11.1, 13.0, 15.5, 18.0, 19.2, 20.5, 22.0, 24.5, 27.0, 28.1, 29.5, 31.0])
    dur = 34.0
    curves = {"sig400": rng.normal(size=(3, m_v)).astype(np.float32)}
    cl_embs = rng.normal(size=(3, 16)).astype(np.float32)
    cl_embs /= np.linalg.norm(cl_embs, axis=1, keepdims=True)
    # Force clause 0 & 2 identical to verify sim_next/sim_prev channels
    cl_txts = ["a man opens the fridge", "he grabs milk", "he pours a full tall glass of milk slowly"]
    rels = ["start", "simultaneous", "before"]

    fctx24 = extract_multievent_frame_features(ts, dur, curves, use_v5_features=False)
    fctx32 = extract_multievent_frame_features(
        ts, dur, curves, clause_embeddings=cl_embs, clause_texts=cl_txts, relations_to_prev=rels, use_v5_features=True
    )
    assert fctx24["seq_x"].shape == (3, m_v, 24)
    assert fctx32["seq_x"].shape == (3, m_v, 32)
    assert np.all(np.isfinite(fctx32["seq_x"]))
    # Channel 26 = word_share_k: clause 2 has 9 words vs clause 1 has 3 words
    assert float(fctx32["seq_x"][2, 0, 26]) > float(fctx32["seq_x"][1, 0, 26])
    # Channel 27 = rel_is_simul: clause 1 is simultaneous, others 0
    assert float(fctx32["seq_x"][1, 0, 27]) == 1.0 and float(fctx32["seq_x"][2, 0, 27]) == 0.0
    # Channel 28 = voronoi_dt_frac matches non-uniform intervals
    assert abs(float(np.sum(fctx32["seq_x"][0, :, 28])) - 1.0) < 1e-5

    net32 = CrossEventSpanNet(d_in=NUM_FRAME_FEATURES_V5, d_hid=32, d_sp=16, base_m=16, use_span_2d_conv=True)
    ckpt32 = tmp_path / "cross_event_span_net_v5.pt"
    save_span_net_checkpoint(net32, ckpt32)
    restored32 = build_span_net_from_checkpoint(ckpt32, device="cpu")
    assert restored32.d_in == 32

    joint32 = JointMultiEventGrounder(span_nets=[restored32])
    res = joint32.localize(
        ts, dur, curves,
        clause_ids=["e0", "e1", "e2"],
        clause_texts=cl_txts,
        relations_to_prev=rels,
        clause_embeddings=cl_embs,
        use_pts_space=True,
    )
    assert res is not None and len(res.spans) == 3
