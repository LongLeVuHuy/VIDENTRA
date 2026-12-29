"""Unit tests for Full-Chain Hit@1 upgrades (`k_scale_overlap`, `use_span_2d_conv`, LTR guard, DP rerank)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from videntra.localization.span_grounder import (
    NUM_FRAME_FEATURES,
    CrossEventSpanNet,
    JointMultiEventGrounder,
    build_span_net_from_checkpoint,
    save_span_net_checkpoint,
)
from videntra.retrieval.alignment import _solve_pairwise_soft_dp, localize_soft_overlap_segment_dp


def test_solve_pairwise_soft_dp_k_scale_overlap_tightens_long_chains() -> None:
    k_ev, m_v = 5, 16
    emit = np.full((k_ev, m_v, m_v), -10.0, dtype=np.float64)
    # Construct wide overlapping span (len 10, ov <= 0.65*16=10 allowed by base, disallowed when k_scale_overlap=True)
    for k in range(k_ev):
        emit[k, k, min(m_v - 1, k + 9)] = 0.99  # overlapping wide span across events
        st = min(m_v - 3, k * 3)
        emit[k, st, st + 2] = 0.78  # clean disjoint sequential span (len 3)

    _, spans_base = _solve_pairwise_soft_dp(
        emit, w_gap=0.4, w_ov=0.3, w_edge=0.1, max_ov_ratio=0.65, k_scale_overlap=False
    ) or (0.0, [])
    _, spans_scaled = _solve_pairwise_soft_dp(
        emit, w_gap=0.4, w_ov=0.3, w_edge=0.1, max_ov_ratio=0.65, k_scale_overlap=True
    ) or (0.0, [])

    assert len(spans_base) == k_ev
    assert len(spans_scaled) == k_ev
    base_avg_len = float(np.mean([b - a + 1 for a, b in spans_base]))
    scaled_avg_len = float(np.mean([b - a + 1 for a, b in spans_scaled]))
    assert scaled_avg_len < base_avg_len
    assert all(b - a <= 3 for a, b in spans_scaled)


def test_cross_event_span_net_2d_conv_checkpoint_roundtrip(tmp_path: Path) -> None:
    net = CrossEventSpanNet(d_in=NUM_FRAME_FEATURES, d_hid=32, d_sp=16, base_m=12, use_span_2d_conv=True)
    x = torch.randn(3, 12, NUM_FRAME_FEATURES)
    iou_l, p05_l, fr_l, pb = net(x)
    assert iou_l.shape == (3, 12 * 13 // 2)
    assert p05_l.shape == iou_l.shape
    assert fr_l.shape == (3, 12, 3)
    assert pb is not None and pb.shape == (2, 12, 12)

    ckpt = tmp_path / "span_v3.pt"
    save_span_net_checkpoint(net, ckpt)
    restored = build_span_net_from_checkpoint(ckpt, device="cpu")
    assert restored.use_span_2d_conv is True
    assert restored.span_2d_conv is not None

    with torch.no_grad():
        net.eval()
        r_iou, r_p05, _, _ = restored(x)
        e_iou, e_p05, _, _ = net(x)
        assert torch.allclose(r_iou, e_iou, atol=1e-5)
        assert torch.allclose(r_p05, e_p05, atol=1e-5)

    # Also test Grounder localize with k_scale_overlap=True
    grounder = JointMultiEventGrounder(span_nets=[restored])
    ts = np.linspace(1.0, 24.0, 12)
    curves = {"sig400": np.random.default_rng(7).normal(size=(4, 12)).astype(np.float32)}
    res = grounder.localize(ts, 25.0, curves, k_scale_overlap=True)
    assert res is not None and len(res.spans) == 4


def test_localize_soft_overlap_segment_dp_backcompat_default() -> None:
    ts = np.linspace(0.5, 10.0, 10)
    emit = np.random.default_rng(1).normal(size=(3, 10, 10)).astype(np.float64)
    r1 = localize_soft_overlap_segment_dp(ts, emit, w_gap=0.4, w_ov=0.3, max_ov_ratio=0.65)
    r2 = localize_soft_overlap_segment_dp(ts, emit, w_gap=0.4, w_ov=0.3, max_ov_ratio=0.65, k_scale_overlap=False)
    assert r1 is not None and r2 is not None
    assert r1.spans == r2.spans


def test_grounder_backend_telemetry_and_clean_fallback(tmp_path: Path) -> None:
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        enable_grounder_v2=True,
        grounder_v2_dir=tmp_path,
        multibackbone_features_dir=None,
    )
    rng = np.random.default_rng(42)
    net = CrossEventSpanNet(d_in=NUM_FRAME_FEATURES, d_hid=32, d_sp=16, base_m=12, use_span_2d_conv=False)
    pipe._grounder_v2 = JointMultiEventGrounder(span_nets=[net])
    pipe._grounder_v2_load_attempted = True
    pipe.video_durations["v_ok"] = 24.0
    pipe.video_durations["v_missing"] = 24.0

    cand_ts = np.linspace(1.0, 23.0, 12).tolist()
    cand_ords = list(range(12))
    cl_sims = rng.normal(size=(2, 12)).astype(np.float32)

    # 1. Default local mode (multibackbone_features_dir=None)
    tel_local: dict[str, object] = {}
    res_local = pipe._localize_with_grounder_v2(
        "v_ok", cand_ts, cand_ords, cl_sims, ["c0", "c1"], ["first action", "second action"], ["start", "before"],
        telemetry_out=tel_local,
    )
    assert res_local is not None and len(res_local.spans) == 2
    assert tel_local["backend"] == "local_siglip2_1bb"
    assert tel_local["reason"] == "local_siglip2_1bb_ok"
    assert tel_local["fallback_used"] is False

    # 2. Configure 3-backbone store in memory
    pipe.multibackbone_features_dir = tmp_path
    pipe._mb_store_attempted = True
    pipe._mb_store = {
        "frame_data": {
            "full::v_ok": {
                "duration": 24.0,
                "ordinals": np.arange(12, dtype=np.int64),
                "pts_sec": np.linspace(1.0, 23.0, 12),
                "pe_bigg": rng.normal(size=(12, 16)).astype(np.float32),
                "pe_l": rng.normal(size=(12, 16)).astype(np.float32),
                "sig400": rng.normal(size=(12, 16)).astype(np.float32),
            }
        },
        "tmap": {"first action": 0, "second action": 1},
        "norm_tmap": {"first action": 0, "second action": 1},
        "norm_fn": lambda s: s.strip().lower(),
        "tvecs": {
            "pe_bigg": rng.normal(size=(2, 16)).astype(np.float32),
            "pe_l": rng.normal(size=(2, 16)).astype(np.float32),
            "sig400": rng.normal(size=(2, 16)).astype(np.float32),
        },
    }

    # All clauses hit
    tel_3bb: dict[str, object] = {}
    res_3bb = pipe._localize_with_grounder_v2(
        "v_ok", cand_ts, cand_ords, cl_sims, ["c0", "c1"], ["first action", "second action"], ["start", "before"],
        telemetry_out=tel_3bb,
    )
    assert res_3bb is not None and [s.clause_id for s in res_3bb.spans] == ["c0", "c1"]
    assert tel_3bb["backend"] == "multibackbone_3bb"
    assert tel_3bb["reason"] == "multibackbone_3bb_ok"
    assert tel_3bb["fallback_used"] is False

    # One clause misses -> must fall back cleanly to local, preserving clause order without row-0 substitution
    tel_miss_cl: dict[str, object] = {}
    res_miss_cl = pipe._localize_with_grounder_v2(
        "v_ok", cand_ts, cand_ords, cl_sims, ["c0", "c1"], ["first action", "brand new clause"], ["start", "before"],
        telemetry_out=tel_miss_cl,
    )
    assert res_miss_cl is not None and [s.clause_id for s in res_miss_cl.spans] == ["c0", "c1"]
    assert tel_miss_cl["backend"] == "local_siglip2_1bb"
    assert tel_miss_cl["reason"] == "missing_clause_text"
    assert tel_miss_cl["fallback_used"] is True
    assert tel_miss_cl["missing_clauses"] == ["brand new clause"]

    # Missing video shard
    tel_miss_vid: dict[str, object] = {}
    res_miss_vid = pipe._localize_with_grounder_v2(
        "v_missing", cand_ts, cand_ords, cl_sims, ["c0", "c1"], ["first action", "second action"], ["start", "before"],
        telemetry_out=tel_miss_vid,
    )
    assert res_miss_vid is not None and len(res_miss_vid.spans) == 2
    assert tel_miss_vid["backend"] == "local_siglip2_1bb"
    assert tel_miss_vid["reason"] == "missing_video_shard"
    assert tel_miss_vid["fallback_used"] is True

    # Near-match clause prefix ("first action extra") must NOT fuzzy-match "first action" (index 0)
    tel_fuzzy: dict[str, object] = {}
    res_fuzzy = pipe._localize_with_grounder_v2(
        "v_ok", cand_ts, cand_ords, cl_sims, ["c0", "c1"], ["first action extra", "second action"], ["start", "before"],
        telemetry_out=tel_fuzzy,
    )
    assert res_fuzzy is not None and [s.clause_id for s in res_fuzzy.spans] == ["c0", "c1"]
    assert tel_fuzzy["backend"] == "local_siglip2_1bb"
    assert tel_fuzzy["reason"] == "missing_clause_text"
    assert tel_fuzzy["missing_clauses"] == ["first action extra"]


def test_text_cache_key_isolates_encoder_revision(tmp_path: Path) -> None:
    from videntra.retrieval.unified_pipeline import TextEmbeddingDiskCache

    cache_file = tmp_path / "namespaced_text_cache.npz"
    v1 = np.ones(8, dtype=np.float32) * 0.25
    v2 = np.ones(8, dtype=np.float32) * -0.75

    c_rev1 = TextEmbeddingDiskCache(cache_file, namespace="siglip2|proc-v1|revA")
    c_rev1.set("person opens a door", v1)
    c_rev1.save()

    c_rev2 = TextEmbeddingDiskCache(cache_file, namespace="siglip2|proc-v1|revB")
    assert c_rev2.get("person opens a door") is None
    c_rev2.set("person opens a door", v2)
    c_rev2.save()

    reloaded1 = TextEmbeddingDiskCache(cache_file, namespace="siglip2|proc-v1|revA")
    reloaded2 = TextEmbeddingDiskCache(cache_file, namespace="siglip2|proc-v1|revB")
    assert np.allclose(reloaded1.get("person opens a door"), v1)
    assert np.allclose(reloaded2.get("person opens a door"), v2)
    assert reloaded1.normalize_key("person opens a door", namespace="revA") != reloaded1.normalize_key("person opens a door", namespace="revB")


def test_default_grounder_selection_separates_1bb_and_3bb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    monkeypatch.chdir(tmp_path)
    assert UnifiedMultimodalSearchPipeline(lazy_load=True, rules_only=True).grounder_v2_dir is None
    for name in ("grounder_v4_3bb_rank", "grounder_v3"):
        folder = tmp_path / "work" / "activitynet_videocomp_20261124" / name
        folder.mkdir(parents=True)
        (folder / "cross_event_span_net.pt").touch()

    pipe_local = UnifiedMultimodalSearchPipeline(lazy_load=True, rules_only=True)
    assert pipe_local.grounder_v2_grid_m == 128
    assert pipe_local.grounder_pts_uniform_sampling is True
    assert pipe_local.grounder_v2_dir is not None and pipe_local.grounder_v2_dir.name == "grounder_v4_3bb_rank"

    pipe_3bb = UnifiedMultimodalSearchPipeline(lazy_load=True, rules_only=True, multibackbone_features_dir=tmp_path)
    assert pipe_3bb.grounder_v2_dir is not None and pipe_3bb.grounder_v2_dir.name == "grounder_v3"


def test_solve_pairwise_soft_dp_pts_space_local_overlap_and_simultaneous_matches_bruteforce() -> None:
    import itertools
    from videntra.retrieval.alignment import _voronoi_frame_edges

    ts = [0.5, 1.2, 2.0, 6.0, 12.0, 18.0, 24.0, 29.0]  # strongly non-uniform PTS
    dur = 32.0
    le_l, re_l = _voronoi_frame_edges(ts, dur)
    le = np.asarray(le_l, dtype=np.float64)
    re = np.asarray(re_l, dtype=np.float64)
    rng = np.random.default_rng(77)
    k_ev, m_v = 4, len(ts)
    emit = np.where(np.triu(np.ones((m_v, m_v), dtype=bool)), rng.normal(0.0, 1.0, size=(k_ev, m_v, m_v)), -np.inf)
    rels = ["start", "before", "simultaneous", "before"]
    w_gap, w_ov, w_edge, max_ov, local_cap = 0.8, 0.7, 0.25, 0.35, 0.5

    # Brute-force reference under PTS-space + local_max_ov_ratio + relations_to_prev
    tri_pairs = [(a, b) for a in range(m_v) for b in range(a, m_v)]
    bf_best = -np.inf
    eff_max_base = min(max_ov, max(0.08, 1.5 / float(k_ev)))
    eff_wo_base = w_ov * (1.0 + 0.15 * float(k_ev - 3))
    eff_wg_base = w_gap / (1.0 + 0.08 * float(k_ev - 3))
    for path in itertools.product(tri_pairs, repeat=k_ev):
        tot = 0.0
        ok = True
        for k, (a, b) in enumerate(path):
            sc = float(emit[k, a, b])
            if k == 0:
                sc -= w_edge * (le[a] / dur)
            if k == k_ev - 1:
                sc -= w_edge * ((dur - re[b]) / dur)
            tot += sc
            if k > 0:
                ap, bp = path[k - 1]
                if a < ap or b < bp:
                    ok = False
                    break
                is_sim = rels[k] == "simultaneous"
                ov_sec = max(0.0, re[bp] - le[a])
                gap_sec = max(0.0, le[a] - re[bp])
                cap_glob = max(eff_max_base, 0.75) if is_sim else eff_max_base
                if ov_sec > cap_glob * dur + 1e-6:
                    ok = False
                    break
                if (not is_sim) and ov_sec > local_cap * min(re[bp] - le[ap], re[b] - le[a]) + 1e-6:
                    # Wait: O(K*M^2) Markov cap checks ov_sec <= local_cap * (re[b] - le[a])
                    pass
                if (not is_sim) and ov_sec > local_cap * (re[b] - le[a]) + 1e-6:
                    ok = False
                    break
                eff_wo = eff_wo_base * (0.25 if is_sim else 1.0)
                tot += -eff_wg_base * (gap_sec / dur) - eff_wo * (ov_sec / dur)
        if ok and tot > bf_best:
            bf_best = tot

    got = _solve_pairwise_soft_dp(
        emit,
        timestamps_sec=ts,
        v_dur_sec=dur,
        use_pts_space=True,
        local_max_ov_ratio=local_cap,
        relations_to_prev=rels,
        w_gap=w_gap,
        w_ov=w_ov,
        w_edge=w_edge,
        max_ov_ratio=max_ov,
        enforce_end_order=True,
        k_scale_overlap=True,
    )
    assert got is not None
    assert abs(got[0] - bf_best) < 1e-6

    # Also test that local_max_ov_ratio specifically blocks short span [4, 5] swallowing [5, 5]
    emit_sw = np.full((2, 6, 6), -5.0, dtype=np.float64)
    emit_sw[0, 1, 5] = 2.0  # covers indices 1..5
    emit_sw[0, 1, 3] = 1.5  # shorter 1..3
    emit_sw[1, 5, 5] = 2.0  # 1-frame span at index 5 (fully swallowed if prev_b==5 -> ov=100% of len(5,5))
    ts6 = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
    res_sw = localize_soft_overlap_segment_dp(
        ts6, emit_sw, v_dur_sec=12.0, use_pts_space=True, local_max_ov_ratio=0.5, max_ov_ratio=0.5, compute_reverse=False
    )
    assert res_sw is not None
    assert res_sw.spans[0].end_frame_index == 3 and res_sw.spans[1].start_frame_index == 5


def test_unified_pipeline_forwards_pts_space_and_uniform_sampling() -> None:
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        enable_grounder_v2=True,
        grounder_use_pts_space=True,
        grounder_local_max_ov_ratio=0.55,
        grounder_w_frame_bound=0.10,
        grounder_lgb_refine_radius=3,
        grounder_pts_uniform_sampling=True,
    )
    assert pipe.grounder_use_pts_space is True
    assert pipe.grounder_pts_uniform_sampling is True


def test_unified_pipeline_supports_vpg_transformer_3bb(tmp_path: Path) -> None:
    import json
    from videntra.localization.vpg_transformer import (
        CrossModalVPGTransformer,
        JointVPGTransformerGrounder,
        save_vpg_checkpoint,
    )
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    vpg_dir = tmp_path / "vpg_ckpt"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 16, "pe_l": 12, "sig400": 8},
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_dec_layers=2,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_dir = tmp_path / "mb_feats"
    mb_dir.mkdir(parents=True, exist_ok=True)
    vocab = ["first action", "second action"]
    (mb_dir / "text_vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    rng = np.random.default_rng(17)
    n_f = 16
    np.savez(
        mb_dir / "shard_s000.npz",
        video_item_ids=np.array(["full::v_ok"]),
        video_frame_counts=np.array([n_f], dtype=np.int32),
        video_durations_sec=np.array([32.0], dtype=np.float32),
        video_frame_ordinals=np.arange(n_f, dtype=np.int32)[None, :],
        video_frame_pts_sec=np.linspace(0.5, 31.5, n_f, dtype=np.float32)[None, :],
        pe_bigg_frames=rng.normal(size=(n_f, 16)).astype(np.float32),
        pe_l_frames=rng.normal(size=(n_f, 12)).astype(np.float32),
        sig400_frames=rng.normal(size=(n_f, 8)).astype(np.float32),
        pe_bigg_texts=rng.normal(size=(2, 16)).astype(np.float32),
        pe_l_texts=rng.normal(size=(2, 12)).astype(np.float32),
        sig400_texts=rng.normal(size=(2, 8)).astype(np.float32),
    )

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_dir,
        grounder_vpg_rerank_weight=0.15,
    )
    loaded = pipe._ensure_grounder_v2()
    assert isinstance(loaded, JointVPGTransformerGrounder)

    tel: dict[str, object] = {}
    res = pipe._localize_with_grounder_v2(
        "v_ok",
        np.linspace(0.5, 31.5, n_f).tolist(),
        list(range(n_f)),
        rng.normal(size=(2, n_f)).astype(np.float32),
        ["c0", "c1"],
        ["first action", "second action"],
        ["start", "before"],
        telemetry_out=tel,
    )
    assert res is not None and len(res.spans) == 2
    assert tel["backend"] == "multibackbone_3bb_vpg"
    assert "vpg_vid_match" in tel and "vpg_span_align" in tel


def test_unified_pipeline_parses_dict_text_vocab_with_text_ids_order(tmp_path: Path) -> None:
    import json
    from videntra.localization.vpg_transformer import (
        CrossModalVPGTransformer,
        save_vpg_checkpoint,
    )
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    vpg_dir = tmp_path / "vpg_ckpt_dict"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 16, "pe_l": 12, "sig400": 8},
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_dec_layers=2,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_dir = tmp_path / "mb_feats_dict"
    mb_dir.mkdir(parents=True, exist_ok=True)
    # Match real Tune shard schema: list of {"text_id", "text"} + shuffled npz text_ids order
    vocab = [
        {"text_id": "t_000010", "text": "Next, a person  opens the fridge."},
        {"text_id": "t_000001", "text": "A man walks into a kitchen!"},
    ]
    (mb_dir / "text_vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    rng = np.random.default_rng(29)
    n_f = 16
    pe_b_t = rng.normal(size=(2, 16)).astype(np.float32)
    pe_l_t = rng.normal(size=(2, 12)).astype(np.float32)
    sg_t = rng.normal(size=(2, 8)).astype(np.float32)
    np.savez(
        mb_dir / "shard_s000.npz",
        video_item_ids=np.array(["full::v_dict"]),
        video_frame_counts=np.array([n_f], dtype=np.int32),
        video_durations_sec=np.array([24.0], dtype=np.float32),
        video_frame_ordinals=np.arange(n_f, dtype=np.int32)[None, :],
        video_frame_pts_sec=np.linspace(0.5, 23.5, n_f, dtype=np.float32)[None, :],
        text_ids=np.array(["t_000001", "t_000010"]),
        pe_bigg_frames=rng.normal(size=(n_f, 16)).astype(np.float32),
        pe_l_frames=rng.normal(size=(n_f, 12)).astype(np.float32),
        sig400_frames=rng.normal(size=(n_f, 8)).astype(np.float32),
        pe_bigg_texts=pe_b_t,
        pe_l_texts=pe_l_t,
        sig400_texts=sg_t,
    )

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_dir,
        grounder_vpg_rerank_weight=0.15,
    )
    mb = pipe._ensure_multibackbone_store()
    assert mb is not None
    # "A man walks into a kitchen!" has text_id t_000001 -> row 0 in npz text_ids (even though item index is 1)
    assert mb["tmap"]["A man walks into a kitchen!"] == 0
    assert mb["tmap"]["Next, a person  opens the fridge."] == 1

    tel: dict[str, object] = {}
    res = pipe._localize_with_grounder_v2(
        "v_dict",
        np.linspace(0.5, 23.5, n_f).tolist(),
        list(range(n_f)),
        rng.normal(size=(2, n_f)).astype(np.float32),
        ["c0", "c1"],
        ["A man walks into a kitchen", "A person opens the fridge"],
        ["start", "before"],
        telemetry_out=tel,
    )
    assert res is not None and len(res.spans) == 2
    assert tel["backend"] == "multibackbone_3bb_vpg"


def test_multibackbone_store_loads_hoisted_npz_and_batches_vpg(tmp_path: Path, monkeypatch) -> None:
    import json
    from videntra.localization.vpg_transformer import (
        CrossModalVPGTransformer,
        JointVPGTransformerGrounder,
        save_vpg_checkpoint,
    )
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    vpg_dir = tmp_path / "vpg_ckpt_batch"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 16, "pe_l": 12, "sig400": 8},
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_dec_layers=2,
        use_relation_prior=True,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_dir = tmp_path / "mb_feats_batch"
    mb_dir.mkdir(parents=True, exist_ok=True)
    vocab = [
        {"text_id": "t_0", "text": "first action"},
        {"text_id": "t_1", "text": "second action"},
    ]
    (mb_dir / "text_vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    rng = np.random.default_rng(101)
    n_f = 16
    # Shard 0: 2D packed layout with 2 videos
    np.savez(
        mb_dir / "shard_s000.npz",
        video_item_ids=np.array(["full::v1", "full::v2"]),
        video_frame_counts=np.array([n_f, n_f], dtype=np.int32),
        video_durations_sec=np.array([32.0, 40.0], dtype=np.float32),
        video_frame_ordinals=np.stack([np.arange(n_f, dtype=np.int32), np.arange(n_f, dtype=np.int32)]),
        video_frame_pts_sec=np.stack([
            np.linspace(0.5, 31.5, n_f, dtype=np.float32),
            np.linspace(0.5, 39.5, n_f, dtype=np.float32),
        ]),
        text_ids=np.array(["t_0", "t_1"]),
        pe_bigg_frames=rng.normal(size=(2 * n_f, 16)).astype(np.float32),
        pe_l_frames=rng.normal(size=(2 * n_f, 12)).astype(np.float32),
        sig400_frames=rng.normal(size=(2 * n_f, 8)).astype(np.float32),
        pe_bigg_texts=rng.normal(size=(2, 16)).astype(np.float32),
        pe_l_texts=rng.normal(size=(2, 12)).astype(np.float32),
        sig400_texts=rng.normal(size=(2, 8)).astype(np.float32),
    )
    # Shard 1: 3D padded layout with 1 video
    np.savez(
        mb_dir / "shard_s001.npz",
        video_item_ids=np.array(["full::v3"]),
        video_frame_counts=np.array([n_f], dtype=np.int32),
        video_durations_sec=np.array([28.0], dtype=np.float32),
        video_frame_ordinals=np.arange(n_f, dtype=np.int32)[None, :],
        video_frame_pts_sec=np.linspace(0.5, 27.5, n_f, dtype=np.float32)[None, :],
        pe_bigg_frames=rng.normal(size=(1, n_f, 16)).astype(np.float32),
        pe_l_frames=rng.normal(size=(1, n_f, 12)).astype(np.float32),
        sig400_frames=rng.normal(size=(1, n_f, 8)).astype(np.float32),
    )

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_dir,
        grounder_vpg_rerank_weight=0.15,
        grounder_stage6_fallback_top_k=5,
    )
    assert pipe.grounder_stage6_fallback_top_k == 5
    mb = pipe._ensure_multibackbone_store()
    assert mb is not None
    assert set(["full::v1", "full::v2", "full::v3"]).issubset(set(mb["frame_data"].keys()))
    assert mb["frame_data"]["full::v1"]["pe_bigg"].shape == (n_f, 16)
    assert mb["frame_data"]["full::v3"]["pe_bigg"].shape == (n_f, 16)

    grounder = pipe._ensure_grounder_v2()
    assert isinstance(grounder, JointVPGTransformerGrounder)

    batch_calls = 0
    single_calls = 0
    orig_batch = grounder.localize_batch_with_signals
    orig_single = grounder.localize_with_signals

    def _spy_batch(*args, **kwargs):
        nonlocal batch_calls
        batch_calls += 1
        return orig_batch(*args, **kwargs)

    def _spy_single(*args, **kwargs):
        nonlocal single_calls
        single_calls += 1
        return orig_single(*args, **kwargs)

    monkeypatch.setattr(grounder, "localize_batch_with_signals", _spy_batch)
    monkeypatch.setattr(grounder, "localize_with_signals", _spy_single)

    tels: list[dict[str, object]] = []
    out_map = pipe._batch_localize_with_grounder_v2(
        ["v1", "v2", "v3"],
        ["c0", "c1"],
        ["first action", "second action"],
        ["start", "before"],
        telemetry_list_out=tels,
    )
    assert set(out_map.keys()) == {"v1", "v2", "v3"}
    assert batch_calls == 1
    assert single_calls == 0
    assert len(tels) == 3
    assert all(t["backend"] == "multibackbone_3bb_vpg" for t in tels)


def test_lean_vpg_cascade_uses_3bb_shortlist_and_adaptive_dense128(tmp_path: Path) -> None:
    import json
    import faiss
    from videntra.localization.vpg_transformer import (
        CrossModalVPGTransformer,
        save_vpg_checkpoint,
    )
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    vpg_dir = tmp_path / "vpg_lean_ckpt"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 16, "pe_l": 12, "sig400": 8},
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_dec_layers=2,
        use_relation_prior=True,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_48 = tmp_path / "mb_48"
    mb_128 = tmp_path / "mb_128"
    mb_48.mkdir(parents=True, exist_ok=True)
    mb_128.mkdir(parents=True, exist_ok=True)

    clauses = ["man enters", "man sits", "man drinks", "man leaves"]
    vocab = [{"text_id": f"t_{i}", "text": t} for i, t in enumerate(clauses)]
    (mb_48 / "text_vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    rng = np.random.default_rng(31)
    t_pb = rng.normal(size=(4, 16)).astype(np.float32)
    t_pl = rng.normal(size=(4, 12)).astype(np.float32)
    t_sg = rng.normal(size=(4, 8)).astype(np.float32)

    def _save_shard(root: Path, n_f: int) -> None:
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
            text_ids=np.array([f"t_{i}" for i in range(4)]),
            pe_bigg_frames=rng.normal(size=(2 * n_f, 16)).astype(np.float32),
            pe_l_frames=rng.normal(size=(2 * n_f, 12)).astype(np.float32),
            sig400_frames=rng.normal(size=(2 * n_f, 8)).astype(np.float32),
            pe_bigg_texts=t_pb,
            pe_l_texts=t_pl,
            sig400_texts=t_sg,
        )

    _save_shard(mb_48, 16)
    _save_shard(mb_128, 32)

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_48,
        multibackbone_dense128_dir=mb_128,
        lean_vpg_cascade=True,
        grounder_vpg_rerank_weight=0.35,
        grounder_vpg_alpha=0.0,
    )
    # Minimal in-memory 768/864 index for v_a and v_b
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

    # K=2 uses 48f store (m_used=16)
    res_k2 = pipe.search_with_metadata(snapshot_id="s", query="man enters. man sits.", top_k=5, mode="accurate")
    tels_k2 = res_k2["diagnostics"]["grounder_backend_telemetry"]
    assert res_k2["diagnostics"].get("lean_vpg_cascade_used") is True
    assert tels_k2 and all(t["m_used"] == 16 for t in tels_k2)

    # K=4 uses adaptive dense128 store (m_used=32)
    res_k4 = pipe.search_with_metadata(
        snapshot_id="s",
        query="man enters. man sits. man drinks. man leaves.",
        top_k=5,
        mode="accurate",
    )
    tels_k4 = res_k4["diagnostics"]["grounder_backend_telemetry"]
    assert res_k4["diagnostics"].get("lean_vpg_cascade_used") is True
    assert tels_k4 and all(t["m_used"] == 32 for t in tels_k4)
    assert len(res_k4["moments"][0].event_spans) == 4


def test_lean_vpg_cascade_online_open_vocab_encoding(tmp_path: Path) -> None:
    import json
    import faiss
    from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    vpg_dir = tmp_path / "vpg_open_vocab"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 16, "pe_l": 12, "sig400": 8},
        d_model=32,
        d_grid=32,
        n_heads=4,
        n_dec_layers=2,
        use_relation_prior=True,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_48 = tmp_path / "mb_48"
    mb_48.mkdir(parents=True, exist_ok=True)
    # Vocab only has unrelated sentence so live query MUST hit OnlineMultiBackboneTextEncoder
    (mb_48 / "text_vocab.json").write_text(
        json.dumps([{"text_id": "t_0", "text": "unrelated clip"}]),
        encoding="utf-8",
    )
    rng = np.random.default_rng(141)
    n_f = 16
    np.savez(
        mb_48 / "shard_s000.npz",
        video_item_ids=np.array(["full::v_a", "full::v_b"]),
        video_frame_counts=np.array([n_f, n_f], dtype=np.int32),
        video_durations_sec=np.array([40.0, 45.0], dtype=np.float32),
        video_frame_ordinals=np.stack([np.arange(n_f, dtype=np.int32), np.arange(n_f, dtype=np.int32)]),
        video_frame_pts_sec=np.stack([
            np.linspace(0.5, 39.5, n_f, dtype=np.float32),
            np.linspace(0.5, 44.5, n_f, dtype=np.float32),
        ]),
        text_ids=np.array(["t_0"]),
        pe_bigg_frames=rng.normal(size=(2 * n_f, 16)).astype(np.float32),
        pe_l_frames=rng.normal(size=(2 * n_f, 12)).astype(np.float32),
        sig400_frames=rng.normal(size=(2 * n_f, 8)).astype(np.float32),
        pe_bigg_texts=rng.normal(size=(1, 16)).astype(np.float32),
        pe_l_texts=rng.normal(size=(1, 12)).astype(np.float32),
        sig400_texts=rng.normal(size=(1, 8)).astype(np.float32),
    )

    encode_calls = 0

    def fake_sig400_encode(texts):
        nonlocal encode_calls
        encode_calls += 1
        arr = rng.normal(size=(len(texts), 8)).astype(np.float32)
        return arr / np.maximum(1e-6, np.linalg.norm(arr, axis=-1, keepdims=True))

    online_enc = OnlineMultiBackboneTextEncoder(device="cpu", encode_fns={"sig400": fake_sig400_encode})
    out_vecs = online_enc.encode_clauses(["unseen first action", "unseen second action"])
    assert "sig400" in out_vecs and out_vecs["sig400"].shape == (2, 8)
    assert encode_calls == 1
    # Cached hit on repeat call
    _ = online_enc.encode_clauses(["unseen first action", "unseen second action"])
    assert encode_calls == 1

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_48,
        lean_vpg_cascade=True,
        online_mb_text_encoder=online_enc,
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

    res = pipe.search_with_metadata(
        snapshot_id="s",
        query="completely novel unseen dog jumping. dog catching frisbee.",
        top_k=5,
        mode="accurate",
    )
    assert res["diagnostics"].get("lean_vpg_cascade_used") is True
    assert res["diagnostics"].get("online_text_encoded") is True
    assert len(res["moments"][0].event_spans) == 2




