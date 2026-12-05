"""TDD tests for VLM-free fast rerankers, temporal/OT scorers, listwise rankers, MMR, and relevance feedback."""
from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pytest


def _norm(shape: tuple[int, ...], seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.normal(size=shape).astype(np.float32)
    return arr / np.maximum(1e-8, np.linalg.norm(arr, axis=-1, keepdims=True))


def test_csls_and_dis_suppress_hub_frames_deterministically() -> None:
    from videntra.ranking.fast_reranker import (
        apply_csls_and_dis_scores,
        compute_gallery_hubness_radii,
    )

    bank = _norm((150, 32), seed=11)
    hub_dir = bank[:25].mean(axis=0)
    hub_dir /= np.linalg.norm(hub_dir)

    frames = _norm((12, 32), seed=23)
    # Frames 0..3 belong to hub video (close to generic bank direction)
    for idx in range(4):
        frames[idx] = 0.90 * hub_dir + 0.10 * frames[idx]
        frames[idx] /= np.linalg.norm(frames[idx])

    radii = compute_gallery_hubness_radii(frames, bank, k_hub=10, tau=0.05)
    assert radii["mean_topk"][:4].mean() > radii["mean_topk"][4:].mean()

    q = 0.86 * frames[7] + 0.14 * hub_dir
    q /= np.linalg.norm(q)
    sim_km = (q[None, :] @ frames.T).astype(np.float32)

    csls = apply_csls_and_dis_scores(sim_km, radii, csls_alpha=0.8, mode="csls")
    dis = apply_csls_and_dis_scores(sim_km, radii, dis_tau=0.05, mode="dis")
    assert int(np.argmax(csls[0])) == 7
    assert int(np.argmax(dis[0])) == 7


def test_monotonic_temporal_dp_and_order_margin_prefer_correct_order() -> None:
    from videntra.ranking.fast_reranker import compute_monotonic_temporal_dp_score

    pts = np.linspace(0.0, 30.0, 12, dtype=np.float64)
    # Ordered video: clause 0 peaks at frame 2, clause 1 at 6, clause 2 at 10
    sim_ordered = np.full((3, 12), 0.05, dtype=np.float32)
    sim_ordered[0, 2] = 0.85
    sim_ordered[1, 6] = 0.85
    sim_ordered[2, 10] = 0.85

    # Reversed video: same peaks but in reverse chronological order
    sim_reversed = np.full((3, 12), 0.05, dtype=np.float32)
    sim_reversed[0, 10] = 0.85
    sim_reversed[1, 6] = 0.85
    sim_reversed[2, 2] = 0.85

    sc_ord, margin_ord = compute_monotonic_temporal_dp_score(sim_ordered, pts, ["start", "before", "before"])
    sc_rev, margin_rev = compute_monotonic_temporal_dp_score(sim_reversed, pts, ["start", "before", "before"])

    assert sc_ord > sc_rev
    assert margin_ord > 0.2
    assert margin_rev < -0.2


def test_sinkhorn_partial_ot_prevents_clause_collapse_onto_single_frame() -> None:
    from videntra.ranking.fast_reranker import compute_sinkhorn_partial_ot_score

    # Video A: all 3 clauses match 3 distinct frames cleanly
    sim_distinct = np.full((3, 10), 0.05, dtype=np.float32)
    sim_distinct[0, 1] = 0.80
    sim_distinct[1, 4] = 0.80
    sim_distinct[2, 8] = 0.80

    # Video B: one super-frame matches all 3 clauses, rest are noise (collapse trap)
    sim_collapse = np.full((3, 10), 0.05, dtype=np.float32)
    sim_collapse[:, 5] = 0.82

    ot_distinct = compute_sinkhorn_partial_ot_score(sim_distinct, reg=0.08, dustbin_val=0.15, n_iters=15)
    ot_collapse = compute_sinkhorn_partial_ot_score(sim_collapse, reg=0.08, dustbin_val=0.15, n_iters=15)

    assert ot_distinct > ot_collapse


def test_paragraph_xpool_local_k_reciprocal_and_abrr_sharpness() -> None:
    from videntra.ranking.fast_reranker import (
        compute_abrr_sharpness_from_probs,
        compute_local_k_reciprocal_scores,
        compute_paragraph_and_xpool_scores,
    )

    f_embs = _norm((16, 32), seed=31)
    c_embs = np.vstack([f_embs[2], f_embs[8], f_embs[13]]).astype(np.float32)
    pts = np.linspace(0.0, 45.0, 16, dtype=np.float64)
    res = compute_paragraph_and_xpool_scores(f_embs, c_embs, pts)
    assert res["global_para_cos"] > 0.2
    assert res["xpool_mean"] >= res["xpool_min"]
    assert res["spaced_top2_mean"] > 0.0

    # Sharp unimodal boundary distribution vs flat uniform
    p_sharp = np.zeros((2, 16), dtype=np.float32)
    p_sharp[0, 3] = 0.95
    p_sharp[0, 4] = 0.05
    p_sharp[1, 10] = 0.95
    p_sharp[1, 11] = 0.05
    p_flat = np.full((2, 16), 1.0 / 16.0, dtype=np.float32)
    assert compute_abrr_sharpness_from_probs(p_sharp, p_sharp) > compute_abrr_sharpness_from_probs(p_flat, p_flat)

    # Local k-reciprocal boosts candidate well-connected with top-ranked cluster
    v_embs = _norm((10, 32), seed=55)
    # Make video 1 very close to top-0 video 0; make video 2 an isolated outlier
    v_embs[1] = 0.94 * v_embs[0] + 0.06 * v_embs[1]
    v_embs[1] /= np.linalg.norm(v_embs[1])
    base_sc = np.array([1.0, 0.78, 0.79, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.0], dtype=np.float64)
    krec = compute_local_k_reciprocal_scores(base_sc, v_embs, k1=4, k2=2, alpha=0.35)
    assert krec[1] > krec[2]


def test_listwise_lgbm_and_cross_video_set_reranker_fit_and_predict(tmp_path: Path) -> None:
    from videntra.ranking.fast_reranker import (
        CrossVideoSetReranker,
        LISTWISE_FEATURE_NAMES,
        LightGBMLambdaRankReranker,
        ListwiseFeatureExtractor,
    )

    rng = np.random.default_rng(123)
    n_queries = 40
    k_pool = 12
    n_feat = len(LISTWISE_FEATURE_NAMES)
    assert n_feat >= 18

    # Construct synthetic candidate pool where true positive (idx 0) has stronger signal across features
    features_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    groups: list[str] = []
    for qi in range(n_queries):
        x = rng.normal(0.0, 0.4, size=(k_pool, n_feat)).astype(np.float32)
        y = np.zeros(k_pool, dtype=np.float32)
        pos_idx = int(qi % k_pool)
        x[pos_idx, :6] += 1.4
        y[pos_idx] = 1.0
        features_list.append(x)
        labels_list.append(y)
        groups.append(f"sg_{qi}")

    # Test ListwiseFeatureExtractor normalization
    raw_rows = [{name: float(features_list[0][r, c]) for c, name in enumerate(LISTWISE_FEATURE_NAMES[:8])} for r in range(k_pool)]
    mat = ListwiseFeatureExtractor.build_pool_matrix(raw_rows)
    assert mat.shape == (k_pool, n_feat)
    assert np.isfinite(mat).all()

    # LightGBM LambdaRank
    lgbm_reranker = LightGBMLambdaRankReranker()
    lgbm_reranker.fit(features_list, labels_list, source_groups=groups, val_fraction=0.2, seed=42)
    lgbm_path = tmp_path / "lgbm.txt"
    lgbm_reranker.save(lgbm_path)
    loaded_lgbm = LightGBMLambdaRankReranker.load(lgbm_path)
    pred_lgbm = loaded_lgbm.predict_pool(features_list[0])
    assert int(np.argmax(pred_lgbm)) == 0

    # Cross-Video Set Transformer
    set_path = tmp_path / "set_reranker.pt"
    set_reranker = CrossVideoSetReranker(in_dim=n_feat, d_model=32, n_heads=4, n_layers=2)
    set_reranker.fit_pools(features_list, labels_list, source_groups=groups, epochs=12, lr=5e-3, seed=42)
    set_reranker.save(set_path)
    loaded_set = CrossVideoSetReranker.load(set_path)
    pred_set = loaded_set.predict_pool(features_list[0])
    assert int(np.argmax(pred_set)) == 0


def test_offline_narration_fts5_and_dense_fusion(tmp_path: Path) -> None:
    from videntra.ranking.fast_reranker import score_offline_narrations

    db_p = tmp_path / "narrations.db"
    con = sqlite3.connect(str(db_p))
    con.execute("CREATE TABLE OfflineVideoNarrations (video_id TEXT PRIMARY KEY, narration_text TEXT, model_revision TEXT, created_at TEXT)")
    con.execute("CREATE VIRTUAL TABLE fts_narrations USING fts5(video_id UNINDEXED, narration_text)")
    rows = [
        ("v1", "A chef in a white apron chops carrots on a wooden board then fries them in a hot pan."),
        ("v2", "Two dogs run across a grassy park chasing a red ball."),
        ("v3", "A cyclist rides up a steep mountain road at sunrise."),
    ]
    for vid, txt in rows:
        con.execute("INSERT INTO OfflineVideoNarrations VALUES (?, ?, 'qwen25-vl-3b', '2026-12-05')", (vid, txt))
        con.execute("INSERT INTO fts_narrations VALUES (?, ?)", (vid, txt))
    con.commit()
    con.close()

    scores = score_offline_narrations(
        "chef chops carrots and fries them in a pan",
        ["v1", "v2", "v3"],
        db_path=db_p,
    )
    assert scores["v1"] > scores["v2"]
    assert scores["v1"] > scores["v3"]


def test_mmr_diversity_and_rocchio_bayesian_feedback() -> None:
    from videntra.ranking.relevance_feedback import (
        apply_mmr_rerank,
        apply_rocchio_bayesian_feedback,
    )

    v_embs = {
        "v0": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "v1": np.array([0.995, 0.10, 0.0, 0.0], dtype=np.float32),  # near-duplicate of v0
        "v2": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),     # distinct scene
        "v3": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    }
    for k in v_embs:
        v_embs[k] /= np.linalg.norm(v_embs[k])

    rel = {"v0": 0.95, "v1": 0.93, "v2": 0.89, "v3": 0.40}
    mmr_order = apply_mmr_rerank(["v0", "v1", "v2", "v3"], rel, v_embs, diversity_lambda=0.6, top_k=4)
    assert mmr_order[0] == "v0"
    assert mmr_order[1] == "v2"  # distinct scene promoted above near-duplicate v1

    # Relevance feedback: positive on v2, negative on v0 -> v2 must jump to #1
    q_vec = v_embs["v0"].copy()
    rf = apply_rocchio_bayesian_feedback(
        rel,
        q_vec,
        v_embs,
        positive_ids=["v2"],
        negative_ids=["v0"],
        alpha=0.5,
        beta=1.2,
        gamma=0.8,
    )
    assert rf[0][0] == "v2"


def test_pipeline_fast_reranker_mmr_and_relevance_feedback_integration(tmp_path: Path) -> None:
    import json
    import faiss
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.ranking.fast_reranker import LISTWISE_FEATURE_NAMES, LightGBMLambdaRankReranker
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    rng = np.random.default_rng(2026)
    vpg_dir = tmp_path / "vpg"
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
    mb_48.mkdir(parents=True, exist_ok=True)
    clauses = ["man enters", "man sits", "man drinks"]
    (mb_48 / "text_vocab.json").write_text(
        json.dumps([{"text_id": f"t_{i}", "text": t} for i, t in enumerate(clauses)]),
        encoding="utf-8",
    )
    n_f = 16
    t_pb = _norm((3, 16), seed=1)
    t_pl = _norm((3, 12), seed=2)
    t_sg = _norm((3, 8), seed=3)
    np.savez(
        mb_48 / "shard_s000.npz",
        video_item_ids=np.array(["full::v_a", "full::v_b", "full::v_c"]),
        video_frame_counts=np.array([n_f, n_f, n_f], dtype=np.int32),
        video_durations_sec=np.array([40.0, 45.0, 50.0], dtype=np.float32),
        video_frame_ordinals=np.stack([np.arange(n_f, dtype=np.int32)] * 3),
        video_frame_pts_sec=np.stack([np.linspace(0.5, 39.5, n_f, dtype=np.float32)] * 3),
        text_ids=np.array(["t_0", "t_1", "t_2"]),
        pe_bigg_frames=_norm((3 * n_f, 16), seed=4),
        pe_l_frames=_norm((3 * n_f, 12), seed=5),
        sig400_frames=_norm((3 * n_f, 8), seed=6),
        pe_bigg_texts=t_pb,
        pe_l_texts=t_pl,
        sig400_texts=t_sg,
    )

    qb_path = tmp_path / "query_bank_train_clean.npz"
    np.savez(
        qb_path,
        pe_bigg_queries=_norm((12, 16), seed=7),
        pe_l_queries=_norm((12, 12), seed=8),
        sig400_queries=_norm((12, 8), seed=9),
    )

    fr_dir = tmp_path / "fast_rerankers"
    n_feat = len(LISTWISE_FEATURE_NAMES)
    feats = [rng.normal(size=(5, n_feat)).astype(np.float32) for _ in range(16)]
    labels = [np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in range(16)]
    for f in feats:
        f[0, :6] += 1.5
    lgbm = LightGBMLambdaRankReranker()
    lgbm.fit(feats, labels, source_groups=[f"g_{i}" for i in range(16)], val_fraction=0.2, seed=42)
    lgbm.save(fr_dir / "lgbm_lambdarank.txt")

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_48,
        lean_vpg_cascade=True,
        grounder_vpg_rerank_weight=0.35,
        grounder_vpg_alpha=0.25,
        fast_reranker_mode="lgbm_lambdarank",
        fast_reranker_dir=fr_dir,
        query_bank_path=qb_path,
    )
    raw_768 = _norm((6, 768), seed=10)
    aug_864 = np.zeros((6, 864), dtype=np.float32)
    aug_864[:, :768] = raw_768
    pipe.all_embeddings = raw_768
    pipe.augmented_embeddings = aug_864
    pipe.index = faiss.IndexFlatIP(768); pipe.index.add(raw_768)
    pipe.aug_index = faiss.IndexFlatIP(864); pipe.aug_index.add(aug_864)
    pipe.keyframe_map = {
        i: {"video_id": f"v_{chr(97 + i // 2)}", "pts_time": float(1 + 15 * (i % 2)), "source_frame_index": i}
        for i in range(6)
    }
    pipe.video_keyframes = {
        f"v_{chr(97 + k)}": [
            {"faiss_id": 2 * k, "pts_time": 1.0, "source_frame_index": 2 * k},
            {"faiss_id": 2 * k + 1, "pts_time": 16.0, "source_frame_index": 2 * k + 1},
        ]
        for k in range(3)
    }
    pipe.video_durations = {"v_a": 40.0, "v_b": 45.0, "v_c": 50.0}
    encode_calls = 0

    def _fake_encode(texts, **kw):
        nonlocal encode_calls
        encode_calls += 1
        return np.tile(raw_768[0:1], (len(texts), 1))

    pipe.encode_texts = _fake_encode  # type: ignore[method-assign]

    res = pipe.search_with_metadata(
        snapshot_id="s_fr",
        query="man enters. man sits. man drinks.",
        top_k=3,
        mode="accurate",
        diversity_lambda=0.75,
    )
    assert res["diagnostics"]["vlm_rerank_enabled"] is False
    assert res["diagnostics"]["fast_reranker"]["applied"] is True
    assert res["diagnostics"]["fast_reranker"]["mode"] == "lgbm_lambdarank"
    assert res["diagnostics"]["fast_reranker"]["mmr_applied"] is True
    assert "t_fast_rerank_ms" in res["timings"]

    calls_before_rf = encode_calls
    vids_before = [m.video_id for m in res["moments"]]
    rf_out = pipe.apply_relevance_feedback(
        query="man enters. man sits. man drinks.",
        positive_video_ids=[vids_before[-1]],
        negative_video_ids=[vids_before[0]],
        candidate_video_ids=vids_before,
        top_k=3,
        diversity_lambda=0.85,
    )
    assert encode_calls == calls_before_rf  # zero re-encoding
    assert rf_out["results"][0]["video_id"] == vids_before[-1]
    assert rf_out["latency_ms"] < 25.0


def test_cli_serve_defaults_disable_vlm_and_select_fast_reranker() -> None:
    from videntra.cli import _resolve_unified_serve_runtime, build_parser

    parser = build_parser()
    ns = parser.parse_args(["serve", "--backend", "unified"])
    assert hasattr(ns, "fast_reranker")
    assert hasattr(ns, "translator")

    rt = _resolve_unified_serve_runtime(ns, "cpu")
    assert rt["enable_vlm"] is False
    assert rt["fast_reranker_mode"] in ("lgbm_lambdarank", "training_free")
    assert rt["translator_backend"] in ("opus_mt", "off")

    ns_vlm = parser.parse_args(["serve", "--backend", "unified", "--vlm-rerank"])
    rt_vlm = _resolve_unified_serve_runtime(ns_vlm, "cpu")
    assert rt_vlm["enable_vlm"] is True


def test_select_best_scoring_keyframe_prefers_peak_over_midpoint() -> None:
    from videntra.retrieval.unified_pipeline import _select_best_scoring_keyframe

    kf_list = [
        {"pts_time": 2.0, "source_frame_index": 20},
        {"pts_time": 15.0, "source_frame_index": 150},   # geometric midpoint, low score
        {"pts_time": 22.0, "source_frame_index": 220},   # peak frame inside window
        {"pts_time": 28.0, "source_frame_index": 280},
    ]
    mb_pts = np.array([2.0, 15.0, 22.0, 28.0], dtype=np.float64)
    mb_scores = np.array([0.20, 0.12, 0.91, 0.35], dtype=np.float32)

    best_idx, best_t, best_sc = _select_best_scoring_keyframe(
        kf_list,
        start_sec=0.0,
        end_sec=30.0,
        mb_pts=mb_pts,
        mb_frame_scores=mb_scores,
    )
    assert best_idx == 2
    assert best_t == 22.0
    assert best_sc > 0.85


def test_lean_vpg_cascade_top_k_above_24_returns_unique_videos_with_best_keyframe(tmp_path: Path) -> None:
    import json
    import faiss
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    rng = np.random.default_rng(77)
    vpg_dir = tmp_path / "vpg"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 8, "pe_l": 8, "sig400": 8},
        d_model=16,
        d_grid=16,
        n_heads=2,
        n_dec_layers=1,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    n_vids = 30
    n_f = 12
    mb_48 = tmp_path / "mb_48"
    mb_48.mkdir(parents=True, exist_ok=True)
    clauses = ["man plays guitar", "man stands up"]
    (mb_48 / "text_vocab.json").write_text(
        json.dumps([{"text_id": f"t_{i}", "text": t} for i, t in enumerate(clauses)]),
        encoding="utf-8",
    )
    t_vec = _norm((2, 8), seed=5)
    f_arr = _norm((n_vids * n_f, 8), seed=6)
    vids = [f"v_{i:02d}" for i in range(n_vids)]
    np.savez(
        mb_48 / "shard_s000.npz",
        video_item_ids=np.array([f"full::{v}" for v in vids]),
        video_frame_counts=np.array([n_f] * n_vids, dtype=np.int32),
        video_durations_sec=np.array([40.0] * n_vids, dtype=np.float32),
        video_frame_ordinals=np.stack([np.arange(n_f, dtype=np.int32)] * n_vids),
        video_frame_pts_sec=np.stack([np.linspace(1.0, 39.0, n_f, dtype=np.float32)] * n_vids),
        text_ids=np.array(["t_0", "t_1"]),
        pe_bigg_frames=f_arr,
        pe_l_frames=f_arr,
        sig400_frames=f_arr,
        pe_bigg_texts=t_vec,
        pe_l_texts=t_vec,
        sig400_texts=t_vec,
    )

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_48,
        lean_vpg_cascade=True,
        fast_reranker_mode="training_free",
    )
    raw_768 = _norm((n_vids * 2, 768), seed=10)
    aug_864 = np.zeros((n_vids * 2, 864), dtype=np.float32)
    aug_864[:, :768] = raw_768
    pipe.all_embeddings = raw_768
    pipe.augmented_embeddings = aug_864
    pipe.index = faiss.IndexFlatIP(768); pipe.index.add(raw_768)
    pipe.aug_index = faiss.IndexFlatIP(864); pipe.aug_index.add(aug_864)
    pipe.keyframe_map = {}
    pipe.video_keyframes = {}
    pipe.video_durations = {v: 40.0 for v in vids}
    for vi, v in enumerate(vids):
        kfs = []
        for kj, pts_t in enumerate(np.linspace(1.0, 39.0, n_f).tolist()):
            fid = vi * 2 + (kj % 2)
            pipe.keyframe_map[fid] = {"video_id": v, "pts_time": float(pts_t), "source_frame_index": kj * 10}
            kfs.append({"faiss_id": fid, "pts_time": float(pts_t), "source_frame_index": kj * 10})
        pipe.video_keyframes[v] = kfs
    pipe.encode_texts = lambda texts, **kw: np.tile(raw_768[0:1], (len(texts), 1))  # type: ignore[method-assign]

    res = pipe.search_with_metadata(snapshot_id="s100", query="man plays guitar. man stands up.", top_k=30, mode="accurate")
    out_vids = [m.video_id for m in res["moments"]]
    assert len(out_vids) == 30
    assert len(set(out_vids)) == 30
    assert all(m.representative_original_frame_index >= 0 for m in res["moments"])


def test_lean_vpg_cascade_supports_single_clause_k1(tmp_path: Path) -> None:
    import json
    import faiss
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    vpg_dir = tmp_path / "vpg_k1"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 8, "pe_l": 8, "sig400": 8},
        d_model=16,
        d_grid=16,
        n_heads=2,
        n_dec_layers=1,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_48 = tmp_path / "mb_48"
    mb_48.mkdir(parents=True, exist_ok=True)
    (mb_48 / "text_vocab.json").write_text(
        json.dumps([{"text_id": "t_0", "text": "futsal player scoring a goal"}]),
        encoding="utf-8",
    )
    n_f = 16
    pts = np.linspace(5.0, 155.0, n_f, dtype=np.float32)
    t_vec = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    f_target = np.zeros((n_f, 8), dtype=np.float32)
    f_target[:, 1] = 1.0
    # Sharp single-event peak near t = 145s (last 2 frames)
    f_target[-2:] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    f_other = np.zeros((n_f, 8), dtype=np.float32)
    f_other[:, 2] = 1.0

    np.savez(
        mb_48 / "shard_s000.npz",
        video_item_ids=np.array(["full::v_goal", "full::v_other"]),
        video_frame_counts=np.array([n_f, n_f], dtype=np.int32),
        video_durations_sec=np.array([160.0, 160.0], dtype=np.float32),
        video_frame_ordinals=np.stack([np.arange(n_f, dtype=np.int32)] * 2),
        video_frame_pts_sec=np.stack([pts, pts]),
        text_ids=np.array(["t_0"]),
        pe_bigg_frames=np.vstack([f_target, f_other]),
        pe_l_frames=np.vstack([f_target, f_other]),
        sig400_frames=np.vstack([f_target, f_other]),
        pe_bigg_texts=t_vec,
        pe_l_texts=t_vec,
        sig400_texts=t_vec,
    )

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_48,
        lean_vpg_cascade=True,
        fast_reranker_mode="training_free",
    )
    raw_768 = _norm((4, 768), seed=10)
    aug_864 = np.zeros((4, 864), dtype=np.float32)
    aug_864[:, :768] = raw_768
    pipe.all_embeddings = raw_768
    pipe.augmented_embeddings = aug_864
    pipe.index = faiss.IndexFlatIP(768); pipe.index.add(raw_768)
    pipe.aug_index = faiss.IndexFlatIP(864); pipe.aug_index.add(aug_864)
    pipe.keyframe_map = {
        0: {"video_id": "v_goal", "pts_time": 10.0, "source_frame_index": 0},
        1: {"video_id": "v_goal", "pts_time": 145.0, "source_frame_index": 14},
        2: {"video_id": "v_other", "pts_time": 10.0, "source_frame_index": 0},
        3: {"video_id": "v_other", "pts_time": 145.0, "source_frame_index": 14},
    }
    pipe.video_keyframes = {
        "v_goal": [{"faiss_id": 0, "pts_time": 10.0, "source_frame_index": 0}, {"faiss_id": 1, "pts_time": 145.0, "source_frame_index": 14}],
        "v_other": [{"faiss_id": 2, "pts_time": 10.0, "source_frame_index": 0}, {"faiss_id": 3, "pts_time": 145.0, "source_frame_index": 14}],
    }
    pipe.video_durations = {"v_goal": 160.0, "v_other": 160.0}
    pipe.encode_texts = lambda texts, **kw: np.tile(raw_768[2:3], (len(texts), 1))  # type: ignore[method-assign]

    res = pipe.search("futsal player scoring a goal", top_k=5, mode="accurate", ranking_mode="diverse_video")
    assert res and res[0].video_id == "v_goal"
    assert "lean_vpg" in res[0].match_status
    assert len([m.video_id for m in res]) == len(set(m.video_id for m in res))
    # Peak contrast localization should focus on the end goal peak (~130-160s), not [0, 160s]
    assert res[0].moment_start_seconds >= 110.0
    assert res[0].moment_end_seconds <= 160.0
    pipe.close()


def test_lean_vpg_cascade_fuses_ocr_asr_with_specificity_guardrail(tmp_path: Path) -> None:
    import json
    import sqlite3
    import faiss
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    vpg_dir = tmp_path / "vpg_lex"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 8, "pe_l": 8, "sig400": 8},
        d_model=16,
        d_grid=16,
        n_heads=2,
        n_dec_layers=1,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_48 = tmp_path / "mb_48"
    mb_48.mkdir(parents=True, exist_ok=True)
    clauses = ["cooking masala dosa with turmeric", "sauteed mustard seeds in pan"]
    (mb_48 / "text_vocab.json").write_text(
        json.dumps([{"text_id": f"t_{i}", "text": t} for i, t in enumerate(clauses)]),
        encoding="utf-8",
    )
    n_f = 10
    pts = np.linspace(2.0, 38.0, n_f, dtype=np.float32)
    t_vec = np.array(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    # v_distractor has slightly higher visual similarity (0.90) than v_recipe (0.82), while v_noise is unrelated (0.10)
    f_dist = np.tile(np.array([[0.90, 0.43, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_f, 1))
    f_rec = np.tile(np.array([[0.82, 0.57, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_f, 1))
    f_noise = np.tile(np.array([[0.10, 0.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_f, 1))
    np.savez(
        mb_48 / "shard_s000.npz",
        video_item_ids=np.array(["full::v_distractor", "full::v_recipe", "full::v_noise"]),
        video_frame_counts=np.array([n_f, n_f, n_f], dtype=np.int32),
        video_durations_sec=np.array([40.0, 40.0, 40.0], dtype=np.float32),
        video_frame_ordinals=np.stack([np.arange(n_f, dtype=np.int32)] * 3),
        video_frame_pts_sec=np.stack([pts, pts, pts]),
        text_ids=np.array(["t_0", "t_1"]),
        pe_bigg_frames=np.vstack([f_dist, f_rec, f_noise]),
        pe_l_frames=np.vstack([f_dist, f_rec, f_noise]),
        sig400_frames=np.vstack([f_dist, f_rec, f_noise]),
        pe_bigg_texts=t_vec,
        pe_l_texts=t_vec,
        sig400_texts=t_vec,
    )

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_48,
        lean_vpg_cascade=True,
        fast_reranker_mode="training_free",
    )
    raw_768 = _norm((3, 768), seed=12)
    aug_864 = np.zeros((3, 864), dtype=np.float32)
    aug_864[:, :768] = raw_768
    pipe.all_embeddings = raw_768
    pipe.augmented_embeddings = aug_864
    pipe.index = faiss.IndexFlatIP(768); pipe.index.add(raw_768)
    pipe.aug_index = faiss.IndexFlatIP(864); pipe.aug_index.add(aug_864)
    pipe.keyframe_map = {
        0: {"video_id": "v_distractor", "pts_time": 10.0, "source_frame_index": 0},
        1: {"video_id": "v_recipe", "pts_time": 10.0, "source_frame_index": 0},
        2: {"video_id": "v_noise", "pts_time": 10.0, "source_frame_index": 0},
    }
    pipe.video_keyframes = {
        "v_distractor": [{"faiss_id": 0, "pts_time": 10.0, "source_frame_index": 0}],
        "v_recipe": [{"faiss_id": 1, "pts_time": 10.0, "source_frame_index": 0}],
        "v_noise": [{"faiss_id": 2, "pts_time": 10.0, "source_frame_index": 0}],
    }
    pipe.video_durations = {"v_distractor": 40.0, "v_recipe": 40.0, "v_noise": 40.0}
    pipe.encode_texts = lambda texts, **kw: np.tile(raw_768[0:1], (len(texts), 1))  # type: ignore[method-assign]

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE fts_ocr USING fts5(observation_id, video_id, timestamp_ms, normalized_text)")
    conn.execute("CREATE VIRTUAL TABLE fts_asr USING fts5(segment_id, video_id, start_ms, end_ms, normalized_text)")
    conn.execute("INSERT INTO fts_ocr VALUES ('o1', 'v_recipe', 5000, 'Masala Dosa Recipe')")
    conn.execute("INSERT INTO fts_asr VALUES ('a1', 'v_recipe', 4000, 12000, 'add turmeric powder and mustard seeds')")
    # Generic single-word match on v_noise must NOT override visual ranking
    conn.execute("INSERT INTO fts_asr VALUES ('a2', 'v_noise', 4000, 12000, 'pan')")
    pipe.db_conn = conn

    res = pipe.search("cooking masala dosa with turmeric. sauteed mustard seeds in pan.", top_k=3, mode="accurate")
    assert res[0].video_id == "v_recipe"
    assert ("ocr" in res[0].match_status) or ("asr" in res[0].match_status)
    assert res[-1].video_id == "v_noise"
    pipe.close()


def test_fast_reranker_1bb_fallback_and_cross_space_projector_contract(tmp_path: Path) -> None:
    import json
    import faiss
    from videntra.encoders.multibackbone_text import CrossSpaceTextProjector
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.ranking.fast_reranker import LISTWISE_FEATURE_NAMES, LightGBMLambdaRankReranker
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    # 1. CrossSpaceTextProjector contract
    proj = CrossSpaceTextProjector(in_dim=16, target_dims={"pe_l": 12, "pe_bigg": 20}, hidden_dim=32)
    x = _norm((3, 16), seed=99)
    out = proj.project(x)
    assert set(out.keys()) == {"pe_l", "pe_bigg"}
    assert out["pe_l"].shape == (3, 12) and np.allclose(np.linalg.norm(out["pe_l"], axis=1), 1.0, atol=1e-5)
    assert out["pe_bigg"].shape == (3, 20) and np.allclose(np.linalg.norm(out["pe_bigg"], axis=1), 1.0, atol=1e-5)
    p_ckpt = tmp_path / "text_space_projector.pt"
    proj.save(p_ckpt)
    loaded_proj = CrossSpaceTextProjector.load(p_ckpt, device="cpu")
    out2 = loaded_proj.project(x)
    assert np.allclose(out["pe_l"], out2["pe_l"], atol=1e-5)
    assert np.allclose(out["pe_bigg"], out2["pe_bigg"], atol=1e-5)

    # 2. Pipeline 1-BB lgbm_lambdarank_1bb.txt loading when active_bbs == ('sig400',)
    rng = np.random.default_rng(123)
    vpg_dir = tmp_path / "vpg_1bb"
    mdl = CrossModalVPGTransformer(backbone_dims={"pe_bigg": 8, "pe_l": 8, "sig400": 8}, d_model=16, d_grid=16, n_heads=2, n_dec_layers=1)
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")
    mb_48 = tmp_path / "mb_48_1bb"
    mb_48.mkdir(parents=True, exist_ok=True)
    (mb_48 / "text_vocab.json").write_text(json.dumps([{"text_id": "t_0", "text": "dummy cached clause"}]), encoding="utf-8")
    n_f = 10
    pts = np.linspace(1.0, 29.0, n_f, dtype=np.float32)
    np.savez(
        mb_48 / "shard_s000.npz",
        video_item_ids=np.array(["full::v0", "full::v1"]),
        video_frame_counts=np.array([n_f, n_f], dtype=np.int32),
        video_durations_sec=np.array([30.0, 30.0], dtype=np.float32),
        video_frame_ordinals=np.stack([np.arange(n_f, dtype=np.int32)] * 2),
        video_frame_pts_sec=np.stack([pts, pts]),
        text_ids=np.array(["t_0"]),
        pe_bigg_frames=_norm((2 * n_f, 8), seed=1),
        pe_l_frames=_norm((2 * n_f, 8), seed=2),
        sig400_frames=_norm((2 * n_f, 8), seed=3),
        pe_bigg_texts=_norm((1, 8), seed=4),
        pe_l_texts=_norm((1, 8), seed=5),
        sig400_texts=_norm((1, 8), seed=6),
    )
    fr_dir = tmp_path / "fr_1bb"
    n_feat = len(LISTWISE_FEATURE_NAMES)
    feats = [rng.normal(size=(4, n_feat)).astype(np.float32) for _ in range(16)]
    labels = [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in range(16)]
    for f in feats:
        f[0, :6] += 1.5
    lgbm_1bb = LightGBMLambdaRankReranker()
    lgbm_1bb.fit(feats, labels, source_groups=[f"g_{i}" for i in range(16)], val_fraction=0.2, seed=42)
    lgbm_1bb.save(fr_dir / "lgbm_lambdarank_1bb.txt")

    class _MockOnline1BB:
        def encode_clauses(self, clauses):
            return {"sig400": _norm((len(clauses), 8), seed=7)}

    pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        rules_only=True,
        device="cpu",
        vlm_rerank_enabled=False,
        enable_grounder_v2=True,
        grounder_v2_dir=vpg_dir,
        multibackbone_features_dir=mb_48,
        lean_vpg_cascade=True,
        fast_reranker_mode="lgbm_lambdarank",
        fast_reranker_dir=fr_dir,
        online_mb_text_encoder=_MockOnline1BB(),
    )
    raw_768 = _norm((2, 768), seed=10)
    aug_864 = np.zeros((2, 864), dtype=np.float32); aug_864[:, :768] = raw_768
    pipe.all_embeddings = raw_768; pipe.augmented_embeddings = aug_864
    pipe.index = faiss.IndexFlatIP(768); pipe.index.add(raw_768)
    pipe.aug_index = faiss.IndexFlatIP(864); pipe.aug_index.add(aug_864)
    pipe.keyframe_map = {0: {"video_id": "v0", "pts_time": 5.0, "source_frame_index": 0}, 1: {"video_id": "v1", "pts_time": 5.0, "source_frame_index": 0}}
    pipe.video_keyframes = {"v0": [{"faiss_id": 0, "pts_time": 5.0, "source_frame_index": 0}], "v1": [{"faiss_id": 1, "pts_time": 5.0, "source_frame_index": 0}]}
    pipe.video_durations = {"v0": 30.0, "v1": 30.0}
    pipe.encode_texts = lambda texts, **kw: np.tile(raw_768[0:1], (len(texts), 1))  # type: ignore[method-assign]

    res = pipe.search("unseen query one. unseen query two.", top_k=2, mode="accurate")
    assert res
    assert pipe.last_diagnostics["fast_reranker"]["mode"] == "lgbm_lambdarank_1bb"
    pipe.close()


def test_narration_visual_faithfulness_and_gating(tmp_path: Path) -> None:
    import sqlite3
    from videntra.ranking.fast_reranker import (
        score_narration_visual_faithfulness,
        score_offline_narrations,
    )

    f_embs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    faithful = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    hallucinated = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    assert score_narration_visual_faithfulness(faithful, f_embs) == pytest.approx(1.0, abs=1e-5)
    assert score_narration_visual_faithfulness(hallucinated, f_embs) == pytest.approx(0.0, abs=1e-5)

    db_p = tmp_path / "narr.db"
    con = sqlite3.connect(str(db_p))
    con.execute(
        "CREATE TABLE OfflineVideoNarrations (video_id TEXT PRIMARY KEY, narration_text TEXT, faithfulness_score REAL)"
    )
    con.execute("CREATE VIRTUAL TABLE fts_narrations USING fts5(video_id UNINDEXED, narration_text)")
    con.execute(
        "INSERT INTO OfflineVideoNarrations VALUES (?, ?, ?)",
        ("v_ok", "man playing soccer on grass", 0.25),
    )
    con.execute("INSERT INTO fts_narrations VALUES (?, ?)", ("v_ok", "man playing soccer on grass"))
    con.execute(
        "INSERT INTO OfflineVideoNarrations VALUES (?, ?, ?)",
        ("v_halluc", "man playing soccer on moon", 0.05),
    )
    con.execute("INSERT INTO fts_narrations VALUES (?, ?)", ("v_halluc", "man playing soccer on moon"))
    con.commit()
    con.close()

    scores = score_offline_narrations(
        "man playing soccer",
        ["v_ok", "v_halluc"],
        db_path=db_p,
        faithfulness_thresh=0.14,
    )
    assert scores["v_ok"] > 0.0
    assert scores["v_halluc"] == 0.0
