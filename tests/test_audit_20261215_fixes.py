"""TDD RED->GREEN regression tests for 2026-12-15 Swarm Audit Fixes."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest


def _norm(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.normal(size=shape).astype(np.float32)
    arr /= np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    return arr


def _build_synthetic_vprg_fixture(
    tmp_path: Path,
    *,
    backbones: tuple[str, ...] = ("pe_l",),
    n_vids: int = 6,
    n_frames: int = 12,
    dim: int = 8,
    include_grounder: bool = True,
) -> tuple[Path, Path, Path | None, dict[str, Any]]:
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint

    feat_dir = tmp_path / "features_single"
    feat_dir.mkdir(parents=True, exist_ok=True)

    vids = [f"vid_{i:02d}" for i in range(n_vids)]
    queries_meta: list[dict[str, Any]] = []
    vocab: list[dict[str, str]] = []
    all_texts: list[str] = []

    for vi, vid in enumerate(vids):
        s0 = f"person performs action zero in video {vi}"
        s1 = f"person finishes action one in video {vi}"
        queries_meta.append({
            "video_id": vid,
            "sentences": [s0, s1],
            "timestamps": [[1.0, 10.0], [12.0, 22.0]],
        })
        for s_idx, txt in enumerate((s0, s1)):
            tid = f"t_{vi}_{s_idx}"
            vocab.append({"text_id": tid, "text": txt})
            all_texts.append(txt)

    (feat_dir / "text_vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    # Build deterministic embeddings per backbone
    rng = np.random.default_rng(123)
    npz_kwargs: dict[str, Any] = {
        "video_item_ids": np.array([f"full::{v}" for v in vids]),
        "video_frame_counts": np.array([n_frames] * n_vids, dtype=np.int32),
        "video_durations_sec": np.array([25.0] * n_vids, dtype=np.float32),
        "video_frame_ordinals": np.stack([np.arange(n_frames, dtype=np.int32)] * n_vids),
        "video_frame_pts_sec": np.stack([np.linspace(0.5, 24.5, n_frames, dtype=np.float32)] * n_vids),
        "text_ids": np.array([v["text_id"] for v in vocab]),
    }

    for b_idx, b in enumerate(backbones):
        f_base = _norm((n_vids * n_frames, dim), seed=100 + b_idx)
        t_vecs = _norm((len(vocab), dim), seed=200 + b_idx)
        # Align videos 0..3 well with their own text, but make vid_05 intentionally poorly aligned
        # so it falls outside top_k=4 in a top_k=4 test!
        for vi in range(n_vids - 1):
            f_slot = f_base[vi * n_frames : (vi + 1) * n_frames]
            f_slot[: n_frames // 2] = 0.85 * t_vecs[2 * vi] + 0.15 * f_slot[: n_frames // 2]
            f_slot[n_frames // 2 :] = 0.85 * t_vecs[2 * vi + 1] + 0.15 * f_slot[n_frames // 2 :]
            f_base[vi * n_frames : (vi + 1) * n_frames] = f_slot / np.maximum(
                np.linalg.norm(f_slot, axis=-1, keepdims=True), 1e-8
            )
        # Anti-align vid_05 frames with its own queries so vid_05 is outside top_k=4
        vi_last = n_vids - 1
        t_vecs[2 * vi_last] = -t_vecs[0]
        t_vecs[2 * vi_last + 1] = -t_vecs[1]
        f_last = np.tile(t_vecs[0:1], (n_frames, 1))
        f_base[vi_last * n_frames : (vi_last + 1) * n_frames] = f_last

        npz_kwargs[f"{b}_frames"] = f_base.astype(np.float16)
        npz_kwargs[f"{b}_texts"] = t_vecs.astype(np.float32)

    shard_path = feat_dir / "shard_s000.npz"
    np.savez(shard_path, **npz_kwargs)
    shard_rel = str(shard_path)

    manifest = {
        "queries": queries_meta,
        "gallery_items": [
            {"video_id": v, "feature_item_id": f"full::{v}", "npz_shard": shard_rel}
            for v in vids
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    gdir: Path | None = None
    if include_grounder:
        gdir = tmp_path / "vpg_1bb"
        mdl = CrossModalVPGTransformer(
            backbone_dims={b: dim for b in backbones},
            d_model=16,
            d_grid=16,
            n_heads=2,
            n_dec_layers=1,
            dropout=0.0,
        )
        save_vpg_checkpoint(mdl, gdir / "vpg_transformer_s42.pt")

    _ = rng
    return manifest_path, feat_dir, gdir, manifest


# ---------------------------------------------------------------------------
# Task 1 (1a, 1b, 1c): VPRG Runner separation, anonymized top-100, 1-BB loader
# ---------------------------------------------------------------------------


def test_vprg_1a_1b_separates_h1_variants_ci_and_saves_anonymized_full_topk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.eval_vprg_benchmark as evb

    manifest_path, feat_dir, gdir, manifest = _build_synthetic_vprg_fixture(
        tmp_path, backbones=("pe_l",), n_vids=6, n_frames=12, include_grounder=True
    )
    assert gdir is not None
    monkeypatch.setattr(evb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(evb, "DEFAULT_V5_PEL_1BB_DIR", gdir)

    # Fix manifest shard paths relative to REPO_ROOT=tmp_path
    for g in manifest["gallery_items"]:
        g["npz_shard"] = "features_single/shard_s000.npz"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    out_dir = tmp_path / "out_vprg"
    gallery_feats, text_embs = evb.load_gallery_features_and_texts(manifest, feat_dir, ("pe_l",))

    res_base = evb.run_single_config(
        "vpg_v5_pel_1bb_ft",
        manifest,
        gallery_feats,
        text_embs,
        out_dir,
        device="cpu",
        top_k=4,
    )
    res_h1 = evb.run_single_config(
        "vpg_v5_pel_1bb_ft_h1",
        manifest,
        gallery_feats,
        text_embs,
        out_dir,
        device="cpu",
        top_k=4,
    )
    assert "vprg" in res_base and "vprg" in res_h1

    preds_h1 = json.loads((out_dir / "vpg_v5_pel_1bb_ft_h1" / "preds.json").read_text(encoding="utf-8"))
    eval_h1 = json.loads((out_dir / "vpg_v5_pel_1bb_ft_h1" / "eval.json").read_text(encoding="utf-8"))

    # (1b) Full top-K spans keyed by anonymized query ID (`q_0000`..), NEVER filtered by GT video!
    assert "proposals_on_gt_video_when_in_top100" not in preds_h1
    assert "top100_proposals_by_qid" in preds_h1
    prop_map = preds_h1["top100_proposals_by_qid"]
    assert set(prop_map.keys()) == {f"q_{i:04d}" for i in range(6)}
    for qid, vid_spans in prop_map.items():
        # Every query must store proposals for ALL top_k=4 retrieved videos (including non-GT ones!)
        assert len(vid_spans) == 4, f"{qid} stored {len(vid_spans)} instead of top_k=4"
        for sp_list in vid_spans.values():
            assert len(sp_list) == 2

    # (1a) Clean separation of h1_primary vs h1_extra_rerank in preds, eval, and bootstrap CI
    assert "h1_primary" in eval_h1 and "h1_extra_rerank" in eval_h1
    for var_k in ("h1_primary", "h1_extra_rerank"):
        v_obj = eval_h1[var_k]
        assert "metrics" in v_obj
        assert "vr_metrics" in v_obj
        assert "per_sentence_hits" in v_obj
        assert "sentence_video_ids" in v_obj
        assert len(v_obj["sentence_video_ids"]) == 12
    assert "variants" in preds_h1
    assert "h1_primary" in preds_h1["variants"]
    assert "h1_extra_rerank" in preds_h1["variants"]
    assert set(preds_h1["variants"]["h1_primary"]["top100_ranked_videos_by_qid"].keys()) == {f"q_{i:04d}" for i in range(6)}
    assert set(preds_h1["variants"]["h1_extra_rerank"]["top100_ranked_videos_by_qid"].keys()) == {f"q_{i:04d}" for i in range(6)}

    # (1d) Runner provenance label must NOT falsely claim official upstream runner
    assert eval_h1["protocol_alignment"]["is_official_upstream_runner"] is False

    # Bootstrap helper strictly matches each variant's own per_sentence_hits to its own metrics
    eval_base = json.loads((out_dir / "vpg_v5_pel_1bb_ft" / "eval.json").read_text(encoding="utf-8"))
    boot_prim = evb.compute_variant_paired_bootstrap(
        eval_h1, eval_base, cand_variant="h1_primary", base_variant="h1_primary", n_resamples=200, seed=7
    )
    boot_extra = evb.compute_variant_paired_bootstrap(
        eval_h1, eval_base, cand_variant="h1_extra_rerank", base_variant="h1_primary", n_resamples=200, seed=7
    )
    assert boot_prim["cand_variant"] == "h1_primary"
    assert boot_extra["cand_variant"] == "h1_extra_rerank"
    assert boot_prim["R@10_IoU0.5"]["delta_mean"] == pytest.approx(
        eval_h1["h1_primary"]["metrics"]["R@10_IoU0.5"] - eval_base["h1_primary"]["metrics"]["R@10_IoU0.5"],
        abs=1e-4,
    )
    assert boot_extra["R@10_IoU0.5"]["delta_mean"] == pytest.approx(
        eval_h1["h1_extra_rerank"]["metrics"]["R@10_IoU0.5"] - eval_base["h1_primary"]["metrics"]["R@10_IoU0.5"],
        abs=1e-4,
    )


def test_vprg_1c_single_backbone_pe_l_cli_loads_without_all_backbones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.eval_vprg_benchmark as evb

    manifest_path, feat_dir, gdir, manifest = _build_synthetic_vprg_fixture(
        tmp_path, backbones=("pe_l",), n_vids=5, n_frames=10, include_grounder=True
    )
    assert gdir is not None
    for g in manifest["gallery_items"]:
        g["npz_shard"] = "features_single/shard_s000.npz"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Double-check shard ONLY contains pe_l, NOT pe_bigg or sig400
    with np.load(feat_dir / "shard_s000.npz", allow_pickle=False) as z:
        assert "pe_l_frames" in z.files and "pe_l_texts" in z.files
        assert "pe_bigg_frames" not in z.files and "sig400_frames" not in z.files

    out_dir = tmp_path / "out_1bb_cli"
    monkeypatch.setattr(evb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(evb, "DEFAULT_V5_PEL_1BB_DIR", gdir)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_vprg_benchmark.py",
            "--manifest",
            str(manifest_path),
            "--tune-feat-dir",
            str(feat_dir),
            "--out-dir",
            str(out_dir),
            "--modes",
            "zeroshot_pel",
            "vpg_v5_pel_1bb_ft_h1",
            "--device",
            "cpu",
            "--top-k",
            "4",
        ],
    )
    evb.main()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "bootstrap_comparisons.json").is_file()
    boot = json.loads((out_dir / "bootstrap_comparisons.json").read_text(encoding="utf-8"))
    assert len(boot) >= 1


# ---------------------------------------------------------------------------
# Task 2 (Audit Fix #4): Duplicate consecutive PTS in 48f and 128f padded videos
# ---------------------------------------------------------------------------


def _build_padded_short_pipeline(tmp_path: Path):
    import faiss
    from videntra.localization.vpg_transformer import CrossModalVPGTransformer, save_vpg_checkpoint
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    clauses = ["man plays guitar", "man stands up"]
    vpg_dir = tmp_path / "vpg_pad"
    mdl = CrossModalVPGTransformer(
        backbone_dims={"pe_bigg": 8, "pe_l": 8, "sig400": 8},
        d_model=16,
        d_grid=16,
        n_heads=2,
        n_dec_layers=1,
        dropout=0.0,
    )
    save_vpg_checkpoint(mdl, vpg_dir / "vpg_transformer_s42.pt")

    mb_48 = tmp_path / "mb_48"
    mb_128 = tmp_path / "mb_128"
    mb_48.mkdir(parents=True, exist_ok=True)
    mb_128.mkdir(parents=True, exist_ok=True)
    vocab_json = json.dumps([{"text_id": f"t_{i}", "text": t} for i, t in enumerate(clauses)])
    (mb_48 / "text_vocab.json").write_text(vocab_json, encoding="utf-8")
    (mb_128 / "text_vocab.json").write_text(vocab_json, encoding="utf-8")
    t_vec = _norm((len(clauses), 8), seed=9)

    # 4 videos:
    # - v_00: short 48f padded (U=15 unique decoded frames repeated to 48) AND 128f padded (U=15 -> 128)
    # - v_01: medium 128f padded (U=48 -> 48 unique in 48f, U=78 -> 128 padded in 128f)
    # - v_02, v_03: normal non-padded 48f and 128f
    vids = ["v_00", "v_01", "v_02", "v_03"]

    def _make_padded_vid(u_unique: int, grid_m: int, dur: float, seed: int):
        u_pts = np.linspace(0.0, dur - 0.3, u_unique, dtype=np.float32)
        u_ords = np.arange(u_unique, dtype=np.int32)
        u_emb = _norm((u_unique, 8), seed=seed)
        if u_unique < grid_m:
            sample_idx = np.linspace(0, u_unique - 1, grid_m).astype(np.int32)
        else:
            sample_idx = np.arange(grid_m, dtype=np.int32)
        return u_ords[sample_idx], u_pts[sample_idx], u_emb[sample_idx]

    for target_dir, grid_m, u_map in (
        (mb_48, 48, {"v_00": (15, 5.0), "v_01": (48, 25.0), "v_02": (48, 40.0), "v_03": (48, 40.0)}),
        (mb_128, 128, {"v_00": (15, 5.0), "v_01": (78, 25.0), "v_02": (128, 40.0), "v_03": (128, 40.0)}),
    ):
        ords_list, pts_list, f_chunks, durs = [], [], [], []
        for vi, v in enumerate(vids):
            u_cnt, dur_v = u_map[v]
            o_arr, p_arr, f_arr = _make_padded_vid(u_cnt, grid_m, dur_v, seed=30 + vi)
            ords_list.append(o_arr)
            pts_list.append(p_arr)
            f_chunks.append(f_arr)
            durs.append(dur_v)
        f_all = np.vstack(f_chunks)
        np.savez(
            target_dir / "shard_s000.npz",
            video_item_ids=np.array([f"full::{v}" for v in vids]),
            video_frame_counts=np.array([grid_m] * len(vids), dtype=np.int32),
            video_durations_sec=np.array(durs, dtype=np.float32),
            video_frame_ordinals=np.stack(ords_list),
            video_frame_pts_sec=np.stack(pts_list),
            text_ids=np.array([f"t_{i}" for i in range(len(clauses))]),
            pe_bigg_frames=f_all,
            pe_l_frames=f_all,
            sig400_frames=f_all,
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
        multibackbone_dense128_dir=mb_128,
        lean_vpg_cascade=True,
        coarse_to_fine_top_k=2,
        fast_reranker_mode="training_free",
        capture_vpg_signals=True,
    )
    raw_768 = _norm((len(vids) * 2, 768), seed=10)
    aug_864 = np.zeros((len(vids) * 2, 864), dtype=np.float32)
    aug_864[:, :768] = raw_768
    pipe.all_embeddings = raw_768
    pipe.augmented_embeddings = aug_864
    pipe.index = faiss.IndexFlatIP(768)
    pipe.index.add(raw_768)
    pipe.aug_index = faiss.IndexFlatIP(864)
    pipe.aug_index.add(aug_864)
    pipe.keyframe_map = {}
    pipe.video_keyframes = {}
    pipe.video_durations = {"v_00": 5.0, "v_01": 25.0, "v_02": 40.0, "v_03": 40.0}
    for vi, v in enumerate(vids):
        kfs = []
        for kj, pts_t in enumerate(np.linspace(0.2, pipe.video_durations[v] - 0.2, 6).tolist()):
            fid = vi * 2 + (kj % 2)
            pipe.keyframe_map[fid] = {"video_id": v, "pts_time": float(pts_t), "source_frame_index": kj}
            kfs.append({"faiss_id": fid, "pts_time": float(pts_t), "source_frame_index": kj})
        pipe.video_keyframes[v] = kfs
    pipe.encode_texts = lambda texts, **kw: np.tile(raw_768[0:1], (len(texts), 1))  # type: ignore[method-assign]
    return pipe


def test_audit4_pipeline_capture_masks_duplicate_pts_for_48f_and_128f_short_videos(tmp_path: Path) -> None:
    pipe = _build_padded_short_pipeline(tmp_path)
    pipe.search_with_metadata(snapshot_id="pad_test", query="man plays guitar. man stands up.", top_k=4, mode="accurate")
    cap = getattr(pipe, "_last_captured_reloc_inputs", {})
    assert len(cap) == 4

    # v_00 has 15 unique decoded frames (whether 48f or 128f grid); v_01 has 78 (if C2F 128f) or 48 (if 48f)
    for vid, entry in cap.items():
        ts = np.asarray(entry["timestamps_sec"], dtype=np.float64)
        assert np.all(np.diff(ts) > 0), f"{vid} still has duplicate/non-increasing PTS: {ts[:10]}"
        assert "valid_frame_mask" in entry
        assert "frame_ordinals" in entry
        assert "raw_grid_len" in entry
        assert "unique_frame_count" in entry
        assert int(entry["unique_frame_count"]) == int(ts.shape[0])
        assert int(np.sum(np.asarray(entry["valid_frame_mask"], dtype=bool))) == int(ts.shape[0])
        # Verify exact decoded presentation-order ordinals (strictly increasing, no FPS fake interpolation)
        ords = np.asarray(entry["frame_ordinals"], dtype=np.int64)
        assert np.all(np.diff(ords) > 0)
        # Boundary probability masses must remain valid distributions after ledger pooling
        ps = np.asarray(entry["p_start_global"], dtype=np.float64)
        pe = np.asarray(entry["p_end_global"], dtype=np.float64)
        assert ps.shape[1] == ts.shape[0] and pe.shape[1] == ts.shape[0]
        assert np.allclose(ps.sum(axis=1), 1.0, atol=1e-4)
        assert np.allclose(pe.sum(axis=1), 1.0, atol=1e-4)

    # Specifically verify v_00 kept its true 15 decoded frames (not 48 or 128 fake FPS-interpolated timestamps!)
    assert cap["v_00"]["unique_frame_count"] == 15
    assert np.allclose(cap["v_00"]["timestamps_sec"], np.linspace(0.0, 4.7, 15, dtype=np.float32), atol=1e-5)


def test_audit4_run_adaptive_grounding_canonicalizes_legacy_48f_and_128f_captures() -> None:
    from scripts.run_adaptive_grounding_experiments import (
        _verify_captured_signals_summary,
        canonicalize_captured_signals,
    )
    from videntra.localization.selective_relocalization import selective_relocalize_chain

    # Simulate legacy cached captures WITHOUT valid_frame_mask:
    # one 48f padded (U=15 -> 48) and one 128f padded (U=78 -> 128), plus one normal 128f
    def _legacy_entry(u_cnt: int, m_grid: int, dur: float, seed: int) -> dict[str, Any]:
        u_pts = np.linspace(0.0, dur - 0.3, u_cnt, dtype=np.float32)
        idx = np.linspace(0, u_cnt - 1, m_grid).astype(np.int32)
        ts = u_pts[idx]
        dc = _norm((2, u_cnt), seed=seed)[:, idx].astype(np.float64)
        fe = _norm((u_cnt, 8), seed=seed + 1)[idx].astype(np.float32)
        ps = np.full((2, m_grid), 1.0 / m_grid, dtype=np.float64)
        pe = np.full((2, m_grid), 1.0 / m_grid, dtype=np.float64)
        ip = np.full((2, m_grid), 0.5, dtype=np.float64)
        return {
            "base_spans": np.array([[0.5, dur * 0.4], [dur * 0.5, dur - 0.5]], dtype=np.float64),
            "dense_curve": dc,
            "bb_curves": {"sig400": dc},
            "frame_embeddings": fe,
            "timestamps_sec": ts,
            "duration_sec": dur,
            "relations_to_prev": ["start", "before"],
            "seed_spans": np.array([[[0.5, dur * 0.4], [dur * 0.5, dur - 0.5]]], dtype=np.float64),
            "p_start_global": ps,
            "p_end_global": pe,
            "inside_probs": ip,
        }

    raw_captured = {
        "q1": {
            "v_48_short": _legacy_entry(15, 48, 5.0, seed=1),
            "v_128_short": _legacy_entry(78, 128, 25.0, seed=2),
            "v_128_ok": _legacy_entry(128, 128, 40.0, seed=3),
        }
    }
    raw_summary = _verify_captured_signals_summary(raw_captured)
    assert raw_summary["shape_pts_valid"] == 1  # only v_128_ok is strictly increasing before fix

    fixed = canonicalize_captured_signals(raw_captured)
    fixed_summary = _verify_captured_signals_summary(fixed)
    assert fixed_summary["total_records"] == 3
    assert fixed_summary["records_with_all_signals"] == 3
    assert fixed_summary["shape_pts_valid"] == 3
    assert fixed_summary["masked_duplicate_records"] == 2
    assert fixed_summary["duplicate_pts_pairs_masked"] == (48 - 15) + (128 - 78)

    # Confirm selective_relocalize_chain runs cleanly on both fixed 48f and 128f entries
    for vid in ("v_48_short", "v_128_short"):
        cap = fixed["q1"][vid]
        new_sp, _ = selective_relocalize_chain(
            base_spans=cap["base_spans"],
            dense_curve=cap["dense_curve"],
            frame_embeddings=cap["frame_embeddings"],
            timestamps_sec=cap["timestamps_sec"],
            duration_sec=cap["duration_sec"],
            relations_to_prev=cap["relations_to_prev"],
            seed_spans=cap["seed_spans"],
            p_start_global=cap["p_start_global"],
            p_end_global=cap["p_end_global"],
            inside_probs=cap["inside_probs"],
            backbone_curves=cap["bb_curves"],
            mode="vpg_multihyp",
            use_ot_candidates=True,
            use_ot_features=True,
        )
        assert np.all(np.isfinite(new_sp))


# ---------------------------------------------------------------------------
# Task 3 (Audit Fix #5): Phase 8 grouped OOF (zero positive reuse) & real API TestClient
# ---------------------------------------------------------------------------


def test_audit5_grouped_oof_hard_negatives_same_fold_zero_positive_reuse() -> None:
    from scripts.eval_phase8_evidence_reliability import evaluate_grouped_oof_with_hard_negatives

    rng = np.random.default_rng(20261215)
    n_pos = 25
    n_vis_na = 20

    ans_recs = []
    hn_recs = []
    for i in range(n_pos):
        qid = f"q_ans_{i:03d}"
        # Positive feature distribution
        f_pos = rng.normal(loc=[0.30, 1.5, 0.06, 0.31, -0.35], scale=[0.04, 0.4, 0.02, 0.04, 0.10])
        ans_recs.append({
            "id": qid,
            "query": f"query {i}",
            "answerable": 1,
            "raw_top1": float(f_pos[0]),
            "raw_z": float(f_pos[1]),
            "margin": float(f_pos[2]),
            "energy": float(f_pos[3]),
            "mean_unc": float(-f_pos[4]),
        })
        # Matched hard negative tied to qid
        f_hn = rng.normal(loc=[0.18, 0.4, 0.01, 0.19, -0.65], scale=[0.04, 0.4, 0.02, 0.04, 0.10])
        hn_recs.append({
            "id": f"hn_{qid}",
            "parent_query_id": qid,
            "query": f"hard neg query {i}",
            "answerable": 0,
            "raw_top1": float(f_hn[0]),
            "raw_z": float(f_hn[1]),
            "margin": float(f_hn[2]),
            "energy": float(f_hn[3]),
            "mean_unc": float(-f_hn[4]),
        })

    vis_na_recs = []
    for j in range(n_vis_na):
        f_na = rng.normal(loc=[0.16, 0.3, 0.01, 0.17, -0.70], scale=[0.04, 0.4, 0.02, 0.04, 0.10])
        vis_na_recs.append({
            "id": f"vis_na_{j:03d}",
            "query": f"vis na {j}",
            "answerable": 0,
            "raw_top1": float(f_na[0]),
            "raw_z": float(f_na[1]),
            "margin": float(f_na[2]),
            "energy": float(f_na[3]),
            "mean_unc": float(-f_na[4]),
        })

    out = evaluate_grouped_oof_with_hard_negatives(
        ans_recs,
        vis_na_recs,
        hn_recs,
        n_folds=5,
        seed=20261213,
    )
    assert out["evaluation_protocol"] == "grouped_oof_zero_positive_reuse"
    assert out["used_fitted_positives_in_eval"] is False
    assert out["max_train_val_group_overlap"] == 0
    assert out["matched_pair_same_fold_rate"] == pytest.approx(1.0)
    assert out["n_pos"] == n_pos
    assert out["n_hard_neg"] == n_pos
    assert "standardized_platt_unc_eval" in out
    assert 0.5 < out["standardized_platt_unc_eval"]["auroc"] <= 1.0
    assert len(out["fold_diagnostics"]) == 5
    for fd in out["fold_diagnostics"]:
        assert fd["train_val_group_overlap"] == 0
        assert fd["val_pos_in_train"] == 0


def test_audit5_real_api_testclient_loads_explicit_calibrator_artifact_and_scores_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi.testclient import TestClient

    from tests.test_audit_20261214_fixes import _build_synthetic_pipeline
    from videntra.api.app import create_app
    from videntra.ranking.evidence_reliability import (
        compute_evidence_ood_features,
        load_evidence_calibrator,
        score_evidence_calibrator,
    )

    # Prefer the real phase8 artifact on disk if present; otherwise create a realistic artifact
    real_art = Path("work/experiments/audit_verify_20261214/api_reliability_v2/evidence_calibrator.json")
    if real_art.is_file():
        cal_path = real_art
    else:
        cal_path = tmp_path / "evidence_calibrator.json"
        cal_path.write_text(
            json.dumps({
                "schema": "phase8_standardized_platt",
                "name": "phase8_platt_std_unc",
                "version": "2026.12.14",
                "feature_names": ["raw_top1", "raw_z", "margin", "energy", "neg_mean_unc"],
                "mean": [0.24, 1.4, 0.04, 0.25, -0.45],
                "std": [0.06, 0.7, 0.03, 0.06, 0.15],
                "weights": [1.8, 0.7, 0.6, 1.2, 0.9],
                "intercept": 0.25,
                "unknown_thresh": 0.50,
            }),
            encoding="utf-8",
        )

    monkeypatch.setenv("VIDENTRA_EVIDENCE_CALIBRATOR_PATH", str(cal_path))
    loaded = load_evidence_calibrator()
    assert loaded is not None
    assert loaded["name"] == "phase8_platt_std_unc"

    # Pipeline has evidence_calibrator=None so API MUST call load_evidence_calibrator() itself!
    pipe = _build_synthetic_pipeline(tmp_path, n_vids=6, n_f_48=12)
    assert pipe.evidence_calibrator is None
    app = create_app(pipeline=pipe, snapshot_id="audit_cal_test")

    with TestClient(app) as client:
        resp = client.post(
            "/v1/search",
            json={
                "query": "man plays guitar. man stands up.",
                "top_k": 4,
                "mode": "accurate",
                "ranking_mode": "diverse_video",
            },
        )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    ev_a = body["evidence_assessment"]
    assert ev_a is not None
    assert ev_a["calibrator_info"]["active"] is True
    assert ev_a["calibrator_info"]["name"] == loaded["name"]
    assert ev_a["calibrator_info"]["version"] == loaded["version"]
    assert body["diagnostics"]["evidence_calibrator"]["active"] is True

    # Verify served calibrated_confidence matches score_evidence_calibrator on the response's own raw signals
    sigs = ev_a["signals"]
    assert ev_a["calibrated_confidence"] is not None
    expected_conf = score_evidence_calibrator(
        loaded,
        {
            "raw_top1": sigs["raw_visual_top1"],
            "raw_z": sigs["raw_visual_z"],
            "margin": sigs["raw_visual_margin"],
            "energy": sigs["raw_energy"],
            "neg_mean_unc": -sigs["mean_event_uncertainty"],
        },
    )
    assert expected_conf is not None
    assert float(ev_a["calibrated_confidence"]) == pytest.approx(float(expected_conf), abs=1e-4)


# ---------------------------------------------------------------------------
# Task 4 (Round 2 Prep): H3-T1 Boundary Tightening flag in eval_vprg_benchmark.py
# ---------------------------------------------------------------------------


def test_vprg_h3_t1_boundary_tightening_reduces_overexpansion_and_cli_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.eval_vprg_benchmark as evb

    # 1. Pure unit test on tighten_boundaries_h3_t1:
    # Raw VPG span over-expanded to [2.0, 22.0] (20s), while sharpened peak mass sits at [5.0, 10.0]
    pts = np.linspace(0.0, 24.0, 25, dtype=np.float64)
    ps = np.full((1, 25), 0.01, dtype=np.float64)
    pe = np.full((1, 25), 0.01, dtype=np.float64)
    ps[0, 5] = 0.70  # sharp peak at t=5.0s
    ps[0, 4] = 0.08
    ps[0, 6] = 0.08
    pe[0, 10] = 0.70  # sharp peak at t=10.0s
    pe[0, 9] = 0.08
    pe[0, 11] = 0.08

    tight = evb.tighten_boundaries_h3_t1(
        [(2.0, 22.0)],
        ps,
        pe,
        pts,
        duration_sec=25.0,
        window_radius=2,
        temp=0.5,
        local_alpha=0.80,
    )
    assert len(tight) == 1
    ns, ne = tight[0]
    # Tightened span must move inward substantially from (2.0, 22.0) toward (5.0, 10.0)
    assert ns > 4.0 and ne < 13.0
    assert 0.0 <= ns < ne <= 25.0

    # 2. CLI end-to-end test with --h3-t1 flag on single-backbone PE-Core-L shard
    manifest_path, feat_dir, gdir, manifest = _build_synthetic_vprg_fixture(
        tmp_path, backbones=("pe_l",), n_vids=5, n_frames=10, include_grounder=True
    )
    assert gdir is not None
    for g in manifest["gallery_items"]:
        g["npz_shard"] = "features_single/shard_s000.npz"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    out_dir = tmp_path / "out_h3_t1"
    monkeypatch.setattr(evb, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(evb, "DEFAULT_V5_PEL_1BB_DIR", gdir)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_vprg_benchmark.py",
            "--manifest",
            str(manifest_path),
            "--tune-feat-dir",
            str(feat_dir),
            "--out-dir",
            str(out_dir),
            "--modes",
            "vpg_v5_pel_1bb_ft_h1",
            "--device",
            "cpu",
            "--top-k",
            "4",
            "--h3-t1",
            "--h3-window-radius",
            "2",
            "--h3-temp",
            "0.7",
            "--h3-local-alpha",
            "0.65",
        ],
    )
    evb.main()
    ev_doc = json.loads((out_dir / "vpg_v5_pel_1bb_ft_h1" / "eval.json").read_text(encoding="utf-8"))
    assert ev_doc["h3_t1"]["enabled"] is True
    assert ev_doc["h3_t1"]["window_radius"] == 2
    assert ev_doc["h3_t1"]["temp"] == pytest.approx(0.7)
    assert ev_doc["h3_t1"]["local_alpha"] == pytest.approx(0.65)


def test_vprg_p1_3_chunked_similarity_matrix_matches_unchunked_parity() -> None:
    """P1-3: chunked sent_chunk scoring must match unchunked matrix within atol=1e-6."""
    import scripts.eval_vprg_benchmark as evb

    rng = np.random.default_rng(20261215)
    n_g, m_f, n_q, s_per_q, d = 12, 16, 15, 3, 16
    backbones = ("pe_bigg", "pe_l", "sig400")
    gallery_ids = [f"v_{i:02d}" for i in range(n_g)]
    gallery_feats: dict[str, dict[str, Any]] = {}
    for vid in gallery_ids:
        entry: dict[str, Any] = {"pts_sec": np.linspace(0.0, 20.0, m_f, dtype=np.float32)}
        for b in backbones:
            entry[b] = _norm((m_f, d), seed=int(rng.integers(0, 10000))).astype(np.float16)
        gallery_feats[vid] = entry

    blinded_queries = []
    text_embs: dict[str, dict[str, np.ndarray]] = {b: {} for b in backbones}
    for qi in range(n_q):
        sents = [f"query {qi} event {sj}" for sj in range(s_per_q)]
        blinded_queries.append({"opaque_qid": f"q_{qi:04d}", "sentences": sents})
        for st in sents:
            for b in backbones:
                text_embs[b][st] = _norm((d,), seed=int(rng.integers(0, 10000))).astype(np.float32)

    for ret_mode, bbs in (("calibrated", backbones), ("mean_max", ("pe_l",)), ("mean_max", ("pe_l", "sig400"))):
        ref = evb.compute_paragraph_similarity_matrix(
            blinded_queries,
            gallery_ids,
            gallery_feats,
            text_embs,
            bbs,
            retrieval_mode=ret_mode,
            sent_chunk=10000,
        )
        chunked = evb.compute_paragraph_similarity_matrix(
            blinded_queries,
            gallery_ids,
            gallery_feats,
            text_embs,
            bbs,
            retrieval_mode=ret_mode,
            sent_chunk=4,
        )
        assert chunked.shape == (n_q, n_g)
        assert np.allclose(chunked, ref, atol=1e-6, rtol=1e-6)
