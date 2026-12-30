"""TDD tests for shared library helpers extracted from scripts (P3)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest


def test_runner_compatibility_with_public_libraries(tmp_path: Path):
    from scripts import run_activitynet_videocomp_pipeline as runner
    from scripts import modal_videntra_worker, train_tvr_vcmr_v4
    from videntra.ops import modal_worker
    from videntra.benchmarks import activitynet_extraction as extraction
    from videntra.evaluation.activitynet_split import evaluate_split_cpu_methods
    from videntra.evaluation.tvr_vcmr_dev import evaluate_vcmr_dev_v4

    assert modal_videntra_worker is modal_worker
    assert runner.cmd_extract_split is extraction.extract_split
    assert runner._run_local_extract_shards is extraction.run_local_extract_shards
    assert runner._evaluate_split_cpu_methods is evaluate_split_cpu_methods
    assert train_tvr_vcmr_v4.evaluate_vcmr_dev_v4 is evaluate_vcmr_dev_v4
    with pytest.raises(FileNotFoundError, match="synthetic_manifest"):
        extraction.extract_split(tmp_path, split="synthetic")


def test_runners_use_extracted_helpers_directly() -> None:
    root = Path(__file__).resolve().parents[2]
    shared = {"select_representative_moments_by_video", "_load_split_feature_store", "_load_dense128_frame_data"}
    offenders = []
    for directory in ("scripts", "experiments"):
        for path in (root / directory).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(("scripts.", "experiments.")):
                    for alias in node.names:
                        if alias.name in shared:
                            offenders.append((path.name, node.lineno, alias.name))
    assert not offenders


def _write_fake_split(work_root: Path, split: str, *, num_frames: int = 4, vid_id: str = "full::v0") -> None:
    feat_dir = work_root / "features" / split
    feat_dir.mkdir(parents=True, exist_ok=True)
    vocab = [{"text_id": "t0", "text": "a person runs"}]
    (feat_dir / "text_vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    np.savez(
        feat_dir / f"{split}_s00.npz",
        video_item_ids=np.asarray([vid_id]),
        video_frame_counts=np.asarray([num_frames], dtype=np.int32),
        video_durations_sec=np.asarray([12.0], dtype=np.float32),
        video_frame_ordinals=np.arange(num_frames, dtype=np.int32).reshape(1, num_frames),
        video_frame_pts_sec=np.linspace(1.0, 11.0, num_frames, dtype=np.float32).reshape(1, num_frames),
        pe_bigg_frames=np.ones((num_frames, 4), dtype=np.float16),
        pe_l_frames=np.full((num_frames, 4), 2.0, dtype=np.float16),
        sig400_frames=np.full((num_frames, 4), 3.0, dtype=np.float16),
        text_ids=np.asarray(["t0"]),
        pe_bigg_texts=np.ones((1, 4), dtype=np.float32),
        pe_l_texts=np.full((1, 4), 2.0, dtype=np.float32),
        sig400_texts=np.full((1, 4), 3.0, dtype=np.float32),
    )


def _write_fake_dense(work_root: Path, split: str, num_frames: int = 8, vid_id: str = "full::v0") -> None:
    feat_dir = work_root / "features" / f"{split}_dense{num_frames}"
    feat_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        feat_dir / f"{split}_dense{num_frames}_s00.npz",
        video_item_ids=np.asarray([vid_id]),
        video_frame_counts=np.asarray([num_frames], dtype=np.int32),
        video_durations_sec=np.asarray([20.0], dtype=np.float32),
        video_frame_ordinals=np.arange(num_frames, dtype=np.int32).reshape(1, num_frames),
        video_frame_pts_sec=np.linspace(0.5, 19.5, num_frames, dtype=np.float32).reshape(1, num_frames),
        pe_bigg_frames=np.ones((num_frames, 4), dtype=np.float16),
        pe_l_frames=np.full((num_frames, 4), 2.0, dtype=np.float16),
        sig400_frames=np.full((num_frames, 4), 3.0, dtype=np.float16),
    )


def test_load_split_feature_store_and_compat_alias(tmp_path: Path) -> None:
    from videntra.storage.feature_store import load_split_feature_store
    from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store

    _write_fake_split(tmp_path, "tune", vid_id="full::vt")
    _write_fake_split(tmp_path, "train_clean", vid_id="full::vc")

    assert _load_split_feature_store is load_split_feature_store
    st_tune = load_split_feature_store(tmp_path, "tune")
    st_train = load_split_feature_store(tmp_path, "train_clean")
    assert list(st_tune["frame_data"].keys()) == ["full::vt"]
    assert list(st_train["frame_data"].keys()) == ["full::vc"]
    assert st_tune["text_str_to_idx"] == {"a person runs": 0}
    assert st_tune["text_vecs"]["sig400"].dtype == np.float32
    assert st_tune["frame_data"]["full::vt"]["pe_bigg"].dtype == np.float32

    with pytest.raises(FileNotFoundError):
        load_split_feature_store(tmp_path, "missing_split")


def test_load_dense128_frame_data_and_compat_alias(tmp_path: Path) -> None:
    from videntra.storage.feature_store import load_dense128_frame_data
    from scripts.run_activitynet_grounder_upgrade import _load_dense128_frame_data

    assert _load_dense128_frame_data is load_dense128_frame_data
    assert load_dense128_frame_data(tmp_path, "tune", 128) == {}

    _write_fake_dense(tmp_path, "tune", num_frames=8, vid_id="full::vd")
    dense = load_dense128_frame_data(tmp_path, "tune", 8)
    assert list(dense.keys()) == ["full::vd"]
    assert dense["full::vd"]["pts_sec"].shape == (8,)
    assert dense["full::vd"]["sig400"].dtype == np.float32


def test_select_representative_moments_by_video_and_compat_alias() -> None:
    from videntra.evaluation.moment_selection import select_representative_moments_by_video
    from scripts.benchmark_local_unified import select_representative_moments_by_video as compat_fn

    assert compat_fn is select_representative_moments_by_video
    primary = SimpleNamespace(video_id="v1", match_status="visual", event_spans=({"start_sec": 0.0, "end_sec": 2.0},), ranking_score=0.8)
    secondary = SimpleNamespace(video_id="v1", match_status="visual+multi_window", event_spans=(), ranking_score=0.95)
    other = SimpleNamespace(video_id="v2", match_status="visual", event_spans=(), ranking_score=0.5)
    rep, overwritten = select_representative_moments_by_video([primary, secondary, other])
    assert rep["v1"] is primary
    assert rep["v2"] is other
    assert overwritten == 1


def test_shared_library_imports_have_no_heavy_side_effects() -> None:
    code = (
        "import sys; "
        "import videntra.storage.feature_store; "
        "import videntra.storage.media_keys; "
        "import videntra.evaluation.moment_selection; "
        "import videntra.evaluation.relocalization_metrics; "
        "import videntra.evaluation.chain_diagnostics; "
        "import videntra.evaluation.split_lock; "
        "import videntra.benchmarks.tune_workloads; "
        "import videntra.benchmarks.activitynet_stage1; "
        "import videntra.benchmarks.tvr_training; "
        "import videntra.benchmarks.vprg_ranking; "
        "import videntra.benchmarks.videoprism_recipe; "
        "import videntra.ranking.fast_reranker_features; "
        "import videntra.localization.vpg_training_utils; "
        "import videntra.sampling.keyframe_io; "
        "import videntra.indexing.e5_index; "
        "import videntra.runtime.telemetry; "
        "forbidden = [m for m in ('torch', 'modal', 'faiss', 'lightgbm') if m in sys.modules]; "
        "assert not forbidden, f'unexpected heavy imports: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_cluster_b_c_d_e_shared_helpers(tmp_path: Path) -> None:
    from videntra.benchmarks.activitynet_stage1 import (
        DEFAULT_UPGRADE_SEED,
        load_locked_stage1_hparams,
        split_train_clean_internal,
    )
    from videntra.benchmarks.tvr_training import compute_accum_window_len
    from videntra.benchmarks.videoprism_recipe import (
        SHARD_FILENAMES,
        assert_no_gt_leakage,
        select_bin_center_frames,
    )
    from videntra.benchmarks.vprg_ranking import (
        l2_normalize_rows,
        rank_single_query,
        row_zscore,
    )
    from videntra.evaluation.chain_diagnostics import (
        assert_permitted_split_path,
        summarize_latency_ms,
        zscore_array,
    )
    from videntra.evaluation.split_lock import assign_source_disjoint_splits
    from videntra.indexing.e5_index import E5_EMBEDDING_DIM
    from videntra.ranking.fast_reranker_features import BACKBONES, verify_zero_overlap
    from videntra.retrieval.clip_branch import apply_clip_reserve
    from videntra.sampling.keyframe_io import is_valid_jpeg
    from videntra.storage.media_keys import normalize_media_key, summarize_pilot_costs

    # Cluster B
    sel_dir = tmp_path / "tune"
    sel_dir.mkdir()
    (sel_dir / "tune_selected_config.json").write_text(json.dumps({"hparams": {"dense_topk": 5}}), encoding="utf-8")
    assert load_locked_stage1_hparams(tmp_path) == {"dense_topk": 5}
    fake_manifest = {
        "activitynet": {
            "records": [
                {"query_id": f"q{i}", "video_id": f"v{i}", "source_group_id": f"g{i}", "task_kind": "captions"}
                for i in range(6)
            ]
        }
    }
    tr_sub, va_sub = split_train_clean_internal(fake_manifest, val_count=2, seed=DEFAULT_UPGRADE_SEED)
    assert len(va_sub["activitynet"]["records"]) == 2
    assert len(tr_sub["activitynet"]["records"]) == 4
    assert BACKBONES == ("pe_bigg", "pe_l", "sig400")
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    for sp, grp in (("train_clean", "tc"), ("tune", "tn"), ("valid_confirm", "vc"), ("test", "te"), ("fresh_test", "ft")):
        (splits_dir / f"{sp}_manifest.json").write_text(
            json.dumps({"activitynet": {"source_groups": [grp]}}), encoding="utf-8"
        )
    verify_zero_overlap(tmp_path)

    # Cluster C
    assert compute_accum_window_len(0, 5, 4) == 4
    assert compute_accum_window_len(4, 5, 4) == 1

    # Cluster D
    assert np.allclose(np.linalg.norm(l2_normalize_rows(np.array([[3.0, 4.0]], dtype=np.float32)), axis=-1), [1.0])
    assert np.isclose(np.mean(row_zscore(np.array([1.0, 2.0, 3.0], dtype=np.float32))), 0.0, atol=1e-6)
    assert rank_single_query(np.array([0.2, 0.9, 0.9]), ["a", "b", "c"]) == ["b", "c", "a"]
    assert_permitted_split_path(tmp_path / "tune_data.json")
    with pytest.raises(ValueError):
        assert_permitted_split_path(tmp_path / "fresh_test.json")
    assert summarize_latency_ms([10.0, 20.0, 30.0], warmup=1)["median_ms"] == 25.0
    assert np.all(zscore_array([5.0, 5.0]) == 0.0)

    # Cluster E
    assert not is_valid_jpeg(tmp_path / "nope.jpg")
    assert E5_EMBEDDING_DIM == 384
    assert len(SHARD_FILENAMES) == 4
    assert_no_gt_leakage([{"query_id": "q1", "text": "hello"}])
    with pytest.raises(ValueError):
        assert_no_gt_leakage([{"query_id": "q1", "target_videos": ["v1"]}])
    recipe = select_bin_center_frames([(0, 0.5), (1, 1.5), (2, 2.5), (3, 3.5)], 0.0, 4.0, num_frames=2)
    assert recipe["status"] == "ok" and len(recipe["selected_ordinals"]) == 2
    assert normalize_media_key("v_abc123.mp4") == "abc123"
    assert summarize_pilot_costs([{"elapsed_sec": 10.0}], usd_per_gpu_sec=0.1, videos_processed=2)["total_usd"] == 1.0
    cr = apply_clip_reserve(["v1", "v2", "v3"], ["v9", "v1"], k=3)
    assert cr["added_video"] == "v9" and cr["pool_video_ids"] == ["v1", "v2", "v9"]
    split_res = assign_source_disjoint_splits(
        [
            {"video_id": f"v{i}", "source_group_id": f"g{i}", "public_pool": "train" if i < 4 else "validation", "domain": "activitynet"}
            for i in range(6)
        ]
    )
    assert split_res["overlap_verified"] is True


def test_cluster_a_telemetry_and_cuda_helpers() -> None:
    from videntra.runtime.telemetry import (
        collect_hardware_info,
        free_cuda,
        get_git_provenance,
        sync_cuda,
    )

    hw = collect_hardware_info()
    for key in ("os", "python", "torch", "cpu", "ram_total_gib", "gpu", "vram_total_mib"):
        assert key in hw
    prov = get_git_provenance(Path(__file__).resolve().parents[2])
    assert isinstance(prov.get("git_commit"), str) and len(prov["git_commit"]) >= 7
    assert isinstance(prov.get("git_dirty"), bool)
    sync_cuda()
    free_cuda()


def test_cluster_a_tune_and_validation_workloads(tmp_path: Path) -> None:
    from videntra.benchmarks.tune_workloads import (
        load_tune200_workload,
        load_tune_queries,
        load_validation_queries,
    )

    manifest = tmp_path / "tune_manifest.json"
    ids_file = tmp_path / "ids.json"
    manifest.write_text(
        json.dumps(
            {
                "activitynet": {
                    "records": [
                        {"query_id": "q1", "task_kind": "captions", "video_id": "v1", "query_text": "first"},
                        {"query_id": "q2", "task_kind": "captions", "video_id": "v2", "query_text": "second"},
                        {"query_id": "q3", "task_kind": "other", "video_id": "v3", "query_text": "ignored"},
                    ]
                },
                "youcook2": {
                    "records": [
                        {"query_id": "y1", "video_id": "yv1", "positive_text": "chop onions", "source_group_id": "sg1"},
                        {"query_id": "y2", "video_id": "yv1", "positive_text": "dup vid", "source_group_id": "sg1"},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    ids_file.write_text(json.dumps({"preds": {"q1": {}, "q2": {}}}), encoding="utf-8")

    qs, texts = load_tune200_workload(manifest, ids_file, expected_count=2)
    assert [q["query_id"] for q in qs] == ["q1", "q2"]
    assert texts == {"q1": "first", "q2": "second"}

    with pytest.raises(FileNotFoundError):
        load_tune200_workload(tmp_path / "missing.json", ids_file, expected_count=2)

    with pytest.raises(ValueError):
        load_tune200_workload(manifest, ids_file, expected_count=200)

    an, yc2 = load_tune_queries(manifest, indexed_vids={"v1", "yv1"})
    assert [q["query_id"] for q in an] == ["q1"]
    assert [q["query_id"] for q in yc2] == ["y1"]

    val_dir = tmp_path / "validation"
    (val_dir / "qvhighlights").mkdir(parents=True)
    (val_dir / "qvhighlights" / "highlight_val_release.jsonl").write_text(
        json.dumps({"qid": 7, "vid": "qv1", "query": "dog jumps", "relevant_windows": [[0, 4]]}) + "\n",
        encoding="utf-8",
    )
    (val_dir / "msrvtt").mkdir(parents=True)
    (val_dir / "msrvtt" / "test_videodatainfo.json").write_text(
        json.dumps({"sentences": [{"video_id": "video1", "sen_id": 11, "caption": "a cat"}]}),
        encoding="utf-8",
    )
    vq = load_validation_queries(val_dir, {"qv1", "video1"}, max_msrvtt=10, pilot_file=tmp_path / "no_pilot.json")
    assert {q["query_id"] for q in vq} == {"qvh_7", "msr_11"}


def test_cluster_a_load_uncertainty_calibrator_and_reloc_metrics(tmp_path: Path) -> None:
    from videntra.evaluation.relocalization_metrics import (
        compare_metrics_vs_base,
        score_and_decompose_predictions,
    )
    from videntra.localization.selective_relocalization import load_uncertainty_calibrator

    with pytest.raises(FileNotFoundError):
        load_uncertainty_calibrator(tmp_path / "missing_dir", default_on_missing=False)

    assert load_uncertainty_calibrator(tmp_path / "missing_dir", default_on_missing=True) == {
        "platt_a": 1.0,
        "platt_b": 0.0,
    }

    mdl_dir = tmp_path / "mdl"
    mdl_dir.mkdir()
    (mdl_dir / "training_summary.json").write_text(
        json.dumps({"uncertainty": {"platt_a": 1.5, "platt_b": -0.2, "score_space": "logit"}}),
        encoding="utf-8",
    )
    cal = load_uncertainty_calibrator(mdl_dir)
    assert cal == {"platt_a": 1.5, "platt_b": -0.2, "score_space": "logit"}

    queries = [
        {
            "query_id": "q1",
            "video_id": "v1",
            "source_group_id": "g1",
            "events": [
                {"clause_id": "e0", "start_sec": 0.0, "end_sec": 5.0},
            ],
        }
    ]
    preds = {
        "q1": {
            "top_k_results": [
                {
                    "video_id": "v1",
                    "score": 0.9,
                    "event_spans": [{"clause_id": "e0", "start_sec": 0.0, "end_sec": 5.0, "status": "supported"}],
                }
            ]
        }
    }
    ev = score_and_decompose_predictions(
        preds,
        queries,
        {"v1"},
        {"q1": {"ms": 12.5}},
        {"allocated": 100.0, "reserved": 120.0},
        256.0,
        {"cfg": "base"},
    )
    assert ev["metrics"]["full_chain_hit_at_1"] == 1.0
    assert ev["failure_decomposition"]["correct_events_top1_correct"] == 1
    assert ev["latency_ms"]["p50"] == 12.5
    comp = compare_metrics_vs_base({"base": ev, "cand": ev}, "base", queries, seed=42, n_resamples=50)
    assert comp["cand"]["delta_fc1"] == 0.0
    assert comp["cand"]["duplicate_predictions_of"] == "base"
