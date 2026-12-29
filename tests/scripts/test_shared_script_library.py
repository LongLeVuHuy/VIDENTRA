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
        "import videntra.evaluation.moment_selection; "
        "forbidden = [m for m in ('torch', 'modal', 'faiss') if m in sys.modules]; "
        "assert not forbidden, f'unexpected heavy imports: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout
