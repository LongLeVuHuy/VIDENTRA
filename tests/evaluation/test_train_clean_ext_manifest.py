from __future__ import annotations

import json
from pathlib import Path

from scripts import modal_videntra_worker as worker
from scripts.extract_train_clean_ext_local import build_train_clean_ext_manifest


def test_cached_weight_sha256_matches_raw_and_uses_cache(tmp_path: Path, monkeypatch) -> None:
    p = tmp_path / "weights.safetensors"
    p.write_bytes(b"videntra-test-weights-payload")

    calls = 0
    orig_sha = worker.sha256_file

    def _counting_sha(path: Path) -> str:
        nonlocal calls
        calls += 1
        return orig_sha(path)

    monkeypatch.setattr(worker, "sha256_file", _counting_sha)
    worker._WEIGHT_SHA256_CACHE.clear()

    expected = orig_sha(p)
    d1 = worker._cached_weight_sha256(p)
    d2 = worker._cached_weight_sha256(p)
    assert d1 == d2 == expected
    assert calls == 1
    p.write_bytes(b"videntra-modified-payload-bytes!")
    d3 = worker._cached_weight_sha256(p)
    assert d3 != d1
    assert calls == 2


def test_build_train_clean_ext_manifest_excludes_all_splits_and_prioritizes_k4(tmp_path: Path) -> None:
    work_root = tmp_path / "work"
    splits_dir = work_root / "splits"
    ann_dir = work_root / "annotations" / "anet_captions_hf" / "raw_data"
    datasets_root = tmp_path / "datasets"
    media_dir = datasets_root / "activitynet" / "media"
    splits_dir.mkdir(parents=True)
    ann_dir.mkdir(parents=True)
    media_dir.mkdir(parents=True)

    # Create fake mp4 files for 6 candidate videos
    vids = ["v_tune", "v_vc", "v_test", "v_fresh", "v_tc", "v_dup_sha", "v_k3", "v_k4"]
    for v in vids:
        (media_dir / f"{v[2:]}.mp4").write_bytes(b"mp4-" + v.encode("utf-8"))

    # Media catalog where v_dup_sha shares file_sha256 with v_tune
    catalog_items = [
        {"domain": "activitynet", "ok": True, "video_id": "tune", "rel_path": "activitynet/media/tune.mp4", "duration_sec": 30.0, "file_sha256": "sha_tune"},
        {"domain": "activitynet", "ok": True, "video_id": "vc", "rel_path": "activitynet/media/vc.mp4", "duration_sec": 30.0, "file_sha256": "sha_vc"},
        {"domain": "activitynet", "ok": True, "video_id": "test", "rel_path": "activitynet/media/test.mp4", "duration_sec": 30.0, "file_sha256": "sha_test"},
        {"domain": "activitynet", "ok": True, "video_id": "fresh", "rel_path": "activitynet/media/fresh.mp4", "duration_sec": 30.0, "file_sha256": "sha_fresh"},
        {"domain": "activitynet", "ok": True, "video_id": "tc", "rel_path": "activitynet/media/tc.mp4", "duration_sec": 30.0, "file_sha256": "sha_tc"},
        {"domain": "activitynet", "ok": True, "video_id": "dup_sha", "rel_path": "activitynet/media/dup_sha.mp4", "duration_sec": 30.0, "file_sha256": "sha_tune"},
        {"domain": "activitynet", "ok": True, "video_id": "k3", "rel_path": "activitynet/media/k3.mp4", "duration_sec": 30.0, "file_sha256": "sha_k3"},
        {"domain": "activitynet", "ok": True, "video_id": "k4", "rel_path": "activitynet/media/k4.mp4", "duration_sec": 40.0, "file_sha256": "sha_k4"},
    ]
    (work_root / "media_catalog.json").write_text(json.dumps({"items": catalog_items}), encoding="utf-8")

    for sp, sg in [
        ("tune", "tune"),
        ("valid_confirm", "vc"),
        ("test", "test"),
        ("fresh_test", "fresh"),
        ("train_clean", "tc"),
    ]:
        (splits_dir / f"{sp}_manifest.json").write_text(
            json.dumps({
                "split": sp,
                "activitynet": {"source_groups": [sg], "gallery_video_ids": [sg], "records": [{"video_id": sg}]},
                "youcook2": {"source_groups": [], "gallery_video_ids": [], "records": []},
            }),
            encoding="utf-8",
        )

    def _mk_entry(k: int) -> dict[str, object]:
        return {
            "sentences": [f"Event {i} happens." for i in range(k)],
            "timestamps": [[float(i * 5), float(i * 5 + 4)] for i in range(k)],
        }

    train_ann = {f"v_{v}": _mk_entry(3) for v in ["tune", "vc", "test", "fresh", "tc", "dup_sha"]}
    train_ann["v_k3"] = _mk_entry(3)
    train_ann["v_k4"] = _mk_entry(4)
    (ann_dir / "train.json").write_text(json.dumps(train_ann), encoding="utf-8")

    summary = build_train_clean_ext_manifest(work_root=work_root, datasets_root=datasets_root)
    assert summary["videos"] == 2
    assert summary["k_ge_4_videos"] == 1
    assert all(v == 0 for v in summary["pairwise_overlaps"].values())

    ext_m = json.loads((splits_dir / "train_clean_ext_manifest.json").read_text(encoding="utf-8"))
    recs = ext_m["activitynet"]["records"]
    # K>=4 must come first
    assert [r["video_id"] for r in recs] == ["k4", "k3"]


def test_resolve_video_media_path_handles_local_and_modal_layouts(tmp_path: Path) -> None:
    # Local layout: <root>/activitynet/media/<vid>.mp4
    local_root = tmp_path / "local_datasets"
    local_vid = local_root / "activitynet" / "media" / "abc123.mp4"
    local_vid.parent.mkdir(parents=True)
    local_vid.write_bytes(b"ok")
    assert worker._resolve_video_media_path(local_root, "activitynet/media/abc123.mp4") == local_vid

    # Modal Volume layout: <root>/activitynet/<vid>.mkv (without intermediate media/)
    vol_root = tmp_path / "vol_raw"
    vol_vid = vol_root / "activitynet" / "LyJxXonLzT4.mkv"
    vol_vid.parent.mkdir(parents=True)
    vol_vid.write_bytes(b"ok")
    assert worker._resolve_video_media_path(vol_root, "activitynet/media/LyJxXonLzT4.mkv") == vol_vid
