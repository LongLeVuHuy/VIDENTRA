"""TDD RED->GREEN tests for Track 1 PE-Core-L-14-336 shard-resumable feature extractor."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest


def _make_synthetic_mp4(path: Path, *, num_frames: int = 12, fps: int = 4) -> None:
    import av  # type: ignore

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.codec_context.width = 64
        stream.codec_context.height = 64
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(num_frames):
            arr = np.full((64, 64, 3), fill_value=(i * 17) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _dummy_pel_encoder(
    *,
    all_images: list[Any],
    texts: list[str],
    device: str,
    cache_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    _ = (device, cache_root)
    rng = np.random.default_rng(len(all_images) + len(texts) + 7)
    f = rng.normal(size=(len(all_images), 1024)).astype(np.float32)
    f /= np.maximum(1e-8, np.linalg.norm(f, axis=-1, keepdims=True))
    t = rng.normal(size=(len(texts), 1024)).astype(np.float32)
    t /= np.maximum(1e-8, np.linalg.norm(t, axis=-1, keepdims=True))
    return f.astype(np.float16), t.astype(np.float32), 0.01


def test_extractor_rejects_forbidden_test_feature_paths(tmp_path: Path) -> None:
    from scripts.extract_vprg_pel_features import extract_vprg_pel_shards

    bad_out = Path("work/activitynet_videocomp_20261124/features/test/should_fail")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"queries": [], "gallery_items": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden"):
        extract_vprg_pel_shards(
            manifest_path=manifest,
            media_root=tmp_path,
            out_dir=bad_out,
            encode_fn=_dummy_pel_encoder,
        )


def test_extractor_pts_ledger_valid_mask_and_eval_vprg_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.eval_vprg_benchmark as evb
    from scripts.extract_vprg_pel_features import extract_vprg_pel_shards

    media_root = tmp_path / "media"
    # v0: short 12-frame video -> when sampled at 48f, produces duplicate consecutive slots + valid_frame_mask
    # v1, v2: 60-frame videos -> 48 strictly increasing decoded frames
    _make_synthetic_mp4(media_root / "v_v0.mp4", num_frames=12, fps=4)
    _make_synthetic_mp4(media_root / "v_v1.mp4", num_frames=60, fps=6)
    _make_synthetic_mp4(media_root / "v_v2.mp4", num_frames=60, fps=6)

    manifest = {
        "queries": [
            {"video_id": "v0", "sentences": ["person walks", "person stops"], "timestamps": [[0.2, 1.4], [1.5, 2.8]]},
            {"video_id": "v1", "sentences": ["dog jumps", "dog sits"], "timestamps": [[0.5, 4.0], [4.5, 9.0]]},
            {"video_id": "v2", "sentences": ["car turns", "car parks"], "timestamps": [[1.0, 5.0], [5.5, 9.5]]},
        ],
        "gallery_items": [
            {"video_id": "v0", "feature_item_id": "full::v0", "rel_path": "v_v0.mp4"},
            {"video_id": "v1", "feature_item_id": "full::v1", "rel_path": "v_v1.mp4"},
            {"video_id": "v2", "feature_item_id": "full::v2", "rel_path": "v_v2.mp4"},
        ],
    }
    manifest_p = tmp_path / "dev_manifest.json"
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")
    out_dir = tmp_path / "pel_shards"

    summary = extract_vprg_pel_shards(
        manifest_path=manifest_p,
        media_root=media_root,
        out_dir=out_dir,
        shard_size=2,
        num_frames=48,
        device="cpu",
        encode_fn=_dummy_pel_encoder,
    )
    assert summary["total_videos"] == 3
    assert summary["shards_total"] == 2
    assert summary["shards_extracted"] == 2
    assert (out_dir / "text_vocab.json").is_file()
    assert (out_dir / "extracted_manifest.json").is_file()
    assert [p for p in out_dir.iterdir() if ".tmp" in p.name] == []

    # Check shard 0 has valid_frame_mask distinguishing unique decoded frames (12 for v0, 48 for v1)
    with np.load(out_dir / "pel_s000.npz", allow_pickle=False) as z0:
        assert "pe_l_frames" in z0.files and "pe_l_texts" in z0.files
        assert "pe_bigg_frames" not in z0.files and "sig400_frames" not in z0.files
        assert "video_valid_frame_mask" in z0.files
        mask_v0 = z0["video_valid_frame_mask"][0]
        mask_v1 = z0["video_valid_frame_mask"][1]
        assert int(np.sum(mask_v0)) == 12
        assert int(np.sum(mask_v1)) == 48
        pts_v0 = z0["video_frame_pts_sec"][0, mask_v0]
        assert np.all(np.diff(pts_v0) > 0)

    # Verify schema parity directly with eval_vprg_benchmark single-backbone loader & zeroshot_pel!
    ext_manifest = json.loads((out_dir / "extracted_manifest.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(evb, "REPO_ROOT", tmp_path)
    # Rebase shard paths relative to REPO_ROOT=tmp_path
    for g in ext_manifest["gallery_items"]:
        g["npz_shard"] = str(Path(g["npz_shard"]).relative_to(tmp_path).as_posix())
    g_feats, t_embs = evb.load_gallery_features_and_texts(ext_manifest, out_dir, ("pe_l",))
    assert set(g_feats.keys()) == {"v0", "v1", "v2"}
    assert len(t_embs["pe_l"]) == 6
    res = evb.run_single_config(
        "zeroshot_pel",
        ext_manifest,
        g_feats,
        t_embs,
        tmp_path / "eval_out",
        device="cpu",
        top_k=3,
    )
    assert "vprg" in res


def test_extractor_shard_resume_atomic_and_corrupt_recovery(tmp_path: Path) -> None:
    from scripts.extract_vprg_pel_features import extract_vprg_pel_shards

    media_root = tmp_path / "media"
    _make_synthetic_mp4(media_root / "v_a.mp4", num_frames=20, fps=5)
    _make_synthetic_mp4(media_root / "v_b.mp4", num_frames=20, fps=5)

    manifest_p = tmp_path / "m.json"
    manifest_p.write_text(
        json.dumps({
            "queries": [
                {"video_id": "a", "sentences": ["s a"], "timestamps": [[0.2, 2.0]]},
                {"video_id": "b", "sentences": ["s b"], "timestamps": [[0.2, 2.0]]},
            ],
            "gallery_items": [
                {"video_id": "a", "feature_item_id": "full::a", "rel_path": "v_a.mp4"},
                {"video_id": "b", "feature_item_id": "full::b", "rel_path": "v_b.mp4"},
            ],
        }),
        encoding="utf-8",
    )
    out_dir = tmp_path / "resume_shards"
    calls = {"n": 0}

    def _counting_enc(**kw: Any) -> tuple[np.ndarray, np.ndarray, float]:
        calls["n"] += 1
        return _dummy_pel_encoder(**kw)

    s1 = extract_vprg_pel_shards(
        manifest_path=manifest_p,
        media_root=media_root,
        out_dir=out_dir,
        shard_size=1,
        num_frames=16,
        device="cpu",
        encode_fn=_counting_enc,
    )
    assert s1["shards_extracted"] == 2
    assert calls["n"] == 2

    # Second run must resume & skip both validated shards (0 encoder calls)
    s2 = extract_vprg_pel_shards(
        manifest_path=manifest_p,
        media_root=media_root,
        out_dir=out_dir,
        shard_size=1,
        num_frames=16,
        device="cpu",
        encode_fn=_counting_enc,
    )
    assert s2["shards_reused"] == 2
    assert s2["shards_extracted"] == 0
    assert calls["n"] == 2

    # Corrupt shard 1 -> resume must detect SHA mismatch and re-extract ONLY shard 1!
    (out_dir / "pel_s001.npz").write_bytes(b"corrupted")
    s3 = extract_vprg_pel_shards(
        manifest_path=manifest_p,
        media_root=media_root,
        out_dir=out_dir,
        shard_size=1,
        num_frames=16,
        device="cpu",
        encode_fn=_counting_enc,
    )
    assert s3["shards_reused"] == 1
    assert s3["shards_extracted"] == 1
    assert calls["n"] == 3


def test_extractor_keeps_encoder_resident_across_shards_and_writes_uncompressed_npz(tmp_path: Path) -> None:
    import zipfile
    from scripts.extract_vprg_pel_features import extract_vprg_pel_shards

    media_root = tmp_path / "media"
    for name in ("a", "b", "c"):
        _make_synthetic_mp4(media_root / f"v_{name}.mp4", num_frames=16, fps=4)

    manifest_p = tmp_path / "m.json"
    manifest_p.write_text(
        json.dumps({
            "queries": [
                {"video_id": name, "sentences": [f"sentence {name}"], "timestamps": [[0.2, 2.0]]}
                for name in ("a", "b", "c")
            ],
            "gallery_items": [
                {"video_id": name, "feature_item_id": f"full::{name}", "rel_path": f"v_{name}.mp4"}
                for name in ("a", "b", "c")
            ],
        }),
        encoding="utf-8",
    )

    events = {"loads": 0, "encodes": 0, "closes": 0}

    class _FakeResidentEncoder:
        def __init__(self, **kw: Any) -> None:
            _ = kw
            self._loaded = False

        def encode(self, *, all_images: list[Any], texts: list[str]) -> tuple[np.ndarray, np.ndarray, float]:
            if not self._loaded:
                events["loads"] += 1
                self._loaded = True
            events["encodes"] += 1
            return _dummy_pel_encoder(all_images=all_images, texts=texts, device="cpu")

        def close(self) -> None:
            events["closes"] += 1

    out_dir = tmp_path / "resident_shards"
    summary = extract_vprg_pel_shards(
        manifest_path=manifest_p,
        media_root=media_root,
        out_dir=out_dir,
        shard_size=1,
        num_frames=16,
        device="cpu",
        encoder_factory=_FakeResidentEncoder,
        prefetch_next_shard=True,
    )
    assert summary["shards_extracted"] == 3
    # Model loaded ONCE across 3 shards (not 3x!), encoded 3 shards, and closed cleanly
    assert events["loads"] == 1
    assert events["encodes"] == 3
    assert events["closes"] == 1

    # Verify uncompressed npz (ZIP_STORED) for fast shard I/O
    with zipfile.ZipFile(out_dir / "pel_s000.npz", "r") as zf:
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())

    # Second run resumes all 3 shards -> 0 loads, 0 encodes!
    summary2 = extract_vprg_pel_shards(
        manifest_path=manifest_p,
        media_root=media_root,
        out_dir=out_dir,
        shard_size=1,
        num_frames=16,
        device="cpu",
        encoder_factory=_FakeResidentEncoder,
        prefetch_next_shard=True,
    )
    assert summary2["shards_reused"] == 3
    assert events["loads"] == 1
    assert events["encodes"] == 3


def test_extractor_one_shard_ahead_decode_matches_sync_parity(tmp_path: Path) -> None:
    from scripts.extract_vprg_pel_features import extract_vprg_pel_shards

    media_root = tmp_path / "media"
    for name in ("x", "y", "z"):
        _make_synthetic_mp4(media_root / f"v_{name}.mp4", num_frames=14, fps=4)

    manifest_p = tmp_path / "m.json"
    manifest_p.write_text(
        json.dumps({
            "queries": [
                {"video_id": name, "sentences": [f"desc {name}"], "timestamps": [[0.2, 2.0]]}
                for name in ("x", "y", "z")
            ],
            "gallery_items": [
                {"video_id": name, "feature_item_id": f"full::{name}", "rel_path": f"v_{name}.mp4"}
                for name in ("x", "y", "z")
            ],
        }),
        encoding="utf-8",
    )

    out_sync = tmp_path / "out_sync"
    out_async = tmp_path / "out_async"
    extract_vprg_pel_shards(
        manifest_path=manifest_p,
        media_root=media_root,
        out_dir=out_sync,
        shard_size=1,
        num_frames=16,
        device="cpu",
        encode_fn=_dummy_pel_encoder,
        prefetch_next_shard=False,
    )
    extract_vprg_pel_shards(
        manifest_path=manifest_p,
        media_root=media_root,
        out_dir=out_async,
        shard_size=1,
        num_frames=16,
        device="cpu",
        encode_fn=_dummy_pel_encoder,
        prefetch_next_shard=True,
    )
    for idx in range(3):
        with np.load(out_sync / f"pel_s{idx:03d}.npz", allow_pickle=False) as zs, np.load(
            out_async / f"pel_s{idx:03d}.npz", allow_pickle=False
        ) as za:
            assert np.array_equal(zs["video_frame_ordinals"], za["video_frame_ordinals"])
            assert np.allclose(zs["video_frame_pts_sec"], za["video_frame_pts_sec"], equal_nan=True)
            assert np.array_equal(zs["video_valid_frame_mask"], za["video_valid_frame_mask"])
            assert np.allclose(zs["pe_l_frames"], za["pe_l_frames"])
