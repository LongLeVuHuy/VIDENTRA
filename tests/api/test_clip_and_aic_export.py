"""TDD tests for H.264 clip streaming (/v1/media/{id}/clip), Top-100 SearchRequest, and deduplicated AIC KIS export."""
from __future__ import annotations

import io
from pathlib import Path

import av
from fastapi.testclient import TestClient
import numpy as np

from videntra.api.app import create_app


def _make_mpeg4_sample_video(path: Path, *, duration_sec: float = 10.0, fps: int = 10) -> None:
    """Create a synthetic 10s MPEG-4 Part 2 (.mp4) video that browsers cannot decode natively."""
    path.parent.mkdir(parents=True, exist_ok=True)
    total_frames = int(round(duration_sec * fps))
    with av.open(str(path), mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 96
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(total_frames):
            img = np.full((64, 96, 3), fill_value=(i * 2) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = i
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)


class _StubResolver:
    def __init__(self, path_by_id: dict[str, Path]) -> None:
        self.path_by_id = path_by_id

    def resolve(self, video_id: str, *, for_inference: bool = True) -> Path:
        if video_id not in self.path_by_id:
            raise KeyError(video_id)
        return self.path_by_id[video_id]


def test_clip_endpoint_transcodes_mpeg4_to_playable_h264_exact_segment(tmp_path: Path) -> None:
    vid = "sample_mpeg4_vid"
    vid_path = tmp_path / f"{vid}.mp4"
    _make_mpeg4_sample_video(vid_path, duration_sec=10.0, fps=10)

    app = create_app(resolver=_StubResolver({vid: vid_path}), snapshot_id="clip_test")
    client = TestClient(app)

    resp = client.get(f"/v1/media/{vid}/clip?start=2.0&end=5.0")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "video/mp4"
    assert float(resp.headers["x-clip-start-sec"]) == 2.0
    assert float(resp.headers["x-clip-end-sec"]) == 5.0

    # Decode output with PyAV and confirm H.264 codec and ~3s duration (not 10s full video)
    with av.open(io.BytesIO(resp.content), format="mp4") as out_c:
        vs = out_c.streams.video[0]
        assert vs.codec_context.name == "h264"
        assert vs.codec_context.pix_fmt == "yuv420p"
        dur_s = float(out_c.duration / av.time_base) if out_c.duration else 0.0
        assert 2.5 <= dur_s <= 3.6

    # Confirm HTTP 206 Partial Content works for scrubbing
    rng_resp = client.get(f"/v1/media/{vid}/clip?start=2.0&end=5.0", headers={"Range": "bytes=0-1023"})
    assert rng_resp.status_code == 206
    assert rng_resp.headers["content-range"].startswith("bytes 0-1023/")
    assert len(rng_resp.content) == 1024


def test_search_request_allows_top_100_and_aic_kis_export_deduplicates_top_100() -> None:
    from videntra.api.search import SearchRequest

    req = SearchRequest(query="a man plays guitar", top_k=100)
    assert req.top_k == 100

    app = create_app(snapshot_id="aic_exp_test")
    client = TestClient(app)

    # 105 videos + duplicate video_ids in middle -> must emit 100 unique rows (1 per video, highest rank kept)
    rows = []
    for i in range(105):
        rows.append({
            "video_id": f"vid_{i:03d}",
            "representative_original_frame_index": 100 + i,
            "ranking_score": 1.0 - 0.005 * i,
        })
        if i in (2, 10):
            # Duplicate of vid_002 / vid_010 with worse rank & different frame -> must be dropped
            rows.append({
                "video_id": f"vid_{i:03d}",
                "representative_original_frame_index": 999,
                "ranking_score": 0.1,
            })

    resp = client.post("/v1/exports", json={"results": rows, "format": "aic_kis"})
    assert resp.status_code == 200
    lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
    assert len(lines) == 100
    assert lines[0] == "vid_000,100"
    assert lines[2] == "vid_002,102"  # keeps first/highest-rank representative frame
    vids = [ln.split(",")[0] for ln in lines]
    assert len(vids) == len(set(vids)) == 100
