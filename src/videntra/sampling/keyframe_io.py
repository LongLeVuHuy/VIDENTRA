"""Shared JPEG validation, atomic write, and PyAV presentation-order keyframe IO."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def is_valid_jpeg(path: Path | str) -> bool:
    """Return True if path exists, is non-empty, and has valid JPEG SOI/EOI markers."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        size = p.stat().st_size
        if size <= 32:
            return False
        with p.open("rb") as fh:
            head = fh.read(2)
            fh.seek(-2, os.SEEK_END)
            tail = fh.read(2)
        return head == b"\xff\xd8" and tail == b"\xff\xd9"
    except OSError:
        return False


def write_jpeg_atomic(rgb_pixels: Any, out_path: Path | str, quality: int = 90) -> None:
    """Save RGB ndarray to JPEG via same-directory temporary file and atomic replace."""
    from PIL import Image

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_p.with_name(f".{out_p.stem}.{os.getpid()}.tmp.jpg")
    try:
        Image.fromarray(rgb_pixels).save(tmp_path, format="JPEG", quality=int(quality))
        os.replace(tmp_path, out_p)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def extract_video_keyframes(
    video_id: str,
    video_path: str | Path,
    target_frames: dict[int, str],
    *,
    jpeg_quality: int = 90,
) -> int:
    """Extract specified presentation-order frame indices with PyAV and save JPEGs atomically."""
    import av

    needed = {
        int(f_idx): Path(path)
        for f_idx, path in target_frames.items()
        if not is_valid_jpeg(Path(path))
    }
    if not needed:
        return 0

    max_target_idx = max(needed.keys())
    saved_count = 0
    container = None
    try:
        container = av.open(str(video_path))
        if not container.streams.video:
            return 0
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"

        for f_idx, frame in enumerate(container.decode(stream)):
            if f_idx in needed:
                rgb = frame.to_ndarray(format="rgb24")
                write_jpeg_atomic(rgb, needed[f_idx], quality=jpeg_quality)
                saved_count += 1
                if saved_count >= len(needed):
                    break
            if f_idx >= max_target_idx:
                break
    except Exception:
        return saved_count
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
    return saved_count
