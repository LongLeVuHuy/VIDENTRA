"""Media playback and streaming endpoints with HTTP 206 Partial Content & H.264 clip cutting."""
from collections import OrderedDict
from fractions import Fraction
import mimetypes
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Generator

import av
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import Response, StreamingResponse
import pyarrow.parquet as pq


router = APIRouter(prefix="/v1", tags=["media"])

DEFAULT_CHUNK_SIZE = 512 * 1024  # 512 KB chunks for smooth browser video scrubbing
_CLIP_CACHE_MAX = 32
_CLIP_CACHE: OrderedDict[tuple[str, float, float, int], tuple[bytes, float, float]] = OrderedDict()
_CLIP_CACHE_LOCK = threading.Lock()


def render_h264_clip_bytes(
    media_path: Path,
    start_sec: float,
    end_sec: float | None = None,
    *,
    max_width: int = 720,
    crf: int = 26,
) -> tuple[bytes, float, float]:
    """Transcode only [start_sec, end_sec] to browser-safe H.264 yuv420p MP4 (+faststart) with LRU cache."""
    st_req = max(0.0, float(start_sec))
    et_req = float(end_sec) if (end_sec is not None and float(end_sec) > st_req) else (st_req + 8.0)
    et_req = max(st_req + 0.5, et_req)
    cache_key = (str(media_path), round(st_req, 1), round(et_req, 1), int(max_width))

    with _CLIP_CACHE_LOCK:
        cached = _CLIP_CACHE.get(cache_key)
        if cached is not None:
            _CLIP_CACHE.move_to_end(cache_key)
            return cached

    def _encode_pass(*, try_seek: bool) -> tuple[bytes, int]:
        fd, tmp_name = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        frames_written = 0
        try:
            in_c = av.open(str(media_path))
            try:
                v_in = in_c.streams.video[0]
                if try_seek and st_req > 1.0:
                    try:
                        in_c.seek(int(max(0.0, st_req - 1.5) * av.time_base))
                    except Exception:
                        pass
                w = int(v_in.codec_context.width or 640)
                h = int(v_in.codec_context.height or 360)
                if w > max_width:
                    h = int(round(h * (float(max_width) / float(w))))
                    w = int(max_width)
                w = max(2, (w // 2) * 2)
                h = max(2, (h // 2) * 2)
                avg_fps = float(v_in.average_rate) if v_in.average_rate else 25.0
                rate = max(1, min(60, int(round(avg_fps))))

                out_c = av.open(tmp_name, mode="w", format="mp4", options={"movflags": "+faststart"})
                try:
                    v_out = out_c.add_stream("libx264", rate=rate)
                    v_out.codec_context.width = w
                    v_out.codec_context.height = h
                    v_out.codec_context.pix_fmt = "yuv420p"
                    v_out.time_base = Fraction(1, 1000)
                    v_out.codec_context.options = {"preset": "ultrafast", "crf": str(crf)}

                    first_t: float | None = None
                    last_pts = -1
                    for frame in in_c.decode(video=0):
                        if frame.time is not None:
                            t = float(frame.time)
                        elif frame.pts is not None:
                            t = float(frame.pts * v_in.time_base)
                        else:
                            t = 0.0
                        if t < st_req - 0.05:
                            continue
                        if t > et_req + 0.05 and frames_written > 0:
                            break
                        if first_t is None:
                            first_t = t
                        pts_ms = max(last_pts + 1, int(round((t - first_t) * 1000.0)))
                        last_pts = pts_ms
                        rf = frame.reformat(width=w, height=h, format="yuv420p")
                        rf.pts = pts_ms
                        rf.time_base = Fraction(1, 1000)
                        for pkt in v_out.encode(rf):
                            out_c.mux(pkt)
                        frames_written += 1
                    for pkt in v_out.encode(None):
                        out_c.mux(pkt)
                finally:
                    out_c.close()
            finally:
                in_c.close()
            return Path(tmp_name).read_bytes(), frames_written
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    raw_bytes, n_frames = _encode_pass(try_seek=True)
    if n_frames == 0:
        raw_bytes, n_frames = _encode_pass(try_seek=False)

    res = (raw_bytes, st_req, et_req)
    if n_frames > 0:
        with _CLIP_CACHE_LOCK:
            _CLIP_CACHE[cache_key] = res
            while len(_CLIP_CACHE) > _CLIP_CACHE_MAX:
                _CLIP_CACHE.popitem(last=False)
    return res


def _serve_bytes_with_range(
    raw_bytes: bytes,
    *,
    mime_type: str,
    base_headers: dict[str, str],
    request: Request,
):
    total_size = len(raw_bytes)
    is_head = request.method.upper() == "HEAD"
    range_header = request.headers.get("Range") or request.headers.get("range")
    if range_header:
        try:
            start, end = _parse_byte_range(range_header, total_size)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                detail="Requested range not satisfiable",
                headers={"Content-Range": f"bytes */{total_size}", "Accept-Ranges": "bytes"},
            )
        chunk = raw_bytes[start: end + 1]
        headers = {
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{total_size}",
            "Content-Length": str(len(chunk)),
        }
        return Response(
            content=b"" if is_head else chunk,
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            headers=headers,
            media_type=mime_type,
        )
    headers = {**base_headers, "Content-Length": str(total_size)}
    return Response(
        content=b"" if is_head else raw_bytes,
        status_code=status.HTTP_200_OK,
        headers=headers,
        media_type=mime_type,
    )

_EXT_MIME_MAP: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
}


def _resolve_mime_type(media_path: Path) -> str:
    """Resolve accurate Content-Type for common video containers."""
    ext = media_path.suffix.lower()
    if ext in _EXT_MIME_MAP:
        return _EXT_MIME_MAP[ext]
    guessed, _ = mimetypes.guess_type(str(media_path))
    return guessed or "application/octet-stream"


def _parse_byte_range(range_header: str, file_size: int) -> tuple[int, int]:
    """Parse HTTP Range header ('bytes=start-end', 'bytes=start-', 'bytes=-suffix')."""
    if file_size <= 0:
        raise ValueError("Cannot satisfy byte range on empty file")

    header = range_header.strip()
    if not header.lower().startswith("bytes="):
        raise ValueError("Invalid Range header unit")

    spec = header[6:].strip()
    if not spec or "," in spec:
        raise ValueError("Unsupported or empty byte range specification")

    parts = spec.split("-")
    if len(parts) != 2:
        raise ValueError("Malformed byte range specification")

    start_str, end_str = parts[0].strip(), parts[1].strip()
    if not start_str and not end_str:
        raise ValueError("Empty byte range bounds")

    if start_str and end_str:
        start = int(start_str)
        end = int(end_str)
        if start < 0 or end < start or start >= file_size:
            raise ValueError("Byte range out of bounds")
        end = min(end, file_size - 1)
    elif start_str:
        start = int(start_str)
        if start < 0 or start >= file_size:
            raise ValueError("Byte range start out of bounds")
        end = file_size - 1
    else:
        suffix_len = int(end_str)
        if suffix_len <= 0:
            raise ValueError("Suffix byte range must be positive")
        start = max(0, file_size - suffix_len)
        end = file_size - 1

    return start, end


def _iter_file_chunk(
    path: Path,
    start: int,
    length: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Generator[bytes, None, None]:
    """Yield file byte chunks within [start, start + length)."""
    with open(path, "rb") as f:
        f.seek(start)
        remaining = length
        while remaining > 0:
            read_size = min(chunk_size, remaining)
            chunk = f.read(read_size)
            if not chunk:
                break
            yield chunk
            remaining -= len(chunk)


@router.api_route("/media/{video_id}/clip", methods=["GET", "HEAD"])
def stream_media_clip(
    video_id: str,
    request: Request,
    start: float = 0.0,
    end: float | None = None,
    pad: float = 0.0,
):
    """Stream only the requested [start - pad, end + pad] clip transcoded to browser-playable H.264 MP4."""
    resolver = getattr(request.app.state, "resolver", None)
    if resolver is None:
        raise HTTPException(status_code=503, detail="Media resolver not configured")
    try:
        media_path = resolver.resolve(video_id, for_inference=True)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Media asset not found: {video_id}")
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    if not media_path.is_file():
        raise HTTPException(status_code=404, detail="Media file missing on storage")

    pad_val = max(0.0, float(pad))
    st_eff = max(0.0, float(start) - pad_val)
    et_eff = (float(end) + pad_val) if end is not None else (st_eff + 8.0 + 2.0 * pad_val)
    raw_bytes, clip_st, clip_et = render_h264_clip_bytes(media_path, st_eff, et_eff)
    base_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=3600",
        "Content-Type": "video/mp4",
        "X-Clip-Start-Sec": f"{clip_st:.3f}",
        "X-Clip-End-Sec": f"{clip_et:.3f}",
    }
    return _serve_bytes_with_range(raw_bytes, mime_type="video/mp4", base_headers=base_headers, request=request)


@router.api_route("/media/{video_id}", methods=["GET", "HEAD"])
def stream_media(video_id: str, request: Request):
    """Serve media with HTTP Range 206 partial content for HTML5 video player."""
    resolver = getattr(request.app.state, "resolver", None)
    if resolver is None:
        raise HTTPException(status_code=503, detail="Media resolver not configured")

    try:
        media_path = resolver.resolve(video_id, for_inference=True)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Media asset not found: {video_id}")
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    if not media_path.is_file():
        raise HTTPException(status_code=404, detail="Media file missing on storage")

    file_size = media_path.stat().st_size
    mime_type = _resolve_mime_type(media_path)
    is_head = request.method.upper() == "HEAD"

    base_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=3600",
        "Content-Type": mime_type,
    }

    range_header = request.headers.get("Range") or request.headers.get("range")
    if range_header:
        try:
            start, end = _parse_byte_range(range_header, file_size)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                detail="Requested range not satisfiable",
                headers={
                    "Content-Range": f"bytes */{file_size}",
                    "Accept-Ranges": "bytes",
                },
            )

        content_length = end - start + 1
        headers = {
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(content_length),
        }
        if is_head:
            return Response(
                status_code=status.HTTP_206_PARTIAL_CONTENT,
                headers=headers,
                media_type=mime_type,
            )
        return StreamingResponse(
            _iter_file_chunk(media_path, start, content_length),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            headers=headers,
            media_type=mime_type,
        )

    headers = {
        **base_headers,
        "Content-Length": str(file_size),
    }
    if is_head:
        return Response(
            status_code=status.HTTP_200_OK,
            headers=headers,
            media_type=mime_type,
        )
    return StreamingResponse(
        _iter_file_chunk(media_path, 0, file_size),
        status_code=status.HTTP_200_OK,
        headers=headers,
        media_type=mime_type,
    )


@router.get("/media/{video_id}/timeline")
def get_media_timeline(video_id: str, request: Request, around_us: int | None = None, window_us: int = 2_000_000):
    """Get neighboring timeline records around a specific timestamp."""
    ingest_dir = getattr(request.app.state, "ingest_dir", None)
    if not ingest_dir:
        raise HTTPException(status_code=503, detail="Ingest directory not configured")

    safe_vid = re.sub(r'[<>:"/\\|?*]', '_', video_id)
    candidates = list(Path(ingest_dir).glob(f"timeline/{safe_vid}/*/frames.parquet"))
    if not candidates:
        raise HTTPException(status_code=404, detail=f"No timeline ledger for {video_id}")

    ledger_path = candidates[0]
    table = pq.read_table(str(ledger_path))

    ords = table.column("original_decoded_frame_index").to_pylist()
    pts_list = table.column("presentation_timestamp").to_pylist()
    ts_us_list = table.column("timestamp_us").to_pylist()
    keyflags = table.column("is_keyframe").to_pylist()

    records = []
    for i in range(len(ords)):
        us = ts_us_list[i]
        if around_us is not None and us is not None:
            if abs(us - around_us) > window_us:
                continue
        records.append({
            "ordinal": ords[i],
            "presentation_timestamp": pts_list[i],
            "timestamp_us": us,
            "timestamp_seconds": (us / 1_000_000.0) if us is not None else None,
            "is_keyframe": bool(keyflags[i]),
        })

    return {
        "video_id": video_id,
        "timeline_revision": "rev1",
        "total_records": len(records),
        "records": records,
    }
