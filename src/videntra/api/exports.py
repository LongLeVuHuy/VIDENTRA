"""Export endpoint supporting CSV and JSON with formula-safe cell escaping."""
import csv
import io
import json
import math
import re
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel, Field


router = APIRouter(prefix="/v1", tags=["exports"])


class ExportRequest(BaseModel):
    results: list[dict[str, Any]]
    format: str = Field(default="csv", description="csv or json")
    snapshot_id: str = Field(default="corpus_current")


_SAFE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _safe_escape_csv_cell(value: Any) -> str:
    """Escape spreadsheet formula triggers (=, +, -, @) to prevent injection."""
    s = str(value) if value is not None else ""
    if s and s[0] in ("=", "+", "-", "@"):
        return "'" + s
    return s


def _safe_escape_video_id_csv(value: Any) -> str:
    """Keep canonical video IDs (including hyphen-prefixed YouTube IDs) unescaped while guarding formulas."""
    s = str(value).strip() if value is not None else ""
    if s and _SAFE_VIDEO_ID_RE.fullmatch(s):
        return s
    return _safe_escape_csv_cell(s)


def _normalize_frame_index(value: Any) -> int:
    """Coerce a frame index to a clean non-negative integer."""
    if value is None or isinstance(value, bool):
        return 0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(num):
        return 0
    return max(0, int(round(num)))


@router.post("/exports")
def export_results(req: ExportRequest):
    """Export ranked moment results to generic CSV or full-fidelity JSON."""
    fmt = req.format.lower().strip()
    if fmt == "json":
        data = {
            "snapshot_id": req.snapshot_id,
            "count": len(req.results),
            "results": req.results,
        }
        return JSONResponse(content=data)

    if fmt not in ("csv", "aic_kis", "answer", "aic_trake", "vbs_csv"):
        raise HTTPException(status_code=400, detail=f"Unsupported export format: {req.format}")

    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")

    if fmt == "aic_trake":
        for item in req.results:
            spans = item.get("event_spans") or []
            frame_cells: list[Any] = []
            for sp in spans:
                if not isinstance(sp, dict):
                    continue
                f_idx = sp.get("anchor_index")
                if f_idx is None:
                    f_idx = sp.get("start_frame_index")
                if f_idx is not None:
                    frame_cells.append(f_idx)
            if not frame_cells:
                rep_f = item.get("representative_original_frame_index")
                if rep_f is None:
                    rep_f = item.get("start_original_frame_index", 0)
                frame_cells = [rep_f]
            writer.writerow([
                _safe_escape_video_id_csv(item.get("video_id")),
                *(_safe_escape_csv_cell(fc) for fc in frame_cells),
            ])
        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="videntra_aic_trake.csv"'},
        )

    if fmt in ("aic_kis", "answer"):
        seen_vids: set[str] = set()
        emitted = 0
        for item in req.results:
            vid = str(item.get("video_id") or "").strip()
            if not vid or vid in seen_vids:
                continue
            seen_vids.add(vid)
            frame_idx = item.get("representative_original_frame_index")
            if frame_idx is None:
                frame_idx = item.get("start_original_frame_index", 0)
            writer.writerow([
                _safe_escape_video_id_csv(vid),
                _normalize_frame_index(frame_idx),
            ])
            emitted += 1
            if emitted >= 100:
                break
        filename = "videntra_answer.csv" if fmt == "answer" else "videntra_aic_kis.csv"
        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    if fmt == "vbs_csv":
        writer.writerow(["video_id", "start_ms", "end_ms", "frame_index", "score"])
        for item in req.results:
            st_ms = item.get("start_ms")
            if st_ms is None:
                st_ms = int(round(float(item.get("moment_start_seconds", 0.0) or 0.0) * 1000.0))
            et_ms = item.get("end_ms")
            if et_ms is None:
                et_ms = int(round(float(item.get("moment_end_seconds", 0.0) or 0.0) * 1000.0))
            frame_idx = item.get("representative_original_frame_index")
            if frame_idx is None:
                frame_idx = item.get("start_original_frame_index", 0)
            writer.writerow([
                _safe_escape_video_id_csv(item.get("video_id")),
                _safe_escape_csv_cell(st_ms),
                _safe_escape_csv_cell(et_ms),
                _safe_escape_csv_cell(frame_idx),
                _safe_escape_csv_cell(item.get("ranking_score")),
            ])
        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="videntra_vbs.csv"'},
        )

    # Generic full CSV headers
    headers = [
        "rank",
        "video_id",
        "source_video_id",
        "start_seconds",
        "end_seconds",
        "start_original_frame_index",
        "end_original_frame_index",
        "representative_original_frame_index",
        "frame_index_base",
        "coordinate_system",
        "ranking_score",
        "score_type",
        "match_status",
        "snapshot_id",
    ]

    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(headers)

    for rank, item in enumerate(req.results, 1):
        timing = item.get("timing_metadata", {})
        row = [
            _safe_escape_csv_cell(rank),
            _safe_escape_csv_cell(item.get("video_id")),
            _safe_escape_csv_cell(item.get("source_video_id")),
            _safe_escape_csv_cell(item.get("moment_start_seconds")),
            _safe_escape_csv_cell(item.get("moment_end_seconds")),
            _safe_escape_csv_cell(item.get("start_original_frame_index")),
            _safe_escape_csv_cell(item.get("end_original_frame_index")),
            _safe_escape_csv_cell(item.get("representative_original_frame_index")),
            _safe_escape_csv_cell(timing.get("frame_index_base", 0)),
            _safe_escape_csv_cell(timing.get("coordinate_system", "clip_relative")),
            _safe_escape_csv_cell(item.get("ranking_score")),
            _safe_escape_csv_cell(item.get("score_type", "uncalibrated_ranking")),
            _safe_escape_csv_cell(item.get("match_status", "supported")),
            _safe_escape_csv_cell(req.snapshot_id),
        ]
        writer.writerow(row)

    csv_text = output.getvalue()
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="videntra_results.csv"'},
    )
