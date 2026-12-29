"""Representative moment selection helpers shared across evaluation and diagnostics."""
from __future__ import annotations

from typing import Any, Sequence

__all__ = ["select_representative_moments_by_video"]


def select_representative_moments_by_video(moments: Sequence[Any]) -> tuple[dict[str, Any], int]:
    """Select one primary representative moment per ``video_id`` without secondary overwrites.

    When Soft-NMS appends secondary ``+multi_window`` entries (often with ``event_spans=()``),
    a naive dict comprehension overwrites the primary moment and drops its ``event_spans``.
    Prefers non-``+multi_window``, non-empty ``event_spans``, highest ``ranking_score``.
    Returns ``(moments_by_vid, naive_overwritten_count)``.
    """
    best_by_vid: dict[str, Any] = {}
    best_key_by_vid: dict[str, tuple[int, int, float, int]] = {}
    seen_vids: set[str] = set()
    naive_overwritten = 0
    for idx, m in enumerate(moments):
        vid = str(getattr(m, "video_id", ""))
        if not vid:
            continue
        is_primary = 1 if "+multi_window" not in str(getattr(m, "match_status", "")) else 0
        has_spans = 1 if bool(getattr(m, "event_spans", ())) else 0
        score = float(getattr(m, "ranking_score", 0.0))
        key = (is_primary, has_spans, score, -idx)
        if vid in seen_vids:
            prev_best = best_by_vid[vid]
            if bool(getattr(prev_best, "event_spans", ())) and (is_primary, has_spans, score) < best_key_by_vid[vid][:3]:
                naive_overwritten += 1
        seen_vids.add(vid)
        if vid not in best_key_by_vid or key > best_key_by_vid[vid]:
            best_by_vid[vid] = m
            best_key_by_vid[vid] = key
    return best_by_vid, naive_overwritten
