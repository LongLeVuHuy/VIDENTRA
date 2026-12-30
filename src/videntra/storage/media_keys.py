"""Shared media-key normalization, extraction backbone list, and pilot cost summary."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_EXTRACTION_BACKBONES: tuple[str, ...] = ("pe_bigg", "pe_l", "sig400")


def normalize_media_key(raw_name: str) -> str:
    """Normalize ActivityNet/YouCook2 stem (``v_xyz`` or ``xyz_clip``) to root key."""
    stem = Path(str(raw_name)).stem.strip()
    if stem.startswith("v_") and len(stem) > 2:
        stem = stem[2:]
    return stem


def summarize_pilot_costs(
    receipts: Sequence[Mapping[str, Any]],
    *,
    usd_per_gpu_sec: float,
    videos_processed: int = 0,
    pairs_processed: int = 0,
) -> dict[str, Any]:
    """Compute measured GPU pilot cost/throughput strictly from validated receipts."""
    total_sec = sum(float(r.get("elapsed_sec", 0.0)) for r in receipts)
    total_usd = total_sec * float(usd_per_gpu_sec)
    hours = total_sec / 3600.0
    return {
        "total_billed_sec": round(total_sec, 3),
        "total_usd": round(total_usd, 4),
        "videos_per_hour": round(videos_processed / hours, 2) if (hours > 0 and videos_processed > 0) else None,
        "pairs_per_sec": round(pairs_processed / total_sec, 2) if (total_sec > 0 and pairs_processed > 0) else None,
        "usd_per_100_videos": round((total_usd / videos_processed) * 100.0, 4) if videos_processed > 0 else None,
        "usd_per_1000_pairs": round((total_usd / pairs_processed) * 1000.0, 4) if pairs_processed > 0 else None,
    }
