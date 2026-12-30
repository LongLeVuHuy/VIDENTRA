"""Shared VideoPrism clip-sampling recipes, shard names, and GT-leakage guards."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

NUM_CLIP_FRAMES = 16

SHARD_FILENAMES: tuple[str, ...] = (
    "video_vectors.npy",
    "video_rows.jsonl",
    "query_vectors.npy",
    "query_rows.jsonl",
)

FORBIDDEN_GT_KEYS = frozenset({
    "target_videos",
    "target_windows",
    "relevant_videos",
    "relevant_windows",
    "split",
    "split_label",
    "gold",
    "annotations",
    "labels",
    "is_relevant",
    "target_video_ids",
    "ground_truth",
})


def sha256_text(text: str) -> str:
    """Return canonical UTF-8 SHA-256 hex digest for query text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest for JSON-serializable metadata."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def assert_no_gt_leakage(records: Sequence[dict[str, Any]], *, context: str = "bundle") -> None:
    """Fail closed if any ground-truth or split-label keys appear in inference records."""
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        leaked = sorted(FORBIDDEN_GT_KEYS.intersection(rec.keys()))
        if leaked:
            raise ValueError(f"Inference leakage guard triggered in {context}[{idx}]: {leaked}")


def select_bin_center_frames(
    frame_records: Sequence[tuple[int, float | None]],
    clip_start_sec: float,
    clip_end_sec: float,
    num_frames: int = NUM_CLIP_FRAMES,
) -> dict[str, Any]:
    """Select ``num_frames`` frames at uniform bin centers ``start + (i + 0.5)*(end - start)/N``."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if clip_end_sec <= clip_start_sec:
        raise ValueError(f"Invalid clip interval [{clip_start_sec}, {clip_end_sec})")

    valid_frames: list[tuple[int, float]] = []
    missing_mapping = 0
    for ordinal, ts_sec in frame_records:
        if ts_sec is None:
            missing_mapping += 1
            continue
        ts_val = float(ts_sec)
        if clip_start_sec <= ts_val < clip_end_sec:
            valid_frames.append((int(ordinal), ts_val))

    if not valid_frames:
        valid_frames = [(int(o), float(ts)) for o, ts in frame_records if ts is not None]

    if not valid_frames:
        return {
            "num_frames": num_frames,
            "clip_start_sec": float(clip_start_sec),
            "clip_end_sec": float(clip_end_sec),
            "target_timestamps_sec": [],
            "selected_ordinals": [],
            "selected_timestamps_sec": [],
            "unique_frames": 0,
            "missing_mapping": missing_mapping if missing_mapping > 0 else 1,
            "status": "missing_mapping",
            "recipe_hash": None,
        }

    valid_frames.sort(key=lambda item: item[0])

    duration = clip_end_sec - clip_start_sec
    target_timestamps: list[float] = []
    selected_ordinals: list[int] = []
    selected_timestamps: list[float] = []

    for i in range(num_frames):
        target_t = clip_start_sec + (i + 0.5) * duration / num_frames
        best_ord, best_ts = min(
            valid_frames,
            key=lambda item: (round(abs(item[1] - target_t), 12), item[0]),
        )
        target_timestamps.append(round(target_t, 6))
        selected_ordinals.append(best_ord)
        selected_timestamps.append(round(best_ts, 6))

    recipe_payload = {
        "formula": "start + (i + 0.5) * (end - start) / num_frames",
        "num_frames": num_frames,
        "clip_start_sec": round(float(clip_start_sec), 6),
        "clip_end_sec": round(float(clip_end_sec), 6),
        "selected_ordinals": selected_ordinals,
        "selected_timestamps_sec": selected_timestamps,
    }
    return {
        "num_frames": num_frames,
        "clip_start_sec": float(clip_start_sec),
        "clip_end_sec": float(clip_end_sec),
        "target_timestamps_sec": target_timestamps,
        "selected_ordinals": selected_ordinals,
        "selected_timestamps_sec": selected_timestamps,
        "unique_frames": len(set(selected_ordinals)),
        "missing_mapping": missing_mapping,
        "status": "ok",
        "recipe_hash": sha256_json(recipe_payload),
    }


def compute_video_recipe_from_ledger(
    ledger_path: Path | str,
    clip_start_sec: float | None = None,
    clip_end_sec: float | None = None,
    num_frames: int = NUM_CLIP_FRAMES,
) -> dict[str, Any]:
    """Compute 16-frame uniform bin-center recipe from a Parquet timeline ledger."""
    import pyarrow.parquet as pq

    table = pq.read_table(
        str(ledger_path),
        columns=["original_decoded_frame_index", "timestamp_seconds", "presentation_timestamp"],
    )
    ordinals = table.column("original_decoded_frame_index").to_pylist()
    ts_secs = table.column("timestamp_seconds").to_pylist()
    pts_list = table.column("presentation_timestamp").to_pylist()

    records: list[tuple[int, float | None]] = []
    valid_ts: list[float] = []
    for o, ts, pts in zip(ordinals, ts_secs, pts_list):
        if pts is None or ts is None:
            records.append((int(o), None))
        else:
            t = float(ts)
            records.append((int(o), t))
            valid_ts.append(t)

    if not valid_ts:
        return {
            "num_frames": num_frames,
            "clip_start_sec": clip_start_sec,
            "clip_end_sec": clip_end_sec,
            "target_timestamps_sec": [],
            "selected_ordinals": [],
            "selected_timestamps_sec": [],
            "unique_frames": 0,
            "missing_mapping": len(records) if records else 1,
            "status": "missing_mapping",
            "recipe_hash": None,
        }

    start_sec = float(clip_start_sec) if clip_start_sec is not None else min(valid_ts)
    end_sec = float(clip_end_sec) if clip_end_sec is not None else (max(valid_ts) + 1e-3)
    if end_sec <= start_sec:
        end_sec = start_sec + 1e-3

    return select_bin_center_frames(records, start_sec, end_sec, num_frames=num_frames)


def compute_video_recipe_from_media(
    media_path: Path | str,
    clip_start_sec: float | None = None,
    clip_end_sec: float | None = None,
    num_frames: int = NUM_CLIP_FRAMES,
) -> tuple[dict[str, Any], dict[int, Any]]:
    """Decode presentation-order frames from media and compute 16-frame recipe."""
    from videntra.ingestion.decode import decode_frames

    records: list[tuple[int, float | None]] = []
    decoded_pixels: dict[int, Any] = {}
    valid_ts: list[float] = []

    for frame in decode_frames(Path(media_path), include_pixels=True):
        ts = frame.timestamp_seconds
        records.append((frame.ordinal, ts))
        if ts is not None:
            valid_ts.append(ts)
        if frame.pixels is not None:
            decoded_pixels[frame.ordinal] = frame.pixels

    if not valid_ts:
        return {
            "num_frames": num_frames,
            "clip_start_sec": clip_start_sec,
            "clip_end_sec": clip_end_sec,
            "target_timestamps_sec": [],
            "selected_ordinals": [],
            "selected_timestamps_sec": [],
            "unique_frames": 0,
            "missing_mapping": len(records) if records else 1,
            "status": "missing_mapping",
            "recipe_hash": None,
        }, {}

    start_sec = float(clip_start_sec) if clip_start_sec is not None else min(valid_ts)
    end_sec = float(clip_end_sec) if clip_end_sec is not None else (max(valid_ts) + 1e-3)
    if end_sec <= start_sec:
        end_sec = start_sec + 1e-3

    recipe = select_bin_center_frames(records, start_sec, end_sec, num_frames=num_frames)
    needed = set(recipe["selected_ordinals"])
    selected_pixels = {ord_val: decoded_pixels[ord_val] for ord_val in needed if ord_val in decoded_pixels}
    return recipe, selected_pixels
