"""Dataset-independent multi-backbone shard feature-store loaders (NumPy only)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["load_split_feature_store", "load_dense128_frame_data"]


def load_split_feature_store(work_root: Path | str, split: str) -> dict[str, Any]:
    """Load FP16 frame & FP32 text feature shards for ``split`` into a compact RAM store."""
    feat_dir = Path(work_root) / "features" / split
    vocab = json.loads((feat_dir / "text_vocab.json").read_text(encoding="utf-8"))
    text_id_to_idx: dict[str, int] = {}
    text_str_to_idx: dict[str, int] = {}

    frame_data: dict[str, dict[str, Any]] = {}
    text_vecs_by_backbone: dict[str, np.ndarray] = {}

    for npz_p in sorted(feat_dir.glob(f"{split}_s*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        vids = d["video_item_ids"]
        cnts = d["video_frame_counts"]
        durs = d["video_durations_sec"]
        ords = d["video_frame_ordinals"]
        ptss = d["video_frame_pts_sec"]
        pb = d["pe_bigg_frames"]
        pl = d["pe_l_frames"]
        ps = d["sig400_frames"]

        off = 0
        for i, raw_id in enumerate(vids):
            item_id = str(raw_id)
            c = int(cnts[i])
            if c > 0:
                frame_data[item_id] = {
                    "duration": float(durs[i]),
                    "ordinals": ords[i, :c].astype(np.int32),
                    "pts_sec": ptss[i, :c].astype(np.float32),
                    "pe_bigg": pb[off : off + c].astype(np.float32),
                    "pe_l": pl[off : off + c].astype(np.float32),
                    "sig400": ps[off : off + c].astype(np.float32),
                }
            off += c

        if "pe_bigg_texts" in d and len(d["text_ids"]) > 0:
            for ti, tid in enumerate(d["text_ids"]):
                text_id_to_idx[str(tid)] = ti
            for b in ("pe_bigg", "pe_l", "sig400"):
                text_vecs_by_backbone[b] = d[f"{b}_texts"].astype(np.float32)
        d.close()

    for row in vocab:
        tid = str(row["text_id"])
        if tid in text_id_to_idx:
            text_str_to_idx[str(row["text"])] = text_id_to_idx[tid]

    return {
        "frame_data": frame_data,
        "text_str_to_idx": text_str_to_idx,
        "text_vecs": text_vecs_by_backbone,
    }


def load_dense128_frame_data(
    work_root: Path | str,
    split: str,
    num_frames: int = 128,
) -> dict[str, dict[str, Any]]:
    """Load dense multi-backbone frame feature shards (e.g., 128f) if present on disk."""
    feat_dir = Path(work_root) / "features" / f"{split}_dense{num_frames}"
    if not feat_dir.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for npz_p in sorted(feat_dir.glob(f"{split}_dense{num_frames}_s*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        vids = d["video_item_ids"]
        cnts = d["video_frame_counts"]
        durs = d["video_durations_sec"]
        ords = d["video_frame_ordinals"]
        ptss = d["video_frame_pts_sec"]
        pb = d["pe_bigg_frames"]
        pl = d["pe_l_frames"]
        ps = d["sig400_frames"]
        off = 0
        for i, raw_id in enumerate(vids):
            c = int(cnts[i])
            if c > 0:
                out[str(raw_id)] = {
                    "duration": float(durs[i]),
                    "ordinals": ords[i, :c].astype(np.int32),
                    "pts_sec": ptss[i, :c].astype(np.float32),
                    "pe_bigg": pb[off : off + c].astype(np.float32),
                    "pe_l": pl[off : off + c].astype(np.float32),
                    "sig400": ps[off : off + c].astype(np.float32),
                }
            off += c
        d.close()
    return out
