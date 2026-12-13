"""Telemetry, diagnostics, schema inspection, and ablation-flag helpers."""
from __future__ import annotations

import re
import sqlite3
from typing import Any

import torch

__all__ = [
    "infer_video_dataset_family",
    "table_columns",
    "extract_tensor_features",
    "check_ablation_flag",
    "build_degraded_diagnostics",
]


def infer_video_dataset_family(video_id: str, file_path: str | None = None) -> str:
    """Infer dataset family ('msrvtt', 'avc', 'qvhighlights', 'activitynet', 'youcook2', or 'other')."""
    vid = str(video_id or "").strip()
    fpath = str(file_path or "").lower()
    low_vid = vid.lower()
    if re.match(r"^video\d+$", low_vid) or "msrvtt" in fpath:
        return "msrvtt"
    if re.match(r"^l\d+_v\d+", low_vid) or "/avc/" in fpath or "\\avc\\" in fpath:
        return "avc"
    if re.search(r"_\d+(?:\.\d+)?_\d+(?:\.\d+)?$", vid) or "qvhighlights" in fpath:
        return "qvhighlights"
    if "activitynet" in fpath:
        return "activitynet"
    if "youcook2" in fpath:
        return "youcook2"
    return "other"


def table_columns(cursor: sqlite3.Cursor, table_name: str) -> set[str]:
    """Inspect SQLite table schema safely; return empty set if table is absent."""
    try:
        rows = cursor.execute(f"PRAGMA table_info({table_name});").fetchall()
        return {str(row[1]) for row in rows}
    except sqlite3.Error:
        return set()


def extract_tensor_features(out: Any) -> torch.Tensor:
    """Extract pooled representation from Hugging Face model output."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0, :]
    if isinstance(out, (list, tuple)):
        return out[0]
    return out


def check_ablation_flag(enabled: bool, ablation_config: str, blocked: tuple[str, ...]) -> tuple[bool, str]:
    """Check whether an optional retrieval channel is enabled under an ablation configuration."""
    if not enabled:
        return False, "disabled_by_flag"
    if ablation_config in blocked:
        return False, f"ablation_{ablation_config}"
    return True, "enabled"


def build_degraded_diagnostics(pipeline: Any, ablation_config: str) -> dict[str, dict[str, str]]:
    """Build structured channel -> {status, reason} diagnostics for a pipeline instance."""
    degraded: dict[str, dict[str, str]] = {}
    if ablation_config in ("A0", "A1", "A2"):
        degraded["e5_text_index"] = {"status": "disabled_by_config", "reason": f"ablation_{ablation_config}"}
        degraded["lexical_db"] = {"status": "disabled_by_config", "reason": f"ablation_{ablation_config}"}
    else:
        if "e5_text_index" in pipeline._degraded_channels:
            degraded["e5_text_index"] = {"status": "failed", "reason": pipeline._degraded_channels["e5_text_index"]}
        elif pipeline.e5_text_index is not None:
            degraded["e5_text_index"] = {"status": "ready", "reason": "loaded"}
        else:
            degraded["e5_text_index"] = {"status": "missing_artifact", "reason": "e5_text_index_not_loaded"}

        if pipeline.db_conn is not None:
            degraded["lexical_db"] = {"status": "ready", "reason": "connected"}
        else:
            degraded["lexical_db"] = {"status": "missing_artifact", "reason": "db_conn_none"}

    cap_dense_enabled, cap_dense_reason = pipeline._is_vlm_caption_dense_enabled(ablation_config)
    if not cap_dense_enabled:
        degraded["e5_caption_index"] = {"status": "disabled_by_config", "reason": cap_dense_reason}
    elif "e5_caption_index" in pipeline._channel_mismatches:
        degraded["e5_caption_index"] = {"status": "mismatch", "reason": pipeline._channel_mismatches["e5_caption_index"]}
    elif "e5_caption_index" in pipeline._degraded_channels:
        degraded["e5_caption_index"] = {"status": "failed", "reason": pipeline._degraded_channels["e5_caption_index"]}
    elif pipeline.e5_caption_index is not None:
        degraded["e5_caption_index"] = {"status": "ready", "reason": "loaded"}
    else:
        degraded["e5_caption_index"] = {"status": "missing_artifact", "reason": "e5_caption_index_not_loaded"}

    cap_lex_enabled, cap_lex_reason = pipeline._is_vlm_caption_lexical_enabled(ablation_config)
    if not cap_lex_enabled:
        degraded["vlm_caption_lexical"] = {"status": "disabled_by_config", "reason": cap_lex_reason}
    elif pipeline.has_vlm_caption_fts and pipeline.db_conn is not None:
        degraded["vlm_caption_lexical"] = {"status": "ready", "reason": "connected"}
    else:
        degraded["vlm_caption_lexical"] = {"status": "missing_artifact", "reason": "fts_vlm_caption_not_available"}

    sp_enabled, sp_reason = pipeline._is_spatial_patches_enabled(ablation_config)
    if not sp_enabled:
        degraded["spatial_patches"] = {"status": "disabled_by_config", "reason": sp_reason}
    elif "spatial_patches" in pipeline._channel_mismatches:
        degraded["spatial_patches"] = {"status": "mismatch", "reason": pipeline._channel_mismatches["spatial_patches"]}
    elif "spatial_patches" in pipeline._degraded_channels:
        degraded["spatial_patches"] = {"status": "failed", "reason": pipeline._degraded_channels["spatial_patches"]}
    elif pipeline.spatial_patches is not None:
        degraded["spatial_patches"] = {"status": "ready", "reason": "loaded"}
    else:
        degraded["spatial_patches"] = {"status": "missing_artifact", "reason": "spatial_patches_not_loaded"}

    tr_enabled, tr_reason = pipeline._is_temporal_rerank_enabled(ablation_config)
    if not tr_enabled:
        degraded["temporal_rerank"] = {"status": "disabled_by_config", "reason": tr_reason}
    elif (pipeline.all_embeddings is not None and len(pipeline.all_embeddings) > 0) or (
        pipeline.augmented_embeddings is not None and len(pipeline.augmented_embeddings) > 0
    ):
        degraded["temporal_rerank"] = {
            "status": "ready",
            "reason": f"mode={pipeline.temporal_rerank_mode},lambda={pipeline.temporal_rerank_lambda}",
        }
    else:
        degraded["temporal_rerank"] = {"status": "missing_artifact", "reason": "embeddings_not_loaded"}

    for ch, reason in pipeline._channel_mismatches.items():
        if ch not in degraded:
            degraded[ch] = {"status": "mismatch", "reason": str(reason)}
    for ch, reason in pipeline._degraded_channels.items():
        if ch not in degraded:
            degraded[ch] = {"status": "failed", "reason": str(reason)}
    return degraded
