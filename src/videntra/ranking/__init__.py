"""Ranking module for relation-aware and multimodal moment ordering (lazy PEP 562 exports)."""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CalibrationMetadata": (".calibration", "CalibrationMetadata"),
    "calibrate_asr_confidence": (".calibration", "calibrate_asr_confidence"),
    "calibrate_multimodal_scores": (".calibration", "calibrate_multimodal_scores"),
    "MomentFeatures": (".features", "MomentFeatures"),
    "extract_moment_features": (".features", "extract_moment_features"),
    "RelationAwareRanker": (".ranker", "RelationAwareRanker"),
    "Qwen25VLReranker": (".vlm_reranker", "Qwen25VLReranker"),
    "VLMFusionConfig": (".vlm_reranker", "VLMFusionConfig"),
    "blend_stage1_and_vlm_predictions": (".vlm_reranker", "blend_stage1_and_vlm_predictions"),
    "build_chronological_storyboard_jpeg": (".vlm_reranker", "build_chronological_storyboard_jpeg"),
    "combine_stage1_and_vlm_pool": (".vlm_reranker", "combine_stage1_and_vlm_pool"),
    "debias_vlm_scores": (".vlm_reranker", "debias_vlm_scores"),
    "ensure_vlm_lm_head_tied": (".vlm_reranker", "ensure_vlm_lm_head_tied"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    value = getattr(importlib.import_module(mod_name, __name__), attr)
    globals()[name] = value
    return value
