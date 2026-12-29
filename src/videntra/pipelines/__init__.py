"""Orchestrated search pipeline stages (fast, lean VPG cascade, and legacy fallback)."""
from __future__ import annotations

from typing import Any

__all__ = [
    "LexicalRetrievalStageOutput",
    "QueryAnalysisResult",
    "Stage6CandidatesOutput",
    "Stage6RerankOutput",
    "VisualRetrievalStageOutput",
    "analyze_query_stage",
    "apply_relation_rerank",
    "build_stage6_candidates",
    "execute_fast_search",
    "refine_and_finalize_moments",
    "rerank_stage6_candidates",
    "run_lean_vpg_cascade",
    "run_lexical_stage",
    "run_visual_and_videoprism_stage",
]

_EXPORTS = {
    "LexicalRetrievalStageOutput": "context",
    "QueryAnalysisResult": "context",
    "VisualRetrievalStageOutput": "context",
    "analyze_query_stage": "query_stage",
    "apply_relation_rerank": "query_stage",
    "execute_fast_search": "query_stage",
    "run_lean_vpg_cascade": "lean_cascade",
    "run_lexical_stage": "lexical_stage",
    "run_visual_and_videoprism_stage": "visual_stage",
    "Stage6CandidatesOutput": "rerank_stage",
    "Stage6RerankOutput": "rerank_stage",
    "build_stage6_candidates": "rerank_stage",
    "rerank_stage6_candidates": "rerank_stage",
    "refine_and_finalize_moments": "localization_finalize_stage",
}


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is not None:
        from importlib import import_module

        mod = import_module(f".{mod_name}", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
