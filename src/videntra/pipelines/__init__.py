"""Orchestrated search pipeline stages (fast, lean VPG cascade, and legacy fallback)."""
from __future__ import annotations

from .context import (
    LexicalRetrievalStageOutput,
    QueryAnalysisResult,
    VisualRetrievalStageOutput,
)
from .lean_cascade import run_lean_vpg_cascade
from .lexical_stage import run_lexical_stage
from .localization_finalize_stage import refine_and_finalize_moments
from .query_stage import (
    analyze_query_stage,
    apply_relation_rerank,
    execute_fast_search,
)
from .rerank_stage import (
    Stage6CandidatesOutput,
    Stage6RerankOutput,
    build_stage6_candidates,
    rerank_stage6_candidates,
)
from .visual_stage import run_visual_and_videoprism_stage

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
