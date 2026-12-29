"""Localization package for moment boundary proposals and refinement."""
from __future__ import annotations

from typing import Any

from .proposals import TemporalProposal, generate_proposals
from .refine import refine_moment_boundaries

__all__ = [
    "CrossEventSpanNet",
    "JointMultiEventGrounder",
    "SpanGrounderLGBM",
    "TemporalProposal",
    "extract_multievent_frame_features",
    "extract_multievent_span_features",
    "generate_proposals",
    "refine_moment_boundaries",
]


def __getattr__(name: str) -> Any:
    if name in (
        "CrossEventSpanNet",
        "JointMultiEventGrounder",
        "SpanGrounderLGBM",
        "extract_multievent_frame_features",
        "extract_multievent_span_features",
    ):
        from . import span_grounder

        return getattr(span_grounder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
