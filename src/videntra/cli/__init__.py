"""VIDENTRA command line interface package."""
from __future__ import annotations

from .app import _add_unified_runtime_args, build_parser, main
from .commands_ops import (
    _build_resolver,
    _get_encoder,
    handle_dataset,
    handle_doctor,
    handle_evaluate,
    handle_evidence_build,
    handle_index_build,
    handle_ingest,
    handle_sampling_compare,
    handle_timeline_inspect,
)
from .commands_search import (
    _build_unified_serve_pipeline,
    _resolve_default_grounder_dir,
    _resolve_unified_serve_runtime,
    handle_search,
    handle_serve,
)
from .manifest import load_manifest, validate_manifests

__all__ = [
    "_add_unified_runtime_args",
    "_build_resolver",
    "_build_unified_serve_pipeline",
    "_get_encoder",
    "_resolve_default_grounder_dir",
    "_resolve_unified_serve_runtime",
    "build_parser",
    "handle_dataset",
    "handle_doctor",
    "handle_evaluate",
    "handle_evidence_build",
    "handle_index_build",
    "handle_ingest",
    "handle_sampling_compare",
    "handle_search",
    "handle_serve",
    "handle_timeline_inspect",
    "load_manifest",
    "main",
    "validate_manifests",
]
