"""Unit tests for `defer_768_encode_mode` configuration validation (Phase 10)."""
from __future__ import annotations

import pytest

from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


def test_defer_768_encode_mode_validation_and_defaults() -> None:
    p_def = UnifiedMultimodalSearchPipeline(lazy_load=True)
    assert p_def.defer_768_encode_mode == "deferred"

    for mode in ("deferred", "always", "conditional_fallback"):
        p = UnifiedMultimodalSearchPipeline(lazy_load=True, defer_768_encode_mode=mode)
        assert p.defer_768_encode_mode == mode

    with pytest.raises(ValueError, match="defer_768_encode_mode"):
        UnifiedMultimodalSearchPipeline(lazy_load=True, defer_768_encode_mode="invalid_mode")
