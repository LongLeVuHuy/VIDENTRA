"""Regression tests for representative moment selection in benchmark VLM capture."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.benchmark_local_unified import select_representative_moments_by_video


@dataclass
class _DummyMoment:
    video_id: str
    ranking_score: float
    match_status: str
    event_spans: tuple[dict[str, float], ...]
    moment_id: str = "m"


def test_select_representative_moments_preserves_primary_when_secondary_trailing() -> None:
    primary = _DummyMoment(
        video_id="v1",
        ranking_score=0.82,
        match_status="visual_multievent",
        event_spans=({"clause_id": "e1", "start_sec": 1.0, "end_sec": 5.0},),
        moment_id="v1_primary",
    )
    secondary = _DummyMoment(
        video_id="v1",
        ranking_score=0.71,
        match_status="visual_multievent+multi_window",
        event_spans=(),
        moment_id="v1_win2",
    )
    other = _DummyMoment(
        video_id="v2",
        ranking_score=0.65,
        match_status="visual_multievent",
        event_spans=({"clause_id": "e1", "start_sec": 2.0, "end_sec": 6.0},),
        moment_id="v2_primary",
    )

    rep, overwritten = select_representative_moments_by_video([primary, secondary, other])
    assert rep["v1"].moment_id == "v1_primary"
    assert len(rep["v1"].event_spans) == 1
    assert rep["v1"].ranking_score == 0.82
    assert rep["v2"].moment_id == "v2_primary"
    assert overwritten == 1


def test_select_representative_moments_preserves_primary_when_secondary_leading() -> None:
    secondary = _DummyMoment(
        video_id="v1",
        ranking_score=0.90,
        match_status="clip+multi_window",
        event_spans=(),
        moment_id="v1_win2",
    )
    primary = _DummyMoment(
        video_id="v1",
        ranking_score=0.75,
        match_status="clip",
        event_spans=({"clause_id": "e1", "start_sec": 3.0, "end_sec": 8.0},),
        moment_id="v1_primary",
    )

    rep, overwritten = select_representative_moments_by_video([secondary, primary])
    assert rep["v1"].moment_id == "v1_primary"
    assert len(rep["v1"].event_spans) == 1
    assert rep["v1"].ranking_score == 0.75
    assert overwritten == 0


def test_select_representative_moments_handles_empty() -> None:
    rep, overwritten = select_representative_moments_by_video([])
    assert rep == {}
    assert overwritten == 0
