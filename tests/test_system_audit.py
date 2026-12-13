"""Synthetic contract probes. No corpus, model weights or held-out annotations."""
from fractions import Fraction

import pytest

from videntra.contracts.timing import frame_endpoints
from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain
from videntra.query.rules import decompose_query_clauses, decompose_query_event_chain
from videntra.query.schemas import Predicate
from videntra.query.translator import detect_query_language
from videntra.relations.predicates import MatchState
from videntra.relations.temporal import evaluate_temporal_order
from videntra.timeline.maps import RationalClipMap


_LEADING_BEFORE = pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Leading Before/Trước khi loses chronology"
)
_QUOTED_SIGN = pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Temporal split inside quoted sign text"
)


@pytest.mark.parametrize("origin", [-9000, 0, 2**33])
def test_irregular_pts_respect_half_open_boundaries(origin):
    mapping = RationalClipMap(Fraction(origin, 90000), 1, 90000)
    times = [mapping.pts_to_clip_time(origin + i) for i in (0, 900, 5400, 5401, 18000)]
    assert frame_endpoints(times, Fraction(1, 100), Fraction(1, 5)) == (1, 3)


@pytest.mark.parametrize("second,state", [
    (None, MatchState.UNKNOWN),
    ((float("nan"), 3), MatchState.UNKNOWN),
    ((1.9, 3), MatchState.PARTIAL),
    ((2, 3), MatchState.SUPPORTED),
    ((0, 1), MatchState.CONTRADICTED),
])
def test_temporal_inverse_preserves_uncertainty(second, state):
    intervals = {"a": (1, 2)}
    if second is not None:
        intervals["b"] = second
    for op, a, b in [("before", "a", "b"), ("after", "b", "a")]:
        pred = Predicate("p", "temporal", op, {"event_a": a, "event_b": b})
        assert evaluate_temporal_order(pred, intervals).state == state


@pytest.mark.parametrize("query", [
    "The runner crosses the line then the runner drinks water.",
    "The runner drinks water after the runner crosses the line.",
    pytest.param("Before the runner drinks water, the runner crosses the line.", marks=_LEADING_BEFORE),
    pytest.param("Trước khi anh ấy uống nước, người đàn ông chạy.", marks=_LEADING_BEFORE),
    "Sau khi người đàn ông chạy, anh ấy uống nước.",
])
def test_same_chronology_across_phrasings(query):
    assert decompose_query_clauses(query)[0] == query
    first, second = decompose_query_event_chain(query)
    assert ("crosses" in first.text or "chạy" in first.text)
    assert ("drinks" in second.text or "uống" in second.text)
    assert second.relation_to_prev == "before"


@pytest.mark.parametrize("sign", [
    "OPEN TODAY",
    pytest.param("BEFORE AND AFTER", marks=_QUOTED_SIGN),
    pytest.param("NOW, THEN AND FOREVER", marks=_QUOTED_SIGN),
])
def test_literal_text_is_not_a_temporal_operator(sign):
    query = f'A woman holds a sign reading "{sign}" then she smiles.'
    assert decompose_query_clauses(query)[0] == query
    first, second = decompose_query_event_chain(query)
    assert sign in first.text
    assert "smiles" in second.text


def test_vietnamese_ascii_and_concurrent_english():
    assert detect_query_language("mot nguoi dan ong dang chay sau do uong nuoc") == "vi"
    chain = decompose_query_event_chain("A woman cuts carrots while a man washes rice.")
    assert chain[1].relation_to_prev == "simultaneous"


def _score(events, predicted):
    query = {"query_id": "q", "video_id": "v", "events": events}
    candidate = {"video_id": "v", "event_spans": predicted}
    return evaluate_activitynet_full_chain([query], {"q": [candidate]})


def _event(i):
    return {"clause_id": f"e{i}", "start_sec": 10 * i, "end_sec": 10 * i + 10}


@pytest.mark.parametrize("k", [1, 2, 3, 4, 6, 12, 22])
def test_chain_requires_every_event_even_at_threshold(k):
    events = [_event(i) for i in range(k)]
    predicted = list(reversed(events))
    for offset, expected in [(5, 1), (4.999, 0)]:
        predicted[0] = dict(events[-1], end_sec=events[-1]["start_sec"] + offset)
        assert _score(events, predicted)["full_chain_hit_at_1"] == expected
    assert _score(events, predicted[1:])["full_chain_hit_at_1"] == 0


@pytest.mark.xfail(strict=True, raises=ValueError, reason="Unprotected float conversion for pairs")
def test_bad_numeric_span_counts_as_miss():
    events = [_event(0), _event(1)]
    result = _score(events, [dict(events[0], start_sec="invalid"), events[1]])
    assert result["full_chain_hit_at_1"] == 0


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Overlap ignores missing status")
def test_missing_span_cannot_support_concurrency():
    events = [_event(0), dict(_event(1), start_sec=5)]
    result = _score(events, [events[0], dict(events[1], status="missing")])
    if "temporal_relations" not in result:
        pytest.skip("This evaluator predates temporal_relations")
    assert result["temporal_relations"]["concurrent_overlap_consistency"] == 0


@pytest.mark.parametrize("query", ["", pytest.param("   ", marks=pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Whitespace reaches relation verification"
))])
def test_empty_query_rejected_before_verification(query):
    from fastapi.testclient import TestClient

    from videntra.api.app import create_app
    from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    pipe = UnifiedMultimodalSearchPipeline(lazy_load=True, device="cpu", rules_only=True)
    with TestClient(create_app(pipeline=pipe), raise_server_exceptions=False) as client:
        response = client.post("/v1/search", json={
            "query": query, "mode": "accurate", "verify_relations": True,
        })
    assert response.status_code == 422
