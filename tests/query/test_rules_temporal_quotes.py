"""TDD tests for Phase 1.3 temporal chronology and Phase 1.4 quoted literal protection."""
from __future__ import annotations

import pytest

from videntra.query.rules import (
    RuleBasedQueryParser,
    decompose_query_clauses,
    decompose_query_event_chain,
)


@pytest.mark.parametrize(
    "query",
    [
        "The man runs then he drinks water.",
        "The man drinks water after the man runs.",
        "After the man runs, the man drinks water.",
        "Before the man drinks water, the man runs.",
        "Trước khi uống nước, người đàn ông chạy.",
        "Sau khi người đàn ông chạy, anh ấy uống nước.",
    ],
)
def test_chronological_equivalence_across_en_and_vi(query: str):
    chain = decompose_query_event_chain(query)
    assert len(chain) == 2
    first, second = chain
    assert ("runs" in first.text or "chạy" in first.text)
    assert ("drinks" in second.text or "uống" in second.text)
    assert first.relation_to_prev == "start"
    assert second.relation_to_prev == "before"


def test_three_event_leading_before_with_then():
    query = "Before the runner drinks water, the runner stretches then the runner runs."
    chain = decompose_query_event_chain(query)
    assert len(chain) == 3
    assert "stretches" in chain[0].text
    assert "runs" in chain[1].text
    assert "drinks" in chain[2].text
    assert [c.relation_to_prev for c in chain] == ["start", "before", "before"]


def test_simultaneous_and_unknown_and_polarity_preserved():
    q_sim = "A woman sings while a man plays guitar."
    c_sim = decompose_query_event_chain(q_sim)
    assert len(c_sim) == 2
    assert c_sim[1].relation_to_prev == "simultaneous"

    q_neg = "The chef chops onions then the chef does not add salt."
    c_neg = decompose_query_event_chain(q_neg)
    assert len(c_neg) == 2
    assert c_neg[0].polarity == "positive"
    assert c_neg[1].polarity == "negative"
    assert c_neg[0].source_span in q_neg
    assert c_neg[1].source_span in q_neg


@pytest.mark.parametrize(
    "query,expected_quote",
    [
        ('A woman holds a sign reading "BEFORE AND AFTER" then she smiles.', "BEFORE AND AFTER"),
        ('A woman holds a sign reading "NOW, THEN AND FOREVER" then she smiles.', "NOW, THEN AND FOREVER"),
        ('Một người cầm biển ghi "TRƯỚC VÀ SAU, RỒI MÃI MÃI" rồi mỉm cười.', "TRƯỚC VÀ SAU, RỒI MÃI MÃI"),
        ('A woman holds a sign reading “BEFORE AND AFTER” then she smiles.', "BEFORE AND AFTER"),
        ('A woman holds a sign reading «NOW, THEN AND FOREVER» then she smiles.', "NOW, THEN AND FOREVER"),
        ("A woman holds a sign reading 'AFTER ALL, THEN WAIT' then she smiles.", "AFTER ALL, THEN WAIT"),
    ],
)
def test_quoted_literals_protected_during_splitting_and_ocr(query: str, expected_quote: str):
    clauses = decompose_query_clauses(query)
    assert clauses[0] == query
    chain = decompose_query_event_chain(query)
    assert len(chain) == 2
    assert expected_quote in chain[0].text
    assert ("smiles" in chain[1].text or "mỉm cười" in chain[1].text)
    assert chain[1].relation_to_prev == "before"

    qg = RuleBasedQueryParser().parse(query)
    assert qg.original_query == query
    ocr_preds = [p for p in qg.predicates if p.kind == "ocr"]
    assert ocr_preds and ocr_preds[0].value == expected_quote


def test_apostrophe_contractions_and_decimals_and_timestamps_intact():
    q = "A runner doesn't stop at 10.5 seconds or 01:23.5 then she waves."
    chain = decompose_query_event_chain(q)
    assert len(chain) == 2
    assert "10.5" in chain[0].text
    assert "01:23.5" in chain[0].text
    assert chain[0].polarity == "negative"
    assert "waves" in chain[1].text
