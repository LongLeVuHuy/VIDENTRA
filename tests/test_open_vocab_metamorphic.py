"""Phase 5: Deterministic functional contract & metamorphic tests on 128 open-vocab & Vietnamese queries.

Note: Tests query understanding, language detection, chronology, literal preservation,
polarity, and API contracts ONLY — NOT retrieval accuracy on unannotated queries.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from videntra.query.rules import (
    RuleBasedQueryParser,
    decompose_query_clauses,
    decompose_query_event_chain,
)
from videntra.query.translator import detect_query_language

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "open_vocab_robustness_120.json"
FIXTURE_320_PATH = Path(__file__).parent / "fixtures" / "open_vocab_robustness_320.json"
_DATA = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
_QUERIES = _DATA["queries"]
_DATA_320 = json.loads(FIXTURE_320_PATH.read_text(encoding="utf-8"))
_QUERIES_320 = _DATA_320["queries"]


def test_fixture_has_at_least_120_queries_covering_all_16_categories():
    assert len(_QUERIES) >= 120
    assert len(_QUERIES_320) >= 320
    cats = {q["category"] for q in _QUERIES}
    assert len(cats) == 16
    for c in cats:
        assert sum(1 for q in _QUERIES if q["category"] == c) >= 8
        assert sum(1 for q in _QUERIES_320 if q["category"] == c) >= 20
    dev_q = [q for q in _QUERIES_320 if q.get("split") == "dev"]
    ind_q = [q for q in _QUERIES_320 if q.get("split") == "independent"]
    assert len(dev_q) == 128 and len(ind_q) >= 192


@pytest.mark.parametrize("item", _QUERIES_320, ids=[q["id"] for q in _QUERIES_320])
def test_query_contract_language_events_literals_and_polarity(item):
    q_txt = item["query"]
    # 1. Original query preserved verbatim as item 0 of decompose_query_clauses
    clauses = decompose_query_clauses(q_txt)
    assert clauses and clauses[0] == q_txt.strip()

    # 2. Language detection
    if item["category"] in ("en_short", "paraphrase_multi", "reverse_chrono", "ocr_literal", "long_chain"):
        if item["lang"] == "en":
            assert detect_query_language(q_txt) == "en"
    if item["category"] in ("vi_diacritics", "vi_no_diacritics"):
        assert detect_query_language(q_txt) == "vi"

    # 3. Event count bounds
    chain = decompose_query_event_chain(q_txt)
    assert item["expected_k_min"] <= len(chain) <= item["expected_k_max"], (
        f"{item['id']}: got K={len(chain)} expected [{item['expected_k_min']}, {item['expected_k_max']}] -> {chain}"
    )

    # 4. Chronological keyword order when specified
    if "expected_order_keywords" in item:
        kws = item["expected_order_keywords"]
        assert len(chain) >= len(kws)
        for ec, kw in zip(chain, kws):
            assert kw.lower() in ec.text.lower(), f"{item['id']}: expected '{kw}' in '{ec.text}'"

    # 5. Simultaneous relation preserved
    if item.get("expected_relation") == "simultaneous":
        assert any(ec.relation_to_prev == "simultaneous" for ec in chain)

    # 6. Quoted literal preserved intact inside decomposed clause & OCR predicate
    if "expected_literal" in item:
        lit = item["expected_literal"]
        assert any(lit in ec.text for ec in chain), f"{item['id']}: lost literal '{lit}' in {chain}"
        qg = RuleBasedQueryParser().parse(q_txt)
        ocr_vals = [p.value for p in qg.predicates if p.kind == "ocr"]
        assert lit in ocr_vals

    # 7. Polarity preserved
    if "expected_polarity" in item:
        exp_pol = item["expected_polarity"]
        if exp_pol == "negative":
            assert any(ec.polarity == "negative" for ec in chain)
        else:
            assert all(ec.polarity == "positive" for ec in chain)


def test_metamorphic_groups_share_consistent_event_counts_and_relations():
    groups: dict[str, list[dict]] = {}
    for item in _QUERIES_320:
        mg = item.get("metamorphic_group_id")
        if mg:
            groups.setdefault(mg, []).append(item)
    assert len(groups) >= 12
    for mg_id, members in groups.items():
        ks = {len(decompose_query_event_chain(m["query"])) for m in members}
        assert len(ks) == 1, f"Metamorphic group {mg_id} disagreed on K: {ks}"
        if members[0].get("expected_relation") == "simultaneous":
            for m in members:
                chain = decompose_query_event_chain(m["query"])
                assert chain[1].relation_to_prev == "simultaneous"
        else:
            for m in members:
                chain = decompose_query_event_chain(m["query"])
                assert all(c.relation_to_prev == "before" for c in chain[1:])
