"""TDD regression tests for long multi-event clause parsing without premature truncation.

Covers the `gt_k=22 -> pred_k=16` bug where `src/videntra/query/llm.py` hardcoded
`max_clauses=16` while `src/videntra/query/rules.py` defaulted to `max_clauses=24`.
Both modules must preserve chains up to `max_clauses=32` by default.
"""

from __future__ import annotations

from videntra.query.llm import AdaptiveQueryDecomposer, split_fallback_event_clauses
from videntra.query.rules import (
    RuleBasedQueryParser,
    decompose_query_clauses,
    decompose_query_event_chain,
    split_event_clauses_with_relations,
)


def _make_multi_sentence_query(n_clauses: int) -> tuple[str, list[str]]:
    verbs = (
        "enters",
        "picks",
        "opens",
        "pours",
        "stirs",
        "tastes",
        "slices",
        "boils",
        "fries",
        "plates",
        "serves",
        "wipes",
        "rinses",
        "dries",
        "folds",
        "stacks",
        "locks",
        "turns",
        "checks",
        "waves",
        "walks",
        "sits",
        "reads",
        "writes",
        "smiles",
        "stands",
        "stretches",
        "claps",
        "leaves",
        "closes",
    )
    clauses = [f"A person {verbs[i % len(verbs)]} item {i + 1}." for i in range(n_clauses)]
    return " ".join(clauses), [c.rstrip(".") for c in clauses]


def test_22_clause_paragraph_survives_rules_and_llm_fallback_without_truncation():
    query, expected_phrases = _make_multi_sentence_query(22)

    rules_chain, rules_edges = split_event_clauses_with_relations(query)
    assert len(rules_chain) == 22
    assert len(rules_edges) == 21
    assert [ec.text for ec in rules_chain] == expected_phrases

    event_chain = decompose_query_event_chain(query)
    assert len(event_chain) == 22
    assert [ec.text for ec in event_chain] == expected_phrases

    flat_clauses = decompose_query_clauses(query)
    assert flat_clauses[0] == query
    assert len(flat_clauses) == 23  # [original_query, clause_0..clause_21]

    llm_fb_clauses = split_fallback_event_clauses(query)
    assert len(llm_fb_clauses) == 22
    assert llm_fb_clauses == expected_phrases

    decomposer = AdaptiveQueryDecomposer(enable_disk_cache=False, rules_only=True)
    rule_graph = RuleBasedQueryParser().parse(query)
    plan = decomposer._build_plan_from_rule_graph(
        rule_graph,
        query,
        tier="long",
        routing_mode="fallback",
        latency_ms=0.1,
    )
    assert len(plan.visual_clauses) == 22
    assert list(plan.visual_clauses) == expected_phrases
    action_preds = [p for p in plan.query_graph.predicates if p.kind == "action"]
    assert len(action_preds) == 22


def test_28_clause_paragraph_survives_default_max_clauses_32():
    query, expected_phrases = _make_multi_sentence_query(28)

    rules_chain, rules_edges = split_event_clauses_with_relations(query)
    assert len(rules_chain) == 28
    assert len(rules_edges) == 27
    assert [ec.text for ec in rules_chain] == expected_phrases

    event_chain = decompose_query_event_chain(query)
    assert len(event_chain) == 28

    llm_fb_clauses = split_fallback_event_clauses(query)
    assert len(llm_fb_clauses) == 28
    assert llm_fb_clauses == expected_phrases
