"""TDD tests for Gq-Lite (`videntra.query.relation_graph`, ALGO-5 / H-CORE-2)."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import pytest

from videntra.query.relation_graph import (
    ALLEN_ALL_MASK,
    ALLEN_RELATIONS,
    RelationEdge,
    allen_compose_mask,
    allen_mask_to_names,
    allen_path_consistency,
    build_query_relation_graph,
)


def _load_ov320() -> list[dict]:
    p = Path("tests/fixtures/open_vocab_robustness_320.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    return list(data["queries"])


def test_preserves_original_text_verbatim_and_legacy_clauses() -> None:
    raw = 'After she opens the door labeled "EXIT 99", she closes it and walks away.'
    gq = build_query_relation_graph(raw)
    assert gq.original_text == raw
    legacy = gq.to_legacy_event_clauses()
    assert len(legacy) == len(gq.events)
    assert len(legacy) >= 3
    assert legacy[0].relation_to_prev == "start"
    assert '"EXIT 99"' in raw
    assert any('"EXIT 99"' in ev.text for ev in gq.events)
    # Chronological order: open door before close it before walks away
    texts = [ev.text.lower() for ev in gq.events]
    assert "open" in texts[0]
    assert "close" in texts[1]
    assert "walk" in texts[2]
    assert gq.narrative_to_chrono[0] == 1 or "open" in gq.events[0].text.lower()


def test_allen_path_consistency_resolves_transitivity_and_downgrades_contradiction() -> None:
    # A before B, B before C => A before C inferred
    before_mask = 1 << ALLEN_RELATIONS.index("before")
    edges = [
        RelationEdge(src=0, dst=1, family="temporal_allen", rel="before", explicit=True, confidence=1.0),
        RelationEdge(src=1, dst=2, family="temporal_allen", rel="before", explicit=True, confidence=1.0),
    ]
    mat, contradictions = allen_path_consistency(3, edges)
    assert not contradictions
    assert mat[0][2] == before_mask
    assert "after" in allen_mask_to_names(mat[2][0])

    # Contradictory cycle: A before B (explicit 1.0), B before C (explicit 1.0), C before A (inferred 0.35)
    cyclic_edges = edges + [
        RelationEdge(src=2, dst=0, family="temporal_allen", rel="before", explicit=False, confidence=0.35),
    ]
    mat2, contradictions2 = allen_path_consistency(3, cyclic_edges)
    assert len(contradictions2) >= 1
    # Weakest edge (2->0) must be downgraded cleanly to UNKNOWN without crashing
    assert mat2[2][0] == ALLEN_ALL_MASK or "after" in allen_mask_to_names(mat2[2][0])
    assert mat2[0][1] == before_mask
    assert mat2[1][2] == before_mask
    # Ensure composition never leaves an empty cell
    for i in range(3):
        for j in range(3):
            assert mat2[i][j] != 0


def test_allen_compose_basic_identities() -> None:
    b = 1 << ALLEN_RELATIONS.index("before")
    d = 1 << ALLEN_RELATIONS.index("during")
    eq = 1 << ALLEN_RELATIONS.index("equals")
    assert allen_compose_mask(b, b) == b
    assert allen_compose_mask(d, d) == d
    assert allen_compose_mask(b, eq) == b
    assert allen_compose_mask(eq, d) == d


def test_repeated_events_detected_both_en_and_vi() -> None:
    gq_en = build_query_relation_graph("A man jumps over a hurdle. Then he runs. Then he jumps over a hurdle again.")
    rep_en = [e for e in gq_en.edges if e.family == "repeated"]
    assert len(rep_en) >= 1
    assert any(e.dst == 0 and e.src == len(gq_en.events) - 1 for e in rep_en)

    gq_vi = build_query_relation_graph("Người đàn ông mở cửa. Sau đó anh ấy ngồi xuống. Cuối cùng anh ấy mở cửa lần nữa.")
    rep_vi = [e for e in gq_vi.edges if e.family == "repeated"]
    assert len(rep_vi) >= 1
    assert gq_vi.original_text.startswith("Người đàn ông")


def test_simultaneous_and_nested_relations_en_and_vi() -> None:
    gq_en = build_query_relation_graph("While cooking dinner, she answers the phone.")
    temp_en = [e for e in gq_en.edges if e.family == "temporal_allen"]
    assert any(e.rel in ("concurrent_or_overlap", "simultaneous", "during", "contains") for e in temp_en)

    gq_vi = build_query_relation_graph("Trong khi cô gái đang nấu ăn, anh ấy cắt rau.")
    temp_vi = [e for e in gq_vi.edges if e.family == "temporal_allen"]
    assert any(e.rel in ("concurrent_or_overlap", "simultaneous", "during", "contains") for e in temp_vi)
    assert gq_vi.language == "vi"


def test_negation_is_scoped_to_local_clause_not_global() -> None:
    gq = build_query_relation_graph("A man does not open the door. He sits on the sofa.")
    assert len(gq.events) == 2
    assert gq.events[0].polarity == "negative"
    assert gq.events[1].polarity == "positive"
    neg_edges = [e for e in gq.edges if e.family == "negation"]
    assert any(e.src == 0 for e in neg_edges)
    assert not any(e.src == 1 for e in neg_edges)


def test_pronoun_coreference_resolves_unique_and_abstains_when_ambiguous() -> None:
    # Unambiguous single male actor
    gq_ok = build_query_relation_graph("A man stands beside a couch. He lifts a box.")
    coref_ok = [e for e in gq_ok.edges if e.family == "coreference" and e.rel == "same_entity"]
    assert len(coref_ok) >= 1
    assert all(e.constraint_strength == "soft" for e in coref_ok)

    # Ambiguous two male actors: MUST abstain (unknown_identity), NEVER guess
    gq_amb = build_query_relation_graph("A boy pushes another boy. He falls down.")
    coref_amb = [e for e in gq_amb.edges if e.family == "coreference" and e.rel == "same_entity" and e.src == 1 and e.dst == 0]
    assert len(coref_amb) == 0
    assert any("ambiguous_coref" in flag for flag in gq_amb.events[1].uncertainty_flags)


def test_vi_native_discourse_guard_before_translation() -> None:
    gq = build_query_relation_graph("Người phụ nữ không chạy mà đi bộ rồi sau đó mở biển \"SALE 50%\".")
    assert gq.language == "vi"
    assert any('"SALE 50%"' in ev.text for ev in gq.events)
    assert any(ev.polarity == "negative" for ev in gq.events)
    assert gq.provenance["vi_native_parsed"] is True
    assert any(e.family == "temporal_allen" for e in gq.edges)


def test_ov320_all_queries_k_accuracy_and_latency_under_3ms() -> None:
    items = _load_ov320()
    assert len(items) == 320
    k_ok = 0
    latencies_ms: list[float] = []
    for item in items:
        q = item["query"]
        t0 = perf_counter()
        gq = build_query_relation_graph(q)
        latencies_ms.append((perf_counter() - t0) * 1000.0)
        assert gq.original_text == q
        k_pred = len(gq.events)
        if item["expected_k_min"] <= k_pred <= item["expected_k_max"]:
            k_ok += 1
        assert not any(
            gq.temporal_matrix[i][j] == 0
            for i in range(k_pred)
            for j in range(k_pred)
        )
    acc = k_ok / len(items)
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    assert acc >= 0.985, f"OV320 K accuracy too low: {acc:.4f} ({k_ok}/{len(items)})"
    assert mean_ms < 3.0, f"Gq-Lite mean latency {mean_ms:.3f} ms exceeds 3 ms budget"


def test_explicit_vs_inferred_and_hard_vs_soft_flags() -> None:
    gq = build_query_relation_graph("A man enters the room. He sits down. Then he leaves.")
    edges_01 = [e for e in gq.edges if e.family == "temporal_allen" and e.src == 0 and e.dst == 1]
    edges_12 = [e for e in gq.edges if e.family == "temporal_allen" and e.src == 1 and e.dst == 2]
    assert edges_01 and edges_01[0].rel == "precedes_monotonic"
    assert edges_01[0].explicit is False
    assert edges_01[0].constraint_strength == "soft"
    assert edges_12 and edges_12[0].explicit is True
    assert edges_12[0].confidence > edges_01[0].confidence


def test_edge_flip_does_not_corrupt_in_place() -> None:
    gq = build_query_relation_graph("First a man stands up. Then he walks out.")
    orig_rels = [e.rel for e in gq.edges]
    legacy = gq.to_legacy_event_clauses()
    assert [e.rel for e in gq.edges] == orig_rels
    assert len(legacy) == len(gq.events)
