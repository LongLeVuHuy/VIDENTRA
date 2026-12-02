"""TDD unit tests for the DMR-JRG baseline adapter (`src/videntra/evaluation/dmr_jrg_adapter.py`)."""
from __future__ import annotations

import numpy as np
import pytest

from videntra.evaluation.dmr_jrg_adapter import (
    build_dmr_jrg_prediction_entry,
    chunk_clauses_for_dmr_jrg,
    extract_top1_span_seconds,
    map_cell_indices_to_seconds,
    rank_gallery_by_similarity,
)
from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain


def test_map_cell_indices_to_seconds_exact_units_and_bounds():
    s, e = map_cell_indices_to_seconds(0, 7, num_clips=32, duration_sec=64.0)
    assert s == pytest.approx(0.0, abs=1e-6)
    assert e == pytest.approx(16.0, abs=1e-6)

    # Full-video diagonal cell (31, 31) and swapped invalid indices
    s2, e2 = map_cell_indices_to_seconds(31, 31, num_clips=32, duration_sec=64.0)
    assert s2 == pytest.approx(62.0, abs=1e-6)
    assert e2 == pytest.approx(64.0, abs=1e-6)

    s3, e3 = map_cell_indices_to_seconds(10, 5, num_clips=32, duration_sec=64.0)
    assert 0.0 <= s3 < e3 <= 64.0


def test_extract_top1_span_seconds_respects_upper_triangular_mask():
    score_map = np.full((32, 32), -10.0, dtype=np.float32)
    mask = np.triu(np.ones((32, 32), dtype=np.float32), k=0)
    # Put spurious high score below diagonal (invalid start > end), should be ignored
    score_map[12, 4] = 999.0
    score_map[4, 15] = 0.95
    s, e, sc = extract_top1_span_seconds(score_map, mask, duration_sec=32.0)
    assert s == pytest.approx(4.0, abs=1e-5)
    assert e == pytest.approx(16.0, abs=1e-5)
    assert sc == pytest.approx(0.95, abs=1e-5)


def test_chunk_clauses_preserves_order_and_all_clause_ids_for_k_gt_8():
    clauses = [{"clause_id": f"e{i}", "text": f"action step {i}"} for i in range(11)]
    chunks = chunk_clauses_for_dmr_jrg(clauses, max_sentences=8)
    assert len(chunks) == 2
    assert len(chunks[0]) == 8
    assert len(chunks[1]) == 3
    flattened_ids = [c["clause_id"] for ch in chunks for c in ch]
    assert flattened_ids == [f"e{i}" for i in range(11)]


def test_rank_gallery_by_similarity_no_leakage_and_handles_missing_features():
    sims = np.asarray([0.1, -999.0, 0.85, 0.42], dtype=np.float32)
    gallery_ids = ["vid_a", "vid_missing", "vid_b", "vid_c"]
    valid_mask = np.asarray([True, False, True, True], dtype=bool)
    ranked = rank_gallery_by_similarity(sims, gallery_ids, valid_mask=valid_mask, top_k=3)
    assert [r[0] for r in ranked] == ["vid_b", "vid_c", "vid_a"]
    assert "vid_missing" not in [r[0] for r in ranked]


def test_build_dmr_jrg_prediction_entry_integrates_with_videntra_evaluator():
    locked_queries = [
        {
            "query_id": "q_ok",
            "video_id": "v_target",
            "source_group_id": "v_target",
            "events": [
                {"clause_id": "e0", "start_sec": 0.0, "end_sec": 10.0, "text": "first"},
                {"clause_id": "e1", "start_sec": 10.0, "end_sec": 20.0, "text": "second"},
                {"clause_id": "e2", "start_sec": 20.0, "end_sec": 30.0, "text": "third"},
            ],
        },
        {
            "query_id": "q_missing_feat",
            "video_id": "v_missing",
            "source_group_id": "v_missing",
            "events": [
                {"clause_id": "e0", "start_sec": 0.0, "end_sec": 10.0, "text": "a"},
                {"clause_id": "e1", "start_sec": 10.0, "end_sec": 20.0, "text": "b"},
            ],
        },
    ]
    spans_q1 = [
        {"clause_id": "e0", "start_sec": 0.0, "end_sec": 10.0, "score": 0.9, "status": "supported"},
        {"clause_id": "e1", "start_sec": 10.0, "end_sec": 20.0, "score": 0.8, "status": "supported"},
        {"clause_id": "e2", "start_sec": 20.0, "end_sec": 30.0, "score": 0.7, "status": "supported"},
    ]
    preds = {
        "q_ok": build_dmr_jrg_prediction_entry(
            ranked_videos=[("v_target", 0.91), ("v_other", 0.22)],
            spans_by_video={"v_target": spans_q1},
        ),
        "q_missing_feat": build_dmr_jrg_prediction_entry(
            ranked_videos=[("v_other", 0.20)],
            spans_by_video={"v_other": []},
        ),
    }
    res = evaluate_activitynet_full_chain(
        locked_queries,
        preds,
        indexed_video_ids={"v_target", "v_other", "v_missing"},
        tiou_threshold=0.5,
    )
    # Fixed denominator = 2 (missing C3D video kept in denominator -> 1/2 = 0.5)
    assert res["total_queries"] == 2
    assert res["full_chain_hit_at_1"] == pytest.approx(0.5)
    assert res["video_hit_at_1"] == pytest.approx(0.5) if "video_hit_at_1" in res else True
