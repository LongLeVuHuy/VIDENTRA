"""Regression tests for P0-01: Evidence verification independence from top_k, literal scope, and HTTP/SSE parity."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient

from videntra.api.app import create_app
from videntra.retrieval.lexical_evidence import verify_literal_evidence
from videntra.retrieval.pipeline_factory import build_unified_pipeline, resolve_unified_pipeline_config
from videntra.retrieval.visual import RankedMoment


def _make_evidence_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("CREATE TABLE Videos (video_id TEXT PRIMARY KEY, dataset TEXT, duration_ms INTEGER)")
    conn.execute(
        "CREATE TABLE KeyframeMap (faiss_id INTEGER PRIMARY KEY, video_id TEXT, pts_time REAL, source_frame_index INTEGER, keyframe_path TEXT)"
    )
    conn.execute(
        "CREATE TABLE OCRObservations (observation_id TEXT PRIMARY KEY, video_id TEXT, raw_text TEXT, normalized_text TEXT, model_id TEXT, timestamp_ms REAL, confidence REAL)"
    )
    conn.execute(
        "CREATE TABLE ASRSegments (segment_id TEXT PRIMARY KEY, video_id TEXT, raw_text TEXT, normalized_text TEXT, model_id TEXT, start_ms REAL, end_ms REAL, speaker TEXT)"
    )
    conn.execute("INSERT INTO Videos VALUES ('vid_top', 'test', 30000), ('vid_other', 'test', 30000)")
    conn.execute(
        "INSERT INTO KeyframeMap VALUES (0, 'vid_top', 5.0, 5, 'vid_top_0.jpg'), (1, 'vid_other', 5.0, 5, 'vid_other_0.jpg')"
    )
    conn.execute(
        "INSERT INTO OCRObservations VALUES ('o1', 'vid_top', 'EXIT 42', 'exit 42', 'rapidocr', 5000.0, 0.95)"
    )
    conn.execute(
        "INSERT INTO OCRObservations VALUES ('o2', 'vid_other', 'SECRET99', 'secret99', 'rapidocr', 5000.0, 0.95)"
    )
    conn.execute(
        "INSERT INTO OCRObservations VALUES ('o3', 'vid_top', 'OUTSIDE_SPAN_SIGN', 'outside_span_sign', 'rapidocr', 25000.0, 0.95)"
    )
    conn.execute(
        "INSERT INTO ASRSegments VALUES ('a1', 'vid_top', 'Hello Alice welcome', 'hello alice welcome', 'whisper', 4000.0, 7000.0, 'Bob')"
    )
    conn.commit()
    return conn


def test_verify_literal_evidence_video_scope_and_modality(tmp_path: Path) -> None:
    conn = _make_evidence_db(tmp_path / "ev.db")
    try:
        # 1. Missing literal
        r_miss = verify_literal_evidence(conn, "vid_top", ["MISSING_TOKEN_99"], start_ms=2000.0, end_ms=8000.0, modality="ocr")
        assert r_miss["verified_all"] is False
        assert r_miss["matched_in_video"] is False
        assert r_miss["matched_in_scope"] is False

        # 2. Matching OCR literal on vid_top inside temporal scope [2s, 8s]
        r_ok = verify_literal_evidence(conn, "vid_top", ["EXIT 42"], start_ms=2000.0, end_ms=8000.0, modality="ocr")
        assert r_ok["verified_all"] is True
        assert r_ok["matched_in_video"] is True
        assert r_ok["matched_in_scope"] is True

        # 3. Literal exists only on a different video
        r_other = verify_literal_evidence(conn, "vid_top", ["SECRET99"], start_ms=2000.0, end_ms=8000.0, modality="ocr")
        assert r_other["verified_all"] is False
        assert r_other["matched_in_video"] is False

        # 4. Literal exists on vid_top at 25s, outside predicted scope [2s, 8s]
        r_out = verify_literal_evidence(conn, "vid_top", ["OUTSIDE_SPAN_SIGN"], start_ms=2000.0, end_ms=8000.0, modality="ocr")
        assert r_out["matched_in_video"] is True
        assert r_out["matched_in_scope"] is False

        # 5. Missing ASR literal & matching ASR literal
        r_asr_miss = verify_literal_evidence(conn, "vid_top", ["NEVER_SPOKEN_XYZ"], start_ms=2000.0, end_ms=8000.0, modality="asr")
        assert r_asr_miss["verified_all"] is False
        r_asr_ok = verify_literal_evidence(conn, "vid_top", ["Hello Alice"], start_ms=2000.0, end_ms=8000.0, modality="asr")
        assert r_asr_ok["verified_all"] is True
        assert r_asr_ok["matched_in_scope"] is True

        # 6. Wrong ASR speaker when explicit speaker metadata contradicts query
        r_spk_wrong = verify_literal_evidence(
            conn, "vid_top", ["Hello Alice"], start_ms=2000.0, end_ms=8000.0, modality="asr", expected_speaker="Alice"
        )
        assert r_spk_wrong["verified_all"] is False
        assert r_spk_wrong["speaker_mismatch"] is True
    finally:
        conn.close()


class _FixedPoolMockPipeline:
    """Mock pipeline exposing fixed candidate pool diagnostics independent of top_k."""

    def __init__(self, db_conn: sqlite3.Connection, *, raw_visual_top1: float = 0.1453, boost_vids: tuple[str, ...] = ()) -> None:
        self.db_conn = db_conn
        self.video_durations = {"vid_top": 30.0, "vid_other": 30.0, "vid_c": 30.0, "vid_d": 30.0, "vid_e": 30.0}
        self._raw_top1 = raw_visual_top1
        self._boost_vids = list(boost_vids)

    def search_with_metadata(self, *, snapshot_id: str, verify_relations: bool = False, rerank_with_relations: bool = False, **kwargs):
        top_k = int(kwargs.get("top_k", 5))
        query = str(kwargs.get("query", ""))
        pool_vids = ["vid_top", "vid_other", "vid_c", "vid_d", "vid_e"]
        pool_scores = [1.112, 0.798, 0.740, 0.710, 0.680]
        pool_raw = [self._raw_top1, 0.062, 0.055, 0.050, 0.045]
        moments = [
            RankedMoment(
                moment_id=f"{vid}_5.0",
                video_id=vid,
                moment_start_seconds=2.0,
                moment_end_seconds=8.0,
                start_original_frame_index=2,
                end_original_frame_index=8,
                representative_original_frame_index=5,
                representative_timestamp_seconds=5.0,
                ranking_score=sc,
                match_status="visual",
                event_spans=({"clause_id": "e0", "start_sec": 2.0, "end_sec": 8.0, "score": 0.90},),
            )
            for vid, sc in zip(pool_vids, pool_scores)
        ]
        sliced = moments[:top_k]
        if kwargs.get("stage_callback") is not None:
            kwargs["stage_callback"]("stage1_vpg", {
                "moments": sliced,
                "timings": {"t_total_ms": 5.0},
                "diagnostics": {
                    "original_query": query,
                    "evidence_pool_scores": pool_scores,
                    "evidence_pool_raw_visual_scores": pool_raw,
                    "evidence_pool_video_ids": pool_vids,
                    "top_raw_visual_scores": dict(zip(pool_vids, pool_raw)),
                    "lexical_lean": {"boosted_vids": self._boost_vids},
                },
                "query_graph": None,
                "parser_status": "validated",
            })
        return {
            "snapshot_id": snapshot_id,
            "moments": sliced,
            "ranked_moments": sliced,
            "ranked_videos": sliced,
            "timings": {"t_total_ms": 10.0},
            "diagnostics": {
                "original_query": query,
                "evidence_pool_scores": pool_scores,
                "evidence_pool_raw_visual_scores": pool_raw,
                "evidence_pool_video_ids": pool_vids,
                "top_raw_visual_scores": dict(zip(pool_vids, pool_raw)),
                "lexical_lean": {"boosted_vids": self._boost_vids},
                "union_candidate_ids": pool_vids,
            },
            "query_graph": None,
            "parser_status": "validated",
            "relation_assessments": [{"status": "unknown", "structural_score": 0.0, "unresolved_predicates": [], "predicates": {}, "evidence": []} for _ in sliced],
        }


@pytest.mark.parametrize(
    "query,raw_top1,boost,exp_status,exp_verified",
    [
        ('The exact text "NO_SUCH_LIT_999" flashes on a wall.', 0.25, ("vid_top",), "unknown", False),
        ('The exact text "EXIT 42" flashes on a wall.', 0.25, (), "supported", True),
        ('The exact text "SECRET99" flashes on a wall.', 0.25, (), "unknown", False),
        ('The exact text "OUTSIDE_SPAN_SIGN" flashes on a wall.', 0.25, (), "unknown", False),
        ('The speaker says "UNSPOKEN_LINE_888" clearly.', 0.25, (), "unknown", False),
        ("A purple creature plays a crystal instrument on Neptune.", 0.0745, (), "unknown", False),
        ("An ambiguous blurry scene with no clear target.", 0.11, (), "unknown", False),
        ("A man is not wearing any hat in an empty room.", 0.12, (), "unknown", False),
    ],
)
def test_p0_01_topk_invariance_and_http_sse_parity(
    tmp_path: Path, query: str, raw_top1: float, boost: tuple[str, ...], exp_status: str, exp_verified: bool
) -> None:
    conn = _make_evidence_db(tmp_path / "ev_api.db")
    try:
        pipe = _FixedPoolMockPipeline(conn, raw_visual_top1=raw_top1, boost_vids=boost)
        app = create_app(pipeline=pipe, snapshot_id="p0_01_snap")
        seen_assessments = []
        with TestClient(app) as client:
            for k in (1, 5, 10, 20):
                r_http = client.post("/v1/search", json={"query": query, "mode": "accurate", "top_k": k, "verify_relations": True})
                assert r_http.status_code == 200
                ev_http = r_http.json()["evidence_assessment"]
                assert ev_http["evidence_status"] == exp_status
                assert ev_http["evidence_verified"] is exp_verified
                seen_assessments.append((ev_http["evidence_status"], ev_http["evidence_verified"], ev_http["signals"]))

                r_sse = client.post("/v1/search/stream", json={"query": query, "mode": "accurate", "top_k": k, "verify_relations": True})
                assert r_sse.status_code == 200
                data_lines = [ln for ln in r_sse.text.splitlines() if ln.startswith("data: ")]
                ev_sse = json.loads(data_lines[-1][6:])["evidence_assessment"]
                assert ev_sse["evidence_status"] == ev_http["evidence_status"]
                assert ev_sse["evidence_verified"] is ev_http["evidence_verified"]
                assert ev_sse["signals"] == ev_http["signals"]
        for item in seen_assessments[1:]:
            assert item == seen_assessments[0]
    finally:
        conn.close()
