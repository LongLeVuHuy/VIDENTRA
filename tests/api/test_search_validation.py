"""TDD tests for Phase 1.1 API input validation across /v1/search and /v1/search/stream."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from videntra.api.app import create_app


class _TrackingPipeline:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def search_with_metadata(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "moments": [],
            "ranked_videos": [],
            "relation_assessments": [],
            "diagnostics": {},
            "timings": {},
            "query_graph": {"original_query": kwargs.get("query", "")},
            "parser_status": "validated",
        }


@pytest.mark.parametrize(
    "bad_query",
    [
        "",
        "   ",
        "\t\n\r",
        "\u00a0\u2003\u3000",
        " \t \u00a0 \n ",
    ],
)
@pytest.mark.parametrize("endpoint", ["/v1/search", "/v1/search/stream"])
def test_blank_and_whitespace_queries_rejected_422_before_queue(bad_query: str, endpoint: str):
    pipe = _TrackingPipeline()
    app = create_app(pipeline=pipe, snapshot_id="test_val")
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post(
            endpoint,
            json={"query": bad_query, "mode": "accurate", "verify_relations": True},
        )
    assert resp.status_code == 422
    assert len(pipe.calls) == 0


def test_valid_query_preserves_exact_original_query():
    pipe = _TrackingPipeline()
    app = create_app(pipeline=pipe, snapshot_id="test_val")
    original = '  A woman holds a sign reading "BEFORE AND AFTER" then she smiles.  '
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/v1/search",
            json={"query": original, "mode": "accurate", "verify_relations": True},
        )
    assert resp.status_code == 200
    assert len(pipe.calls) == 1
    assert pipe.calls[0]["query"] == original


def test_feedback_blank_query_rejected_422():
    pipe = _TrackingPipeline()
    app = create_app(pipeline=pipe, snapshot_id="test_val")
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/v1/search/feedback",
            json={"query": " \u2000\t ", "positive_video_ids": ["v1"]},
        )
    assert resp.status_code == 422
