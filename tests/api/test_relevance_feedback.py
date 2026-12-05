"""TDD tests for /v1/search/feedback and SearchRequest diversity_lambda / translate_vi."""
from __future__ import annotations

from fastapi.testclient import TestClient

from videntra.api.app import create_app


class _FakePipeline:
    def __init__(self) -> None:
        self.db_conn = None
        self.last_calls: list[dict] = []

    def apply_relevance_feedback(
        self,
        *,
        query: str,
        positive_video_ids: list[str],
        negative_video_ids: list[str],
        candidate_video_ids: list[str] | None = None,
        top_k: int = 10,
        diversity_lambda: float | None = None,
    ) -> dict:
        self.last_calls.append({
            "query": query,
            "positive_video_ids": positive_video_ids,
            "negative_video_ids": negative_video_ids,
            "top_k": top_k,
            "diversity_lambda": diversity_lambda,
        })
        ordered = list(positive_video_ids) + [
            v for v in (candidate_video_ids or ["v1", "v2", "v3"])
            if v not in set(positive_video_ids) and v not in set(negative_video_ids)
        ]
        results = [
            {
                "moment_id": f"{v}_0_10",
                "video_id": v,
                "moment_start_seconds": 0.0,
                "moment_end_seconds": 10.0,
                "representative_timestamp_seconds": 5.0,
                "ranking_score": round(1.0 - 0.1 * idx, 4),
                "score_type": "rocchio_bayesian_feedback",
                "match_status": "feedback_reranked",
                "event_spans": [],
            }
            for idx, v in enumerate(ordered[:top_k])
        ]
        return {
            "results": results,
            "latency_ms": 1.8,
            "positive_count": len(positive_video_ids),
            "negative_count": len(negative_video_ids),
        }


def test_search_request_supports_diversity_lambda_and_translate_vi() -> None:
    from videntra.api.search import SearchRequest

    req = SearchRequest(query="một người đàn ông nấu ăn", diversity_lambda=0.80, translate_vi=True)
    assert req.diversity_lambda == 0.80
    assert req.translate_vi is True


def test_search_feedback_endpoint_reranks_fast() -> None:
    pipe = _FakePipeline()
    app = create_app(pipeline=pipe, snapshot_id="snap_rf")
    client = TestClient(app)

    resp = client.post(
        "/v1/search/feedback",
        json={
            "query": "a man chops vegetables",
            "positive_video_ids": ["v2"],
            "negative_video_ids": ["v1"],
            "candidate_video_ids": ["v1", "v2", "v3"],
            "top_k": 5,
            "diversity_lambda": 0.85,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["results"][0]["video_id"] == "v2"
    assert all(r["video_id"] != "v1" for r in body["results"])
    assert body["latency_ms"] < 50.0
    assert pipe.last_calls[-1]["positive_video_ids"] == ["v2"]
