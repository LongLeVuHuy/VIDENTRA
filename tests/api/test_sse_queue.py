"""Barrier-based concurrency, cancellation, backpressure (429), and error-release tests for SSE & Search queue."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from typing import Any

from fastapi.testclient import TestClient

from videntra.api.app import StartupState, create_app
from videntra.retrieval.unified_pipeline import RankedMoment


def _make_moment(vid: str, score: float = 0.85) -> RankedMoment:
    return RankedMoment(
        moment_id=f"{vid}_0.0_5.0",
        video_id=vid,
        moment_start_seconds=0.0,
        moment_end_seconds=5.0,
        start_original_frame_index=0,
        end_original_frame_index=4,
        representative_original_frame_index=2,
        representative_timestamp_seconds=2.5,
        ranking_score=score,
        score_type="lean_vpg",
        match_status="matched",
        evidence_frame_indices=(2,),
    )


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_ev = "message"
    for line in raw_text.splitlines():
        if line.startswith("event: "):
            cur_ev = line[len("event: "):].strip()
        elif line.startswith("data: "):
            events.append((cur_ev, json.loads(line[len("data: "):])))
    return events


class _BarrierFakePipeline:
    """Fake pipeline with controllable barriers and concurrency overlap tracking."""

    def __init__(self) -> None:
        self.query_decomposer = None
        self.video_durations = {"v1": 20.0}
        self._lock = threading.Lock()
        self.calls: list[str] = []
        self.active_now = 0
        self.max_concurrent_observed = 0
        self.first_entered = threading.Event()
        self.release_first = threading.Event()
        self.raise_on_queries: set[str] = set()
        self.emit_partial_for: set[str] | None = None

    def search_with_metadata(self, *, snapshot_id: str, query: str, top_k: int = 10, stage_callback=None, **kwargs) -> dict[str, Any]:
        with self._lock:
            self.calls.append(query)
            call_idx = len(self.calls)
            self.active_now += 1
            self.max_concurrent_observed = max(self.max_concurrent_observed, self.active_now)
        try:
            if call_idx == 1:
                self.first_entered.set()
                self.release_first.wait(timeout=5.0)

            if query in self.raise_on_queries:
                raise RuntimeError(f"simulated worker failure for {query}")

            m = _make_moment("v1")
            if stage_callback is not None and (self.emit_partial_for is None or query in self.emit_partial_for):
                stage_callback(
                    "stage1_vpg",
                    {
                        "moments": [m],
                        "timings": {"t_total_ms": 12.0, "inference_ms": 12.0, "lock_wait_ms": 0.0},
                        "diagnostics": {"stage2_retrieval_path": "lean_vpg_cascade_48f"},
                    },
                )
            return {
                "moments": [m],
                "relation_assessments": [],
                "diagnostics": {"lexical_status": "complete", "stage2_retrieval_path": "lean_vpg_cascade_48f"},
                "timings": {"t_total_ms": 20.0, "inference_ms": 20.0, "lock_wait_ms": 0.0},
            }
        finally:
            with self._lock:
                self.active_now -= 1


def test_sse_stream_timings_partial_and_final_only_modes():
    from videntra.api.search import SearchInferenceQueue

    pipe = _BarrierFakePipeline()
    pipe.release_first.set()
    pipe.emit_partial_for = {"has_partial"}
    app = create_app(pipeline=pipe, snapshot_id="snap_t", startup_state=StartupState(initial_status="ready"))
    app.state.search_queue = SearchInferenceQueue(max_concurrency=1, max_pending=4)
    client = TestClient(app)

    r1 = client.post("/v1/search/stream", json={"query": "has_partial", "mode": "fast", "top_k": 5})
    assert r1.status_code == 200
    evs1 = _parse_sse_events(r1.text)
    assert [e for e, _ in evs1] == ["partial", "final"]
    t_final1 = evs1[-1][1]["timings"]
    assert t_final1["first_event_type"] == "partial"
    assert "queue_wait_ms" in t_final1 and "inference_ms" in t_final1 and "ttfr_ms" in t_final1

    r2 = client.post("/v1/search/stream", json={"query": "final_only_q", "mode": "fast", "top_k": 5})
    assert r2.status_code == 200
    evs2 = _parse_sse_events(r2.text)
    assert [e for e, _ in evs2] == ["final"]
    t_final2 = evs2[-1][1]["timings"]
    assert t_final2["first_event_type"] == "final"
    assert t_final2["ttfr_ms"] == t_final2["elapsed_ms"]


def test_sse_queue_full_returns_429_before_sse_headers():
    from videntra.api.search import SearchInferenceQueue

    pipe = _BarrierFakePipeline()
    app = create_app(pipeline=pipe, snapshot_id="snap_q", startup_state=StartupState(initial_status="ready"))
    app.state.search_queue = SearchInferenceQueue(max_concurrency=1, max_pending=1)
    client = TestClient(app)

    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(lambda: client.post("/v1/search/stream", json={"query": "q1", "mode": "fast"}))
        assert pipe.first_entered.wait(timeout=3.0)

        f2 = pool.submit(lambda: client.post("/v1/search/stream", json={"query": "q2_queued", "mode": "fast"}))
        # Wait briefly so q2 enters the pending queue
        deadline = time.perf_counter() + 2.0
        while app.state.search_queue.pending_count < 1 and time.perf_counter() < deadline:
            time.sleep(0.01)

        r3 = client.post("/v1/search/stream", json={"query": "q3_overflow", "mode": "fast"})
        assert r3.status_code == 429
        assert "text/event-stream" not in r3.headers.get("content-type", "")
        assert r3.headers.get("Retry-After") is not None

        # Also /v1/search shares the same finite queue -> rejected with 429 when full
        r4 = client.post("/v1/search", json={"query": "q4_sync_overflow", "mode": "fast"})
        assert r4.status_code == 429

        pipe.release_first.set()
        res1 = f1.result(timeout=5.0)
        res2 = f2.result(timeout=5.0)

    assert res1.status_code == 200 and res2.status_code == 200
    assert pipe.max_concurrent_observed == 1
    ev1 = _parse_sse_events(res1.text)
    ev2 = _parse_sse_events(res2.text)
    assert ev1[-1][1]["request_id"] != ev2[-1][1]["request_id"]
    assert ev2[-1][1]["timings"]["queue_wait_ms"] > 0.0


def test_sse_queue_cancel_while_waiting_skips_execution_and_frees_slot():
    from videntra.api.search import SearchInferenceQueue

    pipe = _BarrierFakePipeline()
    app = create_app(pipeline=pipe, snapshot_id="snap_c", startup_state=StartupState(initial_status="ready"))
    q = SearchInferenceQueue(max_concurrency=1, max_pending=2)
    app.state.search_queue = q
    client = TestClient(app)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(lambda: client.post("/v1/search/stream", json={"query": "holder", "mode": "fast"}))
        assert pipe.first_entered.wait(timeout=3.0)

        # Acquire and cancel a queued ticket directly as happens on client disconnect before turn
        t_waiter = q.acquire_ticket()
        assert q.pending_count == 1
        q.cancel(t_waiter)
        acquired, _ = q.wait_for_turn(t_waiter)
        assert acquired is False
        assert q.pending_count == 0

        pipe.release_first.set()
        res1 = f1.result(timeout=5.0)
    assert res1.status_code == 200

    # Slot is cleanly freed for subsequent /v1/search and /v1/search/stream calls
    r_sync = client.post("/v1/search", json={"query": "after_cancel", "mode": "fast"})
    assert r_sync.status_code == 200
    assert pipe.calls == ["holder", "after_cancel"]


def test_sse_queue_releases_slot_on_worker_error_and_serializes_sync_endpoint():
    from videntra.api.search import SearchInferenceQueue

    pipe = _BarrierFakePipeline()
    pipe.release_first.set()
    pipe.raise_on_queries = {"boom"}
    app = create_app(pipeline=pipe, snapshot_id="snap_err", startup_state=StartupState(initial_status="ready"))
    app.state.search_queue = SearchInferenceQueue(max_concurrency=1, max_pending=4)
    client = TestClient(app)

    r_ok0 = client.post("/v1/search/stream", json={"query": "ok_first", "mode": "fast"})
    assert r_ok0.status_code == 200

    r_err = client.post("/v1/search/stream", json={"query": "boom", "mode": "fast"})
    assert r_err.status_code == 200
    evs_err = _parse_sse_events(r_err.text)
    assert evs_err[-1][0] == "error"

    # Next request on /v1/search (regular endpoint) must still acquire the freed slot and succeed
    r_after = client.post("/v1/search", json={"query": "sync_after_err", "mode": "fast"})
    assert r_after.status_code == 200
    assert r_after.json()["status"] == "complete"
    assert r_after.json()["timings"]["first_event_type"] == "final"
    assert app.state.search_queue.active_count == 0
    assert app.state.search_queue.pending_count == 0


def test_real_uvicorn_sse_disconnect_before_turn_cancels_queued_request_while_holder_blocked():
    """Real HTTP socket close before first SSE event must cancel queued B while A is still blocked."""
    import socket
    import httpx
    import uvicorn
    from videntra.api.search import SearchInferenceQueue

    pipe = _BarrierFakePipeline()
    app = create_app(pipeline=pipe, snapshot_id="snap_real_cancel", startup_state=StartupState(initial_status="ready"))
    sq = SearchInferenceQueue(max_concurrency=1, max_pending=4)
    app.state.search_queue = sq

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
    server = uvicorn.Server(cfg)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    base_url = f"http://127.0.0.1:{port}"
    ready = False
    for _ in range(100):
        try:
            if httpx.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.05)
    assert ready, "Uvicorn loopback server failed to start"

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            # 1. Hold slot with request A
            fut_a = pool.submit(
                lambda: httpx.post(
                    f"{base_url}/v1/search/stream",
                    json={"query": "query_A", "mode": "fast", "top_k": 5},
                    timeout=15.0,
                )
            )
            assert pipe.first_entered.wait(timeout=4.0)
            assert sq.active_count == 1

            # 2. Send request B over raw HTTP socket, read response headers/queued preamble, then close before any data event
            body_b = json.dumps({"query": "query_B_disconnect", "mode": "fast", "top_k": 5}).encode("utf-8")
            raw_req = (
                f"POST /v1/search/stream HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body_b)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + body_b

            sock = socket.create_connection(("127.0.0.1", port), timeout=4.0)
            sock.sendall(raw_req)

            # Wait until B is queued on the server and HTTP 200 headers arrive
            buf = b""
            deadline_q = time.perf_counter() + 3.0
            while time.perf_counter() < deadline_q:
                try:
                    chunk = sock.recv(4096)
                    if chunk:
                        buf += chunk
                except socket.timeout:
                    pass
                if b"200 OK" in buf and sq.pending_count >= 1:
                    break
                time.sleep(0.01)

            assert b"200 OK" in buf
            assert b"event: final" not in buf and b"event: partial" not in buf
            assert sq.pending_count == 1

            # 3. Close B's TCP socket BEFORE releasing A; pending_count must drop to 0 while A stays blocked!
            sock.close()
            deadline_cancel = time.perf_counter() + 2.5
            while sq.pending_count > 0 and time.perf_counter() < deadline_cancel:
                time.sleep(0.02)

            assert sq.pending_count == 0, f"Cancelled client B remained pending while A was blocked (pending={sq.pending_count})"
            assert sq.active_count == 1

            # 4. Release A, verify A finishes and C runs cleanly while B never entered pipeline
            pipe.release_first.set()
            resp_a = fut_a.result(timeout=8.0)
            assert resp_a.status_code == 200

            resp_c = httpx.post(
                f"{base_url}/v1/search/stream",
                json={"query": "query_C", "mode": "fast", "top_k": 5},
                timeout=8.0,
            )
            assert resp_c.status_code == 200

        assert pipe.calls == ["query_A", "query_C"]
        assert sq.active_count == 0
        assert sq.pending_count == 0
    finally:
        pipe.release_first.set()
        server.should_exit = True
        srv_thread.join(timeout=3.0)


def test_search_queue_cancel_vs_grant_race_releases_slot_once():
    """Cancelling a ticket right after slot grant must release the slot cleanly to the next waiter."""
    from videntra.api.search import SearchInferenceQueue

    sq = SearchInferenceQueue(max_concurrency=1, max_pending=2)
    t1 = sq.acquire_ticket()
    ok1, _ = sq.wait_for_turn(t1)
    assert ok1 is True and sq.active_count == 1

    t2 = sq.acquire_ticket()
    t3 = sq.acquire_ticket()
    assert sq.pending_count == 2

    # Release t1 -> promotes t2 (t2.granted=True); immediately cancel t2 before t2 calls wait_for_turn
    sq.release(t1)
    assert t2.granted is True
    sq.cancel(t2)

    ok2, _ = sq.wait_for_turn(t2)
    assert ok2 is False
    # Slot must immediately promote t3 cleanly without double-decrement or leak
    ok3, _ = sq.wait_for_turn(t3)
    assert ok3 is True
    assert sq.active_count == 1
    assert sq.pending_count == 0

    sq.release(t3)
    assert sq.active_count == 0