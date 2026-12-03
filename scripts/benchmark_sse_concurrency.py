"""Real HTTP SSE Concurrency Benchmark (1, 2, 4 concurrent clients) on RTX 3060 6GB."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import torch
import uvicorn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.api.app import StartupState, create_app
from videntra.cli import _build_unified_serve_pipeline, _resolve_unified_serve_runtime
from videntra.evaluation.receipts import (
    assert_receipt_path_available,
    collect_provenance,
    default_unique_receipt_path,
    write_json_exclusive,
)


QUERIES_8: list[dict[str, str]] = [
    {"id": "q1_punct", "query": "A man is standing behind a couch, wearing a protective head covering. He is covering a couch with plastic, and tapes it in place. He speaks to the camera about what he did a little longer."},
    {"id": "q2_runon", "query": "a woman walks into a kitchen picks up a pan and starts cooking"},
    {"id": "q3_punct", "query": "People are playing soccer in an indoor soccer arena. Two of the men hug on the court. A person kicks a ball into the goal."},
    {"id": "q4_runon", "query": "a boy eats a thin waffle then an older woman drinks water from a glass and finally a boy eats milkshake"},
    {"id": "q5_punct", "query": "A man wearing a green outfit is leading a camel. Two people are sitting on top of the camel. A man is walking next to the camel."},
    {"id": "q6_punct", "query": "A woman is sitting on a mat on the floor. A man is talking about how to use a bowflex. She lies down, doing sit ups as he continues to talk."},
    {"id": "q7_runon", "query": "people ride a raft down a river with a kayaker beside them then float into the rapids"},
    {"id": "q8_punct", "query": "A man fills a hookah with water and sets it on a table. He puts tobacco in a device and covers it with tin foil. He takes a smoke off the hookah."},
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pct(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def _clear_query_caches(pipeline: Any, online_enc: Any) -> None:
    if online_enc is not None:
        online_enc._cache.clear()
        online_enc.cache_hits = 0
        online_enc.cache_misses = 0
    dec = getattr(pipeline, "query_decomposer", None)
    if dec is not None:
        if hasattr(dec, "_ram_cache"):
            dec._ram_cache.clear()
        if hasattr(dec, "_stats"):
            for k in ("cache_hits", "cache_misses", "llm_live_calls", "rule_tier_count", "fallback_count"):
                if k in dec._stats:
                    dec._stats[k] = 0
    vlm = getattr(pipeline, "vlm_reranker", None)
    if vlm is not None:
        if hasattr(vlm, "_pair_cache"):
            vlm._pair_cache.clear()
        if hasattr(vlm, "_storyboard_cache"):
            vlm._storyboard_cache.clear()


def _cache_snapshot(pipeline: Any, online_enc: Any) -> dict[str, Any]:
    dec = getattr(pipeline, "query_decomposer", None)
    return {
        "sig400_cache_hits": int(getattr(online_enc, "cache_hits", 0)) if online_enc else 0,
        "sig400_cache_misses": int(getattr(online_enc, "cache_misses", 0)) if online_enc else 0,
        "decomposer_stats": dict(dec.get_stats()) if (dec is not None and hasattr(dec, "get_stats")) else {},
    }


def _send_sse_request(base_url: str, query_text: str, *, timeout_s: float = 120.0) -> dict[str, Any]:
    t_req0 = time.perf_counter()
    events: list[tuple[str, float, dict[str, Any]]] = []
    http_status = 0
    try:
        with httpx.Client(timeout=timeout_s) as client:
            with client.stream(
                "POST",
                f"{base_url}/v1/search/stream",
                json={"query": query_text, "top_k": 10, "mode": "accurate", "lean_vpg": True},
            ) as resp:
                http_status = int(resp.status_code)
                if http_status != 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    return {
                        "http_status": http_status,
                        "status": "rejected",
                        "client_e2e_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                        "detail": body[:200],
                    }
                cur_event = "message"
                for line in resp.iter_lines():
                    if line.startswith("event: "):
                        cur_event = line[len("event: "):].strip()
                    elif line.startswith("data: "):
                        dt_ms = (time.perf_counter() - t_req0) * 1000.0
                        payload = json.loads(line[len("data: "):])
                        events.append((cur_event, dt_ms, payload))
    except Exception as exc:
        return {
            "http_status": http_status,
            "status": "error",
            "error": str(exc),
            "client_e2e_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
        }

    client_e2e_ms = round((time.perf_counter() - t_req0) * 1000.0, 2)
    if not events:
        return {"http_status": http_status, "status": "empty_stream", "client_e2e_ms": client_e2e_ms}

    first_ev, first_ms, _ = events[0]
    last_ev, last_ms, last_payload = events[-1]
    timings = last_payload.get("timings") or {}
    return {
        "http_status": http_status,
        "status": "ok" if last_ev == "final" else f"ended_{last_ev}",
        "request_id": last_payload.get("request_id"),
        "events_seen": [ev for ev, _, _ in events],
        "first_event_type": timings.get("first_event_type") or first_ev,
        "client_ttfr_ms": round(first_ms, 2),
        "client_e2e_ms": client_e2e_ms,
        "server_ttfr_ms": timings.get("ttfr_ms"),
        "server_elapsed_ms": timings.get("elapsed_ms"),
        "queue_wait_ms": float(timings.get("queue_wait_ms", timings.get("lock_wait_ms", 0.0))),
        "lock_wait_ms": float(timings.get("lock_wait_ms", 0.0)),
        "inference_ms": float(timings.get("inference_ms", timings.get("t_total_ms", 0.0))),
    }


def _run_overload_and_cancel_checks(base_url: str, port: int, search_queue: Any) -> dict[str, Any]:
    """Send real TCP disconnect before first SSE event while holder blocked, plus burst > max_pending for 429s."""
    cancel_result: dict[str, Any] = {}
    q_hold = QUERIES_8[0]["query"]
    q_disc = QUERIES_8[1]["query"]
    cancelled_before = int(getattr(search_queue, "cancelled_while_waiting_count", 0)) if search_queue is not None else 0

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_hold = pool.submit(_send_sse_request, base_url, q_hold)
        deadline_active = time.perf_counter() + 5.0
        while search_queue is not None and int(getattr(search_queue, "active_count", 0)) < 1 and time.perf_counter() < deadline_active:
            time.sleep(0.01)

        t_c0 = time.perf_counter()
        raw_body = json.dumps({"query": q_disc, "top_k": 5, "mode": "accurate"}).encode("utf-8")
        raw_req = (
            f"POST /v1/search/stream HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(raw_body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + raw_body
        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        sock.sendall(raw_req)
        buf = b""
        deadline_q = time.perf_counter() + 3.0
        while time.perf_counter() < deadline_q:
            try:
                chunk = sock.recv(4096)
                if chunk:
                    buf += chunk
            except socket.timeout:
                pass
            if b"200 OK" in buf and (search_queue is None or int(getattr(search_queue, "pending_count", 0)) >= 1):
                break
            time.sleep(0.01)
        pending_before_close = int(getattr(search_queue, "pending_count", 0)) if search_queue is not None else 0
        sock.close()

        deadline_drop = time.perf_counter() + 2.5
        while search_queue is not None and int(getattr(search_queue, "pending_count", 0)) > 0 and time.perf_counter() < deadline_drop:
            time.sleep(0.02)
        pending_after_close = int(getattr(search_queue, "pending_count", 0)) if search_queue is not None else 0
        active_during_cancel = int(getattr(search_queue, "active_count", 0)) if search_queue is not None else 0
        cancelled_after = int(getattr(search_queue, "cancelled_while_waiting_count", 0)) if search_queue is not None else 0

        hold_res = f_hold.result()
        cancel_result = {
            "http_200_before_close": b"200 OK" in buf,
            "data_event_before_close": (b"event: final" in buf or b"event: partial" in buf),
            "pending_before_close": pending_before_close,
            "pending_after_close": pending_after_close,
            "active_during_cancel": active_during_cancel,
            "cancelled_before_inference_delta": cancelled_after - cancelled_before,
            "client_elapsed_ms": round((time.perf_counter() - t_c0) * 1000.0, 2),
            "companion_status": hold_res.get("status"),
        }

    # 2. Burst of 12 concurrent requests to test finite queue 429 rejection (when max_pending < 11)
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_send_sse_request, base_url, QUERIES_8[i % len(QUERIES_8)]["query"]) for i in range(12)]
        burst_rows = [f.result() for f in futs]
    ok_n = sum(1 for r in burst_rows if r.get("status") == "ok")
    rej_n = sum(1 for r in burst_rows if r.get("http_status") == 429)
    return {
        "cancel_check": cancel_result,
        "burst_12": {
            "total": len(burst_rows),
            "succeeded": ok_n,
            "rejected_429": rej_n,
            "other_errors": len(burst_rows) - ok_n - rej_n,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark real HTTP SSE concurrency (1, 2, 4) on RTX 3060")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--max-pending", type=int, default=8, help="Queue max_pending (>0 configures SearchInferenceQueue)")
    parser.add_argument("--test-overload-cancel", action="store_true")
    args = parser.parse_args()

    out_path = assert_receipt_path_available(
        Path(args.out_json) if args.out_json else default_unique_receipt_path("sse_queued")
    )

    serve_args = SimpleNamespace(
        db_path=None,
        faiss_path=None,
        model_path=None,
        grounder_dir=None,
        multibackbone_features_dir=None,
        multibackbone_dense128_dir=None,
        lean_vpg_cascade=True,
        coarse_to_fine_top_k=5,
        span2d_mode="gated",
        span2d_gain_thresh=0.2,
        span2d_blend=1.0,
        c2f_multiscale_fusion=False,
        vlm_refine_weakest=False,
        preload_all=True,
        llm_quant="auto",
        rules_only=False,
        vlm_rerank=True,
    )
    rt = _resolve_unified_serve_runtime(serve_args, "cuda")
    t_boot0 = time.perf_counter()
    pipeline, online_mb_enc, lean_flag = _build_unified_serve_pipeline(serve_args, "cuda", rt)
    pipeline.encode_texts(["boot warmup"])
    if lean_flag:
        pipeline._ensure_grounder_v2()
        pipeline._ensure_multibackbone_store()
        if pipeline.multibackbone_dense128_dir is not None:
            pipeline._ensure_multibackbone_dense128_store()
    if online_mb_enc is not None:
        online_mb_enc._ensure_sig400_loaded()
    if pipeline.query_decomposer is not None:
        pipeline.query_decomposer.preload()
    if pipeline.vlm_reranker is not None:
        pipeline.vlm_reranker.preload()
    boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 2)
    boot_vram_alloc = round(torch.cuda.memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0

    app = create_app(
        pipeline=pipeline,
        snapshot_id="sse_bench_20261203",
        startup_state=StartupState(initial_status="ready"),
    )
    if args.max_pending > 0:
        from videntra.api.search import SearchInferenceQueue
        app.state.search_queue = SearchInferenceQueue(max_concurrency=1, max_pending=args.max_pending)

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(cfg)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()
    for _ in range(100):
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.05)

    try:
        # 1. Cold start (first real request after boot)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
        cold_res = _send_sse_request(base_url, QUERIES_8[0]["query"])
        cold_vram = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
        print(f"[cold_start] status={cold_res.get('status')} first={cold_res.get('first_event_type')} ttfr={cold_res.get('client_ttfr_ms')}ms e2e={cold_res.get('client_e2e_ms')}ms vram={cold_vram}MiB", flush=True)

        # 2. Warmup
        _ = _send_sse_request(base_url, QUERIES_8[1]["query"])

        # 3. Concurrency 1, 2, 4 over the same 8 queries
        tiers: dict[str, Any] = {}
        for conc in (1, 2, 4):
            _clear_query_caches(pipeline, online_mb_enc)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(0)
            t_tier0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=conc) as pool:
                rows = list(pool.map(lambda q: _send_sse_request(base_url, q["query"]), QUERIES_8))
            tier_wall_ms = round((time.perf_counter() - t_tier0) * 1000.0, 2)
            peak_alloc = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
            peak_res = round(torch.cuda.max_memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0

            ok_rows = [r for r in rows if r.get("status") == "ok"]
            unique_rids = len({r.get("request_id") for r in ok_rows if r.get("request_id")})
            first_types: dict[str, int] = {}
            for r in ok_rows:
                ft = str(r.get("first_event_type") or "unknown")
                first_types[ft] = first_types.get(ft, 0) + 1

            summary = {
                "concurrency": conc,
                "n_requests": len(rows),
                "succeeded": len(ok_rows),
                "rejected_429": sum(1 for r in rows if r.get("http_status") == 429),
                "failed_or_cancelled": sum(1 for r in rows if r.get("status") != "ok" and r.get("http_status") != 429),
                "unique_request_ids": unique_rids,
                "wall_time_ms": tier_wall_ms,
                "first_event_type_counts": first_types,
                "queue_wait_ms": _pct([float(r["queue_wait_ms"]) for r in ok_rows]),
                "inference_ms": _pct([float(r["inference_ms"]) for r in ok_rows]),
                "client_ttfr_ms": _pct([float(r["client_ttfr_ms"]) for r in ok_rows]),
                "client_e2e_ms": _pct([float(r["client_e2e_ms"]) for r in ok_rows]),
                "peak_vram_alloc_mib": peak_alloc,
                "peak_vram_res_mib": peak_res,
                "cache_info": _cache_snapshot(pipeline, online_mb_enc),
                "per_request": rows,
            }
            tiers[f"c{conc}"] = summary
            print(
                f"[c={conc}] ok={len(ok_rows)}/8 wall={tier_wall_ms}ms | "
                f"queue_wait p50/p95={summary['queue_wait_ms']['p50_ms']}/{summary['queue_wait_ms']['p95_ms']}ms | "
                f"infer p50/p95={summary['inference_ms']['p50_ms']}/{summary['inference_ms']['p95_ms']}ms | "
                f"TTFR p50/p95={summary['client_ttfr_ms']['p50_ms']}/{summary['client_ttfr_ms']['p95_ms']}ms | "
                f"E2E p50/p95={summary['client_e2e_ms']['p50_ms']}/{summary['client_e2e_ms']['p95_ms']}ms | "
                f"VRAM={peak_alloc}MiB",
                flush=True,
            )

        sq = getattr(app.state, "search_queue", None)
        overload_res = _run_overload_and_cancel_checks(base_url, port, sq) if args.test_overload_cancel else None

        provenance = collect_provenance(
            harness_version="sse_concurrency_v2",
            workload={
                "sample_size": len(QUERIES_8),
                "query_ids": [q["id"] for q in QUERIES_8],
                "concurrencies": [1, 2, 4],
            },
            queue_config={
                "mode": "queued_fifo" if args.max_pending > 0 else "default_app_queue",
                "max_concurrency": 1,
                "max_pending": args.max_pending if args.max_pending > 0 else 8,
            },
            cache_policy={
                "clear_between_tiers": True,
                "cold_start_and_warmup_before_tiers": True,
            },
        )
        receipt = {
            "provenance": provenance,
            "timestamp": provenance["timestamp"],
            "hardware": provenance["hardware"],
            "config": {
                "grounder": "vpg_sota_v3_span2d(gated,0.20,1.0)",
                "llm": "qwen2.5-1.5b-instruct(nf4+fast_bypass)",
                "vlm": "qwen2.5-vl-3b-instruct(nf4,top3,margin=0.32)",
                "sig400_device": rt.get("sig400_device"),
                "queue_max_pending": args.max_pending if args.max_pending > 0 else 8,
            },
            "boot_preload_ms": boot_ms,
            "boot_vram_alloc_mib": boot_vram_alloc,
            "cold_start": {**cold_res, "peak_vram_alloc_mib": cold_vram},
            "tiers": tiers,
            "overload_and_cancel": overload_res,
        }
        write_json_exclusive(out_path, receipt)
        print(f"[done] Saved SSE concurrency receipt to {out_path}", flush=True)
    finally:
        server.should_exit = True
        srv_thread.join(timeout=5.0)
        if getattr(pipeline, "vlm_reranker", None) is not None:
            pipeline.vlm_reranker.unload()
        if getattr(pipeline, "query_decomposer", None) is not None and getattr(pipeline.query_decomposer, "llm_backend", None) is not None:
            pipeline.query_decomposer.llm_backend.unload()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
