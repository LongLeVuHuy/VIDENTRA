"""Search API routes and request/response models."""
import asyncio
from collections import deque
from dataclasses import dataclass, field
import json
import queue
import threading
import time
from typing import Any, Literal
import uuid

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from videntra.query.rules import RuleBasedQueryParser
from videntra.query.schemas import QueryGraph
from videntra.retrieval.branches import VisualBranch, OCRBranch, ASRBranch
from videntra.retrieval.fusion import MultimodalMomentFusion
from videntra.ranking.ranker import RelationAwareRanker


def _validate_non_blank_text(value: str, field_name: str) -> str:
    """Reject empty or whitespace-only inputs while preserving valid query text verbatim."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must contain at least one non-whitespace character")
    return value


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language search query")
    top_k: int = Field(default=10, ge=1, le=200, description="Max moments to return")
    mode: Literal["fast", "accurate"] = Field(default="fast", description="Search mode")
    ranking_mode: Literal["moment", "diverse_video"] = Field(default="moment")
    filters: dict[str, Any] = Field(default_factory=dict, description="Optional filters")
    client_request_id: str | None = Field(default=None, description="Client request ID for cancellation")
    verify_relations: bool = False
    rerank_with_relations: bool = False
    lean_vpg: bool | None = Field(default=None, description="Optional override for Lean 3-Stage VPG Cascade")
    diversity_lambda: float | None = Field(default=None, ge=0.0, le=1.0, description="Optional MMR diversity lambda")
    translate_vi: bool = Field(default=True, description="Automatically translate Vietnamese queries to English")

    @field_validator("query")
    @classmethod
    def _check_query_non_blank(cls, value: str) -> str:
        return _validate_non_blank_text(value, "query")


class RelevanceFeedbackRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Original search query")
    positive_video_ids: list[str] = Field(default_factory=list, description="Positive feedback video IDs")
    negative_video_ids: list[str] = Field(default_factory=list, description="Negative feedback video IDs")
    candidate_video_ids: list[str] = Field(default_factory=list, description="Optional candidate shortlist video IDs")
    candidate_scores: dict[str, float] = Field(default_factory=dict, description="Optional base ranking scores")
    top_k: int = Field(default=10, ge=1, le=200)
    diversity_lambda: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def _check_query_non_blank(cls, value: str) -> str:
        return _validate_non_blank_text(value, "query")


class SimilarSearchRequest(BaseModel):
    video_id: str = Field(..., min_length=1, description="Reference video ID")
    timestamp_seconds: float | None = Field(default=None, ge=0.0, description="Reference moment timestamp")
    frame_index: int | None = Field(default=None, ge=0, description="Reference frame ordinal")
    top_k: int = Field(default=10, ge=1, le=200, description="Max similar moments to return")
    ranking_mode: Literal["moment", "diverse_video"] = Field(default="diverse_video")
    filters: dict[str, Any] = Field(default_factory=dict, description="Optional filters")
    exclude_self: bool = Field(default=False, description="Optionally exclude reference video")

    @field_validator("video_id")
    @classmethod
    def _check_video_id_non_blank(cls, value: str) -> str:
        return _validate_non_blank_text(value, "video_id")


class SearchResponse(BaseModel):
    request_id: str
    snapshot_id: str
    status: str
    parser_status: str
    branch_statuses: dict[str, str]
    query_graph: dict[str, Any] | None = None
    results: list[dict[str, Any]]
    warnings: list[str]
    timings: dict[str, Any]
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    video_durations: dict[str, float] = Field(default_factory=dict)
    evidence_assessment: dict[str, Any] | None = None
    next_cursor: str | None = None
    truncated: bool = False
    synthetic: bool | None = None


router = APIRouter(prefix="/v1", tags=["search"])


class QueueFullError(RuntimeError):
    """Raised when the bounded search inference queue has reached max_pending."""


@dataclass(eq=False)
class QueueTicket:
    """Single queued inference ticket shared across `/v1/search` and `/v1/search/stream`."""

    enqueued_at: float
    granted: bool = False
    started: bool = False
    released: bool = False
    cancelled: threading.Event = field(default_factory=threading.Event)
    ready: threading.Event = field(default_factory=threading.Event)


class SearchInferenceQueue:
    """Thread-safe bounded FIFO queue serializing GPU inference across search endpoints."""

    def __init__(self, *, max_concurrency: int = 1, max_pending: int = 8) -> None:
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_pending = max(0, int(max_pending))
        self._cond = threading.Condition()
        self._active = 0
        self._cancelled_while_waiting = 0
        self._waiters: deque[QueueTicket] = deque()

    @property
    def active_count(self) -> int:
        with self._cond:
            return int(self._active)

    @property
    def pending_count(self) -> int:
        with self._cond:
            return sum(1 for w in self._waiters if not w.cancelled.is_set())

    @property
    def cancelled_while_waiting_count(self) -> int:
        with self._cond:
            return int(self._cancelled_while_waiting)

    def _promote_next_locked(self) -> None:
        while self._active < self.max_concurrency and self._waiters:
            nxt = self._waiters.popleft()
            if nxt.cancelled.is_set():
                continue
            self._active += 1
            nxt.granted = True
            nxt.ready.set()

    def acquire_ticket(self) -> QueueTicket:
        """Reserve an active slot immediately or enqueue a bounded waiter; raises QueueFullError if full."""
        with self._cond:
            now = time.perf_counter()
            if self._active < self.max_concurrency:
                self._active += 1
                ticket = QueueTicket(enqueued_at=now, granted=True)
                ticket.ready.set()
                return ticket
            live_pending = sum(1 for w in self._waiters if not w.cancelled.is_set())
            if live_pending >= self.max_pending:
                raise QueueFullError("Search inference queue is full")
            ticket = QueueTicket(enqueued_at=now, granted=False)
            self._waiters.append(ticket)
            return ticket

    def wait_for_turn(self, ticket: QueueTicket) -> tuple[bool, float]:
        """Block until ticket is granted an inference slot or cancelled. Returns `(acquired, wait_ms)`."""
        with self._cond:
            while not ticket.granted and not ticket.cancelled.is_set():
                self._cond.wait(timeout=0.05)
            wait_ms = round((time.perf_counter() - ticket.enqueued_at) * 1000.0, 2)
            if ticket.cancelled.is_set():
                try:
                    self._waiters.remove(ticket)
                except ValueError:
                    pass
                if ticket.granted and not ticket.released:
                    ticket.released = True
                    self._active = max(0, self._active - 1)
                    self._promote_next_locked()
                    self._cond.notify_all()
                return False, wait_ms
            ticket.started = True
            return True, wait_ms

    def cancel(self, ticket: QueueTicket) -> None:
        """Mark ticket cancelled; removes queued waiter immediately so slot is never wasted."""
        with self._cond:
            first_cancel = not ticket.cancelled.is_set()
            ticket.cancelled.set()
            try:
                self._waiters.remove(ticket)
            except ValueError:
                pass
            if first_cancel and not ticket.started:
                self._cancelled_while_waiting += 1
            ticket.ready.set()
            self._cond.notify_all()

    def release(self, ticket: QueueTicket) -> None:
        """Idempotently release an active inference slot and promote the next live waiter."""
        with self._cond:
            if ticket.released or not ticket.granted:
                return
            ticket.released = True
            self._active = max(0, self._active - 1)
            self._promote_next_locked()
            self._cond.notify_all()


_QUEUE_INIT_LOCK = threading.Lock()


def _get_search_queue(request: Request) -> SearchInferenceQueue:
    with _QUEUE_INIT_LOCK:
        sq = getattr(request.app.state, "search_queue", None)
        if sq is None:
            sq = SearchInferenceQueue(max_concurrency=1, max_pending=8)
            request.app.state.search_queue = sq
        return sq


@router.get("/query/parse")
def parse_query_endpoint(query: str) -> dict[str, Any]:
    """Parse a natural language query into validated QueryGraph JSON."""
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    parser = RuleBasedQueryParser()
    graph = parser.parse(query)
    return graph.to_dict()


def _check_startup_ready(request: Request) -> None:
    st = getattr(request.app.state, "startup_state", None)
    if st is not None and getattr(st, "status", "ready") == "loading":
        raise HTTPException(
            status_code=503,
            detail=f"Hệ thống đang nạp mô hình ({getattr(st, 'current_stage', None) or 'initializing'}). Vui lòng chờ hoàn tất.",
        )


def _build_pipeline_warnings(req: SearchRequest) -> list[str]:
    warnings = ["Snapshot provenance and frame timestamp mappings are not verified by this endpoint."]
    if req.mode == "accurate" and not req.verify_relations:
        warnings.append("Relation verifier was not requested.")
    if req.mode != "accurate" and req.verify_relations:
        warnings.append("Relation verifier requires accurate mode and was not run.")
    return warnings


def _prepare_pipeline_query_context(req: SearchRequest, pipeline: Any) -> tuple[dict[str, Any], str, list[str]]:
    warnings = ["Snapshot provenance and frame timestamp mappings are not verified by this endpoint."]
    eff_query = req.query
    translator = getattr(pipeline, "translator", None)
    if getattr(req, "translate_vi", True) and translator is not None and hasattr(translator, "translate_query"):
        try:
            tr_res = translator.translate_query(req.query)
            tr_txt = getattr(tr_res, "translated_text", None)
            if getattr(tr_res, "applied", False) is True and isinstance(tr_txt, str) and tr_txt.strip():
                eff_query = tr_txt
        except Exception:
            pass
    decomposer = getattr(pipeline, "query_decomposer", None)
    if decomposer is not None and hasattr(decomposer, "decompose") and req.mode == "accurate":
        query_graph = decomposer.decompose(eff_query, mode=req.mode).query_graph
    else:
        query_graph = RuleBasedQueryParser().parse(eff_query)
    if req.mode == "accurate" and not req.verify_relations:
        warnings.append("Relation verifier was not requested.")
    if req.mode != "accurate" and req.verify_relations:
        warnings.append("Relation verifier requires accurate mode and was not run.")
    return query_graph.to_dict(), query_graph.parser.status, warnings


def _format_pipeline_search_payload(
    *,
    req_id: str,
    snapshot_id: str,
    pipeline: Any,
    query_graph_dict: dict[str, Any] | None,
    parser_status: str,
    warnings: list[str],
    search_result: dict[str, Any],
    t0: float,
    queue_wait_ms: float | None = None,
    ttfr_ms: float | None = None,
    first_event_type: str | None = None,
) -> dict[str, Any]:
    from videntra.retrieval.unified_pipeline import unified_result_dict

    moments = search_result.get("moments") or []
    diag_raw = search_result.get("diagnostics") or {}
    lexical_status = diag_raw.get("lexical_status", "not_run")
    vp_diag = diag_raw.get("videoprism_stats") or {}
    branch_statuses = {
        "visual": "complete",
        "ocr": lexical_status,
        "asr": lexical_status,
        "videoprism": str(vp_diag.get("retrieval_status", "not_run")),
    }
    diag_summary = {
        "stage2_retrieval_path": diag_raw.get("stage2_retrieval_path"),
        "lean_vpg_cascade_used": bool(diag_raw.get("lean_vpg_cascade_used", False)),
        "coarse_to_fine_applied": bool(diag_raw.get("coarse_to_fine_applied", False)),
        "adaptive_density_mode": diag_raw.get("adaptive_density_mode"),
        "vlm_rerank_stats": diag_raw.get("vlm_rerank_stats"),
        "vlm_pending": bool(diag_raw.get("vlm_pending", False)),
        "candidate_count": len(diag_raw.get("union_candidate_ids") or ()),
        "translation": diag_raw.get("translation"),
        "fast_reranker": diag_raw.get("fast_reranker"),
    }
    video_durations_out: dict[str, float] = {}
    vid_durs = getattr(pipeline, "video_durations", {}) or {}
    for m in moments:
        if m.video_id in vid_durs and float(vid_durs[m.video_id]) > 0.0:
            video_durations_out[m.video_id] = round(float(vid_durs[m.video_id]), 3)
    results = [unified_result_dict(m, snapshot_id) for m in moments]
    rel_assessments = search_result.get("relation_assessments") or []
    for result, assessment in zip(results, rel_assessments):
        result["relation_assessment"] = assessment
    evidence_assessment = search_result.get("evidence_assessment")
    if evidence_assessment is None:
        from videntra.ranking.evidence_reliability import (
            assess_search_evidence,
            extract_required_literal_specs,
            extract_required_literals,
            load_evidence_calibrator,
        )
        from videntra.retrieval.lexical_evidence import verify_literal_evidence

        ev_pool = search_result.get("evidence_pool") or {}
        pool_scores = ev_pool.get("evidence_pool_scores") or diag_raw.get("evidence_pool_scores")
        if isinstance(pool_scores, (list, tuple)) and pool_scores:
            top_sc = [float(s) for s in pool_scores]
        else:
            top_sc = [float(r.get("ranking_score", 0.0)) for r in results]

        pool_raw_vis = ev_pool.get("evidence_pool_raw_visual_scores") or diag_raw.get("evidence_pool_raw_visual_scores")
        if isinstance(pool_raw_vis, (list, tuple)) and pool_raw_vis:
            raw_vis: list[float] | None = [float(s) for s in pool_raw_vis]
        else:
            raw_vis_map = diag_raw.get("top_raw_visual_scores") or {}
            if isinstance(raw_vis_map, dict) and raw_vis_map:
                raw_vis = [
                    float(raw_vis_map.get(str(r.get("video_id", "")), r.get("ranking_score", 0.0)))
                    for r in results
                ]
            else:
                raw_vis = [
                    float(getattr(m, "visual_score"))
                    for m in moments
                    if getattr(m, "visual_score", None) is not None
                ] or None

        top1_spans = results[0].get("event_spans", []) if results else []
        ev_sc = [float(sp.get("score", 0.0)) for sp in top1_spans if isinstance(sp, dict)]
        rel_st = str((rel_assessments[0] or {}).get("status", "unknown")) if rel_assessments else "unknown"
        top1_vid = str(results[0].get("video_id", "")) if results else ""
        orig_query = str(
            ev_pool.get("original_query")
            or diag_raw.get("original_query")
            or getattr(pipeline, "_last_original_query", "")
            or ""
        )
        req_specs = extract_required_literal_specs(orig_query, query_graph_dict)
        req_lits, lit_mod = extract_required_literals(orig_query, query_graph_dict)
        lit_ver: dict[str, Any] | None = None
        if req_lits and top1_vid:
            top1_res = results[0]
            s_ms = float(top1_res.get("moment_start_seconds", 0.0)) * 1000.0
            e_ms = float(top1_res.get("moment_end_seconds", 0.0)) * 1000.0
            top1_ev = list(top1_res.get("evidence") or ())
            if rel_assessments and isinstance(rel_assessments[0], dict):
                top1_ev.extend(rel_assessments[0].get("evidence") or ())
            lit_ver = verify_literal_evidence(
                getattr(pipeline, "db_conn", None),
                top1_vid,
                req_lits,
                start_ms=s_ms,
                end_ms=e_ms,
                modality=lit_mod,
                literal_specs=req_specs,
                moment_evidence=top1_ev,
            )
            lex_hit_verified = bool(lit_ver.get("verified_all") and lit_ver.get("matched_in_scope"))
        else:
            lex_hit_verified = False

        ev_cal = getattr(pipeline, "evidence_calibrator", None)
        if ev_cal is None:
            ev_cal = load_evidence_calibrator()
        ev_uncs = diag_raw.get("event_uncertainties")
        evidence_assessment = assess_search_evidence(
            top_scores=top_sc,
            raw_visual_scores=raw_vis,
            event_scores=ev_sc,
            event_uncertainties=ev_uncs,
            required_literals=req_lits,
            literal_verification=lit_ver,
            lexical_hit_top1=lex_hit_verified,
            relation_status=rel_st,
            speaker_mismatch=bool(lit_ver.get("speaker_mismatch", False)) if lit_ver else False,
            calibrator=ev_cal,
        )
    if isinstance(evidence_assessment, dict) and "calibrator_info" in evidence_assessment:
        diag_summary["evidence_calibrator"] = evidence_assessment["calibrator_info"]
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    sr_timings = dict(search_result.get("timings") or {})
    lock_wait_ms = float(sr_timings.get("lock_wait_ms", 0.0))
    total_queue_wait_ms = round(float(queue_wait_ms or 0.0) + lock_wait_ms, 2)
    inference_ms = round(float(sr_timings.get("inference_ms", sr_timings.get("t_total_ms", elapsed_ms))), 2)
    timings_out: dict[str, Any] = {
        **sr_timings,
        "elapsed_ms": elapsed_ms,
        "queue_wait_ms": total_queue_wait_ms,
        "lock_wait_ms": round(lock_wait_ms, 2),
        "inference_ms": inference_ms,
        "measured": True,
    }
    if ttfr_ms is not None:
        timings_out["ttfr_ms"] = round(float(ttfr_ms), 2)
    elif first_event_type == "final":
        timings_out["ttfr_ms"] = elapsed_ms
    if first_event_type is not None:
        timings_out["first_event_type"] = str(first_event_type)
    return {
        "request_id": req_id,
        "snapshot_id": snapshot_id,
        "status": "complete" if results else "no_supported_match",
        "parser_status": parser_status,
        "branch_statuses": branch_statuses,
        "query_graph": query_graph_dict,
        "results": results,
        "warnings": warnings,
        "timings": timings_out,
        "diagnostics": diag_summary,
        "video_durations": video_durations_out,
        "evidence_assessment": evidence_assessment,
        "truncated": False,
        "synthetic": None,
    }


@router.post("/search/stream")
def execute_search_stream(req: SearchRequest, request: Request) -> StreamingResponse:
    """Stream progressive Stage-1+VPG (`partial`) then final reranked (`final`) search results via SSE."""
    _check_startup_ready(request)
    t0 = time.perf_counter()
    req_id = str(uuid.uuid4())
    pipeline = getattr(request.app.state, "pipeline", None)
    snapshot_id = getattr(request.app.state, "snapshot_id", "corpus_current")

    if pipeline is None:
        final_doc = execute_search(req, request).model_dump()

        def _legacy_gen():
            yield f"event: final\ndata: {json.dumps(final_doc, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _legacy_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    search_queue = _get_search_queue(request)
    try:
        ticket = search_queue.acquire_ticket()
    except QueueFullError as exc:
        raise HTTPException(
            status_code=429,
            detail="Hàng đợi suy luận tìm kiếm đang đầy. Vui lòng thử lại sau giây lát.",
            headers={"Retry-After": "1"},
        ) from exc

    event_queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()
    stream_state: dict[str, Any] = {"first_event_type": None, "ttfr_ms": None}

    def _run_worker() -> None:
        acquired = False
        queue_wait_ms = 0.0
        try:
            acquired, queue_wait_ms = search_queue.wait_for_turn(ticket)
            if not acquired:
                return
            warnings = _build_pipeline_warnings(req)

            def _on_stage(stage_name: str, payload: dict[str, Any]) -> None:
                if stage_name != "stage1_vpg":
                    return
                ttfr_now = round((time.perf_counter() - t0) * 1000.0, 2)
                if stream_state["first_event_type"] is None:
                    stream_state["first_event_type"] = "partial"
                    stream_state["ttfr_ms"] = ttfr_now
                partial_doc = _format_pipeline_search_payload(
                    req_id=req_id,
                    snapshot_id=snapshot_id,
                    pipeline=pipeline,
                    query_graph_dict=payload.get("query_graph"),
                    parser_status=str(payload.get("parser_status") or "validated"),
                    warnings=warnings,
                    search_result=payload,
                    t0=t0,
                    queue_wait_ms=queue_wait_ms,
                    ttfr_ms=stream_state["ttfr_ms"],
                    first_event_type=stream_state["first_event_type"],
                )
                partial_doc["truncated"] = len(payload.get("moments") or []) >= req.top_k
                event_queue.put(("partial", partial_doc))

            search_result = pipeline.search_with_metadata(
                snapshot_id=snapshot_id,
                verify_relations=req.verify_relations and req.mode == "accurate",
                rerank_with_relations=req.rerank_with_relations,
                query=req.query,
                top_k=req.top_k,
                mode=req.mode,
                ranking_mode=req.ranking_mode,
                filters=req.filters,
                lean_vpg=req.lean_vpg,
                stage_callback=_on_stage,
                translate_vi=req.translate_vi,
                diversity_lambda=req.diversity_lambda,
            )
            if stream_state["first_event_type"] is None:
                stream_state["first_event_type"] = "final"
            qg_final = search_result.get("query_graph")
            p_status_final = search_result.get("parser_status")
            if not isinstance(qg_final, dict):
                fb_qg = RuleBasedQueryParser().parse(req.query)
                qg_final = fb_qg.to_dict()
                p_status_final = p_status_final or fb_qg.parser.status
            final_doc = _format_pipeline_search_payload(
                req_id=req_id,
                snapshot_id=snapshot_id,
                pipeline=pipeline,
                query_graph_dict=qg_final,
                parser_status=str(p_status_final or "validated"),
                warnings=warnings,
                search_result=search_result,
                t0=t0,
                queue_wait_ms=queue_wait_ms,
                ttfr_ms=stream_state["ttfr_ms"],
                first_event_type=stream_state["first_event_type"],
            )
            final_doc["truncated"] = len(search_result.get("moments") or []) >= req.top_k
            event_queue.put(("final", final_doc))
        except Exception as exc:
            event_queue.put(("error", {"detail": str(exc)}))
        finally:
            if acquired:
                search_queue.release(ticket)
            else:
                search_queue.cancel(ticket)
            event_queue.put(None)

    threading.Thread(target=_run_worker, name="videntra-sse-search", daemon=True).start()

    async def _sse_gen():
        try:
            while True:
                try:
                    item = event_queue.get_nowait()
                except queue.Empty:
                    if await request.is_disconnected():
                        search_queue.cancel(ticket)
                        break
                    await asyncio.sleep(0.02)
                    continue
                if item is None:
                    break
                ev_name, payload = item
                yield f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            search_queue.cancel(ticket)

    return StreamingResponse(
        _sse_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/search", response_model=SearchResponse)
def execute_search(req: SearchRequest, request: Request) -> SearchResponse:
    _check_startup_ready(request)
    t0 = time.perf_counter()
    req_id = str(uuid.uuid4())
    pipeline = getattr(request.app.state, "pipeline", None)
    engine = getattr(request.app.state, "engine", None)
    text_store = getattr(request.app.state, "text_store", None)
    evidence_store = getattr(request.app.state, "evidence_store", None)
    snapshot_id = getattr(request.app.state, "snapshot_id", "corpus_current")

    if pipeline is None and (engine is None or len(engine.index_store) == 0):
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return SearchResponse(
            request_id=req_id,
            snapshot_id=snapshot_id,
            status="empty",
            parser_status="fallback",
            branch_statuses={"visual": "missing_index", "ocr": "not_requested", "asr": "not_requested"},
            query_graph=None,
            results=[],
            warnings=["Index or pipeline is not loaded or contains no vectors."],
            timings={"elapsed_ms": elapsed_ms, "measured": True},
            truncated=False,
            synthetic=False,
        )

    branch_statuses = {"visual": "complete", "ocr": "not_run", "asr": "not_run"}
    query_graph_dict = None
    warnings = []
    diag_summary: dict[str, Any] = {}
    video_durations_out: dict[str, float] = {}

    if pipeline is not None:
        search_queue = _get_search_queue(request)
        try:
            ticket = search_queue.acquire_ticket()
        except QueueFullError as exc:
            raise HTTPException(
                status_code=429,
                detail="Hàng đợi suy luận tìm kiếm đang đầy. Vui lòng thử lại sau giây lát.",
                headers={"Retry-After": "1"},
            ) from exc

        acquired = False
        try:
            acquired, queue_wait_ms = search_queue.wait_for_turn(ticket)
            if not acquired:
                raise HTTPException(status_code=499, detail="Request cancelled while waiting in queue")
            warnings = _build_pipeline_warnings(req)
            search_result = pipeline.search_with_metadata(
                snapshot_id=snapshot_id,
                verify_relations=req.verify_relations and req.mode == "accurate",
                rerank_with_relations=req.rerank_with_relations,
                query=req.query,
                top_k=req.top_k,
                mode=req.mode,
                ranking_mode=req.ranking_mode,
                filters=req.filters,
                lean_vpg=req.lean_vpg,
                translate_vi=req.translate_vi,
                diversity_lambda=req.diversity_lambda,
            )
            qg_dict = search_result.get("query_graph")
            p_status = search_result.get("parser_status")
            if not isinstance(qg_dict, dict):
                fb_qg = RuleBasedQueryParser().parse(req.query)
                qg_dict = fb_qg.to_dict()
                p_status = p_status or fb_qg.parser.status
            payload = _format_pipeline_search_payload(
                req_id=req_id,
                snapshot_id=snapshot_id,
                pipeline=pipeline,
                query_graph_dict=qg_dict,
                parser_status=str(p_status or "validated"),
                warnings=warnings,
                search_result=search_result,
                t0=t0,
                queue_wait_ms=queue_wait_ms,
                first_event_type="final",
            )
            payload["timings"]["ttfr_ms"] = payload["timings"]["elapsed_ms"]
            payload["truncated"] = len(search_result.get("moments") or []) >= req.top_k
            return SearchResponse(**payload)
        finally:
            if acquired:
                search_queue.release(ticket)
            else:
                search_queue.cancel(ticket)

    elif req.mode == "accurate":
        # Legacy fallback mode with engine and text_store
        parser = RuleBasedQueryParser()
        query_graph = parser.parse(req.query)
        query_graph_dict = query_graph.to_dict()
        parser_status = query_graph.parser.status

        # 2. Retrieve Visual candidates
        vis_branch = VisualBranch(engine)
        vis_cands, vis_status, _ = vis_branch.retrieve(req.query, top_k=req.top_k * 2)
        branch_statuses["visual"] = vis_status

        # 3. Retrieve Text candidates if TextStore is active
        ocr_candidates = []
        asr_candidates = []
        if text_store is not None:
            ocr_b = OCRBranch(text_store)
            ocr_candidates, ocr_status, _ = ocr_b.retrieve(req.query, top_k=req.top_k)
            branch_statuses["ocr"] = ocr_status

            asr_b = ASRBranch(text_store)
            asr_candidates, asr_status, _ = asr_b.retrieve(req.query, top_k=req.top_k)
            branch_statuses["asr"] = asr_status

        # 4. Multimodal Fusion (RRF)
        fusion = MultimodalMomentFusion()
        fused_moments = fusion.fuse(
            visual_candidates=vis_cands,
            ocr_candidates=ocr_candidates,
            asr_candidates=asr_candidates,
            top_k=req.top_k * 2,
        )

        # 5. Collect evidence items for verification
        evidence_by_video: dict[str, list[dict[str, Any]]] = {}
        for c in list(vis_cands) + list(ocr_candidates) + list(asr_candidates):
            if c.evidence_item:
                evidence_by_video.setdefault(c.video_id, []).append(c.evidence_item)

        # 6. Relation-Aware Reranking with GraphMatcher
        ranker = RelationAwareRanker()
        moments = ranker.rank(
            moments=fused_moments,
            query_graph=query_graph,
            evidence_by_video=evidence_by_video,
        )[:req.top_k]
        results = [m.to_result_dict() for m in moments]

    else:
        # Fast mode: visual vector search only
        parser_status = "not_run"
        moments = engine.search(
            query=req.query,
            top_k_moments=req.top_k,
        )
        results = [m.to_result_dict() for m in moments]


    # Diverse video filtering if requested
    if pipeline is None and req.ranking_mode == "diverse_video":
        seen_vids = set()
        diverse_results = []
        for r in results:
            if r["video_id"] not in seen_vids:
                seen_vids.add(r["video_id"])
                diverse_results.append(r)
        results = diverse_results[:req.top_k]

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    status = "complete" if results else "no_supported_match"

    return SearchResponse(
        request_id=req_id,
        snapshot_id=snapshot_id,
        status=status,
        parser_status=parser_status,
        branch_statuses=branch_statuses,
        query_graph=query_graph_dict,
        results=results,
        warnings=warnings,
        timings={"elapsed_ms": elapsed_ms, "measured": True, **(search_result["timings"] if pipeline is not None else {})},
        diagnostics=diag_summary,
        video_durations=video_durations_out,
        truncated=len(moments) >= req.top_k,
        synthetic=None if pipeline is not None else False,
    )


@router.post("/search/similar", response_model=SearchResponse)
def execute_similar_search(req: SimilarSearchRequest, request: Request) -> SearchResponse:
    """Find visually & temporally similar scenes across corpus using SigLIP2 + VideoPrism."""
    import numpy as np
    st = getattr(request.app.state, "startup_state", None)
    if st is not None and getattr(st, "status", "ready") == "loading":
        raise HTTPException(
            status_code=503,
            detail=f"Hệ thống đang nạp mô hình ({getattr(st, 'current_stage', None) or 'initializing'}). Vui lòng chờ hoàn tất.",
        )
    t0 = time.perf_counter()
    req_id = str(uuid.uuid4())
    pipeline = getattr(request.app.state, "pipeline", None)
    snapshot_id = getattr(request.app.state, "snapshot_id", "corpus_current")

    if pipeline is None or getattr(pipeline, "all_embeddings", None) is None or len(pipeline.all_embeddings) == 0:
        raise HTTPException(status_code=503, detail="Unified pipeline 768d embeddings not available for similar search")

    kf_list = getattr(pipeline, "video_keyframes", {}).get(req.video_id) or []
    if not kf_list:
        raise HTTPException(status_code=404, detail=f"Reference video not indexed: {req.video_id}")

    if req.frame_index is not None:
        anchor_kf = min(kf_list, key=lambda k: abs(int(k.get("source_frame_index", 0)) - int(req.frame_index)))
    elif req.timestamp_seconds is not None:
        anchor_kf = min(kf_list, key=lambda k: abs(float(k.get("pts_time", 0.0)) - float(req.timestamp_seconds)))
    else:
        anchor_kf = kf_list[len(kf_list) // 2]

    anchor_fid = int(anchor_kf.get("faiss_id", -1))
    all_emb = pipeline.all_embeddings
    if anchor_fid < 0 or anchor_fid >= len(all_emb):
        raise HTTPException(status_code=404, detail=f"Reference frame embedding missing for {req.video_id}")

    q_768 = np.asarray(all_emb[anchor_fid], dtype=np.float32)
    q_norm = float(np.linalg.norm(q_768))
    if q_norm > 1e-8:
        q_768 = q_768 / q_norm
    frame_sims = (all_emb @ q_768).astype(np.float32)

    vp_ret = getattr(pipeline, "videoprism_retriever", None)
    vp_sim_by_vid: dict[str, float] = {}
    vp_status = "unavailable"
    if (
        getattr(pipeline, "enable_videoprism", False)
        and vp_ret is not None
        and getattr(vp_ret, "available", False)
        and getattr(vp_ret, "video_vectors", None) is not None
    ):
        v_idx = vp_ret.vid_to_idx.get(req.video_id)
        if v_idx is not None:
            vp_vec = vp_ret.video_vectors[v_idx]
            vp_sims = (vp_ret.video_vectors @ vp_vec).astype(np.float32)
            vp_sim_by_vid = {v: float(sc) for v, sc in zip(vp_ret.video_ids, vp_sims.tolist())}
            vp_status = "complete"

    kf_map = pipeline.keyframe_map
    n_k = min(len(frame_sims), max(250, req.top_k * 20))
    top_fids = np.argpartition(frame_sims, -n_k)[-n_k:] if len(frame_sims) > n_k else np.arange(len(frame_sims))
    top_fids = top_fids[np.argsort(-frame_sims[top_fids], kind="mergesort")]

    results: list[dict[str, Any]] = []
    seen_vids: set[str] = set()
    for fid_np in top_fids:
        fid = int(fid_np)
        info = kf_map.get(fid)
        if not info:
            continue
        vid = str(info["video_id"])
        if req.exclude_self and vid == req.video_id:
            continue
        if req.filters and not pipeline._video_passes_filters(vid, req.filters):
            continue
        if req.ranking_mode == "diverse_video" and vid in seen_vids:
            continue
        seen_vids.add(vid)

        vis_sc = float(frame_sims[fid])
        vp_sc = vp_sim_by_vid.get(vid)
        comb_sc = (0.65 * vis_sc + 0.35 * vp_sc) if vp_sc is not None else vis_sc
        pts_t = float(info.get("pts_time", 0.0))
        v_dur = float(getattr(pipeline, "video_durations", {}).get(vid, pts_t + 4.0))
        st_s = max(0.0, round(pts_t - 2.0, 2))
        et_s = min(v_dur, round(pts_t + 2.0, 2))
        src_ord = int(info.get("source_frame_index", 0))
        results.append({
            "moment_id": f"{vid}_{round(pts_t, 1)}",
            "video_id": vid,
            "source_video_id": vid,
            "moment_start_seconds": st_s,
            "moment_end_seconds": et_s,
            "start_ms": int(round(st_s * 1000.0)),
            "end_ms": int(round(et_s * 1000.0)),
            "start_original_frame_index": src_ord,
            "end_original_frame_index": src_ord,
            "representative_original_frame_index": src_ord,
            "representative_timestamp_seconds": round(pts_t, 2),
            "ranking_score": round(float(comb_sc), 5),
            "match_status": "similar+videoprism" if vp_sc is not None else "similar+visual",
            "evidence": [],
            "timing_metadata": {"frame_index_base": 0, "coordinate_system": "clip_relative"},
        })
        if len(results) >= req.top_k and req.ranking_mode != "diverse_video":
            break

    results.sort(key=lambda r: float(r["ranking_score"]), reverse=True)
    results = results[: req.top_k]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return SearchResponse(
        request_id=req_id,
        snapshot_id=snapshot_id,
        status="complete" if results else "no_supported_match",
        parser_status="skipped",
        branch_statuses={"visual": "complete", "ocr": "not_run", "asr": "not_run", "videoprism": vp_status},
        query_graph=None,
        results=results,
        warnings=[],
        timings={"elapsed_ms": elapsed_ms, "measured": True},
        truncated=len(results) >= req.top_k,
        synthetic=False,
    )


@router.post("/search/feedback")
def execute_relevance_feedback(req: RelevanceFeedbackRequest, request: Request) -> dict[str, Any]:
    """Zero-latency Rocchio/Bayesian relevance feedback reranking (<10ms CPU)."""
    _check_startup_ready(request)
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not available for relevance feedback")
    if hasattr(pipeline, "apply_relevance_feedback"):
        return pipeline.apply_relevance_feedback(
            query=req.query,
            positive_video_ids=req.positive_video_ids,
            negative_video_ids=req.negative_video_ids,
            candidate_video_ids=req.candidate_video_ids,
            top_k=req.top_k,
            diversity_lambda=req.diversity_lambda,
        )
    raise HTTPException(status_code=501, detail="Pipeline does not support relevance feedback")
