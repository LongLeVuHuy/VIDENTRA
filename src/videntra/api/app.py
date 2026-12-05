"""FastAPI main application for VIDENTRA Search and Playback Inspector."""
from contextlib import asynccontextmanager
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from .search import router as search_router
from .media import router as media_router
from .frames import router as frames_router
from .exports import router as exports_router
from .ui_html import UI_HTML
from videntra.config.device import get_device_info


def _read_cuda_vram_mib() -> tuple[float | None, float | None, float | None]:
    """Return `(allocated_mib, reserved_mib, total_mib)` on CUDA device 0, or Nones on CPU."""
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return None, None, None
        alloc = round(float(torch.cuda.memory_allocated(0)) / (1024.0 ** 2), 1)
        res = round(float(torch.cuda.memory_reserved(0)) / (1024.0 ** 2), 1)
        total = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 2), 1)
        return alloc, res, total
    except Exception:
        return None, None, None


class StartupState:
    """Thread-safe model preload & readiness state exposed through `/health`."""

    def __init__(
        self,
        *,
        stages: Sequence[Mapping[str, Any]] | None = None,
        initial_status: str = "ready",
    ) -> None:
        self._lock = threading.Lock()
        self._started_at = time.perf_counter()
        self.status: str = str(initial_status)
        self.current_stage: str | None = None
        self.message: str = (
            "Hệ thống sẵn sàng." if initial_status == "ready" else "Đang khởi tạo VIDENTRA..."
        )
        self.error: str | None = None
        self.stages: list[dict[str, Any]] = [
            {
                "id": str(st["id"]),
                "label": str(st.get("label") or st["id"]),
                "status": "ready" if initial_status == "ready" else "pending",
                "detail": "",
                "elapsed_ms": None,
                "_t0": None,
            }
            for st in (stages or ())
        ]

    def _find_stage(self, stage_id: str) -> dict[str, Any] | None:
        for st in self.stages:
            if st["id"] == stage_id:
                return st
        return None

    def start_stage(self, stage_id: str, detail: str = "") -> None:
        with self._lock:
            self.status = "loading"
            self.current_stage = stage_id
            st = self._find_stage(stage_id)
            if st is None:
                st = {
                    "id": stage_id,
                    "label": stage_id,
                    "status": "loading",
                    "detail": detail,
                    "elapsed_ms": None,
                    "_t0": time.perf_counter(),
                }
                self.stages.append(st)
            else:
                st["status"] = "loading"
                if detail:
                    st["detail"] = detail
                st["_t0"] = time.perf_counter()
            self.message = f"Đang nạp: {st['label']}..."

    def finish_stage(self, stage_id: str, status: str = "ready", detail: str = "") -> None:
        with self._lock:
            st = self._find_stage(stage_id)
            if st is not None:
                t0 = st.get("_t0")
                if t0 is not None:
                    st["elapsed_ms"] = round((time.perf_counter() - float(t0)) * 1000.0, 1)
                st["_t0"] = None
                st["status"] = str(status)
                if detail:
                    st["detail"] = detail

    def mark_ready(self, *, degraded: bool = False, detail: str = "") -> None:
        with self._lock:
            self.status = "degraded" if degraded else "ready"
            self.current_stage = None
            if detail:
                self.message = detail
            else:
                self.message = "Hệ thống sẵn sàng (một số thành phần chạy chế độ dự phòng)." if degraded else "Tất cả mô hình đã sẵn sàng."

    def mark_error(self, message: str) -> None:
        with self._lock:
            self.status = "error"
            self.error = str(message)
            self.message = f"Lỗi nạp hệ thống: {message}"

    def to_dict(self) -> dict[str, Any]:
        alloc, res, total = _read_cuda_vram_mib()
        with self._lock:
            n_st = len(self.stages)
            if self.status in ("ready", "degraded"):
                pct = 100
            elif n_st == 0:
                pct = 0 if self.status == "loading" else 100
            else:
                done = sum(1.0 for s in self.stages if s["status"] in ("ready", "skipped", "degraded"))
                active = sum(0.35 for s in self.stages if s["status"] == "loading")
                pct = max(0, min(99, int(round(100.0 * (done + active) / float(n_st)))))
            stages_out = [
                {
                    "id": s["id"],
                    "label": s["label"],
                    "status": s["status"],
                    "detail": s["detail"],
                    "elapsed_ms": s["elapsed_ms"],
                }
                for s in self.stages
            ]
            return {
                "status": self.status,
                "current_stage": self.current_stage,
                "message": self.message,
                "error": self.error,
                "progress_pct": pct,
                "elapsed_ms": round((time.perf_counter() - self._started_at) * 1000.0, 1),
                "vram_allocated_mib": alloc,
                "vram_reserved_mib": res,
                "vram_total_mib": total,
                "stages": stages_out,
            }


def create_app(
    engine: Any = None,
    resolver: Any = None,
    text_store: Any = None,
    evidence_store: Any = None,
    ingest_dir: Path | str | None = None,
    snapshot_id: str = "corpus_current",
    pipeline: Any = None,
    startup_state: StartupState | None = None,
    startup_loader: Callable[[FastAPI, StartupState], None] | None = None,
) -> FastAPI:
    """Instantiate configured FastAPI application."""
    eff_startup = startup_state or StartupState(initial_status="ready")

    @asynccontextmanager
    async def _lifespan(fastapi_app: FastAPI):
        loader_thread: threading.Thread | None = None
        if startup_loader is not None:
            def _bg_load() -> None:
                try:
                    startup_loader(fastapi_app, eff_startup)
                except Exception as exc:  # pragma: no cover - defensive runtime guard
                    eff_startup.mark_error(str(exc))

            loader_thread = threading.Thread(target=_bg_load, name="videntra-preload", daemon=True)
            loader_thread.start()
        try:
            yield
        finally:
            pipe_obj = getattr(fastapi_app.state, "pipeline", None)
            if pipe_obj is not None and hasattr(pipe_obj, "close"):
                try:
                    pipe_obj.close()
                except Exception:
                    pass
            if loader_thread is not None and loader_thread.is_alive():
                loader_thread.join(timeout=1.0)

    app = FastAPI(
        title="VIDENTRA API",
        version="0.1.0",
        description="Multi-Modal Video Moment Retrieval Engine API",
        lifespan=_lifespan,
    )

    # Allow CORS for development and local testing
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Attach shared engine and data context to application state
    app.state.engine = engine
    app.state.resolver = resolver
    app.state.text_store = text_store
    app.state.evidence_store = evidence_store
    app.state.ingest_dir = Path(ingest_dir) if ingest_dir else None
    app.state.snapshot_id = snapshot_id
    app.state.pipeline = pipeline
    app.state.startup_state = eff_startup


    # Register routers
    app.include_router(search_router)
    app.include_router(media_router)
    app.include_router(frames_router)
    app.include_router(exports_router)

    @app.get("/health", tags=["system"])
    def health_check():
        engine_obj = getattr(app.state, "engine", None)
        pipeline_obj = getattr(app.state, "pipeline", None)
        startup_snap = eff_startup.to_dict()
        has_engine = engine_obj is not None
        has_pipeline = pipeline_obj is not None
        has_resolver = getattr(app.state, "resolver", None) is not None
        if has_pipeline:
            aug_emb = getattr(pipeline_obj, "augmented_embeddings", None)
            vec_count = int(len(aug_emb)) if aug_emb is not None else 0
            kf_map = getattr(pipeline_obj, "keyframe_map", None) or {}
            vid_durs = getattr(pipeline_obj, "video_durations", None) or {}
            vid_count = len(vid_durs) if vid_durs else len({k.get("video_id") for k in kf_map.values() if isinstance(k, dict) and k.get("video_id")})
            vp_ret = getattr(pipeline_obj, "videoprism_retriever", None)
            vp_status = getattr(vp_ret, "status", "disabled") if getattr(pipeline_obj, "enable_videoprism", False) else "disabled"
            ltr_loaded = bool(getattr(getattr(pipeline_obj, "ltr_ranker", None), "is_loaded", False))
            g_dir = getattr(pipeline_obj, "grounder_v2_dir", None)
            vpg_loaded = bool(
                getattr(pipeline_obj, "enable_grounder_v2", False)
                and (
                    getattr(pipeline_obj, "_grounder_v2", None) is not None
                    or (g_dir is not None and Path(g_dir).is_dir())
                )
            )
            mb_dir = getattr(pipeline_obj, "multibackbone_features_dir", None)
            multibackbone_ready = bool(
                getattr(pipeline_obj, "_mb_store", None) is not None
                or (mb_dir is not None and Path(mb_dir).is_dir())
            )
            d128_dir = getattr(pipeline_obj, "multibackbone_dense128_dir", None)
            dense128_ready = bool(
                getattr(pipeline_obj, "_mb_dense128_store", None) is not None
                or (d128_dir is not None and Path(d128_dir).is_dir())
            )
            lean_vpg_cascade = bool(getattr(pipeline_obj, "lean_vpg_cascade", False))
            decomp_obj = getattr(pipeline_obj, "query_decomposer", None)
            llm_be = getattr(decomp_obj, "llm_backend", None)
            llm_enabled = bool(
                not getattr(pipeline_obj, "rules_only", True)
                and llm_be is not None
                and getattr(llm_be, "enabled", False)
            )
            llm_loaded = bool(
                llm_enabled
                and (getattr(decomp_obj, "is_llm_loaded", False) or getattr(llm_be, "is_loaded", False))
            )
            llm_model = getattr(llm_be, "model_revision", None) if llm_enabled else None
            vlm_obj = getattr(pipeline_obj, "vlm_reranker", None)
            vlm_enabled = bool(vlm_obj is not None and getattr(vlm_obj, "enabled", False))
            vlm_loaded = bool(vlm_enabled and getattr(vlm_obj, "is_loaded", False))
            vlm_model = getattr(vlm_obj, "model_id", None) if vlm_enabled else None
            fast_reranker_mode = getattr(pipeline_obj, "fast_reranker_mode", None) or "off"
            tr_obj = getattr(pipeline_obj, "translator", None)
            translator_backend = getattr(tr_obj, "backend", None) if tr_obj is not None else None
            translator_loaded = bool(tr_obj is not None and getattr(tr_obj, "is_loaded", False))
            backend = "unified"
        else:
            vec_count = len(engine_obj.index_store) if has_engine else 0
            vid_count = vec_count
            vp_status = "unavailable"
            ltr_loaded = False
            vpg_loaded = False
            multibackbone_ready = False
            dense128_ready = False
            lean_vpg_cascade = False
            llm_enabled = False
            llm_loaded = False
            llm_model = None
            vlm_enabled = False
            vlm_loaded = False
            vlm_model = None
            fast_reranker_mode = "off"
            translator_backend = None
            translator_loaded = False
            backend = "visual" if has_engine else ("loading" if startup_snap["status"] == "loading" else "none")
        active_device = (
            getattr(pipeline_obj, "device", None)
            or getattr(getattr(engine_obj, "encoder", None), "device", None)
        )
        return {
            "status": "ok" if startup_snap["status"] != "error" else "error",
            "service": "videntra",
            "version": "0.1.0",
            "snapshot_id": app.state.snapshot_id,
            "backend": backend,
            "device": active_device,
            "cuda_available": bool(get_device_info()["cuda_available"]),
            "engine_active": bool(has_engine or has_pipeline),
            "pipeline_active": has_pipeline,
            "indexed_samples": vec_count,
            "indexed_vectors": vec_count,
            "indexed_videos": vid_count,
            "videoprism_status": vp_status,
            "ltr_loaded": ltr_loaded,
            "vpg_loaded": vpg_loaded,
            "multibackbone_ready": multibackbone_ready,
            "dense128_ready": dense128_ready,
            "lean_vpg_cascade": lean_vpg_cascade,
            "llm_enabled": llm_enabled,
            "llm_loaded": llm_loaded,
            "llm_model": llm_model,
            "vlm_enabled": vlm_enabled,
            "vlm_loaded": vlm_loaded,
            "vlm_model": vlm_model,
            "fast_reranker_mode": fast_reranker_mode,
            "translator_backend": translator_backend,
            "translator_loaded": translator_loaded,
            "vram_allocated_mib": startup_snap["vram_allocated_mib"],
            "vram_reserved_mib": startup_snap["vram_reserved_mib"],
            "vram_total_mib": startup_snap["vram_total_mib"],
            "startup": startup_snap,
            "resolver_active": has_resolver,
        }

    @app.get("/", response_class=HTMLResponse, tags=["ui"])
    def render_ui():
        return HTMLResponse(content=UI_HTML)

    return app
