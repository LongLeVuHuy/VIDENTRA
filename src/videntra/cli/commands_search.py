"""CLI handlers for search and serve commands."""
from __future__ import annotations

import json
import os
from pathlib import Path

from videntra.config.device import resolve_device
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path

from .commands_ops import _build_resolver, _get_encoder
from .manifest import load_manifest


def _resolve_unified_serve_runtime(args, resolved_device: str) -> dict[str, object]:
    """Resolve hardware-aware unified runtime configuration via ``pipeline_factory``."""
    from videntra.retrieval.pipeline_factory import resolve_unified_runtime

    return resolve_unified_runtime(args, resolved_device)


def _resolve_default_grounder_dir(
    base_dir: Path = Path("work/activitynet_videocomp_20261124"),
) -> Path | None:
    """Resolve the default VPG grounder directory via ``pipeline_factory``."""
    from videntra.retrieval.pipeline_factory import resolve_default_grounder_dir

    return resolve_default_grounder_dir(base_dir)


def _build_unified_serve_pipeline(args, resolved_device: str, rt: dict[str, object]):
    """Construct UnifiedMultimodalSearchPipeline and online encoder via ``pipeline_factory``."""
    from videntra.retrieval.pipeline_factory import (
        build_unified_pipeline,
        resolve_unified_pipeline_config,
    )

    cfg = resolve_unified_pipeline_config(args, resolved_device, rt=rt)
    return build_unified_pipeline(cfg)


def handle_search(args):
    assessments: list[dict] = []
    verify_relations = bool(getattr(args, "verify_relations", False))
    search_warnings: list[str] = []
    resolved_device = resolve_device(getattr(args, "device", None), default="auto")

    if args.backend == "unified":
        from videntra.retrieval.pipeline_factory import (
            build_unified_pipeline,
            resolve_unified_pipeline_config,
        )

        db_path = resolve_env_db_path(args.db_path)
        faiss_path = resolve_env_faiss_path(args.faiss_path)
        model_path = args.model_path or os.environ.get("VIDENTRA_MODEL_DIR") or "models/siglip2"
        if args.mock:
            raise ValueError("Unified backend does not support --mock; remove --mock to use processed artifacts")
        for path in (db_path, faiss_path, model_path):
            if not Path(path).exists():
                raise FileNotFoundError(f"Unified backend input not found: {path}")
        run_verifier = verify_relations and args.mode == "accurate"
        if args.mode == "accurate" and not verify_relations:
            search_warnings.append("Relation verifier was not requested.")
        elif args.mode != "accurate" and verify_relations:
            search_warnings.append("Relation verifier requires accurate mode and was not run.")
        cfg = resolve_unified_pipeline_config(args, resolved_device)
        pipeline, online_mb_enc, _ = build_unified_pipeline(cfg)
        try:
            with pipeline:
                response = pipeline.search_with_metadata(
                    snapshot_id=args.snapshot_id,
                    verify_relations=run_verifier,
                    query=args.query,
                    top_k=args.top_k,
                    mode=args.mode,
                    ranking_mode=args.ranking_mode,
                )
                moments = response["moments"]
                assessments = response.get("relation_assessments", [])
        finally:
            if online_mb_enc is not None and hasattr(online_mb_enc, "unload"):
                online_mb_enc.unload()
    else:
        from videntra.retrieval.visual import VisualRetrievalEngine

        if args.index_dir is None:
            raise ValueError("Visual backend requires --index-dir")
        encoder = _get_encoder(args.model_path, device=resolved_device, mock=args.mock)
        engine = VisualRetrievalEngine.load(args.index_dir, encoder=encoder)
        moments = engine.search(
            query=args.query,
            top_k_moments=args.top_k,
            window_duration_seconds=args.window_seconds,
            nms_iou_threshold=args.nms_iou,
        )

    results = []
    for idx, m in enumerate(moments):
        if args.backend == "unified":
            from videntra.retrieval.unified_pipeline import unified_result_dict

            res = unified_result_dict(m, args.snapshot_id)
            if idx < len(assessments):
                res["relation_assessment"] = assessments[idx]
        else:
            res = m.to_result_dict()
        if args.query_id:
            res["query_id"] = args.query_id
        results.append(res)

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "query": args.query,
        "hits_count": len(results),
        "results": results if args.backend == "unified" else results[: min(args.top_k, 5)],
        "output_saved": str(args.output) if args.output else None,
        "backend": args.backend,
        "snapshot_id": args.snapshot_id if args.backend == "unified" else None,
        "warnings": search_warnings,
    }


def handle_serve(args):
    import uvicorn
    from videntra.api.app import StartupState, create_app
    from videntra.retrieval.visual import VisualRetrievalEngine

    engine = None
    pipeline = None
    startup_state = None
    startup_loader = None
    resolved_device = resolve_device(getattr(args, "device", None), default="auto")

    resolver = None
    records = []
    if args.manifest and Path(args.manifest).exists():
        records = load_manifest(args.manifest).get("records", [])
    asset_roots_path = Path(args.asset_roots) if args.asset_roots else None
    if asset_roots_path and not asset_roots_path.exists():
        fallback_roots = Path("configs/local/asset_roots.example.json")
        if fallback_roots.exists():
            asset_roots_path = fallback_roots
    if asset_roots_path:
        resolver = _build_resolver(asset_roots_path, records, allow_unregistered_roots=not records)

    if args.backend == "unified":
        db_path = resolve_env_db_path(args.db_path)
        faiss_path = resolve_env_faiss_path(args.faiss_path)
        model_path = args.model_path or os.environ.get("VIDENTRA_MODEL_DIR") or "models/siglip2"
        if args.mock:
            raise ValueError("Unified backend does not support --mock; remove --mock to use processed artifacts")
        for path in (db_path, faiss_path, model_path):
            if not Path(path).exists():
                raise FileNotFoundError(f"Unified backend input not found: {path}")

        rt = _resolve_unified_serve_runtime(args, resolved_device)
        if bool(rt["preload_all"]):
            stages = [
                {"id": "index", "label": "Corpus Index & VPG Stores"},
                {"id": "encoders_vpg", "label": f"SigLIP2 ({rt['text_enc_device']}) + Sig400 ({rt['sig400_device']}) + VPG 48f/128f"},
                {"id": "fast_reranker", "label": f"Fast Reranker ({rt['fast_reranker_mode']}) + VI→EN ({rt['translator_backend']})"},
                {"id": "llm_chunker", "label": "Query Chunking LLM (Qwen2.5-1.5B NF4)"},
                {"id": "vlm_reranker", "label": "VLM Reranker (Qwen2.5-VL-3B NF4)"},
                {"id": "warmup", "label": "Pipeline Warmup & Self-Check"},
            ]
            startup_state = StartupState(initial_status="loading", stages=stages)

            def _unified_startup_loader(fastapi_app, st: StartupState) -> None:
                degraded = False
                st.start_stage("index", "Mở SQLite/FAISS và cấu hình pipeline...")
                pipe, online_mb_enc, lean_flag = _build_unified_serve_pipeline(args, resolved_device, rt)
                fastapi_app.state.pipeline = pipe
                st.finish_stage("index", "ready", f"{len(pipe.video_durations)} videos")

                st.start_stage("encoders_vpg", "Nạp SigLIP2/Sig400 + VPG 48f/128f stores...")
                try:
                    pipe.encode_texts(["warmup query"])
                    if lean_flag:
                        pipe._ensure_grounder_v2()
                        pipe._ensure_multibackbone_store()
                        if pipe.multibackbone_dense128_dir is not None:
                            pipe._ensure_multibackbone_dense128_store()
                    if online_mb_enc is not None:
                        online_mb_enc._ensure_sig400_loaded()
                        online_mb_enc.encode_clauses(["warmup clause"])
                    st.finish_stage(
                        "encoders_vpg",
                        "ready",
                        f"SigLIP2@{rt['text_enc_device']}, Sig400@{rt['sig400_device']}, VPG 48f/128f@{resolved_device}",
                    )
                except Exception as exc:
                    degraded = True
                    st.finish_stage("encoders_vpg", "degraded", str(exc)[:120])

                st.start_stage("fast_reranker", "Nạp Fast Reranker + Hubness Bank + VI→EN Translator...")
                try:
                    if getattr(pipe, "fast_reranker_mode", "off") != "off":
                        pipe._ensure_fast_reranker()
                        if getattr(pipe, "_mb_store", None) is not None and (pipe._mb_store.get("tvecs") or {}):
                            pipe._shortlist_3bb_candidates(pipe._mb_store, [0], None, top_k=1)
                            pipe._ensure_mb_packed_and_hubness(pipe._mb_store)
                    tr_ok = False
                    if getattr(pipe, "translator", None) is not None:
                        tr_ok = bool(pipe.translator.preload())
                    st.finish_stage(
                        "fast_reranker",
                        "ready",
                        f"FR={rt['fast_reranker_mode']}, VI→EN={rt['translator_backend']} ({'ok' if tr_ok else 'off'})",
                    )
                except Exception as exc:
                    degraded = True
                    st.finish_stage("fast_reranker", "degraded", str(exc)[:120])

                if bool(rt["enable_llm"]):
                    st.start_stage("llm_chunker", "Đang nạp Qwen2.5-1.5B 4-bit NF4 lên GPU...")
                    try:
                        ok_llm = pipe.query_decomposer.preload()
                        if ok_llm:
                            pipe.query_decomposer.decompose(
                                "a person walks into a room picks up a cup then sits down",
                                mode="force_llm",
                            )
                            q_tag = getattr(pipe.query_decomposer.llm_backend, "_loaded_quant", None) or rt["llm_quant"]
                            st.finish_stage("llm_chunker", "ready", f"Loaded ({q_tag})")
                        else:
                            degraded = True
                            st.finish_stage("llm_chunker", "degraded", "Fallback rules-only")
                    except Exception as exc:
                        degraded = True
                        st.finish_stage("llm_chunker", "degraded", str(exc)[:120])
                else:
                    st.finish_stage("llm_chunker", "skipped", "Rules-only mode")

                if bool(rt["enable_vlm"]):
                    st.start_stage("vlm_reranker", "Đang nạp Qwen2.5-VL-3B 4-bit NF4 lên GPU...")
                    try:
                        ok_vlm = bool(pipe.vlm_reranker is not None and pipe.vlm_reranker.preload())
                        if ok_vlm:
                            st.finish_stage("vlm_reranker", "ready", "NF4 (top3, gate=0.32)")
                        else:
                            degraded = True
                            st.finish_stage("vlm_reranker", "degraded", "VLM unavailable")
                    except Exception as exc:
                        degraded = True
                        st.finish_stage("vlm_reranker", "degraded", str(exc)[:120])
                else:
                    st.finish_stage("vlm_reranker", "skipped", "Disabled")

                st.start_stage("warmup", "Kiểm tra đồng bộ trạng thái & sẵn sàng truy vấn...")
                st.finish_stage("warmup", "ready", "Ready")
                st.mark_ready(degraded=degraded)

            startup_loader = _unified_startup_loader
        else:
            pipeline, online_mb_enc, lean_flag = _build_unified_serve_pipeline(args, resolved_device, rt)
            try:
                pipeline.encode_texts(["warmup query"])
                if lean_flag:
                    pipeline._ensure_grounder_v2()
                    pipeline._ensure_multibackbone_store()
                    if pipeline.multibackbone_dense128_dir is not None:
                        pipeline._ensure_multibackbone_dense128_store()
                if online_mb_enc is not None:
                    online_mb_enc._ensure_sig400_loaded()
            except Exception:
                pass
    elif args.index_dir and Path(args.index_dir).exists():
        encoder = _get_encoder(args.model_path, device=resolved_device, mock=args.mock)
        engine = VisualRetrievalEngine.load(args.index_dir, encoder=encoder)

    app = create_app(
        engine=engine,
        resolver=resolver,
        ingest_dir=args.ingest_dir,
        snapshot_id=args.snapshot_id,
        pipeline=pipeline,
        startup_state=startup_state,
        startup_loader=startup_loader,
    )
    print(f"Starting VIDENTRA API server on http://{args.host}:{args.port}")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        if pipeline is not None:
            pipeline.close()
    return {"status": "stopped"}
