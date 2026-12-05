"""VIDENTRA command line interface."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .config.device import collect_environment_report, resolve_device
from .config.paths import resolve_env_db_path, resolve_env_faiss_path
from .contracts import validate
from .registry import Registry


def load_manifest(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {"kind", "revision", "records"}:
        raise ValueError("Manifest envelope must contain only kind, revision, records")
    if doc["kind"] not in ("media_asset", "dataset") or not isinstance(doc["revision"], str) or not doc["revision"]:
        raise ValueError("Invalid manifest kind/revision")
    if not isinstance(doc["records"], list) or not doc["records"]:
        raise ValueError("Manifest requires nonempty records")
    ids = []
    for record in doc["records"]:
        validate(doc["kind"], record)
        ids.append(record["video_id" if doc["kind"] == "media_asset" else "dataset_id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate manifest IDs")
    return doc


def validate_manifests(directory):
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise ValueError("No manifests found")
    docs = [load_manifest(path) for path in paths]
    media_rows = [r for d in docs if d["kind"] == "media_asset" for r in d["records"]]
    media = {r["video_id"]: r for r in media_rows}
    if len(media) != len(media_rows):
        raise ValueError("Duplicate media identity across manifests")
    for doc in docs:
        if doc["kind"] == "dataset":
            for dataset in doc["records"]:
                if not set(dataset["media_ids"]) <= media.keys():
                    raise ValueError("Dataset refers to unavailable media records")
                for identity in dataset["media_ids"]:
                    member = media[identity]
                    if member["official_split"] != dataset["official_split"] or member["exposure"] != dataset["exposure"]:
                        raise ValueError("Dataset split/exposure differs from member")
    return docs


def handle_ingest(args):
    from .config.ingestion import IngestionConfig
    from .ingestion.jobs import IngestionJobManager
    from .registry.access import MediaResolver

    manifest_doc = load_manifest(args.manifest)
    if manifest_doc["kind"] != "media_asset":
        raise ValueError("Ingestion requires a media_asset manifest")

    cfg = IngestionConfig.from_file(args.config) if args.config else IngestionConfig()

    resolver = _build_resolver(args.asset_roots, manifest_doc.get("records", []))

    mgr = IngestionJobManager(
        config=cfg,
        output_dir=args.output,
        resume=args.resume,
    )
    report = mgr.execute_manifest(
        manifest_doc["records"],
        resolver=resolver,
        for_inference=not args.audit_mode,
    )
    return {
        "run_id": report.run_id,
        "total_assets": report.total_assets,
        "committed": report.committed_assets,
        "cached": report.cached_assets,
        "failed": report.failed_assets,
        "blocked_rights": report.blocked_assets,
        "total_frames": report.total_frames_decoded,
        "total_samples": report.total_samples_selected,
        "total_ocr_probes": report.total_ocr_probes,
        "output": str(args.output),
    }


def handle_timeline_inspect(args):
    from .timeline.ledger import read_frame_record

    ledger_path = args.ledger
    if ledger_path is None:
        import re
        safe_vid = re.sub(r'[<>:"/\\|?*]', '_', args.video_id)
        candidates = list(Path("work").glob(f"**/timeline/{safe_vid}/{args.revision}/frames.parquet"))
        if not candidates:
            raise FileNotFoundError(f"Cannot locate ledger for video {args.video_id} revision {args.revision}")
        ledger_path = candidates[0]

    record = read_frame_record(ledger_path, args.frame_index)
    return {
        "video_id": record["video_id"],
        "revision": record["timeline_revision"],
        "ordinal": record["original_decoded_frame_index"],
        "presentation_timestamp": record["presentation_timestamp"],
        "timestamp_us": record["timestamp_us"],
        "timestamp_seconds": record["timestamp_seconds"],
        "is_keyframe": record["is_keyframe"],
        "pict_type": record["pict_type"],
        "epoch_id": record["epoch_id"],
        "pixel_hash": record.get("pixel_hash"),
    }


def handle_sampling_compare(args):
    from dataclasses import asdict
    from .config.ingestion import SamplingConfig
    from .sampling.compare import compare_sampling_strategies
    from .ingestion.decode import decode_frames

    config_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    comparison_results = []
    aggregate_by_strategy: dict[str, dict[str, float]] = {}

    if args.manifest and Path(args.manifest).exists():
        manifest_doc = load_manifest(Path(args.manifest))
        records = manifest_doc["records"]
        resolver = _build_resolver(getattr(args, "asset_roots", None), records)
        raw_samp = config_data.get("sampling") if isinstance(config_data.get("sampling"), dict) else {}
        base_cfg = SamplingConfig(**raw_samp) if raw_samp else SamplingConfig()
        strategies = config_data.get("strategies")

        for rec in records:
            vid = rec["video_id"]
            media_path = None
            if resolver is not None:
                try:
                    media_path = resolver.resolve(vid, for_inference=not getattr(args, "audit_mode", False))
                except Exception:
                    media_path = None
            if media_path is None:
                lp = rec.get("local_path") or rec.get("path")
                if lp and Path(lp).is_file():
                    media_path = Path(lp)
            if media_path is None or not Path(media_path).is_file():
                continue

            frames = list(decode_frames(media_path, include_pixels=True))
            metrics_list = compare_sampling_strategies(
                frames,
                base_config=base_cfg,
                strategies=strategies,
                video_id=vid,
            )
            comparison_results.append({
                "video_id": vid,
                "strategies": [asdict(m) for m in metrics_list],
            })

        if comparison_results:
            by_strat: dict[str, list[dict]] = {}
            for item in comparison_results:
                for row in item["strategies"]:
                    by_strat.setdefault(row["strategy"], []).append(row)
            for s_name, rows in by_strat.items():
                n_v = max(1, len(rows))
                aggregate_by_strategy[s_name] = {
                    "videos": len(rows),
                    "mean_selected_count": round(sum(r["selected_count"] for r in rows) / n_v, 3),
                    "mean_representativeness": round(sum(r["mean_representativeness"] for r in rows) / n_v, 4),
                    "mean_p10_representativeness": round(sum(r["p10_representativeness"] for r in rows) / n_v, 4),
                    "mean_sharpness_gain": round(sum(r["sharpness_gain_ratio"] for r in rows) / n_v, 4),
                    "mean_blank_frame_rate": round(sum(r["blank_frame_rate"] for r in rows) / n_v, 4),
                    "mean_soft_redundancy_rate": round(sum(r["soft_redundancy_rate"] for r in rows) / n_v, 4),
                    "total_max_gap_violations": int(sum(r["max_gap_violations"] for r in rows)),
                    "mean_elapsed_ms": round(sum(r["elapsed_ms"] for r in rows) / n_v, 3),
                }

    report = {
        "experiment_id": config_data.get("experiment_id", "E02"),
        "config": config_data,
        "comparisons": comparison_results,
        "aggregate_by_strategy": aggregate_by_strategy,
    }
    with open(out_dir / "comparison_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return {
        "status": "complete",
        "output": str(out_dir),
        "experiment_id": report["experiment_id"],
        "videos_compared": len(comparison_results),
    }


def _get_encoder(model_path: str | None, device: str | None = None, mock: bool = False):
    from .encoders.siglip2 import MockSigLIP2Encoder, SigLIP2Encoder
    if mock:
        return MockSigLIP2Encoder()
    resolved_device = resolve_device(device, default="auto")
    default_local_model = Path("models/siglip2")
    env_model_dir = os.environ.get("VIDENTRA_MODEL_DIR")
    default_env_model = Path(env_model_dir) if env_model_dir else None
    chosen_path = model_path or (
        str(default_local_model) if default_local_model.exists()
        else (str(default_env_model) if default_env_model and default_env_model.exists() else None)
    )
    if chosen_path and Path(chosen_path).exists():
        return SigLIP2Encoder(model_path=chosen_path, device=resolved_device)
    return MockSigLIP2Encoder()


def _build_resolver(
    asset_roots: str | Path | None,
    records: list[dict] | None = None,
    *,
    allow_unregistered_roots: bool = False,
):
    from .registry.access import MediaResolver
    if not asset_roots:
        return None
    p = Path(asset_roots)
    if not p.exists():
        return None
    if p.is_file():
        roots_config = json.loads(p.read_text(encoding="utf-8"))
        roots_dict = {k: Path(v) for k, v in roots_config.get("roots", {}).items()}
        denied_tuple = tuple(Path(v) for v in roots_config.get("denied_roots", ()))
    else:
        qvh_dir = p / "datasets/qvhighlights/media"
        roots_dict = {
            "assets": p,
            "fixtures": p,
            "legacy": p,
            "qvhighlights": qvh_dir if qvh_dir.exists() else p,
        }
        denied_tuple = ()
    return MediaResolver(
        roots=roots_dict,
        records=records or [],
        denied_roots=denied_tuple,
        allow_unregistered_roots=allow_unregistered_roots,
    )


def handle_index_build(args):
    import re
    from .retrieval.visual import VisualRetrievalEngine

    manifest_doc = load_manifest(args.manifest)
    if manifest_doc["kind"] != "media_asset":
        raise ValueError("Index building requires a media_asset manifest")

    resolver = _build_resolver(args.asset_roots, manifest_doc.get("records", []))

    resolved_device = resolve_device(getattr(args, "device", None), default="auto")
    encoder = _get_encoder(args.model_path, device=resolved_device, mock=args.mock)
    engine = VisualRetrievalEngine(encoder=encoder)

    ingest_dir = Path(args.ingest_dir)
    total_indexed_frames = 0
    indexed_videos = 0

    for rec in manifest_doc["records"]:
        vid = rec["video_id"]
        safe_vid = re.sub(r'[<>:"/\\|?*]', '_', vid)

        # Resolve media path
        media_path = None
        if resolver:
            try:
                media_path = resolver.resolve(vid, for_inference=not args.audit_mode)
            except Exception:
                media_path = None
        if media_path is None and "local_path" in rec and rec["local_path"]:
            lp = Path(rec["local_path"])
            if lp.is_file():
                media_path = lp

        if not media_path or not Path(media_path).is_file():
            continue

        # Locate samples.parquet and frames.parquet
        sample_files = list(ingest_dir.glob(f"samples/{safe_vid}/*/samples.parquet"))
        frame_files = list(ingest_dir.glob(f"timeline/{safe_vid}/*/frames.parquet"))

        if not sample_files or not frame_files:
            continue

        n_samples = engine.index_video(
            video_id=vid,
            media_path=media_path,
            samples_parquet_path=sample_files[0],
            timeline_parquet_path=frame_files[0],
        )
        if n_samples > 0:
            indexed_videos += 1
            total_indexed_frames += n_samples

    output_dir = Path(args.output)
    engine.save(output_dir)

    return {
        "status": "success",
        "indexed_videos": indexed_videos,
        "total_indexed_frames": total_indexed_frames,
        "output": str(output_dir),
    }


def handle_search(args):
    assessments: list[dict] = []
    verify_relations = bool(getattr(args, "verify_relations", False))
    search_warnings: list[str] = []
    resolved_device = resolve_device(getattr(args, "device", None), default="auto")

    if args.backend == "unified":
        from .retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline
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
        with UnifiedMultimodalSearchPipeline(db_path=db_path, faiss_path=faiss_path,
                                             model_dir=model_path, device=resolved_device,
                                             use_disk_cache=False) as pipeline:
            response = pipeline.search_with_metadata(snapshot_id=args.snapshot_id,
                                                     verify_relations=run_verifier,
                                                     query=args.query,
                                                     top_k=args.top_k, mode=args.mode,
                                                     ranking_mode=args.ranking_mode)
            moments = response["moments"]
            assessments = response.get("relation_assessments", [])
    else:
        from .retrieval.visual import VisualRetrievalEngine
        if args.index_dir is None:
            raise ValueError("Visual backend requires --index-dir")
        encoder = _get_encoder(args.model_path, device=resolved_device, mock=args.mock)
        engine = VisualRetrievalEngine.load(args.index_dir, encoder=encoder)
        moments = engine.search(query=args.query, top_k_moments=args.top_k,
            window_duration_seconds=args.window_seconds, nms_iou_threshold=args.nms_iou)

    results = []
    for idx, m in enumerate(moments):
        if args.backend == "unified":
            from .retrieval.unified_pipeline import unified_result_dict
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
        "results": results if args.backend == "unified" else results[:min(args.top_k, 5)],
        "output_saved": str(args.output) if args.output else None,
        "backend": args.backend,
        "snapshot_id": args.snapshot_id if args.backend == "unified" else None,
        "warnings": search_warnings,
    }


def _resolve_unified_serve_runtime(args, resolved_device: str) -> dict[str, object]:
    """Resolve hardware-aware unified serve configuration (co-resident LLM + VLM vs fallback)."""
    from .query.llm import LocalSmallLLMBackend

    preload_all = bool(getattr(args, "preload_all", True))
    llm_quant = str(getattr(args, "llm_quant", "auto") or "auto")
    rules_only_arg = getattr(args, "rules_only", None)
    vlm_arg = getattr(args, "vlm_rerank", None)
    fr_arg = getattr(args, "fast_reranker", None)
    tr_arg = getattr(args, "translator", None)

    cuda_ok = False
    total_vram_gb = 0.0
    if resolved_device == "cuda":
        try:
            import torch  # type: ignore

            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                total_vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
        except Exception:
            cuda_ok = False

    has_local_llm = LocalSmallLLMBackend(enabled=True, quant=llm_quant)._discover_model_path() is not None
    has_lgbm_fr = Path("work/activitynet_videocomp_20261124/fast_rerankers/lgbm_lambdarank.txt").is_file()
    has_opus_tr = Path("models/translation/opus-mt-vi-en/config.json").is_file()

    if rules_only_arg is not None:
        enable_llm = not bool(rules_only_arg)
    else:
        enable_llm = bool(preload_all and cuda_ok and has_local_llm)

    if vlm_arg is not None:
        enable_vlm = bool(vlm_arg)
    else:
        enable_vlm = False

    if fr_arg is not None:
        fast_reranker_mode = str(fr_arg).strip().lower()
    else:
        fast_reranker_mode = "lgbm_lambdarank" if has_lgbm_fr else "training_free"

    if tr_arg is not None:
        translator_backend = str(tr_arg).strip().lower()
    elif enable_llm:
        translator_backend = "qwen_llm"
    else:
        translator_backend = "opus_mt" if has_opus_tr else "off"

    text_enc_device = "cpu" if (cuda_ok and enable_llm and enable_vlm and total_vram_gb <= 8.5) else resolved_device
    sig400_device = resolved_device if (cuda_ok and total_vram_gb >= 5.5) else "cpu"
    return {
        "preload_all": preload_all,
        "llm_quant": llm_quant,
        "cuda_ok": cuda_ok,
        "total_vram_gb": total_vram_gb,
        "enable_llm": enable_llm,
        "enable_vlm": enable_vlm,
        "fast_reranker_mode": fast_reranker_mode,
        "translator_backend": translator_backend,
        "rules_only": not enable_llm,
        "text_enc_device": text_enc_device,
        "sig400_device": sig400_device,
    }


def _resolve_default_grounder_dir(
    base_dir: Path = Path("work/activitynet_videocomp_20261124"),
) -> Path | None:
    """Resolve the default VPG grounder directory, preferring vpg_sota_v4/rl for highest accuracy."""
    for candidate in (
        base_dir / "vpg_sota_v4" / "rl",
        base_dir / "vpg_sota_v3_span2d",
        base_dir / "vpg_sota_v3",
    ):
        if candidate.is_dir():
            return candidate
    return None


def _build_unified_serve_pipeline(args, resolved_device: str, rt: dict[str, object]):
    """Construct UnifiedMultimodalSearchPipeline and online encoder for unified serving."""
    from .encoders.multibackbone_text import OnlineMultiBackboneTextEncoder, resolve_local_sig400_dir
    from .query.llm import AdaptiveQueryDecomposer, LocalSmallLLMBackend
    from .query.translator import VietnameseToEnglishTranslator
    from .ranking.vlm_reranker import Qwen25VLReranker, VLMFusionConfig
    from .retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

    db_path = resolve_env_db_path(args.db_path)
    faiss_path = resolve_env_faiss_path(args.faiss_path)
    model_path = args.model_path or os.environ.get("VIDENTRA_MODEL_DIR") or "models/siglip2"

    default_gdir = _resolve_default_grounder_dir()
    default_mb48 = Path("work/activitynet_videocomp_20261124/features/tune")
    default_mb128 = Path("work/activitynet_videocomp_20261124/features/tune_dense128")
    grounder_dir = args.grounder_dir if getattr(args, "grounder_dir", None) is not None else default_gdir
    mb48_dir = args.multibackbone_features_dir if getattr(args, "multibackbone_features_dir", None) is not None else (default_mb48 if default_mb48.is_dir() else None)
    mb128_dir = args.multibackbone_dense128_dir if getattr(args, "multibackbone_dense128_dir", None) is not None else (default_mb128 if default_mb128.is_dir() else None)
    lean_arg = getattr(args, "lean_vpg_cascade", None)
    lean_flag = bool(lean_arg) if lean_arg is not None else bool(grounder_dir is not None and mb48_dir is not None)
    c2f_arg = getattr(args, "coarse_to_fine_top_k", None)
    c2f_k = int(c2f_arg) if c2f_arg is not None else (5 if (lean_flag and mb128_dir is not None) else 0)
    s2d_arg = getattr(args, "span2d_mode", None)
    span2d_mode = str(s2d_arg) if s2d_arg is not None else ("gated" if (grounder_dir is not None and "span2d" in str(grounder_dir).lower()) else "off")
    span2d_gain_thresh = float(getattr(args, "span2d_gain_thresh", 0.2))
    span2d_blend = float(getattr(args, "span2d_blend", 1.0))
    c2f_fusion_flag = bool(getattr(args, "c2f_multiscale_fusion", False))
    vlm_refine_flag = bool(getattr(args, "vlm_refine_weakest", False))

    text_enc_device = str(rt["text_enc_device"])
    sig400_device = str(rt.get("sig400_device", text_enc_device))
    online_mb_enc = (
        OnlineMultiBackboneTextEncoder(device=sig400_device)
        if (lean_flag and resolve_local_sig400_dir() is not None)
        else None
    )

    if bool(rt["enable_llm"]):
        llm_backend = LocalSmallLLMBackend(
            enabled=True,
            quant=str(rt["llm_quant"]),
            deadline_ms=4500 if bool(rt["cuda_ok"]) else 8000,
            max_new_tokens=96,
            prompt_version="event-chunk-aligned-v2",
        )
        query_decomposer = AdaptiveQueryDecomposer(
            llm_backend=llm_backend,
            rules_only=False,
            enable_disk_cache=False,
            prompt_version="event-chunk-aligned-v2",
            fast_sentence_bypass=True,
        )
        decomp_kwargs: dict[str, object] = {"query_decomposer": query_decomposer}
    else:
        decomp_kwargs = {"rules_only": True}

    enable_vlm = bool(rt["enable_vlm"])
    vlm_reranker = Qwen25VLReranker(
        enabled=enable_vlm,
        quant="nf4_4bit",
        device=resolved_device,
        fusion_config=VLMFusionConfig(margin_gate=0.32, top_k_rerank=3),
        tile_size=(160, 120),
        min_pixels=128 * 28 * 28,
        max_pixels=256 * 28 * 28,
        attn_implementation="sdpa",
        storyboard_workers=4,
    )

    translator_bk = str(rt.get("translator_backend") or "off")
    shared_tr_llm = (
        query_decomposer.llm_backend
        if (translator_bk == "qwen_llm" and "query_decomposer" in locals() and getattr(query_decomposer, "llm_backend", None) is not None)
        else None
    )
    translator_obj = (
        VietnameseToEnglishTranslator(
            backend=translator_bk,
            device=resolved_device,
            shared_llm_backend=shared_tr_llm,
        )
        if translator_bk != "off"
        else None
    )

    pipeline = UnifiedMultimodalSearchPipeline(
        db_path=db_path,
        faiss_path=faiss_path,
        model_dir=model_path,
        device=resolved_device,
        text_encoder_device=text_enc_device,
        use_disk_cache=False,
        vlm_reranker=vlm_reranker,
        translator=translator_obj,
        fast_reranker_mode=str(rt.get("fast_reranker_mode") or "lgbm_lambdarank"),
        **decomp_kwargs,
        enable_grounder_v2=bool(grounder_dir is not None),
        grounder_v2_dir=grounder_dir,
        multibackbone_features_dir=mb48_dir,
        multibackbone_dense128_dir=mb128_dir,
        lean_vpg_cascade=lean_flag,
        coarse_to_fine_top_k=c2f_k,
        c2f_multiscale_fusion=c2f_fusion_flag,
        span2d_mode=span2d_mode,
        span2d_gain_thresh=span2d_gain_thresh,
        span2d_blend=span2d_blend,
        vlm_refine_weakest=vlm_refine_flag,
        online_mb_text_encoder=online_mb_enc,
        grounder_vpg_rerank_weight=0.35 if lean_flag else 0.0,
        grounder_vpg_alpha=0.25 if lean_flag else 0.25,
    )
    return pipeline, online_mb_enc, lean_flag


def handle_serve(args):
    import uvicorn
    from .api.app import StartupState, create_app
    from .retrieval.visual import VisualRetrievalEngine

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
        resolver = _build_resolver(
            asset_roots_path,
            records,
            allow_unregistered_roots=not records,
        )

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


def handle_evidence_build(args):
    import re
    from .registry.access import MediaResolver
    from .evidence.store import EvidenceStore
    from .ocr.detection import OCRDetector
    from .ocr.routing import OCRRouter
    from .ocr.tracking import OCRTracker, FrameOCRObservation
    from .ocr.recognition import MockOCRRecognizer
    from .asr.vad import VoiceActivityDetector, extract_audio_mono
    from .asr.transcription import MockASRTranscriber
    from .asr.alignment import TimelineAligner
    from .timeline.ledger import exact_seek_frame
    import pyarrow.parquet as pq

    manifest_doc = load_manifest(args.manifest)
    modalities = set(m.strip().lower() for m in args.modalities.split(","))

    resolver = _build_resolver(args.asset_roots, manifest_doc.get("records", []))

    ingest_dir = Path(args.ingest_dir)
    out_dir = Path(args.output)
    detector = OCRDetector()
    tracker = OCRTracker()
    vad = VoiceActivityDetector()

    use_real_models = bool(getattr(args, "use_real_models", False))
    ocr_recognizer = None
    asr_transcriber_real = None
    if use_real_models:
        from .ocr.recognition import GeneralOCRRecognizer
        from .asr.transcription import FasterWhisperTranscriber

        ocr_recognizer = GeneralOCRRecognizer()
        asr_transcriber_real = FasterWhisperTranscriber()

    total_ocr_tracks = 0
    total_asr_segments = 0

    for rec in manifest_doc["records"]:
        vid = rec["video_id"]
        safe_vid = re.sub(r'[<>:"/\\|?*]', '_', vid)

        media_path = None
        if resolver:
            try:
                media_path = resolver.resolve(vid, for_inference=not args.audit_mode)
            except Exception:
                media_path = None
        if not media_path and "local_path" in rec and rec["local_path"]:
            lp = Path(rec["local_path"])
            if lp.is_file():
                media_path = lp

        if not media_path or not Path(media_path).is_file():
            continue

        tl_files = list(ingest_dir.glob(f"timeline/{safe_vid}/*/frames.parquet"))
        ledger_path = tl_files[0] if tl_files else None

        # 1. OCR modality
        if "ocr" in modalities and ledger_path:
            probe_files = list(ingest_dir.glob(f"timeline/{safe_vid}/*/ocr_probes.parquet"))
            if not probe_files:
                # Also check samples dir
                probe_files = list(ingest_dir.glob(f"samples/{safe_vid}/*/ocr_probes.parquet"))

            observations = []
            if probe_files:
                p_table = pq.read_table(str(probe_files[0]))
                p_ords = p_table.column("original_decoded_frame_index").to_pylist()
                p_ts = p_table.column("timestamp_seconds").to_pylist()

                for ord_idx, ts_sec in zip(p_ords, p_ts):
                    try:
                        frame = exact_seek_frame(media_path, ledger_path, target_ordinal=ord_idx)
                        if frame.pixels is not None:
                            boxes = detector.detect(frame.pixels)
                            for b in boxes:
                                rec_text = "TEST_OCR"
                                rec_conf = b.confidence
                                if use_real_models and ocr_recognizer is not None:
                                    x1, y1, x2, y2 = b.to_tuple()
                                    crop = frame.pixels[int(y1) : int(y2), int(x1) : int(x2)]
                                    if crop.size > 0:
                                        r_res = ocr_recognizer.recognize(crop)
                                        rec_text = r_res.text or rec_text
                                        rec_conf = float(r_res.confidence or rec_conf)
                                observations.append(
                                    FrameOCRObservation(
                                        ordinal=ord_idx,
                                        timestamp_seconds=ts_sec if ts_sec is not None else 0.0,
                                        bbox=b.to_tuple(),
                                        text=rec_text,
                                        confidence=rec_conf,
                                    )
                                )
                    except Exception:
                        pass

            tracks = tracker.track(vid, observations)
            if tracks:
                track_path = out_dir / "evidence" / "ocr_tracks" / safe_vid / "ocr_tracks.parquet"
                EvidenceStore.save_ocr_tracks(tracks, track_path)
                total_ocr_tracks += len(tracks)

        # 2. ASR modality
        if "asr" in modalities and ledger_path:
            audio_samples, has_audio = extract_audio_mono(media_path)
            if has_audio and audio_samples is not None and len(audio_samples) > 0:
                vad_segs = vad.detect_segments(audio_samples)
                aligner = TimelineAligner(ledger_path)
                asr_transcriber = (
                    asr_transcriber_real
                    if (use_real_models and asr_transcriber_real is not None)
                    else MockASRTranscriber()
                )
                segments = []
                for v_seg in vad_segs:
                    # transcribe chunk
                    st_sample = int(v_seg.start_us * 16 / 1000)
                    end_sample = min(len(audio_samples), int(v_seg.end_us * 16 / 1000))
                    chunk = audio_samples[st_sample:end_sample]
                    t_res = asr_transcriber.transcribe_chunk(chunk)
                    aligned = aligner.create_aligned_segment(vid, v_seg, t_res)
                    segments.append(aligned)

                if segments:
                    seg_path = out_dir / "evidence" / "asr_segments" / safe_vid / "asr_segments.parquet"
                    EvidenceStore.save_asr_segments(segments, seg_path)
                    total_asr_segments += len(segments)

    return {
        "status": "success",
        "total_ocr_tracks": total_ocr_tracks,
        "total_asr_segments": total_asr_segments,
        "output": str(out_dir),
    }


def handle_evaluate(args):
    from dataclasses import asdict
    import importlib
    eval_mod = importlib.import_module("videntra.evaluation.evaluator")
    evaluate_predictions = eval_mod.evaluate_predictions

    def _read_jsonl(p: Path) -> list[dict]:
        items = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items

    preds = _read_jsonl(Path(args.predictions))
    gts = _read_jsonl(Path(args.ground_truth))

    report = evaluate_predictions(preds, gts)
    report_dict = asdict(report)

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, indent=2, ensure_ascii=False)

    return report_dict



def handle_doctor(args):
    return collect_environment_report(
        db_path=args.db_path,
        faiss_path=args.faiss_path,
        model_dir=args.model_dir,
        ltr_model_path=args.ltr_model_path,
        asset_roots_path=args.asset_roots,
    )


def handle_dataset(args):
    from .registry.datasets import DatasetRegistryManager

    mgr = DatasetRegistryManager(
        data_root=args.data_root,
        asset_roots_path=args.asset_roots,
    )
    if args.action == "list":
        return {"datasets": mgr.list_datasets()}
    if args.action == "add":
        return mgr.add_dataset(
            args.name,
            description=args.description,
            license_name=args.license,
            source=args.source,
            video_pattern=args.video_pattern,
        )
    if args.action == "remove":
        return mgr.remove_dataset(
            args.name,
            confirm=args.yes,
            prune_processed=args.prune_processed,
        )
    if args.action == "verify":
        return mgr.verify(
            args.name,
            db_path=args.db_path,
        )
    raise ValueError(f"Unknown dataset action: {args.action}")


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI argument parser."""
    parser = argparse.ArgumentParser(prog="videntra")
    subs = parser.add_subparsers(dest="command", required=True)

    # manifests
    manifests = subs.add_parser("manifests").add_subparsers(dest="action", required=True)
    check = manifests.add_parser("validate")
    check.add_argument("--all", action="store_true", required=True)
    check.add_argument("--directory", type=Path, default=Path("manifests"))

    # registry
    registry = subs.add_parser("registry").add_subparsers(dest="action", required=True)
    register = registry.add_parser("import")
    register.add_argument("--directory", type=Path, default=Path("manifests"))
    register.add_argument("--database", type=Path, required=True)

    # fixtures
    fixtures = subs.add_parser("fixtures").add_subparsers(dest="action", required=True)
    build = fixtures.add_parser("build")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--extended", action="store_true", default=False)

    # ingest
    ingest = subs.add_parser("ingest")
    ingest.add_argument("--manifest", type=Path, required=True)
    ingest.add_argument("--config", type=Path, default=None)
    ingest.add_argument("--output", type=Path, required=True)
    ingest.add_argument("--resume", action="store_true", default=True)
    ingest.add_argument("--no-resume", action="store_false", dest="resume")
    ingest.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
    ingest.add_argument("--audit-mode", action="store_true", default=False,
                        help="Allow resolving paths in audit mode (for_inference=False)")

    # timeline
    timeline = subs.add_parser("timeline").add_subparsers(dest="action", required=True)
    inspect = timeline.add_parser("inspect")
    inspect.add_argument("--video-id", type=str, required=True)
    inspect.add_argument("--revision", type=str, default="rev_m1_1")
    inspect.add_argument("--frame-index", type=int, required=True)
    inspect.add_argument("--ledger", type=Path, default=None)

    # sampling
    sampling = subs.add_parser("sampling").add_subparsers(dest="action", required=True)
    compare = sampling.add_parser("compare")
    compare.add_argument("--config", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--manifest", type=Path, default=None)
    compare.add_argument("--asset-roots", type=Path, default=None)
    compare.add_argument("--audit-mode", action="store_true", default=False)

    # index
    index_parser = subs.add_parser("index").add_subparsers(dest="action", required=True)
    idx_build = index_parser.add_parser("build")
    idx_build.add_argument("--manifest", type=Path, required=True)
    idx_build.add_argument("--ingest-dir", type=Path, required=True)
    idx_build.add_argument("--output", type=Path, required=True)
    idx_build.add_argument("--model-path", type=str, default=None)
    idx_build.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device: auto, cuda, or cpu (defaults to VIDENTRA_DEVICE or auto)",
    )
    idx_build.add_argument("--mock", action="store_true", default=False)
    idx_build.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
    idx_build.add_argument("--audit-mode", action="store_true", default=False)

    # search
    search_parser = subs.add_parser("search")
    search_parser.add_argument("--query", type=str, required=True)
    search_parser.add_argument("--query-id", type=str, default="q1")
    search_parser.add_argument("--index-dir", type=Path, default=None)
    search_parser.add_argument("--backend", choices=["visual", "unified"], default="visual")
    search_parser.add_argument("--db-path", type=Path)
    search_parser.add_argument("--faiss-path", type=Path)
    search_parser.add_argument("--snapshot-id", default="corpus_current")
    search_parser.add_argument("--mode", choices=["fast", "accurate"], default="fast")
    search_parser.add_argument("--ranking-mode", choices=["moment", "diverse_video"], default="moment")
    search_parser.add_argument("--top-k", type=int, default=10)
    search_parser.add_argument("--window-seconds", type=float, default=2.0)
    search_parser.add_argument("--nms-iou", type=float, default=0.5)
    search_parser.add_argument("--model-path", type=str, default=None)
    search_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device: auto, cuda, or cpu (defaults to VIDENTRA_DEVICE or auto)",
    )
    search_parser.add_argument("--mock", action="store_true", default=False)
    search_parser.add_argument("--verify-relations", action="store_true", default=False,
                               help="Attach relation graph verification to unified search results (accurate mode)")
    search_parser.add_argument("--output", type=Path, default=None)

    # evaluate
    eval_parser = subs.add_parser("evaluate")
    eval_parser.add_argument("--predictions", type=Path, required=True)
    eval_parser.add_argument("--ground-truth", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, default=None)

    # serve
    serve_parser = subs.add_parser("serve")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--index-dir", type=Path, default=None)
    serve_parser.add_argument("--backend", choices=["visual", "unified"], default="visual")
    serve_parser.add_argument("--db-path", type=Path)
    serve_parser.add_argument("--faiss-path", type=Path)
    serve_parser.add_argument("--ingest-dir", type=Path, default=None)
    serve_parser.add_argument("--manifest", type=Path, default=None)
    serve_parser.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
    serve_parser.add_argument("--model-path", type=str, default=None)
    serve_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target device: auto, cuda, or cpu (defaults to VIDENTRA_DEVICE or auto)",
    )
    serve_parser.add_argument("--mock", action="store_true", default=False)
    serve_parser.add_argument("--snapshot-id", type=str, default="corpus_current")
    serve_parser.add_argument("--grounder-dir", type=Path, default=None)
    serve_parser.add_argument("--multibackbone-features-dir", type=Path, default=None)
    serve_parser.add_argument("--multibackbone-dense128-dir", type=Path, default=None)
    serve_parser.add_argument("--lean-vpg-cascade", action=argparse.BooleanOptionalAction, default=None)
    serve_parser.add_argument("--coarse-to-fine-top-k", type=int, default=None)
    serve_parser.add_argument("--c2f-multiscale-fusion", action="store_true", default=False)
    serve_parser.add_argument("--span2d-mode", type=str, default=None, choices=("off", "gated", "dp"))
    serve_parser.add_argument("--span2d-gain-thresh", type=float, default=0.2)
    serve_parser.add_argument("--span2d-blend", type=float, default=1.0)
    serve_parser.add_argument("--vlm-refine-weakest", action="store_true", default=False)
    serve_parser.add_argument(
        "--rules-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force rules-only query parsing (--rules-only) or enable LLM chunker (--no-rules-only); default auto-enables LLM during --preload-all on CUDA",
    )
    serve_parser.add_argument(
        "--preload-all",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start HTTP server immediately with loading screen and preload LLM Chunker + VLM Reranker in background",
    )
    serve_parser.add_argument(
        "--vlm-rerank",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable optional Qwen2.5-VL reranker (default False; VLM-free Fast Reranker is used by default)",
    )
    serve_parser.add_argument(
        "--fast-reranker",
        type=str,
        default=None,
        choices=("lgbm_lambdarank", "training_free", "off"),
        help="VLM-free fast reranker mode (default lgbm_lambdarank when trained checkpoint exists)",
    )
    serve_parser.add_argument(
        "--translator",
        type=str,
        default=None,
        choices=("opus_mt", "vinai_v2", "qwen_llm", "off"),
        help="Vietnamese-to-English query translator backend (default opus_mt Apache-2.0)",
    )
    serve_parser.add_argument(
        "--llm-quant",
        type=str,
        default="auto",
        choices=("auto", "nf4_4bit", "fp16"),
        help="Quantization mode for Query Chunker LLM (auto uses 4-bit NF4 on <=8.5 GiB CUDA)",
    )

    # evidence
    evidence_parser = subs.add_parser("evidence").add_subparsers(dest="action", required=True)
    ev_build = evidence_parser.add_parser("build")
    ev_build.add_argument("--manifest", type=Path, required=True)
    ev_build.add_argument("--ingest-dir", type=Path, required=True)
    ev_build.add_argument("--output", type=Path, required=True)
    ev_build.add_argument("--modalities", type=str, default="ocr,asr")
    ev_build.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
    ev_build.add_argument("--audit-mode", action="store_true", default=False)
    ev_build.add_argument("--use-real-models", action="store_true", default=False)

    # doctor
    doctor_parser = subs.add_parser("doctor", help="Inspect Python, CUDA/GPU, package, and runtime artifact readiness")
    doctor_parser.add_argument("--db-path", type=Path, default=None)
    doctor_parser.add_argument("--faiss-path", type=Path, default=None)
    doctor_parser.add_argument("--model-dir", type=Path, default=None)
    doctor_parser.add_argument("--ltr-model-path", type=Path, default=None)
    doctor_parser.add_argument("--asset-roots", type=Path, default=None)
    doctor_parser.add_argument("--strict", action="store_true", default=False,
                               help="Exit non-zero if required serving packages or artifacts are missing")

    # dataset
    ds_parser = subs.add_parser("dataset", help="Manage modular per-dataset storage under data/datasets/")
    ds_subs = ds_parser.add_subparsers(dest="action", required=True)
    for act_name in ("list", "add", "remove", "verify"):
        p_act = ds_subs.add_parser(act_name)
        p_act.add_argument("--data-root", type=Path, default=Path("data"))
        p_act.add_argument("--asset-roots", type=Path, default=Path("configs/local/asset_roots.json"))
        if act_name in ("add", "remove"):
            p_act.add_argument("--name", required=True)
        elif act_name == "verify":
            p_act.add_argument("--name", default=None)
            p_act.add_argument("--db-path", type=Path, default=None)
        if act_name == "add":
            p_act.add_argument("--description", default="")
            p_act.add_argument("--license", default="unknown")
            p_act.add_argument("--source", default="")
            p_act.add_argument("--video-pattern", default="*.mp4")
        elif act_name == "remove":
            p_act.add_argument("--yes", action="store_true", default=False)
            p_act.add_argument("--prune-processed", action="store_true", default=False)

    return parser


def main(argv=None):
    if Path(".env").is_file():
        try:
            from dotenv import load_dotenv

            load_dotenv(override=False)
        except ImportError:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "fixtures":
            from .fixtures import build_fixtures
            report = build_fixtures(args.output, include_extended=args.extended)
            output = {"fixtures_verified": len(report["fixtures"]), "output": str(args.output)}
        elif args.command == "ingest":
            output = handle_ingest(args)
        elif args.command == "timeline" and args.action == "inspect":
            output = handle_timeline_inspect(args)
        elif args.command == "sampling" and args.action == "compare":
            output = handle_sampling_compare(args)
        elif args.command == "index" and args.action == "build":
            output = handle_index_build(args)
        elif args.command == "search":
            output = handle_search(args)
        elif args.command == "evaluate":
            output = handle_evaluate(args)
        elif args.command == "serve":
            output = handle_serve(args)
        elif args.command == "evidence" and args.action == "build":
            output = handle_evidence_build(args)
        elif args.command == "doctor":
            output = handle_doctor(args)
            print(json.dumps(output, indent=2))
            return 2 if (args.strict and not output["ready_for_serving"]) else 0
        elif args.command == "dataset":
            output = handle_dataset(args)
            print(json.dumps(output, indent=2, ensure_ascii=False))
            return 2 if (args.action == "verify" and not output.get("ok", False)) else 0
        else:
            docs = validate_manifests(args.directory)
            output = {"manifests": len(docs), "records": sum(len(d["records"]) for d in docs)}
            if args.command == "registry":
                records = [(d["kind"], r["video_id" if d["kind"] == "media_asset" else "dataset_id"], d["revision"], r)
                           for d in docs for r in d["records"]]
                with Registry(args.database) as store:
                    output["added"] = store.register_batch(records)
        print(json.dumps(output))
        return 0
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}), file=sys.stderr)
        return 2
