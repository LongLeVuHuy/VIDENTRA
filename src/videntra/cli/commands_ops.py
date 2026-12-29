"""CLI handlers for ingest, timeline, sampling, index, evidence, evaluate, doctor, and dataset."""
from __future__ import annotations

import json
import os
from pathlib import Path

from videntra.config.device import collect_environment_report, resolve_device

from .manifest import load_manifest


def _get_encoder(model_path: str | None, device: str | None = None, mock: bool = False):
    from videntra.encoders.siglip2 import MockSigLIP2Encoder, SigLIP2Encoder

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
    from videntra.registry.access import MediaResolver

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


def handle_ingest(args):
    from videntra.config.ingestion import IngestionConfig
    from videntra.ingestion.jobs import IngestionJobManager

    manifest_doc = load_manifest(args.manifest)
    if manifest_doc["kind"] != "media_asset":
        raise ValueError("Ingestion requires a media_asset manifest")
    cfg = IngestionConfig.from_file(args.config) if args.config else IngestionConfig()
    resolver = _build_resolver(args.asset_roots, manifest_doc.get("records", []))
    mgr = IngestionJobManager(config=cfg, output_dir=args.output, resume=args.resume)
    report = mgr.execute_manifest(manifest_doc["records"], resolver=resolver, for_inference=not args.audit_mode)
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
    from videntra.timeline.ledger import read_frame_record

    ledger_path = args.ledger
    if ledger_path is None:
        import re

        safe_vid = re.sub(r'[<>:"/\\|?*]', "_", args.video_id)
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
    from videntra.config.ingestion import SamplingConfig
    from videntra.ingestion.decode import decode_frames
    from videntra.sampling.compare import compare_sampling_strategies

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
                frames, base_config=base_cfg, strategies=strategies, video_id=vid
            )
            comparison_results.append({"video_id": vid, "strategies": [asdict(m) for m in metrics_list]})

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


def handle_index_build(args):
    import re
    from videntra.retrieval.visual import VisualRetrievalEngine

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
        safe_vid = re.sub(r'[<>:"/\\|?*]', "_", vid)
        media_path = None
        if resolver:
            try:
                media_path = resolver.resolve(vid, for_inference=not args.audit_mode)
            except Exception:
                media_path = None
        if media_path is None and rec.get("local_path"):
            lp = Path(rec["local_path"])
            if lp.is_file():
                media_path = lp
        if not media_path or not Path(media_path).is_file():
            continue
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


def handle_evidence_build(args):
    import re
    import pyarrow.parquet as pq
    from videntra.asr.alignment import TimelineAligner
    from videntra.asr.transcription import MockASRTranscriber
    from videntra.asr.vad import VoiceActivityDetector, extract_audio_mono
    from videntra.evidence.store import EvidenceStore
    from videntra.ocr.detection import OCRDetector
    from videntra.ocr.tracking import FrameOCRObservation, OCRTracker
    from videntra.timeline.ledger import exact_seek_frame

    manifest_doc = load_manifest(args.manifest)
    modalities = {m.strip().lower() for m in args.modalities.split(",")}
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
        from videntra.asr.transcription import FasterWhisperTranscriber
        from videntra.ocr.recognition import GeneralOCRRecognizer

        ocr_recognizer = GeneralOCRRecognizer()
        asr_transcriber_real = FasterWhisperTranscriber()

    total_ocr_tracks = 0
    total_asr_segments = 0

    for rec in manifest_doc["records"]:
        vid = rec["video_id"]
        safe_vid = re.sub(r'[<>:"/\\|?*]', "_", vid)
        media_path = None
        if resolver:
            try:
                media_path = resolver.resolve(vid, for_inference=not args.audit_mode)
            except Exception:
                media_path = None
        if media_path is None and rec.get("local_path"):
            lp = Path(rec["local_path"])
            if lp.is_file():
                media_path = lp
        if not media_path or not Path(media_path).is_file():
            continue
        tl_files = list(ingest_dir.glob(f"timeline/{safe_vid}/*/frames.parquet"))
        ledger_path = tl_files[0] if tl_files else None

        if "ocr" in modalities and ledger_path:
            probe_files = list(ingest_dir.glob(f"timeline/{safe_vid}/*/ocr_probes.parquet"))
            if not probe_files:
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
                            for b in detector.detect(frame.pixels):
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
                    st_sample = int(v_seg.start_us * 16 / 1000)
                    end_sample = min(len(audio_samples), int(v_seg.end_us * 16 / 1000))
                    t_res = asr_transcriber.transcribe_chunk(audio_samples[st_sample:end_sample])
                    segments.append(aligner.create_aligned_segment(vid, v_seg, t_res))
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

    report = evaluate_predictions(_read_jsonl(Path(args.predictions)), _read_jsonl(Path(args.ground_truth)))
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
    from videntra.registry.datasets import DatasetRegistryManager

    mgr = DatasetRegistryManager(data_root=args.data_root, asset_roots_path=args.asset_roots)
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
        return mgr.remove_dataset(args.name, confirm=args.yes, prune_processed=args.prune_processed)
    if args.action == "verify":
        return mgr.verify(args.name, db_path=args.db_path)
    raise ValueError(f"Unknown dataset action: {args.action}")
