"""VIDENTRA Offline Processing & Storage Pipeline (RTX 3060 6GB Local-First).

Executes sequential 1-model-per-phase offline ingestion:
- Phase 1 (CPU): Media probing (PyAV), HybridAdaptiveSampler, atomic JPEG extraction.
- Phase 2a (GPU/CPU): SigLIP2 768d embeddings -> FAISS IndexFlatIP + hubness radii.
- Phase 2b (GPU/CPU): YOLOv8n batched detection + NMS -> FrameObjects & FrameObjectRuns.
- Phase 3 (OCR): RapidOCR PP-OCRv4 + routed VietOCR -> OCRObservations, OCREvidenceGroups, fts_ocr.
- Phase 4 (ASR): Language-routed Faster-Whisper -> PhoWhisper (vi-only) -> ASRSegments, fts_asr.
- Phase 5 (864d + E5 + Audit): 864d augmented cache, E5 dense text FAISS, storage integrity check.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import threading
import time
from typing import Any, Iterable, Sequence
import warnings
import numpy as np

# Force UTF-8 on Windows console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import av
import faiss

from videntra.asr.vad import extract_audio_mono
from videntra.config.device import resolve_device
from videntra.config.ingestion import DecodeConfig, SamplingConfig
from videntra.config.paths import (
    DEFAULT_AUGMENTED_EMBEDDINGS_PATH,
    DEFAULT_HUBNESS_RADII_PATH,
    DEFAULT_KEYFRAME_FAISS_PATH,
    DEFAULT_METADATA_DB_PATH,
    DEFAULT_PROCESSED_DIR,
)
from videntra.evidence.normalize import fold_diacritics, has_vietnamese_diacritics, normalize_text
from videntra.indexing.augmented_vector import (
    deduplicate_and_filter_frame_objects,
    rebuild_augmented_864d_cache,
)
from videntra.ingestion.decode import decode_frames
from videntra.ingestion.probe import ProbeResult, StreamInfo
from videntra.retrieval.visual import build_or_load_keyframe_hubness_radii
from videntra.sampling.hybrid import HybridAdaptiveSampler
from videntra.storage.database import OfflineMetadataStore, current_iso
from videntra.storage.grouping import ASREvidenceGrouper, OCREvidenceGrouper
from videntra.storage.integrity import verify_offline_storage_integrity

try:
    from scripts.extract_all_keyframes import _is_valid_jpeg, extract_video_keyframes
except ImportError:
    from extract_all_keyframes import _is_valid_jpeg, extract_video_keyframes

_MEDIA_EXTENSIONS = (".mp4", ".mkv", ".webm")


def print_progress(step_idx: int, total_steps: int, step_name: str, step_pct: float, overall_pct: float) -> None:
    """Print single-line formatted progress."""
    bar_len = 25
    filled = int(bar_len * (max(0.0, min(100.0, overall_pct)) / 100.0))
    bar = "█" * filled + "░" * (bar_len - filled)
    sys.stdout.write(
        f"\r[Bước {step_idx}/{total_steps}] {step_name:<28} | Bước: {step_pct:5.1f}% | Tổng: {overall_pct:5.1f}% [{bar}]"
    )
    sys.stdout.flush()
    if step_pct >= 100.0:
        sys.stdout.write("\n")


def _guard_and_backup_path(target_path: Path, i_understand_overwrite: bool, label: str) -> Path | None:
    """Require explicit overwrite flag and create *.bak-<timestamp> backup before overwriting."""
    if not target_path.exists():
        return None
    if not i_understand_overwrite:
        raise RuntimeError(
            f"Refusing to overwrite existing {label} at '{target_path}' without --i-understand-overwrite."
        )
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = target_path.with_name(f"{target_path.name}.bak-{ts}")
    shutil.copy2(target_path, backup_path)
    return backup_path


def _atomic_write_faiss(index: faiss.Index, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        faiss.write_index(index, str(tmp_path))
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_save_npy(arr: np.ndarray, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            np.save(fh, arr)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _get_ram_rss_mb() -> float | None:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def _reset_cuda_peak_stats() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _release_cuda_and_read_telemetry() -> dict[str, float | None]:
    ram_mb = _get_ram_rss_mb()
    peak_alloc = None
    peak_res = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_alloc = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
            peak_res = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return {
        "peak_ram_rss_mb": ram_mb,
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_res,
    }


def _register_windows_cuda_dlls() -> None:
    if sys.platform != "win32":
        return
    venv_sp = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
    candidates = [venv_sp / "torch" / "lib"]
    nvidia_dir = venv_sp / "nvidia"
    if nvidia_dir.is_dir():
        candidates.extend(p / "bin" for p in nvidia_dir.iterdir() if (p / "bin").is_dir())
    cur_path = os.environ.get("PATH", "")
    for d in candidates:
        if d.is_dir():
            d_str = str(d)
            if d_str not in cur_path:
                cur_path = d_str + os.pathsep + cur_path
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(d_str)
                except OSError:
                    pass
    os.environ["PATH"] = cur_path


def _load_split_video_ids(manifest_path: Path) -> dict[str, set[str]]:
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed: dict[str, set[str]] = {}
    for ds_name in ("activitynet", "youcook2"):
        section = doc.get(ds_name)
        if isinstance(section, dict) and section.get("gallery_video_ids"):
            allowed[ds_name] = {str(v) for v in section["gallery_video_ids"]}
    if not allowed and isinstance(doc.get("gallery_video_ids"), list):
        allowed["*"] = {str(v) for v in doc["gallery_video_ids"]}
    return allowed


def _probe_and_sample_one(
    dataset_name: str,
    v_path: Path,
    out_kf_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Probe video metadata, run HybridAdaptiveSampler streaming, and extract atomic JPEGs."""
    vid_id = v_path.stem
    resolved_path = v_path.resolve()
    with av.open(str(resolved_path)) as container:
        v_stream = container.streams.video[0] if container.streams.video else None
        a_stream = container.streams.audio[0] if container.streams.audio else None
        container_fmt = str(getattr(container.format, "name", None) or "unknown")
        dur_sec = (
            float(container.duration) / float(av.time_base)
            if container.duration is not None
            else 0.0
        )
        dur_ms = int(dur_sec * 1000.0) if dur_sec > 0 else 0
        fps = float(v_stream.average_rate or 25.0) if v_stream else 25.0
        tb_num = v_stream.time_base.numerator if v_stream and v_stream.time_base else 1
        tb_den = v_stream.time_base.denominator if v_stream and v_stream.time_base else 1000
        w = int(v_stream.width or 0) if v_stream else 0
        h = int(v_stream.height or 0) if v_stream else 0
        t_frames = int(v_stream.frames) if v_stream and v_stream.frames else int(fps * (dur_ms / 1000.0))
        has_audio = 1 if a_stream is not None else 0

        v_info = (
            StreamInfo(
                index=int(v_stream.index),
                codec_name=str(getattr(getattr(v_stream, "codec_context", None), "name", None) or "unknown"),
                codec_type="video",
                time_base_num=tb_num,
                time_base_den=tb_den,
                width=w or None,
                height=h or None,
                avg_frame_rate=str(v_stream.average_rate) if v_stream.average_rate else None,
                nb_frames=t_frames or None,
            )
            if v_stream is not None
            else None
        )
        a_info = None
        if a_stream is not None:
            a_tb = a_stream.time_base
            a_info = StreamInfo(
                index=int(a_stream.index),
                codec_name=str(getattr(getattr(a_stream, "codec_context", None), "name", None) or "unknown"),
                codec_type="audio",
                time_base_num=int(a_tb.numerator) if a_tb else 1,
                time_base_den=int(a_tb.denominator) if a_tb else 1000,
            )

    probe_res = ProbeResult(
        video_path=resolved_path,
        sha256="",
        container_format=container_fmt,
        duration_seconds=dur_sec,
        duration_us=int(round(dur_sec * 1_000_000)) if dur_sec else None,
        video_stream=v_info,
        audio_stream=a_info,
        has_video=v_info is not None,
        has_audio=a_info is not None,
        selected_video_stream_index=v_info.index if v_info is not None else None,
        selected_audio_stream_index=a_info.index if a_info is not None else None,
        raw_probe={"backend": "pyav_fast"},
    )

    vid_rec = {
        "video_id": vid_id,
        "dataset": dataset_name,
        "file_path": str(v_path),
        "duration_ms": dur_ms,
        "fps": fps,
        "time_base_num": tb_num,
        "time_base_den": tb_den,
        "width": w,
        "height": h,
        "total_frames": t_frames,
        "has_audio": has_audio,
        "status": "ingested",
    }

    out_kf_dir.mkdir(parents=True, exist_ok=True)
    samp_cfg = SamplingConfig.for_duration(dur_sec)
    sampler = HybridAdaptiveSampler(
        config=samp_cfg,
        video_id=vid_id,
        timeline_revision="rev_0",
    )
    decode_cfg = DecodeConfig(thread_count=4)
    for f in decode_frames(resolved_path, probe_result=probe_res, recipe=decode_cfg, include_pixels=True):
        sampler.process_frame(f)
        f.pixels = None
    manifest = sampler.finalize()

    target_frames = {
        s.original_decoded_frame_index: str(out_kf_dir / f"{s.original_decoded_frame_index:06d}.jpg")
        for s in manifest.samples
    }
    extract_video_keyframes(vid_id, str(v_path), target_frames)

    kf_rows: list[dict[str, Any]] = []
    for k_idx, s in enumerate(manifest.samples):
        kf_path = out_kf_dir / f"{s.original_decoded_frame_index:06d}.jpg"
        if not _is_valid_jpeg(kf_path):
            continue
        ts_us = int(s.timestamp_us or 0)
        pts = int(s.pts) if s.pts is not None else ts_us
        kf_rows.append({
            "keyframe_id": f"{vid_id}__kf_{k_idx:05d}",
            "video_id": vid_id,
            "keyframe_index": k_idx,
            "source_frame_index": int(s.original_decoded_frame_index),
            "pts": pts,
            "time_base": f"{tb_num}/{tb_den}",
            "timestamp_ms": int(ts_us // 1000),
            "keyframe_path": str(kf_path),
            "thumbnail_path": str(kf_path),
            "faiss_id": None,
            "phash": str(s.phash) if s.phash is not None else None,
            "sampling_reason": ",".join(s.reasons) if s.reasons else "adaptive",
        })
    return vid_rec, kf_rows


class OfflineProcessingPipeline:
    """Sequential phase-by-phase offline ingestion pipeline tailored for 6 GB VRAM."""

    def __init__(
        self,
        db_path: Path = DEFAULT_METADATA_DB_PATH,
        faiss_path: Path = Path("work/offline_scratch/faiss_index.bin"),
        raw_data_dir: Path = Path("data/datasets"),
        keyframes_dir: Path | None = None,
        models_dir: Path = Path("models"),
        encoder: Any | None = None,
        i_understand_overwrite: bool = False,
    ):
        self.db_path = Path(db_path)
        self.faiss_path = Path(faiss_path)
        self.raw_data_dir = Path(raw_data_dir)
        self.keyframes_dir = Path(keyframes_dir) if keyframes_dir is not None else None
        self.models_dir = Path(models_dir)
        self.encoder = encoder
        self.i_understand_overwrite = i_understand_overwrite
        self.store = OfflineMetadataStore(self.db_path)

    def _resolve_encoder(self, *, device: str = "auto", batch_size: int = 32) -> Any:
        if self.encoder is not None:
            return self.encoder
        try:
            from videntra.encoders.siglip2 import SigLIP2Config, SigLIP2Encoder

            siglip_dir = self.models_dir / "siglip2"
            cfg = SigLIP2Config(
                model_path=siglip_dir if siglip_dir.exists() else None,
                device=device,
                batch_size=int(batch_size),
            )
            encoder = SigLIP2Encoder(config=cfg)
            encoder.config.resolve_model_path()
            self.encoder = encoder
            return self.encoder
        except Exception as exc:
            raise NotImplementedError(
                f"Real SigLIP2Encoder is unavailable and placeholder embeddings are forbidden: {exc}"
            ) from exc

    def _keyframe_output_dir(self, dataset_name: str, video_id: str) -> Path:
        if self.keyframes_dir is not None:
            return self.keyframes_dir / video_id
        return self.raw_data_dir / dataset_name / "keyframes" / video_id

    def _discover_videos(
        self,
        *,
        dataset_filter: str | None = None,
        split_manifest: Path | None = None,
        video_limit: int | None = None,
        limit_activitynet: int | None = None,
        limit_youcook2: int | None = None,
    ) -> list[tuple[str, Path]]:
        if not self.raw_data_dir.is_dir():
            return []
        split_allowed = _load_split_video_ids(split_manifest) if split_manifest is not None else None
        req_ds = dataset_filter.lower().strip() if dataset_filter and dataset_filter.lower().strip() != "all" else None

        by_dataset: dict[str, list[tuple[str, Path]]] = {}
        for dataset_dir in sorted(self.raw_data_dir.iterdir(), key=lambda p: p.name.lower()):
            if not dataset_dir.is_dir():
                continue
            ds_name = dataset_dir.name
            ds_low = ds_name.lower()
            if req_ds and ds_low != req_ds:
                continue
            media_dir = dataset_dir / "media"
            if not media_dir.is_dir():
                continue

            allowed_ids: set[str] | None = None
            if split_allowed is not None:
                allowed_ids = split_allowed.get(ds_low) or split_allowed.get("*")
                if not allowed_ids:
                    continue

            files = sorted(
                (p for p in media_dir.iterdir() if p.is_file() and p.suffix.lower() in _MEDIA_EXTENSIONS),
                key=lambda p: p.stem,
            )
            ds_entries: list[tuple[str, Path]] = []
            for p in files:
                if allowed_ids is not None and p.stem not in allowed_ids:
                    continue
                ds_entries.append((ds_name, p))
            if ds_entries:
                by_dataset[ds_low] = ds_entries

        if limit_activitynet is not None and "activitynet" in by_dataset:
            by_dataset["activitynet"] = by_dataset["activitynet"][: max(0, int(limit_activitynet))]
        if limit_youcook2 is not None and "youcook2" in by_dataset:
            by_dataset["youcook2"] = by_dataset["youcook2"][: max(0, int(limit_youcook2))]

        merged: list[tuple[str, Path]] = []
        for ds_low in sorted(by_dataset):
            merged.extend(by_dataset[ds_low])
        if video_limit is not None:
            merged = merged[: max(0, int(video_limit))]
        return merged

    def _load_completed_jobs(self) -> set[tuple[str, str]]:
        with sqlite3.connect(str(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT video_id, stage FROM ProcessingJobs WHERE status = 'completed';"
            ).fetchall()
        return {(str(r[0]), str(r[1])) for r in rows}

    def run_all(
        self,
        video_limit: int | None = None,
        dataset_filter: str | None = None,
        i_understand_overwrite: bool | None = None,
        *,
        split_manifest: Path | None = None,
        limit_activitynet: int | None = None,
        limit_youcook2: int | None = None,
        resume: bool = False,
        prefer_vietocr: bool = False,
        force_vi_asr: bool = False,
        device: str = "auto",
        siglip_batch_size: int = 32,
        yolo_batch_size: int = 16,
        workers: int = 6,
        ocr_min_gap_sec: float = 3.0,
        augmented_path: Path | None = None,
        hubness_path: Path | None = None,
        e5_dir: Path | None = None,
        skip_e5: bool = False,
        telemetry_out: Path | None = None,
    ) -> dict[str, Any]:
        overwrite = self.i_understand_overwrite if i_understand_overwrite is None else i_understand_overwrite
        if self.faiss_path.exists() and not overwrite and not resume:
            raise RuntimeError(
                f"Refusing to overwrite existing FAISS index at '{self.faiss_path}' without --i-understand-overwrite."
            )

        resolved_device = resolve_device(device, default="auto")
        total_steps = 6
        start_time = time.perf_counter()
        phase_metrics: dict[str, Any] = {}

        print(f"\n{'='*75}")
        print("BẮT ĐẦU VIDENTRA OFFLINE PROCESSING & STORAGE PIPELINE")
        print(f"{'='*75}")
        print(f"Device          : {resolved_device}")
        print(f"Database target : {self.db_path}")
        print(f"FAISS target    : {self.faiss_path}")
        print(f"Raw data root   : {self.raw_data_dir}")
        if dataset_filter:
            print(f"Dataset filter  : {dataset_filter}")
        if split_manifest:
            print(f"Split manifest  : {split_manifest}")

        video_files = self._discover_videos(
            dataset_filter=dataset_filter,
            split_manifest=split_manifest,
            video_limit=video_limit,
            limit_activitynet=limit_activitynet,
            limit_youcook2=limit_youcook2,
        )
        total_vids = len(video_files)
        if total_vids == 0:
            print(f"Không tìm thấy video nào trong {self.raw_data_dir}/*/media.")
            return {"status": "no_videos"}

        completed_jobs = self._load_completed_jobs() if resume else set()
        target_video_ids = [p.stem for _, p in video_files]

        # ---------------------------------------------------------------------
        # PHA 1 (CPU): Đăng ký Video & Trích Keyframes hybrid_adaptive
        # ---------------------------------------------------------------------
        print(f"\n--- PHA 1/6 (CPU): Đăng ký & Trích Keyframes ({total_vids} videos) ---")
        t_p1 = time.perf_counter()
        pending_p1: list[tuple[str, Path]] = []
        for ds_name, v_path in video_files:
            if resume and (v_path.stem, "phase1_keyframes") in completed_jobs:
                continue
            pending_p1.append((ds_name, v_path))

        new_videos: list[dict[str, Any]] = []
        new_keyframes: list[dict[str, Any]] = []
        p1_errors: list[str] = []

        if pending_p1:
            done_cnt = 0
            max_w = max(1, min(int(workers), len(pending_p1)))
            if max_w == 1:
                for ds_name, v_path in pending_p1:
                    try:
                        v_rec, kfs = _probe_and_sample_one(
                            ds_name, v_path, self._keyframe_output_dir(ds_name, v_path.stem)
                        )
                        new_videos.append(v_rec)
                        new_keyframes.extend(kfs)
                    except Exception as exc:
                        p1_errors.append(f"{v_path.stem}: {exc}")
                    done_cnt += 1
                    pct = (done_cnt / len(pending_p1)) * 100.0
                    print_progress(1, total_steps, "Phase 1 Keyframes", pct, pct * 0.25)
            else:
                with ThreadPoolExecutor(max_workers=max_w) as executor:
                    futs = {
                        executor.submit(
                            _probe_and_sample_one,
                            ds_name,
                            v_path,
                            self._keyframe_output_dir(ds_name, v_path.stem),
                        ): v_path.stem
                        for ds_name, v_path in pending_p1
                    }
                    for fut in as_completed(futs):
                        vid = futs[fut]
                        try:
                            v_rec, kfs = fut.result()
                            new_videos.append(v_rec)
                            new_keyframes.extend(kfs)
                        except Exception as exc:
                            p1_errors.append(f"{vid}: {exc}")
                        done_cnt += 1
                        pct = (done_cnt / len(pending_p1)) * 100.0
                        print_progress(1, total_steps, "Phase 1 Keyframes", pct, pct * 0.25)

            if new_videos:
                now = current_iso()
                with self.store.transaction() as conn:
                    conn.executemany(
                        """
                        INSERT INTO Videos (
                            video_id, dataset, file_path, duration_ms, fps, time_base_num, time_base_den,
                            width, height, total_frames, has_audio, status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(video_id) DO UPDATE SET
                            dataset=excluded.dataset, file_path=excluded.file_path,
                            duration_ms=excluded.duration_ms, fps=excluded.fps,
                            time_base_num=excluded.time_base_num, time_base_den=excluded.time_base_den,
                            width=excluded.width, height=excluded.height,
                            total_frames=excluded.total_frames, has_audio=excluded.has_audio,
                            status=excluded.status, updated_at=excluded.updated_at;
                        """,
                        [
                            (
                                r["video_id"], r["dataset"], r["file_path"], int(r["duration_ms"]),
                                float(r["fps"]), int(r["time_base_num"]), int(r["time_base_den"]),
                                int(r["width"]), int(r["height"]), int(r["total_frames"]),
                                int(r["has_audio"]), r["status"], now, now,
                            )
                            for r in new_videos
                        ],
                    )
                    if new_keyframes:
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO Keyframes (
                                keyframe_id, video_id, keyframe_index, source_frame_index, pts, time_base,
                                timestamp_ms, keyframe_path, thumbnail_path, faiss_id, phash, sampling_reason, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            [
                                (
                                    k["keyframe_id"], k["video_id"], int(k["keyframe_index"]),
                                    int(k["source_frame_index"]), int(k["pts"]), str(k["time_base"]),
                                    int(k["timestamp_ms"]), str(k["keyframe_path"]), str(k["thumbnail_path"]),
                                    k["faiss_id"], k["phash"], k["sampling_reason"], now,
                                )
                                for k in new_keyframes
                            ],
                        )
                    conn.executemany(
                        """
                        INSERT INTO ProcessingJobs (
                            job_id, video_id, stage, status, progress_pct, error_message, worker, started_at, completed_at
                        ) VALUES (?, ?, ?, 'completed', 100.0, NULL, 'local_cpu', ?, ?)
                        ON CONFLICT(job_id) DO UPDATE SET status='completed', progress_pct=100.0, completed_at=excluded.completed_at;
                        """,
                        [
                            (f"{r['video_id']}__phase1_keyframes", r["video_id"], "phase1_keyframes", now, now)
                            for r in new_videos
                        ],
                    )
        else:
            print_progress(1, total_steps, "Phase 1 Keyframes", 100.0, 25.0)

        p1_elapsed = time.perf_counter() - t_p1
        phase_metrics["phase1_keyframes"] = {
            "elapsed_sec": round(p1_elapsed, 3),
            "videos_processed": len(pending_p1),
            "new_keyframes": len(new_keyframes),
            "errors": p1_errors[:10],
            "peak_ram_rss_mb": _get_ram_rss_mb(),
        }

        # Load current canonical video & keyframe lists from DB
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            all_videos = [
                dict(r)
                for r in conn.execute(
                    "SELECT video_id, dataset, file_path, duration_ms, has_audio FROM Videos ORDER BY video_id;"
                ).fetchall()
            ]
            all_keyframes = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT keyframe_id, video_id, keyframe_index, source_frame_index, pts, time_base,
                           timestamp_ms, keyframe_path, faiss_id
                    FROM Keyframes
                    ORDER BY video_id ASC, keyframe_index ASC;
                    """
                ).fetchall()
            ]

        # ---------------------------------------------------------------------
        # PHA 2a (GPU/CPU): SigLIP2 Embeddings -> FAISS 768d + Hubness Radii
        # ---------------------------------------------------------------------
        print(f"\n--- PHA 2a/6 ({resolved_device}): SigLIP2 Embeddings ({len(all_keyframes)} keyframes) ---")
        t_p2a = time.perf_counter()
        _reset_cuda_peak_stats()
        encoder = self._resolve_encoder(device=resolved_device, batch_size=siglip_batch_size)

        existing_vecs = np.zeros((0, 768), dtype=np.float32)
        unindexed_kfs = [kf for kf in all_keyframes if kf["faiss_id"] is None]
        indexed_kfs = [kf for kf in all_keyframes if kf["faiss_id"] is not None]

        if indexed_kfs and self.faiss_path.is_file() and resume:
            idx_existing = faiss.read_index(str(self.faiss_path))
            if idx_existing.ntotal == len(indexed_kfs):
                existing_vecs = idx_existing.reconstruct_n(0, idx_existing.ntotal)
            else:
                # Re-encode all keyframes cleanly if FAISS and SQLite diverged
                unindexed_kfs = list(all_keyframes)
                indexed_kfs = []
        elif indexed_kfs:
            unindexed_kfs = list(all_keyframes)
            indexed_kfs = []

        new_emb_chunks: list[np.ndarray] = []
        if unindexed_kfs:
            from PIL import Image
            chunk_size = 256
            start_fid = len(indexed_kfs)
            for st in range(0, len(unindexed_kfs), chunk_size):
                chunk_kfs = unindexed_kfs[st : st + chunk_size]
                imgs = []
                for kf in chunk_kfs:
                    kf_p = Path(kf["keyframe_path"])
                    if not kf_p.is_file():
                        raise FileNotFoundError(f"Keyframe image missing for embedding: {kf_p}")
                    with Image.open(kf_p) as im:
                        imgs.append(im.convert("RGB"))
                emb_part = encoder.encode_images(imgs)
                new_emb_chunks.append(np.asarray(emb_part, dtype=np.float32))
                imgs.clear()
                pct = (min(st + chunk_size, len(unindexed_kfs)) / len(unindexed_kfs)) * 100.0
                print_progress(2, total_steps, "Phase 2a SigLIP2", pct, 25.0 + pct * 0.18)

            new_vecs = np.vstack(new_emb_chunks).astype(np.float32)
            all_vecs = np.vstack([existing_vecs, new_vecs]) if len(existing_vecs) > 0 else new_vecs
            for offset, kf in enumerate(unindexed_kfs):
                kf["faiss_id"] = start_fid + offset
        else:
            all_vecs = existing_vecs
            print_progress(2, total_steps, "Phase 2a SigLIP2", 100.0, 43.0)

        if hasattr(encoder, "unload"):
            encoder.unload()
        p2a_tel = _release_cuda_and_read_telemetry()

        if len(all_vecs) > 0:
            if self.faiss_path.exists() and not resume:
                _guard_and_backup_path(self.faiss_path, overwrite, "FAISS index")
            index = faiss.IndexFlatIP(768)
            index.add(np.ascontiguousarray(all_vecs, dtype=np.float32))
            _atomic_write_faiss(index, self.faiss_path)

            all_ordered_kfs = sorted(all_keyframes, key=lambda k: int(k["faiss_id"]))
            with self.store.transaction() as conn:
                if unindexed_kfs:
                    conn.executemany(
                        "UPDATE Keyframes SET faiss_id = ? WHERE keyframe_id = ?;",
                        [(int(k["faiss_id"]), k["keyframe_id"]) for k in unindexed_kfs],
                    )
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO KeyframeMap (
                        faiss_id, keyframe_id, video_id, pts_time, source_frame_index, keyframe_path
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            int(k["faiss_id"]),
                            k["keyframe_id"],
                            k["video_id"],
                            float(k["timestamp_ms"]) / 1000.0,
                            int(k["source_frame_index"]),
                            str(k["keyframe_path"]),
                        )
                        for k in all_ordered_kfs
                    ],
                )
                now = current_iso()
                conn.execute(
                    """
                    INSERT OR REPLACE INTO IndexManifest (
                        manifest_id, index_type, vector_dim, metric, total_vectors,
                        model_id, model_version, weights_hash, index_file_path, checksum, is_active, created_at
                    ) VALUES (?, 'IndexFlatIP', 768, 'inner_product', ?, 'google/siglip2-base-patch16-224', 'v1.0', '', ?, '', 1, ?);
                    """,
                    (f"manifest_{int(time.time())}", len(all_ordered_kfs), str(self.faiss_path), now),
                )

            if hubness_path is not None:
                radii, _ = build_or_load_keyframe_hubness_radii(
                    all_vecs,
                    video_ids=[str(k["video_id"]) for k in all_ordered_kfs],
                    cache_path=None,
                )
                _atomic_save_npy(radii.astype(np.float32), Path(hubness_path))

        phase_metrics["phase2a_siglip2"] = {
            "elapsed_sec": round(time.perf_counter() - t_p2a, 3),
            "encoded_new": len(unindexed_kfs),
            "total_vectors": int(len(all_vecs)),
            **p2a_tel,
        }

        # ---------------------------------------------------------------------
        # PHA 2b (GPU/CPU): YOLOv8n Object Detection
        # ---------------------------------------------------------------------
        print(f"\n--- PHA 2b/6 ({resolved_device}): YOLOv8n Object Detection ---")
        t_p2b = time.perf_counter()
        _reset_cuda_peak_stats()
        yolo_weights = self.models_dir / "detection" / "yolov8n.pt"
        yolo_pending_kfs = all_keyframes
        if resume and all_keyframes:
            with sqlite3.connect(str(self.db_path)) as conn:
                done_kf_runs = {
                    str(r[0]) for r in conn.execute("SELECT keyframe_id FROM FrameObjectRuns;").fetchall()
                }
            yolo_pending_kfs = [k for k in all_keyframes if k["keyframe_id"] not in done_kf_runs]

        total_new_objs = 0
        if yolo_weights.is_file() and yolo_pending_kfs:
            try:
                from ultralytics import YOLO

                yolo_model = YOLO(str(yolo_weights))
                use_half = resolved_device.startswith("cuda")
                chunk_sz = max(16, int(yolo_batch_size) * 4)
                det_rows: list[tuple[Any, ...]] = []
                run_rows: list[tuple[Any, ...]] = []
                now = current_iso()

                for st in range(0, len(yolo_pending_kfs), chunk_sz):
                    batch_kfs = yolo_pending_kfs[st : st + chunk_sz]
                    paths = [str(k["keyframe_path"]) for k in batch_kfs]
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message=".*'half' is deprecated.*")
                        results = yolo_model.predict(
                            paths,
                            batch=int(yolo_batch_size),
                            device=resolved_device,
                            half=use_half,
                            conf=0.25,
                            verbose=False,
                        )
                    for kf, r in zip(batch_kfs, results):
                        orig_h, orig_w = r.orig_shape
                        kf_objs: list[dict[str, Any]] = []
                        if r.boxes is not None and len(r.boxes) > 0:
                            xyxys = r.boxes.xyxy.cpu().numpy()
                            clss = r.boxes.cls.cpu().numpy()
                            confs = r.boxes.conf.cpu().numpy()
                            for b_idx in range(len(xyxys)):
                                cls_id = int(clss[b_idx])
                                cls_name = str(yolo_model.names.get(cls_id, f"obj_{cls_id}"))
                                kf_objs.append({
                                    "detection_id": f"{kf['keyframe_id']}__det_{b_idx}",
                                    "video_id": kf["video_id"],
                                    "keyframe_id": kf["keyframe_id"],
                                    "timestamp_ms": int(kf["timestamp_ms"]),
                                    "class_id": cls_id,
                                    "class_name": cls_name,
                                    "bbox_x1": round(float(xyxys[b_idx][0]) / max(1, orig_w), 4),
                                    "bbox_y1": round(float(xyxys[b_idx][1]) / max(1, orig_h), 4),
                                    "bbox_x2": round(float(xyxys[b_idx][2]) / max(1, orig_w), 4),
                                    "bbox_y2": round(float(xyxys[b_idx][3]) / max(1, orig_h), 4),
                                    "confidence": round(float(confs[b_idx]), 4),
                                    "image_width": int(orig_w),
                                    "image_height": int(orig_h),
                                })
                        kept_objs = deduplicate_and_filter_frame_objects(kf_objs, iou_thresh=0.65)
                        for o in kept_objs:
                            det_rows.append((
                                o["detection_id"], o["video_id"], o["keyframe_id"],
                                o["timestamp_ms"], o["class_id"], o["class_name"],
                                o["bbox_x1"], o["bbox_y1"], o["bbox_x2"], o["bbox_y2"],
                                o["confidence"], o["image_width"], o["image_height"],
                                "yolov8n", "v8", now,
                            ))
                        run_rows.append((kf["keyframe_id"], kf["video_id"], len(kept_objs), "yolov8n", now))
                        total_new_objs += len(kept_objs)

                    pct = (min(st + chunk_sz, len(yolo_pending_kfs)) / len(yolo_pending_kfs)) * 100.0
                    print_progress(3, total_steps, "Phase 2b YOLOv8n", pct, 43.0 + pct * 0.14)

                with self.store.transaction() as conn:
                    if det_rows:
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO FrameObjects (
                                detection_id, video_id, keyframe_id, timestamp_ms, class_id, class_name,
                                bbox_x1, bbox_y1, bbox_x2, bbox_y2, confidence, image_width, image_height,
                                model_id, model_version, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            det_rows,
                        )
                    if run_rows:
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO FrameObjectRuns (
                                keyframe_id, video_id, object_count, model_id, processed_at
                            ) VALUES (?, ?, ?, ?, ?);
                            """,
                            run_rows,
                        )
                del yolo_model
            except Exception as exc:
                print(f"[CẢNH BÁO YOLOv8n]: {exc}")
        else:
            print_progress(3, total_steps, "Phase 2b YOLOv8n", 100.0, 57.0)

        p2b_tel = _release_cuda_and_read_telemetry()
        phase_metrics["phase2b_yolo"] = {
            "elapsed_sec": round(time.perf_counter() - t_p2b, 3),
            "keyframes_processed": len(yolo_pending_kfs),
            "objects_kept": total_new_objs,
            **p2b_tel,
        }

        # ---------------------------------------------------------------------
        # PHA 3 (OCR): RapidOCR PP-OCRv4 + Routed VietOCR
        # ---------------------------------------------------------------------
        print("\n--- PHA 3/6 (OCR): RapidOCR PP-OCRv4 + VietOCR (Routed) ---")
        t_p3 = time.perf_counter()
        _reset_cuda_peak_stats()
        ocr_pending_kfs = [
            k for k in all_keyframes
            if not (resume and (k["video_id"], "phase3_ocr") in completed_jobs)
        ]
        # Downsample dense burst keyframes per video for RapidOCR speed while keeping coverage >= 1/ocr_min_gap_sec
        ocr_probe_kfs: list[dict[str, Any]] = []
        min_gap_ms = max(0, int(round(float(ocr_min_gap_sec) * 1000.0)))
        if min_gap_ms <= 0:
            ocr_probe_kfs = list(ocr_pending_kfs)
        else:
            last_probed_by_vid: dict[str, int] = {}
            for kf in ocr_pending_kfs:
                vid = str(kf["video_id"])
                ts_ms = int(kf["timestamp_ms"])
                prev_ms = last_probed_by_vid.get(vid)
                if prev_ms is None or (ts_ms - prev_ms) >= min_gap_ms:
                    ocr_probe_kfs.append(kf)
                    last_probed_by_vid[vid] = ts_ms

        ocr_obs_list: list[dict[str, Any]] = []
        viet_queue: list[tuple[dict[str, Any], tuple[float, float, float, float], tuple[int, int, int, int], int]] = []
        rapid_count = 0
        viet_count = 0
        rapid_provider_used = "unavailable"

        if ocr_probe_kfs:
            try:
                import cv2
                import onnxruntime as ort
                from rapidocr_onnxruntime import RapidOCR

                _register_windows_cuda_dlls()
                use_cuda_ocr = (
                    resolved_device.startswith("cuda")
                    and "CUDAExecutionProvider" in ort.get_available_providers()
                )

                ocr_dir = self.models_dir / "ocr"
                det_p = ocr_dir / "ch_PP-OCRv4_det_infer.onnx"
                rec_p = ocr_dir / "ch_PP-OCRv4_rec_infer.onnx"
                cls_p = ocr_dir / "ch_ppocr_mobile_v2.0_cls_infer.onnx"
                base_kwargs: dict[str, Any] = {}
                if det_p.is_file() and rec_p.is_file() and cls_p.is_file():
                    base_kwargs.update(
                        det_model_path=str(det_p),
                        rec_model_path=str(rec_p),
                        cls_model_path=str(cls_p),
                    )

                def _build_rapid_engine(try_cuda: bool) -> tuple[RapidOCR, str]:
                    if try_cuda:
                        try:
                            eng = RapidOCR(
                                **base_kwargs,
                                det_use_cuda=True,
                                cls_use_cuda=True,
                                rec_use_cuda=True,
                            )
                            det_provs = eng.text_det.infer.session.get_providers()
                            if "CUDAExecutionProvider" in det_provs:
                                return eng, "CUDAExecutionProvider"
                        except Exception:
                            pass
                    return RapidOCR(**base_kwargs), "CPUExecutionProvider"

                probe_eng, rapid_provider_used = _build_rapid_engine(use_cuda_ocr)
                tls = threading.local()
                tls.engine = probe_eng

                def _get_worker_rapid() -> RapidOCR:
                    eng = getattr(tls, "engine", None)
                    if eng is None:
                        eng, _ = _build_rapid_engine(False)
                        tls.engine = eng
                    return eng

                def _run_rapid_one(
                    kf: dict[str, Any],
                ) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], tuple[float, float, float, float], tuple[int, int, int, int], int]]]:
                    kf_p = Path(kf["keyframe_path"])
                    if not kf_p.is_file():
                        return [], []
                    img_bgr = cv2.imread(str(kf_p))
                    if img_bgr is None or img_bgr.size == 0:
                        return [], []
                    h_im, w_im = img_bgr.shape[:2]
                    res, _ = _get_worker_rapid()(img_bgr)
                    local_obs: list[dict[str, Any]] = []
                    local_viet: list[tuple[dict[str, Any], tuple[float, float, float, float], tuple[int, int, int, int], int]] = []
                    if res:
                        for b_idx, item in enumerate(res):
                            quad, raw_txt, raw_conf = item
                            conf = float(raw_conf)
                            clean_txt = normalize_text(str(raw_txt))
                            xs = [float(pt[0]) for pt in quad]
                            ys = [float(pt[1]) for pt in quad]
                            x1_px = max(0, int(round(min(xs))))
                            y1_px = max(0, int(round(min(ys))))
                            x2_px = min(w_im, int(round(max(xs))))
                            y2_px = min(h_im, int(round(max(ys))))
                            if x2_px <= x1_px or y2_px <= y1_px:
                                continue
                            bbox_norm = (
                                round(x1_px / float(w_im), 4),
                                round(y1_px / float(h_im), 4),
                                round(x2_px / float(w_im), 4),
                                round(y2_px / float(h_im), 4),
                            )
                            if clean_txt and conf >= 0.35:
                                local_obs.append({
                                    "observation_id": f"{kf['keyframe_id']}__rapid_{b_idx}",
                                    "video_id": kf["video_id"],
                                    "keyframe_id": kf["keyframe_id"],
                                    "timestamp_ms": int(kf["timestamp_ms"]),
                                    "model_id": "RapidOCR",
                                    "raw_text": clean_txt,
                                    "bbox_x1": bbox_norm[0],
                                    "bbox_y1": bbox_norm[1],
                                    "bbox_x2": bbox_norm[2],
                                    "bbox_y2": bbox_norm[3],
                                    "confidence": round(conf, 4),
                                    "language": "vi" if has_vietnamese_diacritics(clean_txt) else "en",
                                    "_sort_key": (str(kf["keyframe_id"]), b_idx),
                                })

                            should_route_viet = (
                                has_vietnamese_diacritics(clean_txt)
                                or (conf < 0.60 and len(clean_txt) >= 2)
                                or prefer_vietocr
                            )
                            if should_route_viet:
                                local_viet.append((kf, bbox_norm, (x1_px, y1_px, x2_px, y2_px), b_idx))
                    return local_obs, local_viet

                ocr_workers = 1 if rapid_provider_used == "CUDAExecutionProvider" else max(1, min(4, len(ocr_probe_kfs)))
                done_ocr = 0
                if ocr_workers == 1:
                    for kf in ocr_probe_kfs:
                        l_obs, l_viet = _run_rapid_one(kf)
                        ocr_obs_list.extend(l_obs)
                        viet_queue.extend(l_viet)
                        done_ocr += 1
                        if done_ocr % 50 == 0 or done_ocr == len(ocr_probe_kfs):
                            pct = (done_ocr / len(ocr_probe_kfs)) * 100.0
                            print_progress(4, total_steps, "Phase 3a RapidOCR", pct, 57.0 + pct * 0.12)
                else:
                    with ThreadPoolExecutor(max_workers=ocr_workers) as executor:
                        futs = [executor.submit(_run_rapid_one, kf) for kf in ocr_probe_kfs]
                        for fut in as_completed(futs):
                            l_obs, l_viet = fut.result()
                            ocr_obs_list.extend(l_obs)
                            viet_queue.extend(l_viet)
                            done_ocr += 1
                            if done_ocr % 50 == 0 or done_ocr == len(ocr_probe_kfs):
                                pct = (done_ocr / len(ocr_probe_kfs)) * 100.0
                                print_progress(4, total_steps, "Phase 3a RapidOCR", pct, 57.0 + pct * 0.12)

                ocr_obs_list.sort(key=lambda o: o.pop("_sort_key"))
                viet_queue.sort(key=lambda item: (str(item[0]["keyframe_id"]), item[3]))
                rapid_count = len(ocr_obs_list)
                del probe_eng
                gc.collect()
            except Exception as exc:
                print(f"[CẢNH BÁO RapidOCR]: {exc}")

            # Phase 3b: VietOCR on queued crops only
            viet_weights = self.models_dir / "ocr" / "vietocr" / "vgg_transformer.pth"
            if viet_queue and viet_weights.is_file():
                try:
                    import cv2
                    from videntra.ocr.recognition import VietOCRRecognizer

                    viet_rec = VietOCRRecognizer(model_path=viet_weights, device=resolved_device)
                    by_kf_path: dict[str, list[tuple[dict[str, Any], tuple[float, float, float, float], tuple[int, int, int, int], int]]] = defaultdict(list)
                    for item in viet_queue:
                        by_kf_path[str(item[0]["keyframe_path"])].append(item)

                    for kf_path_str, items in by_kf_path.items():
                        img_bgr = cv2.imread(kf_path_str)
                        if img_bgr is None:
                            continue
                        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                        for kf, bbox_norm, (x1, y1, x2, y2), b_idx in items:
                            crop = img_rgb[y1:y2, x1:x2]
                            res_v = viet_rec.recognize_crop(crop)
                            clean_v = normalize_text(res_v.text)
                            if clean_v and float(res_v.confidence) >= 0.35:
                                ocr_obs_list.append({
                                    "observation_id": f"{kf['keyframe_id']}__viet_{b_idx}",
                                    "video_id": kf["video_id"],
                                    "keyframe_id": kf["keyframe_id"],
                                    "timestamp_ms": int(kf["timestamp_ms"]),
                                    "model_id": "vietocr_vgg",
                                    "raw_text": clean_v,
                                    "bbox_x1": bbox_norm[0],
                                    "bbox_y1": bbox_norm[1],
                                    "bbox_x2": bbox_norm[2],
                                    "bbox_y2": bbox_norm[3],
                                    "confidence": round(float(res_v.confidence), 4),
                                    "language": "vi" if has_vietnamese_diacritics(clean_v) else "en",
                                })
                                viet_count += 1
                    viet_rec.unload()
                except Exception as exc:
                    print(f"[CẢNH BÁO VietOCR]: {exc}")

            # Phase 3c: Group & persist OCR in one transaction
            obs_by_kf: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for obs in ocr_obs_list:
                obs_by_kf[obs["keyframe_id"]].append(obs)
            kf_by_id = {k["keyframe_id"]: k for k in ocr_pending_kfs}
            ocr_vids = sorted({k["video_id"] for k in ocr_pending_kfs})
            now = current_iso()
            with self.store.transaction() as conn:
                if ocr_obs_list:
                    self.store.insert_ocr_observations(ocr_obs_list, conn=conn)
                for kf_id, kf_obs in obs_by_kf.items():
                    kf = kf_by_id[kf_id]
                    groups, members = OCREvidenceGrouper.group_keyframe_observations(
                        kf["video_id"], kf_id, int(kf["timestamp_ms"]), kf_obs
                    )
                    if groups:
                        self.store.insert_ocr_evidence_groups(groups, members, conn=conn, update_fts=True)
                conn.executemany(
                    """
                    INSERT INTO ProcessingJobs (
                        job_id, video_id, stage, status, progress_pct, error_message, worker, started_at, completed_at
                    ) VALUES (?, ?, 'phase3_ocr', 'completed', 100.0, NULL, 'local', ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET status='completed', progress_pct=100.0, completed_at=excluded.completed_at;
                    """,
                    [(f"{vid}__phase3_ocr", vid, now, now) for vid in ocr_vids],
                )
        else:
            print_progress(4, total_steps, "Phase 3 OCR", 100.0, 69.0)

        p3_tel = _release_cuda_and_read_telemetry()
        phase_metrics["phase3_ocr"] = {
            "elapsed_sec": round(time.perf_counter() - t_p3, 3),
            "keyframes_pending": len(ocr_pending_kfs),
            "keyframes_probed": len(ocr_probe_kfs),
            "ocr_min_gap_sec": float(ocr_min_gap_sec),
            "rapidocr_provider": rapid_provider_used,
            "rapidocr_observations": rapid_count,
            "vietocr_routed_crops": len(viet_queue),
            "vietocr_observations": viet_count,
            **p3_tel,
        }

        # ---------------------------------------------------------------------
        # PHA 4 (ASR): Language-Routed Faster-Whisper -> PhoWhisper (vi only)
        # ---------------------------------------------------------------------
        print("\n--- PHA 4/6 (ASR): Faster-Whisper -> PhoWhisper (vi-only) ---")
        t_p4 = time.perf_counter()
        _reset_cuda_peak_stats()
        asr_pending_vids = [
            v for v in all_videos
            if int(v.get("has_audio", 0)) == 1 and not (resume and (v["video_id"], "phase4_asr") in completed_jobs)
        ]
        asr_segs: list[dict[str, Any]] = []
        vi_videos: list[dict[str, Any]] = []
        fw_count = 0
        pho_count = 0
        fw_device_used = None
        lang_counts: dict[str, int] = defaultdict(int)

        fw_dir = self.models_dir / "asr" / "faster-whisper-small"
        if asr_pending_vids and fw_dir.is_dir():
            _register_windows_cuda_dlls()
            try:
                from faster_whisper import WhisperModel

                fw_model = None
                attempts = (
                    [(resolved_device, "float16"), (resolved_device, "int8_float16"), ("cpu", "int8")]
                    if resolved_device.startswith("cuda")
                    else [("cpu", "int8")]
                )
                for dev_try, ct_try in attempts:
                    try:
                        fw_model = WhisperModel(
                            str(fw_dir),
                            device=dev_try,
                            compute_type=ct_try,
                            local_files_only=True,
                        )
                        fw_device_used = f"{dev_try}:{ct_try}"
                        break
                    except Exception:
                        fw_model = None

                if fw_model is not None:
                    for idx, v_rec in enumerate(asr_pending_vids):
                        vid_id = v_rec["video_id"]
                        audio_arr, has_aud = extract_audio_mono(v_rec["file_path"], target_sr=16000)
                        if has_aud and audio_arr is not None and len(audio_arr) > 0:
                            from videntra.asr.transcription import detect_non_latin_script_drift

                            segs_iter, info = fw_model.transcribe(
                                audio_arr,
                                beam_size=1,
                                vad_filter=True,
                                temperature=0.0,
                            )
                            det_lang = str(getattr(info, "language", "unknown") or "unknown")
                            lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
                            raw_segs_list = list(segs_iter)
                            seg_texts = [normalize_text(seg.text) for seg in raw_segs_list]
                            joined_txt = " ".join(seg_texts)
                            has_drift = detect_non_latin_script_drift(
                                joined_txt, expected_lang="en", non_latin_ratio_thresh=0.05
                            ) or any(
                                detect_non_latin_script_drift(t, expected_lang="en")
                                for t in seg_texts
                            )
                            if det_lang not in ("en", "vi") and has_drift:
                                segs_iter_en, info_en = fw_model.transcribe(
                                    audio_arr,
                                    language="en",
                                    beam_size=1,
                                    vad_filter=True,
                                    temperature=0.0,
                                )
                                raw_segs_list = list(segs_iter_en)
                                det_lang = str(getattr(info_en, "language", "en") or "en")
                                lang_prob = float(getattr(info_en, "language_probability", lang_prob) or lang_prob)
                            lang_counts[det_lang] += 1
                            for s_idx, seg in enumerate(raw_segs_list):
                                txt = normalize_text(seg.text)
                                st_ms = int(round(float(seg.start) * 1000))
                                et_ms = int(round(float(seg.end) * 1000))
                                if txt and et_ms > st_ms:
                                    asr_segs.append({
                                        "segment_id": f"{vid_id}__fw_{s_idx:05d}",
                                        "video_id": vid_id,
                                        "model_id": "faster_whisper_small",
                                        "start_ms": st_ms,
                                        "end_ms": et_ms,
                                        "raw_text": txt,
                                        "language": det_lang,
                                        "confidence": round(float(seg.avg_logprob), 4),
                                    })
                                    fw_count += 1
                            if (det_lang == "vi" and lang_prob >= 0.50) or force_vi_asr:
                                vi_videos.append(v_rec)

                        pct = ((idx + 1) / len(asr_pending_vids)) * 100.0
                        print_progress(5, total_steps, "Phase 4a Faster-Whisper", pct, 69.0 + pct * 0.16)
                    del fw_model
            except Exception as exc:
                print(f"[CẢNH BÁO Faster-Whisper]: {exc}")

        p4a_tel = _release_cuda_and_read_telemetry()

        # Phase 4b: PhoWhisper ONLY on vi videos (or --force-vi-asr)
        pho_dir = self.models_dir / "asr" / "phowhisper_small"
        if vi_videos and pho_dir.is_dir():
            try:
                from videntra.asr.transcription import PhoWhisperTranscriber

                pho = PhoWhisperTranscriber(model_path=pho_dir, device=resolved_device, local_files_only=True)
                chunk_samples = 30 * 16000
                for v_rec in vi_videos:
                    vid_id = v_rec["video_id"]
                    audio_arr, has_aud = extract_audio_mono(v_rec["file_path"], target_sr=16000)
                    if not (has_aud and audio_arr is not None and len(audio_arr) > 0):
                        continue
                    for c_idx, st_s in enumerate(range(0, len(audio_arr), chunk_samples)):
                        chunk = audio_arr[st_s : st_s + chunk_samples]
                        res_p = pho.transcribe_chunk(chunk, sample_rate=16000)
                        st_ms = int(round((st_s / 16000.0) * 1000))
                        et_ms = int(round(((st_s + len(chunk)) / 16000.0) * 1000))
                        if res_p.status == "ok" and res_p.text and et_ms > st_ms:
                            asr_segs.append({
                                "segment_id": f"{vid_id}__pho_{c_idx:05d}",
                                "video_id": vid_id,
                                "model_id": "phowhisper_small",
                                "start_ms": st_ms,
                                "end_ms": et_ms,
                                "raw_text": res_p.text,
                                "language": "vi",
                                "confidence": round(float(res_p.confidence), 4),
                            })
                            pho_count += 1
                del pho
            except Exception as exc:
                print(f"[CẢNH BÁO PhoWhisper]: {exc}")

        p4b_tel = _release_cuda_and_read_telemetry()

        # Phase 4c: Group & persist ASR in one transaction
        if asr_pending_vids or (resume and all_videos):
            all_asr_vids = [
                v["video_id"] for v in all_videos
                if not (resume and (v["video_id"], "phase4_asr") in completed_jobs)
            ]
            segs_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for s in asr_segs:
                segs_by_vid[s["video_id"]].append(s)
            now = current_iso()
            with self.store.transaction() as conn:
                if asr_segs:
                    self.store.insert_asr_segments(asr_segs, conn=conn)
                for vid_id, v_segs in segs_by_vid.items():
                    groups, members = ASREvidenceGrouper.group_video_segments(vid_id, v_segs)
                    if groups:
                        self.store.insert_asr_evidence_groups(groups, members, conn=conn, update_fts=True)
                if all_asr_vids:
                    conn.executemany(
                        """
                        INSERT INTO ProcessingJobs (
                            job_id, video_id, stage, status, progress_pct, error_message, worker, started_at, completed_at
                        ) VALUES (?, ?, 'phase4_asr', 'completed', 100.0, NULL, 'local', ?, ?)
                        ON CONFLICT(job_id) DO UPDATE SET status='completed', progress_pct=100.0, completed_at=excluded.completed_at;
                        """,
                        [(f"{vid}__phase4_asr", vid, now, now) for vid in all_asr_vids],
                    )
        else:
            print_progress(5, total_steps, "Phase 4 ASR", 100.0, 85.0)

        phase_metrics["phase4_asr"] = {
            "elapsed_sec": round(time.perf_counter() - t_p4, 3),
            "videos_with_audio": len(asr_pending_vids),
            "faster_whisper_device": fw_device_used,
            "faster_whisper_segments": fw_count,
            "detected_languages": dict(lang_counts),
            "phowhisper_routed_videos": len(vi_videos),
            "phowhisper_segments": pho_count,
            "phase4a_telemetry": p4a_tel,
            "phase4b_telemetry": p4b_tel,
        }

        # ---------------------------------------------------------------------
        # PHA 5 (864d + E5 Dense + Storage Integrity)
        # ---------------------------------------------------------------------
        print("\n--- PHA 5/6: 864d Augmented, E5 Dense Text & Kiểm toán Toàn vẹn ---")
        t_p5 = time.perf_counter()
        _reset_cuda_peak_stats()
        aug_shape = None
        if augmented_path is not None and len(all_vecs) > 0:
            aug, _, _ = rebuild_augmented_864d_cache(
                faiss_path=self.faiss_path,
                metadata_db_path=self.db_path,
                output_npy_path=augmented_path,
            )
            aug_shape = list(aug.shape)

        e5_info = None
        if e5_dir is not None and not skip_e5:
            e5_local = self.models_dir / "text" / "multilingual-e5-small"
            if (e5_local / "config.json").is_file():
                from scripts.build_e5_text_index import build_canonical_e5_index

                e5_info = build_canonical_e5_index(
                    db_path=self.db_path,
                    out_dir=Path(e5_dir),
                    device=resolved_device,
                    local_model_dir=e5_local,
                )

        p5_tel = _release_cuda_and_read_telemetry()
        report = verify_offline_storage_integrity(self.db_path, self.faiss_path)
        print_progress(6, total_steps, "Kiểm Tra Toàn Vẹn", 100.0, 100.0)

        total_elapsed = time.perf_counter() - start_time
        phase_metrics["phase5_index_and_audit"] = {
            "elapsed_sec": round(time.perf_counter() - t_p5, 3),
            "augmented_864d_shape": aug_shape,
            "e5_info": e5_info,
            **p5_tel,
        }

        print(f"\n{'='*75}")
        print(f"HOÀN THÀNH OFFLINE PROCESSING TRONG {total_elapsed:.2f}s!")
        print(f"{'='*75}")
        print(f"- Trạng thái toàn vẹn  : {'ĐẠT (PASSED)' if report.passed else 'KHÔNG ĐẠT (FAILED)'}")
        print(f"- Tổng số videos       : {report.total_videos}")
        print(f"- Tổng số keyframes    : {report.total_keyframes}")
        print(f"- Vectors trong FAISS  : {report.total_faiss_vectors}")
        print(f"- Bằng chứng đối tượng : {report.total_frame_objects} objects")
        print(f"- Bằng chứng OCR       : {report.total_ocr_observations} observations -> {report.total_ocr_groups} groups")
        print(f"- Bằng chứng ASR       : {report.total_asr_segments} segments -> {report.total_asr_groups} groups")
        if report.errors:
            print(f"- Lỗi phát hiện        : {report.errors}")
        print(f"{'='*75}\n")

        result = report.to_dict()
        result["total_elapsed_sec"] = round(total_elapsed, 3)
        result["sec_per_video"] = round(total_elapsed / max(1, report.total_videos), 3)
        result["device"] = resolved_device
        result["phases"] = phase_metrics
        result["target_video_ids_count"] = len(target_video_ids)

        if telemetry_out is not None:
            tel_p = Path(telemetry_out)
            tel_p.parent.mkdir(parents=True, exist_ok=True)
            tel_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

        return result


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="VIDENTRA Offline Processing & Storage Pipeline")
    parser.add_argument("--dataset", choices=["all", "activitynet", "youcook2"], default="all")
    parser.add_argument("--split-manifest", type=Path, default=None, help="Split JSON manifest with gallery_video_ids")
    parser.add_argument("--limit", type=int, default=None, help="Limit total videos")
    parser.add_argument("--limit-activitynet", type=int, default=None)
    parser.add_argument("--limit-youcook2", type=int, default=None)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_METADATA_DB_PATH)
    parser.add_argument("--faiss-path", type=Path, default=DEFAULT_KEYFRAME_FAISS_PATH)
    parser.add_argument("--augmented-path", type=Path, default=DEFAULT_AUGMENTED_EMBEDDINGS_PATH)
    parser.add_argument("--hubness-path", type=Path, default=DEFAULT_HUBNESS_RADII_PATH)
    parser.add_argument("--e5-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--skip-e5", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--siglip-batch-size", type=int, default=32)
    parser.add_argument("--yolo-batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ocr-min-gap-sec", type=float, default=3.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prefer-vietocr", action="store_true")
    parser.add_argument("--force-vi-asr", action="store_true")
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--reset", action="store_true", help="Reset existing DB and index before running")
    parser.add_argument(
        "--i-understand-overwrite",
        action="store_true",
        help="Required to overwrite or --reset existing DB / FAISS index (creates *.bak-<timestamp> backup).",
    )
    args = parser.parse_args(argv)

    if args.reset:
        _guard_and_backup_path(args.db_path, args.i_understand_overwrite, "metadata.db")
        _guard_and_backup_path(args.faiss_path, args.i_understand_overwrite, "FAISS index")
        for p in (args.db_path, args.faiss_path, args.augmented_path, args.hubness_path):
            if p.exists():
                p.unlink()
        for suf in ("-wal", "-shm"):
            wal = Path(f"{args.db_path}{suf}")
            if wal.exists():
                wal.unlink()

    pipeline = OfflineProcessingPipeline(
        db_path=args.db_path,
        faiss_path=args.faiss_path,
        i_understand_overwrite=args.i_understand_overwrite,
    )
    return pipeline.run_all(
        video_limit=args.limit,
        dataset_filter=args.dataset,
        split_manifest=args.split_manifest,
        limit_activitynet=args.limit_activitynet,
        limit_youcook2=args.limit_youcook2,
        resume=args.resume,
        prefer_vietocr=args.prefer_vietocr,
        force_vi_asr=args.force_vi_asr,
        device=args.device,
        siglip_batch_size=args.siglip_batch_size,
        yolo_batch_size=args.yolo_batch_size,
        workers=args.workers,
        ocr_min_gap_sec=args.ocr_min_gap_sec,
        augmented_path=args.augmented_path,
        hubness_path=args.hubness_path,
        e5_dir=args.e5_dir,
        skip_e5=args.skip_e5,
        telemetry_out=args.telemetry_out,
    )


if __name__ == "__main__":
    main()
