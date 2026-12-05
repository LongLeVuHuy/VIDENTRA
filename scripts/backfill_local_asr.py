"""Backfill missing local ASR & repair script-drift ASR segments with Faster-Whisper.

Respects sequential 1-model-per-phase RTX 3060 6GB discipline and uses
`ASREvidenceGrouper` + `OfflineMetadataDB` so `ASRSegments`, `ASREvidenceGroups`,
and `fts_asr` remain 100% consistent.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.asr.transcription import FasterWhisperTranscriber
from videntra.asr.vad import extract_audio_mono
from videntra.config.paths import resolve_env_db_path
from videntra.storage.database import OfflineMetadataStore, current_iso
from videntra.storage.grouping import ASREvidenceGrouper


def _clear_video_asr(con: sqlite3.Connection, video_id: str) -> None:
    con.execute("DELETE FROM ASRWords WHERE segment_id IN (SELECT segment_id FROM ASRSegments WHERE video_id = ?)", (video_id,))
    con.execute("DELETE FROM ASREvidenceMembers WHERE group_id IN (SELECT group_id FROM ASREvidenceGroups WHERE video_id = ?)", (video_id,))
    con.execute("DELETE FROM fts_asr WHERE video_id = ?", (video_id,))
    con.execute("DELETE FROM ASREvidenceGroups WHERE video_id = ?", (video_id,))
    con.execute("DELETE FROM ASRSegments WHERE video_id = ?", (video_id,))


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill local ASR and fix non-Latin script drift segments.")
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=Path("models/asr/faster-whisper-small"))
    parser.add_argument("--target-videos", type=str, default="-q9qwqV7onA", help="Comma-separated video_ids to force re-transcribe")
    parser.add_argument("--backfill-missing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-videos", type=int, default=200, help="Max missing videos to backfill (0=unlimited)")
    parser.add_argument("--time-budget-sec", type=float, default=240.0, help="Stop budget in seconds")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    db_path = args.db_path or resolve_env_db_path()
    store = OfflineMetadataStore(db_path=db_path)

    with store._get_connection() as con:
        before_asr_vids = int(con.execute("SELECT COUNT(DISTINCT video_id) FROM ASRSegments").fetchone()[0])
        vid_paths = {
            str(r[0]): str(r[1])
            for r in con.execute("SELECT video_id, file_path FROM Videos ORDER BY video_id").fetchall()
            if r[1]
        }
        existing_asr_vids = {str(r[0]) for r in con.execute("SELECT DISTINCT video_id FROM ASRSegments").fetchall()}

    targets = [v.strip() for v in args.target_videos.split(",") if v.strip()]
    queue: list[tuple[str, bool]] = [(v, True) for v in targets if v in vid_paths and Path(vid_paths[v]).is_file()]

    if args.backfill_missing:
        missing = [
            v for v, fp in vid_paths.items()
            if v not in existing_asr_vids and v not in targets and Path(fp).is_file()
        ]
        if args.max_videos > 0:
            missing = missing[: int(args.max_videos)]
        queue.extend((v, False) for v in missing)

    print(f"[BackfillASR] before_vids={before_asr_vids}/{len(vid_paths)} queued={len(queue)}", flush=True)
    if not queue:
        return

    transcriber = FasterWhisperTranscriber(model_dir=args.model_dir, device=args.device)
    t0 = time.perf_counter()
    processed = 0
    total_segs = 0

    try:
        for idx, (vid_id, force_replace) in enumerate(queue, start=1):
            if args.time_budget_sec > 0 and (time.perf_counter() - t0) >= float(args.time_budget_sec) and not force_replace:
                print(f"[BackfillASR] Stopping at time budget ({args.time_budget_sec:.0f}s) after {processed} videos.", flush=True)
                break
            audio_arr, has_aud = extract_audio_mono(vid_paths[vid_id], target_sr=16000)
            if not has_aud or audio_arr is None or len(audio_arr) == 0:
                continue
            segs_raw, det_lang, _ = transcriber.transcribe_array(audio_arr, expected_lang="en")
            asr_segs: list[dict[str, Any]] = [
                {
                    "segment_id": f"{vid_id}__fw_{s['seg_idx']:05d}",
                    "video_id": vid_id,
                    "model_id": "faster_whisper_small",
                    "start_ms": int(s["start_ms"]),
                    "end_ms": int(s["end_ms"]),
                    "raw_text": s["raw_text"],
                    "language": det_lang,
                    "confidence": float(s["confidence"]),
                }
                for s in segs_raw
            ]
            now = current_iso()
            with store._get_connection() as con:
                if force_replace:
                    _clear_video_asr(con, vid_id)
                if asr_segs:
                    store.insert_asr_segments(asr_segs, conn=con)
                    groups, members = ASREvidenceGrouper.group_video_segments(vid_id, asr_segs)
                    if groups:
                        store.insert_asr_evidence_groups(groups, members, conn=con, update_fts=True)
                con.execute(
                    """
                    INSERT INTO ProcessingJobs (
                        job_id, video_id, stage, status, progress_pct, error_message, worker, started_at, completed_at
                    ) VALUES (?, ?, 'phase4_asr', 'completed', 100.0, NULL, 'local', ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET status='completed', progress_pct=100.0, completed_at=excluded.completed_at;
                    """,
                    (f"{vid_id}__phase4_asr", vid_id, now, now),
                )
            processed += 1
            total_segs += len(asr_segs)
            if force_replace or idx % 20 == 0 or idx == len(queue):
                sample = asr_segs[0]["raw_text"][:80] if asr_segs else "<silent>"
                print(f"  [BackfillASR {idx}/{len(queue)}] {vid_id} lang={det_lang} segs={len(asr_segs)} sample={sample!r}", flush=True)
    finally:
        transcriber.unload()

    with store._get_connection() as con:
        after_asr_vids = int(con.execute("SELECT COUNT(DISTINCT video_id) FROM ASRSegments").fetchone()[0])
    print(f"[BackfillASR] Done in {time.perf_counter()-t0:.1f}s: processed={processed}, segs={total_segs}, after_vids={after_asr_vids}/{len(vid_paths)}", flush=True)


if __name__ == "__main__":
    main()
