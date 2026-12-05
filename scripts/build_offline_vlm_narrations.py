"""Build Offline VLM Dense Narration Index (0ms VLM online) for VIDENTRA corpus videos.

Strictly Zero-Leakage: Generates objective chronological visual descriptions from
disk keyframe storyboards using Qwen2.5-VL-3B-Instruct (4-bit NF4), stores them in
SQLite FTS5 (`OfflineVideoNarrations` + `fts_narrations`), unloads VLM, and encodes
dense narration embeddings (`sig400` and `multilingual-e5-small`).
"""
from __future__ import annotations

import argparse
import gc
import io
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.config.paths import resolve_env_db_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.ranking.fast_reranker import score_narration_visual_faithfulness
from videntra.ranking.vedje_reranker import l2_normalize_np
from videntra.ranking.vlm_reranker import (
    VLM_3B_MODEL_ID,
    build_storyboard_from_keyframes,
    ensure_vlm_lm_head_tied,
)

NARRATION_PROMPT = (
    "This 2x2 storyboard shows 4 chronological keyframes from start to end. "
    "Describe ONLY clearly visible people, objects, actions, and readable on-screen text "
    "in one concise factual sentence under 35 words. Do not guess or invent unseen details."
)


def _init_narration_tables(con: sqlite3.Connection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS OfflineVideoNarrations (
            video_id TEXT PRIMARY KEY,
            narration_text TEXT NOT NULL,
            model_revision TEXT NOT NULL,
            created_at TEXT NOT NULL,
            faithfulness_score REAL
        )
        """
    )
    cols = {str(r[1]) for r in con.execute("PRAGMA table_info(OfflineVideoNarrations)").fetchall()}
    if "faithfulness_score" not in cols:
        con.execute("ALTER TABLE OfflineVideoNarrations ADD COLUMN faithfulness_score REAL")
    has_fts = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fts_narrations'"
    ).fetchone()
    if has_fts is None:
        con.execute(
            "CREATE VIRTUAL TABLE fts_narrations USING fts5(video_id UNINDEXED, narration_text, tokenize='unicode61')"
        )
    con.commit()


def _load_keyframes_by_video(con: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    rows = con.execute(
        """
        SELECT video_id, source_frame_index, pts, time_base, timestamp_ms, keyframe_path
        FROM Keyframes
        ORDER BY video_id, keyframe_index
        """
    ).fetchall()
    out: dict[str, list[dict[str, Any]]] = {}
    for vid, s_idx, pts, tb, ts_ms, kpath in rows:
        pts_sec = float(ts_ms) / 1000.0 if ts_ms is not None else 0.0
        out.setdefault(str(vid), []).append(
            {
                "source_frame_index": int(s_idx) if s_idx is not None else 0,
                "pts_time": pts_sec,
                "keyframe_path": str(kpath or ""),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Offline VLM Dense Narration FTS5 + Dense Index")
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument(
        "--out-npz",
        type=Path,
        default=Path("work/activitynet_videocomp_20261124/offline_narrations_tune.npz"),
    )
    parser.add_argument("--max-videos", type=int, default=0, help="0 means all indexed videos")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--tile-w", type=int, default=224)
    parser.add_argument("--tile-h", type=int, default=168)
    parser.add_argument("--max-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max-new-tokens", type=int, default=52)
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=Path("work/activitynet_videocomp_20261124/features/tune"),
        help="Directory of NPZ feature shards (`sig400_frames`) for visual faithfulness scoring",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    db_path = args.db_path or resolve_env_db_path()
    con = sqlite3.connect(str(db_path))
    _init_narration_tables(con)

    all_vids = [str(r[0]) for r in con.execute("SELECT video_id FROM Videos ORDER BY video_id").fetchall()]
    if args.max_videos > 0:
        all_vids = all_vids[: int(args.max_videos)]
    kf_by_vid = _load_keyframes_by_video(con)

    existing_vids = {
        str(r[0])
        for r in con.execute("SELECT video_id FROM OfflineVideoNarrations").fetchall()
    }
    todo_vids = [v for v in all_vids if (not args.resume) or (v not in existing_vids)]
    print(f"[OfflineNarration] total={len(all_vids)} existing={len(existing_vids)} todo={len(todo_vids)}", flush=True)

    if todo_vids:
        from PIL import Image
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        local_dir = Path("models/llm/qwen2.5-vl-3b-instruct")
        load_src = str(local_dir) if (local_dir / "config.json").is_file() else VLM_3B_MODEL_ID
        local_kw = {"local_files_only": True} if (local_dir / "config.json").is_file() else {}
        use_cuda = torch.cuda.is_available()
        dev = "cuda:0" if use_cuda else "cpu"

        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        processor = AutoProcessor.from_pretrained(
            load_src,
            use_fast=False,
            min_pixels=64 * 28 * 28,
            max_pixels=int(args.max_pixels),
            **local_kw,
        )
        if hasattr(processor, "tokenizer"):
            processor.tokenizer.padding_side = "left"
            if processor.tokenizer.pad_token_id is None and processor.tokenizer.eos_token_id is not None:
                processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
        if use_cuda:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            mdl = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                load_src,
                quantization_config=bnb_cfg,
                device_map=dev,
                attn_implementation="sdpa",
                **local_kw,
            )
        else:
            mdl = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                load_src,
                torch_dtype=torch.float32,
                **local_kw,
            ).to(dev)
        mdl = ensure_vlm_lm_head_tied(mdl).eval()

        t_start = time.perf_counter()
        lats: list[float] = []
        bs_vlm = max(1, int(args.batch_size))
        done_count = 0
        for st in range(0, len(todo_vids), bs_vlm):
            batch_vids = todo_vids[st: st + bs_vlm]
            batch_items: list[tuple[str, Any, str]] = []
            for vid in batch_vids:
                kfs = kf_by_vid.get(vid, [])
                if not kfs:
                    continue
                try:
                    jb, _meta = build_storyboard_from_keyframes(
                        kfs,
                        num_frames=int(args.num_frames),
                        tile_size=(int(args.tile_w), int(args.tile_h)),
                        jpeg_quality=80,
                        annotate_timestamps=True,
                    )
                    pil_img = Image.open(io.BytesIO(jb)).convert("RGB")
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": pil_img},
                                {"type": "text", "text": NARRATION_PROMPT},
                            ],
                        }
                    ]
                    prompt_text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    batch_items.append((vid, pil_img, prompt_text))
                except Exception as exc:
                    print(f"  [warn] {vid}: {exc}", flush=True)

            if not batch_items:
                continue
            try:
                inputs = processor(
                    text=[it[2] for it in batch_items],
                    images=[it[1] for it in batch_items],
                    padding=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(dev) for k, v in inputs.items()}
                t0 = time.perf_counter()
                with torch.inference_mode():
                    gen_ids = mdl.generate(
                        **inputs,
                        max_new_tokens=int(args.max_new_tokens),
                        do_sample=False,
                    )
                if use_cuda:
                    torch.cuda.synchronize()
                batch_ms = (time.perf_counter() - t0) * 1000.0
                per_vid_ms = batch_ms / float(len(batch_items))
                lats.extend([per_vid_ms] * len(batch_items))
                in_len = int(inputs["input_ids"].shape[1])
                now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                for bi, (vid, _, _) in enumerate(batch_items):
                    gen_trimmed = gen_ids[bi, in_len:]
                    narration = str(processor.tokenizer.decode(gen_trimmed, skip_special_tokens=True)).strip()
                    if narration:
                        con.execute(
                            "INSERT OR REPLACE INTO OfflineVideoNarrations (video_id, narration_text, model_revision, created_at) VALUES (?, ?, ?, ?)",
                            (vid, narration, "qwen2.5-vl-3b-nf4", now_iso),
                        )
                        con.execute("DELETE FROM fts_narrations WHERE video_id = ?", (vid,))
                        con.execute("INSERT INTO fts_narrations (video_id, narration_text) VALUES (?, ?)", (vid, narration))
                done_count += len(batch_items)
                if done_count % 12 == 0 or (st + bs_vlm) >= len(todo_vids):
                    con.commit()
            except Exception as exc:
                print(f"  [warn] batch {st}: {exc}", flush=True)

            if done_count % 24 == 0 or (st + bs_vlm) >= len(todo_vids):
                elapsed = time.perf_counter() - t_start
                med_ms = float(np.median(lats)) if lats else 0.0
                print(
                    f"  [OfflineNarration {done_count}/{len(todo_vids)}] elapsed={elapsed:.1f}s med={med_ms:.1f}ms/vid",
                    flush=True,
                )

        con.commit()
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if use_cuda else 0.0
        print(f"[OfflineNarration] VLM phase done. peak_vram_alloc_mib={peak_vram}", flush=True)
        del mdl, processor
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    # Encode all narrations into dense SigLIP2-SO400M vectors (1152d) sequentially after VLM unload
    rows = con.execute(
        "SELECT video_id, narration_text FROM OfflineVideoNarrations ORDER BY video_id"
    ).fetchall()

    vids_out = [str(r[0]) for r in rows]
    texts_out = [str(r[1]) for r in rows]
    if vids_out:
        enc = OnlineMultiBackboneTextEncoder(device="cuda" if torch.cuda.is_available() else "cpu")
        emb_list: list[np.ndarray] = []
        bs = 32
        for st in range(0, len(texts_out), bs):
            chunk = texts_out[st: st + bs]
            res = enc.encode_clauses(chunk, backbones=("sig400",))
            emb_list.append(l2_normalize_np(res["sig400"]))
        vecs = np.vstack(emb_list).astype(np.float32)

        sig_frames_by_vid: dict[str, np.ndarray] = {}
        wanted = set(vids_out)
        if args.features_dir is not None and args.features_dir.is_dir():
            for shard in sorted(args.features_dir.glob("*.npz")):
                with np.load(str(shard), allow_pickle=False) as z:
                    if "sig400_frames" not in z or "video_item_ids" not in z or "video_frame_counts" not in z:
                        continue
                    s_frames = z["sig400_frames"]
                    offset = 0
                    for item_raw, cnt_raw in zip(z["video_item_ids"].tolist(), z["video_frame_counts"].tolist()):
                        cnt = int(cnt_raw)
                        item_id = str(item_raw)
                        vid_key = item_id[len("full::"):] if item_id.startswith("full::") else None
                        if vid_key is None and "::" not in item_id and "/" not in item_id:
                            vid_key = item_id
                        if vid_key in wanted and cnt > 0:
                            sig_frames_by_vid[vid_key] = np.asarray(s_frames[offset : offset + cnt], dtype=np.float32)
                        offset += cnt

        faith_scores = np.full((len(vids_out),), np.nan, dtype=np.float32)
        for i, v_id in enumerate(vids_out):
            if v_id in sig_frames_by_vid:
                fsc = score_narration_visual_faithfulness(vecs[i], sig_frames_by_vid[v_id])
                faith_scores[i] = float(fsc)
                con.execute(
                    "UPDATE OfflineVideoNarrations SET faithfulness_score = ? WHERE video_id = ?",
                    (float(fsc), v_id),
                )
        con.commit()

        args.out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out_npz,
            video_ids=np.asarray(vids_out),
            vecs=vecs,
            faithfulness=faith_scores,
        )
        valid_f = faith_scores[np.isfinite(faith_scores)]
        f_summary = f"faithfulness_mean={float(np.mean(valid_f)):.3f} (<0.14={int(np.sum(valid_f < 0.14))})" if valid_f.size else "faithfulness=N/A"
        print(f"[OfflineNarration] Saved dense sig400 narrations: {args.out_npz} shape={vecs.shape} {f_summary}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    con.close()


if __name__ == "__main__":
    main()
