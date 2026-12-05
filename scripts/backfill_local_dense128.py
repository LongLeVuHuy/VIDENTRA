"""Backfill missing `dense128` 3-backbone shards for local DB videos (`20` YouCook2 + `3` ActivityNet).

Zero-leakage invariant: strictly verifies zero overlap between target videos and
`valid_confirm`, `test`, and `fresh_test` manifests, and writes additively to
`tune_dense128_s007.npz` without touching `s000..s006`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.modal_videntra_worker import (
    DEFAULT_EXTRACTION_BACKBONES,
    _extract_dense_embeddings_on_gpu,
)

DEFAULT_DB_PATH = REPO_ROOT / "data" / "processed" / "catalog" / "corpus_metadata.db"
DEFAULT_DATASETS_ROOT = REPO_ROOT / "data" / "datasets"
DEFAULT_HF_CACHE_ROOT = REPO_ROOT / "models" / "hf_cache"
DEFAULT_WORK_ROOT = REPO_ROOT / "work" / "activitynet_videocomp_20261124"
DEFAULT_DENSE128_DIR = DEFAULT_WORK_ROOT / "features" / "tune_dense128"
DISJOINT_MANIFESTS = ("valid_confirm_manifest.json", "test_manifest.json", "fresh_test_manifest.json")


def _collect_existing_dense128_ids(dense_dir: Path, *, exclude_shard: str) -> set[str]:
    existing: set[str] = set()
    for p in sorted(dense_dir.glob("*.npz")):
        if p.stem == exclude_shard:
            continue
        z = np.load(p, allow_pickle=True)
        if "video_item_ids" in z.files:
            for item in z["video_item_ids"]:
                s = str(item)
                existing.add(s[6:] if s.startswith("full::") else s)
    return existing


def _assert_zero_leakage(target_vids: set[str], splits_dir: Path) -> None:
    for m_name in DISJOINT_MANIFESTS:
        m_path = splits_dir / m_name
        if not m_path.is_file():
            continue
        doc = json.loads(m_path.read_text(encoding="utf-8"))
        disjoint_vids: set[str] = set()
        for ds_key in ("activitynet", "youcook2"):
            for r in (doc.get(ds_key) or {}).get("records", []):
                if r.get("video_id"):
                    disjoint_vids.add(str(r["video_id"]))
        overlap = sorted(target_vids & disjoint_vids)
        if overlap:
            raise RuntimeError(f"Zero-leakage violation against {m_name}: {overlap}")


def _to_datasets_rel_path(file_path: str, datasets_root: Path) -> str:
    p = Path(file_path)
    if p.is_absolute():
        return str(p.relative_to(datasets_root)).replace("\\", "/")
    norm = file_path.replace("\\", "/")
    prefix = "data/datasets/"
    if norm.startswith(prefix):
        return norm[len(prefix) :]
    return norm


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill missing dense128 3-BB features for local DB videos.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--hf-cache-root", type=Path, default=DEFAULT_HF_CACHE_ROOT)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--dense128-dir", type=Path, default=DEFAULT_DENSE128_DIR)
    parser.add_argument("--shard-id", type=str, default="tune_dense128_s007")
    parser.add_argument("--num-frames", type=int, default=128)
    args = parser.parse_args()

    con = sqlite3.connect(str(args.db_path))
    db_rows = con.execute("SELECT video_id, dataset, file_path FROM Videos ORDER BY dataset, video_id").fetchall()
    con.close()

    existing = _collect_existing_dense128_ids(args.dense128_dir, exclude_shard=args.shard_id)
    missing_rows = [(str(v), str(ds), str(fp)) for v, ds, fp in db_rows if str(v) not in existing]
    if not missing_rows:
        print(f"All {len(db_rows)} DB videos already present in {args.dense128_dir}. Nothing to do.")
        return

    target_vids = {v for v, _, _ in missing_rows}
    _assert_zero_leakage(target_vids, args.work_root / "splits")

    video_items: list[dict[str, Any]] = []
    for vid, ds, fp in missing_rows:
        rel_path = _to_datasets_rel_path(fp, args.datasets_root)
        media_p = args.datasets_root / rel_path
        if not media_p.is_file():
            raise FileNotFoundError(f"Missing media for {vid} ({ds}): {media_p}")
        video_items.append({"item_id": f"full::{vid}", "rel_path": rel_path})

    print(f"Extracting dense{args.num_frames} for {len(video_items)} missing DB videos -> {args.shard_id}.npz ...", flush=True)
    res = _extract_dense_embeddings_on_gpu(
        vol_root=args.work_root / "local_vol",
        run_id="backfill_local_dense128",
        gpu_tag="RTX3060",
        shard_id=args.shard_id,
        video_items=video_items,
        text_items=[],
        num_frames=int(args.num_frames),
        backbones=DEFAULT_EXTRACTION_BACKBONES,
        raw_media_root=args.datasets_root,
        hf_cache_root=args.hf_cache_root,
        output_npz_path=args.dense128_dir / f"{args.shard_id}.npz",
        output_receipt_path=args.dense128_dir / f"{args.shard_id}_receipt.json",
    )
    rc = res["receipt"]
    print(json.dumps(rc, indent=2, ensure_ascii=False), flush=True)
    if rc.get("decode_errors"):
        raise RuntimeError(f"Decode errors during dense128 backfill: {rc['decode_errors']}")

    all_after = _collect_existing_dense128_ids(args.dense128_dir, exclude_shard="__none__")
    db_vids = {str(v) for v, _, _ in db_rows}
    covered = len(db_vids & all_after)
    print(f"Verified DB coverage in {args.dense128_dir}: {covered}/{len(db_vids)} (total dense128 items={len(all_after)})", flush=True)


if __name__ == "__main__":
    main()
