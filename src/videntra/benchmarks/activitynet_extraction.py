"""Local and Modal shard extraction for ActivityNet and VideoComp."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from videntra.benchmarks.activitynet_stage1 import collect_blinded_split_items, save_text_vocab
from videntra.ops.modal_worker import DEFAULT_EXTRACTION_BACKBONES, DEFAULT_VOLUME_NAME, extract_dense_embeddings_on_gpu

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WORK_ROOT = REPO_ROOT / "work" / "activitynet_videocomp_20261124"
DEFAULT_DATASETS_ROOT = REPO_ROOT / "data" / "datasets"
DEFAULT_HF_CACHE_ROOT = REPO_ROOT / "models" / "hf_cache"


def pull_modal_file(remote_rel_path: str, local_dst: Path) -> Path:
    """Download an artifact from Modal Volume `videntra-eval-artifacts` cleanly into local disk."""
    import modal  # type: ignore

    vol = modal.Volume.from_name(DEFAULT_VOLUME_NAME)
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_dst.with_suffix(local_dst.suffix + ".tmp")
    rel = remote_rel_path.lstrip("/")
    if rel.startswith("vol/videntra/"):
        rel = rel[len("vol/videntra/") :]
    with tmp.open("wb") as fh:
        vol.read_file_into_fileobj(rel, fh)
    tmp.replace(local_dst)
    return local_dst


def run_local_extract_shards(
    *,
    work_root: Path,
    run_id: str,
    shard_prefix: str,
    feat_dir: Path,
    video_items: Sequence[Mapping[str, Any]],
    text_items: Sequence[Mapping[str, Any]],
    num_frames: int = 48,
    shard_size: int = 40,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    hf_cache_root: Path = DEFAULT_HF_CACHE_ROOT,
    gpu_tag: str = "RTX3060",
) -> list[dict[str, Any]]:
    """Sequentially run local CUDA dense extraction shards with resumable SHA-256 receipts."""
    feat_dir.mkdir(parents=True, exist_ok=True)
    shards = [
        (i // shard_size, video_items[i : i + shard_size])
        for i in range(0, max(1, len(video_items)), shard_size)
    ] if video_items else []
    receipts: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for s_idx, v_chunk in shards:
        sid = f"{shard_prefix}_s{s_idx:03d}"
        local_npz = feat_dir / f"{sid}.npz"
        local_rc = feat_dir / f"{sid}_receipt.json"
        if local_npz.is_file() and local_rc.is_file():
            try:
                rc_saved = json.loads(local_rc.read_text(encoding="utf-8"))
                if int(rc_saved.get("total_decoded_frames", 0)) > 0 and rc_saved.get("status") == "validated":
                    receipts.append(rc_saved)
                    print(f"[extract-local] Reused validated {sid} ({len(v_chunk)} videos)", flush=True)
                    continue
            except Exception:
                pass
        t_chunk = text_items if s_idx == 0 else []
        res = extract_dense_embeddings_on_gpu(
            vol_root=work_root / "local_vol",
            run_id=run_id,
            gpu_tag=gpu_tag,
            shard_id=sid,
            video_items=v_chunk,
            text_items=t_chunk,
            num_frames=num_frames,
            backbones=DEFAULT_EXTRACTION_BACKBONES,
            raw_media_root=datasets_root,
            hf_cache_root=hf_cache_root,
            output_npz_path=local_npz,
            output_receipt_path=local_rc,
        )
        rc = res["receipt"]
        receipts.append(rc)
        telem = rc.get("telemetry") or {}
        print(
            f"[extract-local] Done {sid} ({s_idx+1}/{len(shards)}): videos={rc.get('num_videos')} "
            f"frames={rc.get('total_decoded_frames')} peak_alloc={telem.get('pytorch_peak_allocated_mib')}MiB "
            f"nvml={telem.get('nvml_total_used_mib')}MiB elapsed={rc.get('elapsed_sec')}s "
            f"(total={time.perf_counter()-t_all:.1f}s)",
            flush=True,
        )
    return receipts


def extract_split(
    work_root: Path,
    *,
    split: str,
    gpu_tier: str = "L40S",
    shard_size: int | None = None,
    num_frames: int = 48,
    backend: str = "local",
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
) -> dict[str, Any]:
    manifest = json.loads((work_root / "splits" / f"{split}_manifest.json").read_text(encoding="utf-8"))
    video_items, text_items = collect_blinded_split_items(manifest)
    feat_dir = work_root / "features" / split
    feat_dir.mkdir(parents=True, exist_ok=True)
    save_text_vocab(text_items, feat_dir / "text_vocab.json")

    if str(backend).lower() == "local":
        eff_bs = int(shard_size) if shard_size is not None else 40
        receipts = run_local_extract_shards(
            work_root=work_root,
            run_id=f"extract_{split}",
            shard_prefix=split,
            feat_dir=feat_dir,
            video_items=video_items,
            text_items=text_items,
            num_frames=num_frames,
            shard_size=eff_bs,
            datasets_root=datasets_root,
            gpu_tag="RTX3060",
        )
        summary = {
            "split": split,
            "backend": "local",
            "gpu_tag": "RTX3060",
            "num_shards": len(receipts),
            "total_video_items": len(video_items),
            "total_texts": len(text_items),
            "receipts": receipts,
        }
        (feat_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "receipts"}, indent=2))
        return summary

    from videntra.ops.modal_app import (
        app as modal_app,
        run_l40s_extract_shard,
        run_l4_extract_shard,
    )

    eff_bs = int(shard_size) if shard_size is not None else 150
    use_l40s = gpu_tier.upper() == "L40S"
    fn = run_l40s_extract_shard if use_l40s else run_l4_extract_shard
    gpu_tag = "L40S" if use_l40s else "L4"

    shards = [
        (i // eff_bs, video_items[i : i + eff_bs])
        for i in range(0, len(video_items), eff_bs)
    ]
    import modal  # type: ignore

    receipts: list[dict[str, Any]] = []
    todo_args: list[tuple[str, str, str, str, int]] = []
    todo_sids: list[str] = []
    for s_idx, v_chunk in shards:
        sid = f"{split}_s{s_idx:03d}"
        local_npz = feat_dir / f"{sid}.npz"
        local_rc = feat_dir / f"{sid}_receipt.json"
        if local_npz.is_file() and local_rc.is_file():
            rc_saved = json.loads(local_rc.read_text(encoding="utf-8"))
            if int(rc_saved.get("total_decoded_frames", 0)) > 0:
                receipts.append(rc_saved)
                continue
        # Include text_items on shard 0 only (texts are shared across split, avoiding redundant re-encoding!)
        t_chunk = text_items if s_idx == 0 else []
        todo_args.append((f"extract_{split}", sid, json.dumps(v_chunk), json.dumps(t_chunk), int(num_frames)))
        todo_sids.append(sid)

    if todo_args:
        with modal.enable_output(), modal_app.run():
            results = list(fn.starmap(todo_args))
        for sid, res in zip(todo_sids, results):
            rc = res["receipt"]
            receipts.append(rc)
            (feat_dir / f"{sid}_receipt.json").write_text(json.dumps(rc, indent=2, ensure_ascii=False), encoding="utf-8")
            pull_modal_file(
                f"extract_{split}/features_{gpu_tag}/{sid}/shard_features.npz",
                feat_dir / f"{sid}.npz",
            )

    summary = {"split": split, "gpu_tag": gpu_tag, "num_shards": len(shards), "total_video_items": len(video_items), "total_texts": len(text_items), "receipts": receipts}
    (feat_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "receipts"}, indent=2))
    return summary
