"""Local RTX 3060 6GB 3-backbone feature extraction for remaining clean ActivityNet train videos.

Zero-leakage invariant: strictly excludes every `video_id`, `source_group_id`, and `file_sha256`
present in `tune`, `valid_confirm`, `test`, `fresh_test`, and `train_clean`.
Prioritizes `K >= 4` multi-event videos first so long-chain samples are extracted in early shards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.modal_videntra_worker import (
    DEFAULT_EXTRACTION_BACKBONES,
    _extract_dense_embeddings_on_gpu,
    normalize_media_key,
)
from videntra.benchmarks.activitynet_stage1 import (
    collect_blinded_split_items as _collect_blinded_split_items,
    save_text_vocab as _save_text_vocab,
)
from scripts.run_activitynet_videocomp_pipeline import (
    DEFAULT_DATASETS_ROOT,
    DEFAULT_HF_CACHE_ROOT,
    DEFAULT_WORK_ROOT,
    pull_modal_file,
)

DEFAULT_SPLIT_SEED = 20261125
ALL_PRIOR_SPLITS: tuple[str, ...] = ("tune", "valid_confirm", "test", "fresh_test", "train_clean")


def build_train_clean_ext_manifest(
    *,
    work_root: Path = DEFAULT_WORK_ROOT,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    seed: int = DEFAULT_SPLIT_SEED,
) -> dict[str, Any]:
    """Create strictly disjoint `train_clean_ext_manifest.json` from remaining ANet train videos."""
    ann_path = work_root / "annotations" / "anet_captions_hf" / "raw_data" / "train.json"
    tr_dict = json.loads(ann_path.read_text(encoding="utf-8"))
    cat = json.loads((work_root / "media_catalog.json").read_text(encoding="utf-8"))

    valid_anet: dict[str, dict[str, Any]] = {}
    for e in cat.get("items", []):
        if e.get("domain") == "activitynet" and e.get("ok") and float(e.get("duration_sec", 0.0)) > 1.0:
            vid = normalize_media_key(str(e["video_id"]))
            rel = str(e["rel_path"])
            if (datasets_root / rel).is_file():
                valid_anet[vid] = {
                    "rel_path": rel,
                    "duration_sec": float(e["duration_sec"]),
                    "file_sha256": str(e.get("file_sha256") or ""),
                }

    excl_vids: set[str] = set()
    excl_shas: set[str] = set()
    split_vids: dict[str, set[str]] = {}
    split_shas: dict[str, set[str]] = {}

    for sp_name in ALL_PRIOR_SPLITS:
        sp_path = work_root / "splits" / f"{sp_name}_manifest.json"
        vids_sp: set[str] = set()
        shas_sp: set[str] = set()
        if sp_path.is_file():
            m = json.loads(sp_path.read_text(encoding="utf-8"))
            an = m.get("activitynet") or {}
            vids_sp.update(str(g) for g in an.get("source_groups", []))
            for rec in an.get("records", []):
                vids_sp.add(str(rec["video_id"]))
            for v in vids_sp:
                if v in valid_anet and valid_anet[v]["file_sha256"]:
                    shas_sp.add(valid_anet[v]["file_sha256"])
        split_vids[sp_name] = vids_sp
        split_shas[sp_name] = shas_sp
        excl_vids |= vids_sp
        excl_shas |= shas_sp

    cands: list[tuple[tuple[int, str], dict[str, Any], str]] = []
    seen_shas_local: set[str] = set()
    for raw_vid, entry in tr_dict.items():
        vid = normalize_media_key(raw_vid)
        if vid in excl_vids or vid not in valid_anet:
            continue
        sha = valid_anet[vid]["file_sha256"]
        if sha and (sha in excl_shas or sha in seen_shas_local):
            continue
        sents = [str(s).strip() for s in entry.get("sentences", [])]
        tss = entry.get("timestamps", [])
        if len(sents) < 2 or len(sents) != len(tss):
            continue
        events = [
            {"clause_id": f"e{i}", "start_sec": float(t[0]), "end_sec": float(t[1]), "text": sents[i]}
            for i, t in enumerate(tss)
            if len(t) == 2 and float(t[1]) > float(t[0])
        ]
        if len(events) < 2:
            continue
        if sha:
            seen_shas_local.add(sha)
        prio = 0 if len(events) >= 4 else 1
        h_key = hashlib.sha256(f"{seed}:train:{vid}".encode("utf-8")).hexdigest()
        cands.append((
            (prio, h_key),
            {
                "query_id": f"anet_cap_train_{vid}",
                "video_id": vid,
                "source_group_id": vid,
                "domain": "activitynet",
                "domain_orig": "activitynet",
                "public_pool": "train",
                "task_kind": "captions",
                "annotation_source": "train",
                "query_text": " ".join(ev["text"] for ev in events),
                "events": events,
                "media_rel_path": valid_anet[vid]["rel_path"],
                "duration_sec": valid_anet[vid]["duration_sec"],
            },
            sha,
        ))

    cands.sort(key=lambda x: x[0])
    recs = [x[1] for x in cands]
    vids_ext = [str(r["video_id"]) for r in recs]
    shas_ext = {x[2] for x in cands if x[2]}
    k4_count = sum(1 for r in recs if len(r["events"]) >= 4)

    split_vids["train_clean_ext"] = set(vids_ext)
    split_shas["train_clean_ext"] = shas_ext

    names = list(split_vids.keys())
    overlaps = {
        f"{names[i]}_x_{names[j]}": len(split_vids[names[i]] & split_vids[names[j]])
        for i in range(len(names))
        for j in range(i + 1, len(names))
    }
    sha_overlaps = {
        f"sha_{names[i]}_x_{names[j]}": len(split_shas[names[i]] & split_shas[names[j]])
        for i in range(len(names))
        for j in range(i + 1, len(names))
    }
    if any(v > 0 for v in overlaps.values()) or any(v > 0 for v in sha_overlaps.values()):
        raise AssertionError(f"Split leakage detected: vid={overlaps} sha={sha_overlaps}")

    manifest = {
        "split": "train_clean_ext",
        "seed": int(seed),
        "activitynet": {
            "source_groups": vids_ext,
            "gallery_video_ids": vids_ext,
            "records": recs,
        },
        "youcook2": {"source_groups": [], "gallery_video_ids": [], "records": []},
    }
    out_p = work_root / "splits" / "train_clean_ext_manifest.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "split": "train_clean_ext",
        "videos": len(recs),
        "k_ge_4_videos": k4_count,
        "manifest_path": str(out_p),
        "pairwise_overlaps": overlaps,
        "sha_overlaps": sha_overlaps,
    }


def _ordered_video_items(
    manifest: Mapping[str, Any],
    video_items: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Reorder collected `video_items` to match `manifest['activitynet']['records']` (K>=4 first)."""
    by_vid = {str(it["video_id"]): dict(it) for it in video_items}
    ordered: list[dict[str, Any]] = []
    for r in manifest["activitynet"]["records"]:
        v = str(r["video_id"])
        if v in by_vid:
            ordered.append(by_vid.pop(v))
    ordered.extend(by_vid.values())
    return ordered


def _verify_npz_norms(npz_path: Path) -> dict[str, Any]:
    """Verify `.npz` tensor shapes, float16 dtype, finite values, and unit L2 norms."""
    d = np.load(npz_path, allow_pickle=False)
    stats: dict[str, Any] = {}
    for b in DEFAULT_EXTRACTION_BACKBONES:
        arr = d[f"{b}_frames"].astype(np.float32)
        norms = np.linalg.norm(arr, axis=-1)
        stats[b] = {
            "shape": list(d[f"{b}_frames"].shape),
            "dtype": str(d[f"{b}_frames"].dtype),
            "finite": bool(np.all(np.isfinite(arr))),
            "norm_min": round(float(norms.min()), 5) if len(norms) else 0.0,
            "norm_mean": round(float(norms.mean()), 5) if len(norms) else 0.0,
            "norm_max": round(float(norms.max()), 5) if len(norms) else 0.0,
        }
    d.close()
    return stats


def run_pilot(
    *,
    work_root: Path = DEFAULT_WORK_ROOT,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    hf_cache_root: Path = DEFAULT_HF_CACHE_ROOT,
    num_videos: int = 20,
    num_frames: int = 48,
) -> dict[str, Any]:
    """Run a bounded RTX 3060 pilot extraction and measure VRAM + real throughput."""
    full_m = json.loads((work_root / "splits" / "train_clean_ext_manifest.json").read_text(encoding="utf-8"))
    total_ext_videos = len(full_m["activitynet"]["records"])
    pilot_recs = list(full_m["activitynet"]["records"][: int(num_videos)])
    pilot_m = {
        "split": "train_clean_ext_pilot",
        "seed": full_m.get("seed", DEFAULT_SPLIT_SEED),
        "activitynet": {
            "source_groups": [str(r["video_id"]) for r in pilot_recs],
            "gallery_video_ids": [str(r["video_id"]) for r in pilot_recs],
            "records": pilot_recs,
        },
        "youcook2": {"source_groups": [], "gallery_video_ids": [], "records": []},
    }
    video_items, text_items = _collect_blinded_split_items(pilot_m)
    video_items = _ordered_video_items(pilot_m, video_items)

    pilot_dir = work_root / "features" / "train_clean_ext_pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    _save_text_vocab(text_items, pilot_dir / "text_vocab.json")

    sid = "pilot_s000"
    npz_p = pilot_dir / f"{sid}.npz"
    rc_p = pilot_dir / f"{sid}_receipt.json"
    t0 = time.perf_counter()
    res = _extract_dense_embeddings_on_gpu(
        vol_root=work_root / "local_vol",
        run_id="extract_train_clean_ext_pilot",
        gpu_tag="RTX3060",
        shard_id=sid,
        video_items=video_items,
        text_items=text_items,
        num_frames=num_frames,
        backbones=DEFAULT_EXTRACTION_BACKBONES,
        raw_media_root=datasets_root,
        hf_cache_root=hf_cache_root,
        output_npz_path=npz_p,
        output_receipt_path=rc_p,
    )
    wall_sec = max(0.01, time.perf_counter() - t0)
    rc = res["receipt"]
    telem = rc.get("telemetry") or {}
    norm_stats = _verify_npz_norms(npz_p)

    # Estimate encode rate separately from model load overhead (which amortizes over shard_size=150)
    load_sum = sum(float(v) for v in (rc.get("backbone_load_sec") or {}).values())
    encode_plus_decode_sec = max(0.01, wall_sec - load_sum)
    vids_done = max(1, int(rc.get("num_videos", len(video_items))) - len(rc.get("decode_errors", [])))
    vpm_encode_only = vids_done / (encode_plus_decode_sec / 60.0)

    # Full run with shard_size=150: each shard pays ~load_sum + 150 / vpm_encode_only * 60
    est_shards = (total_ext_videos + 149) // 150
    est_full_sec = est_shards * load_sum + (total_ext_videos / max(1e-6, vpm_encode_only)) * 60.0

    report = {
        "pilot_videos_requested": int(num_videos),
        "pilot_videos_ok": vids_done,
        "pilot_texts": len(text_items),
        "decode_errors": len(rc.get("decode_errors", [])),
        "wall_sec": round(wall_sec, 2),
        "load_sec_total": round(load_sum, 2),
        "decode_plus_encode_sec": round(encode_plus_decode_sec, 2),
        "encode_videos_per_min": round(vpm_encode_only, 2),
        "peak_alloc_mib": telem.get("pytorch_peak_allocated_mib"),
        "nvml_used_mib": telem.get("nvml_total_used_mib"),
        "within_6gib_budget": telem.get("within_6gib_budget"),
        "backbone_norms": norm_stats,
        "full_ext_total_videos": total_ext_videos,
        "est_full_shards_150": est_shards,
        "est_full_hours": round(est_full_sec / 3600.0, 2),
    }
    (pilot_dir / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[pilot-report]", json.dumps(report, indent=2), flush=True)
    return report


def run_full_extraction(
    *,
    work_root: Path = DEFAULT_WORK_ROOT,
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    hf_cache_root: Path = DEFAULT_HF_CACHE_ROOT,
    shard_size: int = 150,
    num_frames: int = 48,
    backend: str = "local",
    gpu_tier: str = "H100",
    max_containers: int = 8,
) -> dict[str, Any]:
    """Run resumable full `train_clean_ext` 3-backbone extraction (local or Modal) with `progress.json`."""
    manifest = json.loads((work_root / "splits" / "train_clean_ext_manifest.json").read_text(encoding="utf-8"))
    k4_vids = {str(r["video_id"]) for r in manifest["activitynet"]["records"] if len(r["events"]) >= 4}
    video_items, text_items = _collect_blinded_split_items(manifest)
    video_items = _ordered_video_items(manifest, video_items)

    feat_dir = work_root / "features" / "train_clean_ext"
    feat_dir.mkdir(parents=True, exist_ok=True)
    _save_text_vocab(text_items, feat_dir / "text_vocab.json")

    shards = [
        (i // shard_size, video_items[i : i + shard_size])
        for i in range(0, len(video_items), shard_size)
    ]
    chunks_by_sid = {f"train_clean_ext_s{s_idx:03d}": v_chunk for s_idx, v_chunk in shards}
    total_videos = len(video_items)
    total_shards = len(shards)

    state: dict[str, Any] = {
        "done_shards": 0,
        "done_videos": 0,
        "k4_done": 0,
        "decode_errors_total": 0,
        "fresh_videos": 0,
        "peak_alloc": 0.0,
        "peak_nvml": 0.0,
    }
    t_fresh_start = time.perf_counter()
    pending: list[tuple[int, str, list[dict[str, Any]]]] = []

    def _record_shard(sid: str, rc: Mapping[str, Any], *, reused: bool) -> None:
        v_chunk = chunks_by_sid[sid]
        telem = rc.get("telemetry") or {}
        if telem.get("pytorch_peak_allocated_mib"):
            state["peak_alloc"] = max(state["peak_alloc"], float(telem["pytorch_peak_allocated_mib"]))
        if telem.get("nvml_total_used_mib"):
            state["peak_nvml"] = max(state["peak_nvml"], float(telem["nvml_total_used_mib"]))

        state["done_shards"] += 1
        state["done_videos"] += len(v_chunk)
        state["k4_done"] += sum(1 for it in v_chunk if str(it["video_id"]) in k4_vids)
        state["decode_errors_total"] += len(rc.get("decode_errors", []))
        if not reused:
            state["fresh_videos"] += len(v_chunk)

        elapsed_fresh = max(0.01, time.perf_counter() - t_fresh_start)
        vpm = (state["fresh_videos"] / (elapsed_fresh / 60.0)) if state["fresh_videos"] > 0 and elapsed_fresh > 1.0 else 0.0
        rem_videos = max(0, total_videos - state["done_videos"])
        eta_min = (rem_videos / vpm) if vpm > 0.0 else None

        prog = {
            "status": "completed" if state["done_shards"] >= total_shards else "running",
            "backend": str(backend).lower(),
            "gpu_tier": gpu_tier.upper() if str(backend).lower() == "modal" else "RTX3060",
            "done_shards": state["done_shards"],
            "total_shards": total_shards,
            "done_videos": state["done_videos"],
            "total_videos": total_videos,
            "pct": round(100.0 * state["done_videos"] / max(1, total_videos), 2),
            "k4_done": state["k4_done"],
            "k4_total": len(k4_vids),
            "decode_errors_total": state["decode_errors_total"],
            "videos_per_min": round(vpm, 2),
            "eta_min": round(eta_min, 1) if eta_min is not None else None,
            "peak_alloc_mib": round(state["peak_alloc"], 2),
            "peak_nvml_mib": round(state["peak_nvml"], 2),
            "last_shard": sid,
            "reused_last": reused,
        }
        (feat_dir / "progress.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")
        print(
            f"[ext {state['done_shards']}/{total_shards} | {sid}] {state['done_videos']}/{total_videos} ({prog['pct']:.1f}%) "
            f"| K>=4: {state['k4_done']}/{len(k4_vids)} | rate={prog['videos_per_min']} vid/m "
            f"| eta={prog['eta_min']}m | alloc={prog['peak_alloc_mib']}MiB | reused={reused}",
            flush=True,
        )

    for s_idx, v_chunk in shards:
        sid = f"train_clean_ext_s{s_idx:03d}"
        local_npz = feat_dir / f"{sid}.npz"
        local_rc = feat_dir / f"{sid}_receipt.json"
        if local_npz.is_file() and local_rc.is_file():
            try:
                rc_saved = json.loads(local_rc.read_text(encoding="utf-8"))
                if int(rc_saved.get("total_decoded_frames", 0)) > 0 and rc_saved.get("status") == "validated":
                    _record_shard(sid, rc_saved, reused=True)
                    continue
            except Exception:
                pass
        pending.append((s_idx, sid, v_chunk))

    use_modal = str(backend).lower() == "modal"
    gpu_tag = gpu_tier.upper() if use_modal else "RTX3060"
    if pending and use_modal:
        os.environ["VIDENTRA_MODAL_MAX_CONTAINERS"] = str(max(1, int(max_containers)))
        import modal  # type: ignore
        from scripts.modal_app_functions import (
            app as modal_app,
            run_h100_extract_shard,
            run_l40s_extract_shard,
            vol as modal_vol,
        )

        fn = run_h100_extract_shard if gpu_tag == "H100" else run_l40s_extract_shard
        gpu_tag = "H100" if fn is run_h100_extract_shard else "L40S"

        # Pull any already-completed shards present on the Modal Volume before dispatching GPU jobs
        try:
            remote_entries = {Path(e.path).name for e in modal_vol.listdir(f"extract_train_clean_ext/features_{gpu_tag}")}
        except Exception:
            remote_entries = set()
        still_pending: list[tuple[int, str, list[dict[str, Any]]]] = []
        for s_idx, sid, v_chunk in pending:
            if sid in remote_entries:
                local_rc = feat_dir / f"{sid}_receipt.json"
                local_npz = feat_dir / f"{sid}.npz"
                try:
                    pull_modal_file(f"extract_train_clean_ext/features_{gpu_tag}/{sid}/shard_receipt.json", local_rc)
                    rc_rem = json.loads(local_rc.read_text(encoding="utf-8"))
                    if int(rc_rem.get("total_decoded_frames", 0)) > 0 and rc_rem.get("status") == "validated":
                        pull_modal_file(f"extract_train_clean_ext/features_{gpu_tag}/{sid}/shard_features.npz", local_npz)
                        _record_shard(sid, rc_rem, reused=True)
                        continue
                except Exception:
                    pass
            still_pending.append((s_idx, sid, v_chunk))
        pending = still_pending

        if pending:
            t_fresh_start = time.perf_counter()
            todo_args = [
                (
                    "extract_train_clean_ext",
                    sid,
                    json.dumps(v_chunk),
                    json.dumps(text_items if s_idx == 0 else []),
                    int(num_frames),
                )
                for s_idx, sid, v_chunk in pending
            ]
            with modal.enable_output(), modal_app.run():
                for res in fn.starmap(todo_args, order_outputs=False):
                    rc = res["receipt"]
                    sid = str(rc["shard_id"])
                    (feat_dir / f"{sid}_receipt.json").write_text(json.dumps(rc, indent=2, ensure_ascii=False), encoding="utf-8")
                    pull_modal_file(
                        f"extract_train_clean_ext/features_{gpu_tag}/{sid}/shard_features.npz",
                        feat_dir / f"{sid}.npz",
                    )
                    _record_shard(sid, rc, reused=False)
    elif pending:
        t_fresh_start = time.perf_counter()
        for s_idx, sid, v_chunk in pending:
            res = _extract_dense_embeddings_on_gpu(
                vol_root=work_root / "local_vol",
                run_id="extract_train_clean_ext",
                gpu_tag="RTX3060",
                shard_id=sid,
                video_items=v_chunk,
                text_items=(text_items if s_idx == 0 else []),
                num_frames=num_frames,
                backbones=DEFAULT_EXTRACTION_BACKBONES,
                raw_media_root=datasets_root,
                hf_cache_root=hf_cache_root,
                output_npz_path=feat_dir / f"{sid}.npz",
                output_receipt_path=feat_dir / f"{sid}_receipt.json",
            )
            _record_shard(sid, res["receipt"], reused=False)

    summary = {
        "split": "train_clean_ext",
        "backend": ("modal" if use_modal else "local"),
        "gpu_tag": gpu_tag,
        "num_shards": total_shards,
        "total_video_items": total_videos,
        "k4_total": len(k4_vids),
        "total_texts": len(text_items),
        "decode_errors_total": state["decode_errors_total"],
        "peak_alloc_mib": round(state["peak_alloc"], 2),
        "peak_nvml_mib": round(state["peak_nvml"], 2),
    }
    (feat_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 3-backbone shards for remaining clean ActivityNet train videos.")
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--hf-cache-root", type=Path, default=DEFAULT_HF_CACHE_ROOT)
    parser.add_argument("--build-manifest", action="store_true")
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--run-full", action="store_true")
    parser.add_argument("--backend", choices=["local", "modal"], default="local")
    parser.add_argument("--gpu-tier", choices=["H100", "L40S"], default="H100")
    parser.add_argument("--max-containers", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=150)
    parser.add_argument("--num-frames", type=int, default=48)
    args = parser.parse_args()

    if args.build_manifest:
        res_m = build_train_clean_ext_manifest(work_root=args.work_root, datasets_root=args.datasets_root)
        print("[manifest]", json.dumps(res_m, indent=2), flush=True)
    if args.pilot > 0:
        run_pilot(
            work_root=args.work_root,
            datasets_root=args.datasets_root,
            hf_cache_root=args.hf_cache_root,
            num_videos=args.pilot,
            num_frames=args.num_frames,
        )
    if args.run_full:
        run_full_extraction(
            work_root=args.work_root,
            datasets_root=args.datasets_root,
            hf_cache_root=args.hf_cache_root,
            shard_size=args.shard_size,
            num_frames=args.num_frames,
            backend=args.backend,
            gpu_tier=args.gpu_tier,
            max_containers=args.max_containers,
        )


if __name__ == "__main__":
    main()
