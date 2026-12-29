"""Track 1 PE-Core-L-14-336 Shard-Resumable Feature Extractor (PTS * time_base, Atomic Writes).

Zero-Leakage & Protocol Guarantees:
- Decodes frames in true presentation order via PyAV (`PTS * time_base` bin-centers; NEVER `timestamp * FPS`).
- Records explicit `video_valid_frame_mask` marking unique strictly-increasing decoded frames vs repeated slots.
- Encodes with pinned `timm/PE-Core-L-14-336` (FP16 on CUDA, 1024-d, ~1.52 GiB VRAM) + L2-normalized texts.
- Shard-resumable (`pel_s{idx:03d}.npz` + `pel_s{idx:03d}_receipt.json`) with SHA-256 verification and atomic `tmp + os.replace`.
- Explicitly blocks reading or writing under `features/test/` or sealed test directories.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.modal_videntra_worker import (  # noqa: E402
    PINNED_BACKBONES,
    _cached_weight_sha256,
    _decode_presentation_order_bin_frames,
    _gpu_total_vram_gib,
    _resolve_video_media_path,
    _run_adaptive_image_batches,
    sha256_file,
)

FORBIDDEN_PATH_FRAGMENTS: tuple[str, ...] = (
    "features/test",
    "features\\test",
    "fresh_test",
    "valid_confirm",
)


def _assert_allowed_path(path: Path, role: str) -> None:
    norm = str(path).replace("\\", "/").lower()
    for bad in FORBIDDEN_PATH_FRAGMENTS:
        if bad.replace("\\", "/") in norm:
            raise ValueError(f"Access to forbidden sealed/test path for {role}: {path}")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_npz(path: Path, payload: Mapping[str, Any], *, compress: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        if compress:
            np.savez_compressed(fh, **payload)
        else:
            np.savez(fh, **payload)
    os.replace(tmp, path)


class ResidentOpenCLIPEncoder:
    """Lazy-loaded OpenCLIP encoder kept resident across shards to avoid repeated model reloads."""

    def __init__(
        self,
        *,
        spec: Mapping[str, Any],
        device: str,
        cache_root: Path | None = None,
    ) -> None:
        self.spec = dict(spec)
        self.device = str(device)
        self.cache_root = Path(cache_root) if cache_root is not None else (REPO_ROOT / "models/hf_cache")
        self._mdl: Any = None
        self._preproc: Any = None
        self._tok: Any = None
        self._dtype: Any = None
        self._is_cuda = False
        self._init_img_bs = 32
        self._ctx_len = int(self.spec.get("ctx_default", 32))

    def _ensure_loaded(self) -> float:
        if self._mdl is not None:
            return 0.0
        from huggingface_hub import snapshot_download  # type: ignore
        import open_clip  # type: ignore

        t0 = perf_counter()
        cache_dir = self.cache_root / "open_clip" / str(self.spec["model_id"]).replace("/", "__")
        w_file = cache_dir / str(self.spec["weights_file"])
        if not (w_file.is_file() and _cached_weight_sha256(w_file) == self.spec["weights_sha256"]):
            snapshot_download(
                repo_id=self.spec["model_id"],
                revision=self.spec["revision"],
                allow_patterns=["open_clip_config.json", str(self.spec["weights_file"]), "*.json", "*.txt"],
                local_dir=str(cache_dir),
            )
        if _cached_weight_sha256(w_file) != self.spec["weights_sha256"]:
            raise RuntimeError(f"Weight SHA-256 mismatch for {self.spec['model_id']}")

        try:
            mdl, _, preproc = open_clip.create_model_and_transforms(f"local-dir:{cache_dir}")
            tok = open_clip.get_tokenizer(f"local-dir:{cache_dir}")
        except Exception:
            mdl, _, preproc = open_clip.create_model_and_transforms(
                self.spec["fallback_arch"], pretrained=str(cache_dir / str(self.spec["weights_file"]))
            )
            tok = open_clip.get_tokenizer(self.spec["fallback_arch"])

        is_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        dtype = torch.float16 if is_cuda else torch.float32
        mdl = mdl.eval().to(device=self.device, dtype=dtype)
        vram_gib = _gpu_total_vram_gib() if is_cuda else 0.0
        low_vram = is_cuda and vram_gib <= 8.5
        high_vram = is_cuda and vram_gib >= 70.0
        self._init_img_bs = 16 if low_vram else (128 if high_vram else 64)
        self._ctx_len = int(getattr(mdl, "context_length", self.spec.get("ctx_default", 32)))
        self._mdl = mdl
        self._preproc = preproc
        self._tok = tok
        self._dtype = dtype
        self._is_cuda = is_cuda
        return perf_counter() - t0

    def encode(self, *, all_images: Sequence[Any], texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray, float]:
        load_sec = self._ensure_loaded()
        dim = int(self.spec["dim"])
        frame_vecs = np.zeros((len(all_images), dim), dtype=np.float16)
        text_vecs = np.zeros((len(texts), dim), dtype=np.float32)

        with torch.inference_mode():
            if all_images:
                def _encode_img_slice(st: int, en: int) -> None:
                    sub = all_images[st:en]
                    cpu_t = torch.stack([self._preproc(im) for im in sub])
                    if self._is_cuda:
                        cpu_t = cpu_t.pin_memory()
                        tens = cpu_t.to(device=self.device, dtype=self._dtype, non_blocking=True)
                    else:
                        tens = cpu_t.to(device=self.device, dtype=self._dtype)
                    feats = self._mdl.encode_image(tens)
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    frame_vecs[st:en] = feats.cpu().numpy().astype(np.float16)

                _run_adaptive_image_batches(len(all_images), self._init_img_bs, _encode_img_slice, self.device)

            if texts:
                txt_bs = 128
                for st in range(0, len(texts), txt_bs):
                    sub_t = list(texts[st : st + txt_bs])
                    try:
                        tk_ids = self._tok(sub_t, context_length=self._ctx_len).to(self.device)
                    except TypeError:
                        tk_ids = self._tok(sub_t).to(self.device)
                    t_feats = self._mdl.encode_text(tk_ids)
                    t_feats = t_feats / t_feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    text_vecs[st : st + len(sub_t)] = t_feats.float().cpu().numpy().astype(np.float32)

        if self._is_cuda:
            torch.cuda.synchronize()
        return frame_vecs, text_vecs, load_sec

    def close(self) -> None:
        if self._mdl is not None:
            del self._mdl, self._preproc, self._tok
            self._mdl = None
            self._preproc = None
            self._tok = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _decode_shard_videos(
    sub_vids: Sequence[Mapping[str, Any]],
    *,
    media_root: Path,
    num_frames: int,
    decode_workers: int,
    decoder: Callable[..., tuple[list[Any], list[int], list[float], float]],
) -> dict[str, Any]:
    """Decode one shard of videos in presentation order (`PTS * time_base`) on CPU."""
    vid_ords_padded = np.full((len(sub_vids), num_frames), -1, dtype=np.int32)
    vid_pts_padded = np.full((len(sub_vids), num_frames), np.nan, dtype=np.float32)
    vid_mask_padded = np.zeros((len(sub_vids), num_frames), dtype=bool)
    vid_ids: list[str] = []
    vid_counts: list[int] = []
    vid_durs: list[float] = []
    all_images: list[Any] = []
    decode_errors: list[dict[str, str]] = []
    total_neg_steps = 0
    total_dup_slots = 0

    def _decode_one(idx_v: tuple[int, Mapping[str, Any]]) -> tuple[int, str, list[Any], list[int], list[float], float, str | None]:
        loc_i, item = idx_v
        vpath = _resolve_video_media_path(media_root, str(item["rel_path"]))
        try:
            imgs, ords, pts_s, dur = decoder(
                vpath,
                num_frames=num_frames,
                clip_start_sec=item.get("clip_start_sec"),
                clip_end_sec=item.get("clip_end_sec"),
            )
            return loc_i, str(item["feature_item_id"]), imgs, ords, pts_s, float(dur), None
        except Exception as exc:
            return loc_i, str(item["feature_item_id"]), [], [], [], 0.0, str(exc)[:180]

    with ThreadPoolExecutor(max_workers=max(1, int(decode_workers))) as pool:
        decoded = list(pool.map(_decode_one, enumerate(sub_vids)))
    decoded.sort(key=lambda r: r[0])

    for loc_i, f_id, imgs, ords, pts_s, dur, err_s in decoded:
        vid_ids.append(f_id)
        if err_s is not None:
            vid_counts.append(0)
            vid_durs.append(0.0)
            decode_errors.append({"feature_item_id": f_id, "error": err_s})
            continue
        n_got = min(len(imgs), len(ords), len(pts_s), num_frames)
        mask_i, neg_i = _build_valid_frame_mask(ords[:n_got], pts_s[:n_got], num_frames)
        if neg_i > 0:
            raise RuntimeError(f"Negative PTS step detected in {f_id}: {neg_i}")
        total_neg_steps += neg_i
        total_dup_slots += max(0, n_got - int(np.sum(mask_i)))
        all_images.extend(imgs[:n_got])
        vid_counts.append(n_got)
        vid_durs.append(dur)
        vid_ords_padded[loc_i, :n_got] = np.asarray(ords[:n_got], dtype=np.int32)
        vid_pts_padded[loc_i, :n_got] = np.asarray(pts_s[:n_got], dtype=np.float32)
        vid_mask_padded[loc_i] = mask_i

    return {
        "vid_ids": vid_ids,
        "vid_counts": vid_counts,
        "vid_durs": vid_durs,
        "vid_ords_padded": vid_ords_padded,
        "vid_pts_padded": vid_pts_padded,
        "vid_mask_padded": vid_mask_padded,
        "all_images": all_images,
        "decode_errors": decode_errors,
        "total_neg_steps": total_neg_steps,
        "total_dup_slots": total_dup_slots,
    }


def _build_valid_frame_mask(ords: Sequence[int], pts_s: Sequence[float], num_frames: int) -> tuple[np.ndarray, int]:
    """Build explicit boolean mask for unique strictly-increasing decoded presentation-order frames."""
    mask = np.zeros((num_frames,), dtype=bool)
    neg_steps = 0
    last_i = -1
    n_got = min(len(ords), len(pts_s), num_frames)
    for i in range(n_got):
        t_i = float(pts_s[i])
        o_i = int(ords[i])
        if not np.isfinite(t_i) or o_i < 0:
            continue
        if last_i >= 0 and t_i < float(pts_s[last_i]) - 1e-6:
            neg_steps += 1
        if last_i < 0 or (o_i > int(ords[last_i]) and t_i > float(pts_s[last_i])):
            mask[i] = True
            last_i = i
    return mask, neg_steps


def _parse_manifest_videos_and_texts(
    manifest_obj: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]]]:
    """Parse arbitrary VPRG / ActivityNet / generic video manifest into normalized video & text lists."""
    queries_raw: list[dict[str, Any]] = []
    videos: list[dict[str, Any]] = []
    seen_vids: set[str] = set()

    if isinstance(manifest_obj, Mapping):
        if "queries" in manifest_obj:
            queries_raw = [dict(q) for q in (manifest_obj.get("queries") or ())]
        if "gallery_items" in manifest_obj:
            raw_list = manifest_obj["gallery_items"]
        elif "videos" in manifest_obj:
            raw_list = manifest_obj["videos"]
        elif "activitynet" in manifest_obj and isinstance(manifest_obj["activitynet"], Mapping):
            raw_list = manifest_obj["activitynet"].get("records") or ()
        else:
            raw_list = ()
    elif isinstance(manifest_obj, Sequence):
        raw_list = manifest_obj
    else:
        raise ValueError("Unsupported manifest format")

    for entry in raw_list:
        vid = str(entry["video_id"])
        if vid in seen_vids:
            continue
        seen_vids.add(vid)
        rel = str(
            entry.get("rel_path")
            or entry.get("media_rel_path")
            or entry.get("media_path")
            or f"v_{vid}.mp4"
        )
        videos.append({
            "video_id": vid,
            "feature_item_id": str(entry.get("feature_item_id") or f"full::{vid}"),
            "rel_path": rel,
            "clip_start_sec": entry.get("clip_start_sec"),
            "clip_end_sec": entry.get("clip_end_sec"),
        })

    seen_texts: set[str] = set()
    text_items: list[dict[str, str]] = []
    explicit_texts = manifest_obj.get("texts") if isinstance(manifest_obj, Mapping) else None
    if isinstance(explicit_texts, Sequence):
        for idx, t in enumerate(explicit_texts):
            if isinstance(t, Mapping):
                txt = str(t.get("text") or "").strip()
                tid = str(t.get("text_id") or f"t_{idx:06d}")
            else:
                txt = str(t).strip()
                tid = f"t_{idx:06d}"
            if txt and txt not in seen_texts:
                seen_texts.add(txt)
                text_items.append({"text_id": tid, "text": txt})
    for q in queries_raw:
        for s in q.get("sentences") or ():
            txt = str(s).strip()
            if txt and txt not in seen_texts:
                seen_texts.add(txt)
                text_items.append({"text_id": f"t_{len(text_items):06d}", "text": txt})

    return videos, text_items, queries_raw


def extract_vprg_pel_shards(
    *,
    manifest_path: Path,
    media_root: Path,
    out_dir: Path,
    shard_size: int = 100,
    num_frames: int = 48,
    device: str = "cuda:0",
    hf_cache_root: Path | None = None,
    decode_workers: int = 6,
    decode_fn: Callable[..., tuple[list[Any], list[int], list[float], float]] | None = None,
    encode_fn: Callable[..., tuple[np.ndarray, np.ndarray, float]] | None = None,
    encoder_factory: Callable[..., Any] | None = None,
    prefetch_next_shard: bool = True,
    compress_npz: bool = False,
) -> dict[str, Any]:
    """Extract `PE-Core-L-14-336` 48f PTS-ledger shards + text vectors with resident model & atomic resume."""
    _assert_allowed_path(manifest_path, "manifest_path")
    _assert_allowed_path(media_root, "media_root")
    _assert_allowed_path(out_dir, "out_dir")

    manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    videos, text_items, queries_raw = _parse_manifest_videos_and_texts(manifest_obj)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = hf_cache_root or (REPO_ROOT / "models/hf_cache")
    decoder = decode_fn or _decode_presentation_order_bin_frames
    spec = PINNED_BACKBONES["pe_l"]
    dim = int(spec["dim"])

    class _FnEncoderAdapter:
        def __init__(self, fn: Callable[..., tuple[np.ndarray, np.ndarray, float]]) -> None:
            self._fn = fn

        def encode(self, *, all_images: Sequence[Any], texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray, float]:
            return self._fn(all_images=all_images, texts=texts, device=device, cache_root=cache_root)

        def close(self) -> None:
            return None

    if encoder_factory is not None:
        encoder_obj = encoder_factory(spec=spec, device=device, cache_root=cache_root)
    elif encode_fn is not None:
        encoder_obj = _FnEncoderAdapter(encode_fn)
    else:
        encoder_obj = ResidentOpenCLIPEncoder(spec=spec, device=device, cache_root=cache_root)

    step = max(1, int(shard_size))
    shards_videos = [videos[i : i + step] for i in range(0, len(videos), step)]
    if not shards_videos and text_items:
        shards_videos = [[]]

    # Save canonical text_vocab.json atomically before/alongside shards
    _atomic_write_text(out_dir / "text_vocab.json", json.dumps(text_items, indent=2) + "\n")

    shards_reused = 0
    shards_extracted = 0
    shard_summaries_by_idx: dict[int, dict[str, Any]] = {}
    shard_plans: list[dict[str, Any]] = []
    pending_indices: list[int] = []

    for s_idx, sub_vids in enumerate(shards_videos):
        shard_name = f"pel_s{s_idx:03d}.npz"
        shard_path = out_dir / shard_name
        receipt_path = out_dir / f"pel_s{s_idx:03d}_receipt.json"
        shard_texts = text_items if s_idx == 0 else []
        fp_payload = {
            "backbone": "pe_l",
            "spec": spec,
            "num_frames": int(num_frames),
            "video_ids": [v["feature_item_id"] for v in sub_vids],
            "text_ids": [t["text_id"] for t in shard_texts],
        }
        cfg_fp = hashlib.sha256(json.dumps(fp_payload, sort_keys=True).encode("utf-8")).hexdigest()

        reused = False
        if shard_path.is_file() and receipt_path.is_file():
            try:
                rc = json.loads(receipt_path.read_text(encoding="utf-8"))
                if (
                    rc.get("status") == "validated"
                    and rc.get("config_fingerprint") == cfg_fp
                    and rc.get("output_sha256") == sha256_file(shard_path)
                    and int(rc.get("negative_pts_steps", -1)) == 0
                ):
                    reused = True
                    shards_reused += 1
                    shard_summaries_by_idx[s_idx] = rc
            except Exception:
                reused = False

        shard_plans.append({
            "s_idx": s_idx,
            "sub_vids": sub_vids,
            "shard_name": shard_name,
            "shard_path": shard_path,
            "receipt_path": receipt_path,
            "shard_texts": shard_texts,
            "cfg_fp": cfg_fp,
            "reused": reused,
        })
        if not reused:
            pending_indices.append(s_idx)

    prefetch_pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=1) if (prefetch_next_shard and len(pending_indices) > 1) else None
    )
    next_future = None
    try:
        if prefetch_pool is not None and pending_indices:
            p0 = shard_plans[pending_indices[0]]
            next_future = prefetch_pool.submit(
                _decode_shard_videos,
                p0["sub_vids"],
                media_root=media_root,
                num_frames=num_frames,
                decode_workers=decode_workers,
                decoder=decoder,
            )

        for pos, s_idx in enumerate(pending_indices):
            plan = shard_plans[s_idx]
            sub_vids = plan["sub_vids"]
            shard_name = plan["shard_name"]
            shard_path = plan["shard_path"]
            receipt_path = plan["receipt_path"]
            shard_texts = plan["shard_texts"]
            cfg_fp = plan["cfg_fp"]

            t0 = perf_counter()
            if next_future is not None:
                dec = next_future.result()
                next_future = None
                if prefetch_pool is not None and (pos + 1) < len(pending_indices):
                    p_nxt = shard_plans[pending_indices[pos + 1]]
                    next_future = prefetch_pool.submit(
                        _decode_shard_videos,
                        p_nxt["sub_vids"],
                        media_root=media_root,
                        num_frames=num_frames,
                        decode_workers=decode_workers,
                        decoder=decoder,
                    )
            else:
                dec = _decode_shard_videos(
                    sub_vids,
                    media_root=media_root,
                    num_frames=num_frames,
                    decode_workers=decode_workers,
                    decoder=decoder,
                )

            is_cuda = device.startswith("cuda") and torch.cuda.is_available()
            if is_cuda:
                torch.cuda.set_device(0)
                torch.cuda.reset_peak_memory_stats()

            texts_list = [t["text"] for t in shard_texts]
            f_mat, t_mat, load_sec = encoder_obj.encode(
                all_images=dec["all_images"],
                texts=texts_list,
            )
            peak_alloc = round(torch.cuda.max_memory_allocated() / (2**20), 2) if is_cuda else 0.0
            peak_res = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0
            dec["all_images"].clear()

            npz_payload: dict[str, Any] = {
                "video_item_ids": np.asarray(dec["vid_ids"]),
                "video_frame_counts": np.asarray(dec["vid_counts"], dtype=np.int32),
                "video_durations_sec": np.asarray(dec["vid_durs"], dtype=np.float32),
                "video_frame_ordinals": dec["vid_ords_padded"],
                "video_frame_pts_sec": dec["vid_pts_padded"],
                "video_valid_frame_mask": dec["vid_mask_padded"],
                "text_ids": np.asarray([t["text_id"] for t in shard_texts]),
                "pe_l_frames": np.asarray(f_mat, dtype=np.float16).reshape(-1, dim),
                "pe_l_texts": (
                    np.asarray(t_mat, dtype=np.float32).reshape(-1, dim)
                    if shard_texts
                    else np.zeros((0, dim), dtype=np.float32)
                ),
            }
            _atomic_write_npz(shard_path, npz_payload, compress=compress_npz)
            rc_new = {
                "status": "validated",
                "shard": shard_name,
                "backbone": "pe_l",
                "model_id": spec["model_id"],
                "revision": spec["revision"],
                "config_fingerprint": cfg_fp,
                "output_sha256": sha256_file(shard_path),
                "num_videos": len(sub_vids),
                "total_decoded_frames": int(sum(dec["vid_counts"])),
                "unique_valid_frames": int(np.sum(dec["vid_mask_padded"])),
                "duplicate_pts_slots": int(dec["total_dup_slots"]),
                "negative_pts_steps": int(dec["total_neg_steps"]),
                "num_texts": len(shard_texts),
                "decode_errors": dec["decode_errors"],
                "load_sec": round(float(load_sec), 3),
                "elapsed_sec": round(perf_counter() - t0, 3),
                "peak_vram_allocated_mib": peak_alloc,
                "peak_vram_reserved_mib": peak_res,
            }
            _atomic_write_text(receipt_path, json.dumps(rc_new, indent=2) + "\n")
            shards_extracted += 1
            shard_summaries_by_idx[s_idx] = rc_new
            print(
                f"[extract-pel] {shard_name}: videos={len(sub_vids)} frames={rc_new['total_decoded_frames']} "
                f"dup_slots={dec['total_dup_slots']} peak_vram={peak_alloc:.1f}MiB elapsed={rc_new['elapsed_sec']:.1f}s",
                flush=True,
            )
    finally:
        if next_future is not None:
            next_future.cancel()
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=True, cancel_futures=True)
        encoder_obj.close()

    gallery_items_out: list[dict[str, str]] = []
    for plan in shard_plans:
        shard_path = plan["shard_path"]
        try:
            rel_shard = str(shard_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix())
        except ValueError:
            rel_shard = str(shard_path.as_posix())
        for v in plan["sub_vids"]:
            gallery_items_out.append({
                "video_id": v["video_id"],
                "feature_item_id": v["feature_item_id"],
                "npz_shard": rel_shard,
            })

    shard_summaries = [shard_summaries_by_idx[i] for i in range(len(shard_plans)) if i in shard_summaries_by_idx]

    extracted_manifest = {
        "backbone": "pe_l",
        "num_frames": int(num_frames),
        "queries": queries_raw,
        "gallery_items": gallery_items_out,
    }
    _atomic_write_text(out_dir / "extracted_manifest.json", json.dumps(extracted_manifest, indent=2) + "\n")
    return {
        "total_videos": len(videos),
        "total_texts": len(text_items),
        "shards_total": len(shards_videos),
        "shards_reused": shards_reused,
        "shards_extracted": shards_extracted,
        "out_dir": str(out_dir.as_posix()),
        "shards": shard_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Shard-resumable PE-Core-L-14-336 feature extractor (PTS * time_base).")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, default=REPO_ROOT / "data/datasets")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=100)
    parser.add_argument("--num-frames", type=int, default=48)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--decode-workers", type=int, default=6)
    parser.add_argument("--no-prefetch", action="store_true", help="Disable 1-shard-ahead CPU decode overlap.")
    parser.add_argument("--compress-npz", action="store_true", help="Use compressed npz instead of fast uncompressed npz.")
    args = parser.parse_args()

    summary = extract_vprg_pel_shards(
        manifest_path=args.manifest,
        media_root=args.media_root,
        out_dir=args.out_dir,
        shard_size=args.shard_size,
        num_frames=args.num_frames,
        device=args.device,
        decode_workers=args.decode_workers,
        prefetch_next_shard=not bool(args.no_prefetch),
        compress_npz=bool(args.compress_npz),
    )
    _atomic_write_text(args.out_dir / "extraction_summary.json", json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
