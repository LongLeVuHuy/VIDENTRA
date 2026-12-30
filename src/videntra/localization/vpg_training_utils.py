"""Shared VPG Transformer training/bucketing/evaluation utilities (lazy torch imports)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

BACKBONE_DIMS_3BB: dict[str, int] = {
    "pe_bigg": 1280,
    "pe_l": 1024,
    "sig400": 1152,
}


def build_vpg_query_records(
    manifest: Mapping[str, Any],
    store: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build lightweight CPU records referencing ``store`` arrays."""
    from videntra.localization.vpg_transformer import RELATION_TO_ID

    fdata = store["frame_data"]
    tmap = store["text_str_to_idx"]
    tvecs = store["text_vecs"]
    records: list[dict[str, Any]] = []

    for r in manifest["activitynet"]["records"]:
        if r.get("task_kind") != "captions" or r.get("annotation_source") == "val_2":
            continue
        vid = str(r["video_id"])
        fkey = f"full::{vid}"
        if fkey not in fdata:
            continue
        fd = fdata[fkey]
        ts = np.asarray(fd["pts_sec"], dtype=np.float32)
        if len(ts) < 8:
            continue
        evs = list(r["events"])
        if len(evs) < 2:
            continue
        etxts = [str(ev["text"]).strip() for ev in evs]
        if not all(t in tmap for t in etxts):
            continue
        t_idxs = [int(tmap[t]) for t in etxts]
        dur = max(1.0, float(r["duration_sec"]), float(fd.get("duration", 0.0)), float(ts[-1]))
        gt_spans = np.array(
            [
                [
                    np.clip(float(ev["start_sec"]) / dur, 0.0, 0.99),
                    np.clip(max(float(ev["start_sec"]) + 0.1, float(ev["end_sec"])) / dur, 0.01, 1.0),
                ]
                for ev in evs
            ],
            dtype=np.float32,
        )
        word_counts = np.array([max(1.0, float(len(t.split()))) for t in etxts], dtype=np.float32)
        word_shares = word_counts / max(1.0, float(word_counts.sum()))
        rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
        rel_ids = np.array([RELATION_TO_ID.get(rel, 1) for rel in rels], dtype=np.int64)

        records.append({
            "query_id": str(r["query_id"]),
            "video_id": vid,
            "duration_sec": dur,
            "pts_sec": ts,
            "frame_embs": {b: np.asarray(fd[b], dtype=np.float16) for b in BACKBONE_DIMS_3BB},
            "clause_embs": {b: np.asarray(tvecs[b][t_idxs], dtype=np.float16) for b in BACKBONE_DIMS_3BB},
            "gt_spans_norm": gt_spans,
            "gt_events": evs,
            "word_shares": word_shares,
            "rel_ids": rel_ids,
            "k_ev": len(evs),
        })
    return records


def pack_vpg_gpu_buckets(
    records: Sequence[dict[str, Any]],
    *,
    device: Any,
    store_on_cpu: bool = False,
) -> dict[int, dict[str, Any]]:
    """Pre-pack fixed-K buckets into GPU float16 or pageable CPU float16 tensors."""
    import torch

    by_k: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_k.setdefault(int(r["k_ev"]), []).append(r)

    target_dev = torch.device("cpu") if store_on_cpu else device

    def _to_store(t: torch.Tensor) -> torch.Tensor:
        return t.to(device=target_dev)

    packed: dict[int, dict[str, Any]] = {}
    for k_ev, items in by_k.items():
        m_min = min(len(it["pts_sec"]) for it in items)
        pts_t = _to_store(torch.from_numpy(np.stack([it["pts_sec"][:m_min] for it in items], axis=0)).to(dtype=torch.float32))
        dur_t = _to_store(torch.tensor([it["duration_sec"] for it in items], dtype=torch.float32))
        gt_t = _to_store(torch.from_numpy(np.stack([it["gt_spans_norm"] for it in items], axis=0)).to(dtype=torch.float32))
        ws_t = _to_store(torch.from_numpy(np.stack([it["word_shares"] for it in items], axis=0)).to(dtype=torch.float32))
        rel_t = _to_store(torch.from_numpy(np.stack([it["rel_ids"] for it in items], axis=0)).to(dtype=torch.long))
        frame_embs = {
            b: _to_store(torch.from_numpy(np.stack([it["frame_embs"][b][:m_min] for it in items], axis=0)).to(dtype=torch.float16))
            for b in BACKBONE_DIMS_3BB
        }
        clause_embs = {
            b: _to_store(torch.from_numpy(np.stack([it["clause_embs"][b] for it in items], axis=0)).to(dtype=torch.float16))
            for b in BACKBONE_DIMS_3BB
        }
        packed[k_ev] = {
            "count": len(items),
            "k_ev": k_ev,
            "m_v": m_min,
            "pts_sec": pts_t,
            "duration_sec": dur_t,
            "gt_spans": gt_t,
            "word_shares": ws_t,
            "rel_ids": rel_t,
            "frame_embs": frame_embs,
            "clause_embs": clause_embs,
            "items": items,
        }
    return packed


def slice_vpg_gpu_batch(
    bk: Mapping[str, Any],
    idx: Any,
    *,
    rng: np.random.Generator | None = None,
    augment: bool = False,
    multi_res_128: bool = False,
    target_device: Any | None = None,
) -> dict[str, Any]:
    """Slice a GPU or CPU bucket once on dim-0, then apply temporal subsampling + noise."""
    import torch
    import torch.nn.functional as F

    b_sz = int(idx.shape[0])
    m_v = int(bk["m_v"])
    k_ev = int(bk["k_ev"])
    store_dev = bk["pts_sec"].device
    device = target_device if target_device is not None else store_dev
    idx_s = idx.to(device=store_dev, dtype=torch.long)
    nb = bool(store_dev.type == "cpu" and device.type == "cuda")
    fe_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    pts_b = torch.index_select(bk["pts_sec"], 0, idx_s).to(device=device, non_blocking=nb)
    fe_b = {
        b: torch.index_select(bk["frame_embs"][b], 0, idx_s).to(device=device, dtype=fe_dtype, non_blocking=nb)
        for b in BACKBONE_DIMS_3BB
    }
    ce_b = {
        b: torch.index_select(bk["clause_embs"][b], 0, idx_s).to(device=device, dtype=fe_dtype, non_blocking=nb)
        for b in BACKBONE_DIMS_3BB
    }

    if augment and multi_res_128 and rng is not None and m_v >= 40 and rng.random() < 0.35:
        m_up = int(rng.choice([64, 96, 128] if k_ev <= 4 else [64, 96]))
        pos = torch.linspace(0.0, float(m_v - 1), m_up, device=device, dtype=torch.float32)
        i0 = pos.floor().long()
        i1 = torch.clamp(i0 + 1, max=m_v - 1)
        w_pts = (pos - i0.float()).view(1, m_up)
        pts_b = pts_b[:, i0] * (1.0 - w_pts) + pts_b[:, i1] * w_pts
        w_emb = w_pts.to(dtype=fe_dtype).unsqueeze(-1)
        fe_b = {
            b: F.normalize(v[:, i0] * (1.0 - w_emb) + v[:, i1] * w_emb, dim=-1)
            for b, v in fe_b.items()
        }
    elif augment and rng is not None and m_v >= 40 and rng.random() < 0.70:
        m_sub = int(rng.integers(max(36, int(m_v * 0.75)), m_v + 1))
        pick_np = np.sort(rng.choice(m_v, size=m_sub, replace=False))
        pick_d = torch.from_numpy(pick_np).to(device=device, dtype=torch.long)
        pts_b = torch.index_select(pts_b, 1, pick_d)
        fe_b = {b: torch.index_select(v, 1, pick_d) for b, v in fe_b.items()}

    if augment:
        for b in BACKBONE_DIMS_3BB:
            fe_b[b] = F.normalize(fe_b[b] + 0.025 * torch.randn_like(fe_b[b]), dim=-1)
            ce_b[b] = F.normalize(ce_b[b] + 0.025 * torch.randn_like(ce_b[b]), dim=-1)

    bb_drop_mask = None
    if augment and rng is not None and rng.random() < 0.15:
        mask_np = np.ones((b_sz, len(BACKBONE_DIMS_3BB)), dtype=np.float32)
        for i in range(b_sz):
            if rng.random() < 0.30:
                mask_np[i, int(rng.integers(0, len(BACKBONE_DIMS_3BB)))] = 0.0
        bb_drop_mask = torch.from_numpy(mask_np).to(device)

    return {
        "frame_embs": fe_b,
        "clause_embs": ce_b,
        "pts_sec": pts_b,
        "duration_sec": torch.index_select(bk["duration_sec"], 0, idx_s).to(device=device, non_blocking=nb),
        "gt_spans": torch.index_select(bk["gt_spans"], 0, idx_s).to(device=device, non_blocking=nb),
        "word_shares": torch.index_select(bk["word_shares"], 0, idx_s).to(device=device, non_blocking=nb),
        "rel_ids": torch.index_select(bk["rel_ids"], 0, idx_s).to(device=device, non_blocking=nb),
        "backbone_drop_mask": bb_drop_mask,
        "k_weight": float(np.sqrt(float(k_ev) / 3.0)),
    }
