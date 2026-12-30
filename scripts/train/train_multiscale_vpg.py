"""Train `H-CORE-3` (`ALGO-1` Step 1): Order-Debiased & Concurrence-Safe Dual-Margin VPG.

Safety & Reproducibility:
- Zero-leakage assertion checks `train_clean + train_clean_ext` has 0 overlap with
  `tune`, `valid_confirm`, `test`, and `fresh_test` before training begins.
- `faulthandler.enable()` + `ThermalAndReliabilityGuard` (`eco`/`balanced`) +
  periodic atomic mid-epoch checkpointing (`--ckpt-every-sec`, default 600s) + `[CKPT_SAVED]` marker.
- Never overwrites `vpg_sota_v4/rl` or `VPG v5` checkpoints.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import faulthandler
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.benchmarks.activitynet_stage1 import (
    DEFAULT_UPGRADE_SEED,
    split_train_clean_internal as _split_train_clean_internal,
)
from videntra.evaluation.chain_diagnostics import (
    evaluate_vpg_packed_buckets as _evaluate_packed_buckets,
)
from videntra.localization.vpg_training_utils import (
    BACKBONE_DIMS_3BB,
    build_vpg_query_records as _build_query_records,
    pack_vpg_gpu_buckets as _pack_gpu_buckets,
    slice_vpg_gpu_batch as _slice_gpu_batch,
)
from videntra.runtime.telemetry import free_cuda as _free_cuda
from videntra.storage.feature_store import load_split_feature_store as _load_split_feature_store
from videntra.localization.counterfactual_negatives import (
    _ACTOR_SWAP_MAP,
    _OBJECT_CATEGORIES,
    _OBJECT_SWAP_MAP,
    _STATE_SWAP_MAP,
    _apply_lexical_swap,
    assert_allowed_chnm_split,
    compute_chnm_margin_loss,
    compute_state_dir_reversal_loss,
    sample_disjoint_order_swap,
    sample_entity_or_state_swap,
    sample_partial_chain_swap,
    sample_video_reversal,
)

_OBJECT_SAME_CAT_OTHERS: dict[str, tuple[str, ...]] = {
    noun: tuple(x for x in cat if x != noun)
    for cat in _OBJECT_CATEGORIES
    for noun in cat
}

_NEW_HEAD_PREFIXES: tuple[str, ...] = (
    "conc_gate_proj.",
    "dummy_tokens",
    "dummy_gate_proj.",
    "trident_heads.",
    "prepost_delta.",
)


def _is_new_head_param(name: str) -> bool:
    return any(name.startswith(pref) for pref in _NEW_HEAD_PREFIXES)


def set_backbone_trainable(model: torch.nn.Module, trainable: bool) -> int:
    """Freeze or unfreeze all inherited VPG v5 backbone params, keeping new heads trainable."""
    n_toggled = 0
    for name, p in model.named_parameters():
        if _is_new_head_param(name):
            p.requires_grad = True
        else:
            p.requires_grad = bool(trainable)
            n_toggled += 1
    return n_toggled


def build_differential_lr_param_groups(
    model: torch.nn.Module,
    *,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float = 0.05,
) -> list[dict[str, Any]]:
    """Split model params into `[backbone_group, new_head_group]` with separate learning rates."""
    bb_params: list[torch.nn.Parameter] = []
    head_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if _is_new_head_param(name):
            head_params.append(p)
        else:
            bb_params.append(p)
    return [
        {"params": bb_params, "lr": float(lr_backbone), "weight_decay": float(weight_decay)},
        {"params": head_params, "lr": float(lr_head), "weight_decay": float(weight_decay)},
    ]


def build_chnm_donor_bank(
    tr_buckets: Mapping[int, Mapping[str, Any]],
    *,
    split_name: str = "train_clean",
) -> dict[str, Any]:
    """Build CPU float16 inverted-index counterfactual donor bank strictly from training splits."""
    assert_allowed_chnm_split(split_name)
    import re as _re

    actor_re = _re.compile(
        r"^\s*(?:(?:then|finally|next|afterwards|later),?\s+)?(?:(?:a|an|the)\s+)?("
        + "|".join(_re.escape(k) for k in sorted(_ACTOR_SWAP_MAP.keys(), key=len, reverse=True))
        + r")\b",
        flags=_re.IGNORECASE,
    )
    obj_re = _re.compile(
        r"\b(?:a|an|the|his|her|their|some|this|that)\s+("
        + "|".join(_re.escape(k) for k in sorted(_OBJECT_SWAP_MAP.keys(), key=len, reverse=True))
        + r")\b",
        flags=_re.IGNORECASE,
    )
    state_re = _re.compile(
        r"\b("
        + "|".join(_re.escape(k) for k in sorted(_STATE_SWAP_MAP.keys(), key=len, reverse=True))
        + r")\b",
        flags=_re.IGNORECASE,
    )

    texts: list[str] = []
    vids: list[str] = []
    seen_txt: set[str] = set()
    embs_acc: dict[str, list[np.ndarray]] = {}
    actor_idx: dict[str, list[int]] = {}
    obj_idx: dict[str, list[int]] = {}
    state_idx: dict[str, list[int]] = {}

    for bk in tr_buckets.values():
        items = bk.get("items") or []
        for it in items:
            vid = str(it.get("video_id") or "")
            gt_evs = it.get("gt_events") or []
            ce_d = it.get("clause_embs") or {}
            if not gt_evs or not ce_d:
                continue
            for ki, ev in enumerate(gt_evs):
                txt = str(ev.get("text") or "").strip()
                if not txt or txt in seen_txt:
                    continue
                if any(ki >= ce_d[b].shape[0] for b in ce_d):
                    continue
                seen_txt.add(txt)
                di = len(texts)
                texts.append(txt)
                vids.append(vid)
                for b, arr in ce_d.items():
                    v = np.asarray(arr[ki], dtype=np.float32)
                    nrm = max(1e-6, float(np.linalg.norm(v)))
                    embs_acc.setdefault(b, []).append((v / nrm).astype(np.float16))
                ma = actor_re.match(txt)
                if ma:
                    actor_idx.setdefault(ma.group(1).lower(), []).append(di)
                for mo in obj_re.finditer(txt):
                    if mo.start() > 0:
                        obj_idx.setdefault(mo.group(1).lower(), []).append(di)
                for ms in state_re.finditer(txt):
                    state_idx.setdefault(ms.group(1).lower(), []).append(di)

    bbs = sorted(embs_acc.keys())
    embs_t = {b: torch.from_numpy(np.stack(embs_acc[b], axis=0)) for b in bbs} if texts else {}
    return {
        "split_name": split_name,
        "size": len(texts),
        "backbones": bbs,
        "texts": texts,
        "video_ids": vids,
        "embs_cpu": embs_t,
        "actor_idx": actor_idx,
        "obj_idx": obj_idx,
        "state_idx": state_idx,
        "_actor_re": actor_re,
        "_obj_re": obj_re,
        "_state_re": state_re,
    }


def sample_from_chnm_donor_bank(
    bank: Mapping[str, Any],
    clause_embs: Mapping[str, torch.Tensor],
    word_shares: torch.Tensor,
    rel_ids: torch.Tensor,
    *,
    clause_texts: Sequence[Sequence[str]],
    swap_axis: str,
    query_video_ids: Sequence[str] | None = None,
    split_name: str = "train_clean",
    cos_low: float = 0.55,
    cos_high: float = 0.88,
    max_cand_check: int = 1024,
) -> dict[str, Any]:
    """Sample high-similarity genuine role/state-mismatched 3-BB donors from training bank."""
    assert_allowed_chnm_split(split_name)
    bbs = sorted(b for b in clause_embs.keys() if b in bank["embs_cpu"])
    first_v = clause_embs[bbs[0]]
    b_sz, k_ev, _ = first_v.shape
    device = first_v.device
    dtype = first_v.dtype

    out_ce = {b: v.clone() for b, v in clause_embs.items()}
    valid_mask = torch.zeros((b_sz,), dtype=torch.bool, device=device)
    donor_cos = torch.zeros((b_sz,), dtype=torch.float32, device=device)
    provenance = ["none"] * b_sz
    swap_clause_idx = [-1] * b_sz
    if int(bank["size"]) == 0 or not bbs:
        return {
            "clause_embs": out_ce, "word_shares": word_shares.clone(), "rel_ids": rel_ids.clone(),
            "valid_mask": valid_mask, "donor_cos": donor_cos, "provenance": provenance,
            "swap_clause_idx": swap_clause_idx,
        }

    embs_cpu = bank["embs_cpu"]
    vids_bank = bank["video_ids"]
    actor_idx, obj_idx, state_idx = bank["actor_idx"], bank["obj_idx"], bank["state_idx"]
    actor_re, obj_re, state_re = bank["_actor_re"], bank["_obj_re"], bank["_state_re"]

    # Move query clause embeddings to CPU float32 once for ultra-fast inverted-index dot products
    q_norm_cpu = {b: F.normalize(clause_embs[b].detach().float().cpu(), dim=-1) for b in bbs}

    for bi in range(b_sz):
        q_vid = str(query_video_ids[bi]) if query_video_ids is not None and bi < len(query_video_ids) else ""
        row_t = clause_texts[bi] if bi < len(clause_texts) else []
        best: tuple[int, int, float, str] | None = None

        for ki in range(min(k_ev, len(row_t))):
            txt = str(row_t[ki] or "").strip()
            if not txt:
                continue
            cand_ids: list[int] = []
            prov_tag = ""
            if swap_axis == "state_swap":
                ms = state_re.search(txt)
                if ms:
                    tgt = _STATE_SWAP_MAP.get(ms.group(1).lower(), "")
                    cand_ids = list(state_idx.get(tgt, ()))
                    prov_tag = "donor_bank_state_antonym"
            elif swap_axis == "actor_swap":
                ma = actor_re.match(txt)
                if ma:
                    tgt = _ACTOR_SWAP_MAP.get(ma.group(1).lower(), "")
                    cand_ids = list(actor_idx.get(tgt, ()))
                    prov_tag = "donor_bank_actor_swap"
            elif swap_axis == "object_swap":
                for mo in obj_re.finditer(txt):
                    if mo.start() == 0:
                        continue
                    src_obj = mo.group(1).lower()
                    others = _OBJECT_SAME_CAT_OTHERS.get(src_obj, ())
                    found: list[int] = []
                    for alt in others:
                        found.extend(obj_idx.get(alt, ()))
                    if found:
                        cand_ids = found
                        prov_tag = "donor_bank_object_swap"
                        break

            if not cand_ids:
                continue
            if len(cand_ids) > max_cand_check:
                step = max(1, len(cand_ids) // max_cand_check)
                cand_ids = cand_ids[::step][:max_cand_check]
            if q_vid:
                cand_ids = [ci for ci in cand_ids if vids_bank[ci] != q_vid]
            if not cand_ids:
                continue

            c_idx_t = torch.tensor(cand_ids, dtype=torch.long)
            sims = torch.zeros((len(cand_ids),), dtype=torch.float32)
            for b in bbs:
                d_mat = embs_cpu[b].index_select(0, c_idx_t).float()
                sims = sims + (d_mat @ q_norm_cpu[b][bi, ki])
            sims = sims / float(len(bbs))
            in_band = torch.nonzero((sims >= float(cos_low)) & (sims <= float(cos_high)), as_tuple=False).flatten()
            if in_band.numel() > 0:
                loc_best = int(in_band[torch.argmax(sims[in_band])].item())
                sc = float(sims[loc_best].item())
                if best is None or sc > best[2]:
                    best = (ki, cand_ids[loc_best], sc, prov_tag)

        if best is None:
            continue
        ki_b, di_b, sc_b, pv_b = best
        for b in bbs:
            out_ce[b][bi, ki_b] = embs_cpu[b][di_b].to(device=device, dtype=dtype)
        valid_mask[bi] = True
        donor_cos_out = donor_cos
        donor_cos_out[bi] = sc_b
        provenance[bi] = pv_b
        swap_clause_idx[bi] = int(ki_b)

    return {
        "clause_embs": out_ce,
        "word_shares": word_shares.clone(),
        "rel_ids": rel_ids.clone(),
        "valid_mask": valid_mask,
        "donor_cos": donor_cos,
        "provenance": provenance,
        "swap_clause_idx": swap_clause_idx,
    }
from videntra.localization.multiscale_vpg import (
    MSTridentVPGTransformer,
    OrderDebiasedVPGTransformer,
    RelAwareCHNMVPGTransformer,
    _model_type_name,
    compute_concurrence_preserve_loss,
    compute_trident_pyramid_loss,
    load_multiscale_vpg_checkpoint,
    save_multiscale_vpg_checkpoint,
    warm_start_from_vpg_v5,
)
from videntra.localization.vpg_transformer import (
    compute_1d_giou_loss,
    compute_asymmetric_duration_loss,
    compute_attention_alignment_loss,
    compute_boundary_focal_distribution_loss,
    compute_center_regression_loss,
    compute_order_margin_loss,
    compute_short_event_boundary_iou_loss,
    compute_strict_disjoint_order_loss,
    compute_worst_clause_chain_loss,
)
from videntra.runtime.checkpointing import (
    atomic_torch_save,
    atomic_write_text,
    capture_rng_state,
    restore_rng_state,
)
from videntra.runtime.hardware_profiles import (
    ThermalAndReliabilityGuard,
    apply_runtime_profile,
    resolve_runtime_profile,
)


def assert_disjoint_splits(
    train_video_ids: set[str],
    eval_splits_to_vids: Mapping[str, set[str]],
) -> None:
    """Hard-fail if any training video overlaps with any evaluation or sealed split."""
    for split_name, eval_vids in eval_splits_to_vids.items():
        overlap = train_video_ids & eval_vids
        if overlap:
            sample = sorted(overlap)[:5]
            raise RuntimeError(
                f"Zero-leakage violation: train overlaps with split={split_name!r} "
                f"({len(overlap)} vids, sample={sample})"
            )


def _extract_manifest_video_ids(manifest_path: Path) -> set[str]:
    if not manifest_path.is_file():
        return set()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    vids: set[str] = set()
    for section in ("activitynet", "videocomp"):
        sec = data.get(section)
        if isinstance(sec, Mapping):
            for rec in sec.get("records") or ():
                if isinstance(rec, Mapping) and rec.get("video_id"):
                    vids.add(str(rec["video_id"]))
    for rec in data.get("records") or ():
        if isinstance(rec, Mapping) and rec.get("video_id"):
            vids.add(str(rec["video_id"]))
    return vids


def _save_latest_state(
    ckpt_path: Path,
    *,
    model: OrderDebiasedVPGTransformer,
    opt: torch.optim.Optimizer,
    sched: Any,
    seed: int,
    epoch: int,
    next_batch_idx: int,
    total_batches: int,
    batch_order_list: list[tuple[int, list[int]]],
    best_score: float,
    best_report: Mapping[str, Any],
    epoch_completed: bool,
    run_status: str,
    global_step: int,
    args_dict: Mapping[str, Any],
) -> None:
    payload = {
        "model_type": _model_type_name(model),
        "backbone_dims": dict(model.backbone_dims),
        "d_model": int(model.d_model),
        "d_grid": int(model.d_grid),
        "n_heads": int(model.n_heads),
        "n_enc_layers": int(model.n_enc_layers),
        "n_dec_layers": int(model.n_dec_layers),
        "dropout": float(model.dropout_p),
        "min_span_dur": float(model.min_span_dur),
        "adapter_bottleneck": int(model.adapter_bottleneck),
        "peak_window_radius": int(model.peak_window_radius),
        "use_relation_prior": bool(model.use_relation_prior),
        "use_motion_tokens": bool(model.use_motion_tokens),
        "order_debias": bool(model.order_debias),
        "concurrence_gate": bool(model.concurrence_gate),
        "seed": int(seed),
        "epoch": int(epoch),
        "next_batch_idx": int(next_batch_idx),
        "total_batches": int(total_batches),
        "batch_order": batch_order_list if not epoch_completed else [],
        "epoch_completed": bool(epoch_completed),
        "run_status": str(run_status),
        "global_step": int(global_step),
        "best_score": float(best_score),
        "best_report": dict(best_report),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "opt_state_dict": opt.state_dict(),
        "sched_state_dict": sched.state_dict(),
        "rng_state": capture_rng_state(),
        "args": dict(args_dict),
    }
    atomic_torch_save(payload, ckpt_path)
    tag = "mid_epoch" if not epoch_completed else "epoch"
    print(
        f"[CKPT_SAVED] type={tag} ep={epoch:02d} next_batch={next_batch_idx}/{total_batches} "
        f"global_step={global_step} status={run_status} path={ckpt_path.name}",
        flush=True,
    )


def train_single_seed_with_ckpt(
    *,
    seed: int,
    tr_buckets: Mapping[int, Mapping[str, Any]],
    va_buckets: Mapping[int, Mapping[str, Any]],
    out_dir: Path,
    backbone_dims: Mapping[str, int] = BACKBONE_DIMS_3BB,
    epochs: int = 12,
    batch_size: int = 32,
    bk_cap: int = 192,
    neg_every: int = 2,
    d_model: int = 192,
    d_grid: int = 128,
    n_heads: int = 8,
    n_enc_layers: int = 2,
    n_dec_layers: int = 3,
    dropout: float = 0.22,
    weight_decay: float = 0.05,
    min_span_dur: float = 0.015,
    peak_window_radius: int = 0,
    use_relation_prior: bool = True,
    use_motion_tokens: bool = True,
    order_debias: bool = True,
    concurrence_gate: bool = True,
    concurrence_gate_mode: str = "learned",
    arch: str = "order_debiased",
    trident_loss_weight: float = 1.0,
    chnm_loss_weight: float = 0.0,
    state_dir_loss_weight: float = 0.0,
    state_mode: str = "query_conditioned",
    chnm_split_name: str = "train_clean",
    init_weights_from: Path | None = None,
    head_warmup_epochs: int = 0,
    lr_head_warmup: float = 3e-4,
    lr_backbone: float = 0.0,
    lr_head: float = 0.0,
    donor_bank: Mapping[str, Any] | None = None,
    lr: float = 5e-4,
    sharp_targets: bool = True,
    strict_order_weight: float = 0.8,
    conc_preserve_weight: float = 0.5,
    boundary_focal_weight: float = 0.5,
    dur_loss_weight: float = 0.0,
    center_loss_weight: float = 0.0,
    short_iou_weight: float = 0.0,
    k4_chain_boost: float = 1.35,
    ckpt_every_sec: float = 600.0,
    log_every: int = 100,
    runtime_profile: str = "eco",
    resume_ckpt: Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train one seed of `OrderDebiasedVPGTransformer` with periodic atomic mid-epoch checkpointing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    profile = resolve_runtime_profile(runtime_profile)
    guard = ThermalAndReliabilityGuard(profile)

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    if arch == "rel_aware_chnm":
        model_cls: type[OrderDebiasedVPGTransformer] = RelAwareCHNMVPGTransformer
    elif arch == "ms_trident":
        model_cls = MSTridentVPGTransformer
    else:
        model_cls = OrderDebiasedVPGTransformer
    model_kw: dict[str, Any] = dict(
        backbone_dims=backbone_dims,
        d_model=d_model,
        d_grid=d_grid,
        n_heads=n_heads,
        n_enc_layers=n_enc_layers,
        n_dec_layers=n_dec_layers,
        dropout=dropout,
        min_span_dur=min_span_dur,
        peak_window_radius=peak_window_radius,
        use_relation_prior=use_relation_prior,
        use_motion_tokens=use_motion_tokens,
        order_debias=order_debias,
        concurrence_gate=concurrence_gate,
        concurrence_gate_mode=concurrence_gate_mode,
    )
    if arch == "rel_aware_chnm":
        model_kw["state_mode"] = state_mode
    model = model_cls(**model_kw).to(dev)
    warm_start_info: dict[str, Any] | None = None
    if init_weights_from is not None and resume_ckpt is None:
        if not isinstance(model, RelAwareCHNMVPGTransformer):
            raise ValueError("--init-weights-from is supported only for arch='rel_aware_chnm'")
        warm_start_info = warm_start_from_vpg_v5(model, init_weights_from)
        print(
            f"[H-CORE-5] Warm-started from {init_weights_from} "
            f"(loaded={warm_start_info['loaded_count']}, missing={len(warm_start_info['missing_keys'])}, "
            f"unexpected={len(warm_start_info['unexpected_keys'])})",
            flush=True,
        )
    use_two_stage = int(head_warmup_epochs) > 0 and float(lr_backbone) > 0.0 and float(lr_head) > 0.0
    if use_two_stage:
        set_backbone_trainable(model, False)
        opt = torch.optim.AdamW(
            build_differential_lr_param_groups(model, lr_backbone=0.0, lr_head=lr_head_warmup, weight_decay=weight_decay)
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(head_warmup_epochs)), eta_min=lr_head_warmup)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    start_ep = 0
    resume_batch_idx = 0
    resume_batch_order: list[tuple[int, list[int]]] | None = None
    best_score = -1e9
    best_report: dict[str, Any] = {}
    stage2_best_score = -1e9
    stage2_best_report: dict[str, Any] = {}
    stage2_entered = False
    global_step = 0
    mid_epoch_ckpts_saved = 0
    chnm_stats: dict[str, int] = {}
    chnm_prov_stats: dict[str, int] = {}
    state_dir_stats: dict[str, int] = {"steps": 0, "rev_events": 0, "swap_pairs": 0}
    best_ckpt_path = out_dir / f"vpg_transformer_s{seed}.pt"
    best_stage2_ckpt_path = out_dir / f"best_stage2_s{seed}.pt"
    latest_ckpt_path = out_dir / f"latest_s{seed}.pt"
    args_dict = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "bk_cap": bk_cap,
        "lr": lr,
        "arch": arch,
        "order_debias": order_debias,
        "concurrence_gate": concurrence_gate,
        "concurrence_gate_mode": concurrence_gate_mode,
        "strict_order_weight": strict_order_weight,
        "conc_preserve_weight": conc_preserve_weight,
        "trident_loss_weight": trident_loss_weight,
        "chnm_loss_weight": chnm_loss_weight,
        "state_dir_loss_weight": state_dir_loss_weight,
        "state_mode": state_mode,
        "boundary_focal_weight": boundary_focal_weight,
        "k4_chain_boost": k4_chain_boost,
        "init_weights_from": str(init_weights_from) if init_weights_from is not None else None,
    }

    if resume_ckpt is not None and resume_ckpt.is_file():
        ck = torch.load(resume_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        opt.load_state_dict(ck["opt_state_dict"])
        sched.load_state_dict(ck["sched_state_dict"])
        best_score = float(ck.get("best_score", -1e9))
        best_report = dict(ck.get("best_report") or {})
        global_step = int(ck.get("global_step", 0))
        if ck.get("epoch_completed", True):
            start_ep = int(ck["epoch"])
            resume_batch_idx = 0
        else:
            start_ep = int(ck["epoch"]) - 1
            resume_batch_idx = int(ck.get("next_batch_idx", 0))
            resume_batch_order = [(int(k), list(idxs)) for k, idxs in ck.get("batch_order", [])]
        restore_rng_state(ck.get("rng_state"))
        print(
            f"[H-CORE-3] Resumed from {resume_ckpt} at ep={start_ep+1}/{epochs} "
            f"batch={resume_batch_idx} global_step={global_step} best_score={best_score:.4f}",
            flush=True,
        )

    for ep in range(start_ep, epochs):
        if use_two_stage and ep >= int(head_warmup_epochs) and not stage2_entered:
            set_backbone_trainable(model, True)
            opt = torch.optim.AdamW(
                build_differential_lr_param_groups(
                    model, lr_backbone=lr_backbone, lr_head=lr_head, weight_decay=weight_decay
                )
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, epochs - int(head_warmup_epochs)), eta_min=1e-6
            )
            stage2_entered = True
            print(
                f"[H-CORE-5b] Stage 2 unfrozen at ep={ep+1}/{epochs} "
                f"(lr_backbone={lr_backbone:.2e}, lr_head={lr_head:.2e})",
                flush=True,
            )
        t_ep = time.perf_counter()
        model.train()
        if resume_batch_order is not None and ep == start_ep:
            epoch_batches = resume_batch_order
            b_start = resume_batch_idx
            resume_batch_order = None
        else:
            raw_batches: list[tuple[int, list[int]]] = []
            for k_ev, bk in tr_buckets.items():
                eff_bs = max(8, min(batch_size, int(bk_cap) // max(1, k_ev)))
                perm = rng.permutation(int(bk["count"]))
                for st in range(0, len(perm), eff_bs):
                    raw_batches.append((int(k_ev), perm[st : st + eff_bs].tolist()))
            b_ord = rng.permutation(len(raw_batches))
            epoch_batches = [raw_batches[int(i)] for i in b_ord]
            b_start = 0

        total_batches = len(epoch_batches)
        ep_loss = 0.0
        n_run = 0
        last_ckpt_t = time.perf_counter()
        first_bb = next(iter(backbone_dims.keys()))
        stopped_early = False

        for b_i in range(b_start, total_batches):
            k_ev, idx_list = epoch_batches[b_i]
            idx = torch.tensor(idx_list, dtype=torch.long)
            batch = _slice_gpu_batch(
                tr_buckets[k_ev],
                idx,
                rng=rng,
                augment=True,
                multi_res_128=False,
                target_device=dev,
            )
            # Filter backbone dicts cleanly when synthetic tests use different dims
            fe_in = {b: v for b, v in batch["frame_embs"].items() if b in backbone_dims}
            ce_in = {b: v for b, v in batch["clause_embs"].items() if b in backbone_dims}

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    frame_embs=fe_in,
                    clause_embs=ce_in,
                    pts_sec=batch["pts_sec"],
                    duration_sec=batch["duration_sec"],
                    word_shares=batch["word_shares"],
                    rel_ids=batch["rel_ids"],
                    backbone_drop_mask=batch["backbone_drop_mask"],
                )
                is_chnm = isinstance(model, RelAwareCHNMVPGTransformer)
                pred = out["pred_spans"].float() if is_chnm else out.get("base_pred_spans", out["pred_spans"]).float()
                gt = batch["gt_spans"].float()
                tau_f = out["tau"].float()

                gt_durs = torch.clamp(gt[..., 1] - gt[..., 0], min=1e-4)
                ev_w = torch.where(gt_durs < 0.12, 1.5, 1.0)
                ev_w = ev_w / torch.clamp(ev_w.mean(), min=1e-4)
                l_l1 = (F.smooth_l1_loss(pred, gt, beta=0.02, reduction="none").mean(dim=-1) * ev_w).mean()
                ps_p, pe_p = pred[..., 0], pred[..., 1]
                gs_p, ge_p = gt[..., 0], gt[..., 1]
                inter_p = torch.clamp(torch.minimum(pe_p, ge_p) - torch.maximum(ps_p, gs_p), min=0.0)
                union_p = torch.clamp((pe_p - ps_p) + (ge_p - gs_p) - inter_p, min=1e-6)
                enc_p = torch.clamp(torch.maximum(pe_p, ge_p) - torch.minimum(ps_p, gs_p), min=1e-6)
                giou_p = (inter_p / union_p) - (enc_p - union_p) / enc_p
                l_giou = ((1.0 - giou_p) * ev_w).mean()

                l_chain = compute_worst_clause_chain_loss(pred, gt, tau=6.0)
                l_ord = compute_order_margin_loss(pred, gt, margin=0.0)
                l_att = compute_attention_alignment_loss(
                    [a.float() for a in out["attn_maps"]],
                    out.get("p_start_global", out["p_start"]).float(),
                    out.get("p_end_global", out["p_end"]).float(),
                    tau_f,
                    gt,
                    inside_logits=out["inside_logits"].float(),
                    sharp_targets=bool(sharp_targets),
                )
                loss = 1.2 * l_l1 + 2.0 * l_giou + 1.5 * l_chain + 0.8 * l_ord + 0.5 * l_att
                if float(dur_loss_weight) > 0.0:
                    loss = loss + float(dur_loss_weight) * compute_asymmetric_duration_loss(pred, gt)
                if float(center_loss_weight) > 0.0:
                    loss = loss + float(center_loss_weight) * compute_center_regression_loss(pred, gt)
                if float(short_iou_weight) > 0.0:
                    loss = loss + float(short_iou_weight) * compute_short_event_boundary_iou_loss(pred, gt)
                if float(strict_order_weight) > 0.0:
                    loss = loss + float(strict_order_weight) * compute_strict_disjoint_order_loss(
                        pred, gt, rel_ids=batch["rel_ids"]
                    )
                if float(conc_preserve_weight) > 0.0:
                    loss = loss + float(conc_preserve_weight) * compute_concurrence_preserve_loss(pred, gt)
                if float(boundary_focal_weight) > 0.0:
                    loss = loss + float(boundary_focal_weight) * compute_boundary_focal_distribution_loss(
                        out.get("p_start_global", out["p_start"]).float(),
                        out.get("p_end_global", out["p_end"]).float(),
                        gt,
                        tau_f,
                    )
                if "trident_outputs" in out and float(trident_loss_weight) > 0.0:
                    loss = loss + float(trident_loss_weight) * compute_trident_pyramid_loss(
                        out["trident_outputs"],
                        gt,
                        ref_grid_m=float(getattr(model, "trident_ref_m", 48.0)),
                    )
                    if (not is_chnm) and float(conc_preserve_weight) > 0.0:
                        loss = loss + 0.35 * compute_concurrence_preserve_loss(out["pred_spans"].float(), gt)

                for aux_sp in out["layer_spans"][:-1]:
                    a_f = aux_sp.float()
                    a_giou, _ = compute_1d_giou_loss(a_f, gt)
                    a_l1 = F.smooth_l1_loss(a_f, gt, beta=0.02)
                    loss = loss + 0.25 * (a_l1 + 1.5 * a_giou)

                pos_ml = out["video_match_logit"].float()
                use_chnm_loss = is_chnm and float(chnm_loss_weight) > 0.0
                q_dir_sw_step: torch.Tensor | None = None
                sw_mask_bk_step: torch.Tensor | None = None
                if use_chnm_loss:
                    # Rotate all 6 relation-aware counterfactuals (1 per step => full 4-axis coverage every 6 steps!)
                    neg_batches: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                    slot = b_i % 6
                    bk_items = tr_buckets[k_ev].get("items") or []
                    b_texts: list[list[str]] | None = None
                    if slot in (1, 3, 5) and bk_items:
                        b_texts = [
                            [str(ev.get("text", "")).strip() for ev in bk_items[ii].get("gt_events", [])]
                            for ii in idx_list
                        ]
                    if slot == 0:
                        o_ce, o_ws, o_rel, o_m = sample_disjoint_order_swap(
                            ce_in, batch["word_shares"], batch["rel_ids"], gt, split_name=chnm_split_name
                        )
                        if bool(o_m.any()):
                            o_out = model(
                                frame_embs=fe_in, clause_embs=o_ce, pts_sec=batch["pts_sec"],
                                duration_sec=batch["duration_sec"], word_shares=o_ws, rel_ids=o_rel,
                            )
                            neg_batches["order_swap"] = (o_out["video_match_logit"], o_m)
                            chnm_stats["order_swap"] = chnm_stats.get("order_swap", 0) + int(o_m.sum().item())
                    elif slot == 2:
                        r_fe, r_pts, r_m = sample_video_reversal(
                            fe_in, batch["pts_sec"], batch["duration_sec"], gt, ce_in, split_name=chnm_split_name
                        )
                        if bool(r_m.any()):
                            r_out = model(
                                frame_embs=r_fe, clause_embs=ce_in, pts_sec=r_pts,
                                duration_sec=batch["duration_sec"], word_shares=batch["word_shares"], rel_ids=batch["rel_ids"],
                            )
                            neg_batches["reversal"] = (r_out["video_match_logit"], r_m)
                            chnm_stats["reversal"] = chnm_stats.get("reversal", 0) + int(r_m.sum().item())
                    elif slot == 4 and int(gt.shape[0]) >= 2:
                        p_ce, p_ws, p_rel, p_m = sample_partial_chain_swap(
                            ce_in, batch["word_shares"], batch["rel_ids"], split_name=chnm_split_name
                        )
                        if bool(p_m.any()):
                            p_out = model(
                                frame_embs=fe_in, clause_embs=p_ce, pts_sec=batch["pts_sec"],
                                duration_sec=batch["duration_sec"], word_shares=p_ws, rel_ids=p_rel,
                            )
                            neg_batches["partial_swap"] = (p_out["video_match_logit"], p_m)
                            chnm_stats["partial_swap"] = chnm_stats.get("partial_swap", 0) + int(p_m.sum().item())
                    elif slot in (1, 3, 5) and int(gt.shape[0]) >= 2:
                        sw_axis = {1: "state_swap", 3: "actor_swap", 5: "object_swap"}[slot]
                        sw_cidxs: list[int] | None = None
                        if donor_bank is not None and b_texts is not None:
                            q_vids = [str(bk_items[ii].get("video_id", "")) for ii in idx_list] if bk_items else None
                            b_res = sample_from_chnm_donor_bank(
                                donor_bank, ce_in, batch["word_shares"], batch["rel_ids"],
                                clause_texts=b_texts, swap_axis=sw_axis, query_video_ids=q_vids,
                                split_name=chnm_split_name,
                            )
                            vm_es, ce_es, ws_es, rel_es, prov_es = (
                                b_res["valid_mask"], b_res["clause_embs"], b_res["word_shares"], b_res["rel_ids"], b_res["provenance"]
                            )
                            sw_cidxs = list(b_res.get("swap_clause_idx") or [])
                        else:
                            es_res = sample_entity_or_state_swap(
                                ce_in, batch["word_shares"], batch["rel_ids"],
                                split_name=chnm_split_name, swap_type=sw_axis, clause_texts=b_texts,
                            )
                            vm_es, ce_es, ws_es, rel_es, prov_es = (
                                es_res.valid_mask, es_res.clause_embs, es_res.word_shares, es_res.rel_ids, es_res.provenance
                            )
                            sw_cidxs = list(es_res.swap_indices)
                        if bool(vm_es.any()):
                            es_out = model(
                                frame_embs=fe_in, clause_embs=ce_es, pts_sec=batch["pts_sec"],
                                duration_sec=batch["duration_sec"], word_shares=ws_es, rel_ids=rel_es,
                            )
                            neg_batches[sw_axis] = (es_out["video_match_logit"], vm_es)
                            n_valid = int(vm_es.sum().item())
                            chnm_stats[sw_axis] = chnm_stats.get(sw_axis, 0) + n_valid
                            for vi, pv in zip(vm_es.tolist(), prov_es):
                                if vi:
                                    chnm_prov_stats[pv] = chnm_prov_stats.get(pv, 0) + 1
                            if sw_axis == "state_swap" and "q_state_dir" in es_out and sw_cidxs is not None:
                                q_dir_sw_step = es_out["q_state_dir"]
                                sm_bk = torch.zeros_like(out["prepost_valid_mask"], dtype=torch.bool)
                                for bi_s, (vi_s, ki_s) in enumerate(zip(vm_es.tolist(), sw_cidxs)):
                                    if vi_s and 0 <= int(ki_s) < sm_bk.shape[1]:
                                        sm_bk[bi_s, int(ki_s)] = True
                                sw_mask_bk_step = sm_bk
                    loss = loss + float(chnm_loss_weight) * compute_chnm_margin_loss(pos_ml, neg_batches)
                else:
                    loss = loss + 0.30 * F.binary_cross_entropy_with_logits(pos_ml, torch.ones_like(pos_ml))

                if (
                    is_chnm
                    and float(state_dir_loss_weight) > 0.0
                    and "q_state_dir" in out
                    and bool(out["prepost_valid_mask"].any())
                ):
                    l_sd = compute_state_dir_reversal_loss(
                        out["q_state_dir"],
                        out["prepost_delta_v"],
                        out["prepost_valid_mask"],
                        q_dir_swap=q_dir_sw_step,
                        swap_valid_mask=sw_mask_bk_step,
                    )
                    loss = loss + float(state_dir_loss_weight) * l_sd
                    state_dir_stats["steps"] += 1
                    state_dir_stats["rev_events"] += int(out["prepost_valid_mask"].sum().item())
                    if sw_mask_bk_step is not None:
                        state_dir_stats["swap_pairs"] += int((sw_mask_bk_step & out["prepost_valid_mask"].bool()).sum().item())

                b_sz = int(gt.shape[0])
                neg_mod = max(2, int(neg_every))
                if (b_i % neg_mod == 0) and b_sz >= 2 and first_bb in ce_in:
                    with torch.no_grad():
                        q_mean = F.normalize(ce_in[first_bb].mean(dim=1), dim=-1)
                        v_mean = F.normalize(fe_in[first_bb].mean(dim=1), dim=-1)
                        g_sim = q_mean @ v_mean.T
                        g_sim.fill_diagonal_(-1e4)
                        hard_idx = g_sim.argmax(dim=-1)
                    neg_fe = {b: v[hard_idx] for b, v in fe_in.items()}
                    out_neg = model(
                        frame_embs=neg_fe,
                        clause_embs=ce_in,
                        pts_sec=batch["pts_sec"][hard_idx],
                        duration_sec=batch["duration_sec"][hard_idx],
                        word_shares=batch["word_shares"],
                        rel_ids=batch["rel_ids"],
                    )
                    loss = loss + 0.30 * F.binary_cross_entropy_with_logits(
                        out_neg["video_match_logit"].float(), torch.zeros_like(pos_ml)
                    )

                if k_ev >= 4 and float(k4_chain_boost) != 1.0:
                    loss = loss * float(k4_chain_boost)
                loss = loss * batch["k_weight"]

            loss_val = float(loss.detach().item())
            if not np.isfinite(loss_val):
                print(f"[ThermalGuard] Non-finite loss {loss_val} at ep={ep+1} step={b_i+1}; saving & stopping.", flush=True)
                _save_latest_state(
                    latest_ckpt_path,
                    model=model, opt=opt, sched=sched, seed=seed,
                    epoch=ep + 1, next_batch_idx=b_i, total_batches=total_batches,
                    batch_order_list=epoch_batches, best_score=best_score, best_report=best_report,
                    epoch_completed=False, run_status="stopped_mid_epoch", global_step=global_step,
                    args_dict=args_dict,
                )
                stopped_early = True
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            global_step += 1
            ep_loss += loss_val
            n_run += 1

            act = guard.check_step(step=global_step, loss_value=loss_val)
            if act.status == "paced_thermal":
                t_c = act.gpu_metrics.get("temp_c") if act.gpu_metrics else None
                print(f"[ThermalGuard] paced_thermal temp={t_c}C cooldown={act.cooldown_sec:.1f}s step={global_step}", flush=True)
            elif act.status in ("abort_nan", "stop_thermal", "stop_stall"):
                print(f"[ThermalGuard] Safe stop ({act.status}): {act.warnings}", flush=True)
                _save_latest_state(
                    latest_ckpt_path,
                    model=model, opt=opt, sched=sched, seed=seed,
                    epoch=ep + 1, next_batch_idx=b_i + 1, total_batches=total_batches,
                    batch_order_list=epoch_batches, best_score=best_score, best_report=best_report,
                    epoch_completed=False, run_status="stopped_mid_epoch", global_step=global_step,
                    args_dict=args_dict,
                )
                stopped_early = True
                break

            if (b_i + 1) % max(1, log_every) == 0 or (b_i + 1) == total_batches:
                elapsed = time.perf_counter() - t_ep
                print(
                    f"  [ep {ep+1:02d} step {b_i+1}/{total_batches}] total={ep_loss/max(1, n_run):.4f} "
                    f"sec/step={elapsed/max(1, n_run):.3f}s",
                    flush=True,
                )

            if ckpt_every_sec > 0.0 and (b_i + 1) < total_batches and (time.perf_counter() - last_ckpt_t) >= ckpt_every_sec:
                _save_latest_state(
                    latest_ckpt_path,
                    model=model, opt=opt, sched=sched, seed=seed,
                    epoch=ep + 1, next_batch_idx=b_i + 1, total_batches=total_batches,
                    batch_order_list=epoch_batches, best_score=best_score, best_report=best_report,
                    epoch_completed=False, run_status="in_progress", global_step=global_step,
                    args_dict=args_dict,
                )
                mid_epoch_ckpts_saved += 1
                last_ckpt_t = time.perf_counter()

        if stopped_early:
            break

        sched.step()
        val_m = _evaluate_packed_buckets(model, va_buckets, device=dev)
        sel = val_m["val_chain_hit_at_1"] + 0.30 * val_m["val_per_event_tiou_05"] + 0.25 * val_m["val_k4_hit_at_1"]
        print(
            f"[ep {ep+1:02d}/{epochs}] seed={seed} loss={ep_loss/max(1, n_run):.4f} "
            f"val_chain={val_m['val_chain_hit_at_1']:.4f} val_ev={val_m['val_per_event_tiou_05']:.4f} "
            f"k3={val_m['val_k3_hit_at_1']:.4f} k4={val_m['val_k4_hit_at_1']:.4f} "
            f"dur_r={val_m['val_dur_ratio_median']:.3f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if sel > best_score:
            best_score = sel
            best_report = {"seed": seed, "best_epoch": ep + 1, **val_m}
            save_multiscale_vpg_checkpoint(model, best_ckpt_path, extra_meta=best_report)
        if use_two_stage and ep >= int(head_warmup_epochs) and sel > stage2_best_score:
            stage2_best_score = sel
            stage2_best_report = {"seed": seed, "best_stage2_epoch": ep + 1, **val_m}
            save_multiscale_vpg_checkpoint(model, best_stage2_ckpt_path, extra_meta=stage2_best_report)
        _save_latest_state(
            latest_ckpt_path,
            model=model, opt=opt, sched=sched, seed=seed,
            epoch=ep + 1, next_batch_idx=0, total_batches=total_batches,
            batch_order_list=[], best_score=best_score, best_report=best_report,
            epoch_completed=True, run_status="completed" if (ep + 1) == epochs else "in_progress",
            global_step=global_step, args_dict=args_dict,
        )

    peak_vram_alloc = round(torch.cuda.max_memory_allocated(0) / (2**20), 2) if dev.type == "cuda" else 0.0
    peak_vram_resv = round(torch.cuda.max_memory_reserved(0) / (2**20), 2) if dev.type == "cuda" else 0.0
    prepost_telemetry: dict[str, Any] = {}
    if isinstance(model, RelAwareCHNMVPGTransformer):
        if model.state_mode == "query_conditioned":
            prepost_telemetry = {
                "state_mode": "query_conditioned",
                "d_state": int(model.d_state),
                "alpha_state": round(float(model.prepost_delta.alpha_state.detach().item()), 6),
                "q_proj_weight_norm": round(float(model.prepost_delta.q_proj.weight.detach().float().norm().item()), 6),
                "v_proj_weight_norm": round(float(model.prepost_delta.v_proj.weight.detach().float().norm().item()), 6),
            }
        else:
            prepost_telemetry = {
                "state_mode": "global_legacy",
                "proj_weight_norm": round(float(model.prepost_delta.proj.weight.detach().float().norm().item()), 6),
            }
    best_report.update({
        "best_score": round(best_score, 6),
        "global_step": global_step,
        "mid_epoch_ckpts_saved": mid_epoch_ckpts_saved,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_allocated_mib": peak_vram_alloc,
        "peak_vram_reserved_mib": peak_vram_resv,
        "guard_summary": guard.summary(),
        "warm_start": warm_start_info,
        "chnm_valid_counts": chnm_stats,
        "chnm_provenance_counts": chnm_prov_stats,
        "state_dir_stats": state_dir_stats,
        "prepost_telemetry": prepost_telemetry,
        "stage2_best_report": stage2_best_report if use_two_stage else None,
        "donor_bank_size": int(donor_bank["size"]) if donor_bank is not None else 0,
    })
    return best_report


def main(argv: Sequence[str] | None = None) -> None:
    faulthandler.enable()
    parser = argparse.ArgumentParser(description="Train H-CORE-3 Order-Debiased & Concurrence-Safe VPG.")
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--train-splits", default="train_clean,train_clean_ext")
    parser.add_argument("--out-dir", type=Path, default=Path("work/experiments/hcore3_order_debiased"))
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bk-cap", type=int, default=192)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--strict-order-weight", type=float, default=0.8)
    parser.add_argument("--conc-preserve-weight", type=float, default=0.5)
    parser.add_argument("--boundary-focal-weight", type=float, default=0.5)
    parser.add_argument("--k4-chain-boost", type=float, default=1.35)
    parser.add_argument("--arch", choices=("order_debiased", "ms_trident", "rel_aware_chnm"), default="ms_trident")
    parser.add_argument("--trident-loss-weight", type=float, default=1.0)
    parser.add_argument("--chnm-loss-weight", type=float, default=0.0)
    parser.add_argument("--state-dir-loss-weight", type=float, default=0.0)
    parser.add_argument("--state-mode", choices=("query_conditioned", "global_legacy"), default="query_conditioned")
    parser.add_argument("--init-weights-from", type=Path, default=None)
    parser.add_argument("--head-warmup-epochs", type=int, default=0)
    parser.add_argument("--lr-head-warmup", type=float, default=3e-4)
    parser.add_argument("--lr-backbone", type=float, default=0.0)
    parser.add_argument("--lr-head", type=float, default=0.0)
    parser.add_argument("--use-donor-bank", action="store_true")
    parser.add_argument("--order-debias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--concurrence-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--concurrence-gate-mode", choices=("learned", "explicit_simul_only"), default="learned")
    parser.add_argument("--ckpt-every-sec", type=float, default=600.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--runtime-profile", choices=("eco", "balanced", "performance"), default="eco")
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    prof = resolve_runtime_profile(args.runtime_profile)
    apply_runtime_profile(prof)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")

    work_root = args.work_root
    splits_dir = work_root / "splits"
    train_splits = [s.strip() for s in args.train_splits.split(",") if s.strip()]

    t_load = time.perf_counter()
    base_split = train_splits[0]
    tr_manifest = json.loads((splits_dir / f"{base_split}_manifest.json").read_text(encoding="utf-8"))
    tr_sub_m, va_sub_m = _split_train_clean_internal(tr_manifest, val_count=300, seed=DEFAULT_UPGRADE_SEED)
    tr_store = _load_split_feature_store(work_root, base_split)
    tr_recs = _build_query_records(tr_sub_m, tr_store)
    va_recs = _build_query_records(va_sub_m, tr_store)
    del tr_store
    gc.collect()

    for extra_sp in train_splits[1:]:
        ext_m = json.loads((splits_dir / f"{extra_sp}_manifest.json").read_text(encoding="utf-8"))
        ext_store = _load_split_feature_store(work_root, extra_sp)
        tr_recs.extend(_build_query_records(ext_m, ext_store))
        del ext_store
        gc.collect()

    # Mandatory Zero-Leakage Check against ALL eval/sealed splits
    train_vids = {str(r["video_id"]) for r in tr_recs} | {str(r["video_id"]) for r in va_recs}
    sealed_vids = {
        sp: _extract_manifest_video_ids(splits_dir / f"{sp}_manifest.json")
        for sp in ("tune", "valid_confirm", "test", "fresh_test")
    }
    assert_disjoint_splits(train_vids, sealed_vids)
    print(
        f"[H-CORE-3] Zero-leakage VERIFIED (0 overlap vs tune/valid_confirm/test/fresh_test). "
        f"train={len(tr_recs)}, val={len(va_recs)}, load_sec={time.perf_counter()-t_load:.1f}s",
        flush=True,
    )

    tr_buckets = _pack_gpu_buckets(tr_recs, device=dev, store_on_cpu=len(tr_recs) > 4000)
    va_buckets = _pack_gpu_buckets(va_recs, device=dev, store_on_cpu=False)

    donor_bank: dict[str, Any] | None = None
    if args.use_donor_bank:
        t_db = time.perf_counter()
        donor_bank = build_chnm_donor_bank(tr_buckets, split_name="train_clean")
        print(
            f"[H-CORE-5b] Built zero-leakage CHNM donor bank: size={donor_bank['size']} "
            f"actors={len(donor_bank['actor_idx'])} objs={len(donor_bank['obj_idx'])} "
            f"states={len(donor_bank['state_idx'])} ({time.perf_counter()-t_db:.1f}s)",
            flush=True,
        )

    if dev.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    rep = train_single_seed_with_ckpt(
        seed=args.seed,
        tr_buckets=tr_buckets,
        va_buckets=va_buckets,
        out_dir=args.out_dir,
        backbone_dims=BACKBONE_DIMS_3BB,
        epochs=args.epochs,
        batch_size=args.batch_size,
        bk_cap=args.bk_cap,
        lr=args.lr,
        strict_order_weight=args.strict_order_weight,
        conc_preserve_weight=args.conc_preserve_weight,
        boundary_focal_weight=args.boundary_focal_weight,
        k4_chain_boost=args.k4_chain_boost,
        order_debias=args.order_debias,
        concurrence_gate=args.concurrence_gate,
        concurrence_gate_mode=args.concurrence_gate_mode,
        arch=args.arch,
        trident_loss_weight=args.trident_loss_weight,
        chnm_loss_weight=args.chnm_loss_weight,
        state_dir_loss_weight=args.state_dir_loss_weight,
        state_mode=args.state_mode,
        init_weights_from=args.init_weights_from,
        head_warmup_epochs=args.head_warmup_epochs,
        lr_head_warmup=args.lr_head_warmup,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        donor_bank=donor_bank,
        ckpt_every_sec=args.ckpt_every_sec,
        log_every=args.log_every,
        runtime_profile=args.runtime_profile,
        resume_ckpt=args.resume_ckpt,
        device=dev,
    )
    exp_name = (
        "H-CORE-5_rel_aware_chnm_warmstart"
        if args.arch == "rel_aware_chnm"
        else ("H-CORE-4_ms_trident_vpg" if args.arch == "ms_trident" else "H-CORE-3_order_debiased_concurrence_safe_vpg")
    )
    atomic_write_text(
        json.dumps(
            {
                "experiment": exp_name,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "zero_leakage_verified": True,
                "train_count": len(tr_recs),
                "internal_val_count": len(va_recs),
                "report": rep,
            },
            indent=2,
        ) + "\n",
        args.out_dir / "train_receipt.json",
    )
    del tr_buckets, va_buckets, tr_recs, va_recs
    _free_cuda()
    print(f"[H-CORE-3 TRAIN DONE] {json.dumps(rep)}", flush=True)


if __name__ == "__main__":
    main()
