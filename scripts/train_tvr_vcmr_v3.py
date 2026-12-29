"""Train & Evaluate R2-H3: VIDENTRA-VCMR-TVR v3 on tvr_train_sub -> tvr_dev.

Strictly follows Zero-Leakage rules:
- Trains ONLY on `work/external_benchmarks/tvr_dev/tvr_train_sub.jsonl` (76,255q / 15,251v)
- Evaluates ONLY on `work/external_benchmarks/tvr_dev/tvr_dev.jsonl` (10,920q / 2,184v)
- Uses `n_neg=10` clean hard negatives (`train_vids`-only), `grad_accum=4`, `span_chunk=32` (<3.5 GiB VRAM)
- Uses atomic checkpointing & strict `--resume-ckpt` guard
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
import gc
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from videntra.benchmarks.protocol_guard import validate_tvr_run_contract  # noqa: E402
from videntra.benchmarks.tvr.common import sha256_file  # noqa: E402
from videntra.benchmarks.tvr.dataset import (  # noqa: E402
    DEFAULT_TVR_DEV_DIR,
    DEFAULT_TVR_FEATURE_ROOT,
    LengthBucketBatchSampler,
    TVRFeatureBank,
)
from videntra.benchmarks.tvr.model_vcmr_v3 import (  # noqa: E402
    CLIP_LEN,
    VIDENTRAVCMRStage2V3,
    compute_modality_loss_masks,
    compute_vcmr_losses_v3,
)
from videntra.benchmarks.tvr.model_vr_v3 import compute_nonzero_sub_mask  # noqa: E402
from videntra.benchmarks.tvr.postprocess_vcmr import (  # noqa: E402
    compute_calibrated_span_scores,
    zero_starvation_per_video_nms,
)
from videntra.evaluation.tvr_vcmr_evaluator import evaluate_tvr_vcmr  # noqa: E402
from videntra.runtime.checkpointing import (  # noqa: E402
    atomic_torch_save,
    atomic_write_text,
    build_checkpoint_payload,
    capture_rng_state,
    load_resume_checkpoint,
    restore_rng_state,
)
from videntra.runtime.hardware_profiles import (  # noqa: E402
    ThermalAndReliabilityGuard,
    apply_runtime_profile,
    build_adamw_kwargs,
    resolve_runtime_profile,
)
from videntra.runtime.prefetcher import WindowsPinnedPrefetcher  # noqa: E402

TYPE_TO_ID = {"v": 0, "t": 1, "vt": 2}


class TVRVCMRTrainDatasetV3(Dataset):
    """Query + 1 positive video + `n_neg` clean hard-negative videos with precomputed static masks."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        train_vids: Sequence[str],
        hard_negs_map: Mapping[str, Sequence[str]],
        bank: TVRFeatureBank,
        *,
        n_neg: int = 10,
        seed: int = 20261215,
    ) -> None:
        self.rows = list(rows)
        self.train_vids = list(train_vids)
        self.train_vid_set = set(self.train_vids)
        self.hard_negs_map = hard_negs_map
        self.bank = bank
        self.n_neg = int(n_neg)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.epoch = 0

        # Precompute static non-zero subtitle boolean masks once (~2 MB total)
        self.sub_nz_by_vid: dict[str, np.ndarray] = {
            vn: (
                (np.abs(sa.astype(np.float32)).sum(axis=-1) > 1e-3)
                if sa.shape[0] > 0
                else np.zeros((0,), dtype=bool)
            )
            for vn, sa in bank.sub_feats.items()
        }

        # Precompute clean negative pools and static query/moment metadata once
        self.clean_pools: list[list[str]] = []
        self.item_meta: list[tuple[int, str, int, int, float, float, float, bool, bool, int]] = []
        for r in self.rows:
            did = int(r["desc_id"])
            pos_vn = str(r["vid_name"])
            pool = [v for v in hard_negs_map.get(str(did), ()) if v in self.train_vid_set and v != pos_vn]
            self.clean_pools.append(pool)

            l_pos = max(1, int(bank.vis_feats[pos_vn].shape[0]))
            st = float(r["ts"][0])
            ed = float(r["ts"][1])
            dur = float(r.get("duration", l_pos * CLIP_LEN))
            c_s = st / CLIP_LEN
            c_e = max(c_s, ed / CLIP_LEN - 1.0)
            i_s = int(max(0, min(l_pos - 1, math.floor(c_s + 0.5))))
            i_e = int(max(i_s, min(l_pos - 1, math.floor(c_e + 0.5))))

            pos_nz = self.sub_nz_by_vid.get(pos_vn)
            if pos_nz is not None and pos_nz.shape[0] > 0:
                gt_sub_any = bool(np.any(pos_nz[i_s : min(len(pos_nz), i_e + 1)]))
            else:
                gt_sub_any = False
            q_type_str = str(r.get("type", "v"))
            use_vis, use_sub = compute_modality_loss_masks(q_type_str, gt_sub_any)
            self.item_meta.append((did, pos_vn, i_s, i_e, st, ed, dur, use_vis, use_sub, TYPE_TO_ID.get(q_type_str, 0)))

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)
        self.rng = random.Random(self.seed + self.epoch * 997)

    def _sample_negs(self, idx: int, pos_vn: str) -> list[str]:
        pool = self.clean_pools[idx]
        chosen: list[str] = []
        seen = {pos_vn}
        hard_pool = pool[:25]
        semi_pool = pool[25:100]
        target_hard = max(1, (self.n_neg * 6 + 9) // 10)
        k_hard = min(target_hard, len(hard_pool), self.n_neg)
        if k_hard > 0:
            picks = self.rng.sample(hard_pool, k_hard)
            chosen.extend(picks)
            seen.update(picks)
        rem = self.n_neg - len(chosen)
        semi_avail = [v for v in semi_pool if v not in seen]
        k_semi = min(len(semi_avail), rem)
        if k_semi > 0:
            picks = self.rng.sample(semi_avail, k_semi)
            chosen.extend(picks)
            seen.update(picks)
        while len(chosen) < self.n_neg:
            cand = self.train_vids[self.rng.randrange(len(self.train_vids))]
            if cand not in seen:
                chosen.append(cand)
                seen.add(cand)
        return chosen

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        did, pos_vn, i_s, i_e, st, ed, dur, use_vis, use_sub, q_type = self.item_meta[idx]
        negs = self._sample_negs(idx, pos_vn)
        cand_vids = [pos_vn] + negs

        return {
            "q_arr": self.bank.query_feats[did],
            "v_list": [self.bank.vis_feats[vn] for vn in cand_vids],
            "s_list": [self.bank.sub_feats[vn] for vn in cand_vids],
            "s_nz_list": [self.sub_nz_by_vid[vn] for vn in cand_vids],
            "i_s": i_s,
            "i_e": i_e,
            "st": st,
            "ed": ed,
            "dur": dur,
            "use_vis": use_vis,
            "use_sub": use_sub,
            "q_type": q_type,
        }


def collate_vcmr_v3_batch(
    batch: Sequence[Mapping[str, Any]],
    max_q_len: int = 30,
    max_v_len: int = 100,
) -> dict[str, torch.Tensor]:
    bs = len(batch)
    m_cand = len(batch[0]["v_list"])
    q_max = min(max_q_len, max(1, max(int(x["q_arr"].shape[0]) for x in batch)))
    t_max = min(max_v_len, max(1, max(int(va.shape[0]) for x in batch for va in x["v_list"])))

    q_feat = torch.zeros((bs, q_max, 768), dtype=torch.float16)
    q_mask = torch.zeros((bs, q_max), dtype=torch.bool)
    v_feat = torch.zeros((bs, m_cand, t_max, 4352), dtype=torch.float16)
    v_mask = torch.zeros((bs, m_cand, t_max), dtype=torch.bool)
    s_feat = torch.zeros((bs, m_cand, t_max, 768), dtype=torch.float16)
    s_mask = torch.zeros((bs, m_cand, t_max), dtype=torch.bool)

    i_s = torch.zeros((bs,), dtype=torch.long)
    i_e = torch.zeros((bs,), dtype=torch.long)
    st = torch.zeros((bs,), dtype=torch.float32)
    ed = torch.zeros((bs,), dtype=torch.float32)
    dur = torch.zeros((bs,), dtype=torch.float32)
    use_vis = torch.zeros((bs,), dtype=torch.bool)
    use_sub = torch.zeros((bs,), dtype=torch.bool)
    q_type = torch.zeros((bs,), dtype=torch.long)

    for b, item in enumerate(batch):
        qa = item["q_arr"]
        nq = min(int(qa.shape[0]), q_max)
        if nq > 0:
            q_feat[b, :nq] = torch.from_numpy(qa[:nq])
            q_mask[b, :nq] = True

        s_nz_list = item.get("s_nz_list")
        for m, (va, sa) in enumerate(zip(item["v_list"], item["s_list"])):
            nv = min(int(va.shape[0]), t_max)
            if nv > 0:
                v_feat[b, m, :nv] = torch.from_numpy(va[:nv])
                v_mask[b, m, :nv] = True
            ns = min(int(sa.shape[0]), nv if nv > 0 else t_max)
            if ns > 0:
                sa_t = torch.from_numpy(sa[:ns])
                s_feat[b, m, :ns] = sa_t
                if s_nz_list is not None:
                    s_mask[b, m, :ns] = torch.from_numpy(s_nz_list[m][:ns])
                else:
                    s_mask[b, m, :ns] = compute_nonzero_sub_mask(sa_t)

        i_s[b] = min(int(item["i_s"]), t_max - 1)
        i_e[b] = max(int(i_s[b]), min(int(item["i_e"]), t_max - 1))
        st[b] = float(item["st"])
        ed[b] = float(item["ed"])
        dur[b] = float(item["dur"])
        use_vis[b] = bool(item["use_vis"])
        use_sub[b] = bool(item["use_sub"])
        q_type[b] = int(item["q_type"])

    return {
        "q_feat": q_feat,
        "q_mask": q_mask,
        "v_feat": v_feat,
        "v_mask": v_mask,
        "s_feat": s_feat,
        "s_mask": s_mask,
        "i_s": i_s,
        "i_e": i_e,
        "st": st,
        "ed": ed,
        "dur": dur,
        "use_vis": use_vis,
        "use_sub": use_sub,
        "q_type": q_type,
    }


@torch.inference_mode()
def evaluate_vcmr_dev_v3(
    model: VIDENTRAVCMRStage2V3,
    dev_rows: Sequence[Mapping[str, Any]],
    dev_vid2dur_idx: Mapping[str, Mapping[str, Any]],
    vr_top100: Mapping[str, Sequence[Sequence[Any]]],
    bank: TVRFeatureBank,
    device: torch.device,
    *,
    k_list: Sequence[int] = (30, 50),
    alpha_vr: float = 1.0,
    gamma_vm: float = 0.35,
    beta_iou: float = 0.5,
    query_bs: int = 8,
    cand_chunk: int = 8,
    collect_top_per_vid: int = 0,
) -> tuple[dict[int, Any], dict[int, Any], dict[int, list[tuple[int, int, float, float, float, float, float, float]]] | None]:
    """Evaluate Stage-2 v3 using R2-H2 calibrated log_softmax + zero-starvation per-video NMS."""
    model.eval()
    is_cuda = device.type == "cuda"
    in_dtype = torch.float16 if is_cuda else torch.float32
    k_max = max(k_list)
    vmap = dev_vid2dur_idx["val"] if ("val" in dev_vid2dur_idx and isinstance(dev_vid2dur_idx["val"], Mapping)) else dev_vid2dur_idx
    dev_vid2idx = {vn: int(info[1] if isinstance(info, (list, tuple)) else info["idx"]) for vn, info in vmap.items()}
    dev_vid2dur = {vn: float(info[0] if isinstance(info, (list, tuple)) else info["duration"]) for vn, info in vmap.items()}

    q_max_t = sorted(
        (min(100, max((int(bank.vis_feats[str(x[0])].shape[0]) for x in vr_top100[str(r["desc_id"])][:k_max]), default=1)), qi)
        for qi, r in enumerate(dev_rows)
    )
    sorted_indices = [qi for _, qi in q_max_t]

    preds_by_k: dict[int, dict[int, list[tuple[str, float, float, float]]]] = {int(k): {} for k in k_list}
    raw_cache: dict[int, list[tuple[int, int, float, float, float, float, float, float]]] | None = (
        {} if collect_top_per_vid > 0 else None
    )

    for b_st in range(0, len(sorted_indices), query_bs):
        sub_idx = sorted_indices[b_st : b_st + query_bs]
        sub_rows = [dev_rows[i] for i in sub_idx]
        bs = len(sub_rows)

        cand_vnames: list[list[str]] = []
        cand_vr = np.zeros((bs, k_max), dtype=np.float32)
        t_max, q_max = 1, 1
        for bi, r in enumerate(sub_rows):
            did_s = str(r["desc_id"])
            q_max = max(q_max, int(bank.query_feats[int(r["desc_id"])].shape[0]))
            top_list = vr_top100[did_s][:k_max]
            vns = [str(x[0]) for x in top_list]
            scs = [float(x[1]) for x in top_list]
            cand_vnames.append(vns)
            cand_vr[bi, : len(scs)] = scs
            for vn in vns:
                t_max = max(t_max, int(bank.vis_feats[vn].shape[0]))
        t_max = min(100, t_max)
        q_max = min(30, q_max)
        max_l = min(model.max_pred_l, t_max)
        s_idx = torch.arange(t_max, device=device).unsqueeze(1)
        l_idx = torch.arange(max_l, device=device).unsqueeze(0)
        e_clamped = (s_idx + l_idx).clamp(max=t_max - 1)

        qf = torch.zeros((bs, q_max, 768), dtype=in_dtype, device=device)
        qm = torch.zeros((bs, q_max), dtype=torch.bool, device=device)
        for bi, r in enumerate(sub_rows):
            qa = bank.query_feats[int(r["desc_id"])]
            nq = min(int(qa.shape[0]), q_max)
            if nq > 0:
                qf[bi, :nq] = torch.from_numpy(qa[:nq]).to(device=device, dtype=in_dtype)
                qm[bi, :nq] = True

        energy_chunks, iou_chunks, valid_chunks, dst_chunks, ded_chunks, vm_chunks = [], [], [], [], [], []
        for m_st in range(0, k_max, cand_chunk):
            m_ed = min(k_max, m_st + cand_chunk)
            cur_m = m_ed - m_st
            vf = torch.zeros((bs, cur_m, t_max, 4352), dtype=in_dtype, device=device)
            vm = torch.zeros((bs, cur_m, t_max), dtype=torch.bool, device=device)
            sf = torch.zeros((bs, cur_m, t_max, 768), dtype=in_dtype, device=device)
            sm = torch.zeros((bs, cur_m, t_max), dtype=torch.bool, device=device)
            for bi in range(bs):
                for lmi in range(cur_m):
                    gmi = m_st + lmi
                    if gmi >= len(cand_vnames[bi]):
                        continue
                    vn = cand_vnames[bi][gmi]
                    va = bank.vis_feats[vn]
                    nv = min(int(va.shape[0]), t_max)
                    if nv > 0:
                        vf[bi, lmi, :nv] = torch.from_numpy(va[:nv]).to(device=device, dtype=in_dtype)
                        vm[bi, lmi, :nv] = True
                    sa = bank.sub_feats[vn]
                    ns = min(int(sa.shape[0]), nv if nv > 0 else t_max)
                    if ns > 0:
                        sa_t = torch.from_numpy(sa[:ns]).to(device=device, dtype=in_dtype)
                        sf[bi, lmi, :ns] = sa_t
                        sm[bi, lmi, :ns] = compute_nonzero_sub_mask(sa_t)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                out = model(qf, qm, vf, vm, sf, sm, eval_only=True)
            fus = out["fus"]
            b_st_c = fus["b_st"].reshape(bs, cur_m, t_max)
            b_ed_span_c = fus["b_ed"].reshape(bs * cur_m, t_max)[:, e_clamped].reshape(bs, cur_m, t_max, max_l)
            span_valid_c = fus["span_valid"].reshape(bs, cur_m, t_max, max_l)
            energy_c = (b_st_c.unsqueeze(-1) + b_ed_span_c + model.span_gamma * fus["span_logit"].reshape(bs, cur_m, t_max, max_l)).masked_fill(~span_valid_c, -1e4)

            energy_chunks.append(energy_c)
            iou_chunks.append(torch.sigmoid(fus["iou_logit"].reshape(bs, cur_m, t_max, max_l)))
            valid_chunks.append(span_valid_c)
            dst_chunks.append(fus["delta_st"].reshape(bs, cur_m, t_max))
            ded_chunks.append(fus["delta_ed"].reshape(bs, cur_m, t_max))
            vm_chunks.append(fus["v_match"].reshape(bs, cur_m))
            del vf, vm, sf, sm, out, fus

        energy = torch.cat(energy_chunks, dim=1)
        iou_prob = torch.cat(iou_chunks, dim=1)
        span_valid = torch.cat(valid_chunks, dim=1)
        dst = torch.cat(dst_chunks, dim=1)
        ded = torch.cat(ded_chunks, dim=1)
        v_match = torch.cat(vm_chunks, dim=1)

        log_iou_all = torch.log(iou_prob.clamp(min=1e-4))
        dst_np = dst.cpu().numpy()
        ded_np = ded.cpu().numpy()
        vm_np = v_match.cpu().numpy()

        if raw_cache is not None:
            lse_all = torch.logsumexp(energy.reshape(bs, -1), dim=-1).view(bs, 1, 1, 1)
            lp_kmax = (energy - lse_all).masked_fill(~span_valid, -1e4)
            pv_sc, pv_idx = torch.topk((lp_kmax + 0.5 * log_iou_all).reshape(bs, k_max, t_max * max_l), k=min(int(collect_top_per_vid), t_max * max_l), dim=-1)
            pv_sc_np, pv_idx_np = pv_sc.cpu().numpy(), pv_idx.cpu().numpy()
            lp_np = lp_kmax.reshape(bs, k_max, t_max * max_l).cpu().numpy()
            li_np = log_iou_all.reshape(bs, k_max, t_max * max_l).cpu().numpy()
            for bi, r in enumerate(sub_rows):
                ents = []
                for mi in range(len(cand_vnames[bi])):
                    vn = cand_vnames[bi][mi]
                    v_idx = dev_vid2idx[vn]
                    dur_v = dev_vid2dur[vn]
                    for ki in range(pv_sc_np.shape[-1]):
                        if pv_sc_np[bi, mi, ki] <= -1e3:
                            continue
                        fi = int(pv_idx_np[bi, mi, ki])
                        s_i, l_i = divmod(fi, max_l)
                        e_i = s_i + l_i
                        ts_s = max(0.0, min(dur_v, s_i * CLIP_LEN + float(dst_np[bi, mi, s_i])))
                        te_s = max(ts_s + 0.25, min(dur_v, (e_i + 1) * CLIP_LEN + float(ded_np[bi, mi, e_i])))
                        ents.append((mi, v_idx, round(ts_s, 3), round(te_s, 3), float(lp_np[bi, mi, fi]), float(li_np[bi, mi, fi]), float(cand_vr[bi, mi]), float(vm_np[bi, mi])))
                raw_cache[int(r["desc_id"])] = ents

        for kv in k_list:
            k_int = int(kv)
            e_sub = energy[:, :k_int]
            lp_sub = (e_sub - torch.logsumexp(e_sub.reshape(bs, -1), dim=-1).view(bs, 1, 1, 1)).masked_fill(~span_valid[:, :k_int], -1e4)
            lp_np = lp_sub.cpu().numpy()
            li_np = log_iou_all[:, :k_int].cpu().numpy()
            sv_np = span_valid[:, :k_int].cpu().numpy()

            for bi, r in enumerate(sub_rows):
                n_avail = min(k_int, len(cand_vnames[bi]))
                sc_mat = compute_calibrated_span_scores(
                    lp_np[bi, :n_avail],
                    li_np[bi, :n_avail],
                    cand_vr[bi, :n_avail],
                    vm_np[bi, :n_avail],
                    alpha_vr=alpha_vr,
                    gamma_vm=gamma_vm,
                    beta_iou=beta_iou,
                )
                sc_mat = np.where(sv_np[bi, :n_avail], sc_mat, -1e4)
                cands: list[tuple[str, float, float, float]] = []
                for mi in range(n_avail):
                    vn = cand_vnames[bi][mi]
                    dur_v = dev_vid2dur[vn]
                    flat_m = sc_mat[mi].reshape(-1)
                    top_m = np.argpartition(-flat_m, min(40, flat_m.size) - 1)[: min(40, flat_m.size)]
                    for fi in top_m:
                        sc_val = float(flat_m[fi])
                        if sc_val <= -1e3:
                            continue
                        s_i, l_i = divmod(int(fi), max_l)
                        e_i = s_i + l_i
                        ts_s = max(0.0, min(dur_v, s_i * CLIP_LEN + float(dst_np[bi, mi, s_i])))
                        te_s = max(ts_s + 0.25, min(dur_v, (e_i + 1) * CLIP_LEN + float(ded_np[bi, mi, e_i])))
                        cands.append((vn, ts_s, te_s, sc_val))
                preds_by_k[k_int][int(r["desc_id"])] = zero_starvation_per_video_nms(
                    cands, iou_thr=0.7, per_video_top_m=40, per_video_max_keep=15, max_after_nms=100
                )

    metrics_by_k: dict[int, Any] = {}
    for kv in k_list:
        metrics_by_k[int(kv)] = evaluate_tvr_vcmr(list(dev_rows), preds_by_k[int(kv)], use_upstream_if_available=True)
    return metrics_by_k, preds_by_k, raw_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Train R2-H3 VIDENTRA-VCMR-TVR v3 on tvr_train_sub -> tvr_dev.")
    parser.add_argument("--dev-dir", type=Path, default=DEFAULT_TVR_DEV_DIR)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_TVR_FEATURE_ROOT)
    parser.add_argument("--vr-top100-path", type=Path, default=REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_v3_top100.json")
    parser.add_argument("--vr-source", default="hybrid_bm25")
    parser.add_argument("--train-negs-path", type=Path, default=REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_train_sub_vr_v3_bm25_negs.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work/external_benchmarks/tvr_videntra/vcmr_stage2_v3")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--long-batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--n-neg", type=int, default=10)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--span-h", type=int, default=128)
    parser.add_argument("--span-chunk", type=int, default=32)
    parser.add_argument("--max-v-len", type=int, default=100)
    parser.add_argument("--max-pred-l", type=int, default=36)
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--vid-weight", type=float, default=0.6)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--eval-only-ckpt", type=Path, default=None)
    parser.add_argument("--runtime-profile", choices=["eco", "balanced", "performance"], default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    profile = resolve_runtime_profile(args.runtime_profile)
    apply_runtime_profile(profile)

    train_path = args.dev_dir / "tvr_train_sub.jsonl"
    dev_path = args.dev_dir / "tvr_dev.jsonl"
    validate_tvr_run_contract(
        mode="train_dev",
        train_jsonl=train_path,
        eval_jsonl=dev_path,
        vr_top100_path=args.vr_top100_path,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    resume_ck = load_resume_checkpoint(args.resume_ckpt, map_location=device) if args.eval_only_ckpt is None else None

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_v2d = json.loads((args.dev_dir / "tvr_dev_video2dur_idx.json").read_text(encoding="utf-8"))
    dev_v2d = raw_v2d["val"] if "val" in raw_v2d else raw_v2d
    vr_raw = json.loads(args.vr_top100_path.read_text(encoding="utf-8"))
    vr_dev_all = vr_raw[args.vr_source] if args.vr_source in vr_raw else vr_raw
    train_hard_negs = json.loads(args.train_negs_path.read_text(encoding="utf-8"))

    train_vids = sorted({str(r["vid_name"]) for r in train_rows})
    dev_vids = sorted({str(r["vid_name"]) for r in dev_rows})
    if not set(train_vids).isdisjoint(set(dev_vids)):
        raise RuntimeError("Zero-leakage violation: train_vids and dev_vids overlap!")

    all_vids = sorted(set(train_vids) | set(dev_vids))
    all_dids = [int(r["desc_id"]) for r in train_rows] + [int(r["desc_id"]) for r in dev_rows]
    bank = TVRFeatureBank(feature_root=args.feature_root, video_names=all_vids, desc_ids=all_dids)

    if is_cuda:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()

    model = VIDENTRAVCMRStage2V3(
        d_model=args.d_model,
        max_ctx_len=args.max_v_len,
        max_desc_len=30,
        max_pred_l=args.max_pred_l,
        span_h=args.span_h,
        span_chunk=args.span_chunk,
        nhead=args.nhead,
        dropout=0.1,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[VIDENTRAVCMRStage2V3] params={n_params:,} n_neg={args.n_neg} grad_accum={args.grad_accum} span_chunk={args.span_chunk}", flush=True)

    eval_rows = dev_rows[:200] if args.max_steps is not None else dev_rows
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only_ckpt is not None:
        ck = load_resume_checkpoint(args.eval_only_ckpt, map_location=device)
        assert ck is not None
        model.load_state_dict(ck["model_state_dict"])
        metrics_by_k, _, raw_cache = evaluate_vcmr_dev_v3(
            model, eval_rows, dev_v2d, vr_dev_all, bank, device, k_list=(10, 30, 50), collect_top_per_vid=40
        )
        atomic_write_text(json.dumps({k: v["metrics"] for k, v in metrics_by_k.items()}, indent=2) + "\n", args.out_dir / "tvr_dev_v3_eval.json")
        if raw_cache is not None:
            atomic_write_text(json.dumps({str(k): v for k, v in raw_cache.items()}) + "\n", args.out_dir / "tvr_dev_v3_raw_cache.json")
        return

    train_ds = TVRVCMRTrainDatasetV3(train_rows, train_vids, train_hard_negs, bank, n_neg=args.n_neg, seed=args.seed)
    sampler = LengthBucketBatchSampler(
        train_rows,
        bank,
        batch_size=args.batch_size,
        long_batch_size=args.long_batch_size,
        max_v_len=args.max_v_len,
        jitter=8.0,
        seed=args.seed,
    )
    collate_fn = partial(collate_vcmr_v3_batch, max_q_len=30, max_v_len=args.max_v_len)
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0, collate_fn=collate_fn, pin_memory=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, **build_adamw_kwargs(profile, is_cuda=is_cuda))
    steps_per_ep = max(1, math.ceil(len(loader) / max(1, args.grad_accum)))
    total_steps = max(1, args.epochs * steps_per_ep)
    warmup_steps = min(steps_per_ep, max(1, total_steps // 12))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(max(1, warmup_steps))
        if s < warmup_steps
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)

    start_ep, best_score, best_ep, global_step = 1, -1.0, 0, 0
    history: list[dict[str, Any]] = []
    if resume_ck is not None:
        model.load_state_dict(resume_ck["model_state_dict"], strict=True)
        if "opt_state_dict" in resume_ck:
            opt.load_state_dict(resume_ck["opt_state_dict"])
        if "sched_state_dict" in resume_ck:
            sched.load_state_dict(resume_ck["sched_state_dict"])
        if "scaler_state_dict" in resume_ck and resume_ck["scaler_state_dict"] is not None and is_cuda:
            scaler.load_state_dict(resume_ck["scaler_state_dict"])
        start_ep = int(resume_ck["epoch"]) + 1
        best_score = float(resume_ck.get("best_metric", resume_ck.get("best_score", -1.0)))
        best_ep = int(resume_ck.get("best_ep", 0))
        global_step = int(resume_ck.get("global_step", 0))
        history = list(resume_ck.get("history", []))
        restore_rng_state(resume_ck.get("rng_state"))
        del resume_ck

    code_hashes = {
        "train_tvr_vcmr_v3.py": sha256_file(Path(__file__)),
        "tvr_train_sub.jsonl": sha256_file(train_path),
        "tvr_dev.jsonl": sha256_file(dev_path),
        "vr_top100_path": sha256_file(args.vr_top100_path),
        "train_negs_path": sha256_file(args.train_negs_path),
    }
    serialized_args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

    guard = ThermalAndReliabilityGuard(profile)
    t0 = perf_counter()
    for ep in range(start_ep, args.epochs + 1):
        t_ep = perf_counter()
        train_ds.set_epoch(ep)
        sampler.set_epoch(ep)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sums: dict[str, float] = {}
        n_steps = 0

        batch_iter: Any = (
            WindowsPinnedPrefetcher(
                loader, device=device, prefetch_depth=profile.prefetch_depth, use_copy_stream=profile.use_copy_stream
            )
            if is_cuda
            else loader
        )
        for step_i, batch in enumerate(batch_iter):
            batch_dev = (
                batch
                if is_cuda
                else {
                    k: (v.to(device, dtype=torch.float32) if v.dtype == torch.float16 else v.to(device))
                    for k, v in batch.items()
                }
            )
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                out = model(batch_dev["q_feat"], batch_dev["q_mask"], batch_dev["v_feat"], batch_dev["v_mask"], batch_dev["s_feat"], batch_dev["s_mask"], eval_only=False)
                loss, info = compute_vcmr_losses_v3(model, out, batch_dev, sigma=args.sigma, vid_weight=args.vid_weight)
            scaler.scale(loss / float(args.grad_accum)).backward()
            if ((step_i + 1) % args.grad_accum == 0) or (step_i + 1 == len(loader)):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_scale:
                    sched.step()
                global_step += 1
            for k, v in info.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + v
            n_steps += 1
            if args.max_steps is not None and n_steps >= int(args.max_steps):
                break

        avg_info = {k: round(v / max(1, n_steps), 4) for k, v in loss_sums.items()}
        vram_res = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0
        should_eval = (ep % max(1, int(args.eval_every)) == 0) or (ep == args.epochs)
        if should_eval:
            m_by_k, _, _ = evaluate_vcmr_dev_v3(model, eval_rows, dev_v2d, vr_dev_all, bank, device, k_list=(30,))
            m30 = m_by_k[30]["metrics"]
            sel = float(m30["0.7-r1"])
            history.append({"epoch": ep, "global_step": global_step, "train_sec": round(perf_counter() - t_ep, 2), "vram_res_mib": vram_res, "losses": avg_info, "k30": m30})
            print(f"[ep {ep:02d}/{args.epochs}] loss={avg_info['total']:.4f} vram={vram_res:.0f}MiB K30 0.5-r1={m30['0.5-r1']:.2f} 0.7-r1={sel:.2f}", flush=True)
            if sel > best_score:
                best_score = sel
                best_ep = ep
                atomic_torch_save(
                    build_checkpoint_payload(
                        epoch=ep,
                        model_state_dict=model.state_dict(),
                        best_score=best_score,
                        best_ep=best_ep,
                        global_step=global_step,
                        history=history,
                        args=serialized_args,
                        hashes=code_hashes,
                    ),
                    args.out_dir / "best_vcmr_v3.pt",
                )
        else:
            history.append({"epoch": ep, "global_step": global_step, "train_sec": round(perf_counter() - t_ep, 2), "vram_res_mib": vram_res, "losses": avg_info})
            print(f"[ep {ep:02d}/{args.epochs}] loss={avg_info['total']:.4f} vram={vram_res:.0f}MiB (eval skipped)", flush=True)

        atomic_torch_save(
            build_checkpoint_payload(
                epoch=ep,
                model_state_dict=model.state_dict(),
                opt_state_dict=opt.state_dict(),
                sched_state_dict=sched.state_dict(),
                scaler_state_dict=scaler.state_dict() if is_cuda else None,
                best_score=best_score,
                best_ep=best_ep,
                global_step=global_step,
                history=history,
                args=serialized_args,
                hashes=code_hashes,
                rng_state=capture_rng_state(),
            ),
            args.out_dir / "latest_vcmr_v3.pt",
        )

    best_ck = load_resume_checkpoint(args.out_dir / "best_vcmr_v3.pt" if (args.out_dir / "best_vcmr_v3.pt").exists() else args.out_dir / "latest_vcmr_v3.pt", map_location=device)
    assert best_ck is not None
    model.load_state_dict(best_ck["model_state_dict"])
    metrics_by_k, _, raw_cache = evaluate_vcmr_dev_v3(
        model, eval_rows, dev_v2d, vr_dev_all, bank, device, k_list=(10, 30, 50), collect_top_per_vid=40
    )
    atomic_write_text(
        json.dumps(
            {
                "best_epoch": best_ep,
                "best_metric": best_score,
                "metrics_by_k": {k: v["metrics"] for k, v in metrics_by_k.items()},
                "metrics_by_type_k50": metrics_by_k[50]["metrics_by_type"],
                "history": history,
                "total_train_sec": round(perf_counter() - t0, 2),
                "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0,
            },
            indent=2,
        )
        + "\n",
        args.out_dir / "tvr_dev_v3_metrics.json",
    )
    if raw_cache is not None and args.max_steps is None:
        atomic_write_text(json.dumps({str(k): v for k, v in raw_cache.items()}) + "\n", args.out_dir / "tvr_dev_v3_raw_cache.json")

    del model, bank
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
