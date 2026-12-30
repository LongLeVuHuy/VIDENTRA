"""TVR development-set VCMR inference shared by training and evaluation."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from videntra.benchmarks.tvr.dataset import TVRFeatureBank
from videntra.benchmarks.tvr.model_vcmr_v4 import VIDENTRAVCMRStage2V4, decode_vcmr_v4_spans
from videntra.benchmarks.tvr.postprocess_vcmr import zero_starvation_per_video_nms
from videntra.benchmarks.tvr_training import last_valid_lengths_cpu
from videntra.evaluation.tvr_vcmr_evaluator import evaluate_tvr_vcmr


@torch.inference_mode()
def evaluate_vcmr_dev_v4(
    model: VIDENTRAVCMRStage2V4,
    dev_rows: Sequence[Mapping[str, Any]],
    dev_vid2dur_idx: Mapping[str, Mapping[str, Any]],
    vr_top100: Mapping[str, Sequence[Sequence[Any]]],
    bank: TVRFeatureBank,
    device: torch.device,
    *,
    k_list: Sequence[int] = (10, 30, 50),
    alpha_vr: float = 2.0,
    tau_vr: float = 1.0,
    query_bs: int = 8,
    cand_chunk: int = 10,
    collect_raw_cache: bool = False,
) -> tuple[dict[int, Any], dict[int, Any], dict[str, Any] | None]:
    """Evaluate VCMR v4 with batched CPU->GPU staging, @inference_mode, and R2-H2 NMS."""
    model.eval()
    is_cuda = device.type == "cuda"
    in_dtype = torch.float16 if is_cuda else torch.float32
    k_max = max(k_list)
    vmap = dev_vid2dur_idx["val"] if ("val" in dev_vid2dur_idx and isinstance(dev_vid2dur_idx["val"], Mapping)) else dev_vid2dur_idx
    dev_vid2dur = {vn: float(info[0] if isinstance(info, (list, tuple)) else info["duration"]) for vn, info in vmap.items()}

    sub_nz_by_vid = {
        vn: ((np.abs(sa.astype(np.float32)).sum(axis=-1) > 1e-3) if sa.shape[0] > 0 else np.zeros((0,), dtype=bool))
        for vn, sa in bank.sub_feats.items()
    }

    q_max_t = sorted(
        (min(100, max((int(bank.vis_feats[str(x[0])].shape[0]) for x in vr_top100[str(r["desc_id"])][:k_max]), default=1)), qi)
        for qi, r in enumerate(dev_rows)
    )
    sorted_indices = [qi for _, qi in q_max_t]

    preds_by_k: dict[int, dict[int, list[tuple[str, float, float, float]]]] = {int(k): {} for k in k_list}
    raw_cache: dict[str, Any] | None = {} if collect_raw_cache else None

    for b_st in range(0, len(sorted_indices), query_bs):
        sub_rows = [dev_rows[i] for i in sorted_indices[b_st : b_st + query_bs]]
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

        qf_cpu = torch.zeros((bs, q_max, 768), dtype=in_dtype)
        qm_cpu = torch.zeros((bs, q_max), dtype=torch.bool)
        for bi, r in enumerate(sub_rows):
            qa = bank.query_feats[int(r["desc_id"])]
            nq = min(int(qa.shape[0]), q_max)
            if nq > 0:
                qf_cpu[bi, :nq] = torch.from_numpy(qa[:nq]).to(dtype=in_dtype)
                qm_cpu[bi, :nq] = True
        qf = qf_cpu.to(device, non_blocking=is_cuda)
        qm = qm_cpu.to(device, non_blocking=is_cuda)

        bst_c, bed_c, dst_c, ded_c, fmask_c = [], [], [], [], []
        for m_st in range(0, k_max, cand_chunk):
            m_ed = min(k_max, m_st + cand_chunk)
            cur_m = m_ed - m_st
            vf_cpu = torch.zeros((bs, cur_m, t_max, 4352), dtype=in_dtype)
            vm_cpu = torch.zeros((bs, cur_m, t_max), dtype=torch.bool)
            sf_cpu = torch.zeros((bs, cur_m, t_max, 768), dtype=in_dtype)
            sm_cpu = torch.zeros((bs, cur_m, t_max), dtype=torch.bool)
            for bi in range(bs):
                for lmi in range(cur_m):
                    gmi = m_st + lmi
                    if gmi >= len(cand_vnames[bi]):
                        continue
                    vn = cand_vnames[bi][gmi]
                    va = bank.vis_feats[vn]
                    nv = min(int(va.shape[0]), t_max)
                    if nv > 0:
                        vf_cpu[bi, lmi, :nv] = torch.from_numpy(va[:nv]).to(dtype=in_dtype)
                        vm_cpu[bi, lmi, :nv] = True
                    sa = bank.sub_feats[vn]
                    ns = min(int(sa.shape[0]), nv if nv > 0 else t_max)
                    if ns > 0:
                        sf_cpu[bi, lmi, :ns] = torch.from_numpy(sa[:ns]).to(dtype=in_dtype)
                        sm_cpu[bi, lmi, :ns] = torch.from_numpy(sub_nz_by_vid[vn][:ns])

            lengths_cpu = {"fus": last_valid_lengths_cpu(vm_cpu | sm_cpu)}
            vf = vf_cpu.to(device, non_blocking=is_cuda)
            vm = vm_cpu.to(device, non_blocking=is_cuda)
            sf = sf_cpu.to(device, non_blocking=is_cuda)
            sm = sm_cpu.to(device, non_blocking=is_cuda)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                out = model(qf, qm, vf, vm, sf, sm, lengths_cpu=lengths_cpu, eval_only=True)
            fus = out["fus"]
            bst_c.append(fus["b_st"].reshape(bs, cur_m, t_max))
            bed_c.append(fus["b_ed"].reshape(bs, cur_m, t_max))
            dst_c.append(fus["delta_st"].reshape(bs, cur_m, t_max))
            ded_c.append(fus["delta_ed"].reshape(bs, cur_m, t_max))
            fmask_c.append(out["fus_mask"].reshape(bs, cur_m, t_max))
            del vf, vm, sf, sm, out, fus

        b_st_all = torch.cat(bst_c, dim=1)
        b_ed_all = torch.cat(bed_c, dim=1)
        dst_all = torch.cat(dst_c, dim=1)
        ded_all = torch.cat(ded_c, dim=1)
        fmask_all = torch.cat(fmask_c, dim=1)

        for bi, r in enumerate(sub_rows):
            did_int = int(r["desc_id"])
            for kv in k_list:
                k_int = int(kv)
                n_av = min(k_int, len(cand_vnames[bi]))
                vnames = cand_vnames[bi][:n_av]
                vdurs = [dev_vid2dur[vn] for vn in vnames]
                cands = decode_vcmr_v4_spans(
                    b_st=b_st_all[bi, :n_av],
                    b_ed=b_ed_all[bi, :n_av],
                    delta_st=dst_all[bi, :n_av],
                    delta_ed=ded_all[bi, :n_av],
                    valid_mask=fmask_all[bi, :n_av],
                    vr_scores=cand_vr[bi, :n_av],
                    vid_names=vnames,
                    vid_durs=vdurs,
                    alpha_vr=alpha_vr,
                    tau_vr=tau_vr,
                    max_pred_l=model.max_pred_l,
                    per_video_top_m=40,
                )
                preds_by_k[k_int][did_int] = zero_starvation_per_video_nms(
                    cands, iou_thr=0.7, per_video_top_m=40, per_video_max_keep=15, max_after_nms=100
                )
                if raw_cache is not None and k_int == k_max:
                    raw_cache[str(did_int)] = cands

    metrics_by_k = {
        int(kv): evaluate_tvr_vcmr(list(dev_rows), preds_by_k[int(kv)], use_upstream_if_available=True)
        for kv in k_list
    }
    return metrics_by_k, preds_by_k, raw_cache
