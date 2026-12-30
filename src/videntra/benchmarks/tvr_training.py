"""Shared TVR VCMR Stage-2 training dataset, collation, optimizer step, and SVMR dev eval."""
from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

import numpy as np

TYPE_TO_ID: dict[str, int] = {"v": 0, "t": 1, "vt": 2}


def build_tvr_vcmr_train_dataset_v3(
    rows: Sequence[Mapping[str, Any]],
    train_vids: Sequence[str],
    hard_negs_map: Mapping[str, Sequence[str]],
    bank: Any,
    *,
    n_neg: int = 10,
    seed: int = 20261215,
) -> Any:
    """Create a ``TVRVCMRTrainDatasetV3`` instance (lazy torch import)."""
    return TVRVCMRTrainDatasetV3(
        rows,
        train_vids,
        hard_negs_map,
        bank,
        n_neg=n_neg,
        seed=seed,
    )


class TVRVCMRTrainDatasetV3:
    """Query + 1 positive video + ``n_neg`` clean hard-negative videos with static masks."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        train_vids: Sequence[str],
        hard_negs_map: Mapping[str, Sequence[str]],
        bank: Any,
        *,
        n_neg: int = 10,
        seed: int = 20261215,
    ) -> None:
        from videntra.benchmarks.tvr.model_vcmr_v3 import (
            CLIP_LEN,
            compute_modality_loss_masks,
        )

        self.rows = list(rows)
        self.train_vids = list(train_vids)
        self.train_vid_set = set(self.train_vids)
        self.hard_negs_map = hard_negs_map
        self.bank = bank
        self.n_neg = int(n_neg)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.epoch = 0

        self.sub_nz_by_vid: dict[str, np.ndarray] = {
            vn: (
                (np.abs(sa.astype(np.float32)).sum(axis=-1) > 1e-3)
                if sa.shape[0] > 0
                else np.zeros((0,), dtype=bool)
            )
            for vn, sa in bank.sub_feats.items()
        }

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
            self.item_meta.append(
                (did, pos_vn, i_s, i_e, st, ed, dur, use_vis, use_sub, TYPE_TO_ID.get(q_type_str, 0))
            )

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
) -> dict[str, Any]:
    """Collate variable-length TVR VCMR v3 examples into padded tensors."""
    import torch

    from videntra.benchmarks.tvr.model_vr_v3 import compute_nonzero_sub_mask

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


def last_valid_lengths_cpu(mask: Any) -> Any:
    """Compute last-valid sequence lengths on CPU from a ``(B, M, T)`` bool mask."""
    import torch

    bs, m_cand, t_len = mask.shape
    t_pos = torch.arange(1, t_len + 1, dtype=torch.long).view(1, 1, t_len)
    return (mask.long() * t_pos).max(dim=-1).values.clamp(min=1).reshape(bs * m_cand)


def collate_vcmr_v4_batch(
    batch: Sequence[Mapping[str, Any]],
    max_q_len: int = 30,
    max_v_len: int = 100,
) -> dict[str, Any]:
    """Collate v3 fields plus precomputed CPU sequence lengths."""
    out: dict[str, Any] = collate_vcmr_v3_batch(batch, max_q_len=max_q_len, max_v_len=max_v_len)
    vm = out["v_mask"]
    sm = out["s_mask"]
    out["lengths_cpu"] = {
        "vis": last_valid_lengths_cpu(vm),
        "sub": last_valid_lengths_cpu(sm),
        "fus": last_valid_lengths_cpu(vm | sm),
    }
    return out


def compute_accum_window_len(step_idx: int, total_batches: int, grad_accum: int) -> int:
    """Return actual number of micro-batches in the accumulation window containing ``step_idx``."""
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if total_batches < 1:
        raise ValueError(f"total_batches must be >= 1, got {total_batches}")
    if step_idx < 0 or step_idx >= total_batches:
        raise ValueError(f"step_idx={step_idx} out of range [0, {total_batches})")
    group_start = (step_idx // grad_accum) * grad_accum
    return min(grad_accum, total_batches - group_start)


def _detect_amp_overflow(scaler: Any, opt: Any) -> bool:
    if not scaler.is_enabled():
        return False
    found_inf_fn = getattr(scaler, "_found_inf_per_device", None)
    if callable(found_inf_fn):
        try:
            per_dev = found_inf_fn(opt)
            if per_dev:
                return any(bool(v.item() != 0.0) for v in per_dev.values())
        except Exception:
            pass
    return False


def step_optimizer_and_scheduler(
    *,
    model: Any,
    opt: Any,
    sched: Any,
    scaler: Any,
    max_norm: float = 1.0,
) -> tuple[bool, bool]:
    """Unscale, clip, step optimizer, update scaler, and advance scheduler iff step succeeded."""
    import torch

    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    overflowed = _detect_amp_overflow(scaler, opt)
    old_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
    scaler.step(opt)
    scaler.update()
    if scaler.is_enabled() and not overflowed and scaler.get_scale() < old_scale:
        overflowed = True
    opt.zero_grad(set_to_none=True)
    if overflowed:
        return False, True
    if sched is not None:
        sched.step()
    return True, False
