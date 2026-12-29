"""R3-H1: VIDENTRA-VCMR-TVR v4 — Local-Windowed Packed Continuous-Offset Grounder.

Unifies sharp local-windowed backbone localization (win_size=5, rel-PE, AffineDropPath,
NetVLAD sigmoid MoE, packed 2-layer start/end BiGRUs, pure Shared-Norm CE) with VIDENTRA's
Round-Edge + 3-clip neighborhood continuous offset head and type-masked unimodal losses,
removing the heavy 2D span head to unlock n_neg=10 at <3.0 GiB VRAM and ~3x faster training.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from videntra.benchmarks.tvr.model_vcmr_v3 import (
    CLIP_LEN,
    compute_modality_loss_masks,
    compute_neighborhood_offset_loss,
)


class _AffineDropPath(nn.Module):
    """Stochastic depth with per-channel learnable affine scale on `(B, T, D)`."""

    def __init__(self, d_model: int, drop_prob: float = 0.1, scale_init: float = 0.1) -> None:
        super().__init__()
        self.scale = nn.Parameter(float(scale_init) * torch.ones((1, 1, int(d_model))))
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return self.scale * x
        keep_prob = 1.0 - self.drop_prob
        mask = (keep_prob + torch.rand((x.size(0), 1, 1), dtype=x.dtype, device=x.device)).floor_() / keep_prob
        return self.scale * x * mask


class _LocalWindowSelfAttn(nn.Module):
    """Windowed local self-attention (`|i - j| <= win_size // 2`) with learned relative PE."""

    def __init__(self, d_model: int, nhead: int, win_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % nhead == 0
        assert win_size >= 1 and win_size % 2 == 1
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = d_model // nhead
        self.win_size = int(win_size)
        self.half_w = self.win_size // 2

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(dropout)
        self.attn_drop_p = float(dropout)
        self.rel_pe = nn.Parameter(torch.zeros((1, self.nhead, self.win_size)))
        nn.init.trunc_normal_(self.rel_pe, std=math.sqrt(2.0 / d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bs, t_len, _ = x.shape
        qkv = self.qkv(x).view(bs, t_len, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        pos = torch.arange(t_len, device=x.device, dtype=torch.long)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # (T, T)
        in_win = diff.abs() <= self.half_w
        rel_idx = diff.clamp(-self.half_w, self.half_w) + self.half_w
        rel_bias = self.rel_pe[:, :, rel_idx]  # (1, H, T, T)

        # Keep self-loop (i, i) finite on padded query rows so softmax never yields NaN,
        # then zero padded outputs cleanly after projection.
        eye = torch.eye(t_len, device=x.device, dtype=torch.bool)
        valid_kv = (in_win.view(1, 1, t_len, t_len) & mask.bool().view(bs, 1, 1, t_len)) | eye.view(1, 1, t_len, t_len)
        neg_fill = torch.tensor(-1e4, dtype=q.dtype, device=x.device)
        attn_bias = torch.where(valid_kv, rel_bias.to(dtype=q.dtype), neg_fill)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.attn_drop_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(bs, t_len, self.d_model)
        return self.proj_drop(self.out_proj(out)) * mask.unsqueeze(-1).to(dtype=out.dtype)


class _WindowedCrossModalBlockV4(nn.Module):
    """Pre-LN Local Windowed Self-Attn + Query Cross-Attn + FFN with AffineDropPath."""

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        win_size: int = 5,
        dropout: float = 0.1,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.local_attn = _LocalWindowSelfAttn(d_model, nhead, win_size=win_size, dropout=dropout)
        self.dp1 = _AffineDropPath(d_model, drop_prob=drop_path)

        self.norm2 = nn.LayerNorm(d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dp2 = _AffineDropPath(d_model, drop_prob=drop_path)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.dp3 = _AffineDropPath(d_model, drop_prob=drop_path)

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        q: torch.Tensor,
        q_mask: torch.Tensor,
    ) -> torch.Tensor:
        has_q = q_mask.any(dim=1)
        safe_qm = q_mask.clone()
        safe_qm[~has_q, 0] = True

        x = x + self.dp1(self.local_attn(self.norm1(x), x_mask))
        ca, _ = self.cross_attn(
            self.norm2(x),
            self.norm_q(q),
            self.norm_q(q),
            key_padding_mask=~safe_qm,
            need_weights=False,
        )
        x = x + self.dp2(ca)
        x = x + self.dp3(self.ffn(self.norm3(x)))
        return x * x_mask.unsqueeze(-1).to(dtype=x.dtype)


class _MaskedNetVLAD(nn.Module):
    """Mask-aware NetVLAD pooling over variable-length query tokens."""

    def __init__(self, feature_size: int = 384, cluster_size: int = 16) -> None:
        super().__init__()
        self.feature_size = int(feature_size)
        self.cluster_size = int(cluster_size)
        self.clusters = nn.Parameter((1.0 / math.sqrt(feature_size)) * torch.randn(feature_size, cluster_size))
        self.clusters2 = nn.Parameter((1.0 / math.sqrt(feature_size)) * torch.randn(1, feature_size, cluster_size))
        self.norm = nn.LayerNorm(cluster_size)
        self.out_dim = self.cluster_size * self.feature_size
        self.out_norm = nn.LayerNorm(self.out_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bs = x.size(0)
        m_f = mask.unsqueeze(-1).to(dtype=x.dtype)
        x_m = x * m_f
        assign = self.norm(torch.matmul(x_m, self.clusters))
        assign = F.softmax(assign.float(), dim=-1).to(dtype=x.dtype) * m_f  # (B, L, K)
        a_sum = assign.sum(dim=1, keepdim=True)  # (B, 1, K)
        a = a_sum * self.clusters2  # (B, D, K)
        vlad = torch.matmul(assign.transpose(1, 2), x_m).transpose(1, 2) - a  # (B, D, K)
        vlad = F.normalize(vlad.float(), dim=1).reshape(bs, self.out_dim)
        return self.out_norm(vlad)


class _PackedBoundaryOffsetHead(nn.Module):
    """Separate packed start/end BiGRUs + ConvSE scorers + continuous sub-clip offset heads."""

    def __init__(self, d_model: int = 384, dropout: float = 0.1, gru_layers: int = 1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.gru_layers = int(gru_layers)
        gru_drop = float(dropout) if self.gru_layers > 1 else 0.0
        self.st_gru = nn.GRU(d_model, d_model // 2, num_layers=self.gru_layers, batch_first=True, bidirectional=True, dropout=gru_drop)
        self.ed_gru = nn.GRU(d_model, d_model // 2, num_layers=self.gru_layers, batch_first=True, bidirectional=True, dropout=gru_drop)

        self.st_score = nn.Sequential(
            nn.Conv1d(d_model, 128, kernel_size=5, padding=2, bias=False),
            nn.ReLU(),
            nn.Conv1d(128, 1, kernel_size=1),
        )
        self.ed_score = nn.Sequential(
            nn.Conv1d(d_model, 128, kernel_size=5, padding=2, bias=False),
            nn.ReLU(),
            nn.Conv1d(128, 1, kernel_size=1),
        )

        self.off_st_head = nn.Sequential(
            nn.Conv1d(d_model, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 1, kernel_size=1),
        )
        self.off_ed_head = nn.Sequential(
            nn.Conv1d(d_model, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 1, kernel_size=1),
        )

    @staticmethod
    def _run_packed_gru(gru: nn.GRU, x: torch.Tensor, lengths_cpu: torch.Tensor, total_len: int) -> torch.Tensor:
        packed = pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
        packed_out, _ = gru(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=total_len)
        return out

    def forward(
        self,
        z: torch.Tensor,
        mask: torch.Tensor,
        *,
        compute_offset: bool = True,
        lengths_cpu: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n_seq, t_len, _ = z.shape
        m_f = mask.unsqueeze(-1).to(dtype=z.dtype)
        z_masked = z * m_f

        # Prefer precomputed CPU lengths to avoid CUDA->CPU synchronization stalls
        if lengths_cpu is None:
            t_pos = torch.arange(1, t_len + 1, device=z.device, dtype=torch.long).unsqueeze(0)
            len_cpu = (mask.long() * t_pos).max(dim=1).values.clamp(min=1).cpu()
        else:
            len_cpu = lengths_cpu.to(device="cpu", dtype=torch.long).clamp(min=1, max=t_len)

        h_st = self._run_packed_gru(self.st_gru, z_masked, len_cpu, t_len) * m_f
        h_ed = self._run_packed_gru(self.ed_gru, z_masked, len_cpu, t_len) * m_f

        b_st = self.st_score(h_st.transpose(1, 2)).squeeze(1).float().masked_fill(~mask, -1e4)
        b_ed = self.ed_score(h_ed.transpose(1, 2)).squeeze(1).float().masked_fill(~mask, -1e4)

        out: dict[str, torch.Tensor] = {"b_st": b_st, "b_ed": b_ed}
        if compute_offset:
            dst = 0.75 * torch.tanh(self.off_st_head(h_st.transpose(1, 2)).squeeze(1).float())
            ded = 0.75 * torch.tanh(self.off_ed_head(h_ed.transpose(1, 2)).squeeze(1).float())
            out["delta_st"] = dst * mask.float()
            out["delta_ed"] = ded * mask.float()
        return out


class VIDENTRAVCMRStage2V4(nn.Module):
    """VIDENTRA-VCMR-TVR v4 (`d_model=384`, `nhead=8`, `win=5`, NetVLAD sigmoid MoE, Packed BiGRU)."""

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        win_size: int = 5,
        max_ctx_len: int = 100,
        max_desc_len: int = 30,
        max_pred_l: int = 36,
        vlad_clusters: int = 16,
        gru_layers: int = 1,
        dropout: float = 0.1,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_ctx_len = int(max_ctx_len)
        self.max_desc_len = int(max_desc_len)
        self.max_pred_l = int(max_pred_l)

        self.v_in_norm = nn.LayerNorm(4352)
        self.s_in_norm = nn.LayerNorm(768)
        self.q_in_norm = nn.LayerNorm(768)

        self.v_proj = nn.Linear(4352, d_model)
        self.s_proj = nn.Linear(768, d_model)
        self.q_proj = nn.Linear(768, d_model)

        self.pos_emb = nn.Embedding(max_ctx_len, d_model)
        self.type_emb = nn.Embedding(2, d_model)  # 0=visual, 1=text/sub/query
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.type_emb.weight, mean=0.0, std=0.02)

        self.v_ln = nn.LayerNorm(d_model)
        self.s_ln = nn.LayerNorm(d_model)
        self.q_ln = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)

        q_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.q_encoder = nn.TransformerEncoder(q_layer, num_layers=1, enable_nested_tensor=False)

        self.v_blocks = nn.ModuleList(
            [_WindowedCrossModalBlockV4(d_model, nhead, win_size=win_size, dropout=dropout, drop_path=drop_path) for _ in range(2)]
        )
        self.s_blocks = nn.ModuleList(
            [_WindowedCrossModalBlockV4(d_model, nhead, win_size=win_size, dropout=dropout, drop_path=drop_path) for _ in range(2)]
        )

        self.vlad_pool = _MaskedNetVLAD(d_model, cluster_size=vlad_clusters)
        self.moe_drop = nn.Dropout(dropout)
        self.moe_fc = nn.Linear(self.vlad_pool.out_dim, 2)

        self.fus_norm = nn.LayerNorm(d_model)
        self.shared_head = _PackedBoundaryOffsetHead(d_model=d_model, dropout=dropout, gru_layers=gru_layers)

    def encode_query(self, q_feat: torch.Tensor, q_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bs, l_q, _ = q_feat.shape
        has_q = q_mask.any(dim=1)
        safe_qm = q_mask.clone()
        safe_qm[~has_q, 0] = True
        t_id = torch.ones((bs, l_q), device=q_feat.device, dtype=torch.long)
        hq = self.in_drop(self.q_ln(self.q_proj(self.q_in_norm(q_feat)) + self.type_emb(t_id)))
        hq = self.q_encoder(hq, src_key_padding_mask=~safe_qm) * q_mask.unsqueeze(-1).to(dtype=hq.dtype)

        pooled = self.moe_drop(self.vlad_pool(hq, q_mask))
        gate = torch.sigmoid(self.moe_fc(pooled).float())
        return hq, gate

    def forward(
        self,
        q_feat: torch.Tensor,
        q_mask: torch.Tensor,
        v_feat: torch.Tensor,
        v_mask: torch.Tensor,
        s_feat: torch.Tensor,
        s_mask: torch.Tensor,
        *,
        lengths_cpu: Mapping[str, torch.Tensor] | None = None,
        eval_only: bool = False,
    ) -> dict[str, Any]:
        bs, m_cand, t_len, _ = v_feat.shape
        n_bm = bs * m_cand

        hq, gate = self.encode_query(q_feat, q_mask)
        hq_exp = hq.unsqueeze(1).expand(bs, m_cand, -1, -1).reshape(n_bm, hq.size(1), self.d_model)
        qm_exp = q_mask.unsqueeze(1).expand(bs, m_cand, -1).reshape(n_bm, q_mask.size(1))

        vf = v_feat.reshape(n_bm, t_len, 4352)
        vm = v_mask.reshape(n_bm, t_len)
        sf = s_feat.reshape(n_bm, t_len, 768)
        sm = s_mask.reshape(n_bm, t_len)

        pos = torch.arange(t_len, device=v_feat.device, dtype=torch.long).unsqueeze(0).expand(n_bm, -1)
        pos_e = self.pos_emb(pos)
        v_te = self.type_emb(torch.zeros((n_bm, t_len), device=v_feat.device, dtype=torch.long))
        s_te = self.type_emb(torch.ones((n_bm, t_len), device=v_feat.device, dtype=torch.long))

        zv = self.in_drop(self.v_ln(self.v_proj(self.v_in_norm(vf)) + pos_e + v_te)) * vm.unsqueeze(-1).to(dtype=hq.dtype)
        zs = self.in_drop(self.s_ln(self.s_proj(self.s_in_norm(sf)) + pos_e + s_te)) * sm.unsqueeze(-1).to(dtype=hq.dtype)

        for blk in self.v_blocks:
            zv = blk(zv, vm, hq_exp, qm_exp)
        for blk in self.s_blocks:
            zs = blk(zs, sm, hq_exp, qm_exp)

        w_v = gate[:, 0].unsqueeze(1).expand(bs, m_cand).reshape(n_bm, 1, 1).to(dtype=zv.dtype)
        w_s = gate[:, 1].unsqueeze(1).expand(bs, m_cand).reshape(n_bm, 1, 1).to(dtype=zv.dtype)
        z_raw = w_v * zv + w_s * zs

        both = vm & sm
        only_v = vm & (~sm)
        only_s = (~vm) & sm
        z_fus = torch.zeros_like(zv)
        z_fus = torch.where(both.unsqueeze(-1), z_raw, z_fus)
        z_fus = torch.where(only_v.unsqueeze(-1), zv, z_fus)
        z_fus = torch.where(only_s.unsqueeze(-1), zs, z_fus)
        fus_mask = vm | sm
        z_fus = self.fus_norm(z_fus) * fus_mask.unsqueeze(-1).to(dtype=z_fus.dtype)

        l_fus = lengths_cpu.get("fus") if lengths_cpu is not None else None
        fus_out = self.shared_head(z_fus, fus_mask, compute_offset=True, lengths_cpu=l_fus)
        out: dict[str, Any] = {
            "fus": fus_out,
            "gate": gate,
            "fus_mask": fus_mask.reshape(bs, m_cand, t_len),
        }
        if not eval_only:
            l_vis = lengths_cpu.get("vis") if lengths_cpu is not None else None
            l_sub = lengths_cpu.get("sub") if lengths_cpu is not None else None
            out["vis"] = self.shared_head(zv, vm, compute_offset=False, lengths_cpu=l_vis)
            out["sub"] = self.shared_head(zs, sm, compute_offset=False, lengths_cpu=l_sub)
        return out


def _shared_norm_1hot_ce(
    b_st: torch.Tensor,
    b_ed: torch.Tensor,
    i_s: torch.Tensor,
    i_e: torch.Tensor,
    bs: int,
    m_cand: int,
    t_len: int,
    *,
    row_mask: torch.Tensor | None = None,
    pos_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    device = b_st.device
    b_idx = torch.arange(bs, device=device, dtype=torch.long)
    eff_rows = row_mask

    st_logits = b_st.reshape(bs, m_cand * t_len)
    ed_logits = b_ed.reshape(bs, m_cand * t_len)
    if pos_valid_mask is not None:
        target_ok = pos_valid_mask[b_idx, i_s] & pos_valid_mask[b_idx, i_e]
        eff_rows = target_ok if eff_rows is None else (eff_rows & target_ok)

    if eff_rows is None:
        return F.cross_entropy(st_logits, i_s) + F.cross_entropy(ed_logits, i_e)

    # Branchless masked CE (zero CUDA->CPU sync, exact match when eff_rows is all False -> 0.0)
    l_vec = F.cross_entropy(st_logits, i_s, reduction="none") + F.cross_entropy(ed_logits, i_e, reduction="none")
    mask_f = eff_rows.to(dtype=l_vec.dtype)
    return (l_vec * mask_f).sum() / mask_f.sum().clamp(min=1.0)


def compute_vcmr_losses_v4(
    model: VIDENTRAVCMRStage2V4,
    out: Mapping[str, Any],
    batch: Mapping[str, torch.Tensor],
    *,
    offset_weight: float = 0.35,
    sync_scalars: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Clean non-conflicting v4 loss: L_bnd (1-hot Shared-Norm CE) + 0.35 * L_off."""
    v_mask = batch["v_mask"]
    bs, m_cand, t_len = v_mask.shape
    i_s, i_e = batch["i_s"], batch["i_e"]

    fus, vis, sub = out["fus"], out["vis"], out["sub"]
    l_fus = _shared_norm_1hot_ce(fus["b_st"], fus["b_ed"], i_s, i_e, bs, m_cand, t_len)
    l_vis = _shared_norm_1hot_ce(
        vis["b_st"], vis["b_ed"], i_s, i_e, bs, m_cand, t_len,
        row_mask=batch.get("use_vis"), pos_valid_mask=v_mask[:, 0, :],
    )
    l_sub = _shared_norm_1hot_ce(
        sub["b_st"], sub["b_ed"], i_s, i_e, bs, m_cand, t_len,
        row_mask=batch["use_sub"], pos_valid_mask=batch["s_mask"][:, 0, :],
    )
    l_bnd = l_fus + 0.5 * (l_vis + l_sub)

    dst_0 = fus["delta_st"].reshape(bs, m_cand, t_len)[:, 0, :]
    ded_0 = fus["delta_ed"].reshape(bs, m_cand, t_len)[:, 0, :]
    l_off = compute_neighborhood_offset_loss(
        dst_0, ded_0, v_mask[:, 0, :], i_s, i_e, batch["st"], batch["ed"], batch["dur"]
    )
    total = l_bnd + float(offset_weight) * l_off
    scalars = {
        "total": total.detach(),
        "bnd": l_bnd.detach(),
        "bnd_fus": l_fus.detach(),
        "bnd_vis": l_vis.detach(),
        "bnd_sub": l_sub.detach(),
        "off": l_off.detach(),
    }
    if sync_scalars:
        return total, {k: float(v.item()) for k, v in scalars.items()}
    return total, scalars


def decode_vcmr_v4_spans(
    *,
    b_st: torch.Tensor,          # (K, T)
    b_ed: torch.Tensor,          # (K, T)
    delta_st: torch.Tensor,      # (K, T)
    delta_ed: torch.Tensor,      # (K, T)
    valid_mask: torch.Tensor,    # (K, T) bool
    vr_scores: np.ndarray,       # (K,)
    vid_names: Sequence[str],    # len K
    vid_durs: Sequence[float],   # len K
    alpha_vr: float = 2.0,
    tau_vr: float = 1.0,
    max_pred_l: int = 36,
    per_video_top_m: int = 40,
    normalize_vr_scores: bool = True,
) -> list[tuple[str, float, float, float]]:
    """Decode DeMUL-exact log-prob span candidates `(vid, ts, te, score)` for zero-starvation NMS."""
    k_cand, t_len = b_st.shape
    if k_cand == 0 or t_len == 0:
        return []

    max_l = min(int(max_pred_l), t_len)
    lp_st = F.log_softmax(b_st.float().reshape(-1), dim=-1).reshape(k_cand, t_len)
    lp_ed = F.log_softmax(b_ed.float().reshape(-1), dim=-1).reshape(k_cand, t_len)

    vr_t = torch.as_tensor(vr_scores, dtype=torch.float32, device=b_st.device)
    if normalize_vr_scores:
        vr_std = vr_t.std(unbiased=False).clamp(min=1e-6)
        vr_t = (vr_t - vr_t.mean()) / vr_std
    lp_vr = F.log_softmax(vr_t / max(1e-4, float(tau_vr)), dim=-1)

    s_idx = torch.arange(t_len, device=b_st.device).unsqueeze(1)
    l_idx = torch.arange(max_l, device=b_st.device).unsqueeze(0)
    e_idx = s_idx + l_idx
    in_bounds = e_idx < t_len
    e_clamped = e_idx.clamp(max=t_len - 1)

    span_valid = valid_mask.unsqueeze(2) & valid_mask[:, e_clamped] & in_bounds.unsqueeze(0)
    lp_ed_span = lp_ed[:, e_clamped]  # (K, T, L)
    scores = lp_st.unsqueeze(2) + lp_ed_span + float(alpha_vr) * lp_vr.view(k_cand, 1, 1)
    scores = scores.masked_fill(~span_valid, -1e4)

    flat = scores.reshape(k_cand, t_len * max_l)
    m_keep = min(int(per_video_top_m), flat.size(1))
    top_sc, top_fi = torch.topk(flat, k=m_keep, dim=-1)

    top_sc_np = top_sc.cpu().numpy()
    top_fi_np = top_fi.cpu().numpy()
    dst_np = delta_st.float().cpu().numpy()
    ded_np = delta_ed.float().cpu().numpy()

    cands: list[tuple[str, float, float, float]] = []
    for mi in range(k_cand):
        vn = str(vid_names[mi])
        dur_v = float(vid_durs[mi])
        for sc, fi in zip(top_sc_np[mi], top_fi_np[mi]):
            if sc <= -1e3:
                continue
            s_i, l_i = divmod(int(fi), max_l)
            e_i = s_i + l_i
            ts_s = max(0.0, min(dur_v, s_i * CLIP_LEN + float(dst_np[mi, s_i])))
            te_s = max(ts_s + 0.25, min(dur_v, (e_i + 1) * CLIP_LEN + float(ded_np[mi, e_i])))
            cands.append((vn, ts_s, te_s, float(sc)))
    return cands
