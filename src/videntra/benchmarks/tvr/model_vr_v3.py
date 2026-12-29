"""R2-H1: VIDENTRA-VR-TVR v3 — Intra-Video V<->S Cross-Attention, Multi-Scale MaxSim & FrameCL.

Addresses the 5 verified Stage-1 VR bottlenecks:
1) True non-zero subtitle masking (`s_feat.abs().sum(-1) > 1e-3`)
2) Intra-video bidirectional cross-attention (`V<->S`) with clean self-attn fallback when `~has_s`
3) Multi-scale contiguous clip bank (`k in {1, 3, 5, 9}`) with MaxSim + LogSumExp pooling
4) Type-masked unimodal InfoNCE (zero gradient leakage from `v`-only queries into subtitle stream)
5) Moment-level FrameCL using `[st, ed]` + auxiliary 3-class query modality router
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_nonzero_sub_mask(
    s_feat: torch.Tensor,
    s_mask: torch.Tensor | None = None,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Mask out zero-padded subtitle clips (`||s_t||_1 <= eps`)."""
    nz = s_feat.abs().sum(dim=-1) > float(eps)
    if s_mask is not None:
        return s_mask.bool() & nz
    return nz


class _AttentivePool(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        has_valid = mask.any(dim=1)
        safe_mask = mask.clone()
        safe_mask[~has_valid, 0] = True
        logits = self.proj(x).squeeze(-1).masked_fill(~safe_mask, -1e4)
        w = torch.softmax(logits.float(), dim=-1).to(dtype=x.dtype)
        return torch.sum(x * w.unsqueeze(-1), dim=1)


class _UnimodalEncoderV3(nn.Module):
    """Input norm/proj + positional embedding + Conv1d(k=5) + 1-layer Transformer."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 512,
        max_len: int = 100,
        nhead: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.conv_norm = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)

    def forward(self, feat: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bs, seq_l, _ = feat.shape
        has_content = mask.any(dim=1)
        safe_mask = mask.clone()
        safe_mask[~has_content, 0] = True

        pos = torch.arange(seq_l, device=feat.device, dtype=torch.long).unsqueeze(0).expand(bs, -1)
        h = self.in_proj(self.in_norm(feat)) + self.pos_emb(pos)
        m_f = safe_mask.unsqueeze(-1).to(dtype=h.dtype)
        h_conv = F.gelu(self.conv((h * m_f).transpose(1, 2)).transpose(1, 2))
        h = self.conv_norm(h + h_conv) * m_f
        h = self.encoder(h, src_key_padding_mask=~safe_mask)
        h = h * mask.unsqueeze(-1).to(dtype=h.dtype)
        return h, has_content


class _IntraCrossBlockV3(nn.Module):
    """Bidirectional intra-video cross-attention (`V<->S`) with clean `V<-V` fallback when `~has_s`."""

    def __init__(self, d_model: int = 512, nhead: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.v_norm_q = nn.LayerNorm(d_model)
        self.s_norm_kv = nn.LayerNorm(d_model)
        self.v_cross = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.v_self_fallback = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.v_drop = nn.Dropout(dropout)
        self.v_ffn_norm = nn.LayerNorm(d_model)
        self.v_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

        self.s_norm_q = nn.LayerNorm(d_model)
        self.v_norm_kv = nn.LayerNorm(d_model)
        self.s_cross = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.s_drop = nn.Dropout(dropout)
        self.s_ffn_norm = nn.LayerNorm(d_model)
        self.s_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        hv: torch.Tensor,
        vm: torch.Tensor,
        has_v: torch.Tensor,
        hs: torch.Tensor,
        sm: torch.Tensor,
        has_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        safe_vm = vm.clone()
        safe_vm[~has_v, 0] = True
        safe_sm = sm.clone()
        safe_sm[~has_s, 0] = True

        # Visual <- Subtitle cross-attention (with pure self-attn fallback where has_s == False)
        hv_q = self.v_norm_q(hv)
        hs_kv = self.s_norm_kv(hs)
        v_ca, _ = self.v_cross(hv_q, hs_kv, hs_kv, key_padding_mask=~safe_sm, need_weights=False)
        v_sa, _ = self.v_self_fallback(hv_q, hv_q, hv_q, key_padding_mask=~safe_vm, need_weights=False)
        v_attn = torch.where(has_s.view(-1, 1, 1), v_ca, v_sa)
        hv2 = hv + self.v_drop(v_attn)
        hv2 = (hv2 + self.v_ffn(self.v_ffn_norm(hv2))) * vm.unsqueeze(-1).to(dtype=hv2.dtype)

        # Subtitle <- Visual cross-attention (zeroed out on padded/empty sub positions)
        hs_q = self.s_norm_q(hs)
        hv_kv = self.v_norm_kv(hv)
        s_ca, _ = self.s_cross(hs_q, hv_kv, hv_kv, key_padding_mask=~safe_vm, need_weights=False)
        hs2 = hs + self.s_drop(s_ca)
        hs2 = (hs2 + self.s_ffn(self.s_ffn_norm(hs2))) * sm.unsqueeze(-1).to(dtype=hs2.dtype)
        return hv2, hs2


def build_multiscale_clips(
    h: torch.Tensor,
    mask: torch.Tensor,
    clip_scales: tuple[int, ...] = (1, 3, 5, 9),
    *,
    require_full_window: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build L2-normalized contiguous multi-scale clip bank across scales `k in clip_scales`."""
    bs, seq_l, _ = h.shape
    m_f = mask.unsqueeze(-1).to(dtype=h.dtype)
    h_masked = h * m_f

    clips_list: list[torch.Tensor] = []
    masks_list: list[torch.Tensor] = []
    for k in clip_scales:
        k_int = int(k)
        if k_int <= 0 or k_int > seq_l:
            continue
        if k_int == 1:
            c_k = F.normalize(h_masked, dim=-1) * m_f
            m_k = mask
        else:
            stride = max(1, k_int // 2)
            cnt = F.avg_pool1d(mask.unsqueeze(1).float(), kernel_size=k_int, stride=stride) * float(k_int)
            h_sum = F.avg_pool1d(h_masked.transpose(1, 2).float(), kernel_size=k_int, stride=stride) * float(k_int)
            h_mean = (h_sum / cnt.clamp(min=1.0)).transpose(1, 2).to(dtype=h.dtype)
            thr = float(k_int) - 0.5 if require_full_window else 0.5
            m_k = cnt.squeeze(1) >= thr
            c_k = F.normalize(h_mean, dim=-1) * m_k.unsqueeze(-1).to(dtype=h.dtype)
        clips_list.append(c_k)
        masks_list.append(m_k)

    if not clips_list:
        return F.normalize(h_masked, dim=-1) * m_f, mask
    return torch.cat(clips_list, dim=1), torch.cat(masks_list, dim=1)


class VIDENTRAVRStage1V3(nn.Module):
    """VIDENTRA-VR-TVR v3 (`d_model=512`, `nhead=8`, `V<->S`, Multi-Scale MaxSim + LSE)."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        max_ctx_len: int = 100,
        max_desc_len: int = 30,
        clip_scales: tuple[int, ...] = (1, 3, 5, 9),
        tau_pool: float = 0.1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.clip_scales = tuple(int(k) for k in clip_scales)
        self.tau_pool = float(tau_pool)

        self.q_in_norm = nn.LayerNorm(768)
        self.q_in_proj = nn.Sequential(nn.Linear(768, d_model), nn.GELU(), nn.Dropout(dropout))
        self.q_pos = nn.Embedding(max_desc_len, d_model)
        q_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.q_encoder = nn.TransformerEncoder(q_layer, num_layers=2, enable_nested_tensor=False)
        self.q_pool = _AttentivePool(d_model)
        self.q_pool_v = _AttentivePool(d_model)
        self.q_pool_s = _AttentivePool(d_model)
        self.q_v_proj = nn.Linear(d_model, d_model)
        self.q_s_proj = nn.Linear(d_model, d_model)
        self.type_router = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

        self.vis_enc = _UnimodalEncoderV3(4352, d_model=d_model, max_len=max_ctx_len, nhead=nhead, dropout=dropout)
        self.sub_enc = _UnimodalEncoderV3(768, d_model=d_model, max_len=max_ctx_len, nhead=nhead, dropout=dropout)
        self.intra_cross = _IntraCrossBlockV3(d_model=d_model, nhead=nhead, dropout=dropout)
        self.v_clip_proj = nn.Linear(d_model, d_model)
        self.s_clip_proj = nn.Linear(d_model, d_model)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.logit_scale_v = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.logit_scale_s = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_query(self, q_feat: torch.Tensor, q_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        bs, seq_l, _ = q_feat.shape
        has_q = q_mask.any(dim=1)
        safe_qm = q_mask.clone()
        safe_qm[~has_q, 0] = True
        pos = torch.arange(seq_l, device=q_feat.device, dtype=torch.long).unsqueeze(0).expand(bs, -1)
        hq = self.q_in_proj(self.q_in_norm(q_feat)) + self.q_pos(pos)
        hq = self.q_encoder(hq, src_key_padding_mask=~safe_qm)

        qp = self.q_pool(hq, safe_qm)
        qv = F.normalize(self.q_v_proj(self.q_pool_v(hq, safe_qm)), dim=-1)
        qs = F.normalize(self.q_s_proj(self.q_pool_s(hq, safe_qm)), dim=-1)
        type_logits = self.type_router(qp).float()
        gate = torch.sigmoid(self.gate_mlp(qp).float())
        return {
            "q_v": qv,
            "q_s": qs,
            "type_logits": type_logits,
            "p_type": torch.softmax(type_logits, dim=-1),
            "gate": gate,
        }

    def encode_video(
        self,
        v_feat: torch.Tensor,
        v_mask: torch.Tensor,
        s_feat: torch.Tensor,
        s_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        sm = compute_nonzero_sub_mask(s_feat, s_mask)
        hv1, has_v = self.vis_enc(v_feat, v_mask)
        hs1, has_s = self.sub_enc(s_feat, sm)
        hv2, hs2 = self.intra_cross(hv1, v_mask, has_v, hs1, sm, has_s)

        hv_proj = self.v_clip_proj(hv2)
        hs_proj = self.s_clip_proj(hs2)
        v_clips, cv_mask = build_multiscale_clips(hv_proj, v_mask, self.clip_scales, require_full_window=True)
        s_clips, cs_mask = build_multiscale_clips(hs_proj, sm, self.clip_scales, require_full_window=False)

        return {
            "hv2": F.normalize(hv_proj, dim=-1),
            "hs2": F.normalize(hs_proj, dim=-1),
            "v_clips": v_clips,
            "cv_mask": cv_mask,
            "v_mask": v_mask,
            "has_v": has_v,
            "s_clips": s_clips,
            "cs_mask": cs_mask,
            "s_mask": sm,
            "has_s": has_s,
        }

    def _max_lse_chunk(
        self,
        q_vec: torch.Tensor,
        clips: torch.Tensor,
        c_mask: torch.Tensor,
    ) -> torch.Tensor:
        b_q = q_vec.size(0)
        b_v, t_ms, d = clips.shape
        sim_flat = q_vec.float() @ clips.reshape(b_v * t_ms, d).float().T
        sim = sim_flat.view(b_q, b_v, t_ms)
        has_any = c_mask.any(dim=1)
        safe_cm = c_mask.clone()
        safe_cm[~has_any, 0] = True
        sim_masked = sim.masked_fill(~safe_cm.unsqueeze(0), -1e4)
        s_max = sim_masked.max(dim=-1).values
        n_valid = safe_cm.sum(dim=-1).clamp(min=1).float().unsqueeze(0)
        s_lme = self.tau_pool * (torch.logsumexp(sim_masked / self.tau_pool, dim=-1) - torch.log(n_valid))
        return 0.5 * s_max + 0.5 * s_lme

    def score_pair_matrix(
        self,
        q_enc: Mapping[str, torch.Tensor],
        v_enc: Mapping[str, torch.Tensor],
        *,
        video_chunk: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_v = int(v_enc["v_clips"].size(0))
        chunk = n_v if (video_chunk is None or video_chunk >= n_v) else int(video_chunk)
        gate = q_enc["gate"].float()
        qv, qs = q_enc["q_v"], q_enc["q_s"]
        dev = qv.device

        j_parts, v_parts, s_parts = [], [], []
        for st in range(0, n_v, chunk):
            ed = min(n_v, st + chunk)
            vc = v_enc["v_clips"][st:ed].to(dev, non_blocking=True)
            cvm = v_enc["cv_mask"][st:ed].to(dev, non_blocking=True)
            sc = v_enc["s_clips"][st:ed].to(dev, non_blocking=True)
            csm = v_enc["cs_mask"][st:ed].to(dev, non_blocking=True)
            hs = v_enc["has_s"][st:ed].to(dev, non_blocking=True)

            sv = self._max_lse_chunk(qv, vc, cvm)
            ss = self._max_lse_chunk(qs, sc, csm) * hs.float().unsqueeze(0)

            wv = gate[:, 0:1]
            ws = gate[:, 1:2] * hs.float().unsqueeze(0)
            sj = (wv * sv + ws * ss) / (wv + ws + 1e-6)
            j_parts.append(sj)
            v_parts.append(sv)
            s_parts.append(ss)

        if len(j_parts) == 1:
            return j_parts[0], v_parts[0], s_parts[0]
        return torch.cat(j_parts, dim=1), torch.cat(v_parts, dim=1), torch.cat(s_parts, dim=1)


def compute_framecl_loss(
    q_vec: torch.Tensor,  # (B, D) L2-normalized
    h_seq: torch.Tensor,  # (B, T, D) L2-normalized
    mask: torch.Tensor,   # (B, T) bool
    i_s: torch.Tensor,    # (B,) long
    i_e: torch.Tensor,    # (B,) long
    *,
    tau: float = 0.07,
    top_inter: int = 16,
) -> torch.Tensor:
    """Moment-level FrameCL pulling `q` to `[i_s, i_e]` vs intra-video background + inter-video top clips."""
    bs, t_len, _ = h_seq.shape
    device = q_vec.device
    if bs == 0:
        return q_vec.sum() * 0.0

    t_grid = torch.arange(t_len, device=device, dtype=torch.long).unsqueeze(0)
    in_span = (t_grid >= i_s.unsqueeze(1)) & (t_grid <= i_e.unsqueeze(1))
    pos_mask = in_span & mask
    # Fallback to all valid clips if span lies outside mask
    empty_pos = ~pos_mask.any(dim=1)
    if bool(empty_pos.any()):
        pos_mask = torch.where(empty_pos.unsqueeze(1), mask, pos_mask)

    pos_sum = (h_seq.float() * pos_mask.unsqueeze(-1).float()).sum(dim=1)
    c_pos = F.normalize(pos_sum / pos_mask.sum(dim=1, keepdim=True).clamp(min=1).float(), dim=-1)
    pos_sim = (q_vec.float() * c_pos).sum(dim=-1, keepdim=True)  # (B, 1)

    # All-pairs clip similarities: (B, B, T)
    all_clip_sim = torch.einsum("qd,vtd->qvt", q_vec.float(), h_seq.float())
    valid_clip = mask.unsqueeze(0).expand(bs, bs, t_len)

    eye = torch.eye(bs, device=device, dtype=torch.bool)
    intra_neg_mask = mask & (~in_span)  # (B, T)
    diag_sims = all_clip_sim[eye]  # (B, T)
    intra_logits = (diag_sims / float(tau)).masked_fill(~intra_neg_mask, -1e4)

    # Top-1 max clip similarity from each negative video j != i, then keep top_inter hardest
    other_sim = all_clip_sim.masked_fill(~valid_clip, -1e4).max(dim=-1).values  # (B, B)
    other_sim = other_sim.masked_fill(eye, -1e4)
    k_inter = min(int(top_inter), max(0, bs - 1))
    if k_inter > 0:
        inter_hard, _ = torch.topk(other_sim, k=k_inter, dim=-1)
        inter_logits = inter_hard / float(tau)
        neg_logits = torch.cat([intra_logits, inter_logits], dim=-1)
        has_neg = intra_neg_mask.any(dim=1) | torch.full((bs,), True, device=device, dtype=torch.bool)
    else:
        neg_logits = intra_logits
        has_neg = intra_neg_mask.any(dim=1)

    if not bool(has_neg.any()):
        return q_vec.sum() * 0.0

    pos_logit = pos_sim / float(tau)
    all_logits = torch.cat([pos_logit, neg_logits], dim=-1)
    l_vec = torch.logsumexp(all_logits, dim=-1) - pos_logit.squeeze(-1)
    return l_vec[has_neg].mean()


def _symmetric_infonce_with_hard_margin(
    sim: torch.Tensor,
    scale: torch.Tensor,
    *,
    margin: float = 0.15,
    top_k_hard: int = 5,
) -> torch.Tensor:
    bs = sim.size(0)
    if bs <= 1:
        return sim.sum() * 0.0
    labels = torch.arange(bs, device=sim.device, dtype=torch.long)
    logits = sim * scale
    l_ce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    eye = torch.eye(bs, device=sim.device, dtype=torch.bool)
    pos = torch.diag(sim)
    k_h = min(int(top_k_hard), bs - 1)
    neg_row = torch.topk(sim.masked_fill(eye, -1e4), k=k_h, dim=-1).values
    neg_col = torch.topk(sim.T.masked_fill(eye, -1e4), k=k_h, dim=-1).values
    l_hinge = 0.5 * (
        F.relu(float(margin) + neg_row - pos.unsqueeze(1)).mean()
        + F.relu(float(margin) + neg_col - pos.unsqueeze(1)).mean()
    )
    return l_ce + 0.5 * l_hinge


def compute_vr_v3_loss(
    model: VIDENTRAVRStage1V3,
    batch: Mapping[str, torch.Tensor],
    *,
    return_tensors: bool = False,
    sync_scalars: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]] | tuple[torch.Tensor, dict[str, Any], dict[str, torch.Tensor]]:
    """4-component VR v3 loss: L_vid + 0.3*L_uni (type-masked) + 0.4*L_frame + 0.15*L_type."""
    q_enc = model.encode_query(batch["q_feat"], batch["q_mask"])
    v_enc = model.encode_video(batch["v_feat"], batch["v_mask"], batch["s_feat"], batch["s_mask"])
    s_joint, s_v, s_s = model.score_pair_matrix(q_enc, v_enc)

    sc_j = model.logit_scale.exp().clamp(max=100.0)
    sc_v = model.logit_scale_v.exp().clamp(max=100.0)
    sc_s = model.logit_scale_s.exp().clamp(max=100.0)

    l_vid = _symmetric_infonce_with_hard_margin(s_joint, sc_j)

    q_type = batch["q_type"].long()  # 0=v, 1=t, 2=vt
    vis_mask = (q_type == 0) | (q_type == 2)
    if int(vis_mask.sum().item()) >= 2:
        sv_sub = s_v[vis_mask][:, vis_mask]
        vis_lbl = torch.arange(sv_sub.size(0), device=sv_sub.device, dtype=torch.long)
        l_vis = 0.5 * (F.cross_entropy(sv_sub * sc_v, vis_lbl) + F.cross_entropy((sv_sub * sc_v).T, vis_lbl))
    else:
        l_vis = s_v.sum() * 0.0

    sub_mask = ((q_type == 1) | (q_type == 2)) & v_enc["has_s"]
    if int(sub_mask.sum().item()) >= 2:
        ss_sub = s_s[sub_mask][:, sub_mask]
        sub_lbl = torch.arange(ss_sub.size(0), device=ss_sub.device, dtype=torch.long)
        l_sub = 0.5 * (F.cross_entropy(ss_sub * sc_s, sub_lbl) + F.cross_entropy((ss_sub * sc_s).T, sub_lbl))
    else:
        # Strictly zero dependence on non-(t/vt & has_s) samples
        l_sub = s_s.sum() * 0.0

    l_uni = 0.5 * (l_vis + l_sub)
    if int(vis_mask.sum().item()) >= 1:
        l_frame_vis = compute_framecl_loss(
            q_enc["q_v"][vis_mask],
            v_enc["hv2"][vis_mask],
            v_enc["v_mask"][vis_mask],
            batch["i_s"][vis_mask],
            batch["i_e"][vis_mask],
        )
    else:
        l_frame_vis = s_v.sum() * 0.0

    if int(sub_mask.sum().item()) >= 2:
        l_frame_sub = compute_framecl_loss(
            q_enc["q_s"][sub_mask],
            v_enc["hs2"][sub_mask],
            v_enc["s_mask"][sub_mask],
            batch["i_s"][sub_mask],
            batch["i_e"][sub_mask],
        )
    else:
        l_frame_sub = s_s.sum() * 0.0

    l_frame = l_frame_vis + 0.5 * l_frame_sub
    l_type = F.cross_entropy(q_enc["type_logits"], q_type)
    total = l_vid + 0.3 * l_uni + 0.4 * l_frame + 0.15 * l_type

    raw_scalars = {
        "loss": total.detach(),
        "l_vid": l_vid.detach(),
        "l_vis": l_vis.detach(),
        "l_sub": l_sub.detach(),
        "l_frame": l_frame.detach(),
        "l_type": l_type.detach(),
    }
    info: dict[str, Any] = (
        {k: float(v.item()) for k, v in raw_scalars.items()} if sync_scalars else raw_scalars
    )
    if return_tensors:
        return total, info, {
            "l_vid": l_vid,
            "l_vis": l_vis,
            "l_sub": l_sub,
            "l_frame": l_frame,
            "l_frame_vis": l_frame_vis,
            "l_frame_sub": l_frame_sub,
            "l_type": l_type,
        }
    return total, info
