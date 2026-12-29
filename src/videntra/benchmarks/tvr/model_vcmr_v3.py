"""R2-H3: VIDENTRA-VCMR-TVR v3 — Sigmoid MoE, Separate 2-Layer Start/End BiGRUs & Neighborhood Offset.

Upgrades Stage-2 v2 with 4 targeted fixes:
1) Strict `use_sub_loss = (type in ('t','vt')) and gt_sub_any` + `use_vis_loss = (type in ('v','vt'))`
2) Non-exclusive `torch.sigmoid` MoE gate + auxiliary 3-class query router
3) Separate 2-layer bidirectional start & end BiGRUs + relative-position local self-attention
4) 3-clip neighborhood-supervised continuous offset (`+-1` clips) + `1.5x` GIoU weight for `<4.5s`
   moments + chunked 2D span head (`span_chunk <= 32`) keeping peak VRAM `< 3.5 GiB`
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from videntra.benchmarks.tvr.common import _AttentivePool, _ConvSEBlock, _build_soft_gaussian_targets

CLIP_LEN = 1.5


def compute_modality_loss_masks(q_type: str, gt_sub_any: bool) -> tuple[bool, bool]:
    """Return `(use_vis_loss, use_sub_loss)` using strict AND for subtitles."""
    qt = str(q_type).strip().lower()
    use_vis = qt in ("v", "vt")
    use_sub = (qt in ("t", "vt")) and bool(gt_sub_any)
    return use_vis, use_sub


class _RelPosSelfAttn(nn.Module):
    """Multi-head self-attention with learned relative position bias (`|i - j| <= max_rel`)."""

    def __init__(self, d_model: int, nhead: int, max_rel: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = d_model // nhead
        self.max_rel = int(max_rel)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rel_bias = nn.Embedding(2 * max_rel + 1, nhead)
        self.dropout_p = float(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bs, t_len, _ = x.shape
        qkv = self.qkv(x).view(bs, t_len, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, T, D_h)

        pos = torch.arange(t_len, device=x.device, dtype=torch.long)
        rel = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(-self.max_rel, self.max_rel) + self.max_rel
        bias = self.rel_bias(rel).permute(2, 0, 1).unsqueeze(0).to(dtype=q.dtype)  # (1, H, T, T)

        key_pad = (~mask).view(bs, 1, 1, t_len)
        attn_bias = bias.masked_fill(key_pad, -1e4)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.dropout_p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(bs, t_len, self.d_model)
        return self.out_proj(out)


class _CrossModalBlockV3(nn.Module):
    """Pre-LN ConvSE + Relative-Position Self-Attention + Query Cross-Attention + FFN."""

    def __init__(self, d_model: int = 384, nhead: int = 6, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv_se = _ConvSEBlock(d_model, kernel_size=5, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = _RelPosSelfAttn(d_model, nhead, max_rel=16, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        q: torch.Tensor,
        q_mask: torch.Tensor,
    ) -> torch.Tensor:
        has_x = x_mask.any(dim=1)
        safe_xm = x_mask.clone()
        safe_xm[~has_x, 0] = True

        has_q = q_mask.any(dim=1)
        safe_qm = q_mask.clone()
        safe_qm[~has_q, 0] = True

        x = self.conv_se(x, safe_xm)
        x = x + self.drop1(self.self_attn(self.norm1(x), safe_xm))
        ca, _ = self.cross_attn(
            self.norm2(x), self.norm_q(q), self.norm_q(q), key_padding_mask=~safe_qm, need_weights=False
        )
        x = x + self.drop2(ca)
        x = x + self.ffn(self.norm3(x))
        return x * x_mask.unsqueeze(-1).to(dtype=x.dtype)


class _UnifiedGroundingHeadV3(nn.Module):
    """Separate 2-layer start/end BiGRUs, neighborhood offset heads, chunked 2D span head & v_match."""

    def __init__(
        self,
        d_model: int = 384,
        max_pred_l: int = 36,
        span_h: int = 128,
        span_chunk: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_pred_l = int(max_pred_l)
        self.span_h = int(span_h)
        self.span_chunk = int(span_chunk)

        self.st_gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.ed_gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.st_conv = _ConvSEBlock(d_model, kernel_size=5, dropout=dropout)
        self.ed_conv = _ConvSEBlock(d_model, kernel_size=5, dropout=dropout)
        self.st_proj = nn.Linear(d_model, 1)
        self.ed_proj = nn.Linear(d_model, 1)

        self.off_st_head = nn.Conv1d(d_model, 1, kernel_size=3, padding=1)
        self.off_ed_head = nn.Conv1d(d_model, 1, kernel_size=3, padding=1)

        self.span_proj_s = nn.Linear(d_model, self.span_h, bias=True)
        self.span_proj_e = nn.Linear(d_model, self.span_h, bias=False)
        self.span_proj_m = nn.Linear(d_model, self.span_h, bias=False)
        self.span_len_emb = nn.Embedding(max_pred_l, self.span_h)
        self.span_out = nn.Linear(self.span_h, 2)

        self.vid_pool = _AttentivePool(d_model)
        self.vid_head = nn.Sequential(
            nn.Linear(d_model * 2, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 1),
        )

    def forward(
        self,
        z: torch.Tensor,
        mask: torch.Tensor,
        *,
        compute_span: bool = True,
    ) -> dict[str, torch.Tensor]:
        n_seq, t_len, _ = z.shape
        m_f = mask.unsqueeze(-1).to(dtype=z.dtype)
        z_masked = z * m_f

        st_out, _ = self.st_gru(z_masked)
        ed_out, _ = self.ed_gru(z_masked)
        h_st = self.st_conv((st_out + z_masked) * m_f, mask)
        h_ed = self.ed_conv((ed_out + z_masked) * m_f, mask)
        h_fus = 0.5 * (h_st + h_ed)

        b_st = self.st_proj(h_st).squeeze(-1).float().masked_fill(~mask, -1e4)
        b_ed = self.ed_proj(h_ed).squeeze(-1).float().masked_fill(~mask, -1e4)

        delta_st = 0.75 * torch.tanh(self.off_st_head(h_st.transpose(1, 2)).transpose(1, 2).squeeze(-1).float())
        delta_ed = 0.75 * torch.tanh(self.off_ed_head(h_ed.transpose(1, 2)).transpose(1, 2).squeeze(-1).float())

        v_att = self.vid_pool(h_fus, mask)
        v_max = h_fus.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        v_max = torch.where(mask.any(dim=1, keepdim=True), v_max, torch.zeros_like(v_max))
        v_match = self.vid_head(torch.cat([v_att, v_max], dim=-1)).squeeze(-1).float()

        out: dict[str, torch.Tensor] = {
            "b_st": b_st,
            "b_ed": b_ed,
            "delta_st": delta_st,
            "delta_ed": delta_ed,
            "v_match": v_match,
        }

        if compute_span:
            max_l = min(self.max_pred_l, t_len)
            s_idx = torch.arange(t_len, device=z.device).unsqueeze(1)
            l_idx = torch.arange(max_l, device=z.device).unsqueeze(0)
            e_idx = s_idx + l_idx
            in_bounds = e_idx < t_len
            e_clamped = e_idx.clamp(max=t_len - 1)
            l_div = (l_idx + 1).unsqueeze(0).unsqueeze(-1).float()
            len_bias = self.span_len_emb(torch.arange(max_l, device=z.device, dtype=torch.long)).unsqueeze(0).unsqueeze(0)

            span_chunks: list[torch.Tensor] = []
            iou_chunks: list[torch.Tensor] = []
            valid_chunks: list[torch.Tensor] = []
            chunk = max(1, int(self.span_chunk))
            for st_c in range(0, n_seq, chunk):
                ed_c = min(n_seq, st_c + chunk)
                m_c = mask[st_c:ed_c]
                ps = self.span_proj_s(h_st[st_c:ed_c])
                pe = self.span_proj_e(h_ed[st_c:ed_c])
                pm = self.span_proj_m(h_fus[st_c:ed_c])

                csum = torch.zeros((ed_c - st_c, t_len + 1, pm.size(-1)), dtype=torch.float32, device=z.device)
                csum[:, 1:] = torch.cumsum(pm.float(), dim=1)
                pe_span = pe[:, e_clamped, :]
                pm_sum = csum[:, e_clamped + 1, :] - csum[:, s_idx.expand(t_len, max_l), :]
                pm_mean = (pm_sum / l_div).to(dtype=ps.dtype)

                h_span = F.gelu(ps.unsqueeze(2) + pe_span + pm_mean + len_bias.to(dtype=ps.dtype))
                span_scores = self.span_out(h_span).float()
                sv_c = m_c.unsqueeze(2) & m_c[:, e_clamped] & in_bounds.unsqueeze(0)
                span_chunks.append(span_scores[:, :, :, 0].masked_fill(~sv_c, -1e4))
                iou_chunks.append(span_scores[:, :, :, 1])
                valid_chunks.append(sv_c)

            out["span_logit"] = torch.cat(span_chunks, dim=0)
            out["iou_logit"] = torch.cat(iou_chunks, dim=0)
            out["span_valid"] = torch.cat(valid_chunks, dim=0)
        return out


class VIDENTRAVCMRStage2V3(nn.Module):
    """VIDENTRA-VCMR-TVR v3 Stage-2 Grounder (`d_model=384`, `nhead=6`, `<3.5 GiB` VRAM)."""

    def __init__(
        self,
        d_model: int = 384,
        max_ctx_len: int = 100,
        max_desc_len: int = 30,
        max_pred_l: int = 36,
        span_h: int = 128,
        span_chunk: int = 32,
        nhead: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_ctx_len = int(max_ctx_len)
        self.max_pred_l = int(max_pred_l)
        self.use_span_head = True
        self.use_offset_head = True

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
        self.q_moe_gate = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 2))
        self.q_type_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 3))

        self.v_in_norm = nn.LayerNorm(4352)
        self.v_in_proj = nn.Sequential(nn.Linear(4352, d_model), nn.GELU(), nn.Dropout(dropout))
        self.v_pos = nn.Embedding(max_ctx_len, d_model)

        self.s_in_norm = nn.LayerNorm(768)
        self.s_in_proj = nn.Sequential(nn.Linear(768, d_model), nn.GELU(), nn.Dropout(dropout))
        self.s_pos = nn.Embedding(max_ctx_len, d_model)

        self.v_blocks = nn.ModuleList([_CrossModalBlockV3(d_model, nhead, dropout) for _ in range(2)])
        self.s_blocks = nn.ModuleList([_CrossModalBlockV3(d_model, nhead, dropout) for _ in range(2)])

        self.fus_norm = nn.LayerNorm(d_model)
        self.shared_head = _UnifiedGroundingHeadV3(
            d_model=d_model,
            max_pred_l=max_pred_l,
            span_h=span_h,
            span_chunk=span_chunk,
            dropout=dropout,
        )
        self.span_gamma = nn.Parameter(torch.tensor(1.0))

    def encode_query(
        self, q_feat: torch.Tensor, q_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bs, l_q, _ = q_feat.shape
        has_q = q_mask.any(dim=1)
        safe_qm = q_mask.clone()
        safe_qm[~has_q, 0] = True
        pos = torch.arange(l_q, device=q_feat.device, dtype=torch.long).unsqueeze(0).expand(bs, -1)
        hq = self.q_in_proj(self.q_in_norm(q_feat)) + self.q_pos(pos)
        hq = self.q_encoder(hq, src_key_padding_mask=~safe_qm)
        qp = self.q_pool(hq, safe_qm)
        gate = torch.sigmoid(self.q_moe_gate(qp).float())
        type_logits = self.q_type_head(qp).float()
        return hq, gate, type_logits

    def forward(
        self,
        q_feat: torch.Tensor,
        q_mask: torch.Tensor,
        v_feat: torch.Tensor,
        v_mask: torch.Tensor,
        s_feat: torch.Tensor,
        s_mask: torch.Tensor,
        *,
        eval_only: bool = False,
    ) -> dict[str, Any]:
        bs, m_cand, t_len, _ = v_feat.shape
        n_bm = bs * m_cand

        hq, gate, type_logits = self.encode_query(q_feat, q_mask)
        hq_exp = hq.unsqueeze(1).expand(bs, m_cand, -1, -1).reshape(n_bm, hq.size(1), self.d_model)
        qm_exp = q_mask.unsqueeze(1).expand(bs, m_cand, -1).reshape(n_bm, q_mask.size(1))

        vf = v_feat.reshape(n_bm, t_len, 4352)
        vm = v_mask.reshape(n_bm, t_len)
        sf = s_feat.reshape(n_bm, t_len, 768)
        sm = s_mask.reshape(n_bm, t_len)

        pos = torch.arange(t_len, device=v_feat.device, dtype=torch.long).unsqueeze(0).expand(n_bm, -1)
        zv = self.v_in_proj(self.v_in_norm(vf)) + self.v_pos(pos)
        zs = self.s_in_proj(self.s_in_norm(sf)) + self.s_pos(pos)

        for blk in self.v_blocks:
            zv = blk(zv, vm, hq_exp, qm_exp)
        for blk in self.s_blocks:
            zs = blk(zs, sm, hq_exp, qm_exp)

        w_v = gate[:, 0].unsqueeze(1).expand(bs, m_cand).reshape(n_bm, 1, 1).to(dtype=zv.dtype)
        w_s = gate[:, 1].unsqueeze(1).expand(bs, m_cand).reshape(n_bm, 1, 1).to(dtype=zv.dtype)
        z_raw_fus = 0.5 * (w_v * zv + w_s * zs)

        both = vm & sm
        only_v = vm & (~sm)
        only_s = (~vm) & sm
        z_fus = torch.zeros_like(zv)
        z_fus = torch.where(both.unsqueeze(-1), z_raw_fus, z_fus)
        z_fus = torch.where(only_v.unsqueeze(-1), zv, z_fus)
        z_fus = torch.where(only_s.unsqueeze(-1), zs, z_fus)
        fus_mask = vm | sm
        z_fus = self.fus_norm(z_fus) * fus_mask.unsqueeze(-1).to(dtype=z_fus.dtype)

        fus_out = self.shared_head(z_fus, fus_mask, compute_span=True)
        out: dict[str, Any] = {
            "fus": fus_out,
            "gate": gate,
            "type_logits": type_logits,
            "fus_mask": fus_mask.reshape(bs, m_cand, t_len),
        }
        if not eval_only:
            out["vis"] = self.shared_head(zv, vm, compute_span=False)
            out["sub"] = self.shared_head(zs, sm, compute_span=False)
        return out


def compute_neighborhood_offset_loss(
    dst_pos: torch.Tensor,      # (B, T)
    ded_pos: torch.Tensor,      # (B, T)
    v_mask_pos: torch.Tensor,   # (B, T) bool
    i_s: torch.Tensor,          # (B,) long
    i_e: torch.Tensor,          # (B,) long
    st: torch.Tensor,           # (B,) float
    ed: torch.Tensor,           # (B,) float
    dur: torch.Tensor,          # (B,) float
    *,
    short_dur_sec: float = 4.5,
    short_giou_weight: float = 1.5,
) -> torch.Tensor:
    """3-clip neighborhood offset supervision (`+-1`) + short-moment (`<4.5s`) GIoU weighting."""
    bs, t_len = dst_pos.shape
    device = dst_pos.device
    t_grid = torch.arange(t_len, device=device, dtype=torch.long).unsqueeze(0)

    # Start & end neighborhood SmoothL1 across [idx-1, idx, idx+1]
    nb_s = ((t_grid - i_s.unsqueeze(1)).abs() <= 1) & v_mask_pos
    nb_e = ((t_grid - i_e.unsqueeze(1)).abs() <= 1) & v_mask_pos
    tgt_ds_all = (st.unsqueeze(1) - t_grid.float() * CLIP_LEN).clamp(-0.75, 0.75)
    tgt_de_all = (ed.unsqueeze(1) - (t_grid.float() + 1.0) * CLIP_LEN).clamp(-0.75, 0.75)

    l_l1_s = F.smooth_l1_loss(dst_pos[nb_s], tgt_ds_all[nb_s], beta=0.5) if bool(nb_s.any()) else dst_pos.sum() * 0.0
    l_l1_e = F.smooth_l1_loss(ded_pos[nb_e], tgt_de_all[nb_e], beta=0.5) if bool(nb_e.any()) else ded_pos.sum() * 0.0
    l_l1 = l_l1_s + l_l1_e

    # GIoU on predicted timestamp interval using center (i_s, i_e) offsets, upweighted for <4.5s
    b_idx = torch.arange(bs, device=device)
    pred_ds = dst_pos[b_idx, i_s]
    pred_de = ded_pos[b_idx, i_e]
    pred_ts = torch.minimum((i_s.float() * CLIP_LEN + pred_ds).clamp(min=0.0), dur)
    pred_te = torch.minimum(torch.maximum((i_e.float() + 1.0) * CLIP_LEN + pred_de, pred_ts + 0.25), dur.clamp(min=0.25))

    inter = (torch.minimum(pred_te, ed) - torch.maximum(pred_ts, st)).clamp(min=0.0)
    union = (torch.maximum(pred_te, ed) - torch.minimum(pred_ts, st)).clamp(min=1e-4)
    iou = inter / union
    giou = iou - ((union - (pred_te - pred_ts).clamp(min=0.0) - (ed - st).clamp(min=0.0) + inter) / union)

    w_dur = torch.where((ed - st) < float(short_dur_sec), float(short_giou_weight), 1.0)
    l_giou = (w_dur * (1.0 - giou)).mean()
    return 1.5 * l_giou + 1.0 * l_l1


def compute_vcmr_losses_v3(
    model: VIDENTRAVCMRStage2V3,
    out: Mapping[str, Any],
    batch: Mapping[str, torch.Tensor],
    *,
    sigma: float = 0.35,
    short_sigma: float = 0.25,
    vid_weight: float = 0.6,
    type_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    v_mask = batch["v_mask"]
    bs, m_cand, t_len = v_mask.shape
    device = v_mask.device

    gt_dur = batch["ed"] - batch["st"]
    is_short = gt_dur < 3.0
    y_st_reg = _build_soft_gaussian_targets(batch["i_s"], v_mask[:, 0, :], m_cand, sigma=sigma, soft=True)
    y_ed_reg = _build_soft_gaussian_targets(batch["i_e"], v_mask[:, 0, :], m_cand, sigma=sigma, soft=True)
    y_st_sh = _build_soft_gaussian_targets(batch["i_s"], v_mask[:, 0, :], m_cand, sigma=short_sigma, soft=True)
    y_ed_sh = _build_soft_gaussian_targets(batch["i_e"], v_mask[:, 0, :], m_cand, sigma=short_sigma, soft=True)
    y_st = torch.where(is_short.unsqueeze(1), y_st_sh, y_st_reg)
    y_ed = torch.where(is_short.unsqueeze(1), y_ed_sh, y_ed_reg)

    def _sn_ce(
        b_st: torch.Tensor,
        b_ed: torch.Tensor,
        *,
        row_mask: torch.Tensor | None = None,
        pos_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ys, ye = y_st, y_ed
        eff_rows = row_mask
        if pos_valid_mask is not None:
            valid_full = torch.zeros((bs, m_cand, t_len), dtype=torch.float32, device=device)
            valid_full[:, 0, :] = pos_valid_mask.float()
            valid_flat = valid_full.reshape(bs, m_cand * t_len)
            ys = ys * valid_flat
            ye = ye * valid_flat
            ys_sum = ys.sum(dim=-1, keepdim=True)
            ye_sum = ye.sum(dim=-1, keepdim=True)
            both_ok = (ys_sum.squeeze(-1) > 1e-4) & (ye_sum.squeeze(-1) > 1e-4)
            ys = ys / ys_sum.clamp(min=1e-6)
            ye = ye / ye_sum.clamp(min=1e-6)
            eff_rows = both_ok if eff_rows is None else (eff_rows & both_ok)

        lp_st = F.log_softmax(b_st.reshape(bs, m_cand * t_len), dim=-1)
        lp_ed = F.log_softmax(b_ed.reshape(bs, m_cand * t_len), dim=-1)
        l_vec = -0.5 * ((ys * lp_st).sum(dim=-1) + (ye * lp_ed).sum(dim=-1))
        if eff_rows is not None:
            if not bool(eff_rows.any()):
                return l_vec.sum() * 0.0
            return l_vec[eff_rows].mean()
        return l_vec.mean()

    fus, vis, sub = out["fus"], out["vis"], out["sub"]
    l_bnd_fus = _sn_ce(fus["b_st"], fus["b_ed"])
    l_bnd_vis = _sn_ce(vis["b_st"], vis["b_ed"], row_mask=batch.get("use_vis"), pos_valid_mask=v_mask[:, 0, :])
    l_bnd_sub = _sn_ce(sub["b_st"], sub["b_ed"], row_mask=batch["use_sub"], pos_valid_mask=batch["s_mask"][:, 0, :])
    l_bnd = l_bnd_fus + 0.5 * (l_bnd_vis + l_bnd_sub)

    zeros = torch.zeros((bs,), dtype=torch.long, device=device)
    l_vid = F.cross_entropy(fus["v_match"].reshape(bs, m_cand), zeros)

    dst_0 = fus["delta_st"].reshape(bs, m_cand, t_len)[:, 0, :]
    ded_0 = fus["delta_ed"].reshape(bs, m_cand, t_len)[:, 0, :]
    l_off = compute_neighborhood_offset_loss(
        dst_0, ded_0, v_mask[:, 0, :], batch["i_s"], batch["i_e"], batch["st"], batch["ed"], batch["dur"]
    )

    span_logit = fus["span_logit"]
    iou_logit = fus["iou_logit"]
    span_valid = fus["span_valid"]
    max_l = span_logit.size(-1)

    b_st = fus["b_st"].reshape(bs * m_cand, t_len)
    b_ed = fus["b_ed"].reshape(bs * m_cand, t_len)
    s_idx = torch.arange(t_len, device=device).unsqueeze(1)
    l_idx = torch.arange(max_l, device=device).unsqueeze(0)
    e_clamped = (s_idx + l_idx).clamp(max=t_len - 1)
    energy = (b_st.unsqueeze(-1) + b_ed[:, e_clamped] + model.span_gamma * span_logit).masked_fill(~span_valid, -1e4)
    energy_bm = energy.reshape(bs, m_cand, t_len, max_l)

    span_st_sec = s_idx.float() * CLIP_LEN
    span_ed_sec = (e_clamped.float() + 1.0) * CLIP_LEN
    gt_s, gt_e = batch["st"].view(bs, 1, 1), batch["ed"].view(bs, 1, 1)
    inter_tl = (torch.minimum(span_ed_sec.unsqueeze(0), gt_e) - torch.maximum(span_st_sec.unsqueeze(0), gt_s)).clamp(min=0.0)
    union_tl = (torch.maximum(span_ed_sec.unsqueeze(0), gt_e) - torch.minimum(span_st_sec.unsqueeze(0), gt_s)).clamp(min=1e-4)
    iou_pos = inter_tl / union_tl

    valid_pos = span_valid.reshape(bs, m_cand, t_len, max_l)[:, 0]
    pos_mask = (iou_pos >= 0.7) & valid_pos
    no_high = ~pos_mask.any(dim=(1, 2))
    if bool(no_high.any()):
        best_flat = iou_pos.masked_fill(~valid_pos, -1.0).reshape(bs, -1).argmax(dim=-1)
        fallback = torch.zeros_like(pos_mask.reshape(bs, -1))
        fallback.scatter_(1, best_flat.unsqueeze(1), True)
        pos_mask = torch.where(no_high.view(bs, 1, 1), fallback.reshape(bs, t_len, max_l), pos_mask)

    lse_all = torch.logsumexp(energy_bm.reshape(bs, -1), dim=-1)
    lse_pos = torch.logsumexp(energy_bm[:, 0].masked_fill(~pos_mask, -1e4).reshape(bs, -1), dim=-1)
    l_span_sn = (lse_all - lse_pos).mean()

    iou_bm = iou_logit.reshape(bs, m_cand, t_len, max_l)
    loss_iou_pos = F.binary_cross_entropy_with_logits(iou_bm[:, 0][valid_pos], iou_pos[valid_pos])
    neg_energy = energy_bm[:, 1:].reshape(bs, -1)
    neg_iou_logits = iou_bm[:, 1:].reshape(bs, -1)
    _, top_neg_idx = torch.topk(neg_energy, k=min(64, neg_energy.size(1)), dim=-1)
    sel_neg_logits = torch.gather(neg_iou_logits, 1, top_neg_idx)
    loss_iou_neg = F.binary_cross_entropy_with_logits(sel_neg_logits, torch.zeros_like(sel_neg_logits))
    l_iou = 0.5 * loss_iou_pos + 0.5 * loss_iou_neg

    l_type = (
        F.cross_entropy(out["type_logits"], batch["q_type"].long())
        if "q_type" in batch and "type_logits" in out
        else l_vid * 0.0
    )
    total = l_bnd + 0.5 * l_span_sn + 1.0 * l_iou + l_off + float(vid_weight) * l_vid + float(type_weight) * l_type
    return total, {
        "total": float(total.detach().item()),
        "bnd": float(l_bnd.detach().item()),
        "span_sn": float(l_span_sn.detach().item()),
        "iou": float(l_iou.detach().item()),
        "off": float(l_off.detach().item()),
        "vid": float(l_vid.detach().item()),
        "type": float(l_type.detach().item()),
    }
