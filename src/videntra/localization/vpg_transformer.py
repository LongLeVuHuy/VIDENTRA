"""Axial Cross-Modal `(K × M)` Video Paragraph Grounding Transformer (`CrossModalVPGTransformer`).

Combines:
- Decoupled multi-backbone visual/text adapters & query-conditioned gating (FDAP, TMM 2026)
- Hierarchical paragraph discourse modulation (HSCNet, CVPR 2023)
- Dense `(K × M)` cross-modal event-time grid with clause competition, rising/falling edges & axial BiGRU/Transformer
- Continuous PTS boundary-aligned parallel regression without center-pull bias (PRVG, BAM-DETR, Sim-DETR)
- Optional 2D span emission head for Hybrid Axial-VPG + Soft-Overlap DP decoding
- Full-chain soft-min GIoU & order-margin losses + GIRL-DETR RL post-training
- Dual-task video-paragraph match head for grounding-reinforced reranking (DMR-JRG)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from videntra.retrieval.alignment import (
    EventChainLocalizationResult,
    EventSpanPrediction,
    _solve_pairwise_soft_dp,
    _voronoi_frame_edges,
)

RELATION_TO_ID: dict[str, int] = {
    "start": 0,
    "before": 1,
    "after": 2,
    "simultaneous": 3,
    "unknown": -1,
}


def encode_relation_id(rel: str | None) -> int:
    """Encode relation label to ID (`-1` for unknown/unrecognized, never defaulting to `before`)."""
    key = str(rel or "").strip().lower()
    if key in RELATION_TO_ID:
        return int(RELATION_TO_ID[key])
    return -1


def _sinusoidal_pe_1d(pos: torch.Tensor, dim: int) -> torch.Tensor:
    """Compute sinusoidal positional encoding for arbitrary continuous positions `(...,)`."""
    half = dim // 2
    if half == 0:
        return pos.unsqueeze(-1).expand(*pos.shape, dim)
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=pos.device, dtype=pos.dtype) / max(1, half)
    )
    angles = pos.unsqueeze(-1) * freqs * (2.0 * math.pi)
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


def _compute_voronoi_dtau(tau: torch.Tensor) -> torch.Tensor:
    """Compute normalized Voronoi interval widths `dtau` for `tau` shape `(B, M)`."""
    b_sz, m_v = tau.shape
    if m_v <= 1:
        return torch.ones_like(tau)
    mids = 0.5 * (tau[:, :-1] + tau[:, 1:])
    zeros = torch.zeros((b_sz, 1), device=tau.device, dtype=tau.dtype)
    ones = torch.ones((b_sz, 1), device=tau.device, dtype=tau.dtype)
    le = torch.cat([zeros, mids], dim=1)
    re = torch.cat([mids, ones], dim=1)
    return torch.clamp(re - le, min=1e-4, max=1.0)


def _compute_multiscale_jumps(v_emb: torch.Tensor) -> torch.Tensor:
    """Compute 1-step & 2-step cosine visual boundary jumps `(B, M, 4)`."""
    b_sz, m_v, _ = v_emb.shape
    v_n = F.normalize(v_emb, dim=-1)
    jumps = torch.zeros((b_sz, m_v, 4), device=v_emb.device, dtype=v_emb.dtype)
    if m_v >= 2:
        d1 = 1.0 - torch.sum(v_n[:, 1:] * v_n[:, :-1], dim=-1)
        jumps[:, 1:, 0] = d1
        jumps[:, :-1, 1] = d1
    if m_v >= 3:
        d2 = 1.0 - torch.sum(v_n[:, 2:] * v_n[:, :-2], dim=-1)
        jumps[:, 2:, 2] = d2
        jumps[:, :-2, 3] = d2
    return jumps


def resample_temporal_features(
    pts_sec: Sequence[float] | np.ndarray,
    frame_embeddings_by_backbone: Mapping[str, np.ndarray],
    *,
    target_m: int = 128,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Linearly resample chronological frame PTS and L2-normalize backbone features to `target_m`."""
    pts = np.asarray(pts_sec, dtype=np.float32)
    m_v = len(pts)
    t_m = max(2, int(target_m))
    if m_v == 0:
        raise ValueError("Cannot resample empty timestamp sequence")
    if m_v == 1:
        pts_out = np.full((t_m,), float(pts[0]), dtype=np.float32)
        embs_out = {}
        for b, arr in frame_embeddings_by_backbone.items():
            a = np.asarray(arr, dtype=np.float32)
            a_n = a / np.maximum(1e-6, np.linalg.norm(a, axis=-1, keepdims=True))
            embs_out[b] = np.repeat(a_n[:1], t_m, axis=0)
        return pts_out, embs_out

    pos = np.linspace(0.0, float(m_v - 1), t_m, dtype=np.float32)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, m_v - 1)
    w = (pos - i0.astype(np.float32))[:, None]
    pts_out = pts[i0] * (1.0 - w[:, 0]) + pts[i1] * w[:, 0]
    embs_out: dict[str, np.ndarray] = {}
    for b, arr in frame_embeddings_by_backbone.items():
        a = np.asarray(arr, dtype=np.float32)
        interp = a[i0] * (1.0 - w) + a[i1] * w
        interp /= np.maximum(1e-6, np.linalg.norm(interp, axis=-1, keepdims=True))
        embs_out[b] = interp.astype(np.float32)
    return pts_out.astype(np.float32), embs_out


class _MultiScaleTemporalBlock(nn.Module):
    """Residual multi-scale depthwise-separable Conv1d temporal encoder."""

    def __init__(self, d_model: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.c3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.c5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.c9 = nn.Conv1d(d_model, d_model, kernel_size=9, padding=4, groups=d_model)
        self.proj = nn.Linear(d_model * 3, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        h = torch.cat(
            [F.gelu(self.c3(xt)), F.gelu(self.c5(xt)), F.gelu(self.c9(xt))],
            dim=1,
        ).transpose(1, 2)
        return self.norm(x + self.drop(self.proj(h)))


class _AxialVPGBlock(nn.Module):
    """Axial Cross-Modal block: Temporal Multi-Scale Conv + BiGRU along `M`, then Clause Self-Attention along `K`."""

    def __init__(self, d_grid: int, n_heads: int = 4, dropout: float = 0.20) -> None:
        super().__init__()
        self.d_grid = int(d_grid)
        self.n_heads = int(n_heads)

        # 1. Temporal axis along M (per clause k)
        self.norm_t = nn.LayerNorm(d_grid)
        self.ms_conv = _MultiScaleTemporalBlock(d_grid, dropout=dropout)
        self.t_gru = nn.GRU(
            d_grid,
            d_grid // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop_t = nn.Dropout(dropout)

        # 2. Clause axis along K (per frame t) with relative clause distance bias
        self.norm_c = nn.LayerNorm(d_grid)
        self.clause_attn = nn.MultiheadAttention(d_grid, n_heads, dropout=dropout, batch_first=True)
        self.rel_bias_emb = nn.Embedding(33, n_heads)
        self.drop_c = nn.Dropout(dropout)

        # 3. Pointwise FFN
        self.norm_ffn = nn.LayerNorm(d_grid)
        self.ffn = nn.Sequential(
            nn.Linear(d_grid, d_grid * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_grid * 2, d_grid),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        g: torch.Tensor,
        rel_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform grid `g` of shape `(B, K, M, D_grid)` with optional PR-DETR `(B, H, K, K)` bias."""
        b_sz, k_ev, m_v, d_g = g.shape

        # Temporal axis: (B*K, M, D_grid)
        gt = self.norm_t(g).reshape(b_sz * k_ev, m_v, d_g)
        gt_conv = self.ms_conv(gt)
        self.t_gru.flatten_parameters()
        gt_rnn, _ = self.t_gru(gt_conv)
        g = g + self.drop_t(gt_rnn.reshape(b_sz, k_ev, m_v, d_g))

        # Clause axis: (B*M, K, D_grid)
        gc_in = self.norm_c(g).permute(0, 2, 1, 3).reshape(b_sz * m_v, k_ev, d_g)
        idx = torch.arange(k_ev, device=g.device)
        rel_idx = torch.clamp(idx[:, None] - idx[None, :], -16, 16) + 16
        attn_bias = self.rel_bias_emb(rel_idx).permute(2, 0, 1).unsqueeze(0).expand(b_sz * m_v, -1, -1, -1)
        if rel_attn_bias is not None:
            pair_b = rel_attn_bias.unsqueeze(1).expand(b_sz, m_v, self.n_heads, k_ev, k_ev).reshape(
                b_sz * m_v, self.n_heads, k_ev, k_ev
            )
            attn_bias = attn_bias + pair_b.to(dtype=attn_bias.dtype)
        attn_bias_flat = attn_bias.reshape(b_sz * m_v * self.n_heads, k_ev, k_ev)
        gc_out, _ = self.clause_attn(gc_in, gc_in, gc_in, attn_mask=attn_bias_flat, need_weights=False)
        gc_out = gc_out.reshape(b_sz, m_v, k_ev, d_g).permute(0, 2, 1, 3)
        g = g + self.drop_c(gc_out)

        # FFN
        g = g + self.ffn(self.norm_ffn(g))
        return g


def _compute_pairwise_relation_prior(ref_spans: torch.Tensor, t_ctx: torch.Tensor) -> torch.Tensor:
    """Compute 6 PR-DETR geometric + semantic pairwise features `(B, K, K, 6)` from layer spans."""
    sp = ref_spans.detach().float()
    si, ei = sp[:, :, 0:1], sp[:, :, 1:2]  # (B, K, 1)
    sj, ej = sp[:, :, 0].unsqueeze(1), sp[:, :, 1].unsqueeze(1)  # (B, 1, K)

    inter = torch.minimum(ei, ej) - torch.maximum(si, sj)
    enclosing = torch.clamp(torch.maximum(ei, ej) - torch.minimum(si, sj), min=1e-4)
    loc_corr = 1.0 + inter / enclosing

    dur_i = torch.clamp(ei - si, min=1e-4)
    dur_j = torch.clamp(ej - sj, min=1e-4)
    ov_ratio = torch.clamp(inter, min=0.0) / torch.minimum(dur_i, dur_j)
    signed_gap = sj - ei
    center_diff = 0.5 * (sj + ej) - 0.5 * (si + ei)
    log_dur_ratio = torch.log(dur_j / dur_i)

    t_norm = F.normalize(t_ctx.detach().float(), dim=-1)
    text_sim = torch.bmm(t_norm, t_norm.transpose(1, 2))
    return torch.stack([loc_corr, ov_ratio, signed_gap, center_diff, log_dur_ratio, text_sim], dim=-1)


def _peak_anchored_boundary_prob(logits: torch.Tensor, radius: int) -> torch.Tensor:
    """Compute resolution-scaled local-window softmax around peak `t* = argmax(logits)` in float32."""
    logits_f = logits.float()
    if radius <= 0:
        return F.softmax(logits_f, dim=-1).to(logits.dtype)
    m_v = logits_f.shape[-1]
    eff_radius = max(int(radius), int(round(float(radius) * float(m_v) / 48.0)))
    peak_idx = logits_f.argmax(dim=-1, keepdim=True)
    idx = torch.arange(m_v, device=logits.device).view(1, 1, m_v)
    in_win = (idx - peak_idx).abs() <= eff_radius
    masked = logits_f.masked_fill(~in_win, -1e4)
    return F.softmax(masked, dim=-1).to(logits.dtype)


def _build_adapter(in_dim: int, d_model: int, dropout: float, bottleneck: int) -> nn.Sequential:
    if bottleneck > 0:
        return nn.Sequential(
            nn.Linear(in_dim, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, d_model),
            nn.LayerNorm(d_model),
        )
    return nn.Sequential(
        nn.Linear(in_dim, d_model),
        nn.LayerNorm(d_model),
        nn.GELU(),
        nn.Dropout(dropout),
    )


class CrossModalVPGTransformer(nn.Module):
    """Axial Cross-Modal `(K × M)` Transformer for Video Paragraph Grounding & Reranking."""

    def __init__(
        self,
        backbone_dims: Mapping[str, int],
        *,
        d_model: int = 192,
        d_grid: int = 128,
        n_heads: int = 8,
        n_enc_layers: int = 2,
        n_dec_layers: int = 3,
        dropout: float = 0.22,
        min_span_dur: float = 0.015,
        adapter_bottleneck: int = 0,
        peak_window_radius: int = 0,
        use_relation_prior: bool = False,
        use_motion_tokens: bool = False,
    ) -> None:
        super().__init__()
        if not backbone_dims:
            raise ValueError("backbone_dims must be non-empty")
        self.backbone_names = tuple(sorted(backbone_dims.keys()))
        self.backbone_dims = {b: int(backbone_dims[b]) for b in self.backbone_names}
        self.d_model = int(d_model)
        self.d_grid = int(d_grid)
        self.n_heads = int(n_heads)
        self.n_enc_layers = int(n_enc_layers)
        self.n_dec_layers = int(n_dec_layers)
        self.dropout_p = float(dropout)
        self.min_span_dur = float(min_span_dur)
        self.adapter_bottleneck = int(adapter_bottleneck)
        self.peak_window_radius = int(peak_window_radius)
        self.use_relation_prior = bool(use_relation_prior)
        self.use_motion_tokens = bool(use_motion_tokens)

        n_bb = len(self.backbone_names)

        # 1. Decoupled per-backbone visual & textual adapters (FDAP)
        self.v_adapters = nn.ModuleDict({
            b: _build_adapter(self.backbone_dims[b], d_model, dropout, self.adapter_bottleneck)
            for b in self.backbone_names
        })
        self.t_adapters = nn.ModuleDict({
            b: _build_adapter(self.backbone_dims[b], d_model, dropout, self.adapter_bottleneck)
            for b in self.backbone_names
        })
        self.bb_gate = nn.Sequential(
            nn.Linear(d_model * n_bb, max(64, d_model // 2)),
            nn.GELU(),
            nn.Linear(max(64, d_model // 2), n_bb),
        )

        # 2. Visual temporal encoder with continuous PTS + boundary jumps
        self.vis_pos_proj = nn.Sequential(
            nn.Linear(32 + 7, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.ms_temporal = _MultiScaleTemporalBlock(d_model, dropout=dropout)
        vis_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.vis_encoder = nn.TransformerEncoder(vis_layer, num_layers=n_enc_layers, enable_nested_tensor=False)

        # 3. Hierarchical paragraph discourse encoder (HSCNet)
        self.clause_meta_proj = nn.Sequential(
            nn.Linear(32 + 7, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        txt_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.discourse_encoder = nn.TransformerEncoder(txt_layer, num_layers=2, enable_nested_tensor=False)
        self.film_proj = nn.Linear(d_model, d_model * 2)

        # 4. Dense (K x M) Cross-Modal Grid Construction
        self.grid_v_proj = nn.Linear(d_model, d_grid)
        self.grid_t_proj = nn.Linear(d_model, d_grid)
        self.grid_hadamard_norm = nn.LayerNorm(d_grid)

        n_sim_meta = 3 * n_bb + 21
        self.sim_meta_proj = nn.Sequential(
            nn.Linear(n_sim_meta, d_grid),
            nn.LayerNorm(d_grid),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.grid_fuse = nn.Sequential(
            nn.Linear(d_grid * 2, d_grid),
            nn.LayerNorm(d_grid),
            nn.GELU(),
        )
        if self.use_motion_tokens:
            self.motion_token_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(d_model * 4, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(d_model, d_model),
            )
            nn.init.zeros_(self.motion_token_proj[-1].weight)
            nn.init.zeros_(self.motion_token_proj[-1].bias)
            self.motion_grid_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(3, max(16, d_grid // 4)),
                nn.GELU(),
                nn.Linear(max(16, d_grid // 4), d_grid),
            )
            nn.init.zeros_(self.motion_grid_proj[-1].weight)
            nn.init.zeros_(self.motion_grid_proj[-1].bias)
        else:
            self.motion_token_proj = None
            self.motion_grid_proj = None

        # 5. Axial Cross-Modal Interaction Blocks
        grid_heads = max(2, min(4, d_grid // 32))
        self.axial_blocks = nn.ModuleList([
            _AxialVPGBlock(d_grid, n_heads=grid_heads, dropout=dropout)
            for _ in range(n_dec_layers)
        ])
        if self.use_relation_prior:
            hid_rel = max(16, grid_heads * 4)
            self.rel_prior_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(6, hid_rel),
                nn.GELU(),
                nn.Linear(hid_rel, grid_heads),
            )
            nn.init.zeros_(self.rel_prior_proj[-1].weight)
            nn.init.zeros_(self.rel_prior_proj[-1].bias)
        else:
            self.rel_prior_proj = None

        # 6. Boundary-Aligned Frame Head: [inside_logit, start_logit, end_logit] (no center-pull bias!)
        self.frame_head = nn.Sequential(
            nn.Linear(d_grid, d_grid // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_grid // 2, 3),
        )
        self.t_ctx_to_grid = nn.Linear(d_model, d_grid)
        self.offset_head = nn.Sequential(
            nn.Linear(d_grid * 2 + 2, d_grid // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_grid // 2, 2),
        )
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)

        # 7. Optional 2D span head for Hybrid Axial-VPG + Soft-Overlap DP
        self.span2d_a_proj = nn.Linear(d_grid, 48)
        self.span2d_b_proj = nn.Linear(d_grid, 48)
        self.span2d_in_proj = nn.Linear(d_grid, 48)
        self.span2d_pos_proj = nn.Linear(4, 48)
        self.span2d_head = nn.Sequential(
            nn.GELU(),
            nn.Linear(48, 32),
            nn.GELU(),
            nn.Linear(32, 2),  # [tiou_logit, p05_logit]
        )

        # 8. DMR-JRG Video-Paragraph Match Confidence Head
        self.match_head = nn.Sequential(
            nn.Linear(d_grid + d_model * 2 + 4, d_grid // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_grid // 2, 1),
        )

    def encode_and_decode(
        self,
        *,
        frame_embs: Mapping[str, torch.Tensor],
        clause_embs: Mapping[str, torch.Tensor],
        pts_sec: torch.Tensor,
        duration_sec: torch.Tensor,
        word_shares: torch.Tensor | None = None,
        rel_ids: torch.Tensor | None = None,
        backbone_drop_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run decoupled cross-modal encoding, axial `(K × M)` interaction, and continuous boundary regression."""
        first_b = next(b for b in self.backbone_names if b in frame_embs)
        b_sz, m_v, _ = frame_embs[first_b].shape
        k_ev = clause_embs[first_b].shape[1]
        device = pts_sec.device
        dtype = frame_embs[first_b].dtype

        dur = torch.clamp(duration_sec.to(device=device, dtype=dtype), min=1.0).view(b_sz, 1)
        tau = torch.clamp(pts_sec.to(device=device, dtype=dtype) / dur, 0.0, 1.0)  # (B, M)
        dtau = _compute_voronoi_dtau(tau)

        v_proj_list: list[torch.Tensor] = []
        t_proj_list: list[torch.Tensor] = []
        sim_z_list: list[torch.Tensor] = []
        sim_raw_list: list[torch.Tensor] = []
        sim_col_list: list[torch.Tensor] = []
        jumps_accum = torch.zeros((b_sz, m_v, 4), device=device, dtype=dtype)
        active_cnt = 0.0
        present_flags: list[bool] = []

        for idx_b, b in enumerate(self.backbone_names):
            is_present = (b in frame_embs) and (b in clause_embs)
            present_flags.append(is_present)
            if is_present:
                v_raw = F.normalize(frame_embs[b].to(device=device, dtype=dtype), dim=-1)
                t_raw = F.normalize(clause_embs[b].to(device=device, dtype=dtype), dim=-1)
                s_raw = torch.einsum("bkd,bmd->bkm", t_raw, v_raw)
                mu = s_raw.mean(dim=-1, keepdim=True)
                sd = torch.clamp(s_raw.std(dim=-1, keepdim=True, unbiased=False), min=1e-4)
                s_z = (s_raw - mu) / sd
                s_col = F.softmax(s_z * 2.0, dim=1)
                vp = self.v_adapters[b](v_raw)
                tp = self.t_adapters[b](t_raw)
                jumps_accum = jumps_accum + _compute_multiscale_jumps(v_raw)
                active_cnt += 1.0
            else:
                vp = torch.zeros((b_sz, m_v, self.d_model), device=device, dtype=dtype)
                tp = torch.zeros((b_sz, k_ev, self.d_model), device=device, dtype=dtype)
                s_z = torch.zeros((b_sz, k_ev, m_v), device=device, dtype=dtype)
                s_raw = torch.zeros((b_sz, k_ev, m_v), device=device, dtype=dtype)
                s_col = torch.zeros((b_sz, k_ev, m_v), device=device, dtype=dtype)

            if backbone_drop_mask is not None:
                m_b = backbone_drop_mask[:, idx_b].view(b_sz, 1, 1).to(dtype=dtype)
                vp = vp * m_b
                tp = tp * m_b
                s_z = s_z * m_b
                s_raw = s_raw * m_b
                s_col = s_col * m_b

            v_proj_list.append(vp)
            t_proj_list.append(tp)
            sim_z_list.append(s_z)
            sim_raw_list.append(s_raw)
            sim_col_list.append(s_col)

        # Query-conditioned backbone gating (FDAP)
        t_cat = torch.cat(t_proj_list, dim=-1)
        bb_logits = self.bb_gate(t_cat)
        if any(present_flags) and not all(present_flags):
            present_t = torch.tensor(present_flags, device=device, dtype=torch.bool).view(1, 1, -1)
            bb_logits = bb_logits.masked_fill(~present_t, -1e4)
        bb_weights = F.softmax(bb_logits, dim=-1)  # (B, K, N_bb)
        v_stack = torch.stack(v_proj_list, dim=-2)
        t_stack = torch.stack(t_proj_list, dim=-2)
        w_vid = bb_weights.mean(dim=1).view(b_sz, 1, len(self.backbone_names), 1)
        v_fused = torch.sum(v_stack * w_vid, dim=-2)
        t_fused = torch.sum(t_stack * bb_weights.unsqueeze(-1), dim=-2)

        sim_z_stack = torch.stack(sim_z_list, dim=-1)      # (B, K, M, N_bb)
        sim_raw_stack = torch.stack(sim_raw_list, dim=-1)  # (B, K, M, N_bb)
        sim_col_stack = torch.stack(sim_col_list, dim=-1)  # (B, K, M, N_bb)
        s_fused = torch.sum(sim_z_stack * bb_weights.unsqueeze(2), dim=-1)       # (B, K, M)
        s_raw_fused = torch.sum(sim_raw_stack * bb_weights.unsqueeze(2), dim=-1) # (B, K, M)
        s_col_fused = F.softmax(s_fused * 2.0, dim=1)

        # Visual temporal encoding
        jumps = jumps_accum / max(1.0, active_cnt)
        log_dur = torch.log1p(dur).expand(b_sz, m_v) / 6.0
        vis_meta = torch.cat(
            [
                _sinusoidal_pe_1d(tau, 32),
                tau.unsqueeze(-1),
                dtau.unsqueeze(-1),
                log_dur.unsqueeze(-1),
                jumps,
            ],
            dim=-1,
        )
        v_enc = v_fused + self.vis_pos_proj(vis_meta)
        motion_energies: torch.Tensor | None = None
        if self.motion_token_proj is not None:
            d_fwd = F.pad(v_fused[:, 1:] - v_fused[:, :-1], (0, 0, 1, 0)) if m_v >= 2 else torch.zeros_like(v_fused)
            d_bwd = F.pad(v_fused[:, :-1] - v_fused[:, 1:], (0, 0, 0, 1)) if m_v >= 2 else torch.zeros_like(v_fused)
            d_2 = F.pad(v_fused[:, 2:] - v_fused[:, :-2], (0, 0, 2, 0)) if m_v >= 3 else torch.zeros_like(v_fused)
            accel = d_fwd + d_bwd
            m_desc = torch.cat([d_fwd, d_bwd, d_2, accel], dim=-1)
            v_enc = v_enc + self.motion_token_proj(m_desc)
            inv_sqrt_d = 1.0 / math.sqrt(float(max(1, self.d_model)))
            motion_energies = torch.stack(
                [
                    d_fwd.norm(dim=-1) * inv_sqrt_d,
                    d_bwd.norm(dim=-1) * inv_sqrt_d,
                    accel.norm(dim=-1) * inv_sqrt_d,
                ],
                dim=-1,
            )  # (B, M, 3)
        v_enc = self.ms_temporal(v_enc)
        v_enc = self.vis_encoder(v_enc)

        # Hierarchical paragraph discourse encoding (HSCNet)
        p0 = t_fused.mean(dim=1, keepdim=True)
        disc_in = torch.cat([p0, t_fused], dim=1)
        ord_pos = torch.arange(k_ev + 1, device=device, dtype=dtype).unsqueeze(0).expand(b_sz, -1)
        ord_k = torch.arange(k_ev, device=device, dtype=dtype).unsqueeze(0).expand(b_sz, -1) / max(1.0, float(k_ev - 1))
        ord_norm = torch.cat([torch.zeros((b_sz, 1), device=device, dtype=dtype), ord_k], dim=1)
        inv_k = torch.full((b_sz, k_ev + 1, 1), 1.0 / max(1.0, float(k_ev)), device=device, dtype=dtype)
        if word_shares is None:
            ws = torch.full((b_sz, k_ev), 1.0 / max(1.0, float(k_ev)), device=device, dtype=dtype)
        else:
            ws = word_shares.to(device=device, dtype=dtype)
        ws_full = torch.cat([torch.ones((b_sz, 1), device=device, dtype=dtype), ws], dim=1)
        if rel_ids is None:
            r_oh = torch.zeros((b_sz, k_ev + 1, 4), device=device, dtype=dtype)
            r_oh[:, 1, 0] = 1.0
            if k_ev > 1:
                r_oh[:, 2:, 1] = 1.0
        else:
            rel_t = rel_ids.to(device=device)
            valid_mask = (rel_t >= 0) & (rel_t < 4)
            safe_ids = torch.where(valid_mask, rel_t, torch.zeros_like(rel_t))
            r_oh_c = F.one_hot(safe_ids, num_classes=4).to(dtype=dtype) * valid_mask.unsqueeze(-1).to(dtype=dtype)
            r_oh = torch.cat([torch.zeros((b_sz, 1, 4), device=device, dtype=dtype), r_oh_c], dim=1)

        clause_meta = torch.cat(
            [
                _sinusoidal_pe_1d(ord_pos / max(1.0, float(k_ev)), 32),
                ord_norm.unsqueeze(-1),
                inv_k,
                ws_full.unsqueeze(-1),
                r_oh,
            ],
            dim=-1,
        )
        disc_out = self.discourse_encoder(disc_in + self.clause_meta_proj(clause_meta))
        p0_ctx = disc_out[:, :1, :]
        t_ctx = disc_out[:, 1:, :]

        # FiLM conditioning
        gamma, beta = self.film_proj(p0_ctx).chunk(2, dim=-1)
        v_mod = v_enc * (1.0 + 0.5 * torch.tanh(gamma)) + beta  # (B, M, D)

        # Build dense (B, K, M, D_grid) cross-modal interaction grid
        gv = self.grid_v_proj(v_mod).unsqueeze(1)  # (B, 1, M, D_g)
        gt = self.grid_t_proj(t_ctx).unsqueeze(2)  # (B, K, 1, D_g)
        hadamard = self.grid_hadamard_norm(gv * gt)

        # Clause competition & rising/falling semantic edge channels
        if k_ev > 1:
            eye_k = torch.eye(k_ev, device=device, dtype=dtype).view(1, k_ev, k_ev, 1)
            s_other_max = (s_fused.unsqueeze(1) - 1e4 * eye_k).max(dim=2).values  # (B, K, M)
            clause_margin = s_fused - s_other_max
            prev_diff = F.pad(s_fused[:, 1:] - s_fused[:, :-1], (0, 0, 1, 0))
            next_diff = F.pad(s_fused[:, :-1] - s_fused[:, 1:], (0, 0, 0, 1))
        else:
            clause_margin = torch.zeros_like(s_fused)
            prev_diff = torch.zeros_like(s_fused)
            next_diff = torch.zeros_like(s_fused)

        rise_1 = F.pad(s_fused[:, :, 1:] - s_fused[:, :, :-1], (1, 0)) if m_v >= 2 else torch.zeros_like(s_fused)
        fall_1 = F.pad(s_fused[:, :, :-1] - s_fused[:, :, 1:], (0, 1)) if m_v >= 2 else torch.zeros_like(s_fused)
        rise_2 = F.pad(s_fused[:, :, 2:] - s_fused[:, :, :-2], (2, 0)) if m_v >= 3 else torch.zeros_like(s_fused)
        fall_2 = F.pad(s_fused[:, :, :-2] - s_fused[:, :, 2:], (0, 2)) if m_v >= 3 else torch.zeros_like(s_fused)

        cum_mass = torch.cumsum(F.softmax(s_fused * 2.0, dim=-1), dim=-1)
        tau_bk = tau.unsqueeze(1).expand(b_sz, k_ev, m_v)
        dtau_bk = dtau.unsqueeze(1).expand(b_sz, k_ev, m_v)
        jumps_bk = jumps.unsqueeze(1).expand(b_sz, k_ev, m_v, 4)
        k_rel_bk = ord_k.unsqueeze(-1).expand(b_sz, k_ev, m_v)
        inv_k_bk = torch.full((b_sz, k_ev, m_v), 1.0 / max(1.0, float(k_ev)), device=device, dtype=dtype)
        prior_c = ((torch.arange(k_ev, device=device, dtype=dtype) + 0.5) / max(1.0, float(k_ev))).view(1, k_ev, 1)
        tau_dev = tau_bk - prior_c
        ws_bk = ws.unsqueeze(-1).expand(b_sz, k_ev, m_v)

        sim_meta = torch.cat(
            [
                sim_raw_stack,
                sim_z_stack,
                sim_col_stack,
                torch.stack(
                    [
                        s_fused,
                        s_raw_fused,
                        s_col_fused,
                        clause_margin,
                        prev_diff,
                        next_diff,
                        rise_1,
                        fall_1,
                        rise_2,
                        fall_2,
                        cum_mass,
                        tau_bk,
                        dtau_bk,
                        k_rel_bk,
                        inv_k_bk,
                        tau_dev,
                        ws_bk,
                    ],
                    dim=-1,
                ),
                jumps_bk,
            ],
            dim=-1,
        )
        g = self.grid_fuse(torch.cat([hadamard, self.sim_meta_proj(sim_meta)], dim=-1))
        if self.motion_grid_proj is not None and motion_energies is not None:
            g = g + self.motion_grid_proj(motion_energies).unsqueeze(1)

        t_ctx_g = self.t_ctx_to_grid(t_ctx)
        layer_spans: list[torch.Tensor] = []
        attn_maps: list[torch.Tensor] = []
        inside_logits_last = torch.zeros((b_sz, k_ev, m_v), device=device, dtype=dtype)
        p_start = torch.full((b_sz, k_ev, m_v), 1.0 / max(1, m_v), device=device, dtype=dtype)
        p_end = p_start
        p_start_global = p_start
        p_end_global = p_end
        ref_spans = torch.zeros((b_sz, k_ev, 2), device=device, dtype=dtype)

        for l_idx, blk in enumerate(self.axial_blocks):
            rel_bias = None
            if self.rel_prior_proj is not None and l_idx > 0:
                rel_feat = _compute_pairwise_relation_prior(ref_spans, t_ctx).to(dtype=g.dtype)
                rel_bias = self.rel_prior_proj(rel_feat).permute(0, 3, 1, 2)  # (B, H_grid, K, K)
            g = blk(g, rel_attn_bias=rel_bias)
            fr_logits = self.frame_head(g)  # (B, K, M, 3)
            inside_logits_last = fr_logits[..., 0]
            start_logits = fr_logits[..., 1]
            end_logits = fr_logits[..., 2]

            p_in = torch.sigmoid(inside_logits_last)
            p_in_norm = p_in / torch.clamp(p_in.sum(dim=-1, keepdim=True), min=1e-6)
            attn_maps.append(p_in_norm)

            p_start_global = F.softmax(start_logits.float(), dim=-1).to(dtype)
            p_end_global = F.softmax(end_logits.float(), dim=-1).to(dtype)
            p_start = _peak_anchored_boundary_prob(start_logits, self.peak_window_radius)
            p_end = _peak_anchored_boundary_prob(end_logits, self.peak_window_radius)
            s_base = torch.sum(p_start * tau.unsqueeze(1), dim=-1)
            e_base = torch.sum(p_end * tau.unsqueeze(1), dim=-1)

            g_in_pool = torch.einsum("bkm,bkmd->bkd", p_in_norm, g)
            delta = 0.15 * torch.tanh(
                self.offset_head(torch.cat([g_in_pool, t_ctx_g, s_base.unsqueeze(-1), e_base.unsqueeze(-1)], dim=-1))
            )
            s_pred = torch.clamp(s_base + delta[..., 0], 0.0, 1.0 - self.min_span_dur)
            e_pred = torch.clamp(
                torch.maximum(s_pred + self.min_span_dur, e_base + delta[..., 1]),
                self.min_span_dur,
                1.0,
            )
            ref_spans = torch.stack([s_pred, e_pred], dim=-1)
            layer_spans.append(ref_spans)

        # Video-paragraph match confidence head (DMR-JRG)
        s_fin = ref_spans[:, :, 0:1]
        e_fin = ref_spans[:, :, 1:2]
        inside_soft = torch.sigmoid(25.0 * (tau.unsqueeze(1) - s_fin)) * torch.sigmoid(25.0 * (e_fin - tau.unsqueeze(1)))
        inside_norm = inside_soft / torch.clamp(inside_soft.sum(dim=-1, keepdim=True), min=1e-6)
        outside_soft = 1.0 - inside_soft
        outside_norm = outside_soft / torch.clamp(outside_soft.sum(dim=-1, keepdim=True), min=1e-6)

        v_in = torch.einsum("bkm,bmd->bkd", inside_norm, v_mod)
        g_in = torch.einsum("bkm,bkmd->bkd", inside_norm, g)
        raw_in = torch.sum(inside_norm * s_raw_fused, dim=-1, keepdim=True)
        raw_out = torch.sum(outside_norm * s_raw_fused, dim=-1, keepdim=True)
        z_in = torch.sum(inside_norm * s_fused, dim=-1, keepdim=True)
        dur_pred = e_fin - s_fin

        match_feats = torch.cat(
            [g_in, t_ctx, v_in, raw_in, raw_in - raw_out, z_in, dur_pred],
            dim=-1,
        )
        clause_match_logits = self.match_head(match_feats).squeeze(-1)
        video_match_logit = 0.65 * clause_match_logits.mean(dim=-1) + 0.35 * clause_match_logits.min(dim=-1).values

        # ABRR boundary sharpness precision: 1 - mean normalized entropy of start & end distributions
        log_m = float(np.log(max(2, m_v)))
        ps_f = torch.clamp(p_start_global.float(), min=1e-6)
        pe_f = torch.clamp(p_end_global.float(), min=1e-6)
        ent_s = -(ps_f * torch.log(ps_f)).sum(dim=-1) / log_m
        ent_e = -(pe_f * torch.log(pe_f)).sum(dim=-1) / log_m
        clause_boundary_precision = torch.clamp(1.0 - 0.5 * (ent_s + ent_e), 0.0, 1.0)
        boundary_precision = clause_boundary_precision.mean(dim=-1)

        return {
            "pred_spans": ref_spans,
            "layer_spans": layer_spans,
            "p_start": p_start,
            "p_end": p_end,
            "p_start_global": p_start_global,
            "p_end_global": p_end_global,
            "inside_logits": inside_logits_last,
            "attn_maps": attn_maps,
            "grid": g,
            "tau": tau,
            "clause_match_logits": clause_match_logits,
            "video_match_logit": video_match_logit,
            "boundary_precision": boundary_precision,
            "clause_boundary_precision": clause_boundary_precision,
        }

    def predict_2d_span_maps(
        self,
        grid: torch.Tensor,
        tau: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute factored 2D upper-triangular `[tiou_logit, p05_logit]` over `(B, K, S)` from final grid `G`."""
        b_sz, k_ev, m_v, _ = grid.shape
        ta_np, tb_np = np.triu_indices(m_v)
        ta = torch.from_numpy(ta_np).long().to(grid.device)
        tb = torch.from_numpy(tb_np).long().to(grid.device)
        cnt = torch.clamp((tb - ta + 1).to(dtype=grid.dtype), min=1.0).view(1, 1, -1, 1)

        ga = self.span2d_a_proj(grid)[:, :, ta, :]
        gb = self.span2d_b_proj(grid)[:, :, tb, :]
        g_p = self.span2d_in_proj(grid)
        csum = torch.cat([torch.zeros((b_sz, k_ev, 1, 48), device=grid.device, dtype=grid.dtype), torch.cumsum(g_p, dim=2)], dim=2)
        g_in = (csum[:, :, tb + 1, :] - csum[:, :, ta, :]) / cnt

        tau_a = tau[:, ta]
        tau_b = tau[:, tb]
        dur_ab = torch.clamp(tau_b - tau_a, min=1e-4)
        pos4 = torch.stack([tau_a, tau_b, dur_ab, torch.log1p(dur_ab * 10.0) / 2.4], dim=-1).unsqueeze(1)
        h = ga + gb + g_in + self.span2d_pos_proj(pos4)
        out2d = self.span2d_head(h)
        return out2d[..., 0], out2d[..., 1], ta, tb

    def forward(
        self,
        *,
        frame_embs: Mapping[str, torch.Tensor],
        clause_embs: Mapping[str, torch.Tensor],
        pts_sec: torch.Tensor,
        duration_sec: torch.Tensor,
        word_shares: torch.Tensor | None = None,
        rel_ids: torch.Tensor | None = None,
        backbone_drop_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        return self.encode_and_decode(
            frame_embs=frame_embs,
            clause_embs=clause_embs,
            pts_sec=pts_sec,
            duration_sec=duration_sec,
            word_shares=word_shares,
            rel_ids=rel_ids,
            backbone_drop_mask=backbone_drop_mask,
        )


def compute_1d_giou_loss(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mean 1D Generalized IoU loss and per-clause tIoU `(B, K)`."""
    ps, pe = pred_spans[..., 0], pred_spans[..., 1]
    gs, ge = gt_spans[..., 0], gt_spans[..., 1]

    inter = torch.clamp(torch.minimum(pe, ge) - torch.maximum(ps, gs), min=0.0)
    dur_p = torch.clamp(pe - ps, min=1e-6)
    dur_g = torch.clamp(ge - gs, min=1e-6)
    union = torch.clamp(dur_p + dur_g - inter, min=1e-6)
    iou = inter / union
    enclosing = torch.clamp(torch.maximum(pe, ge) - torch.minimum(ps, gs), min=1e-6)
    giou = iou - (enclosing - union) / enclosing
    loss = (1.0 - giou).mean()
    return loss, iou


def compute_1d_wasserstein_distance(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
) -> torch.Tensor:
    """Exact 1D W1 distance between uniform distributions on `[s, e]` and `[g_s, g_e]` (TimeLens2)."""
    ps = pred_spans[..., 0].float()
    pe = pred_spans[..., 1].float()
    gs = gt_spans[..., 0].float()
    ge = gt_spans[..., 1].float()
    a = ps - gs
    b = pe - ge
    same_sign = (a * b) >= 0.0
    w_same = 0.5 * (a.abs() + b.abs())
    denom = torch.clamp((b - a).abs(), min=1e-6)
    w_cross = (a * a + b * b) / (2.0 * denom)
    return torch.where(same_sign, w_same, w_cross)


def compute_temporal_wasserstein_reward(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    eps: float = 0.02,
) -> torch.Tensor:
    """Scale-normalized Temporal Wasserstein reward `exp(-W1 / (dur_gt + eps))` in `(0, 1]`."""
    w1 = compute_1d_wasserstein_distance(pred_spans, gt_spans)
    dur_g = torch.clamp(gt_spans[..., 1].float() - gt_spans[..., 0].float(), min=1e-4)
    return torch.exp(-w1 / (dur_g + float(eps)))


def compute_temporal_w1_reward(
    pred_s: float,
    pred_e: float,
    gt_s: float,
    gt_e: float,
    *,
    alpha: float = 6.0,
) -> float:
    """Symmetric bounded 1D Wasserstein-1 interval reward `exp(-alpha * W1)` in `(0, 1]`."""
    p = torch.tensor([[[float(pred_s), max(float(pred_s) + 1e-6, float(pred_e))]]], dtype=torch.float32)
    g = torch.tensor([[[float(gt_s), max(float(gt_s) + 1e-6, float(gt_e))]]], dtype=torch.float32)
    w1 = float(compute_1d_wasserstein_distance(p, g).item())
    return float(np.exp(-float(alpha) * w1))


def compute_worst_clause_chain_loss(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    tau: float = 6.0,
) -> torch.Tensor:
    """Smooth LogSumExp soft-max over `(1 - GIoU_k)` focusing gradients on the weakest clause."""
    ps, pe = pred_spans[..., 0], pred_spans[..., 1]
    gs, ge = gt_spans[..., 0], gt_spans[..., 1]
    inter = torch.clamp(torch.minimum(pe, ge) - torch.maximum(ps, gs), min=0.0)
    dur_p = torch.clamp(pe - ps, min=1e-6)
    dur_g = torch.clamp(ge - gs, min=1e-6)
    union = torch.clamp(dur_p + dur_g - inter, min=1e-6)
    iou = inter / union
    enclosing = torch.clamp(torch.maximum(pe, ge) - torch.minimum(ps, gs), min=1e-6)
    giou = iou - (enclosing - union) / enclosing
    deficit = 1.0 - giou
    soft_worst = torch.logsumexp(float(tau) * deficit, dim=-1) / float(tau)
    return soft_worst.mean()


def compute_asymmetric_duration_loss(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    w_over: float = 1.0,
    w_under: float = 0.25,
    short_thresh: float = 0.15,
    short_boost: float = 1.5,
    eps: float = 0.01,
) -> torch.Tensor:
    """Penalize log duration ratio `(pred_dur + eps) / (gt_dur + eps)` asymmetrically for short events."""
    dur_p = torch.clamp(pred_spans[..., 1].float() - pred_spans[..., 0].float(), min=1e-4)
    dur_g = torch.clamp(gt_spans[..., 1].float() - gt_spans[..., 0].float(), min=1e-4)
    log_ratio = torch.log((dur_p + float(eps)) / (dur_g + float(eps)))
    pen = float(w_over) * F.relu(log_ratio).pow(2) + float(w_under) * F.relu(-log_ratio).pow(2)
    short_w = torch.where(dur_g < float(short_thresh), float(short_boost), 1.0)
    return (pen * short_w).mean()


def compute_center_regression_loss(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    min_gt_dur: float = 0.05,
    beta: float = 0.05,
) -> torch.Tensor:
    """Inverse-duration-weighted center SmoothL1 loss targeting displaced short/middle events."""
    cp = 0.5 * (pred_spans[..., 0].float() + pred_spans[..., 1].float())
    cg = 0.5 * (gt_spans[..., 0].float() + gt_spans[..., 1].float())
    dur_g = torch.clamp(gt_spans[..., 1].float() - gt_spans[..., 0].float(), min=float(min_gt_dur))
    inv_w = 1.0 / dur_g
    inv_w = inv_w / torch.clamp(inv_w.mean(dim=-1, keepdim=True), min=1e-6)
    err = F.smooth_l1_loss(cp, cg, reduction="none", beta=float(beta))
    return (err * inv_w).mean()


def compute_short_event_boundary_iou_loss(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    min_gt_dur: float = 0.05,
    tau: float = 6.0,
) -> torch.Tensor:
    """Inverse-duration-weighted 1D-GIoU loss combined with smooth-min chain quality surrogate."""
    ps, pe = pred_spans[..., 0].float(), pred_spans[..., 1].float()
    gs, ge = gt_spans[..., 0].float(), gt_spans[..., 1].float()
    inter = torch.clamp(torch.minimum(pe, ge) - torch.maximum(ps, gs), min=0.0)
    dur_p = torch.clamp(pe - ps, min=1e-6)
    dur_g = torch.clamp(ge - gs, min=1e-6)
    union = torch.clamp(dur_p + dur_g - inter, min=1e-6)
    iou = inter / union
    enclosing = torch.clamp(torch.maximum(pe, ge) - torch.minimum(ps, gs), min=1e-6)
    giou = iou - (enclosing - union) / enclosing
    deficit = 1.0 - giou

    inv_w = 1.0 / torch.clamp(dur_g, min=float(min_gt_dur))
    inv_w = inv_w / torch.clamp(inv_w.mean(dim=-1, keepdim=True), min=1e-6)
    weighted_mean = (deficit * inv_w).mean()
    soft_worst = (torch.logsumexp(float(tau) * deficit, dim=-1) / float(tau)).mean()
    return 0.65 * weighted_mean + 0.35 * soft_worst


def compute_strict_disjoint_order_loss(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    rel_ids: torch.Tensor | None = None,
    margin: float = 0.0,
    tolerance_sec: float = 1e-6,
    duration_sec: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Penalize chronological overlap when GT is strictly disjoint (matching multievent_evaluator tolerance).

    `RELATION_TO_ID`: 0=`start`, 1=`before` (e_{k-1} before e_k), 2=`after` (e_k before e_{k-1}),
    3=`simultaneous` (concurrent allowed), -1=`unknown` (not constrained).
    """
    k_ev = int(pred_spans.shape[1])
    if k_ev < 2:
        return pred_spans.new_zeros(())

    ps_prev = pred_spans[:, :-1, 0]
    pe_prev = pred_spans[:, :-1, 1]
    ps_curr = pred_spans[:, 1:, 0]
    pe_curr = pred_spans[:, 1:, 1]
    gs_prev = gt_spans[:, :-1, 0]
    ge_prev = gt_spans[:, :-1, 1]
    gs_curr = gt_spans[:, 1:, 0]
    ge_curr = gt_spans[:, 1:, 1]

    if duration_sec is None:
        tol_norm: torch.Tensor | float = float(max(0.0, tolerance_sec))
    elif isinstance(duration_sec, torch.Tensor):
        dur_t = torch.clamp(duration_sec.to(device=pred_spans.device, dtype=pred_spans.dtype), min=1e-3)
        while dur_t.ndim < gs_prev.ndim:
            dur_t = dur_t.unsqueeze(-1)
        tol_norm = float(max(0.0, tolerance_sec)) / dur_t
    else:
        tol_norm = float(max(0.0, tolerance_sec)) / max(1e-3, float(duration_sec))

    # Match multievent_evaluator._extract_gt_strict_order_pairs tolerance & start/end ordering
    disjoint_fwd = (ge_prev <= gs_curr + tol_norm) & (
        (gs_prev < gs_curr - tol_norm) | (ge_prev < ge_curr - tol_norm)
    )
    disjoint_rev = (ge_curr <= gs_prev + tol_norm) & (
        (gs_curr < gs_prev - tol_norm) | (ge_curr < ge_prev - tol_norm)
    )

    if rel_ids is not None:
        r_next = rel_ids[:, 1:]
        # 0 (`start`) / 1 (`before`): forward disjoint order; 2 (`after`): reverse disjoint order;
        # 3 (`simultaneous`) and -1 (`unknown`): unconstrained
        fwd_mask = disjoint_fwd & ((r_next == 0) | (r_next == 1))
        rev_mask = disjoint_rev & (r_next == 2)
    else:
        fwd_mask = disjoint_fwd
        rev_mask = torch.zeros_like(disjoint_fwd, dtype=torch.bool)

    allowed_fwd = torch.clamp(ge_prev - gs_curr, min=0.0)
    allowed_rev = torch.clamp(ge_curr - gs_prev, min=0.0)
    ov_fwd = F.relu((pe_prev - ps_curr) - allowed_fwd + float(margin))
    ov_rev = F.relu((pe_curr - ps_prev) - allowed_rev + float(margin))

    valid_mask = fwd_mask | rev_mask
    denom = valid_mask.float().sum()
    if float(denom.item()) < 0.5:
        return pred_spans.new_zeros(())
    total_ov = ov_fwd * fwd_mask.float() + ov_rev * rev_mask.float()
    return total_ov.sum() / denom


def compute_boundary_focal_distribution_loss(
    p_start: torch.Tensor,
    p_end: torch.Tensor,
    gt_spans: torch.Tensor,
    tau: torch.Tensor,
    *,
    gamma: float = 2.0,
    sigma: float = 0.03,
) -> torch.Tensor:
    """Focal-weighted KL divergence focusing gradients on misaligned/ambiguous start & end boundaries."""
    tau_f = tau.float()
    if tau_f.ndim == 2:
        tau_f = tau_f.unsqueeze(1)  # (B, 1, M)
    gs = gt_spans[..., 0:1].float()
    ge = gt_spans[..., 1:2].float()
    sig = max(1e-3, float(sigma))

    q_s = torch.exp(-0.5 * ((tau_f - gs) / sig) ** 2)
    q_s = q_s / torch.clamp(q_s.sum(dim=-1, keepdim=True), min=1e-6)
    q_e = torch.exp(-0.5 * ((tau_f - ge) / sig) ** 2)
    q_e = q_e / torch.clamp(q_e.sum(dim=-1, keepdim=True), min=1e-6)

    p_s = torch.clamp(p_start.float(), min=1e-6)
    p_s = p_s / torch.clamp(p_s.sum(dim=-1, keepdim=True), min=1e-6)
    p_e = torch.clamp(p_end.float(), min=1e-6)
    p_e = p_e / torch.clamp(p_e.sum(dim=-1, keepdim=True), min=1e-6)

    kl_s = (q_s * (torch.log(torch.clamp(q_s, min=1e-6)) - torch.log(torch.clamp(p_s, min=1e-6)))).sum(dim=-1)
    kl_e = (q_e * (torch.log(torch.clamp(q_e, min=1e-6)) - torch.log(torch.clamp(p_e, min=1e-6)))).sum(dim=-1)

    ov_s = torch.minimum(q_s, p_s).sum(dim=-1).clamp(0.0, 1.0)
    ov_e = torch.minimum(q_e, p_e).sum(dim=-1).clamp(0.0, 1.0)
    w_s = 0.2 + 0.8 * ((1.0 - ov_s) ** float(gamma))
    w_e = 0.2 + 0.8 * ((1.0 - ov_e) ** float(gamma))

    return 0.5 * ((w_s * kl_s).mean() + (w_e * kl_e).mean())


def compute_order_margin_loss(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    margin: float = 0.0,
) -> torch.Tensor:
    """Penalize chronological order inversions on non-overlapping and start-ordered GT pairs."""
    k_ev = pred_spans.shape[1]
    if k_ev < 2:
        return pred_spans.new_zeros(())

    ps, pe = pred_spans[..., 0], pred_spans[..., 1]
    gs, ge = gt_spans[..., 0], gt_spans[..., 1]

    strict_mask = (ge[:, :, None] <= gs[:, None, :] + 1e-4) & (
        (gs[:, :, None] < gs[:, None, :] - 1e-4) | (ge[:, :, None] < ge[:, None, :] - 1e-4)
    )
    inv_s = F.relu(ps[:, :, None] - ps[:, None, :] + float(margin))
    inv_e = F.relu(pe[:, :, None] - pe[:, None, :] + float(margin))
    strict_loss = (inv_s + inv_e) * strict_mask.to(pred_spans.dtype)

    idx = torch.arange(k_ev, device=pred_spans.device)
    seq_mask = (idx[:, None] < idx[None, :]).unsqueeze(0) & (gs[:, :, None] <= gs[:, None, :] + 1e-4)
    start_loss = F.relu(ps[:, :, None] - ps[:, None, :]) * seq_mask.to(pred_spans.dtype)

    denom = torch.clamp(strict_mask.sum() + seq_mask.sum(), min=1).to(pred_spans.dtype)
    return (strict_loss.sum() + 0.5 * start_loss.sum()) / denom


def compute_attention_alignment_loss(
    attn_maps: Sequence[torch.Tensor],
    p_start: torch.Tensor,
    p_end: torch.Tensor,
    tau: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    inside_logits: torch.Tensor | None = None,
    sharp_targets: bool = False,
) -> torch.Tensor:
    """Supervise inside-span mask (`inside_logits`/`attn_maps`) and boundary distributions `(p_start, p_end)`."""
    gs = gt_spans[..., 0:1]
    ge = gt_spans[..., 1:2]
    tau_k = tau.unsqueeze(1)

    dur_gt = torch.clamp(ge - gs, min=0.03)
    if sharp_targets:
        sigma = torch.clamp(dur_gt * 0.10, min=0.010, max=0.045)
        inside_hard = ((tau_k >= gs) & (tau_k <= ge)).to(tau.dtype)
        # Ensure short spans falling strictly between coarse frames still activate their nearest center frame
        empty_m = inside_hard.sum(dim=-1, keepdim=True) < 0.5
        if bool(torch.any(empty_m)):
            mid_gt = 0.5 * (gs + ge)
            nearest_idx = torch.argmin((tau_k - mid_gt).abs(), dim=-1, keepdim=True)
            nearest_oh = torch.zeros_like(inside_hard).scatter_(-1, nearest_idx, 1.0)
            inside_hard = torch.where(empty_m, nearest_oh, inside_hard)
    else:
        sigma = torch.clamp(dur_gt * 0.16, min=0.02, max=0.07)
        inside_hard = ((tau_k >= gs - 0.35 * sigma) & (tau_k <= ge + 0.35 * sigma)).to(tau.dtype)
    has_inside = inside_hard.sum(dim=-1) > 0.5

    if inside_logits is not None:
        l_in = F.binary_cross_entropy_with_logits(inside_logits, inside_hard)
    elif attn_maps:
        in_mass = torch.clamp((attn_maps[-1] * inside_hard).sum(dim=-1), min=1e-5, max=1.0)
        l_in = ((-torch.log(in_mass)) * has_inside.to(tau.dtype)).sum() / torch.clamp(has_inside.sum(), min=1).to(tau.dtype)
    else:
        l_in = tau.new_zeros(())

    tgt_s = torch.exp(-0.5 * ((tau_k - gs) / sigma) ** 2)
    tgt_s = tgt_s / torch.clamp(tgt_s.sum(dim=-1, keepdim=True), min=1e-6)
    tgt_e = torch.exp(-0.5 * ((tau_k - ge) / sigma) ** 2)
    tgt_e = tgt_e / torch.clamp(tgt_e.sum(dim=-1, keepdim=True), min=1e-6)

    l_bs = -(tgt_s * torch.log(torch.clamp(p_start, min=1e-6))).sum(dim=-1).mean()
    l_be = -(tgt_e * torch.log(torch.clamp(p_end, min=1e-6))).sum(dim=-1).mean()
    return 0.5 * l_in + 0.5 * (l_bs + l_be)


def _pava_isotonic(values: Sequence[float]) -> np.ndarray:
    """Apply non-decreasing Pool-Adjacent-Violators isotonic regression to `values`."""
    blocks: list[list[float]] = []
    for val in values:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]

    out = np.empty(len(values), dtype=np.float64)
    idx = 0
    for s_sum, cnt in blocks:
        mean_val = s_sum / cnt
        c_int = int(round(cnt))
        out[idx : idx + c_int] = mean_val
        idx += c_int
    return out


def enforce_monotonic_start_order(
    spans_sec: np.ndarray,
    duration_sec: float,
    *,
    min_dur_sec: float = 0.5,
    relations_to_prev: Sequence[str] | None = None,
) -> np.ndarray:
    """Minimally project start timestamps via relation-aware PAVA while preserving simultaneous/after/unknown."""
    arr = np.asarray(spans_sec, dtype=np.float64).copy()
    k_ev = arr.shape[0]
    dur = max(float(min_dur_sec) + 0.1, float(duration_sec))
    if k_ev == 0:
        return arr

    arr[:, 0] = np.clip(arr[:, 0], 0.0, dur - min_dur_sec)
    arr[:, 1] = np.clip(np.maximum(arr[:, 0] + min_dur_sec, arr[:, 1]), min_dur_sec, dur)
    if k_ev == 1:
        return arr

    durs = np.maximum(min_dur_sec, arr[:, 1] - arr[:, 0])
    if relations_to_prev is None:
        if np.all(np.diff(arr[:, 0]) >= -1e-6):
            return arr
        iso_starts = np.clip(_pava_isotonic(arr[:, 0]), 0.0, dur - min_dur_sec)
        arr[:, 0] = iso_starts
        arr[:, 1] = np.clip(np.maximum(arr[:, 0] + min_dur_sec, arr[:, 0] + durs), min_dur_sec, dur)
        return arr

    eff_rels = [
        "start" if i == 0 else str(relations_to_prev[i] if i < len(relations_to_prev) else "unknown").strip().lower()
        for i in range(k_ev)
    ]
    starts = arr[:, 0].copy()
    i = 1
    while i < k_ev:
        rel_i = eff_rels[i]
        if rel_i not in ("before", "after"):
            i += 1
            continue
        seg_start = i - 1
        while i < k_ev and eff_rels[i] == rel_i:
            i += 1
        seg_end = i  # exclusive, slice is [seg_start : seg_end]
        seg_vals = starts[seg_start:seg_end]
        if rel_i == "before":
            if np.any(np.diff(seg_vals) < -1e-6):
                starts[seg_start:seg_end] = _pava_isotonic(seg_vals)
        else:
            # Reverse-narrated 'after': earlier index starts at or after later index (s_j >= s_{j+1})
            if np.any(np.diff(seg_vals) > 1e-6):
                starts[seg_start:seg_end] = -_pava_isotonic(-seg_vals)

    arr[:, 0] = np.clip(starts, 0.0, dur - min_dur_sec)
    arr[:, 1] = np.clip(np.maximum(arr[:, 0] + min_dur_sec, arr[:, 0] + durs), min_dur_sec, dur)
    return arr


def resolve_adjacent_span_overlaps(
    spans_sec: np.ndarray,
    inside_probs: np.ndarray,
    timestamps_sec: np.ndarray | Sequence[float],
    duration_sec: float,
    *,
    relations_to_prev: Sequence[str] | None = None,
    alpha: float = 0.5,
    coactive_thresh: float = 0.55,
    min_overlap_sec: float = 0.25,
    min_dur_sec: float = 0.5,
) -> np.ndarray:
    """Trim spurious adjacent span bleed using inside-span co-activation gating."""
    arr = enforce_monotonic_start_order(
        spans_sec,
        duration_sec,
        min_dur_sec=min_dur_sec,
        relations_to_prev=relations_to_prev,
    )
    k_ev = int(arr.shape[0])
    dur = max(float(min_dur_sec) + 0.1, float(duration_sec))
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    pin = np.asarray(inside_probs, dtype=np.float64)
    eff_alpha = float(np.clip(alpha, 0.0, 1.0))
    if k_ev < 2 or eff_alpha <= 0.0 or pin.shape[0] != k_ev or ts.size == 0 or pin.shape[1] != ts.size:
        return arr

    for k in range(k_ev - 1):
        if relations_to_prev is not None and (k + 1) < len(relations_to_prev):
            if str(relations_to_prev[k + 1]).strip().lower() == "simultaneous":
                continue
        ek = float(arr[k, 1])
        sk1 = float(arr[k + 1, 0])
        if ek <= sk1 + float(min_overlap_sec):
            continue
        idxs = np.where((ts >= sk1) & (ts <= ek))[0]
        if idxs.size == 0:
            continue
        p_cur = pin[k, idxs]
        p_nxt = pin[k + 1, idxs]
        coact = float(np.mean(np.minimum(p_cur, p_nxt)))
        if coact >= float(coactive_thresh):
            continue
        if idxs.size >= 2:
            best_j = int(np.argmax(np.cumsum(p_cur - p_nxt)))
            t_cut = float(ts[idxs[best_j]])
        else:
            t_cut = 0.5 * (sk1 + ek)
        new_ek = (1.0 - eff_alpha) * ek + eff_alpha * t_cut
        new_sk1 = (1.0 - eff_alpha) * sk1 + eff_alpha * t_cut
        arr[k, 1] = max(float(arr[k, 0]) + float(min_dur_sec), min(dur, new_ek))
        arr[k + 1, 0] = min(float(arr[k + 1, 1]) - float(min_dur_sec), max(0.0, new_sk1))

    return enforce_monotonic_start_order(
        arr,
        dur,
        min_dur_sec=min_dur_sec,
        relations_to_prev=relations_to_prev,
    )


def compute_seed_consensus_scores(seed_spans_list: Sequence[np.ndarray]) -> np.ndarray:
    """Compute per-clause mean pairwise 1D tIoU across ensemble seeds (`(K,)` or `(B, K)`)."""
    if not seed_spans_list:
        raise ValueError("seed_spans_list must be non-empty")
    arr = np.asarray(seed_spans_list, dtype=np.float64)
    if arr.shape[0] <= 1:
        return np.ones(arr.shape[1:-1], dtype=np.float64)
    n_seeds = int(arr.shape[0])
    pair_sum = np.zeros(arr.shape[1:-1], dtype=np.float64)
    pair_cnt = 0
    for i in range(n_seeds):
        si, ei = arr[i, ..., 0], arr[i, ..., 1]
        di = np.maximum(1e-6, ei - si)
        for j in range(i + 1, n_seeds):
            sj, ej = arr[j, ..., 0], arr[j, ..., 1]
            dj = np.maximum(1e-6, ej - sj)
            inter = np.maximum(0.0, np.minimum(ei, ej) - np.maximum(si, sj))
            union = np.maximum(1e-6, di + dj - inter)
            pair_sum += inter / union
            pair_cnt += 1
    return pair_sum / float(max(1, pair_cnt))


def fuse_multiscale_event_chains(
    coarse: EventChainLocalizationResult,
    fine: EventChainLocalizationResult,
    *,
    coarse_consensus: Sequence[float] | np.ndarray,
    fine_consensus: Sequence[float] | np.ndarray,
    duration_sec: float,
    temp: float = 4.0,
    base_fine_weight: float = 0.5,
    k4_fine_bonus: float = 0.0,
    min_dur_sec: float = 0.5,
) -> EventChainLocalizationResult:
    """Fuse coarse (48f) and fine (128f) spans per clause weighted by seed consensus."""
    k_ev = len(fine.spans)
    if k_ev == 0 or len(coarse.spans) != k_ev:
        return fine
    c_cons = np.asarray(coarse_consensus, dtype=np.float64)
    f_cons = np.asarray(fine_consensus, dtype=np.float64)
    dur = max(float(min_dur_sec) + 0.1, float(duration_sec))
    bias = float(base_fine_weight) + (float(k4_fine_bonus) if k_ev >= 4 else 0.0)
    bias = float(np.clip(bias, 1e-4, 1.0 - 1e-4))
    logit_bias = float(np.log(bias / (1.0 - bias)))

    raw_spans = np.zeros((k_ev, 2), dtype=np.float64)
    for k in range(k_ev):
        diff = float(f_cons[k] - c_cons[k]) if (k < len(f_cons) and k < len(c_cons)) else 0.0
        w_f = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(temp) * diff + logit_bias))))
        sc, ec = float(coarse.spans[k].start_sec), float(coarse.spans[k].end_sec)
        sf, ef = float(fine.spans[k].start_sec), float(fine.spans[k].end_sec)
        raw_spans[k, 0] = (1.0 - w_f) * sc + w_f * sf
        raw_spans[k, 1] = (1.0 - w_f) * ec + w_f * ef

    proj = enforce_monotonic_start_order(
        raw_spans,
        dur,
        min_dur_sec=min_dur_sec,
        relations_to_prev=[sp.relation_to_prev for sp in fine.spans],
    )
    new_spans: list[EventSpanPrediction] = []
    for k, sp_f in enumerate(fine.spans):
        st_s, et_s = round(float(proj[k, 0]), 4), round(float(proj[k, 1]), 4)
        new_spans.append(
            EventSpanPrediction(
                clause_id=sp_f.clause_id,
                clause_text=sp_f.clause_text,
                relation_to_prev=sp_f.relation_to_prev,
                start_sec=st_s,
                end_sec=et_s,
                anchor_index=sp_f.anchor_index,
                anchor_sec=round(0.5 * (st_s + et_s), 4),
                start_frame_index=sp_f.start_frame_index,
                end_frame_index=sp_f.end_frame_index,
                score=float(0.5 * (coarse.spans[k].score + sp_f.score)),
                status=sp_f.status,
            )
        )
    overall_s = min(sp.start_sec for sp in new_spans)
    overall_e = max(sp.end_sec for sp in new_spans)
    scores = [sp.score for sp in new_spans]
    return EventChainLocalizationResult(
        total_score=float(sum(scores)),
        avg_score=float(np.mean(scores)),
        reverse_avg_score=fine.reverse_avg_score,
        directional_order_margin=fine.directional_order_margin,
        spans=tuple(new_spans),
        overall_start_sec=overall_s,
        overall_end_sec=overall_e,
        all_supported=all(sp.status == "supported" for sp in new_spans),
    )


def refine_spans_with_2d_iou_map(
    reg_spans_sec: np.ndarray,
    tiou_2d_probs: np.ndarray,
    p05_2d_probs: np.ndarray,
    ta: np.ndarray,
    tb: np.ndarray,
    timestamps_sec: np.ndarray | Sequence[float],
    duration_sec: float,
    *,
    gain_thresh: float = 0.10,
    blend_alpha: float = 1.0,
    p05_weight: float = 0.5,
    use_pairwise_dp: bool = False,
    max_ov_ratio: float = 0.50,
    min_dur_sec: float = 0.5,
    relations_to_prev: Sequence[str] | None = None,
) -> np.ndarray:
    """Refine continuous `(K, 2)` span predictions using IoU-aware 2D upper-triangular quality maps."""
    reg = np.asarray(reg_spans_sec, dtype=np.float64)
    k_ev = int(reg.shape[0]) if reg.ndim == 2 else 0
    dur = max(float(min_dur_sec) + 0.1, float(duration_sec))
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    m_v = int(ts.size)
    if k_ev == 0 or m_v == 0:
        return enforce_monotonic_start_order(
            reg, dur, min_dur_sec=min_dur_sec, relations_to_prev=relations_to_prev
        )

    t2d = np.asarray(tiou_2d_probs, dtype=np.float64)
    p05 = np.asarray(p05_2d_probs, dtype=np.float64)
    ta_i = np.asarray(ta, dtype=np.int64)
    tb_i = np.asarray(tb, dtype=np.int64)
    if t2d.shape != (k_ev, ta_i.size) or p05.shape != (k_ev, ta_i.size) or ta_i.size == 0:
        return enforce_monotonic_start_order(
            reg, dur, min_dur_sec=min_dur_sec, relations_to_prev=relations_to_prev
        )

    pw = float(np.clip(p05_weight, 0.0, 1.0))
    q = (1.0 - pw) * t2d + pw * p05
    alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    le_l, re_l = _voronoi_frame_edges(ts.tolist(), v_dur_sec=dur)
    le = np.asarray(le_l, dtype=np.float64)
    re = np.asarray(re_l, dtype=np.float64)
    cell_starts = le[ta_i]
    cell_ends = np.maximum(cell_starts + float(min_dur_sec), re[tb_i])

    out = reg.copy()
    if use_pairwise_dp:
        emit = np.full((k_ev, m_v, m_v), -1e4, dtype=np.float64)
        emit[:, ta_i, tb_i] = q
        dp_res = _solve_pairwise_soft_dp(
            emit,
            timestamps_sec=ts.tolist(),
            v_dur_sec=dur,
            use_pts_space=True,
            max_ov_ratio=float(max_ov_ratio),
        )
        if dp_res is not None:
            _, idxs = dp_res
            for k, (a_k, b_k) in enumerate(idxs):
                ds = float(le[a_k])
                de = max(ds + float(min_dur_sec), float(re[b_k]))
                out[k, 0] = (1.0 - alpha) * float(reg[k, 0]) + alpha * ds
                out[k, 1] = (1.0 - alpha) * float(reg[k, 1]) + alpha * de
        return enforce_monotonic_start_order(
            out, dur, min_dur_sec=min_dur_sec, relations_to_prev=relations_to_prev
        )

    for k in range(k_ev):
        rs, re_val = float(reg[k, 0]), float(reg[k, 1])
        inter = np.maximum(0.0, np.minimum(re_val, cell_ends) - np.maximum(rs, cell_starts))
        union = np.maximum(1e-6, (re_val - rs) + (cell_ends - cell_starts) - inter)
        dist2 = (cell_starts - rs) ** 2 + (cell_ends - re_val) ** 2
        reg_idx = int(np.argmax((inter / union) - 1e-6 * dist2))
        best_idx = int(np.argmax(q[k]))
        if float(q[k, best_idx] - q[k, reg_idx]) > float(gain_thresh):
            out[k, 0] = (1.0 - alpha) * rs + alpha * float(cell_starts[best_idx])
            out[k, 1] = (1.0 - alpha) * re_val + alpha * float(cell_ends[best_idx])

    return enforce_monotonic_start_order(
        out, dur, min_dur_sec=min_dur_sec, relations_to_prev=relations_to_prev
    )


def _prepare_single_disagreement_window(
    base_spans_sec: np.ndarray | Sequence[Sequence[float]],
    seed_consensus: np.ndarray | Sequence[float],
    dense_timestamps_sec: np.ndarray | Sequence[float],
    dense_clause_scores: np.ndarray | None,
    duration_sec: float,
    *,
    enabled: bool,
    consensus_thresh: float,
    window_margin_sec: float,
    min_window_points: int,
    min_dur_sec: float,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Validate inputs and extract target index, local window indices, and clause scores."""
    base = np.asarray(base_spans_sec, dtype=np.float64).copy()
    k_ev = int(base.shape[0]) if base.ndim == 2 else 0
    if not enabled or k_ev == 0:
        return base, {"_fail": {"applied": False, "reason": "disabled", "window_pts_count": 0}}

    cons = np.asarray(seed_consensus, dtype=np.float64).reshape(-1)
    if cons.size != k_ev:
        return base, {"_fail": {"applied": False, "reason": "consensus_shape_mismatch", "window_pts_count": 0}}

    k_star = int(np.argmin(cons))
    min_cons = float(cons[k_star])
    if min_cons >= float(consensus_thresh):
        return base, {
            "_fail": {
                "applied": False,
                "reason": "high_consensus",
                "target_event_index": k_star,
                "min_consensus": min_cons,
                "window_pts_count": 0,
            }
        }

    dur = max(float(min_dur_sec) + 0.1, float(duration_sec))
    ts = np.asarray(dense_timestamps_sec, dtype=np.float64).reshape(-1)
    s_k, e_k = float(base[k_star, 0]), float(base[k_star, 1])
    win_lo = max(0.0, s_k - max(0.0, float(window_margin_sec)))
    win_hi = min(dur, e_k + max(0.0, float(window_margin_sec)))
    win_indices = np.where((ts >= win_lo) & (ts <= win_hi))[0]
    win_count = int(win_indices.size)

    if win_count < int(min_window_points) or dense_clause_scores is None:
        return base, {
            "_fail": {
                "applied": False,
                "reason": "insufficient_dense_coverage",
                "target_event_index": k_star,
                "min_consensus": min_cons,
                "window_pts_count": win_count,
            }
        }

    scores_arr = np.asarray(dense_clause_scores, dtype=np.float64)
    if scores_arr.ndim == 2 and scores_arr.shape[0] == k_ev:
        ev_scores = scores_arr[k_star]
    elif scores_arr.ndim == 1:
        ev_scores = scores_arr
    else:
        return base, {
            "_fail": {
                "applied": False,
                "reason": "invalid_dense_scores_shape",
                "target_event_index": k_star,
                "window_pts_count": win_count,
            }
        }

    if ev_scores.size != ts.size:
        return base, {
            "_fail": {
                "applied": False,
                "reason": "dense_scores_ts_mismatch",
                "target_event_index": k_star,
                "window_pts_count": win_count,
            }
        }

    win_clause = ev_scores[win_indices]
    if not np.all(np.isfinite(win_clause)) or float(np.ptp(win_clause)) < 1e-8:
        return base, {
            "_fail": {
                "applied": False,
                "reason": "flat_or_invalid_scores",
                "target_event_index": k_star,
                "window_pts_count": win_count,
            }
        }

    return base, {
        "k_star": k_star,
        "k_ev": k_ev,
        "min_cons": min_cons,
        "dur": dur,
        "ts": ts,
        "win_indices": win_indices,
        "win_clause": win_clause,
    }


def _expand_peak_and_blend_single_event(
    base: np.ndarray,
    *,
    k_star: int,
    k_ev: int,
    min_cons: float,
    dur: float,
    ts: np.ndarray,
    win_indices: np.ndarray,
    win_scores: np.ndarray,
    score_quantile: float,
    blend_alpha: float,
    min_dur_sec: float,
    peak_local_override: int | None = None,
    relations_to_prev: Sequence[str] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Expand peak-prominence region inside `win_scores`, blend with `base[k_star]`, and enforce order bounds."""
    win_count = int(win_indices.size)
    if not np.all(np.isfinite(win_scores)) or float(np.ptp(win_scores)) < 1e-8:
        return base, {
            "applied": False,
            "reason": "flat_or_invalid_scores",
            "target_event_index": k_star,
            "window_pts_count": win_count,
        }

    peak_local = int(peak_local_override) if peak_local_override is not None else int(np.argmax(win_scores))
    lo_ref = float(np.quantile(win_scores, 0.25))
    hi_ref = float(win_scores[peak_local])
    thresh = lo_ref + float(np.clip(score_quantile, 0.0, 1.0)) * (hi_ref - lo_ref)
    left_local = peak_local
    while left_local > 0 and float(win_scores[left_local - 1]) >= thresh:
        left_local -= 1
    right_local = peak_local
    while right_local + 1 < win_count and float(win_scores[right_local + 1]) >= thresh:
        right_local += 1

    le_list, re_list = _voronoi_frame_edges(ts.tolist(), v_dur_sec=dur)
    peak_s = float(le_list[int(win_indices[left_local])])
    peak_e = max(peak_s + float(min_dur_sec), float(re_list[int(win_indices[right_local])]))

    s_k, e_k = float(base[k_star, 0]), float(base[k_star, 1])
    alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    cand_s = (1.0 - alpha) * s_k + alpha * peak_s
    cand_e = (1.0 - alpha) * e_k + alpha * peak_e

    rel_prev = (
        str(relations_to_prev[k_star]).strip().lower()
        if (relations_to_prev is not None and k_star > 0 and k_star < len(relations_to_prev))
        else ("before" if k_star > 0 else "start")
    )
    rel_next = (
        str(relations_to_prev[k_star + 1]).strip().lower()
        if (relations_to_prev is not None and (k_star + 1) < len(relations_to_prev))
        else ("before" if (k_star + 1) < k_ev else "end")
    )

    lo_s = float(base[k_star - 1, 0]) if (k_star > 0 and rel_prev == "before") else 0.0
    hi_s = float(base[k_star + 1, 0]) if ((k_star + 1) < k_ev and rel_next == "before") else (dur - float(min_dur_sec))
    lo_e = float(base[k_star - 1, 1]) if (k_star > 0 and rel_prev == "before") else float(min_dur_sec)
    hi_e = float(base[k_star + 1, 1]) if ((k_star + 1) < k_ev and rel_next == "before") else dur

    if lo_s > hi_s or lo_e > hi_e:
        return base, {
            "applied": False,
            "reason": "order_bounds_infeasible",
            "target_event_index": k_star,
            "window_pts_count": win_count,
        }

    new_s = float(np.clip(cand_s, lo_s, min(hi_s, dur - float(min_dur_sec))))
    new_e = float(np.clip(cand_e, max(lo_e, new_s + float(min_dur_sec)), hi_e))
    if (new_e - new_s) < float(min_dur_sec) - 1e-6 or new_s > hi_s + 1e-6 or new_e > hi_e + 1e-6:
        return base, {
            "applied": False,
            "reason": "order_or_duration_rejected",
            "target_event_index": k_star,
            "window_pts_count": win_count,
        }

    if abs(new_s - s_k) < 1e-4 and abs(new_e - e_k) < 1e-4:
        return base, {
            "applied": False,
            "reason": "no_significant_change",
            "target_event_index": k_star,
            "window_pts_count": win_count,
        }

    out = base.copy()
    out[k_star, 0] = round(new_s, 4)
    out[k_star, 1] = round(new_e, 4)
    meta: dict[str, Any] = {
        "applied": True,
        "reason": "refined_single_disagreement_event",
        "target_event_index": k_star,
        "min_consensus": min_cons,
        "window_pts_count": win_count,
        "old_span": [round(s_k, 4), round(e_k, 4)],
        "new_span": [float(out[k_star, 0]), float(out[k_star, 1])],
    }
    if extra_meta:
        meta.update(extra_meta)
    return out, meta


def calibrate_overlength_spans_with_peak_support(
    spans: np.ndarray | Sequence[Sequence[float]],
    dense_curves: np.ndarray | None,
    video_dur: float,
    *,
    timestamps_sec: np.ndarray | Sequence[float] | None = None,
    relations_to_prev: Sequence[str] | None = None,
    min_video_dur: float = 90.0,
    min_pred_dur: float = 25.0,
    min_k: int = 3,
    min_z_peak: float = 1.6,
    c_thresh: float = 0.50,
    blend_alpha: float = 0.70,
    min_dur_sec: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Selectively tighten hedged wide spans (>25s) on long videos (>90s, K>=3) around sharp curve peaks."""
    base = np.asarray(spans, dtype=np.float64).copy()
    dur = max(1e-3, float(video_dur))
    if base.ndim != 2 or base.shape[1] != 2:
        return base, {"applied": False, "reason": "invalid_spans"}
    k_ev = int(base.shape[0])
    if k_ev < int(min_k) or dur <= float(min_video_dur) or dense_curves is None:
        return base, {"applied": False, "reason": "skip_guard"}
    curves = np.asarray(dense_curves, dtype=np.float64)
    if curves.ndim != 2 or curves.shape[0] < k_ev or curves.shape[1] < 4:
        return base, {"applied": False, "reason": "invalid_curves"}

    m_pts = int(curves.shape[1])
    if timestamps_sec is not None and len(timestamps_sec) == m_pts:
        ts = np.asarray(timestamps_sec, dtype=np.float64)
    else:
        ts = (np.arange(m_pts, dtype=np.float64) + 0.5) * (dur / float(m_pts))
    le_list, re_list = _voronoi_frame_edges(ts.tolist(), v_dur_sec=dur)

    out = base.copy()
    cal_indices: list[int] = []
    alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    for k in range(k_ev):
        s_k, e_k = float(out[k, 0]), float(out[k, 1])
        pred_dur = e_k - s_k
        if pred_dur <= float(min_pred_dur):
            continue
        win_idx = np.where((ts >= s_k) & (ts <= e_k))[0]
        if win_idx.size < 4:
            continue
        w_sc = curves[k, win_idx]
        if not np.all(np.isfinite(w_sc)):
            continue
        mu = float(np.mean(w_sc))
        sd = float(np.std(w_sc))
        if sd < 1e-6:
            continue
        pk_local = int(np.argmax(w_sc))
        pk_val = float(w_sc[pk_local])
        if (pk_val - mu) / sd < float(min_z_peak):
            continue
        med = float(np.median(w_sc))
        thresh = med + float(np.clip(c_thresh, 0.0, 1.0)) * (pk_val - med)
        l_loc, r_loc = pk_local, pk_local
        while l_loc > 0 and float(w_sc[l_loc - 1]) >= thresh:
            l_loc -= 1
        while r_loc + 1 < win_idx.size and float(w_sc[r_loc + 1]) >= thresh:
            r_loc += 1
        tight_s = float(le_list[int(win_idx[l_loc])])
        tight_e = max(tight_s + float(min_dur_sec), float(re_list[int(win_idx[r_loc])]))
        if (tight_e - tight_s) >= 0.75 * pred_dur:
            continue
        cand_s = (1.0 - alpha) * s_k + alpha * tight_s
        cand_e = max(cand_s + float(min_dur_sec), (1.0 - alpha) * e_k + alpha * tight_e)
        out[k, 0] = max(0.0, min(dur - float(min_dur_sec), cand_s))
        out[k, 1] = min(dur, max(out[k, 0] + float(min_dur_sec), cand_e))
        cal_indices.append(k)

    if not cal_indices:
        return base, {"applied": False, "reason": "no_sharp_overlength_peak"}

    out = enforce_monotonic_start_order(
        out,
        dur,
        relations_to_prev=relations_to_prev,
        min_dur_sec=float(min_dur_sec),
    )
    out = np.round(out, 4)
    return out, {"applied": True, "calibrated_indices": cal_indices}


def compute_anchor_frame_self_similarity(
    frame_embeddings_by_backbone: Mapping[str, np.ndarray],
    anchor_frame_idx: int,
) -> np.ndarray:
    """Compute averaged L2-normalized cosine similarity between every frame and `anchor_frame_idx`."""
    sim_acc: np.ndarray | None = None
    n_bbs = 0
    for arr in frame_embeddings_by_backbone.values():
        f_arr = np.asarray(arr, dtype=np.float32)
        if f_arr.ndim != 2 or f_arr.shape[0] == 0:
            continue
        idx_a = max(0, min(f_arr.shape[0] - 1, int(anchor_frame_idx)))
        norms = np.maximum(np.linalg.norm(f_arr, axis=-1, keepdims=True), 1e-12)
        f_norm = f_arr / norms
        anc_vec = f_norm[idx_a]
        s_b = (f_norm @ anc_vec).astype(np.float64)
        sim_acc = s_b if sim_acc is None else (sim_acc + s_b)
        n_bbs += 1
    if sim_acc is None or n_bbs == 0:
        return np.zeros((0,), dtype=np.float64)
    return sim_acc / float(n_bbs)


def refine_single_disagreement_event_with_dense_pts(
    base_spans_sec: np.ndarray | Sequence[Sequence[float]],
    seed_consensus: np.ndarray | Sequence[float],
    dense_timestamps_sec: np.ndarray | Sequence[float],
    dense_frame_scores: np.ndarray | None,
    duration_sec: float,
    *,
    enabled: bool = False,
    consensus_thresh: float = 0.60,
    window_margin_sec: float = 4.0,
    min_window_points: int = 4,
    score_quantile: float = 0.65,
    blend_alpha: float = 0.50,
    min_dur_sec: float = 0.5,
    relations_to_prev: Sequence[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine at most one low-consensus event span using dense PTS clause similarity inside its window."""
    base, prep = _prepare_single_disagreement_window(
        base_spans_sec,
        seed_consensus,
        dense_timestamps_sec,
        dense_frame_scores,
        duration_sec,
        enabled=enabled,
        consensus_thresh=consensus_thresh,
        window_margin_sec=window_margin_sec,
        min_window_points=min_window_points,
        min_dur_sec=min_dur_sec,
    )
    if "_fail" in prep:
        return base, dict(prep["_fail"])
    return _expand_peak_and_blend_single_event(
        base,
        k_star=int(prep["k_star"]),
        k_ev=int(prep["k_ev"]),
        min_cons=float(prep["min_cons"]),
        dur=float(prep["dur"]),
        ts=prep["ts"],
        win_indices=prep["win_indices"],
        win_scores=prep["win_clause"],
        score_quantile=score_quantile,
        blend_alpha=blend_alpha,
        min_dur_sec=min_dur_sec,
        relations_to_prev=relations_to_prev,
        extra_meta={"anchor_mode": "clause_frame_cosine"},
    )


def refine_single_disagreement_event_anchor_frame(
    base_spans_sec: np.ndarray | Sequence[Sequence[float]],
    seed_consensus: np.ndarray | Sequence[float],
    dense_timestamps_sec: np.ndarray | Sequence[float],
    dense_clause_scores: np.ndarray | None,
    dense_frame_embeddings_by_backbone: Mapping[str, np.ndarray] | None,
    duration_sec: float,
    *,
    enabled: bool = False,
    consensus_thresh: float = 0.60,
    window_margin_sec: float = 4.0,
    min_window_points: int = 4,
    score_quantile: float = 0.65,
    blend_alpha: float = 0.50,
    min_dur_sec: float = 0.5,
    relations_to_prev: Sequence[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine disagreement event using GRAIL-V anchor-frame self-similarity chosen solely by clause cosine."""
    base, prep = _prepare_single_disagreement_window(
        base_spans_sec,
        seed_consensus,
        dense_timestamps_sec,
        dense_clause_scores,
        duration_sec,
        enabled=enabled,
        consensus_thresh=consensus_thresh,
        window_margin_sec=window_margin_sec,
        min_window_points=min_window_points,
        min_dur_sec=min_dur_sec,
    )
    if "_fail" in prep:
        return base, dict(prep["_fail"])
    if not dense_frame_embeddings_by_backbone:
        return base, {
            "applied": False,
            "reason": "insufficient_dense_coverage",
            "target_event_index": int(prep["k_star"]),
            "min_consensus": float(prep["min_cons"]),
            "window_pts_count": int(prep["win_indices"].size),
        }

    win_indices = prep["win_indices"]
    anchor_local = int(np.argmax(prep["win_clause"]))
    anchor_global = int(win_indices[anchor_local])
    self_sims = compute_anchor_frame_self_similarity(dense_frame_embeddings_by_backbone, anchor_global)
    if self_sims.size != prep["ts"].size:
        return base, {
            "applied": False,
            "reason": "dense_scores_ts_mismatch",
            "target_event_index": int(prep["k_star"]),
            "window_pts_count": int(win_indices.size),
        }

    return _expand_peak_and_blend_single_event(
        base,
        k_star=int(prep["k_star"]),
        k_ev=int(prep["k_ev"]),
        min_cons=float(prep["min_cons"]),
        dur=float(prep["dur"]),
        ts=prep["ts"],
        win_indices=win_indices,
        win_scores=self_sims[win_indices],
        score_quantile=score_quantile,
        blend_alpha=blend_alpha,
        min_dur_sec=min_dur_sec,
        peak_local_override=anchor_local,
        relations_to_prev=relations_to_prev,
        extra_meta={"anchor_mode": "anchor_frame_cosine", "anchor_frame_index": anchor_global},
    )


def save_vpg_checkpoint(
    model: CrossModalVPGTransformer,
    path: str | Path,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Save `CrossModalVPGTransformer` state_dict and architecture config."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_type": "CrossModalVPGTransformer",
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
        "state_dict": model.state_dict(),
    }
    if extra_meta:
        payload["extra_meta"] = dict(extra_meta)
    torch.save(payload, out)
    return out


def load_vpg_checkpoint(path: str | Path, *, device: str | torch.device = "cpu") -> CrossModalVPGTransformer:
    """Load `CrossModalVPGTransformer` from a saved checkpoint."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = CrossModalVPGTransformer(
        backbone_dims=ckpt["backbone_dims"],
        d_model=int(ckpt["d_model"]),
        d_grid=int(ckpt.get("d_grid", 128)),
        n_heads=int(ckpt["n_heads"]),
        n_enc_layers=int(ckpt["n_enc_layers"]),
        n_dec_layers=int(ckpt["n_dec_layers"]),
        dropout=float(ckpt.get("dropout", 0.22)),
        min_span_dur=float(ckpt.get("min_span_dur", 0.015)),
        adapter_bottleneck=int(ckpt.get("adapter_bottleneck", 0)),
        peak_window_radius=int(ckpt.get("peak_window_radius", 0)),
        use_relation_prior=bool(ckpt.get("use_relation_prior", False)),
        use_motion_tokens=bool(ckpt.get("use_motion_tokens", False)),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


class JointVPGTransformerGrounder:
    """Inference wrapper supporting multi-seed continuous ensemble & DMR-JRG match scoring."""

    def __init__(
        self,
        models: Sequence[CrossModalVPGTransformer],
        *,
        device: str | torch.device = "cpu",
        apply_order_projection: bool = True,
        span_agg: str = "mean",
        overlap_trim_alpha: float = 0.0,
        overlap_coactive_thresh: float = 0.55,
        span2d_mode: str = "off",
        span2d_gain_thresh: float = 0.10,
        span2d_blend: float = 1.0,
    ) -> None:
        if not models:
            raise ValueError("JointVPGTransformerGrounder requires at least one model")
        agg = str(span_agg).strip().lower()
        if agg not in ("mean", "median"):
            raise ValueError(f"Unsupported span_agg={span_agg!r}; expected 'mean' or 'median'")
        s2d = str(span2d_mode).strip().lower()
        if s2d not in ("off", "gated", "dp"):
            raise ValueError(f"Unsupported span2d_mode={span2d_mode!r}; expected 'off', 'gated', or 'dp'")
        self.device = torch.device(device)
        self.models = [m.to(self.device).eval() for m in models]
        self.apply_order_projection = bool(apply_order_projection)
        self.span_agg = agg
        self.overlap_trim_alpha = float(overlap_trim_alpha)
        self.overlap_coactive_thresh = float(overlap_coactive_thresh)
        self.span2d_mode = s2d
        self.span2d_gain_thresh = float(span2d_gain_thresh)
        self.span2d_blend = float(span2d_blend)
        self.backbone_names = self.models[0].backbone_names
        self.last_boundary_precision: float = 0.0
        self.last_seed_consensus: np.ndarray | None = None
        self.last_batch_seed_consensus: list[np.ndarray] = []
        self.last_event_signals: dict[str, np.ndarray] | None = None
        self.last_batch_event_signals: list[dict[str, np.ndarray]] = []

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        apply_order_projection: bool = True,
        span_agg: str = "mean",
        overlap_trim_alpha: float = 0.0,
        overlap_coactive_thresh: float = 0.55,
        span2d_mode: str = "off",
        span2d_gain_thresh: float = 0.10,
        span2d_blend: float = 1.0,
    ) -> "JointVPGTransformerGrounder":
        return cls.from_dirs(
            [model_dir],
            device=device,
            apply_order_projection=apply_order_projection,
            span_agg=span_agg,
            overlap_trim_alpha=overlap_trim_alpha,
            overlap_coactive_thresh=overlap_coactive_thresh,
            span2d_mode=span2d_mode,
            span2d_gain_thresh=span2d_gain_thresh,
            span2d_blend=span2d_blend,
        )

    @classmethod
    def from_dirs(
        cls,
        model_dirs: Sequence[str | Path],
        *,
        device: str | torch.device = "cpu",
        apply_order_projection: bool = True,
        span_agg: str = "mean",
        overlap_trim_alpha: float = 0.0,
        overlap_coactive_thresh: float = 0.55,
        span2d_mode: str = "off",
        span2d_gain_thresh: float = 0.10,
        span2d_blend: float = 1.0,
    ) -> "JointVPGTransformerGrounder":
        ckpts: list[Path] = []
        for md in model_dirs:
            root = Path(md)
            ckpts.extend(sorted(root.glob("vpg_transformer*.pt")))
        if not ckpts:
            raise FileNotFoundError(f"No vpg_transformer*.pt checkpoints found in {model_dirs}")
        models = [load_vpg_checkpoint(p, device=device) for p in ckpts]
        return cls(
            models,
            device=device,
            apply_order_projection=apply_order_projection,
            span_agg=span_agg,
            overlap_trim_alpha=overlap_trim_alpha,
            overlap_coactive_thresh=overlap_coactive_thresh,
            span2d_mode=span2d_mode,
            span2d_gain_thresh=span2d_gain_thresh,
            span2d_blend=span2d_blend,
        )

    def _aggregate_seed_spans(self, seed_spans: Sequence[np.ndarray]) -> np.ndarray:
        """Aggregate per-seed continuous span predictions via mean or median consensus."""
        if len(seed_spans) == 1:
            return seed_spans[0]
        if self.span_agg == "median":
            return np.median(seed_spans, axis=0)
        return np.mean(seed_spans, axis=0)

    @staticmethod
    def _compute_span_align_score(
        ts: np.ndarray,
        spans: Sequence[EventSpanPrediction],
        frame_embeddings_by_backbone: Mapping[str, np.ndarray],
        clause_embeddings_by_backbone: Mapping[str, np.ndarray],
        backbone_names: Sequence[str],
    ) -> float:
        """Compute span-aligned multi-backbone cosine margin (in-span vs out-of-span)."""
        if len(ts) == 0 or not spans:
            return 0.0
        sim_sum = None
        used_bb = 0
        for b in backbone_names:
            if b in frame_embeddings_by_backbone and b in clause_embeddings_by_backbone:
                fe = np.asarray(frame_embeddings_by_backbone[b], dtype=np.float32)
                ce = np.asarray(clause_embeddings_by_backbone[b], dtype=np.float32)
                fe = fe / np.maximum(1e-6, np.linalg.norm(fe, axis=-1, keepdims=True))
                ce = ce / np.maximum(1e-6, np.linalg.norm(ce, axis=-1, keepdims=True))
                s_mat = ce @ fe.T
                sim_sum = s_mat if sim_sum is None else (sim_sum + s_mat)
                used_bb += 1
        if sim_sum is None or used_bb == 0:
            return 0.0
        s_avg = sim_sum / float(used_bb)
        clause_margins: list[float] = []
        in_means: list[float] = []
        for k, sp in enumerate(spans):
            in_m = (ts >= sp.start_sec - 0.5) & (ts <= sp.end_sec + 0.5)
            if not np.any(in_m):
                in_m[int(np.argmin(np.abs(ts - 0.5 * (sp.start_sec + sp.end_sec))))] = True
            in_val = float(np.mean(s_avg[k, in_m]))
            out_m = ~in_m
            out_val = float(np.mean(s_avg[k, out_m])) if np.any(out_m) else in_val
            in_means.append(in_val)
            clause_margins.append(in_val - out_val)
        return float(0.6 * np.mean(in_means) + 0.4 * np.min(in_means) + 0.5 * np.mean(clause_margins))

    def _build_chain_result(
        self,
        ts: np.ndarray,
        dur: float,
        spans_sec: np.ndarray,
        clause_scores: np.ndarray,
        eff_cids: Sequence[str],
        eff_txts: Sequence[str],
        eff_rels: Sequence[str],
        eff_ords: Sequence[int],
        *,
        inside_probs: np.ndarray | None = None,
        tiou_2d_probs: np.ndarray | None = None,
        p05_2d_probs: np.ndarray | None = None,
        span2d_ta: np.ndarray | None = None,
        span2d_tb: np.ndarray | None = None,
    ) -> EventChainLocalizationResult:
        """Apply optional 2D IoU refinement, co-activation overlap trimming & PAVA order projection."""
        m_v = len(ts)
        k_ev = len(eff_cids)
        if (
            self.span2d_mode != "off"
            and tiou_2d_probs is not None
            and p05_2d_probs is not None
            and span2d_ta is not None
            and span2d_tb is not None
        ):
            spans_sec = refine_spans_with_2d_iou_map(
                spans_sec,
                tiou_2d_probs,
                p05_2d_probs,
                span2d_ta,
                span2d_tb,
                ts,
                dur,
                gain_thresh=self.span2d_gain_thresh,
                blend_alpha=self.span2d_blend,
                use_pairwise_dp=(self.span2d_mode == "dp"),
                relations_to_prev=eff_rels,
            )
        if self.overlap_trim_alpha > 0.0 and inside_probs is not None:
            spans_sec = resolve_adjacent_span_overlaps(
                spans_sec,
                inside_probs,
                ts,
                dur,
                relations_to_prev=eff_rels,
                alpha=self.overlap_trim_alpha,
                coactive_thresh=self.overlap_coactive_thresh,
            )
        elif self.apply_order_projection:
            spans_sec = enforce_monotonic_start_order(spans_sec, dur, relations_to_prev=eff_rels)

        pred_objs: list[EventSpanPrediction] = []
        for k in range(k_ev):
            st_s = float(spans_sec[k, 0])
            et_s = float(spans_sec[k, 1])
            mid_s = 0.5 * (st_s + et_s)
            a_idx = int(np.argmin(np.abs(ts - st_s))) if m_v > 0 else 0
            b_idx = int(np.argmin(np.abs(ts - et_s))) if m_v > 0 else 0
            anc_idx = int(np.argmin(np.abs(ts - mid_s))) if m_v > 0 else 0
            b_idx = max(a_idx, b_idx)
            pred_objs.append(
                EventSpanPrediction(
                    clause_id=eff_cids[k],
                    clause_text=eff_txts[k],
                    relation_to_prev=eff_rels[k],
                    start_sec=round(st_s, 4),
                    end_sec=round(et_s, 4),
                    anchor_index=anc_idx,
                    anchor_sec=round(float(ts[anc_idx]) if m_v > 0 else mid_s, 4),
                    start_frame_index=eff_ords[a_idx] if m_v > 0 else 0,
                    end_frame_index=eff_ords[b_idx] if m_v > 0 else 0,
                    score=float(clause_scores[k]),
                    status="supported",
                )
            )

        avg_sc = float(np.mean(clause_scores)) if k_ev > 0 else 0.0
        tot_sc = float(np.sum(clause_scores))
        overall_s = min(sp.start_sec for sp in pred_objs) if pred_objs else 0.0
        overall_e = max(sp.end_sec for sp in pred_objs) if pred_objs else dur
        return EventChainLocalizationResult(
            total_score=tot_sc,
            avg_score=avg_sc,
            reverse_avg_score=0.0,
            directional_order_margin=0.1,
            spans=tuple(pred_objs),
            overall_start_sec=overall_s,
            overall_end_sec=overall_e,
            all_supported=True,
        )

    @torch.no_grad()
    def localize_with_signals(
        self,
        timestamps_sec: Sequence[float],
        duration_sec: float,
        frame_embeddings_by_backbone: Mapping[str, np.ndarray],
        clause_embeddings_by_backbone: Mapping[str, np.ndarray],
        *,
        clause_ids: Sequence[str] | None = None,
        clause_texts: Sequence[str] | None = None,
        relations_to_prev: Sequence[str] | None = None,
        frame_ordinals: Sequence[int] | None = None,
    ) -> tuple[EventChainLocalizationResult, float, float]:
        """Localize clauses and return `(result, video_match_score, span_align_score)`."""
        res, vid_score = self.localize_with_score(
            timestamps_sec,
            duration_sec,
            frame_embeddings_by_backbone,
            clause_embeddings_by_backbone,
            clause_ids=clause_ids,
            clause_texts=clause_texts,
            relations_to_prev=relations_to_prev,
            frame_ordinals=frame_ordinals,
        )
        ts = np.asarray(timestamps_sec, dtype=np.float64)
        span_align_score = self._compute_span_align_score(
            ts,
            res.spans,
            frame_embeddings_by_backbone,
            clause_embeddings_by_backbone,
            self.backbone_names,
        )
        return res, vid_score, span_align_score

    @torch.no_grad()
    def localize_batch_with_signals(
        self,
        items: Sequence[Mapping[str, Any]],
        clause_embeddings_by_backbone: Mapping[str, np.ndarray],
        *,
        clause_ids: Sequence[str] | None = None,
        clause_texts: Sequence[str] | None = None,
        relations_to_prev: Sequence[str] | None = None,
        extra_signals_out: list[dict[str, float]] | None = None,
    ) -> list[tuple[EventChainLocalizationResult, float, float]]:
        """Batch-localize multiple candidate videos sharing the same query clauses in one GPU pass per seed."""
        if not items:
            return []

        first_b = next(b for b in self.backbone_names if b in clause_embeddings_by_backbone)
        k_ev = int(clause_embeddings_by_backbone[first_b].shape[0])
        eff_cids = [str(clause_ids[i]) if (clause_ids and i < len(clause_ids)) else f"e{i}" for i in range(k_ev)]
        eff_txts = [str(clause_texts[i]) if (clause_texts and i < len(clause_texts)) else "" for i in range(k_ev)]
        eff_rels = [
            "start" if i == 0 else (str(relations_to_prev[i]) if (relations_to_prev and i < len(relations_to_prev)) else "before")
            for i in range(k_ev)
        ]

        word_counts = np.array([max(1.0, float(len(t.split()))) for t in eff_txts], dtype=np.float32)
        word_shares_1 = torch.from_numpy(word_counts / max(1.0, float(word_counts.sum()))).unsqueeze(0).to(self.device)
        rel_ids_1 = torch.tensor([[encode_relation_id(r) for r in eff_rels]], dtype=torch.long, device=self.device)
        c_tens_1 = {
            b: torch.from_numpy(np.asarray(clause_embeddings_by_backbone[b], dtype=np.float32)).unsqueeze(0).to(self.device)
            for b in self.backbone_names
            if b in clause_embeddings_by_backbone
        }

        groups: dict[tuple[int, tuple[str, ...]], list[int]] = {}
        for idx, it in enumerate(items):
            ts_it = it["timestamps_sec"]
            f_map = it["frame_embeddings_by_backbone"]
            bb_sig = tuple(b for b in self.backbone_names if b in f_map and b in c_tens_1)
            groups.setdefault((len(ts_it), bb_sig), []).append(idx)

        results: list[tuple[EventChainLocalizationResult, float, float] | None] = [None] * len(items)
        batch_cons_out: list[np.ndarray | None] = [None] * len(items)
        batch_extra_out: list[dict[str, float] | None] = [None] * len(items)
        batch_event_sigs_out: list[dict[str, np.ndarray] | None] = [None] * len(items)
        n_m = float(len(self.models))

        for (m_v, bb_sig), grp_idxs in groups.items():
            if m_v == 0 or not bb_sig:
                for idx in grp_idxs:
                    it = items[idx]
                    results[idx] = self.localize_with_signals(
                        it["timestamps_sec"],
                        it["duration_sec"],
                        it["frame_embeddings_by_backbone"],
                        clause_embeddings_by_backbone,
                        clause_ids=clause_ids,
                        clause_texts=clause_texts,
                        relations_to_prev=relations_to_prev,
                        frame_ordinals=it.get("frame_ordinals"),
                    )
                    batch_cons_out[idx] = (
                        self.last_seed_consensus.copy()
                        if self.last_seed_consensus is not None
                        else np.ones((k_ev,), dtype=np.float64)
                    )
                    batch_event_sigs_out[idx] = self.last_event_signals
                continue

            b_sz = len(grp_idxs)
            ts_list = [np.asarray(items[idx]["timestamps_sec"], dtype=np.float64) for idx in grp_idxs]
            durs = [
                max(1.0, float(items[idx]["duration_sec"]), float(ts_list[bi][-1]))
                for bi, idx in enumerate(grp_idxs)
            ]
            f_tens = {
                b: torch.from_numpy(
                    np.stack([np.asarray(items[idx]["frame_embeddings_by_backbone"][b], dtype=np.float32) for idx in grp_idxs], axis=0)
                ).to(self.device)
                for b in bb_sig
            }
            c_tens = {b: c_tens_1[b].expand(b_sz, -1, -1).contiguous() for b in bb_sig}
            pts_t = torch.from_numpy(np.stack([t.astype(np.float32) for t in ts_list], axis=0)).to(self.device)
            dur_t = torch.tensor(durs, dtype=torch.float32, device=self.device)
            ws_b = word_shares_1.expand(b_sz, -1)
            rel_b = rel_ids_1.expand(b_sz, -1)

            seed_spans_list: list[np.ndarray] = []
            inside_prob_acc: np.ndarray | None = None
            t2d_prob_acc: np.ndarray | None = None
            p05_prob_acc: np.ndarray | None = None
            ta_np: np.ndarray | None = None
            tb_np: np.ndarray | None = None
            clause_score_acc = np.zeros((b_sz, k_ev), dtype=np.float64)
            vid_score_acc = np.zeros((b_sz,), dtype=np.float64)
            prec_batch_acc = np.zeros((b_sz,), dtype=np.float64)
            clause_bp_acc = np.zeros((b_sz, k_ev), dtype=np.float64)
            p_start_acc = np.zeros((b_sz, k_ev, m_v), dtype=np.float64)
            p_end_acc = np.zeros((b_sz, k_ev, m_v), dtype=np.float64)
            prec_acc = 0.0

            durs_arr = np.asarray(durs, dtype=np.float64)[:, None, None]
            for mdl in self.models:
                out = mdl(
                    frame_embs=f_tens,
                    clause_embs=c_tens,
                    pts_sec=pts_t,
                    duration_sec=dur_t,
                    word_shares=ws_b,
                    rel_ids=rel_b,
                )
                seed_spans_list.append(out["pred_spans"].detach().cpu().numpy().astype(np.float64) * durs_arr)
                if self.span2d_mode != "off":
                    t2d_l, p05_l, ta_t, tb_t = mdl.predict_2d_span_maps(out["grid"], out["tau"])
                    t2d_p = torch.sigmoid(t2d_l).detach().cpu().numpy().astype(np.float64)
                    p05_p = torch.sigmoid(p05_l).detach().cpu().numpy().astype(np.float64)
                    t2d_prob_acc = t2d_p if t2d_prob_acc is None else (t2d_prob_acc + t2d_p)
                    p05_prob_acc = p05_p if p05_prob_acc is None else (p05_prob_acc + p05_p)
                    if ta_np is None:
                        ta_np = ta_t.detach().cpu().numpy()
                        tb_np = tb_t.detach().cpu().numpy()
                pin = torch.sigmoid(out["inside_logits"]).detach().cpu().numpy().astype(np.float64)
                inside_prob_acc = pin if inside_prob_acc is None else (inside_prob_acc + pin)
                clause_score_acc += torch.sigmoid(out["clause_match_logits"]).detach().cpu().numpy().astype(np.float64)
                vid_score_acc += torch.sigmoid(out["video_match_logit"]).detach().cpu().numpy().astype(np.float64)
                if "clause_boundary_precision" in out:
                    clause_bp_acc += out["clause_boundary_precision"].detach().cpu().numpy().astype(np.float64)
                if "p_start_global" in out:
                    p_start_acc += out["p_start_global"].detach().cpu().numpy().astype(np.float64)
                if "p_end_global" in out:
                    p_end_acc += out["p_end_global"].detach().cpu().numpy().astype(np.float64)
                if "boundary_precision" in out:
                    bp_vec = out["boundary_precision"].detach().cpu().numpy().astype(np.float64)
                    prec_batch_acc += bp_vec
                    prec_acc += float(bp_vec.mean())

            self.last_boundary_precision = float(prec_acc / n_m)
            cons_batch = compute_seed_consensus_scores(seed_spans_list)
            spans_batch = self._aggregate_seed_spans(seed_spans_list)
            inside_probs_batch = (inside_prob_acc / n_m) if inside_prob_acc is not None else None
            t2d_probs_batch = (t2d_prob_acc / n_m) if t2d_prob_acc is not None else None
            p05_probs_batch = (p05_prob_acc / n_m) if p05_prob_acc is not None else None
            clause_scores_batch = clause_score_acc / n_m
            vid_scores_batch = vid_score_acc / n_m
            prec_batch = prec_batch_acc / n_m
            clause_bp_batch = clause_bp_acc / n_m
            p_start_batch = p_start_acc / n_m
            p_end_batch = p_end_acc / n_m
            seed_spans_stacked = np.stack(seed_spans_list, axis=0)  # (S, B, K, 2)

            for bi, idx in enumerate(grp_idxs):
                it = items[idx]
                f_ords = it.get("frame_ordinals")
                eff_ords = [int(f_ords[i]) for i in range(m_v)] if (f_ords and len(f_ords) == m_v) else list(range(m_v))
                res = self._build_chain_result(
                    ts_list[bi],
                    durs[bi],
                    spans_batch[bi],
                    clause_scores_batch[bi],
                    eff_cids,
                    eff_txts,
                    eff_rels,
                    eff_ords,
                    inside_probs=(inside_probs_batch[bi] if (self.overlap_trim_alpha > 0.0 and inside_probs_batch is not None) else None),
                    tiou_2d_probs=(t2d_probs_batch[bi] if t2d_probs_batch is not None else None),
                    p05_2d_probs=(p05_probs_batch[bi] if p05_probs_batch is not None else None),
                    span2d_ta=ta_np,
                    span2d_tb=tb_np,
                )
                sp_align = self._compute_span_align_score(
                    ts_list[bi],
                    res.spans,
                    it["frame_embeddings_by_backbone"],
                    clause_embeddings_by_backbone,
                    self.backbone_names,
                )
                results[idx] = (res, float(vid_scores_batch[bi]), sp_align)
                batch_cons_out[idx] = cons_batch[bi]
                c_sc_row = clause_scores_batch[bi]
                cons_row = cons_batch[bi]
                batch_extra_out[idx] = {
                    "abrr_sharpness": float(prec_batch[bi]),
                    "seed_consensus_mean": float(np.mean(cons_row)) if cons_row.size > 0 else 1.0,
                    "seed_consensus_min": float(np.min(cons_row)) if cons_row.size > 0 else 1.0,
                    "clause_min_match": float(np.min(c_sc_row)) if c_sc_row.size > 0 else 0.0,
                    "clause_std_match": float(np.std(c_sc_row)) if c_sc_row.size > 0 else 0.0,
                }
                batch_event_sigs_out[idx] = {
                    "seed_spans": seed_spans_stacked[:, bi].copy(),
                    "seed_consensus": cons_row.copy(),
                    "clause_boundary_precision": clause_bp_batch[bi].copy(),
                    "p_start_global": p_start_batch[bi].copy(),
                    "p_end_global": p_end_batch[bi].copy(),
                    "inside_probs": inside_probs_batch[bi].copy() if inside_probs_batch is not None else np.zeros((k_ev, m_v), dtype=np.float64),
                    "clause_scores": c_sc_row.copy(),
                }

        self.last_batch_seed_consensus = [
            c if c is not None else np.ones((k_ev,), dtype=np.float64) for c in batch_cons_out
        ]
        self.last_batch_event_signals = [
            e if e is not None else {} for e in batch_event_sigs_out
        ]
        self.last_batch_extra_signals = [
            e if e is not None else {
                "abrr_sharpness": 0.0,
                "seed_consensus_mean": 1.0,
                "seed_consensus_min": 1.0,
                "clause_min_match": 0.0,
                "clause_std_match": 0.0,
            }
            for e in batch_extra_out
        ]
        if extra_signals_out is not None:
            extra_signals_out.clear()
            extra_signals_out.extend(self.last_batch_extra_signals)
        return [r for r in results if r is not None]

    @torch.no_grad()
    def localize_with_score(
        self,
        timestamps_sec: Sequence[float],
        duration_sec: float,
        frame_embeddings_by_backbone: Mapping[str, np.ndarray],
        clause_embeddings_by_backbone: Mapping[str, np.ndarray],
        *,
        clause_ids: Sequence[str] | None = None,
        clause_texts: Sequence[str] | None = None,
        relations_to_prev: Sequence[str] | None = None,
        frame_ordinals: Sequence[int] | None = None,
    ) -> tuple[EventChainLocalizationResult, float]:
        """Localize all clauses jointly and return `(EventChainLocalizationResult, video_match_score)`."""
        ts = np.asarray(timestamps_sec, dtype=np.float64)
        m_v = len(ts)
        first_b = next(b for b in self.backbone_names if b in clause_embeddings_by_backbone)
        k_ev = int(clause_embeddings_by_backbone[first_b].shape[0])
        dur = max(1.0, float(duration_sec), float(ts[-1]) if m_v > 0 else 1.0)

        eff_cids = [str(clause_ids[i]) if (clause_ids and i < len(clause_ids)) else f"e{i}" for i in range(k_ev)]
        eff_txts = [str(clause_texts[i]) if (clause_texts and i < len(clause_texts)) else "" for i in range(k_ev)]
        eff_rels = [
            "start" if i == 0 else (str(relations_to_prev[i]) if (relations_to_prev and i < len(relations_to_prev)) else "before")
            for i in range(k_ev)
        ]
        eff_ords = [int(frame_ordinals[i]) for i in range(m_v)] if (frame_ordinals and len(frame_ordinals) == m_v) else list(range(m_v))

        word_counts = np.array([max(1.0, float(len(t.split()))) for t in eff_txts], dtype=np.float32)
        word_shares = torch.from_numpy(word_counts / max(1.0, float(word_counts.sum()))).unsqueeze(0).to(self.device)
        rel_ids = torch.tensor([[encode_relation_id(r) for r in eff_rels]], dtype=torch.long, device=self.device)

        f_tens = {
            b: torch.from_numpy(np.asarray(frame_embeddings_by_backbone[b], dtype=np.float32)).unsqueeze(0).to(self.device)
            for b in self.backbone_names
            if b in frame_embeddings_by_backbone
        }
        c_tens = {
            b: torch.from_numpy(np.asarray(clause_embeddings_by_backbone[b], dtype=np.float32)).unsqueeze(0).to(self.device)
            for b in self.backbone_names
            if b in clause_embeddings_by_backbone
        }
        pts_t = torch.from_numpy(ts.astype(np.float32)).unsqueeze(0).to(self.device)
        dur_t = torch.tensor([dur], dtype=torch.float32, device=self.device)

        seed_spans_list: list[np.ndarray] = []
        inside_prob_acc: np.ndarray | None = None
        t2d_prob_acc: np.ndarray | None = None
        p05_prob_acc: np.ndarray | None = None
        ta_np: np.ndarray | None = None
        tb_np: np.ndarray | None = None
        clause_score_acc = np.zeros((k_ev,), dtype=np.float64)
        clause_bp_acc = np.zeros((k_ev,), dtype=np.float64)
        p_start_acc = np.zeros((k_ev, m_v), dtype=np.float64)
        p_end_acc = np.zeros((k_ev, m_v), dtype=np.float64)
        vid_score_acc = 0.0
        prec_acc = 0.0

        for mdl in self.models:
            out = mdl(
                frame_embs=f_tens,
                clause_embs=c_tens,
                pts_sec=pts_t,
                duration_sec=dur_t,
                word_shares=word_shares,
                rel_ids=rel_ids,
            )
            seed_spans_list.append(out["pred_spans"][0].detach().cpu().numpy().astype(np.float64) * dur)
            if self.span2d_mode != "off":
                t2d_l, p05_l, ta_t, tb_t = mdl.predict_2d_span_maps(out["grid"], out["tau"])
                t2d_p = torch.sigmoid(t2d_l[0]).detach().cpu().numpy().astype(np.float64)
                p05_p = torch.sigmoid(p05_l[0]).detach().cpu().numpy().astype(np.float64)
                t2d_prob_acc = t2d_p if t2d_prob_acc is None else (t2d_prob_acc + t2d_p)
                p05_prob_acc = p05_p if p05_prob_acc is None else (p05_prob_acc + p05_p)
                if ta_np is None:
                    ta_np = ta_t.detach().cpu().numpy()
                    tb_np = tb_t.detach().cpu().numpy()
            pin = torch.sigmoid(out["inside_logits"][0]).detach().cpu().numpy().astype(np.float64)
            inside_prob_acc = pin if inside_prob_acc is None else (inside_prob_acc + pin)
            clause_score_acc += torch.sigmoid(out["clause_match_logits"][0]).detach().cpu().numpy().astype(np.float64)
            if "clause_boundary_precision" in out:
                clause_bp_acc += out["clause_boundary_precision"][0].detach().cpu().numpy().astype(np.float64)
            if "p_start_global" in out and m_v > 0:
                p_start_acc += out["p_start_global"][0].detach().cpu().numpy().astype(np.float64)
            if "p_end_global" in out and m_v > 0:
                p_end_acc += out["p_end_global"][0].detach().cpu().numpy().astype(np.float64)
            vid_score_acc += float(torch.sigmoid(out["video_match_logit"][0]).item())
            if "boundary_precision" in out:
                prec_acc += float(out["boundary_precision"][0].item())

        n_m = float(len(self.models))
        self.last_boundary_precision = float(prec_acc / n_m)
        self.last_seed_consensus = compute_seed_consensus_scores(seed_spans_list)
        inside_probs_all = (inside_prob_acc / n_m) if inside_prob_acc is not None else np.zeros((k_ev, m_v), dtype=np.float64)
        self.last_event_signals = {
            "seed_spans": np.stack(seed_spans_list, axis=0),
            "seed_consensus": self.last_seed_consensus.copy(),
            "clause_boundary_precision": clause_bp_acc / n_m,
            "p_start_global": p_start_acc / n_m,
            "p_end_global": p_end_acc / n_m,
            "inside_probs": inside_probs_all.copy(),
            "clause_scores": clause_score_acc / n_m,
        }
        spans_sec = self._aggregate_seed_spans(seed_spans_list)
        inside_probs = inside_probs_all if self.overlap_trim_alpha > 0.0 else None
        t2d_probs = (t2d_prob_acc / n_m) if t2d_prob_acc is not None else None
        p05_probs = (p05_prob_acc / n_m) if p05_prob_acc is not None else None
        clause_scores = clause_score_acc / n_m
        vid_score = vid_score_acc / n_m

        res = self._build_chain_result(
            ts,
            dur,
            spans_sec,
            clause_scores,
            eff_cids,
            eff_txts,
            eff_rels,
            eff_ords,
            inside_probs=inside_probs,
            tiou_2d_probs=t2d_probs,
            p05_2d_probs=p05_probs,
            span2d_ta=ta_np,
            span2d_tb=tb_np,
        )
        return res, float(vid_score)

    def localize(
        self,
        timestamps_sec: Sequence[float],
        duration_sec: float,
        frame_embeddings_by_backbone: Mapping[str, np.ndarray],
        clause_embeddings_by_backbone: Mapping[str, np.ndarray],
        *,
        clause_ids: Sequence[str] | None = None,
        clause_texts: Sequence[str] | None = None,
        relations_to_prev: Sequence[str] | None = None,
        frame_ordinals: Sequence[int] | None = None,
    ) -> EventChainLocalizationResult:
        res, _ = self.localize_with_score(
            timestamps_sec,
            duration_sec,
            frame_embeddings_by_backbone,
            clause_embeddings_by_backbone,
            clause_ids=clause_ids,
            clause_texts=clause_texts,
            relations_to_prev=relations_to_prev,
            frame_ordinals=frame_ordinals,
        )
        return res
