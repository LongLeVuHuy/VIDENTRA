"""Order-Debiased & Concurrence-Safe VPG Transformer (`H-CORE-3`, `ALGO-1` Step 1).

Strictly isolated from `src/videntra/localization/vpg_transformer.py` so Champion weights remain untouched:
- Removes hardcoded linear center-pull position priors (`k_rel_bk`, `tau_dev`) from `sim_meta` (`CE-1`).
- Replaces unconditional `clause_margin = s_fused - s_other_max` with a Concurrence-Safe Gated
  Competition channel `m_tilde = s_k - max_{j != k} (g_{kj} * s_j)` where explicit `simultaneous`
  pairs have `g_{kj} = 0` (`CE-2`).
- Provides `compute_concurrence_preserve_loss` to protect genuinely overlapping GT pairs
  (`tIoU(gt) > 0.1`) without conflicting with `compute_strict_disjoint_order_loss`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from videntra.localization.vpg_transformer import (
    CrossModalVPGTransformer,
    _compute_multiscale_jumps,
    _compute_pairwise_relation_prior,
    _compute_voronoi_dtau,
    _peak_anchored_boundary_prob,
    _sinusoidal_pe_1d,
)
from videntra.runtime.checkpointing import atomic_torch_save


def compute_concurrence_preserve_loss(
    pred_spans: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    min_gt_iou: float = 0.10,
    max_target_iou: float = 0.35,
    target_frac: float = 0.50,
) -> torch.Tensor:
    """Pull back predicted spans when truly overlapping GT pairs are pushed apart (`CE-2`).

    Strictly zero on disjoint GT pairs (`tIoU(gt) <= min_gt_iou`), so it never conflicts with
    `compute_strict_disjoint_order_loss`. Operates on all pairs `i < j` across the chain.
    """
    k_ev = int(pred_spans.shape[1])
    if k_ev < 2:
        return pred_spans.new_zeros(())

    ps = pred_spans[..., 0].float()
    pe = pred_spans[..., 1].float()
    gs = gt_spans[..., 0].float()
    ge = gt_spans[..., 1].float()

    # Pairwise GT tIoU (B, K, K)
    g_inter = torch.clamp(torch.minimum(ge[:, :, None], ge[:, None, :]) - torch.maximum(gs[:, :, None], gs[:, None, :]), min=0.0)
    g_union = torch.clamp((ge - gs)[:, :, None] + (ge - gs)[:, None, :] - g_inter, min=1e-6)
    g_iou = g_inter / g_union

    # Pairwise predicted tIoU (B, K, K)
    p_inter = torch.clamp(torch.minimum(pe[:, :, None], pe[:, None, :]) - torch.maximum(ps[:, :, None], ps[:, None, :]), min=0.0)
    p_union = torch.clamp((pe - ps)[:, :, None] + (pe - ps)[:, None, :] - p_inter, min=1e-6)
    p_iou = p_inter / p_union

    idx = torch.arange(k_ev, device=pred_spans.device)
    upper = (idx[:, None] < idx[None, :]).unsqueeze(0)
    ov_mask = upper & (g_iou > float(min_gt_iou))
    denom = ov_mask.float().sum()
    if float(denom.item()) < 0.5:
        return pred_spans.new_zeros(())

    target_iou = torch.clamp(float(target_frac) * g_iou, max=float(max_target_iou))
    deficit = F.relu(target_iou - p_iou) * ov_mask.float()
    return deficit.sum() / denom


class OrderDebiasedVPGTransformer(CrossModalVPGTransformer):
    """Subclass of `CrossModalVPGTransformer` implementing `H-CORE-3` (`ALGO-1` Step 1)."""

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
        use_relation_prior: bool = True,
        use_motion_tokens: bool = True,
        order_debias: bool = True,
        concurrence_gate: bool = True,
        concurrence_gate_mode: str = "learned",
    ) -> None:
        super().__init__(
            backbone_dims,
            d_model=d_model,
            d_grid=d_grid,
            n_heads=n_heads,
            n_enc_layers=n_enc_layers,
            n_dec_layers=n_dec_layers,
            dropout=dropout,
            min_span_dur=min_span_dur,
            adapter_bottleneck=adapter_bottleneck,
            peak_window_radius=peak_window_radius,
            use_relation_prior=use_relation_prior,
            use_motion_tokens=use_motion_tokens,
        )
        self.order_debias = bool(order_debias)
        self.concurrence_gate = bool(concurrence_gate)
        self.concurrence_gate_mode = str(concurrence_gate_mode).strip().lower()
        if self.concurrence_gate_mode not in {"learned", "explicit_simul_only"}:
            raise ValueError(f"Unsupported concurrence_gate_mode={concurrence_gate_mode!r}")
        # Soft pairwise competition gate over [text_cos, coact, is_seq_adj, is_unknown]
        self.conc_gate_proj = nn.Linear(4, 1)
        nn.init.zeros_(self.conc_gate_proj.weight)
        nn.init.zeros_(self.conc_gate_proj.bias)

    def _compute_concurrence_gates(
        self,
        *,
        t_ctx: torch.Tensor,
        s_fused: torch.Tensor,
        rel_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute soft pairwise exclusion gate `g_{kj}` in `[0, 1]` (`0` on explicit simultaneous)."""
        b_sz, k_ev, _ = s_fused.shape
        device = s_fused.device
        dtype = s_fused.dtype

        if k_ev <= 1:
            return torch.zeros((b_sz, k_ev, k_ev), device=device, dtype=dtype)

        t_norm = F.normalize(t_ctx.float(), dim=-1)
        text_cos = torch.bmm(t_norm, t_norm.transpose(1, 2))  # (B, K, K)

        p_sig = torch.sigmoid(s_fused.float())
        coact = torch.bmm(p_sig, p_sig.transpose(1, 2)) / max(1.0, float(s_fused.shape[-1]))

        is_seq_adj = torch.zeros((b_sz, k_ev, k_ev), device=device, dtype=torch.float32)
        is_unk = torch.zeros((b_sz, k_ev, k_ev), device=device, dtype=torch.float32)
        is_simul = torch.zeros((b_sz, k_ev, k_ev), device=device, dtype=torch.bool)

        if rel_ids is not None:
            rel_t = rel_ids.to(device=device)
            for k in range(1, k_ev):
                r_k = rel_t[:, k]
                sim_m = r_k == 3
                seq_m = (r_k == 1) | (r_k == 2)
                unk_m = r_k == -1
                is_simul[:, k - 1, k] = sim_m
                is_simul[:, k, k - 1] = sim_m
                is_seq_adj[:, k - 1, k] = seq_m.float()
                is_seq_adj[:, k, k - 1] = seq_m.float()
                is_unk[:, k - 1, k] = unk_m.float()
                is_unk[:, k, k - 1] = unk_m.float()
        else:
            is_unk.fill_(1.0)

        if self.concurrence_gate_mode == "explicit_simul_only":
            eye = torch.eye(k_ev, device=device, dtype=torch.bool).unsqueeze(0)
            return (~(eye | is_simul)).to(dtype=dtype)

        feats = torch.stack([text_cos, coact, is_seq_adj, is_unk], dim=-1).to(dtype=self.conc_gate_proj.weight.dtype)
        gates = torch.sigmoid(self.conc_gate_proj(feats).squeeze(-1).float())
        # Enforce zero self-competition and strictly zero suppression on explicit simultaneous pairs
        eye = torch.eye(k_ev, device=device, dtype=torch.bool).unsqueeze(0)
        gates = gates.masked_fill(eye | is_simul, 0.0)
        return gates.to(dtype=dtype)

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
        first_b = next(b for b in self.backbone_names if b in frame_embs)
        b_sz, m_v, _ = frame_embs[first_b].shape
        k_ev = clause_embs[first_b].shape[1]
        device = pts_sec.device
        dtype = frame_embs[first_b].dtype

        dur = torch.clamp(duration_sec.to(device=device, dtype=dtype), min=1.0).view(b_sz, 1)
        tau = torch.clamp(pts_sec.to(device=device, dtype=dtype) / dur, 0.0, 1.0)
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

        t_cat = torch.cat(t_proj_list, dim=-1)
        bb_logits = self.bb_gate(t_cat)
        if any(present_flags) and not all(present_flags):
            present_t = torch.tensor(present_flags, device=device, dtype=torch.bool).view(1, 1, -1)
            bb_logits = bb_logits.masked_fill(~present_t, -1e4)
        bb_weights = F.softmax(bb_logits, dim=-1)
        v_stack = torch.stack(v_proj_list, dim=-2)
        t_stack = torch.stack(t_proj_list, dim=-2)
        w_vid = bb_weights.mean(dim=1).view(b_sz, 1, len(self.backbone_names), 1)
        v_fused = torch.sum(v_stack * w_vid, dim=-2)
        t_fused = torch.sum(t_stack * bb_weights.unsqueeze(-1), dim=-2)

        sim_z_stack = torch.stack(sim_z_list, dim=-1)
        sim_raw_stack = torch.stack(sim_raw_list, dim=-1)
        sim_col_stack = torch.stack(sim_col_list, dim=-1)
        s_fused = torch.sum(sim_z_stack * bb_weights.unsqueeze(2), dim=-1)
        s_raw_fused = torch.sum(sim_raw_stack * bb_weights.unsqueeze(2), dim=-1)
        s_col_fused = F.softmax(s_fused * 2.0, dim=1)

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
            )
        v_enc = self.ms_temporal(v_enc)
        v_enc = self.vis_encoder(v_enc)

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

        gamma, beta = self.film_proj(p0_ctx).chunk(2, dim=-1)
        v_mod = v_enc * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        gv = self.grid_v_proj(v_mod).unsqueeze(1)
        gt = self.grid_t_proj(t_ctx).unsqueeze(2)
        hadamard = self.grid_hadamard_norm(gv * gt)

        # Concurrence-Safe Gated Competition (CE-2 fix)
        conc_gates = self._compute_concurrence_gates(t_ctx=t_ctx, s_fused=s_fused, rel_ids=rel_ids)
        if k_ev > 1:
            if self.concurrence_gate:
                # Active competitors have gate > 0; zero-gate pairs (e.g., simultaneous) exert zero suppression.
                s_other = s_fused.unsqueeze(1).expand(b_sz, k_ev, k_ev, m_v)
                g_exp = conc_gates.unsqueeze(-1)
                active_comp = g_exp > 0.0
                weighted_other = g_exp * s_other
                has_any = active_comp.any(dim=2)  # (B, K, M)
                masked_other = weighted_other.masked_fill(~active_comp, -1e4)
                s_other_max = torch.where(has_any, masked_other.max(dim=2).values, torch.zeros_like(s_fused))
                clause_margin = s_fused - s_other_max
            else:
                eye_k = torch.eye(k_ev, device=device, dtype=dtype).view(1, k_ev, k_ev, 1)
                s_other_max = (s_fused.unsqueeze(1) - 1e4 * eye_k).max(dim=2).values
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
        inv_k_bk = torch.full((b_sz, k_ev, m_v), 1.0 / max(1.0, float(k_ev)), device=device, dtype=dtype)
        ws_bk = ws.unsqueeze(-1).expand(b_sz, k_ev, m_v)

        if self.order_debias:
            # CE-1 fix: eliminate hardcoded linear center-pull position prior (`k_rel_bk`, `tau_dev`)
            k_rel_bk = torch.zeros((b_sz, k_ev, m_v), device=device, dtype=dtype)
            tau_dev = torch.zeros((b_sz, k_ev, m_v), device=device, dtype=dtype)
        else:
            k_rel_bk = ord_k.unsqueeze(-1).expand(b_sz, k_ev, m_v)
            prior_c = ((torch.arange(k_ev, device=device, dtype=dtype) + 0.5) / max(1.0, float(k_ev))).view(1, k_ev, 1)
            tau_dev = tau_bk - prior_c
            # Selective CE-1 guard: only suppress linear forward prior on explicit `after` (rel_id == 2) clauses
            if rel_ids is not None:
                is_after = (rel_ids.to(device=device) == 2).unsqueeze(-1)
                tau_dev = torch.where(is_after, torch.zeros_like(tau_dev), tau_dev)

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
                rel_bias = self.rel_prior_proj(rel_feat).permute(0, 3, 1, 2)
            g = blk(g, rel_attn_bias=rel_bias)
            fr_logits = self.frame_head(g)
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

        match_feats = torch.cat([g_in, t_ctx, v_in, raw_in, raw_in - raw_out, z_in, dur_pred], dim=-1)
        clause_match_logits = self.match_head(match_feats).squeeze(-1)
        video_match_logit = 0.65 * clause_match_logits.mean(dim=-1) + 0.35 * clause_match_logits.min(dim=-1).values

        log_m = float(math.log(max(2, m_v)))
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
            "concurrence_gates": conc_gates,
            "v_mod": v_mod,
            "t_ctx": t_ctx,
            "sim_meta_debug": sim_meta,
            "k_rel_bk_debug": k_rel_bk,
            "tau_dev_debug": tau_dev,
            "clause_margin_debug": clause_margin,
            "s_fused_debug": s_fused,
        }


def _pool_1d_sequence(x: torch.Tensor, stride: int, *, target_len: int | None = None) -> torch.Tensor:
    """Pool `(N, M, C)` or `(N, M)` along time to exact `target_len` (adaptive) or by `stride`."""
    if target_len is not None:
        t_out = max(1, int(target_len))
        if x.ndim == 2:
            if x.shape[1] == t_out:
                return x
            return F.adaptive_avg_pool1d(x.unsqueeze(1), output_size=t_out).squeeze(1)
        if x.shape[1] == t_out:
            return x
        return F.adaptive_avg_pool1d(x.transpose(1, 2), output_size=t_out).transpose(1, 2)
    if stride <= 1:
        return x
    if x.ndim == 2:
        t = x.unsqueeze(1)
        out = F.avg_pool1d(t, kernel_size=stride, stride=stride, ceil_mode=True)
        return out.squeeze(1)
    t = x.transpose(1, 2)
    out = F.avg_pool1d(t, kernel_size=stride, stride=stride, ceil_mode=True)
    return out.transpose(1, 2)


class _TridentScaleHead(nn.Module):
    """Per-scale relative boundary distribution head (`TriDet`-style, resolution-invariant step)."""

    def __init__(self, d_grid: int, n_bins: int = 12, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_grid = int(d_grid)
        self.n_bins = int(n_bins)
        n_groups = max(1, min(8, d_grid // 16))
        while d_grid % n_groups != 0 and n_groups > 1:
            n_groups -= 1
        self.conv = nn.Sequential(
            nn.Conv1d(d_grid, d_grid, kernel_size=3, padding=1, groups=d_grid),
            nn.GroupNorm(n_groups, d_grid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_grid, d_grid, kernel_size=1),
            nn.GELU(),
        )
        self.cls_head = nn.Conv1d(d_grid, 1, kernel_size=1)
        self.left_head = nn.Conv1d(d_grid, self.n_bins + 1, kernel_size=1)
        self.right_head = nn.Conv1d(d_grid, self.n_bins + 1, kernel_size=1)

    def forward(self, x_bkm_d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_sz, k_ev, m_s, d_g = x_bkm_d.shape
        h = self.conv(x_bkm_d.reshape(b_sz * k_ev, m_s, d_g).transpose(1, 2))
        ctr = self.cls_head(h).squeeze(1).reshape(b_sz, k_ev, m_s)
        l_log = self.left_head(h).transpose(1, 2).reshape(b_sz, k_ev, m_s, self.n_bins + 1)
        r_log = self.right_head(h).transpose(1, 2).reshape(b_sz, k_ev, m_s, self.n_bins + 1)
        return ctr, l_log, r_log


def decode_trident_level_spans(
    tau_s: torch.Tensor,
    left_logits: torch.Tensor,
    right_logits: torch.Tensor,
    *,
    stride: int,
    ref_grid_m: float = 48.0,
    min_span_dur: float = 0.015,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode bounded relative spans at scale `stride` using resolution-invariant step `s / ref_grid_m`.

    CRITICAL (`#30` #3): step size `delta_phys = stride / ref_grid_m` is CONSTANT across `M=48`
    and `M=128`, preventing catastrophic span shrinkage when evaluating 48f-trained models at 128f.
    """
    n_bins = int(left_logits.shape[-1]) - 1
    bins = torch.arange(n_bins + 1, device=left_logits.device, dtype=torch.float32)
    p_l = F.softmax(left_logits.float(), dim=-1)
    p_r = F.softmax(right_logits.float(), dim=-1)
    d_l = torch.sum(p_l * bins, dim=-1)
    d_r = torch.sum(p_r * bins, dim=-1)
    delta_phys = float(stride) / float(ref_grid_m)
    tau_c = tau_s.float().unsqueeze(1)  # (B, 1, M_s)
    s_pred = torch.clamp(tau_c - delta_phys * d_l, 0.0, 1.0 - float(min_span_dur))
    e_pred = torch.clamp(torch.maximum(s_pred + float(min_span_dur), tau_c + delta_phys * d_r), float(min_span_dur), 1.0)
    return torch.stack([s_pred, e_pred], dim=-1), p_l, p_r


TRIDENT_SCALE_RANGES: tuple[tuple[int, float, float], ...] = (
    (1, 0.00, 0.22),
    (2, 0.16, 0.44),
    (4, 0.35, 0.72),
    (8, 0.58, 1.01),
)


def compute_trident_pyramid_loss(
    trident_outputs: Sequence[Mapping[str, Any]],
    gt_spans: torch.Tensor,
    *,
    ref_grid_m: float = 48.0,
) -> torch.Tensor:
    """Compute focal centerness + DFL relative boundary + 1D GIoU loss across the 4-level pyramid."""
    gt_f = gt_spans.float()
    gs = gt_f[..., 0]
    ge = gt_f[..., 1]
    gc_mid = 0.5 * (gs + ge)
    gd = torch.clamp(ge - gs, min=1e-4)
    b_sz, k_ev = gs.shape

    cls_loss_acc = gt_f.new_zeros(())
    reg_loss_acc = gt_f.new_zeros(())
    dfl_loss_acc = gt_f.new_zeros(())
    n_pos_total = 0.0

    # Determine which scales own each (b, k) GT span (20% overlap ranges, closest fallback)
    assigned_any = torch.zeros((b_sz, k_ev), dtype=torch.bool, device=gt_f.device)
    level_masks: list[torch.Tensor] = []
    level_mids = []
    for _lvl in trident_outputs:
        s_val = int(_lvl["stride"])
        rng_match = next(((lo, hi) for st, lo, hi in TRIDENT_SCALE_RANGES if st == s_val), (0.0, 1.01))
        level_mids.append(0.5 * (rng_match[0] + rng_match[1]))
        m = (gd >= rng_match[0]) & (gd <= rng_match[1])
        level_masks.append(m)
        assigned_any = assigned_any | m

    if not bool(assigned_any.all()):
        mids_t = torch.tensor(level_mids, device=gt_f.device, dtype=torch.float32)
        closest = torch.argmin((gd.unsqueeze(-1) - mids_t).abs(), dim=-1)
        for li in range(len(trident_outputs)):
            level_masks[li] = level_masks[li] | ((~assigned_any) & (closest == li))

    for li, lvl in enumerate(trident_outputs):
        s_val = int(lvl["stride"])
        ctr_logits = lvl["center_logits"].float()  # (B, K, M_s)
        l_logits = lvl["left_logits"].float()      # (B, K, M_s, B+1)
        r_logits = lvl["right_logits"].float()
        tau_s = lvl["tau_s"].float()               # (B, M_s)
        spans_s = lvl["spans_s"].float()           # (B, K, M_s, 2)
        n_bins = int(l_logits.shape[-1]) - 1
        delta_phys = float(s_val) / float(ref_grid_m)

        # Target centerness: Gaussian peak around GT center for assigned (b, k)
        dist = (tau_s.unsqueeze(1) - gc_mid.unsqueeze(-1)).abs()  # (B, K, M_s)
        nearest_idx = torch.argmin(dist, dim=-1, keepdim=True)    # (B, K, 1)
        pos_oh = torch.zeros_like(ctr_logits).scatter_(-1, nearest_idx, 1.0)
        sigma_c = torch.clamp(gd * 0.25, min=delta_phys * 0.75, max=0.18).unsqueeze(-1)
        soft_tgt = torch.exp(-0.5 * (dist / sigma_c) ** 2)
        pos_mask = level_masks[li].unsqueeze(-1).float()
        cls_tgt = torch.maximum(soft_tgt, pos_oh) * pos_mask

        # Focal BCE for centerness across all anchors
        prob = torch.sigmoid(ctr_logits)
        bce = F.binary_cross_entropy_with_logits(ctr_logits, cls_tgt, reduction="none")
        pt = torch.where(cls_tgt > 0.5, prob, 1.0 - prob)
        alpha_w = torch.where(cls_tgt > 0.5, 2.0, 1.0)
        focal_cls = bce * alpha_w * ((1.0 - pt).clamp(min=1e-4) ** 2.0)
        cls_loss_acc = cls_loss_acc + focal_cls.mean()

        # Regression + DFL at positive anchor(s)
        active = level_masks[li]
        n_act = float(active.float().sum().item())
        if n_act >= 0.5:
            idx_e = nearest_idx.unsqueeze(-1)
            pred_pos = torch.gather(spans_s, 2, idx_e.expand(-1, -1, 1, 2)).squeeze(2)  # (B, K, 2)
            l_log_pos = torch.gather(l_logits, 2, idx_e.expand(-1, -1, 1, n_bins + 1)).squeeze(2)
            r_log_pos = torch.gather(r_logits, 2, idx_e.expand(-1, -1, 1, n_bins + 1)).squeeze(2)
            tau_pos = torch.gather(tau_s.unsqueeze(1).expand(b_sz, k_ev, -1), 2, nearest_idx).squeeze(-1)

            # 1D GIoU + L1 at assigned anchor
            inter = torch.clamp(torch.minimum(pred_pos[..., 1], ge) - torch.maximum(pred_pos[..., 0], gs), min=0.0)
            union = torch.clamp((pred_pos[..., 1] - pred_pos[..., 0]) + gd - inter, min=1e-6)
            enc = torch.clamp(torch.maximum(pred_pos[..., 1], ge) - torch.minimum(pred_pos[..., 0], gs), min=1e-6)
            giou_loss = 1.0 - (inter / union - (enc - union) / enc)
            l1_loss = F.smooth_l1_loss(pred_pos, gt_f, beta=0.02, reduction="none").mean(dim=-1)
            reg_w = active.float()
            reg_loss_acc = reg_loss_acc + ((giou_loss + 0.8 * l1_loss) * reg_w).sum()

            # DFL: exact interpolation over floor/ceil discrete bins
            def _dfl_1d(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                t_c = torch.clamp(target, 0.0, float(n_bins) - 1e-4)
                y_l = t_c.floor().long()
                y_r = torch.clamp(y_l + 1, max=n_bins)
                w_r = t_c - y_l.float()
                w_l = 1.0 - w_r
                lp = F.log_softmax(logits, dim=-1)
                nll_l = -torch.gather(lp, -1, y_l.unsqueeze(-1)).squeeze(-1)
                nll_r = -torch.gather(lp, -1, y_r.unsqueeze(-1)).squeeze(-1)
                return w_l * nll_l + w_r * nll_r

            tgt_l = (tau_pos - gs) / delta_phys
            tgt_r = (ge - tau_pos) / delta_phys
            dfl_pair = 0.5 * (_dfl_1d(l_log_pos, tgt_l) + _dfl_1d(r_log_pos, tgt_r))
            dfl_loss_acc = dfl_loss_acc + (dfl_pair * reg_w).sum()
            n_pos_total += n_act

    denom = max(1.0, n_pos_total)
    return 1.5 * (cls_loss_acc / max(1, len(trident_outputs))) + 1.5 * (reg_loss_acc / denom) + 0.5 * (dfl_loss_acc / denom)


class MSTridentVPGTransformer(OrderDebiasedVPGTransformer):
    """`H-CORE-4` (`ALGO-1` Full): 4-Level PTS-Aware Trident Relative-Boundary Pyramid + Dummy Tokens."""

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
        use_relation_prior: bool = True,
        use_motion_tokens: bool = True,
        order_debias: bool = False,
        concurrence_gate: bool = True,
        concurrence_gate_mode: str = "learned",
        trident_strides: tuple[int, ...] = (1, 2, 4, 8),
        trident_bins: int = 12,
        trident_ref_m: float = 48.0,
        num_dummy_tokens: int = 4,
    ) -> None:
        super().__init__(
            backbone_dims,
            d_model=d_model,
            d_grid=d_grid,
            n_heads=n_heads,
            n_enc_layers=n_enc_layers,
            n_dec_layers=n_dec_layers,
            dropout=dropout,
            min_span_dur=min_span_dur,
            adapter_bottleneck=adapter_bottleneck,
            peak_window_radius=peak_window_radius,
            use_relation_prior=use_relation_prior,
            use_motion_tokens=use_motion_tokens,
            order_debias=order_debias,
            concurrence_gate=concurrence_gate,
            concurrence_gate_mode=concurrence_gate_mode,
        )
        self.trident_strides = tuple(int(s) for s in trident_strides)
        self.trident_bins = int(trident_bins)
        self.trident_ref_m = float(trident_ref_m)
        self.num_dummy_tokens = int(num_dummy_tokens)

        # CG-DETR learnable background dummy tokens (residual gating into final grid)
        self.dummy_tokens = nn.Parameter(torch.randn(1, self.num_dummy_tokens, d_grid) * 0.02)
        self.dummy_gate_proj = nn.Linear(self.num_dummy_tokens, d_grid)
        nn.init.zeros_(self.dummy_gate_proj.weight)
        nn.init.zeros_(self.dummy_gate_proj.bias)

        self.trident_heads = nn.ModuleList([
            _TridentScaleHead(d_grid, n_bins=self.trident_bins, dropout=dropout * 0.5)
            for _ in self.trident_strides
        ])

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
        base_out = super().encode_and_decode(
            frame_embs=frame_embs,
            clause_embs=clause_embs,
            pts_sec=pts_sec,
            duration_sec=duration_sec,
            word_shares=word_shares,
            rel_ids=rel_ids,
            backbone_drop_mask=backbone_drop_mask,
        )
        g = base_out["grid"]  # (B, K, M, D_g)
        tau = base_out["tau"]  # (B, M)
        b_sz, k_ev, m_v, d_g = g.shape

        # CG-DETR background dummy absorption residual (zero-init for smooth start)
        g_norm = F.normalize(g.float(), dim=-1)
        d_norm = F.normalize(self.dummy_tokens.float(), dim=-1)  # (1, D_dummy, D_g)
        dummy_sim = torch.einsum("bkmd,nd->bkmn", g_norm, d_norm[0]).to(dtype=g.dtype)
        g_pyr_in = g - self.dummy_gate_proj(torch.sigmoid(dummy_sim))

        trident_outputs: list[dict[str, Any]] = []
        all_scores: list[torch.Tensor] = []
        all_spans: list[torch.Tensor] = []
        ref_m_int = max(8, int(round(self.trident_ref_m)))
        for s_val, head in zip(self.trident_strides, self.trident_heads):
            # H-CORE-4b fix: fixed physical pyramid grid `48 // s` (`48/24/12/6`) invariant across M=48 and M=128!
            t_len = max(1, ref_m_int // max(1, int(s_val)))
            g_s = _pool_1d_sequence(g_pyr_in.reshape(b_sz * k_ev, m_v, d_g), s_val, target_len=t_len).reshape(b_sz, k_ev, t_len, d_g)
            tau_s = _pool_1d_sequence(tau, s_val, target_len=t_len)
            ctr_l, left_l, right_l = head(g_s)
            spans_s, p_l, p_r = decode_trident_level_spans(
                tau_s, left_l, right_l,
                stride=s_val, ref_grid_m=self.trident_ref_m, min_span_dur=self.min_span_dur,
            )
            trident_outputs.append({
                "stride": s_val,
                "tau_s": tau_s,
                "center_logits": ctr_l,
                "left_logits": left_l,
                "right_logits": right_l,
                "spans_s": spans_s,
                "p_l": p_l,
                "p_r": p_r,
            })
            all_scores.append(ctr_l)
            all_spans.append(spans_s)

        # Select best multi-scale anchor per clause by highest centerness logit (no global tail pull!)
        cat_scores = torch.cat(all_scores, dim=2)  # (B, K, sum M_s)
        cat_spans = torch.cat(all_spans, dim=2)    # (B, K, sum M_s, 2)
        best_idx = torch.argmax(cat_scores, dim=2, keepdim=True)  # (B, K, 1)
        trident_pred = torch.gather(cat_spans.float(), 2, best_idx.unsqueeze(-1).expand(-1, -1, 1, 2)).squeeze(2)

        # Keep base global-softmax span as auxiliary `base_pred_spans`; expose Trident span as primary `pred_spans`
        base_out["base_pred_spans"] = base_out["pred_spans"]
        base_out["pred_spans"] = trident_pred.to(dtype=base_out["pred_spans"].dtype)
        base_out["trident_outputs"] = trident_outputs
        base_out["trident_center_scores"] = cat_scores
        base_out["trident_all_spans"] = cat_spans
        base_out["dummy_sim_mean"] = dummy_sim.float().mean(dim=-1)
        return base_out


class RelAwareCHNMVPGTransformer(MSTridentVPGTransformer):
    """`H-CORE-5`: Warm-startable `VPG v5` + Aux Adaptive Trident + `Pre->Post` Delta + `RelSoftMin`.

    CRITICAL design invariants (`#55`/`#57`):
    - PRIMARY `pred_spans` comes strictly from the ordered axial head (`base_pred_spans`),
      NEVER standalone Trident per-clause `argmax` (eliminating `NR-18` `dup_span=41` collapse).
    - `trident_outputs` (`48/24/12/6` fixed adaptive grid) acts strictly as auxiliary regularizer
      and multi-scale proposal source (`trident_pred_spans`).
    - `IntraEventPrePostDelta` uses a zero-initialized residual projection so warm-start from
      `VPG v5` preserves initial matching predictions before training.
    - `ReliabilityGatedSoftMinPool` enforces exact `unknown (r_k=0) -> 0` abstention.
    """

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
        use_relation_prior: bool = True,
        use_motion_tokens: bool = True,
        order_debias: bool = False,
        concurrence_gate: bool = True,
        concurrence_gate_mode: str = "learned",
        trident_strides: tuple[int, ...] = (1, 2, 4, 8),
        trident_bins: int = 12,
        trident_ref_m: float = 48.0,
        num_dummy_tokens: int = 4,
        softmin_alpha: float = 0.65,
        softmin_beta: float = 2.0,
        d_state: int | None = None,
        state_mode: str = "query_conditioned",
    ) -> None:
        super().__init__(
            backbone_dims,
            d_model=d_model,
            d_grid=d_grid,
            n_heads=n_heads,
            n_enc_layers=n_enc_layers,
            n_dec_layers=n_dec_layers,
            dropout=dropout,
            min_span_dur=min_span_dur,
            adapter_bottleneck=adapter_bottleneck,
            peak_window_radius=peak_window_radius,
            use_relation_prior=use_relation_prior,
            use_motion_tokens=use_motion_tokens,
            order_debias=order_debias,
            concurrence_gate=concurrence_gate,
            concurrence_gate_mode=concurrence_gate_mode,
            trident_strides=trident_strides,
            trident_bins=trident_bins,
            trident_ref_m=trident_ref_m,
            num_dummy_tokens=num_dummy_tokens,
        )
        from videntra.localization.counterfactual_negatives import (
            IntraEventPrePostDelta,
            ReliabilityGatedSoftMinPool,
        )

        self.softmin_alpha = float(softmin_alpha)
        self.softmin_beta = float(softmin_beta)
        self.state_mode = str(state_mode).strip().lower()
        self.d_state = int(d_state) if d_state is not None else int(d_model)
        self.prepost_delta = IntraEventPrePostDelta(
            d_model=d_model, d_state=self.d_state, state_mode=self.state_mode
        )
        self.rel_softmin_pool = ReliabilityGatedSoftMinPool(
            alpha=self.softmin_alpha, beta=self.softmin_beta
        )
        self.primary_head = "axial"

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
        clause_observability: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        return self.encode_and_decode(
            frame_embs=frame_embs,
            clause_embs=clause_embs,
            pts_sec=pts_sec,
            duration_sec=duration_sec,
            word_shares=word_shares,
            rel_ids=rel_ids,
            backbone_drop_mask=backbone_drop_mask,
            clause_observability=clause_observability,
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
        clause_observability: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        out = super().encode_and_decode(
            frame_embs=frame_embs,
            clause_embs=clause_embs,
            pts_sec=pts_sec,
            duration_sec=duration_sec,
            word_shares=word_shares,
            rel_ids=rel_ids,
            backbone_drop_mask=backbone_drop_mask,
        )
        # Keep ordered axial head as PRIMARY; demote Trident argmax to auxiliary proposal source.
        trident_pred = out["pred_spans"]
        axial_pred = out["base_pred_spans"]
        out["trident_pred_spans"] = trident_pred
        out["pred_spans"] = axial_pred

        # Strictly outside-span Pre->Post state-transition delta (zero-init residual).
        if self.state_mode == "query_conditioned":
            pp = self.prepost_delta.score_bilinear(
                out["v_mod"], axial_pred, out["tau"], clause_ctx=out["t_ctx"]
            )
            resid = pp["resid"]
            delta_v = pp["v_delta"]
            valid_m = pp["valid_mask"]
            out["q_state_dir"] = pp["q_dir"]
            out["prepost_state_cos"] = pp["state_cos"]
        else:
            resid, delta_v, valid_m = self.prepost_delta(out["v_mod"], axial_pred, out["tau"])
        clause_logits = out["clause_match_logits"] + resid
        if clause_observability is not None:
            obs = clause_observability.to(device=clause_logits.device, dtype=clause_logits.dtype)
        else:
            obs = torch.ones_like(clause_logits)
        video_logit = self.rel_softmin_pool(clause_logits, obs).to(dtype=clause_logits.dtype)

        out["clause_match_logits"] = clause_logits
        out["video_match_logit"] = video_logit
        out["prepost_delta_v"] = delta_v
        out["prepost_valid_mask"] = valid_m
        out["prepost_logit_resid"] = resid
        return out


_ALLOWED_WARMSTART_MISSING_PREFIXES = (
    "conc_gate_proj.",
    "dummy_tokens",
    "dummy_gate_proj.",
    "trident_heads.",
    "prepost_delta.",
)


def warm_start_from_vpg_v5(
    model: RelAwareCHNMVPGTransformer,
    ckpt_path: Path,
) -> dict[str, Any]:
    """Load compatible `CrossModalVPGTransformer` (`VPG v5`) weights strictly without touching source."""
    ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    src_sd = ck.get("state_dict") or ck.get("model_state_dict")
    if not isinstance(src_sd, Mapping):
        raise ValueError(f"Checkpoint {ckpt_path} missing state_dict")
    incompatible = model.load_state_dict(src_sd, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = list(incompatible.missing_keys)
    bad_missing = [k for k in missing if not k.startswith(_ALLOWED_WARMSTART_MISSING_PREFIXES)]
    if unexpected or bad_missing:
        raise RuntimeError(
            f"Warm-start mismatch from {ckpt_path}: unexpected={unexpected[:5]} bad_missing={bad_missing[:5]}"
        )
    return {
        "source_ckpt": str(ckpt_path),
        "loaded_count": len(src_sd) - len(unexpected),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


def _model_type_name(model: OrderDebiasedVPGTransformer) -> str:
    if isinstance(model, RelAwareCHNMVPGTransformer):
        return "RelAwareCHNMVPGTransformer"
    if isinstance(model, MSTridentVPGTransformer):
        return "MSTridentVPGTransformer"
    return "OrderDebiasedVPGTransformer"


def save_multiscale_vpg_checkpoint(
    model: OrderDebiasedVPGTransformer,
    dst_path: Path,
    *,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save an `OrderDebiasedVPGTransformer`, `MSTridentVPGTransformer`, or `RelAwareCHNMVPGTransformer` checkpoint."""
    is_trident = isinstance(model, MSTridentVPGTransformer)
    payload: dict[str, Any] = {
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
        "concurrence_gate_mode": str(model.concurrence_gate_mode),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra_meta": dict(extra_meta or {}),
    }
    if is_trident:
        payload["trident_strides"] = list(model.trident_strides)
        payload["trident_bins"] = int(model.trident_bins)
        payload["trident_ref_m"] = float(model.trident_ref_m)
        payload["num_dummy_tokens"] = int(model.num_dummy_tokens)
    if isinstance(model, RelAwareCHNMVPGTransformer):
        payload["softmin_alpha"] = float(model.softmin_alpha)
        payload["softmin_beta"] = float(model.softmin_beta)
        payload["d_state"] = int(model.d_state)
        payload["state_mode"] = str(model.state_mode)
    return atomic_torch_save(payload, Path(dst_path))


def load_multiscale_vpg_checkpoint(
    ckpt_path: Path,
    *,
    device: torch.device | str = "cpu",
) -> OrderDebiasedVPGTransformer:
    """Load an `OrderDebiasedVPGTransformer`, `MSTridentVPGTransformer`, or `RelAwareCHNMVPGTransformer` checkpoint strictly."""
    ck = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    mtype = str(ck.get("model_type", "OrderDebiasedVPGTransformer"))
    common_kw = dict(
        backbone_dims=ck["backbone_dims"],
        d_model=int(ck["d_model"]),
        d_grid=int(ck["d_grid"]),
        n_heads=int(ck["n_heads"]),
        n_enc_layers=int(ck["n_enc_layers"]),
        n_dec_layers=int(ck["n_dec_layers"]),
        dropout=float(ck["dropout"]),
        min_span_dur=float(ck["min_span_dur"]),
        adapter_bottleneck=int(ck.get("adapter_bottleneck", 0)),
        peak_window_radius=int(ck.get("peak_window_radius", 0)),
        use_relation_prior=bool(ck.get("use_relation_prior", True)),
        use_motion_tokens=bool(ck.get("use_motion_tokens", True)),
        order_debias=bool(ck.get("order_debias", True)),
        concurrence_gate=bool(ck.get("concurrence_gate", True)),
        concurrence_gate_mode=str(ck.get("concurrence_gate_mode", "learned")),
    )
    if mtype == "RelAwareCHNMVPGTransformer":
        sd_keys = ck.get("state_dict") or {}
        inferred_mode = "global_legacy" if "prepost_delta.proj.weight" in sd_keys else "query_conditioned"
        model: OrderDebiasedVPGTransformer = RelAwareCHNMVPGTransformer(
            **common_kw,
            trident_strides=tuple(ck.get("trident_strides", (1, 2, 4, 8))),
            trident_bins=int(ck.get("trident_bins", 12)),
            trident_ref_m=float(ck.get("trident_ref_m", 48.0)),
            num_dummy_tokens=int(ck.get("num_dummy_tokens", 4)),
            softmin_alpha=float(ck.get("softmin_alpha", 0.65)),
            softmin_beta=float(ck.get("softmin_beta", 2.0)),
            d_state=int(ck["d_state"]) if "d_state" in ck else None,
            state_mode=str(ck.get("state_mode", inferred_mode)),
        ).to(device)
    elif mtype == "MSTridentVPGTransformer":
        model = MSTridentVPGTransformer(
            **common_kw,
            trident_strides=tuple(ck.get("trident_strides", (1, 2, 4, 8))),
            trident_bins=int(ck.get("trident_bins", 12)),
            trident_ref_m=float(ck.get("trident_ref_m", 48.0)),
            num_dummy_tokens=int(ck.get("num_dummy_tokens", 4)),
        ).to(device)
    else:
        model = OrderDebiasedVPGTransformer(**common_kw).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    return model
