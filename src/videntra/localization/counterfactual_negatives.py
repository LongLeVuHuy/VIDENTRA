"""H-CORE-5 (ALGO-4): RelAware-CHNM, Pre->Post State Delta & Reliability-Gated Soft-Min.

Provides CPU/GPU-safe, zero-leakage primitives:
1. Relation-aware counterfactual hard negative samplers (fixing `train_vpg_transformer.py#L574-585`
   `torch.roll` bug):
   - `sample_disjoint_order_swap`: swaps truly disjoint non-synonym pairs & updates `rel_ids` exactly.
   - `sample_video_reversal`: flips temporal axis & PTS only on non-symmetric disjoint sequences.
   - `sample_partial_chain_swap`: replaces 1 clause with a hard-negative donor clause.
   - `sample_repeat_duplication`: duplicates 1 clause on non-repeating sequences (`K -> K+1`).
2. `IntraEventPrePostDelta`: strictly disjoint outside-span `[s-d, s)` and `(e, e+d]` state delta
   (zero unary double-counting with `v_in`; negates cleanly under video reversal).
3. `ReliabilityGatedSoftMinPool`: observability-weighted mean + soft-min (`unknown -> 0` abstention).
4. `compute_chnm_margin_loss`: masked Softplus compositional margin loss.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ALLOWED_CHNM_SPLITS: frozenset[str] = frozenset(
    {"train_clean", "train_clean_ext", "synthetic_unit_test"}
)
VALID_ENTITY_STATE_SWAP_TYPES: frozenset[str] = frozenset(
    {"actor_swap", "object_swap", "state_swap"}
)
VALID_NEG_TYPES: frozenset[str] = frozenset(
    {"actor_swap", "object_swap", "state_swap", "order_swap"}
)


def assert_allowed_chnm_split(split_name: str) -> None:
    """Reject any non-training split to guarantee zero evaluation leakage."""
    norm = str(split_name or "").strip().lower()
    if norm not in ALLOWED_CHNM_SPLITS:
        raise ValueError(
            f"Zero-leakage violation: CHNM split_name={split_name!r} is forbidden; "
            f"allowed={sorted(ALLOWED_CHNM_SPLITS)}"
        )


def _mean_clause_cos_matrix(clause_embs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Compute average pairwise clause cosine similarity `(B, K, K)` across backbones."""
    sim_acc: torch.Tensor | None = None
    n_bb = 0
    for vec in clause_embs.values():
        v_n = F.normalize(vec.float(), dim=-1)
        s = torch.bmm(v_n, v_n.transpose(1, 2))
        sim_acc = s if sim_acc is None else (sim_acc + s)
        n_bb += 1
    if sim_acc is None or n_bb == 0:
        raise ValueError("clause_embs must be non-empty")
    return sim_acc / float(n_bb)


def _recompute_rel_ids_from_gt(gt_spans_perm: torch.Tensor, *, tol: float = 1e-4) -> torch.Tensor:
    """Derive exact adjacent relation IDs (`0=start, 1=before, 2=after, 3=simultaneous`) from spans."""
    b_sz, k_ev, _ = gt_spans_perm.shape
    rel_out = torch.zeros((b_sz, k_ev), dtype=torch.long, device=gt_spans_perm.device)
    if k_ev < 2:
        return rel_out
    ps = gt_spans_perm[:, :-1, 0]
    pe = gt_spans_perm[:, :-1, 1]
    cs = gt_spans_perm[:, 1:, 0]
    ce = gt_spans_perm[:, 1:, 1]

    disj_fwd = pe <= cs + tol
    disj_rev = ce <= ps + tol
    rel_adj = torch.full((b_sz, k_ev - 1), 3, dtype=torch.long, device=gt_spans_perm.device)
    rel_adj = torch.where(disj_rev, torch.full_like(rel_adj, 2), rel_adj)
    rel_adj = torch.where(disj_fwd, torch.full_like(rel_adj, 1), rel_adj)
    rel_out[:, 1:] = rel_adj
    return rel_out


def sample_disjoint_order_swap(
    clause_embs: Mapping[str, torch.Tensor],
    word_shares: torch.Tensor,
    rel_ids: torch.Tensor,
    gt_spans: torch.Tensor,
    *,
    split_name: str = "train_clean",
    cos_thresh: float = 0.80,
    tol: float = 1e-4,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Swap one truly disjoint non-synonym clause pair `(i, j)` and recompute exact `rel_ids`.

    Returns `(swapped_clause_embs, swapped_word_shares, updated_rel_ids, valid_mask)`.
    Overlapping/simultaneous pairs are NEVER swapped (`valid_mask[b] = False` if none qualify).
    """
    assert_allowed_chnm_split(split_name)
    first_v = next(iter(clause_embs.values()))
    b_sz, k_ev, _ = first_v.shape
    device = first_v.device

    swapped_ce = {b: v.clone() for b, v in clause_embs.items()}
    swapped_ws = word_shares.clone()
    updated_rel = rel_ids.clone()
    valid_mask = torch.zeros((b_sz,), dtype=torch.bool, device=device)
    if k_ev < 2:
        return swapped_ce, swapped_ws, updated_rel, valid_mask

    cos_mat = _mean_clause_cos_matrix(clause_embs)
    gt_f = gt_spans.float()

    for b in range(b_sz):
        cands: list[tuple[int, int]] = []
        for i in range(k_ev):
            for j in range(i + 1, k_ev):
                # Must be strictly disjoint (forward OR reverse) AND not marked simultaneous
                disj_ij = float(gt_f[b, i, 1]) <= float(gt_f[b, j, 0]) + tol
                disj_ji = float(gt_f[b, j, 1]) <= float(gt_f[b, i, 0]) + tol
                not_simul = int(rel_ids[b, j]) != 3
                low_sim = float(cos_mat[b, i, j]) < float(cos_thresh)
                if (disj_ij or disj_ji) and not_simul and low_sim:
                    cands.append((i, j))
        if not cands:
            continue
        pick_idx = int(torch.randint(0, len(cands), (1,), generator=generator).item()) if len(cands) > 1 else 0
        i, j = cands[pick_idx]
        perm = torch.arange(k_ev, device=device)
        perm[i], perm[j] = j, i
        for bb in swapped_ce:
            swapped_ce[bb][b] = clause_embs[bb][b, perm]
        swapped_ws[b] = word_shares[b, perm]
        updated_rel[b] = _recompute_rel_ids_from_gt(gt_f[b : b + 1, perm], tol=tol)[0]
        valid_mask[b] = True

    return swapped_ce, swapped_ws, updated_rel, valid_mask


def sample_video_reversal(
    frame_embs: Mapping[str, torch.Tensor],
    pts_sec: torch.Tensor,
    duration_sec: torch.Tensor,
    gt_spans: torch.Tensor,
    clause_embs: Mapping[str, torch.Tensor],
    *,
    split_name: str = "train_clean",
    min_gap: float = 0.05,
    cos_thresh: float = 0.70,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Reverse visual frames & PTS timestamps; valid only on asymmetric disjoint sequences."""
    assert_allowed_chnm_split(split_name)
    b_sz, k_ev, _ = gt_spans.shape
    device = pts_sec.device

    rev_fe = {b: torch.flip(v, dims=[1]).contiguous() for b, v in frame_embs.items()}
    dur = duration_sec.to(device=device, dtype=pts_sec.dtype).view(b_sz, 1)
    rev_pts = torch.clamp(dur - torch.flip(pts_sec, dims=[1]), min=0.0)
    rev_pts = torch.minimum(rev_pts, dur)

    valid_mask = torch.zeros((b_sz,), dtype=torch.bool, device=device)
    if k_ev < 2:
        return rev_fe, rev_pts, valid_mask

    cos_mat = _mean_clause_cos_matrix(clause_embs)
    gt_f = gt_spans.float()
    for b in range(b_sz):
        ok = False
        for i in range(k_ev):
            for j in range(i + 1, k_ev):
                gap_ij = float(gt_f[b, j, 0] - gt_f[b, i, 1])
                gap_ji = float(gt_f[b, i, 0] - gt_f[b, j, 1])
                if max(gap_ij, gap_ji) >= float(min_gap) and float(cos_mat[b, i, j]) < float(cos_thresh):
                    ok = True
                    break
            if ok:
                break
        valid_mask[b] = ok

    return rev_fe, rev_pts, valid_mask


def sample_partial_chain_swap(
    clause_embs: Mapping[str, torch.Tensor],
    word_shares: torch.Tensor,
    rel_ids: torch.Tensor,
    *,
    split_name: str = "train_clean",
    cos_low: float = 0.45,
    cos_high: float = 0.78,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replace exactly 1 clause with a hard-negative donor clause from another video in batch."""
    assert_allowed_chnm_split(split_name)
    bbs = sorted(clause_embs.keys())
    first_v = clause_embs[bbs[0]]
    b_sz, k_ev, _ = first_v.shape
    device = first_v.device

    out_ce = {b: v.clone() for b, v in clause_embs.items()}
    out_ws = word_shares.clone()
    out_rel = rel_ids.clone()
    valid_mask = torch.zeros((b_sz,), dtype=torch.bool, device=device)
    if b_sz < 2 or k_ev < 1:
        return out_ce, out_ws, out_rel, valid_mask

    # Average per-backbone (B, B) similarity matrices (supports heterogeneous backbone dims)
    v_sim: torch.Tensor | None = None
    for b in bbs:
        m = F.normalize(clause_embs[b].float().mean(dim=1), dim=-1)
        s = m @ m.T
        v_sim = s if v_sim is None else (v_sim + s)
    assert v_sim is not None
    v_sim = v_sim / float(len(bbs))
    v_sim.fill_diagonal_(-1e4)
    donors = v_sim.argmax(dim=-1)

    for bi in range(b_sz):
        di = int(donors[bi].item())
        k_tgt = int(torch.randint(0, k_ev, (1,), generator=generator).item()) if k_ev > 1 else 0
        # Average similarity between target clause k_tgt and every donor clause
        sims = torch.zeros((k_ev,), device=device, dtype=torch.float32)
        for b in bbs:
            t_vec = F.normalize(clause_embs[b][bi, k_tgt].float(), dim=-1)
            d_mat = F.normalize(clause_embs[b][di].float(), dim=-1)
            sims = sims + (d_mat @ t_vec)
        sims = sims / float(len(bbs))

        in_band = torch.nonzero((sims >= float(cos_low)) & (sims <= float(cos_high)), as_tuple=False).flatten()
        if in_band.numel() > 0:
            # Pick highest similarity inside hard-negative band
            best_pos = int(in_band[torch.argmax(sims[in_band])].item())
            valid_mask[bi] = True
        else:
            # Fallback to donor clause closest to band center (avoid identical clone > cos_high)
            below = torch.nonzero(sims <= float(cos_high), as_tuple=False).flatten()
            if below.numel() == 0:
                continue
            target_mid = 0.5 * (float(cos_low) + float(cos_high))
            best_pos = int(below[torch.argmin((sims[below] - target_mid).abs())].item())
            valid_mask[bi] = True

        for b in bbs:
            out_ce[b][bi, k_tgt] = clause_embs[b][di, best_pos]

    return out_ce, out_ws, out_rel, valid_mask


def sample_repeat_duplication(
    clause_embs: Mapping[str, torch.Tensor],
    word_shares: torch.Tensor,
    rel_ids: torch.Tensor,
    *,
    split_name: str = "train_clean",
    max_self_cos: float = 0.75,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Duplicate 1 clause (`K -> K+1`) on non-repeating sequences as a repeat-confusion negative."""
    assert_allowed_chnm_split(split_name)
    bbs = sorted(clause_embs.keys())
    first_v = clause_embs[bbs[0]]
    b_sz, k_ev, _ = first_v.shape
    device = first_v.device

    out_ce = {b: torch.zeros((b_sz, k_ev + 1, clause_embs[b].shape[-1]), dtype=clause_embs[b].dtype, device=device) for b in bbs}
    out_ws = torch.zeros((b_sz, k_ev + 1), dtype=word_shares.dtype, device=device)
    out_rel = torch.zeros((b_sz, k_ev + 1), dtype=rel_ids.dtype, device=device)
    valid_mask = torch.zeros((b_sz,), dtype=torch.bool, device=device)

    if k_ev < 2:
        for b in bbs:
            out_ce[b][:, :k_ev] = clause_embs[b]
            out_ce[b][:, k_ev] = clause_embs[b][:, 0]
        out_ws[:, :k_ev] = 0.5 * word_shares
        out_ws[:, k_ev] = 0.5 * word_shares[:, 0]
        return out_ce, out_ws, out_rel, valid_mask

    cos_mat = _mean_clause_cos_matrix(clause_embs)
    eye = torch.eye(k_ev, device=device, dtype=torch.bool).unsqueeze(0)
    off_diag_max = cos_mat.masked_fill(eye, -1e4).amax(dim=(1, 2))

    for bi in range(b_sz):
        dup_k = int(torch.randint(0, k_ev, (1,), generator=generator).item())
        idx_list = list(range(dup_k + 1)) + [dup_k] + list(range(dup_k + 1, k_ev))
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=device)
        for b in bbs:
            out_ce[b][bi] = clause_embs[b][bi, idx_t]
        ws_new = word_shares[bi, idx_t].clone()
        ws_new = ws_new / torch.clamp(ws_new.sum(), min=1e-6)
        out_ws[bi] = ws_new
        r_new = rel_ids[bi, idx_t].clone()
        r_new[0] = 0
        r_new[dup_k + 1] = 1  # duplicated action must NOT share the exact same span (`before`)
        out_rel[bi] = r_new
        valid_mask[bi] = bool(float(off_diag_max[bi].item()) < float(max_self_cos))

    return out_ce, out_ws, out_rel, valid_mask


class IntraEventPrePostDelta(nn.Module):
    """Orthogonal outside-span `Pre -> Post` state-transition delta.

    Strictly masks out the interior `[s_k, e_k]` so there is ZERO unary double-counting with `v_in`.
    Modes:
    - `query_conditioned` (`H-CORE-7` default): bilinear scorer
      `q_dir = norm(W_t(q_k))`, `v_delta = norm(W_v(v_post - v_pre))`,
      `resid = alpha_state * (v_delta * q_dir).sum(-1) * valid_mask` with zero-init `alpha_state=0.0`
      so warm-start from `VPG v5` starts identically at step 0 while `L_state_dir` trains `W_t, W_v`
      from step 1.
    - `global_legacy`: Wave 5 backward-compatible single global vector (`proj`).
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int | None = None,
        state_mode: str = "query_conditioned",
        min_ctx: float = 0.02,
        max_ctx: float = 0.12,
        ctx_frac: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state) if d_state is not None else int(d_model)
        self.state_mode = str(state_mode).strip().lower()
        if self.state_mode not in {"query_conditioned", "global_legacy"}:
            raise ValueError(f"Unsupported state_mode={state_mode!r}")
        self.min_ctx = float(min_ctx)
        self.max_ctx = float(max_ctx)
        self.ctx_frac = float(ctx_frac)
        if self.state_mode == "query_conditioned":
            self.q_proj = nn.Linear(self.d_model, self.d_state, bias=False)
            self.v_proj = nn.Linear(self.d_model, self.d_state, bias=False)
            nn.init.orthogonal_(self.q_proj.weight)
            nn.init.orthogonal_(self.v_proj.weight)
            self.alpha_state = nn.Parameter(torch.zeros(()))
        else:
            self.proj = nn.Linear(self.d_model, 1)
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

    def _compute_raw_delta(
        self,
        v_seq: torch.Tensor,
        spans: torch.Tensor,
        tau: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unnormalized `(v_post - v_pre, valid_mask)` strictly outside `[s, e]`."""
        v_f = v_seq.float()
        sp = spans.float()
        s = sp[..., 0:1]  # (B, K, 1)
        e = sp[..., 1:2]
        dur = torch.clamp(e - s, min=1e-4)
        ctx = torch.clamp(self.ctx_frac * dur, min=self.min_ctx, max=self.max_ctx)
        t = tau.float().unsqueeze(1)  # (B, 1, M)

        # Strictly disjoint outside-span windows (0 overlap with interior [s, e])
        pre_mask = ((t >= (s - ctx)) & (t < s)).float()
        post_mask = ((t > e) & (t <= (e + ctx))).float()

        pre_sum = pre_mask.sum(dim=-1, keepdim=True)
        post_sum = post_mask.sum(dim=-1, keepdim=True)
        valid = (pre_sum.squeeze(-1) > 0.0) & (post_sum.squeeze(-1) > 0.0)

        w_pre = pre_mask / torch.clamp(pre_sum, min=1.0)
        w_post = post_mask / torch.clamp(post_sum, min=1.0)
        v_pre = torch.einsum("bkm,bmd->bkd", w_pre, v_f)
        v_post = torch.einsum("bkm,bmd->bkd", w_post, v_f)
        return (v_post - v_pre) * valid.unsqueeze(-1).float(), valid

    def compute_delta(
        self,
        v_seq: torch.Tensor,
        spans: torch.Tensor,
        tau: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(delta_v, valid_mask)` where `delta_v` is `(B, K, d_model)` and `valid_mask` is `(B, K)`."""
        raw_delta, valid = self._compute_raw_delta(v_seq, spans, tau)
        delta_v = F.normalize(raw_delta, dim=-1, eps=1e-6) * valid.unsqueeze(-1).float()
        return delta_v.to(dtype=v_seq.dtype), valid

    def compute_query_dir(self, clause_ctx: torch.Tensor) -> torch.Tensor:
        """Return normalized query-only state direction `q_dir = norm(W_t(q_k))` (`(B, K, d_state)`)."""
        if self.state_mode != "query_conditioned":
            raise RuntimeError("compute_query_dir requires state_mode='query_conditioned'")
        q_proj_w = self.q_proj.weight.float()
        q_lat = F.linear(clause_ctx.float(), q_proj_w)
        return F.normalize(q_lat, dim=-1, eps=1e-6).to(dtype=clause_ctx.dtype)

    def score_bilinear(
        self,
        v_seq: torch.Tensor,
        spans: torch.Tensor,
        tau: torch.Tensor,
        clause_ctx: torch.Tensor | None = None,
        q_emb: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute query-conditioned bilinear Pre->Post outputs in a single pass."""
        if self.state_mode != "query_conditioned":
            resid, dv, valid = self.forward(v_seq, spans, tau)
            return {
                "resid": resid,
                "q_dir": torch.zeros_like(dv),
                "v_delta": dv,
                "state_cos": torch.zeros_like(resid),
                "valid_mask": valid,
            }
        ctx = clause_ctx if clause_ctx is not None else q_emb
        raw_delta, valid = self._compute_raw_delta(v_seq, spans, tau)
        v_lat = F.linear(raw_delta.float(), self.v_proj.weight.float())
        valid_f = valid.float()
        v_delta = F.normalize(v_lat, dim=-1, eps=1e-6) * valid_f.unsqueeze(-1)
        if ctx is not None:
            q_lat = F.linear(ctx.float(), self.q_proj.weight.float())
            q_dir = F.normalize(q_lat, dim=-1, eps=1e-6)
            state_cos = (v_delta * q_dir).sum(dim=-1) * valid_f
            resid = self.alpha_state.float() * state_cos
        else:
            q_dir = torch.zeros_like(v_delta)
            state_cos = torch.zeros_like(valid_f)
            resid = torch.zeros_like(valid_f)
        out_dt = v_seq.dtype
        return {
            "resid": resid.to(dtype=out_dt),
            "q_dir": q_dir.to(dtype=out_dt),
            "v_delta": v_delta.to(dtype=out_dt),
            "state_cos": state_cos.to(dtype=out_dt),
            "valid_mask": valid,
        }

    def forward(
        self,
        v_seq: torch.Tensor,
        spans: torch.Tensor,
        tau: torch.Tensor,
        clause_ctx: torch.Tensor | None = None,
        q_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(logit_residual, delta_v, valid_mask)` (backward-compatible 3-tuple)."""
        if self.state_mode == "query_conditioned":
            out = self.score_bilinear(v_seq, spans, tau, clause_ctx=clause_ctx, q_emb=q_emb)
            return out["resid"], out["v_delta"], out["valid_mask"]
        delta_v, valid = self.compute_delta(v_seq, spans, tau)
        resid = self.proj(delta_v).squeeze(-1) * valid.to(dtype=delta_v.dtype)
        return resid, delta_v, valid


def compute_state_dir_reversal_loss(
    q_dir: torch.Tensor,
    v_delta: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    q_dir_swap: torch.Tensor | None = None,
    swap_valid_mask: torch.Tensor | None = None,
    margin_rev: float = 0.35,
    margin_swap: float = 0.30,
    temp: float = 4.0,
    w_rev: float = 0.40,
    w_swap: float = 0.60,
    w_inbatch: float = 0.35,
) -> torch.Tensor:
    """Contrastive state-direction loss (`H-CORE-7`) preventing rank-1 collapse.

    Combines:
    1. Temporal reversal margin: `cos(q_k, +v_delta) > cos(q_k, -v_delta)` on valid exterior events.
    2. State-swap query margin (when `q_dir_swap` supplied): `cos(q_k, +v_delta) > cos(q_swap, +v_delta)`.
    3. In-batch symmetric InfoNCE across distinct valid `(q_i, v_i)` pairs to enforce directional diversity.
    """
    q_f = q_dir.float()
    v_f = v_delta.float()
    vm = valid_mask.bool()
    loss = q_f.new_zeros(())
    if not bool(vm.any()):
        return loss

    # 1. Temporal reversal: push (+v_delta, q_k) above (-v_delta, q_k)
    cos_pos = (v_f * q_f).sum(dim=-1)
    gap_rev = 2.0 * cos_pos[vm]
    loss = loss + float(w_rev) * F.softplus(float(temp) * (float(margin_rev) - gap_rev)).mean()

    # 2. Antonym/state-swapped query negative on exact same +v_delta
    if q_dir_swap is not None and swap_valid_mask is not None:
        sm = swap_valid_mask.bool() & vm
        if bool(sm.any()):
            cos_sw = (v_f * q_dir_swap.float()).sum(dim=-1)
            gap_sw = cos_pos[sm] - cos_sw[sm]
            loss = loss + float(w_swap) * F.softplus(float(temp) * (float(margin_swap) - gap_sw)).mean()

    # 3. In-batch symmetric InfoNCE (guarantees distinct q_dir directions, preventing constant-vector collapse)
    q_flat = q_f[vm]
    v_flat = v_f[vm]
    n_valid = int(q_flat.shape[0])
    if n_valid >= 2 and float(w_inbatch) > 0.0:
        logits = float(temp) * (q_flat @ v_flat.T)
        targets = torch.arange(n_valid, device=logits.device)
        ce_q2v = F.cross_entropy(logits, targets)
        ce_v2q = F.cross_entropy(logits.T, targets)
        loss = loss + float(w_inbatch) * 0.5 * (ce_q2v + ce_v2q)

    return loss


class ReliabilityGatedSoftMinPool(nn.Module):
    """Observability-weighted mean + soft-min pooling enforcing `unknown (r_k=0) -> 0` abstention."""

    def __init__(self, *, alpha: float = 0.65, beta: float = 2.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)

    def forward(self, clause_logits: torch.Tensor, observability: torch.Tensor) -> torch.Tensor:
        """Pool `(B, K)` clause logits using `(B, K)` observability weights in `[0, 1]`."""
        m = clause_logits.float()
        r = torch.clamp(observability.float(), min=0.0, max=1.0)
        r_sum = r.sum(dim=-1)
        has_obs = r_sum > self.eps
        safe_denom = torch.clamp(r_sum, min=self.eps)

        # Safe weighted mean (masked clauses contribute exact 0.0)
        w_mean = (r * m).sum(dim=-1) / safe_denom

        # Safe weighted soft-min (log(0) masked cleanly via large negative sentinel only where r == 0)
        log_r = torch.where(r > 0.0, torch.log(torch.clamp(r, min=1e-12)), torch.full_like(r, -1e9))
        safe_m = torch.where(r > 0.0, m, torch.zeros_like(m))
        lse = torch.logsumexp(log_r - self.beta * safe_m, dim=-1) - torch.log(safe_denom)
        w_softmin = -lse / self.beta

        pooled = self.alpha * w_mean + (1.0 - self.alpha) * w_softmin
        return torch.where(has_obs, pooled, torch.zeros_like(pooled))


def compute_chnm_margin_loss(
    pos_logits: torch.Tensor,
    neg_batches: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    margins: Mapping[str, float] | None = None,
    weights: Mapping[str, float] | None = None,
    temp: float = 3.0,
) -> torch.Tensor:
    """Compute BCE positive loss + masked Softplus compositional margin over counterfactual negatives."""
    pos_f = pos_logits.float()
    loss = F.binary_cross_entropy_with_logits(pos_f, torch.ones_like(pos_f))
    default_margins = {
        "order_swap": 0.45,
        "reversal": 0.45,
        "partial_swap": 0.30,
        "repeat_dup": 0.45,
        "actor_swap": 0.40,
        "object_swap": 0.40,
        "state_swap": 0.45,
    }
    default_weights = {
        "order_swap": 0.25,
        "reversal": 0.20,
        "partial_swap": 0.25,
        "repeat_dup": 0.20,
        "actor_swap": 0.25,
        "object_swap": 0.25,
        "state_swap": 0.25,
    }
    m_map = margins or default_margins
    w_map = weights or default_weights

    for name, (neg_l, valid_m) in neg_batches.items():
        vm = valid_m.bool()
        if not bool(vm.any()):
            continue
        mu = float(m_map.get(name, 0.40))
        w = float(w_map.get(name, 0.20))
        gap = pos_f[vm] - neg_l.float()[vm]
        loss = loss + w * F.softplus(float(temp) * (mu - gap)).mean()
    return loss


# ---------------------------------------------------------------------------
# Wave 3 Extension: Actor-Swap / Object-Swap / State-Swap Counterfactuals
# ---------------------------------------------------------------------------

_STATE_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    # Phrasal verbs first (longest match priority)
    ("picking up", "putting down"),
    ("picks up", "puts down"),
    ("picked up", "put down"),
    ("pick up", "put down"),
    ("turning on", "turning off"),
    ("turns on", "turns off"),
    ("turned on", "turned off"),
    ("turn on", "turn off"),
    ("putting on", "taking off"),
    ("puts on", "takes off"),
    ("put on", "take off"),
    ("putting in", "taking out"),
    ("puts in", "takes out"),
    ("put in", "take out"),
    ("sitting down", "standing up"),
    ("sits down", "stands up"),
    ("sat down", "stood up"),
    ("sit down", "stand up"),
    ("walking in", "walking out"),
    ("walks in", "walks out"),
    ("walked in", "walked out"),
    ("walk in", "walk out"),
    ("plugging in", "unplugging"),
    ("plugs in", "unplugs"),
    ("plugged in", "unplugged"),
    ("plug in", "unplug"),
    ("pouring in", "pouring out"),
    ("pours in", "pours out"),
    ("poured in", "poured out"),
    ("pour in", "pour out"),
    ("climbing up", "climbing down"),
    ("climbs up", "climbs down"),
    ("climbed up", "climbed down"),
    ("climb up", "climb down"),
    ("going in", "going out"),
    ("goes in", "goes out"),
    ("go in", "go out"),
    # Single-word verbs / adjectives
    ("opening", "closing"),
    ("opens", "closes"),
    ("opened", "closed"),
    ("open", "close"),
    ("filling", "emptying"),
    ("fills", "empties"),
    ("filled", "emptied"),
    ("fill", "empty"),
    ("entering", "exiting"),
    ("enters", "exits"),
    ("entered", "exited"),
    ("enter", "exit"),
    ("pushing", "pulling"),
    ("pushes", "pulls"),
    ("pushed", "pulled"),
    ("push", "pull"),
    ("starting", "stopping"),
    ("starts", "stops"),
    ("started", "stopped"),
    ("start", "stop"),
    ("beginning", "finishing"),
    ("begins", "finishes"),
    ("begin", "finish"),
    ("locking", "unlocking"),
    ("locks", "unlocks"),
    ("locked", "unlocked"),
    ("lock", "unlock"),
    ("tying", "untying"),
    ("ties", "unties"),
    ("tied", "untied"),
    ("tie", "untie"),
    ("zipping", "unzipping"),
    ("zips", "unzips"),
    ("zipped", "unzipped"),
    ("zip", "unzip"),
    ("adding", "removing"),
    ("adds", "removes"),
    ("added", "removed"),
    ("add", "remove"),
    ("raising", "lowering"),
    ("raises", "lowers"),
    ("raised", "lowered"),
    ("raise", "lower"),
    ("inside", "outside"),
)

_STATE_SWAP_MAP: dict[str, str] = {}
for _a, _b in _STATE_ANTONYM_PAIRS:
    _STATE_SWAP_MAP[_a] = _b
    _STATE_SWAP_MAP[_b] = _a

_STATE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_STATE_SWAP_MAP.keys(), key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

# Strictly number-agreement-matched actor swaps so grammar never leaks the negative label.
_ACTOR_SWAP_RULES: tuple[tuple[str, str], ...] = (
    # Plural -> Plural
    ("two men", "two women"),
    ("two women", "two men"),
    ("two boys", "two girls"),
    ("two girls", "two boys"),
    ("two children", "two adults"),
    ("several people", "several children"),
    ("some people", "some athletes"),
    ("people", "children"),
    ("men", "women"),
    ("women", "men"),
    ("boys", "girls"),
    ("girls", "boys"),
    ("kids", "adults"),
    ("children", "athletes"),
    ("players", "coaches"),
    ("they", "children"),
    # Singular -> Singular (article-preserving)
    ("man", "woman"),
    ("woman", "man"),
    ("boy", "girl"),
    ("girl", "boy"),
    ("guy", "lady"),
    ("lady", "guy"),
    ("child", "adult"),
    ("kid", "woman"),
    ("person", "child"),
    ("chef", "player"),
    ("coach", "student"),
    ("player", "referee"),
    ("athlete", "coach"),
    ("dog", "cat"),
    ("cat", "dog"),
    ("he", "she"),
    ("she", "he"),
)
_ACTOR_SWAP_MAP: dict[str, str] = dict(_ACTOR_SWAP_RULES)
_ACTOR_LEAD_PATTERN = re.compile(
    r"^(\s*(?:(?:then|finally|next|afterwards|later),?\s+)?)"
    r"((?:a|an|the)\s+)?"
    r"("
    + "|".join(re.escape(k) for k in sorted(_ACTOR_SWAP_MAP.keys(), key=len, reverse=True))
    + r")\b",
    flags=re.IGNORECASE,
)

# Category-matched object swaps (avoiding subject swaps by requiring preceding determiner/prep).
_OBJECT_CATEGORIES: tuple[tuple[str, ...], ...] = (
    ("bottle", "cup", "glass", "mug", "bowl", "plate", "pan", "pot", "jar", "pitcher"),
    ("apple", "banana", "orange", "tomato", "onion", "carrot", "potato", "lemon", "cake", "pizza"),
    ("knife", "spoon", "fork", "spatula", "whisk", "scissors"),
    ("ball", "frisbee", "racket", "bat", "puck", "hoop", "rope", "skateboard"),
    ("guitar", "piano", "violin", "flute", "microphone"),
    ("chair", "table", "couch", "sofa", "bed", "desk", "bench", "shelf"),
    ("door", "window", "drawer", "fridge", "cabinet", "box", "bag", "suitcase"),
    ("car", "truck", "bus", "bike", "bicycle", "motorcycle", "boat"),
    ("book", "laptop", "phone", "tablet", "keyboard", "remote"),
    ("hat", "jacket", "shirt", "shoe", "sock", "glove", "helmet", "towel", "scarf"),
)
_OBJECT_SWAP_MAP: dict[str, str] = {}
for _cat in _OBJECT_CATEGORIES:
    for _idx, _obj in enumerate(_cat):
        _OBJECT_SWAP_MAP[_obj] = _cat[(_idx + 1) % len(_cat)]

_OBJECT_DET_PATTERN = re.compile(
    r"\b(a|an|the|his|her|their|some|this|that)\s+("
    + "|".join(re.escape(k) for k in sorted(_OBJECT_SWAP_MAP.keys(), key=len, reverse=True))
    + r")\b",
    flags=re.IGNORECASE,
)
_VOWEL_START = re.compile(r"^[aeiou]", flags=re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in", "on",
        "at", "for", "with", "by", "from", "as", "and", "or", "then", "into", "onto", "that",
        "this", "his", "her", "their", "it", "he", "she", "they",
    }
)


def _match_case(template: str, replacement: str) -> str:
    if template.isupper() and len(template) > 1:
        return replacement.upper()
    if template[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _adjust_indefinite_article(det: str, noun: str) -> str:
    low = det.lower()
    if low not in {"a", "an"}:
        return det
    target = "an" if _VOWEL_START.match(noun) else "a"
    return _match_case(det, target)


def _lexical_jaccard(text_a: str, text_b: str) -> float:
    toks_a = {t for t in re.findall(r"[a-z]+", text_a.lower()) if t not in _STOPWORDS}
    toks_b = {t for t in re.findall(r"[a-z]+", text_b.lower()) if t not in _STOPWORDS}
    if not toks_a and not toks_b:
        return 1.0
    union = toks_a | toks_b
    return float(len(toks_a & toks_b)) / float(max(len(union), 1))


def _apply_lexical_swap(text: str, swap_type: str) -> tuple[str, str] | None:
    """Apply one deterministic lexical counterfactual (`actor_swap` / `object_swap` / `state_swap`)."""
    raw = str(text or "").strip()
    if not raw:
        return None
    if swap_type == "state_swap":
        for m in _STATE_PATTERN.finditer(raw):
            src = m.group(1)
            src_low = src.lower()
            # Filter non-verb spatial/adverbial senses of "close" (e.g., "close to", "up close", "close up")
            if src_low == "close":
                before = raw[: m.start(1)].rstrip().lower()
                after = raw[m.end(1) :].lstrip().lower()
                if before.endswith(("up", "too", "very", "pretty", "quite", "stands", "standing", "sits", "sitting", "gets", "getting", "is", "are", "was", "were")):
                    continue
                if after.startswith(("to ", "up", "by", "together", "at ", "in ", "on ", "with ", "down", "enough", ".", ",", ";")):
                    continue
            dst = _STATE_SWAP_MAP[src_low]
            dst_cased = _match_case(src, dst)
            out = raw[: m.start(1)] + dst_cased + raw[m.end(1) :]
            if out != raw:
                return out, f"{src_low}->{dst}"
        return None

    if swap_type == "actor_swap":
        m = _ACTOR_LEAD_PATTERN.match(raw)
        if not m:
            return None
        prefix, det, actor = m.group(1) or "", m.group(2) or "", m.group(3)
        dst = _ACTOR_SWAP_MAP[actor.lower()]
        dst_cased = _match_case(actor, dst)
        if det:
            det_parts = det.rstrip()
            det_adj = _adjust_indefinite_article(det_parts, dst) + det[len(det_parts) :]
            rule = f"{det_parts.lower()} {actor.lower()}->{det_adj.strip().lower()} {dst}"
        else:
            det_adj = ""
            rule = f"{actor.lower()}->{dst}"
        out = prefix + det_adj + dst_cased + raw[m.end(3) :]
        if out == raw:
            return None
        return out, rule

    if swap_type == "object_swap":
        low_text = raw.lower()
        for m in _OBJECT_DET_PATTERN.finditer(raw):
            det, obj = m.group(1), m.group(2)
            # Guard: do not rewrite if match is the very first word (likely actor/subject).
            if m.start() == 0:
                continue
            dst = _OBJECT_SWAP_MAP[obj.lower()]
            if re.search(rf"\b{re.escape(dst)}\b", low_text):
                continue
            det_adj = _adjust_indefinite_article(det, dst)
            dst_cased = _match_case(obj, dst)
            out = raw[: m.start(1)] + f"{det_adj} {dst_cased}" + raw[m.end(2) :]
            if out != raw:
                return out, f"{det.lower()} {obj.lower()}->{det_adj.lower()} {dst}"
        return None

    raise ValueError(f"Unsupported lexical swap_type={swap_type!r}")


def _role_norm(role: Mapping[str, Any] | None, key: str) -> str:
    if not isinstance(role, Mapping):
        return ""
    return str(role.get(key) or "").strip().lower()


def _matches_donor_role_swap(
    tgt_role: Mapping[str, Any] | None,
    dnr_role: Mapping[str, Any] | None,
    swap_type: str,
) -> bool:
    """True when donor shares the action (when labeled) while swapping the target role."""
    if not isinstance(tgt_role, Mapping) or not isinstance(dnr_role, Mapping):
        return False
    t_act, d_act = _role_norm(tgt_role, "action"), _role_norm(dnr_role, "action")
    if t_act and d_act and t_act != d_act and swap_type in {"actor_swap", "object_swap"}:
        return False
    if swap_type == "actor_swap":
        t_v, d_v = _role_norm(tgt_role, "actor"), _role_norm(dnr_role, "actor")
        return bool(t_v and d_v and t_v != d_v)
    if swap_type == "object_swap":
        t_v, d_v = _role_norm(tgt_role, "object"), _role_norm(dnr_role, "object")
        return bool(t_v and d_v and t_v != d_v)
    if swap_type == "state_swap":
        t_v, d_v = _role_norm(tgt_role, "state"), _role_norm(dnr_role, "state")
        return bool(t_v and d_v and t_v != d_v)
    return False


@dataclass
class EntityStateSwapResult:
    """Output bundle of `sample_entity_or_state_swap` with explicit provenance flags."""

    clause_embs: dict[str, torch.Tensor]
    word_shares: torch.Tensor
    rel_ids: torch.Tensor
    valid_mask: torch.Tensor
    neg_types: list[str]
    provenance: list[str]
    original_texts: list[str]
    swapped_texts: list[str]
    swap_indices: list[int]
    donor_cos: torch.Tensor


def sample_entity_or_state_swap(
    clause_embs: Mapping[str, torch.Tensor],
    word_shares: torch.Tensor,
    rel_ids: torch.Tensor,
    *,
    split_name: str = "train_clean",
    swap_type: str = "auto",
    cos_low: float = 0.55,
    cos_high: float = 0.88,
    clause_texts: Sequence[Sequence[str]] | None = None,
    clause_roles: Sequence[Sequence[Mapping[str, Any] | None]] | None = None,
    donor_pool: Mapping[str, torch.Tensor] | None = None,
    donor_texts: Sequence[str] | None = None,
    donor_roles: Sequence[Mapping[str, Any] | None] | None = None,
    generator: torch.Generator | None = None,
) -> EntityStateSwapResult:
    """Mine hard-negative clauses swapping actor, object, or state within `cos in [cos_low, cos_high]`.

    Priority per sample (zero LLM calls at training time):
    1. `donor_role_swap`: donor inside `[cos_low, cos_high]` matches role metadata diff for target axis.
    2. `lexical_swap`: deterministic lexical swap on `clause_texts` paired with closest in-band donor.
    3. `embedding_proxy`: highest-similarity donor strictly inside `[cos_low, cos_high]` (flagged explicitly).
    4. `none`: `valid_mask[b] = False` if no donor falls inside `[cos_low, cos_high]`.
    """
    assert_allowed_chnm_split(split_name)
    norm_swap = str(swap_type or "auto").strip().lower()
    if norm_swap != "auto" and norm_swap not in VALID_ENTITY_STATE_SWAP_TYPES:
        raise ValueError(
            f"Unsupported swap_type={swap_type!r}; expected 'auto' or one of {sorted(VALID_ENTITY_STATE_SWAP_TYPES)}"
        )

    bbs = sorted(clause_embs.keys())
    if not bbs:
        raise ValueError("clause_embs must be non-empty")
    first_v = clause_embs[bbs[0]]
    b_sz, k_ev, _ = first_v.shape
    device = first_v.device

    out_ce = {b: v.clone() for b, v in clause_embs.items()}
    out_ws = word_shares.clone()
    out_rel = rel_ids.clone()
    valid_mask = torch.zeros((b_sz,), dtype=torch.bool, device=device)
    donor_cos_out = torch.zeros((b_sz,), dtype=torch.float32, device=device)
    neg_types: list[str] = ["none"] * b_sz
    provenance: list[str] = ["none"] * b_sz
    original_texts: list[str] = [""] * b_sz
    swapped_texts: list[str] = [""] * b_sz
    swap_indices: list[int] = [-1] * b_sz

    if k_ev < 1 or b_sz < 1:
        return EntityStateSwapResult(
            out_ce, out_ws, out_rel, valid_mask, neg_types, provenance,
            original_texts, swapped_texts, swap_indices, donor_cos_out,
        )

    use_external_pool = donor_pool is not None
    if use_external_pool:
        pool_norm = {b: F.normalize(donor_pool[b].float().to(device), dim=-1) for b in bbs}
        n_pool = int(pool_norm[bbs[0]].shape[0])
        if n_pool == 0:
            return EntityStateSwapResult(
                out_ce, out_ws, out_rel, valid_mask, neg_types, provenance,
                original_texts, swapped_texts, swap_indices, donor_cos_out,
            )
        pool_raw = {b: donor_pool[b].to(device) for b in bbs}
        pool_t = list(donor_texts) if donor_texts is not None else None
        pool_r = list(donor_roles) if donor_roles is not None else None
    else:
        if b_sz < 2:
            return EntityStateSwapResult(
                out_ce, out_ws, out_rel, valid_mask, neg_types, provenance,
                original_texts, swapped_texts, swap_indices, donor_cos_out,
            )
        pool_norm = {b: F.normalize(clause_embs[b].float().reshape(b_sz * k_ev, -1), dim=-1) for b in bbs}
        pool_raw = {b: clause_embs[b].reshape(b_sz * k_ev, -1) for b in bbs}
        n_pool = b_sz * k_ev
        pool_t = [t for row in clause_texts for t in row] if clause_texts is not None else None
        pool_r = [r for row in clause_roles for r in row] if clause_roles is not None else None

    axis_order = (
        ("state_swap", "actor_swap", "object_swap")
        if norm_swap == "auto"
        else (norm_swap,)
    )

    for bi in range(b_sz):
        # Compute similarity matrix (K, n_pool) averaged across backbones
        sims_mat = torch.zeros((k_ev, n_pool), dtype=torch.float32, device=device)
        for b in bbs:
            t_norm = F.normalize(clause_embs[b][bi].float(), dim=-1)
            sims_mat = sims_mat + (t_norm @ pool_norm[b].T)
        sims_mat = sims_mat / float(len(bbs))
        if not use_external_pool:
            # Exclude same-video clauses to prevent trivial self-swaps
            sims_mat[:, bi * k_ev : (bi + 1) * k_ev] = -1e4

        in_band_mat = (sims_mat >= float(cos_low)) & (sims_mat <= float(cos_high))

        chosen: tuple[int, int, str, str, str, str, float] | None = None
        # Pass 1: exact role-swap match inside [cos_low, cos_high]
        if clause_roles is not None and pool_r is not None:
            for req_axis in axis_order:
                best_role: tuple[int, int, str, str, str, str, float] | None = None
                for ki in range(k_ev):
                    cand_ids = torch.nonzero(in_band_mat[ki], as_tuple=False).flatten().tolist()
                    if not cand_ids:
                        continue
                    t_role = clause_roles[bi][ki] if ki < len(clause_roles[bi]) else None
                    t_txt = (
                        str(clause_texts[bi][ki])
                        if clause_texts is not None and ki < len(clause_texts[bi])
                        else ""
                    )
                    for di in cand_ids:
                        if di >= len(pool_r):
                            continue
                        if _matches_donor_role_swap(t_role, pool_r[di], req_axis):
                            sc = float(sims_mat[ki, di].item())
                            d_txt = str(pool_t[di]) if pool_t is not None and di < len(pool_t) else t_txt
                            if best_role is None or sc > best_role[6]:
                                best_role = (ki, di, req_axis, "donor_role_swap", t_txt, d_txt, sc)
                if best_role is not None:
                    chosen = best_role
                    break

        # Pass 2: deterministic lexical swap paired with highest in-band donor embedding
        if chosen is None and clause_texts is not None:
            for req_axis in axis_order:
                best_lex: tuple[int, int, str, str, str, str, float] | None = None
                for ki in range(k_ev):
                    cand_ids = torch.nonzero(in_band_mat[ki], as_tuple=False).flatten()
                    if cand_ids.numel() == 0 or ki >= len(clause_texts[bi]):
                        continue
                    t_txt = str(clause_texts[bi][ki])
                    lex_res = _apply_lexical_swap(t_txt, req_axis)
                    if lex_res is None:
                        continue
                    sw_txt, _ = lex_res
                    best_local_idx = int(cand_ids[torch.argmax(sims_mat[ki, cand_ids])].item())
                    sc = float(sims_mat[ki, best_local_idx].item())
                    if best_lex is None or sc > best_lex[6]:
                        best_lex = (ki, best_local_idx, req_axis, "lexical_swap", t_txt, sw_txt, sc)
                if best_lex is not None:
                    chosen = best_lex
                    break

        # Pass 3: embedding-only proxy strictly inside [cos_low, cos_high]
        if chosen is None:
            cand_pairs = torch.nonzero(in_band_mat, as_tuple=False)
            if cand_pairs.numel() > 0:
                scores = sims_mat[cand_pairs[:, 0], cand_pairs[:, 1]]
                max_sc = scores.max()
                top_mask = torch.nonzero(scores >= max_sc - 1e-6, as_tuple=False).flatten()
                pick_pos = (
                    int(top_mask[torch.randint(0, top_mask.numel(), (1,), generator=generator).item()].item())
                    if top_mask.numel() > 1
                    else int(top_mask[0].item())
                )
                ki = int(cand_pairs[pick_pos, 0].item())
                di = int(cand_pairs[pick_pos, 1].item())
                sc = float(sims_mat[ki, di].item())
                req_axis = axis_order[0]
                t_txt = (
                    str(clause_texts[bi][ki])
                    if clause_texts is not None and ki < len(clause_texts[bi])
                    else ""
                )
                d_txt = str(pool_t[di]) if pool_t is not None and di < len(pool_t) else ""
                chosen = (ki, di, req_axis, "embedding_proxy", t_txt, d_txt, sc)

        if chosen is None:
            continue

        ki, di, axis_used, prov_used, t_txt, sw_txt, sc = chosen
        for b in bbs:
            out_ce[b][bi, ki] = pool_raw[b][di]
        valid_mask[bi] = True
        donor_cos_out[bi] = sc
        neg_types[bi] = axis_used
        provenance[bi] = prov_used
        original_texts[bi] = t_txt
        swapped_texts[bi] = sw_txt
        swap_indices[bi] = ki

    return EntityStateSwapResult(
        out_ce, out_ws, out_rel, valid_mask, neg_types, provenance,
        original_texts, swapped_texts, swap_indices, donor_cos_out,
    )


def build_train_clean_counterfactual_pairs(
    records: Sequence[Mapping[str, Any]],
    *,
    split_name: str = "train_clean",
    max_pairs_per_axis: int | None = None,
    tol: float = 1e-4,
    jaccard_thresh: float = 0.70,
    include_embedding_proxy: bool = False,
    clause_embs: Mapping[str, torch.Tensor] | None = None,
    cos_low: float = 0.55,
    cos_high: float = 0.88,
) -> dict[str, Any]:
    """Build deterministic zero-leakage counterfactual pairs from `train_clean` captions.

    Generates exact provenance-tagged pairs across all 4 axes:
    `actor_swap`, `object_swap`, `state_swap`, and `order_swap`.
    Rejects any non-training split immediately via `assert_allowed_chnm_split`.
    """
    assert_allowed_chnm_split(split_name)

    pairs: list[dict[str, Any]] = []
    counts: dict[str, int] = {
        "actor_swap": 0,
        "object_swap": 0,
        "state_swap": 0,
        "order_swap": 0,
    }
    counts_by_prov: dict[str, int] = {}
    covered_records: dict[str, set[str]] = {k: set() for k in counts}
    n_events = 0

    def _can_add(axis: str) -> bool:
        return max_pairs_per_axis is None or counts[axis] < int(max_pairs_per_axis)

    def _push_pair(pair: dict[str, Any]) -> None:
        axis = pair["neg_type"]
        prov = pair["provenance"]
        pairs.append(pair)
        counts[axis] += 1
        counts_by_prov[prov] = counts_by_prov.get(prov, 0) + 1
        covered_records[axis].add(pair["query_id"])

    for rec in records:
        qid = str(rec.get("query_id") or "")
        vid = str(rec.get("video_id") or "")
        sgid = str(rec.get("source_group_id") or vid)
        events = list(rec.get("events") or [])
        n_events += len(events)

        # Lexical axes: actor_swap, object_swap, state_swap
        for ki, ev in enumerate(events):
            txt = str(ev.get("text") or "").strip()
            if not txt:
                continue
            for axis in ("actor_swap", "object_swap", "state_swap"):
                if not _can_add(axis):
                    continue
                res = _apply_lexical_swap(txt, axis)
                if res is None:
                    continue
                sw_txt, rule = res
                _push_pair(
                    {
                        "query_id": qid,
                        "video_id": vid,
                        "source_group_id": sgid,
                        "split_name": split_name,
                        "neg_type": axis,
                        "provenance": "lexical_swap",
                        "is_proxy": False,
                        "target_clause_idx": ki,
                        "original_text": txt,
                        "counterfactual_text": sw_txt,
                        "swap_rule": rule,
                    }
                )

        # Temporal order axis: strictly disjoint, non-synonym adjacent or pairwise swap
        if _can_add("order_swap") and len(events) >= 2:
            for i in range(len(events)):
                if not _can_add("order_swap"):
                    break
                si = float(events[i].get("start_sec", 0.0))
                ei = float(events[i].get("end_sec", 0.0))
                ti = str(events[i].get("text") or "").strip()
                if not ti:
                    continue
                found = False
                for j in range(i + 1, len(events)):
                    sj = float(events[j].get("start_sec", 0.0))
                    ej = float(events[j].get("end_sec", 0.0))
                    tj = str(events[j].get("text") or "").strip()
                    if not tj or ti.lower() == tj.lower():
                        continue
                    disjoint = (ei <= sj + tol) or (ej <= si + tol)
                    if not disjoint:
                        continue
                    if _lexical_jaccard(ti, tj) >= float(jaccard_thresh):
                        continue
                    orig_order = " | ".join(str(e.get("text") or "").strip() for e in events)
                    sw_events = list(events)
                    sw_events[i], sw_events[j] = sw_events[j], sw_events[i]
                    sw_order = " | ".join(str(e.get("text") or "").strip() for e in sw_events)
                    _push_pair(
                        {
                            "query_id": qid,
                            "video_id": vid,
                            "source_group_id": sgid,
                            "split_name": split_name,
                            "neg_type": "order_swap",
                            "provenance": "temporal_disjoint_swap",
                            "is_proxy": False,
                            "swap_pair": [i, j],
                            "original_text": orig_order,
                            "counterfactual_text": sw_order,
                            "swap_rule": f"e{i}<->e{j}",
                        }
                    )
                    found = True
                    break
                if found:
                    break

    # Optional explicit embedding-proxy mining strictly flagged is_proxy=True
    if include_embedding_proxy and clause_embs is not None and len(records) >= 2:
        bbs = sorted(clause_embs.keys())
        pool = {b: F.normalize(clause_embs[b].float(), dim=-1) for b in bbs}
        n_total = int(pool[bbs[0]].shape[0])
        if n_total >= 2:
            sims = torch.zeros((n_total, n_total), dtype=torch.float32)
            for b in bbs:
                sims = sims + (pool[b] @ pool[b].T)
            sims = sims / float(len(bbs))
            sims.fill_diagonal_(-1e4)
            for ri in range(min(len(records), n_total)):
                qid = str(records[ri].get("query_id") or "")
                if qid in covered_records["actor_swap"]:
                    continue
                in_band = torch.nonzero((sims[ri] >= float(cos_low)) & (sims[ri] <= float(cos_high)), as_tuple=False).flatten()
                if in_band.numel() == 0:
                    continue
                di = int(in_band[torch.argmax(sims[ri, in_band])].item())
                _push_pair(
                    {
                        "query_id": qid,
                        "video_id": str(records[ri].get("video_id") or ""),
                        "source_group_id": str(records[ri].get("source_group_id") or records[ri].get("video_id") or ""),
                        "split_name": split_name,
                        "neg_type": "actor_swap",
                        "provenance": "embedding_proxy",
                        "is_proxy": True,
                        "target_clause_idx": 0,
                        "donor_index": di,
                        "donor_cos": float(sims[ri, di].item()),
                        "original_text": str(records[ri].get("query_text") or ""),
                        "counterfactual_text": str(records[di].get("query_text") or ""),
                        "swap_rule": f"proxy_cos={float(sims[ri, di].item()):.3f}",
                    }
                )

    any_covered = set().union(*covered_records.values())
    return {
        "split_name": split_name,
        "n_records": len(records),
        "n_events": n_events,
        "counts": counts,
        "counts_by_provenance": counts_by_prov,
        "record_coverage": {
            **{k: len(v) for k, v in covered_records.items()},
            "any_axis": len(any_covered),
        },
        "pairs": pairs,
    }
