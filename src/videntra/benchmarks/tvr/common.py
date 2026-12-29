"""Shared pure-Python/PyTorch utilities and neural building blocks for TVR benchmarks.

Migrated from `work/external_benchmarks/tvr_videntra/` to keep `src/videntra/`
self-contained with zero runtime imports from `work.*` or `videntra.evaluation`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


class _ConvSEBlock(nn.Module):
    """Depthwise/grouped temporal Conv + Squeeze-Excitation block."""

    def __init__(self, d_model: int, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=pad, groups=4)
        self.norm = nn.LayerNorm(d_model)
        self.se = nn.Sequential(
            nn.Linear(d_model, max(32, d_model // 4)),
            nn.GELU(),
            nn.Linear(max(32, d_model // 4), d_model),
            nn.Sigmoid(),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(dtype=x.dtype)
        xm = x * m
        h = self.conv(xm.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(self.norm(h))
        denom = m.sum(dim=1).clamp(min=1.0)
        pooled = xm.sum(dim=1) / denom
        scale = self.se(pooled).unsqueeze(1)
        return (x + self.drop(h * scale)) * m


def _build_soft_gaussian_targets(
    idx_pos: torch.Tensor,  # (B,)
    pos_mask: torch.Tensor,  # (B, T)
    m_cand: int,
    *,
    sigma: float = 0.65,
    soft: bool = True,
) -> torch.Tensor:
    bs, t_len = pos_mask.shape
    device = idx_pos.device
    t_grid = torch.arange(t_len, device=device, dtype=torch.float32).unsqueeze(0)  # (1, T)
    if soft:
        dist2 = (t_grid - idx_pos.float().unsqueeze(1)) ** 2
        w = torch.exp(-0.5 * dist2 / (sigma * sigma))
        # Restrict support to +-1 neighbor around target index
        within = (t_grid - idx_pos.float().unsqueeze(1)).abs() <= 1.01
        w = w * within.float() * pos_mask.float()
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    else:
        w = torch.zeros((bs, t_len), dtype=torch.float32, device=device)
        w.scatter_(1, idx_pos.unsqueeze(1), 1.0)
    full = torch.zeros((bs, m_cand, t_len), dtype=torch.float32, device=device)
    full[:, 0, :] = w
    return full.reshape(bs, m_cand * t_len)


def compute_vr_metrics(
    sim_matrix: np.ndarray,
    dev_rows: Sequence[Mapping[str, Any]],
    dev_vids: Sequence[str],
    cutoffs: Sequence[int] = (1, 5, 10, 30, 50, 100),
) -> dict[str, Any]:
    vid_to_col = {v: i for i, v in enumerate(dev_vids)}
    gt_cols = np.array([vid_to_col[str(r["vid_name"])] for r in dev_rows], dtype=np.int64)
    qtypes = np.array([str(r["type"]) for r in dev_rows])

    # Count how many gallery items have strictly higher score (exact rank; ties broken deterministically by index)
    gt_scores = sim_matrix[np.arange(len(dev_rows)), gt_cols][:, None]
    ranks = (sim_matrix > gt_scores).sum(axis=1) + 1  # 1-indexed

    overall = {f"VR_R@{k}": round(100.0 * float(np.mean(ranks <= k)), 2) for k in cutoffs}
    by_type = {}
    for qt in ("v", "t", "vt"):
        m = qtypes == qt
        if np.any(m):
            by_type[qt] = {f"VR_R@{k}": round(100.0 * float(np.mean(ranks[m] <= k)), 2) for k in cutoffs}
    return {"overall": overall, "by_type": by_type}


def apply_dual_softmax_np(sim: np.ndarray, tau_col: float = 0.05) -> np.ndarray:
    s = np.asarray(sim, dtype=np.float64)
    scaled = s / max(1e-4, float(tau_col))
    scaled -= np.max(scaled, axis=0, keepdims=True)
    p_col = np.exp(scaled)
    p_col /= np.maximum(1e-12, np.sum(p_col, axis=0, keepdims=True))
    return s + float(tau_col) * np.log(np.maximum(1e-12, p_col))


def apply_train_qbnorm_np(
    sim_eval: np.ndarray,
    sim_train_bank: np.ndarray,
    *,
    k_qb: int = 1,
    beta: float = 20.0,
) -> np.ndarray:
    """Strictly non-transductive Train-Querybank Dynamic Inverted Softmax (Bogolin et al., CVPR 2022).

    Column normalization uses ONLY the disjoint train querybank (`sim_train_bank`), never other eval queries.
    """
    s_ev = np.asarray(sim_eval, dtype=np.float64)
    s_qb = np.asarray(sim_train_bank, dtype=np.float64)
    scaled_qb = s_qb * float(beta)
    m_col = np.max(scaled_qb, axis=0, keepdims=True)
    lse_col = m_col + np.log(np.maximum(1e-12, np.sum(np.exp(scaled_qb - m_col), axis=0, keepdims=True)))
    if k_qb > 1:
        top_k = np.partition(s_qb, -k_qb, axis=0)[-k_qb:]
        hub_penalty = 0.5 * (lse_col / float(beta)) + 0.5 * np.mean(top_k, axis=0, keepdims=True)
        return s_ev - hub_penalty
    return s_ev - (lse_col / float(beta))
