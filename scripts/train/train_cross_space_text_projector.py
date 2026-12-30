"""Train CrossSpaceTextProjector (`sig400` 1152d -> `pe_l` 1024d & `pe_bigg` 1280d) strictly on train_clean."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.ranking.fast_reranker_features import verify_zero_overlap
from videntra.encoders.multibackbone_text import CrossSpaceTextProjector
from videntra.ranking.vedje_reranker import l2_normalize_np


def _fit_ridge_closed_form(x: np.ndarray, y: np.ndarray, reg: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Fit linear W (in_dim, out_dim) and bias (out_dim,) via Ridge regression."""
    x_mu = x.mean(axis=0, keepdims=True)
    y_mu = y.mean(axis=0, keepdims=True)
    xc = x - x_mu
    yc = y - y_mu
    d = xc.shape[1]
    xtx = (xc.T @ xc).astype(np.float64) + float(reg) * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(xtx, (xc.T @ yc).astype(np.float64)).astype(np.float32)  # (in_dim, out_dim)
    b = (y_mu[0] - x_mu[0] @ w).astype(np.float32)
    return w, b


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CrossSpaceTextProjector strictly on train_clean")
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path("work/activitynet_videocomp_20261124/fast_rerankers/text_space_projector.pt"),
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    verify_zero_overlap(args.work_root)
    qb_p = args.work_root / "query_bank_train_clean.npz"
    qb = np.load(str(qb_p), allow_pickle=False)

    sig_all = l2_normalize_np(np.vstack([qb["sig400_queries"], qb["sig400_clauses"]]).astype(np.float32))
    pel_all = l2_normalize_np(np.vstack([qb["pe_l_queries"], qb["pe_l_clauses"]]).astype(np.float32))
    peg_all = l2_normalize_np(np.vstack([qb["pe_bigg_queries"], qb["pe_bigg_clauses"]]).astype(np.float32))
    n_tot = int(sig_all.shape[0])

    rng = np.random.default_rng(int(args.seed))
    perm = rng.permutation(n_tot)
    n_val = max(200, int(0.10 * n_tot))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    proj = CrossSpaceTextProjector(
        in_dim=int(sig_all.shape[1]),
        target_dims={"pe_l": int(pel_all.shape[1]), "pe_bigg": int(peg_all.shape[1])},
        hidden_dim=1024,
    )

    # Closed-form Ridge initialization on train split only
    targets_np = {"pe_l": pel_all, "pe_bigg": peg_all}
    with torch.no_grad():
        for name, y_all in targets_np.items():
            w_np, b_np = _fit_ridge_closed_form(sig_all[tr_idx], y_all[tr_idx], reg=15.0)
            lin = proj.heads[name]["linear"]
            lin.weight.copy_(torch.from_numpy(w_np.T))
            lin.bias.copy_(torch.from_numpy(b_np))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    proj.to(device)
    proj.heads.train()

    # Check Ridge baseline on val
    with torch.no_grad():
        val_out_ridge = proj.project(sig_all[val_idx])
        ridge_cos = {
            k: float(np.mean(np.sum(val_out_ridge[k] * targets_np[k][val_idx], axis=1)))
            for k in ("pe_l", "pe_bigg")
        }
    print(f"[TrainProjector] n={n_tot} (tr={len(tr_idx)}, val={n_val}) | Ridge val cos={ridge_cos}", flush=True)

    proj.heads.train()
    opt = torch.optim.AdamW(proj.heads.parameters(), lr=float(args.lr), weight_decay=1e-4)
    x_tr_t = torch.from_numpy(sig_all[tr_idx]).to(device)
    y_tr_t = {k: torch.from_numpy(v[tr_idx]).to(device) for k, v in targets_np.items()}
    x_val_t = torch.from_numpy(sig_all[val_idx]).to(device)
    y_val_t = {k: torch.from_numpy(v[val_idx]).to(device) for k, v in targets_np.items()}

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in proj.heads.state_dict().items()}
    t0 = time.perf_counter()
    torch.manual_seed(int(args.seed))

    for ep in range(1, int(args.epochs) + 1):
        proj.heads.train()
        order = torch.randperm(len(tr_idx), device=device)
        for st in range(0, len(tr_idx), int(args.batch_size)):
            b_idx = order[st : st + int(args.batch_size)]
            xb = x_tr_t[b_idx]
            loss = torch.tensor(0.0, device=device)
            for name, head in proj.heads.items():
                pred = head["linear"](xb) + head["mlp"](xb)
                pred = F.normalize(pred, dim=-1)
                tgt = y_tr_t[name][b_idx]
                cos_loss = (1.0 - (pred * tgt).sum(dim=-1)).mean()
                logits = (pred @ tgt.T) / 0.07
                labels = torch.arange(xb.shape[0], device=device)
                nce_loss = F.cross_entropy(logits, labels)
                loss = loss + cos_loss + 0.15 * nce_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.heads.parameters(), 1.0)
            opt.step()

        proj.heads.eval()
        with torch.no_grad():
            val_cos_ep = {}
            for name, head in proj.heads.items():
                pv = F.normalize(head["linear"](x_val_t) + head["mlp"](x_val_t), dim=-1)
                val_cos_ep[name] = float((pv * y_val_t[name]).sum(dim=-1).mean().item())
            mean_val = 0.5 * (val_cos_ep["pe_l"] + val_cos_ep["pe_bigg"])
            if mean_val > best_score:
                best_score = mean_val
                best_state = {k: v.detach().cpu().clone() for k, v in proj.heads.state_dict().items()}

    proj.heads.load_state_dict(best_state)
    proj.to("cpu")
    out_p = proj.save(args.out_path)
    val_out_final = proj.project(sig_all[val_idx])
    final_cos = {
        k: float(np.mean(np.sum(val_out_final[k] * targets_np[k][val_idx], axis=1)))
        for k in ("pe_l", "pe_bigg")
    }
    receipt = {
        "train_source": "query_bank_train_clean.npz",
        "zero_overlap_verified": True,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(val_idx)),
        "ridge_val_cos": ridge_cos,
        "final_val_cos": final_cos,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
    }
    out_p.with_suffix(".meta.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[TrainProjector] Saved {out_p} | final_val_cos={final_cos} in {receipt['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
