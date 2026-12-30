"""Train & Evaluate R2-H1: VIDENTRA-VR-TVR v3 on tvr_train_sub -> tvr_dev.

Strictly follows Zero-Leakage rules:
- Trains ONLY on `work/external_benchmarks/tvr_dev/tvr_train_sub.jsonl` (76,255q / 15,251v)
- Evaluates ONLY on `work/external_benchmarks/tvr_dev/tvr_dev.jsonl` (10,920q / 2,184v)
- Uses atomic checkpointing & strict `--resume-ckpt` guard
- Combines neural VR v3 with official `tvqa_preprocessed_subtitles.jsonl` BM25 via query-adaptive fusion
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from videntra.benchmarks.protocol_guard import (  # noqa: E402
    TrustedSplitRegistry,
    validate_tvr_run_contract,
    verify_hex_sha256,
)
from videntra.benchmarks.tvr.bm25_subtitle import (  # noqa: E402
    SubtitleBM25Index,
    query_adaptive_vr_bm25_fusion,
)
from videntra.benchmarks.tvr.common import (  # noqa: E402
    apply_dual_softmax_np,
    apply_train_qbnorm_np,
    compute_vr_metrics,
    sha256_file,
)
from videntra.benchmarks.tvr.dataset import (  # noqa: E402
    DEFAULT_TVR_DEV_DIR,
    DEFAULT_TVR_FEATURE_ROOT,
    TVRFeatureBank,
    UniqueVideoBatchSampler,
)
from videntra.benchmarks.tvr.model_vr_v3 import (  # noqa: E402
    VIDENTRAVRStage1V3,
    compute_nonzero_sub_mask,
    compute_vr_v3_loss,
)
from videntra.benchmarks.tvr.postprocess_vcmr import validate_vr_shortlist_path  # noqa: E402
from videntra.runtime.checkpointing import (  # noqa: E402
    atomic_torch_save,
    atomic_write_text,
    build_checkpoint_payload,
    capture_rng_state,
    load_resume_checkpoint,
    restore_rng_state,
)
from videntra.runtime.hardware_profiles import (  # noqa: E402
    ThermalAndReliabilityGuard,
    apply_runtime_profile,
    build_adamw_kwargs,
    resolve_runtime_profile,
)
from videntra.runtime.prefetcher import WindowsPinnedPrefetcher  # noqa: E402

CLIP_LEN = 1.5
TYPE_TO_ID = {"v": 0, "t": 1, "vt": 2}
DEFAULT_SUB_JSONL = REPO_ROOT / "data/datasets/tvr/annotations/tvqa_preprocessed_subtitles.jsonl"
DEFAULT_LOCK_PATH = REPO_ROOT / "benchmark/protocol_locks/track2_vcmr_tvr_val.lock.json"


def validate_vr_v3_run_paths(
    *,
    train_jsonl: Path | None,
    eval_jsonl: Path | None,
    allow_full_train: bool = False,
    allow_locked_val: bool = False,
    lock_sha256: str | None = None,
    lock_file: Path = DEFAULT_LOCK_PATH,
    registry: TrustedSplitRegistry | None = None,
) -> None:
    """Enforce zero-leakage and lock guards for full-train (`tvr_train_release`) and val export."""
    if train_jsonl is not None:
        train_norm = str(train_jsonl).replace("\\", "/").lower()
        if "tvr_train_release" in train_norm and not allow_full_train:
            raise ValueError(f"Refusing full training split `{train_jsonl}` without explicit --allow-full-train.")
    if eval_jsonl is not None:
        eval_norm = str(eval_jsonl).replace("\\", "/").lower()
        if "tvr_val" in eval_norm and not allow_locked_val:
            raise ValueError(f"Refusing locked val split `{eval_jsonl}` without explicit --allow-locked-val.")
    if allow_locked_val or lock_sha256 is not None:
        norm_sha = verify_hex_sha256(lock_sha256, field_name="--lock-sha256")
    else:
        norm_sha = None

    has_train_file = train_jsonl is not None and Path(train_jsonl).is_file()
    has_eval_file = eval_jsonl is not None and Path(eval_jsonl).is_file()
    if has_train_file or has_eval_file:
        if has_eval_file and allow_locked_val and "tvr_val" in str(eval_jsonl).replace("\\", "/").lower():
            mode = "eval_final_val"
        elif has_train_file and not has_eval_file:
            mode = "train_only"
        elif has_eval_file and not has_train_file:
            mode = "eval_dev"
        else:
            mode = "train_dev"
        validate_tvr_run_contract(
            mode=mode,
            train_jsonl=train_jsonl if mode in ("train_dev", "train_only") else None,
            eval_jsonl=eval_jsonl if mode != "train_only" else None,
            allow_full_train=allow_full_train,
            allow_locked_val=allow_locked_val,
            lock_sha256=norm_sha,
            lock_file=lock_file,
            registry=registry,
        )
        return

    # Path-only fallback for non-existent synthetic unit-test fixtures: still require strict hex & lock file match.
    if eval_jsonl is not None:
        eval_norm = str(eval_jsonl).replace("\\", "/").lower()
        if "tvr_val" in eval_norm:
            expected_sha = sha256_file(lock_file)
            if norm_sha != expected_sha.lower():
                raise ValueError(f"Invalid --lock-sha256 for `{lock_file}` (expected {expected_sha}).")
            if registry is not None:
                if Path(lock_file).resolve() != registry.track2_lock_path.resolve() or expected_sha != registry.track2_lock_sha256:
                    raise ValueError(f"Untrusted lock file `{lock_file}`.")
        else:
            validate_vr_shortlist_path(eval_jsonl, allow_locked_val=allow_locked_val, lock_sha256=norm_sha)


class TVRStage1V3TrainDataset(Dataset):
    """Query-video pair dataset with precomputed static `[i_s, i_e]`, `q_type`, and subtitle masks."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], bank: TVRFeatureBank) -> None:
        self.rows = list(rows)
        self.bank = bank
        self.sub_nz_by_vid: dict[str, np.ndarray] = {
            vn: (
                (np.abs(sa.astype(np.float32)).sum(axis=-1) > 1e-3)
                if sa.shape[0] > 0
                else np.zeros((0,), dtype=bool)
            )
            for vn, sa in bank.sub_feats.items()
        }
        self.item_meta: list[tuple[int, str, int, int, int]] = []
        for r in self.rows:
            did = int(r["desc_id"])
            vn = str(r["vid_name"])
            l_pos = max(1, int(bank.vis_feats[vn].shape[0]))
            st = float(r["ts"][0])
            ed = float(r["ts"][1])
            c_s = st / CLIP_LEN
            c_e = max(c_s, ed / CLIP_LEN - 1.0)
            i_s = int(max(0, min(l_pos - 1, math.floor(c_s + 0.5))))
            i_e = int(max(i_s, min(l_pos - 1, math.floor(c_e + 0.5))))
            self.item_meta.append((did, vn, TYPE_TO_ID.get(str(r.get("type", "v")), 0), i_s, i_e))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        did, vn, q_type, i_s, i_e = self.item_meta[index]
        return {
            "desc_id": did,
            "vid_name": vn,
            "q_arr": self.bank.query_feats[did],
            "v_arr": self.bank.vis_feats[vn],
            "s_arr": self.bank.sub_feats[vn],
            "s_nz": self.sub_nz_by_vid[vn],
            "q_type": q_type,
            "i_s": i_s,
            "i_e": i_e,
        }


def collate_vr_v3_batch(
    batch: Sequence[Mapping[str, Any]],
    max_q_len: int = 30,
    max_v_len: int = 100,
) -> dict[str, torch.Tensor]:
    bs = len(batch)
    q_max = min(max_q_len, max(1, max(int(x["q_arr"].shape[0]) for x in batch)))
    v_max = min(max_v_len, max(1, max(int(x["v_arr"].shape[0]) for x in batch)))

    q_feat = torch.zeros((bs, q_max, 768), dtype=torch.float16)
    q_mask = torch.zeros((bs, q_max), dtype=torch.bool)
    v_feat = torch.zeros((bs, v_max, 4352), dtype=torch.float16)
    v_mask = torch.zeros((bs, v_max), dtype=torch.bool)
    s_feat = torch.zeros((bs, v_max, 768), dtype=torch.float16)
    s_mask = torch.zeros((bs, v_max), dtype=torch.bool)
    q_type = torch.zeros((bs,), dtype=torch.long)
    i_s = torch.zeros((bs,), dtype=torch.long)
    i_e = torch.zeros((bs,), dtype=torch.long)

    for i, item in enumerate(batch):
        qa = item["q_arr"]
        nq = min(int(qa.shape[0]), q_max)
        if nq > 0:
            q_feat[i, :nq] = torch.from_numpy(qa[:nq])
            q_mask[i, :nq] = True

        va = item["v_arr"]
        nv = min(int(va.shape[0]), v_max)
        if nv > 0:
            v_feat[i, :nv] = torch.from_numpy(va[:nv])
            v_mask[i, :nv] = True

        sa = item["s_arr"]
        ns = min(int(sa.shape[0]), nv if nv > 0 else v_max)
        if ns > 0:
            sa_t = torch.from_numpy(sa[:ns])
            s_feat[i, :ns] = sa_t
            s_nz = item.get("s_nz")
            s_mask[i, :ns] = torch.from_numpy(s_nz[:ns]) if s_nz is not None else compute_nonzero_sub_mask(sa_t)

        q_type[i] = int(item["q_type"])
        i_s[i] = min(int(item["i_s"]), v_max - 1)
        i_e[i] = max(int(i_s[i]), min(int(item["i_e"]), v_max - 1))

    return {
        "q_feat": q_feat,
        "q_mask": q_mask,
        "v_feat": v_feat,
        "v_mask": v_mask,
        "s_feat": s_feat,
        "s_mask": s_mask,
        "q_type": q_type,
        "i_s": i_s,
        "i_e": i_e,
    }


@torch.inference_mode()
def _encode_videos_v3(
    model: VIDENTRAVRStage1V3,
    vids: Sequence[str],
    bank: TVRFeatureBank,
    device: torch.device,
    video_bs: int = 128,
    store_on_cpu: bool = True,
) -> dict[str, torch.Tensor]:
    is_cuda = device.type == "cuda"
    in_dtype = torch.float16 if is_cuda else torch.float32
    keys = ("v_clips", "cv_mask", "s_clips", "cs_mask", "has_s")
    buckets: dict[str, list[torch.Tensor]] = {k: [] for k in keys}

    for st in range(0, len(vids), video_bs):
        sub = vids[st : st + video_bs]
        b = len(sub)
        vf = torch.zeros((b, 100, 4352), dtype=in_dtype, device=device)
        vm = torch.zeros((b, 100), dtype=torch.bool, device=device)
        sf = torch.zeros((b, 100, 768), dtype=in_dtype, device=device)
        sm = torch.zeros((b, 100), dtype=torch.bool, device=device)
        for i, vn in enumerate(sub):
            va = bank.vis_feats[vn]
            nv = min(int(va.shape[0]), 100)
            if nv > 0:
                vf[i, :nv] = torch.from_numpy(va[:nv]).to(device=device, dtype=in_dtype)
                vm[i, :nv] = True
            sa = bank.sub_feats[vn]
            ns = min(int(sa.shape[0]), nv if nv > 0 else 100)
            if ns > 0:
                sa_t = torch.from_numpy(sa[:ns]).to(device=device, dtype=in_dtype)
                sf[i, :ns] = sa_t
                sm[i, :ns] = compute_nonzero_sub_mask(sa_t)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
            enc = model.encode_video(vf, vm, sf, sm)
        for k in keys:
            t = enc[k]
            if is_cuda and t.is_floating_point():
                t = t.half()
            if store_on_cpu:
                t = t.cpu()
            buckets[k].append(t)

    return {k: torch.cat(buckets[k], dim=0) for k in keys}


@torch.inference_mode()
def _score_queries_v3(
    model: VIDENTRAVRStage1V3,
    rows: Sequence[Mapping[str, Any]],
    v_enc: Mapping[str, torch.Tensor],
    bank: TVRFeatureBank,
    device: torch.device,
    *,
    query_bs: int = 128,
    video_chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    is_cuda = device.type == "cuda"
    in_dtype = torch.float16 if is_cuda else torch.float32
    n_q = len(rows)
    n_v = int(v_enc["v_clips"].size(0))
    sim_mat = np.empty((n_q, n_v), dtype=np.float32)
    p_types = np.empty((n_q, 3), dtype=np.float32)

    for st in range(0, n_q, query_bs):
        sub = rows[st : st + query_bs]
        b = len(sub)
        qf = torch.zeros((b, 30, 768), dtype=in_dtype, device=device)
        qm = torch.zeros((b, 30), dtype=torch.bool, device=device)
        for i, r in enumerate(sub):
            qa = bank.query_feats[int(r["desc_id"])]
            nq = min(int(qa.shape[0]), 30)
            if nq > 0:
                qf[i, :nq] = torch.from_numpy(qa[:nq]).to(device=device, dtype=in_dtype)
                qm[i, :nq] = True
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
            q_enc = model.encode_query(qf, qm)
            sj, _, _ = model.score_pair_matrix(q_enc, v_enc, video_chunk=video_chunk)
        sim_mat[st : st + b] = sj.float().cpu().numpy()
        p_types[st : st + b] = q_enc["p_type"].float().cpu().numpy()
    return sim_mat, p_types


def _export_top100(mat: np.ndarray, rows: Sequence[Mapping[str, Any]], vids: Sequence[str]) -> dict[str, list[list[Any]]]:
    k = min(100, len(vids))
    out: dict[str, list[list[Any]]] = {}
    for qi, r in enumerate(rows):
        did = str(r["desc_id"])
        row = mat[qi]
        idx = np.argpartition(-row, k - 1)[:k]
        idx = idx[np.argsort(-row[idx])]
        out[did] = [[vids[int(j)], round(float(row[j]), 6)] for j in idx]
    return out


@torch.inference_mode()
def evaluate_dev_v3(
    model: VIDENTRAVRStage1V3,
    dev_rows: Sequence[Mapping[str, Any]],
    dev_vids: Sequence[str],
    train_qb_rows: Sequence[Mapping[str, Any]],
    bank: TVRFeatureBank,
    device: torch.device,
    *,
    bm25_sim_dev: np.ndarray | None = None,
) -> dict[str, Any]:
    model.eval()
    v_enc = _encode_videos_v3(model, dev_vids, bank, device)
    sim_raw, p_types = _score_queries_v3(model, dev_rows, v_enc, bank, device)
    sim_qb_ref, _ = _score_queries_v3(model, train_qb_rows, v_enc, bank, device)
    del v_enc

    sim_qb = apply_train_qbnorm_np(sim_raw, sim_qb_ref, k_qb=10, beta=20.0)
    sim_ds = apply_dual_softmax_np(sim_raw, tau_col=0.05)

    res: dict[str, Any] = {
        "sim_raw": sim_raw,
        "sim_qb": sim_qb,
        "sim_ds": sim_ds,
        "p_types": p_types,
        "raw": compute_vr_metrics(sim_raw, dev_rows, dev_vids),
        "train_qbnorm": compute_vr_metrics(sim_qb, dev_rows, dev_vids),
        "dual_softmax": compute_vr_metrics(sim_ds, dev_rows, dev_vids),
    }
    if bm25_sim_dev is not None:
        sim_hybrid = query_adaptive_vr_bm25_fusion(sim_ds, bm25_sim_dev, p_type=p_types)
        res["sim_hybrid"] = sim_hybrid
        res["hybrid_bm25"] = compute_vr_metrics(sim_hybrid, dev_rows, dev_vids)
    return res


@torch.no_grad()
def mine_train_hard_negatives_v3(
    model: VIDENTRAVRStage1V3,
    train_rows: Sequence[Mapping[str, Any]],
    train_vids: Sequence[str],
    bank: TVRFeatureBank,
    device: torch.device,
    *,
    subtitle_jsonl: Path = DEFAULT_SUB_JSONL,
    top_k: int = 100,
) -> dict[str, list[str]]:
    """Mine clean `tvr_train_sub`-only hard negatives combining VR v3 + Subtitle BM25."""
    model.eval()
    v_enc = _encode_videos_v3(model, train_vids, bank, device)
    bm25 = SubtitleBM25Index.from_jsonl(subtitle_jsonl, train_vids)

    out: dict[str, list[str]] = {}
    batch_sz = 256
    k_pick = min(int(top_k) + 2, len(train_vids))
    for st in range(0, len(train_rows), batch_sz):
        sub_rows = train_rows[st : st + batch_sz]
        sim_n, p_types = _score_queries_v3(model, sub_rows, v_enc, bank, device, query_bs=128, video_chunk=512)
        sim_b = bm25.score_queries([str(r["desc"]) for r in sub_rows])
        sim_hyb = query_adaptive_vr_bm25_fusion(sim_n, sim_b, p_type=p_types)
        for i, r in enumerate(sub_rows):
            pos_vn = str(r["vid_name"])
            idx = np.argpartition(-sim_hyb[i], k_pick - 1)[:k_pick]
            idx = idx[np.argsort(-sim_hyb[i, idx])]
            out[str(r["desc_id"])] = [train_vids[int(j)] for j in idx if train_vids[int(j)] != pos_vn][: int(top_k)]
    del v_enc
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train R2-H1 VIDENTRA-VR-TVR v3 on tvr_train_sub or tvr_train_release.")
    parser.add_argument("--dev-dir", type=Path, default=DEFAULT_TVR_DEV_DIR)
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--v2d-json", type=Path, default=REPO_ROOT / "data/datasets/tvr/annotations/tvr_video2dur_idx.json")
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_TVR_FEATURE_ROOT)
    parser.add_argument("--subtitle-jsonl", type=Path, default=DEFAULT_SUB_JSONL)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--eval-only-ckpt", type=Path, default=None)
    parser.add_argument("--export-val-top100", type=Path, default=None, help="Export query-only Top-100 VR+BM25 shortlist (zero val labels read).")
    parser.add_argument("--train-only", action="store_true", help="Full-train mode without touching tvr_val; exports final checkpoint & mined negs.")
    parser.add_argument("--allow-full-train", action="store_true")
    parser.add_argument("--allow-locked-val", action="store_true")
    parser.add_argument("--lock-sha256", default=None)
    parser.add_argument("--runtime-profile", choices=["eco", "balanced", "performance"], default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    profile = resolve_runtime_profile(args.runtime_profile)
    apply_runtime_profile(profile)

    is_export_val = args.export_val_top100 is not None
    is_eval_only = args.eval_only_ckpt is not None
    train_only = bool(args.train_only or (args.allow_full_train and args.eval_jsonl is None and not is_eval_only))

    train_path = None if is_export_val else (args.train_jsonl or (args.dev_dir / "tvr_train_sub.jsonl"))
    eval_path = None if train_only else (args.eval_jsonl or (args.dev_dir / "tvr_dev.jsonl"))
    if is_export_val:
        if not is_eval_only or eval_path is None:
            raise ValueError("--export-val-top100 requires --eval-only-ckpt and --eval-jsonl.")
        run_mode = "eval_final_val"
    elif train_only:
        run_mode = "train_only"
    else:
        run_mode = "train_dev"

    validate_tvr_run_contract(
        mode=run_mode,
        train_jsonl=train_path if run_mode in ("train_dev", "train_only") else None,
        eval_jsonl=eval_path if run_mode != "train_only" else None,
        allow_full_train=args.allow_full_train,
        allow_locked_val=args.allow_locked_val,
        lock_sha256=args.lock_sha256,
        lock_file=DEFAULT_LOCK_PATH,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    resume_ck = load_resume_checkpoint(args.resume_ckpt, map_location=device) if not is_eval_only else None

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if is_export_val:
        if not is_eval_only or eval_path is None:
            raise ValueError("--export-val-top100 requires --eval-only-ckpt and --eval-jsonl.")
        raw_v2d = json.loads(args.v2d_json.read_text(encoding="utf-8"))
        val_v2d = raw_v2d["val"] if "val" in raw_v2d else raw_v2d
        val_vids = sorted(val_v2d.keys())
        # Strictly strip query inputs ONLY (desc_id + desc); never read val vid_name, ts, or type
        val_q_rows = [
            {"desc_id": int(r["desc_id"]), "desc": str(r["desc"])}
            for r in (json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip())
        ]
        val_dids = [r["desc_id"] for r in val_q_rows]
        bank = TVRFeatureBank(feature_root=args.feature_root, video_names=val_vids, desc_ids=val_dids)
        bm25_val = SubtitleBM25Index.from_jsonl(args.subtitle_jsonl, val_vids)
        bm25_sim_val = bm25_val.score_queries([r["desc"] for r in val_q_rows])

        model = VIDENTRAVRStage1V3(d_model=args.d_model, nhead=args.nhead, dropout=0.1).to(device)
        ck = load_resume_checkpoint(args.eval_only_ckpt, map_location=device)
        assert ck is not None
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        v_enc = _encode_videos_v3(model, val_vids, bank, device)
        sim_raw, p_types = _score_queries_v3(model, val_q_rows, v_enc, bank, device)
        del v_enc
        sim_ds = apply_dual_softmax_np(sim_raw, tau_col=0.05)
        sim_hybrid = query_adaptive_vr_bm25_fusion(sim_ds, bm25_sim_val, p_type=p_types)
        payload = {
            "dual_softmax": _export_top100(sim_ds, val_q_rows, val_vids),
            "hybrid_bm25": _export_top100(sim_hybrid, val_q_rows, val_vids),
        }
        assert len(payload["hybrid_bm25"]) == len(val_q_rows), "Incomplete val query coverage!"
        atomic_write_text(json.dumps(payload) + "\n", args.export_val_top100)
        print(f"[VR-v3 Val Export] Exported {len(val_q_rows)} queries across {len(val_vids)} videos -> {args.export_val_top100}", flush=True)
        return

    assert train_path is not None
    train_rows = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_vids = sorted({str(r["vid_name"]) for r in train_rows})
    if train_only:
        raw_v2d = json.loads(args.v2d_json.read_text(encoding="utf-8"))
        val_vids_check = set((raw_v2d["val"] if "val" in raw_v2d else raw_v2d).keys())
        if not set(train_vids).isdisjoint(val_vids_check):
            raise RuntimeError("Zero-leakage violation: train_vids and val_vids overlap!")
        dev_rows: list[dict[str, Any]] = []
        dev_vids: list[str] = []
    else:
        assert eval_path is not None
        dev_rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        dev_vids = sorted({str(r["vid_name"]) for r in dev_rows})
        if not set(train_vids).isdisjoint(set(dev_vids)):
            raise RuntimeError("Zero-leakage violation: train_vids and dev_vids overlap!")

    all_vids = sorted(set(train_vids) | set(dev_vids))
    all_dids = [int(r["desc_id"]) for r in train_rows] + [int(r["desc_id"]) for r in dev_rows]
    bank = TVRFeatureBank(feature_root=args.feature_root, video_names=all_vids, desc_ids=all_dids)

    rng_qb = np.random.default_rng(args.seed)
    qb_idx = rng_qb.choice(len(train_rows), size=min(2048, len(train_rows)), replace=False)
    train_qb_rows = [train_rows[int(i)] for i in qb_idx]

    if train_only:
        bm25_sim_dev = None
    else:
        bm25_dev = SubtitleBM25Index.from_jsonl(args.subtitle_jsonl, dev_vids)
        bm25_sim_dev = bm25_dev.score_queries([str(r["desc"]) for r in dev_rows])

    if is_cuda:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats()

    model = VIDENTRAVRStage1V3(d_model=args.d_model, nhead=args.nhead, dropout=0.1).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[VIDENTRAVRStage1V3] params={n_params:,} d_model={args.d_model} nhead={args.nhead} on {device}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_only_ckpt is not None:
        ck = load_resume_checkpoint(args.eval_only_ckpt, map_location=device)
        assert ck is not None
        model.load_state_dict(ck["model_state_dict"])
        ev = evaluate_dev_v3(model, dev_rows, dev_vids, train_qb_rows, bank, device, bm25_sim_dev=bm25_sim_dev)
        print(json.dumps({"raw": ev["raw"], "dual_softmax": ev["dual_softmax"], "hybrid_bm25": ev["hybrid_bm25"]}, indent=2))
        return

    train_ds = TVRStage1V3TrainDataset(train_rows, bank)
    sampler = UniqueVideoBatchSampler(train_rows, batch_size=args.batch_size, seed=args.seed, same_show_prob=0.5)
    loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0, collate_fn=collate_vr_v3_batch, pin_memory=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, **build_adamw_kwargs(profile, is_cuda=is_cuda))
    total_steps = max(1, args.epochs * len(loader))
    warmup_steps = min(len(loader), max(1, total_steps // 12))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(max(1, warmup_steps))
        if s < warmup_steps
        else max(0.05, 0.5 * (1.0 + math.cos(math.pi * float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))))),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)

    start_ep = 1
    best_score = -1.0
    best_ep = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    if resume_ck is not None:
        model.load_state_dict(resume_ck["model_state_dict"], strict=True)
        if "opt_state_dict" in resume_ck:
            opt.load_state_dict(resume_ck["opt_state_dict"])
        if "sched_state_dict" in resume_ck:
            sched.load_state_dict(resume_ck["sched_state_dict"])
        if "scaler_state_dict" in resume_ck and resume_ck["scaler_state_dict"] is not None and is_cuda:
            scaler.load_state_dict(resume_ck["scaler_state_dict"])
        start_ep = int(resume_ck["epoch"]) + 1
        best_score = float(resume_ck.get("best_metric", resume_ck.get("best_score", -1.0)))
        best_ep = int(resume_ck.get("best_ep", 0))
        global_step = int(resume_ck.get("global_step", 0))
        history = list(resume_ck.get("history", []))
        restore_rng_state(resume_ck.get("rng_state"))
        del resume_ck

    code_hashes = {
        "train_tvr_vr_v3.py": sha256_file(Path(__file__)),
        "train_jsonl": sha256_file(train_path),
    }
    if eval_path is not None and not train_only:
        code_hashes["eval_jsonl"] = sha256_file(eval_path)
    serialized_args = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    eval_rows = dev_rows[:200] if args.max_steps is not None else dev_rows
    eval_bm25 = None if bm25_sim_dev is None else (bm25_sim_dev[:200] if args.max_steps is not None else bm25_sim_dev)

    guard = ThermalAndReliabilityGuard(profile)
    t0 = perf_counter()
    for ep in range(start_ep, args.epochs + 1):
        t_ep = perf_counter()
        sampler.set_epoch(ep)
        model.train()
        loss_sum_t: torch.Tensor | None = None
        n_steps = 0
        batch_iter: Any = (
            WindowsPinnedPrefetcher(
                loader, device=device, prefetch_depth=profile.prefetch_depth, use_copy_stream=profile.use_copy_stream
            )
            if is_cuda
            else loader
        )
        for step_i, batch in enumerate(batch_iter):
            batch_dev = (
                batch
                if is_cuda
                else {
                    k: (v.to(device, dtype=torch.float32) if v.dtype == torch.float16 else v.to(device))
                    for k, v in batch.items()
                }
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                loss, info = compute_vr_v3_loss(model, batch_dev, sync_scalars=False)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()
            global_step += 1
            n_steps += 1
            loss_sum_t = info["loss"] if loss_sum_t is None else (loss_sum_t + info["loss"])
            if n_steps % 200 == 0:
                guard.check_step(step=global_step, loss_value=float(info["loss"].item()))
            if args.max_steps is not None and (step_i + 1) >= int(args.max_steps):
                break

        avg_loss = float(loss_sum_t.item()) / max(1, n_steps) if loss_sum_t is not None else 0.0
        vram_res = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0
        if train_only:
            history.append({
                "epoch": ep,
                "train_loss": round(avg_loss, 4),
                "train_sec": round(perf_counter() - t_ep, 2),
                "vram_res_mib": vram_res,
            })
            print(f"[ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} vram={vram_res:.0f}MiB (train-only)", flush=True)
        else:
            ev = evaluate_dev_v3(model, eval_rows, dev_vids, train_qb_rows, bank, device, bm25_sim_dev=eval_bm25)
            ds_r10 = float(ev["dual_softmax"]["overall"]["VR_R@10"])
            hyb_r10 = float(ev["hybrid_bm25"]["overall"]["VR_R@10"])
            history.append({
                "epoch": ep,
                "train_loss": round(avg_loss, 4),
                "train_sec": round(perf_counter() - t_ep, 2),
                "vram_res_mib": vram_res,
                "ds_overall": ev["dual_softmax"]["overall"],
                "hybrid_overall": ev["hybrid_bm25"]["overall"],
            })
            print(
                f"[ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} ds_R@1/10={ev['dual_softmax']['overall']['VR_R@1']:.2f}/{ds_r10:.2f} "
                f"hyb_R@1/10={ev['hybrid_bm25']['overall']['VR_R@1']:.2f}/{hyb_r10:.2f} vram={vram_res:.0f}MiB",
                flush=True,
            )
            if hyb_r10 > best_score:
                best_score = hyb_r10
                best_ep = ep
                atomic_torch_save(
                    build_checkpoint_payload(
                        epoch=ep,
                        model_state_dict=model.state_dict(),
                        best_score=best_score,
                        best_ep=best_ep,
                        global_step=global_step,
                        history=history,
                        args=serialized_args,
                        hashes=code_hashes,
                    ),
                    args.out_dir / "best_vr_v3.pt",
                )
        atomic_torch_save(
            build_checkpoint_payload(
                epoch=ep,
                model_state_dict=model.state_dict(),
                opt_state_dict=opt.state_dict(),
                sched_state_dict=sched.state_dict(),
                scaler_state_dict=scaler.state_dict() if is_cuda else None,
                best_score=best_score,
                best_ep=best_ep,
                global_step=global_step,
                history=history,
                args=serialized_args,
                hashes=code_hashes,
                rng_state=capture_rng_state(),
            ),
            args.out_dir / "latest_vr_v3.pt",
        )

    if train_only:
        atomic_torch_save(
            build_checkpoint_payload(
                epoch=args.epochs,
                model_state_dict=model.state_dict(),
                best_score=best_score,
                best_ep=args.epochs,
                global_step=global_step,
                history=history,
                args=serialized_args,
                hashes=code_hashes,
            ),
            args.out_dir / "final_vr_v3.pt",
        )
        if args.max_steps is None:
            negs = mine_train_hard_negatives_v3(model, train_rows, train_vids, bank, device, subtitle_jsonl=args.subtitle_jsonl)
            atomic_write_text(json.dumps(negs) + "\n", args.out_dir / "tvr_train_release_vr_v3_bm25_negs.json")
        atomic_write_text(
            json.dumps(
                {
                    "train_only": True,
                    "epochs_completed": len(history),
                    "history": history,
                    "total_train_sec": round(perf_counter() - t0, 2),
                    "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0,
                },
                indent=2,
            )
            + "\n",
            args.out_dir / "vr_v3_fulltrain_metrics.json",
        )
        del model, bank
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
        return

    best_ck = load_resume_checkpoint(args.out_dir / "best_vr_v3.pt", map_location=device)
    assert best_ck is not None
    model.load_state_dict(best_ck["model_state_dict"])
    ev_final = evaluate_dev_v3(model, eval_rows, dev_vids, train_qb_rows, bank, device, bm25_sim_dev=eval_bm25)

    atomic_write_text(
        json.dumps(
            {
                "raw": _export_top100(ev_final["sim_raw"], eval_rows, dev_vids),
                "train_qbnorm": _export_top100(ev_final["sim_qb"], eval_rows, dev_vids),
                "dual_softmax": _export_top100(ev_final["sim_ds"], eval_rows, dev_vids),
                "hybrid_bm25": _export_top100(ev_final["sim_hybrid"], eval_rows, dev_vids),
            }
        )
        + "\n",
        args.out_dir / "tvr_dev_vr_v3_top100.json",
    )
    if args.max_steps is None:
        negs = mine_train_hard_negatives_v3(model, train_rows, train_vids, bank, device, subtitle_jsonl=args.subtitle_jsonl)
        atomic_write_text(json.dumps(negs) + "\n", args.out_dir / "tvr_train_sub_vr_v3_bm25_negs.json")

    atomic_write_text(
        json.dumps(
            {
                "best_epoch": best_ep,
                "best_metric": best_score,
                "raw": ev_final["raw"],
                "train_qbnorm": ev_final["train_qbnorm"],
                "dual_softmax": ev_final["dual_softmax"],
                "hybrid_bm25": ev_final["hybrid_bm25"],
                "history": history,
                "total_train_sec": round(perf_counter() - t0, 2),
                "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0,
            },
            indent=2,
        )
        + "\n",
        args.out_dir / "vr_v3_metrics.json",
    )
    del model, bank
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
