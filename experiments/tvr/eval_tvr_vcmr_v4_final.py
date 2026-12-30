"""Track 2 Final Locked Single-Shot TVR VCMR Evaluator (`tvr_val_release.jsonl`).

Enforces strict single-shot lock verification against `benchmark/protocol_locks/track2_vcmr_tvr_val.lock.json`,
supports 1- or 2-checkpoint sequential/logit-averaged `VIDENTRAVCMRStage2V4` inference (`<3.0 GiB` VRAM,
`--runtime-profile eco`), evaluates pre-registered VR regimes (`own_vr`, `hero`, `fusion`) with scale-invariant
VR softmax, computes all 8 VCMR + SVMR + VR metrics + `v/t/vt` subgroups via pinned `TVRetrieval/standalone_eval/eval.py`,
and runs 10,000-iter video-clustered paired bootstrap against DeMUL (`preds_top100.json`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import lmdb
import msgpack
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from videntra.benchmarks.tvr_training import (  # noqa: E402
    last_valid_lengths_cpu as _last_valid_lengths_cpu,
)
from videntra.evaluation.tvr_vcmr_evaluator import evaluate_svmr_dev_v4  # noqa: E402
from videntra.benchmarks.protocol_guard import (  # noqa: E402
    FinalEvalOnceGuard,
    TrustedSplitRegistry,
    load_trusted_split_registry,
    validate_tvr_run_contract,
    verify_hex_sha256,
)
from videntra.benchmarks.tvr.common import sha256_file  # noqa: E402
from videntra.benchmarks.tvr.dataset import DEFAULT_TVR_FEATURE_ROOT, TVRFeatureBank  # noqa: E402
from videntra.benchmarks.tvr.model_vcmr_v4 import VIDENTRAVCMRStage2V4, decode_vcmr_v4_spans  # noqa: E402
from videntra.benchmarks.tvr.postprocess_vcmr import zero_starvation_per_video_nms  # noqa: E402
from videntra.evaluation.tvr_vcmr_evaluator import (  # noqa: E402
    evaluate_tvr_vcmr,
    paired_bootstrap_tvr_vcmr,
    serialize_tvr_predictions,
)
from videntra.runtime.checkpointing import atomic_write_text, load_resume_checkpoint  # noqa: E402
from videntra.runtime.hardware_profiles import apply_runtime_profile, resolve_runtime_profile  # noqa: E402

DEFAULT_LOCK_PATH = REPO_ROOT / "benchmark/protocol_locks/track2_vcmr_tvr_val.lock.json"
DEFAULT_VAL_JSONL = REPO_ROOT / "data/datasets/tvr/annotations/tvr_val_release.jsonl"
DEFAULT_V2D_JSON = REPO_ROOT / "data/datasets/tvr/annotations/tvr_video2dur_idx.json"
DEFAULT_HERO_LMDB = REPO_ROOT / "data/datasets/tvr/features/tvr_feature_release/data/tvr_val_top100_hero"
DEFAULT_DEMUL_PREDS = REPO_ROOT / "work/external_benchmarks/demul_repro/val_full/preds_top100.json"
DEFAULT_SWEEP_ZNORM = REPO_ROOT / "work/experiments/hw_opt_20261215/v4_dev_postproc_sweep_znorm.json"

VCMR_8_COLS = ("0.5-r1", "0.5-r5", "0.5-r10", "0.5-r100", "0.7-r1", "0.7-r5", "0.7-r10", "0.7-r100")


def verify_locked_val_guard(
    *,
    allow_locked_val: bool,
    lock_sha256: str | None,
    lock_file: Path = DEFAULT_LOCK_PATH,
    registry: TrustedSplitRegistry | None = None,
) -> str:
    """Require explicit `--allow-locked-val`, canonical lock path, and registry-verified SHA-256."""
    if not allow_locked_val:
        raise ValueError("Refusing locked `tvr_val` evaluation without explicit --allow-locked-val.")
    reg = load_trusted_split_registry() if registry is None else registry
    norm_sha = verify_hex_sha256(lock_sha256, field_name="--lock-sha256")
    lock_p = Path(lock_file)
    if not lock_p.is_file():
        raise FileNotFoundError(f"Track 2 lock file not found: {lock_p}")
    if lock_p.resolve() != reg.track2_lock_path.resolve():
        raise ValueError(
            f"Untrusted lock file `{lock_p}`: expected canonical lock `{reg.track2_lock_path}`."
        )
    actual = sha256_file(lock_p)
    if norm_sha != actual or actual != reg.track2_lock_sha256:
        raise ValueError(
            f"Invalid --lock-sha256 mismatch for `{lock_p}` "
            f"(expected {reg.track2_lock_sha256}, actual={actual})."
        )
    return actual


def load_hero_val_top100_lmdb(
    lmdb_dir: Path,
    v2d_val: Mapping[str, Any],
    *,
    expected_desc_ids: Sequence[int] | None = None,
    top_k: int = 100,
) -> dict[str, list[list[Any]]]:
    """Load msgpack HERO Top-100 shortlist LMDB (`{desc_id -> [[vid_name, score], ...]}`)."""
    idx2vid = {
        int(info[1] if isinstance(info, (list, tuple)) else info["idx"]): str(vn)
        for vn, info in v2d_val.items()
    }
    env = lmdb.open(str(lmdb_dir), readonly=True, lock=False, readahead=False)
    out: dict[str, list[list[Any]]] = {}
    try:
        with env.begin(write=False) as txn:
            for k_b, v_b in txn.cursor():
                did_s = k_b.decode("utf-8")
                items = msgpack.loads(v_b, raw=False)
                out[did_s] = [[idx2vid[int(pair[0])], float(pair[1])] for pair in items[: int(top_k)]]
    finally:
        env.close()

    if expected_desc_ids is not None:
        missing = [int(d) for d in expected_desc_ids if str(int(d)) not in out]
        if missing:
            raise KeyError(f"HERO LMDB missing {len(missing)}/{len(expected_desc_ids)} desc_ids (first={missing[:5]})")
    return out


def load_json_vr_top100(
    json_path: Path,
    source_key: str = "hybrid_bm25",
    *,
    expected_desc_ids: Sequence[int] | None = None,
    top_k: int = 100,
) -> dict[str, list[list[Any]]]:
    """Load JSON Top-100 VR shortlist (`{desc_id -> [[vid_name, score], ...]}`)."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    sub = raw[source_key] if source_key in raw else raw
    out = {str(k): [[str(x[0]), float(x[1])] for x in v[: int(top_k)]] for k, v in sub.items()}
    if expected_desc_ids is not None:
        missing = [int(d) for d in expected_desc_ids if str(int(d)) not in out]
        if missing:
            raise KeyError(f"VR JSON `{json_path}` missing {len(missing)}/{len(expected_desc_ids)} desc_ids")
    return out


def _z_map_for_list(items: Sequence[Sequence[Any]]) -> tuple[dict[str, float], float]:
    if not items:
        return {}, 0.0
    scs = np.asarray([float(x[1]) for x in items], dtype=np.float64)
    mu = float(scs.mean())
    sd = max(1e-6, float(scs.std()))
    z_map = {str(x[0]): (float(x[1]) - mu) / sd for x in items}
    floor_z = float(min(z_map.values())) - 0.5
    return z_map, floor_z


def build_calibrated_vr_fusion(
    hero_top100: Mapping[str, Sequence[Sequence[Any]]],
    own_top100: Mapping[str, Sequence[Sequence[Any]]],
    *,
    w_hero: float = 0.65,
    w_own: float = 0.35,
    top_k: int = 100,
) -> dict[str, list[list[Any]]]:
    """Scale-invariant per-query z-score calibration fusing HERO and OwnVR top-100 lists."""
    fused: dict[str, list[list[Any]]] = {}
    for qid in hero_top100:
        h_items = hero_top100[qid]
        o_items = own_top100.get(qid, ())
        h_z, h_floor = _z_map_for_list(h_items)
        o_z, o_floor = _z_map_for_list(o_items)
        cand_vids = set(h_z.keys()) | set(o_z.keys())
        scored = [
            (
                vn,
                float(w_hero) * h_z.get(vn, h_floor) + float(w_own) * o_z.get(vn, o_floor),
            )
            for vn in cand_vids
        ]
        scored.sort(key=lambda x: (-x[1], x[0]))
        fused[str(qid)] = [[vn, round(sc, 6)] for vn, sc in scored[: int(top_k)]]
    return fused


def compute_vr_recall_from_shortlist(
    gt_rows: Sequence[Mapping[str, Any]],
    vr_top100: Mapping[str, Sequence[Sequence[Any]]],
    ks: Sequence[int] = (1, 5, 10, 50, 100),
) -> dict[str, float]:
    """Compute VR R@K from top-K shortlist."""
    n_q = max(1, len(gt_rows))
    hits = {int(k): 0 for k in ks}
    for r in gt_rows:
        gt_vn = str(r["vid_name"])
        cands = [str(x[0]) for x in vr_top100.get(str(r["desc_id"]), ())]
        for k in ks:
            if gt_vn in cands[: int(k)]:
                hits[int(k)] += 1
    return {f"VR_R@{k}": round(100.0 * hits[int(k)] / float(n_q), 2) for k in ks}


def load_demul_predictions_by_desc_id(demul_doc: Mapping[str, Any]) -> dict[int, list[tuple[str, float, float, float]]]:
    """Convert DeMUL `preds_top100.json` `{video2idx, VCMR}` into `{desc_id: [(vid_name, st, ed, score)]}`."""
    idx2vid = {int(idx): str(vn) for vn, idx in demul_doc["video2idx"].items()}
    out: dict[int, list[tuple[str, float, float, float]]] = {}
    for item in demul_doc["VCMR"]:
        did = int(item["desc_id"])
        out[did] = [
            (idx2vid[int(p[0])], float(p[1]), float(p[2]), float(p[3]))
            for p in item["predictions"]
        ]
    return out


def evaluate_and_bootstrap_vs_demul(
    gt_rows: Sequence[Mapping[str, Any]],
    cand_preds_by_did: Mapping[int, Sequence[tuple[str, float, float, float]]],
    demul_preds_by_did: Mapping[int, Sequence[tuple[str, float, float, float]]],
    *,
    n_resamples: int = 10000,
    seed: int = 20261215,
    use_upstream_if_available: bool = True,
) -> dict[str, Any]:
    """Evaluate candidate via TVRetrieval + run 10,000-iter paired cluster bootstrap vs DeMUL across 8 cols & v/t/vt."""
    vcmr_cand = evaluate_tvr_vcmr(gt_rows, cand_preds_by_did, use_upstream_if_available=use_upstream_if_available)
    vcmr_demul = evaluate_tvr_vcmr(gt_rows, demul_preds_by_did, use_upstream_if_available=use_upstream_if_available)

    vids = vcmr_cand["query_vid_names"]
    boot_8cols = {
        col: paired_bootstrap_tvr_vcmr(
            vcmr_cand["per_query_hits"][col],
            vcmr_demul["per_query_hits"][col],
            vids,
            n_resamples=n_resamples,
            seed=seed,
        )
        for col in VCMR_8_COLS
    }

    q_types = [str(r.get("type", "v")) for r in gt_rows]
    boot_subgroups: dict[str, dict[str, Any]] = {}
    for q_t in ("v", "t", "vt"):
        idx_t = [i for i, qt in enumerate(q_types) if qt == q_t]
        if not idx_t:
            continue
        sub_vids = [vids[i] for i in idx_t]
        boot_subgroups[q_t] = {
            col: paired_bootstrap_tvr_vcmr(
                [vcmr_cand["per_query_hits"][col][i] for i in idx_t],
                [vcmr_demul["per_query_hits"][col][i] for i in idx_t],
                sub_vids,
                n_resamples=n_resamples,
                seed=seed,
            )
            for col in ("0.5-r1", "0.7-r1")
        }

    return {
        "vcmr": {
            "used_upstream": vcmr_cand["used_upstream"],
            "total_queries": vcmr_cand["total_queries"],
            "metrics": vcmr_cand["metrics"],
            "metrics_by_type": vcmr_cand["metrics_by_type"],
        },
        "demul_reference": {
            "metrics": vcmr_demul["metrics"],
            "metrics_by_type": vcmr_demul["metrics_by_type"],
        },
        "bootstrap_8cols": boot_8cols,
        "bootstrap_subgroups": boot_subgroups,
    }


def _build_model_from_ckpt(ckpt_path: Path, device: torch.device) -> VIDENTRAVCMRStage2V4:
    ck = load_resume_checkpoint(ckpt_path, map_location=device)
    assert ck is not None
    c_args = ck.get("args") or {}
    model = VIDENTRAVCMRStage2V4(
        d_model=int(c_args.get("d_model", 384)),
        nhead=int(c_args.get("nhead", 8)),
        win_size=int(c_args.get("win_size", 5)),
        max_ctx_len=int(c_args.get("max_v_len", 100)),
        max_desc_len=30,
        max_pred_l=int(c_args.get("max_pred_l", 36)),
        vlad_clusters=int(c_args.get("vlad_clusters", 16)),
        gru_layers=int(c_args.get("gru_layers", 1)),
        dropout=0.1,
        drop_path=0.1,
    ).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    return model


@torch.inference_mode()
def run_ensemble_inference_and_eval(
    *,
    models: Sequence[VIDENTRAVCMRStage2V4],
    val_rows: Sequence[Mapping[str, Any]],
    v2d_val: Mapping[str, Any],
    regimes: Mapping[str, Mapping[str, Sequence[Sequence[Any]]]],
    bank: TVRFeatureBank,
    device: torch.device,
    top_k_vr: int,
    alpha_vr: float,
    tau_vr: float,
    demul_preds_by_did: Mapping[int, Sequence[tuple[str, float, float, float]]] | None = None,
    query_bs: int = 8,
    cand_chunk: int = 10,
) -> dict[str, Any]:
    """Run single-pass or union-cached multi-regime inference across 1 or 2 averaged `VCMR v4` models."""
    is_cuda = device.type == "cuda"
    in_dtype = torch.float16 if is_cuda else torch.float32
    val_vid2dur = {
        vn: float(info[0] if isinstance(info, (list, tuple)) else info["duration"])
        for vn, info in v2d_val.items()
    }
    sub_nz_by_vid = {
        vn: ((np.abs(sa.astype(np.float32)).sum(axis=-1) > 1e-3) if sa.shape[0] > 0 else np.zeros((0,), dtype=bool))
        for vn, sa in bank.sub_feats.items()
    }

    # Build deduplicated per-query candidate union across all requested VR regimes to avoid duplicate forward passes!
    union_vids_by_q: dict[int, list[str]] = {}
    for r in val_rows:
        did = int(r["desc_id"])
        did_s = str(did)
        seen: set[str] = set()
        u_list: list[str] = []
        for reg_map in regimes.values():
            for pair in reg_map[did_s][: int(top_k_vr)]:
                vn = str(pair[0])
                if vn not in seen:
                    seen.add(vn)
                    u_list.append(vn)
        union_vids_by_q[did] = u_list

    sorted_indices = sorted(
        range(len(val_rows)),
        key=lambda qi: min(100, max((int(bank.vis_feats[vn].shape[0]) for vn in union_vids_by_q[int(val_rows[qi]["desc_id"])]), default=1)),
    )

    preds_by_regime: dict[str, dict[int, list[tuple[str, float, float, float]]]] = {reg: {} for reg in regimes}
    n_models = float(len(models))
    max_pred_l = models[0].max_pred_l

    for b_st in range(0, len(sorted_indices), query_bs):
        sub_rows = [val_rows[i] for i in sorted_indices[b_st : b_st + query_bs]]
        bs = len(sub_rows)
        cand_vnames = [union_vids_by_q[int(r["desc_id"])] for r in sub_rows]
        m_max = max((len(v) for v in cand_vnames), default=1)
        q_max = min(30, max(1, max(int(bank.query_feats[int(r["desc_id"])].shape[0]) for r in sub_rows)))
        t_max = min(100, max(1, max((int(bank.vis_feats[vn].shape[0]) for vns in cand_vnames for vn in vns), default=1)))

        qf_cpu = torch.zeros((bs, q_max, 768), dtype=in_dtype)
        qm_cpu = torch.zeros((bs, q_max), dtype=torch.bool)
        for bi, r in enumerate(sub_rows):
            qa = bank.query_feats[int(r["desc_id"])]
            nq = min(int(qa.shape[0]), q_max)
            if nq > 0:
                qf_cpu[bi, :nq] = torch.from_numpy(qa[:nq]).to(dtype=in_dtype)
                qm_cpu[bi, :nq] = True
        qf = qf_cpu.to(device, non_blocking=is_cuda)
        qm = qm_cpu.to(device, non_blocking=is_cuda)

        bst_c, bed_c, dst_c, ded_c, fmask_c = [], [], [], [], []
        for m_st in range(0, m_max, cand_chunk):
            m_ed = min(m_max, m_st + cand_chunk)
            cur_m = m_ed - m_st
            vf_cpu = torch.zeros((bs, cur_m, t_max, 4352), dtype=in_dtype)
            vm_cpu = torch.zeros((bs, cur_m, t_max), dtype=torch.bool)
            sf_cpu = torch.zeros((bs, cur_m, t_max, 768), dtype=in_dtype)
            sm_cpu = torch.zeros((bs, cur_m, t_max), dtype=torch.bool)
            for bi in range(bs):
                for lmi in range(cur_m):
                    gmi = m_st + lmi
                    if gmi >= len(cand_vnames[bi]):
                        continue
                    vn = cand_vnames[bi][gmi]
                    va = bank.vis_feats[vn]
                    nv = min(int(va.shape[0]), t_max)
                    if nv > 0:
                        vf_cpu[bi, lmi, :nv] = torch.from_numpy(va[:nv]).to(dtype=in_dtype)
                        vm_cpu[bi, lmi, :nv] = True
                    sa = bank.sub_feats[vn]
                    ns = min(int(sa.shape[0]), nv if nv > 0 else t_max)
                    if ns > 0:
                        sf_cpu[bi, lmi, :ns] = torch.from_numpy(sa[:ns]).to(dtype=in_dtype)
                        sm_cpu[bi, lmi, :ns] = torch.from_numpy(sub_nz_by_vid[vn][:ns])

            lengths_cpu = {"fus": _last_valid_lengths_cpu(vm_cpu | sm_cpu)}
            vf = vf_cpu.to(device, non_blocking=is_cuda)
            vm = vm_cpu.to(device, non_blocking=is_cuda)
            sf = sf_cpu.to(device, non_blocking=is_cuda)
            sm = sm_cpu.to(device, non_blocking=is_cuda)

            acc_bst: torch.Tensor | None = None
            acc_bed: torch.Tensor | None = None
            acc_dst: torch.Tensor | None = None
            acc_ded: torch.Tensor | None = None
            fmask_t: torch.Tensor | None = None
            for mdl in models:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                    out = mdl(qf, qm, vf, vm, sf, sm, lengths_cpu=lengths_cpu, eval_only=True)
                fus = out["fus"]
                b1 = fus["b_st"].float().reshape(bs, cur_m, t_max)
                b2 = fus["b_ed"].float().reshape(bs, cur_m, t_max)
                d1 = fus["delta_st"].float().reshape(bs, cur_m, t_max)
                d2 = fus["delta_ed"].float().reshape(bs, cur_m, t_max)
                acc_bst = b1 if acc_bst is None else (acc_bst + b1)
                acc_bed = b2 if acc_bed is None else (acc_bed + b2)
                acc_dst = d1 if acc_dst is None else (acc_dst + d1)
                acc_ded = d2 if acc_ded is None else (acc_ded + d2)
                fmask_t = out["fus_mask"].reshape(bs, cur_m, t_max)
                del out, fus

            assert acc_bst is not None and acc_bed is not None and acc_dst is not None and acc_ded is not None and fmask_t is not None
            bst_c.append(acc_bst / n_models)
            bed_c.append(acc_bed / n_models)
            dst_c.append(acc_dst / n_models)
            ded_c.append(acc_ded / n_models)
            fmask_c.append(fmask_t)
            del vf, vm, sf, sm

        b_st_all = torch.cat(bst_c, dim=1)
        b_ed_all = torch.cat(bed_c, dim=1)
        dst_all = torch.cat(dst_c, dim=1)
        ded_all = torch.cat(ded_c, dim=1)
        fmask_all = torch.cat(fmask_c, dim=1)

        for bi, r in enumerate(sub_rows):
            did = int(r["desc_id"])
            did_s = str(did)
            vid_to_pos = {vn: idx for idx, vn in enumerate(cand_vnames[bi])}
            for reg_name, reg_map in regimes.items():
                top_pairs = reg_map[did_s][: int(top_k_vr)]
                vns = [str(p[0]) for p in top_pairs]
                vr_scs = np.asarray([float(p[1]) for p in top_pairs], dtype=np.float32)
                pos_idx = torch.tensor([vid_to_pos[vn] for vn in vns], dtype=torch.long, device=b_st_all.device)
                cands = decode_vcmr_v4_spans(
                    b_st=b_st_all[bi, pos_idx],
                    b_ed=b_ed_all[bi, pos_idx],
                    delta_st=dst_all[bi, pos_idx],
                    delta_ed=ded_all[bi, pos_idx],
                    valid_mask=fmask_all[bi, pos_idx],
                    vr_scores=vr_scs,
                    vid_names=vns,
                    vid_durs=[val_vid2dur[vn] for vn in vns],
                    alpha_vr=alpha_vr,
                    tau_vr=tau_vr,
                    max_pred_l=max_pred_l,
                    per_video_top_m=40,
                    normalize_vr_scores=True,
                )
                preds_by_regime[reg_name][did] = zero_starvation_per_video_nms(
                    cands, iou_thr=0.7, per_video_top_m=40, per_video_max_keep=15, max_after_nms=100
                )

    results: dict[str, Any] = {}
    for reg_name, reg_map in regimes.items():
        vr_m = compute_vr_recall_from_shortlist(val_rows, reg_map)
        if demul_preds_by_did is not None:
            ev_m = evaluate_and_bootstrap_vs_demul(
                val_rows, preds_by_regime[reg_name], demul_preds_by_did, n_resamples=10000, seed=20261215
            )
        else:
            vcmr_only = evaluate_tvr_vcmr(val_rows, preds_by_regime[reg_name], use_upstream_if_available=True)
            ev_m = {"vcmr": {k: vcmr_only[k] for k in ("used_upstream", "total_queries", "metrics", "metrics_by_type")}}
        results[reg_name] = {"vr": vr_m, **ev_m}
    return {"regimes": results, "preds_by_regime": preds_by_regime}


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked Single-Shot TVR Val Evaluator (VCMR v4).")
    parser.add_argument("--ckpts", type=Path, nargs="+", required=True, help="1 or 2 VCMR v4 checkpoints to average.")
    parser.add_argument("--val-jsonl", type=Path, default=DEFAULT_VAL_JSONL)
    parser.add_argument("--v2d-json", type=Path, default=DEFAULT_V2D_JSON)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_TVR_FEATURE_ROOT)
    parser.add_argument("--own-vr-top100", type=Path, default=None)
    parser.add_argument("--own-vr-source", default="hybrid_bm25")
    parser.add_argument("--hero-lmdb", type=Path, default=DEFAULT_HERO_LMDB)
    parser.add_argument("--demul-preds", type=Path, default=DEFAULT_DEMUL_PREDS)
    parser.add_argument("--vr-regime", choices=["own_vr", "hero", "fusion", "all"], default="all")
    parser.add_argument("--postproc-json", type=Path, default=DEFAULT_SWEEP_ZNORM)
    parser.add_argument("--top-k-vr", type=int, default=None)
    parser.add_argument("--alpha-vr", type=float, default=None)
    parser.add_argument("--tau-vr", type=float, default=None)
    parser.add_argument("--fusion-hero-weight", type=float, default=0.65)
    parser.add_argument("--fusion-own-weight", type=float, default=0.35)
    parser.add_argument("--eval-svmr", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--allow-locked-val", action="store_true")
    parser.add_argument("--lock-sha256", default=None)
    parser.add_argument("--lock-file", type=Path, default=DEFAULT_LOCK_PATH)
    parser.add_argument("--runtime-profile", choices=["eco", "balanced", "performance"], default="eco")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    registry = load_trusted_split_registry()
    contract = validate_tvr_run_contract(
        mode="eval_final_val",
        eval_jsonl=args.val_jsonl,
        vr_top100_path=args.own_vr_top100,
        allow_locked_val=args.allow_locked_val,
        lock_sha256=args.lock_sha256,
        lock_file=args.lock_file,
        registry=registry,
    )
    lock_sha = contract.lock_sha256
    assert lock_sha is not None
    if len(args.ckpts) not in (1, 2):
        raise ValueError("--ckpts accepts 1 or 2 checkpoints.")
    ckpts_sha256 = [sha256_file(p) for p in args.ckpts]

    if args.top_k_vr is not None and args.alpha_vr is not None and args.tau_vr is not None:
        top_k_vr, alpha_vr, tau_vr = int(args.top_k_vr), float(args.alpha_vr), float(args.tau_vr)
    else:
        sw = json.loads(args.postproc_json.read_text(encoding="utf-8"))
        best = sw["best_by_07_r1"]
        top_k_vr = int(args.top_k_vr or best["K"])
        alpha_vr = float(args.alpha_vr or best["alpha_vr"])
        tau_vr = float(args.tau_vr or best["tau_vr"])

    config_payload = {
        "vr_regime": args.vr_regime,
        "own_vr_source": args.own_vr_source,
        "top_k_vr": top_k_vr,
        "alpha_vr": alpha_vr,
        "tau_vr": tau_vr,
        "fusion_hero_weight": args.fusion_hero_weight,
        "fusion_own_weight": args.fusion_own_weight,
        "eval_svmr": bool(args.eval_svmr),
        "runtime_profile": args.runtime_profile,
        "ckpts_sha256": ckpts_sha256,
    }
    config_digest = hashlib.sha256(
        json.dumps(config_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    guard = FinalEvalOnceGuard(
        state_dir=None,
        protocol_id="track2_vcmr",
        dataset_id="tvr",
        split_id="val_release",
        mode_id="v4_final",
    )
    guard.acquire(
        out_dir=args.out_dir,
        lock_sha256=lock_sha,
        config_digest=config_digest,
        ckpts_sha256=ckpts_sha256,
    )

    models = None
    bank = None
    is_cuda = False
    try:
        profile = resolve_runtime_profile(args.runtime_profile)
        prof_receipt = apply_runtime_profile(profile)
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        is_cuda = device.type == "cuda"

        val_rows = [json.loads(l) for l in args.val_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        raw_v2d = json.loads(args.v2d_json.read_text(encoding="utf-8"))
        v2d_val = raw_v2d["val"] if "val" in raw_v2d else raw_v2d
        val_dids = [int(r["desc_id"]) for r in val_rows]
        val_vids = sorted({str(r["vid_name"]) for r in val_rows} | set(v2d_val.keys()))

        regimes: dict[str, dict[str, list[list[Any]]]] = {}
        hero_map: dict[str, list[list[Any]]] | None = None
        own_map: dict[str, list[list[Any]]] | None = None
        if args.vr_regime in ("hero", "fusion", "all"):
            hero_map = load_hero_val_top100_lmdb(args.hero_lmdb, v2d_val, expected_desc_ids=val_dids)
            if args.vr_regime in ("hero", "all"):
                regimes["hero"] = hero_map
        if args.vr_regime in ("own_vr", "fusion", "all"):
            if args.own_vr_top100 is None:
                raise ValueError("--own-vr-top100 is required when --vr-regime includes own_vr or fusion.")
            own_map = load_json_vr_top100(args.own_vr_top100, args.own_vr_source, expected_desc_ids=val_dids)
            if args.vr_regime in ("own_vr", "all"):
                regimes["own_vr"] = own_map
        if args.vr_regime in ("fusion", "all"):
            assert hero_map is not None and own_map is not None
            regimes["fusion"] = build_calibrated_vr_fusion(
                hero_map, own_map, w_hero=args.fusion_hero_weight, w_own=args.fusion_own_weight, top_k=100
            )

        demul_preds = None
        if args.demul_preds is not None and args.demul_preds.is_file():
            demul_preds = load_demul_predictions_by_desc_id(json.loads(args.demul_preds.read_text(encoding="utf-8")))

        t0 = perf_counter()
        bank = TVRFeatureBank(feature_root=args.feature_root, video_names=val_vids, desc_ids=val_dids)
        if is_cuda:
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats()

        models = [_build_model_from_ckpt(p, device) for p in args.ckpts]
        out = run_ensemble_inference_and_eval(
            models=models,
            val_rows=val_rows,
            v2d_val=v2d_val,
            regimes=regimes,
            bank=bank,
            device=device,
            top_k_vr=top_k_vr,
            alpha_vr=alpha_vr,
            tau_vr=tau_vr,
            demul_preds_by_did=demul_preds,
        )
        svmr_res = (
            evaluate_svmr_dev_v4(models[0], val_rows, v2d_val, bank, device)
            if (args.eval_svmr and len(models) == 1)
            else None
        )
        peak_vram = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0

        args.out_dir.mkdir(parents=True, exist_ok=True)
        val_vid2idx = {
            vn: int(info[1] if isinstance(info, (list, tuple)) else info["idx"])
            for vn, info in v2d_val.items()
        }
        output_hashes: dict[str, str] = {}
        for reg_name, preds_map in out["preds_by_regime"].items():
            payload = serialize_tvr_predictions(val_rows, preds_map, val_vid2idx, max_pred_per_query=100)
            out_path = args.out_dir / f"preds_top100_{reg_name}.json"
            atomic_write_text(json.dumps(payload) + "\n", out_path)
            output_hashes[out_path.name] = sha256_file(out_path)

        summary_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "lock_sha256": lock_sha,
            "ckpts": [str(p) for p in args.ckpts],
            "ckpts_sha256": ckpts_sha256,
            "postproc": {"K": top_k_vr, "alpha_vr": alpha_vr, "tau_vr": tau_vr, "normalize_vr_scores": True},
            "fusion_weights": {"hero": args.fusion_hero_weight, "own": args.fusion_own_weight},
            "runtime_profile": prof_receipt,
            "elapsed_sec": round(perf_counter() - t0, 2),
            "peak_vram_reserved_mib": peak_vram,
            "regimes": out["regimes"],
            "svmr_ckpt0": svmr_res,
        }
        metrics_path = args.out_dir / "tvr_val_final_metrics.json"
        atomic_write_text(json.dumps(summary_payload, indent=2) + "\n", metrics_path)
        output_hashes[metrics_path.name] = sha256_file(metrics_path)
        guard.mark_completed(output_hashes)
        print(json.dumps({k: v["vcmr"]["metrics"] for k, v in out["regimes"].items()}, indent=2), flush=True)
    except BaseException as exc:
        guard.mark_failed(exc)
        raise
    finally:
        del models, bank
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
