"""Train VLM-free listwise rerankers (LightGBMLambdaRank + CrossVideoSetReranker) strictly on train_clean.

Zero Leakage:
- Uses ONLY `train_clean` manifest & features (`2,400` videos) + `query_bank_train_clean.npz`.
- Verifies `0` source_group_id overlap with `tune`, `valid_confirm`, `test`, `fresh_test`.
- Uses internal 80/20 `source_group_id`-disjoint split for early stopping.
- Applies False-Negative Masking for near-duplicate training captions.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.storage.feature_store import load_split_feature_store as _load_split_feature_store
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder
from videntra.ranking.fast_reranker import (
    CrossVideoSetReranker,
    LISTWISE_FEATURE_NAMES,
    LightGBMLambdaRankReranker,
    ListwiseFeatureExtractor,
    apply_csls_and_dis_scores,
    compute_gallery_hubness_radii,
    compute_local_k_reciprocal_scores,
    compute_monotonic_temporal_dp_score,
    compute_paragraph_and_xpool_scores,
    compute_sinkhorn_partial_ot_score,
)
from videntra.ranking.fast_reranker_features import (
    BACKBONES,
    build_packed_gallery,
    extract_pool_candidate_features,
    verify_zero_overlap,
)
from videntra.ranking.vedje_reranker import l2_normalize_np


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VLM-free listwise rerankers strictly on train_clean")
    parser.add_argument("--work-root", type=Path, default=Path("work/activitynet_videocomp_20261124"))
    parser.add_argument("--grounder-dir", type=Path, default=Path("work/activitynet_videocomp_20261124/vpg_sota_v4/rl"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/activitynet_videocomp_20261124/fast_rerankers"))
    parser.add_argument("--top-k-pool", type=int, default=24)
    parser.add_argument("--max-queries", type=int, default=2400)
    parser.add_argument("--fn-cos-thresh", type=float, default=0.88)
    parser.add_argument("--backbones", type=str, default="pe_bigg,pe_l,sig400")
    parser.add_argument("--out-model-name", type=str, default="lgbm_lambdarank.txt")
    parser.add_argument("--pools-name", type=str, default="train_clean_pools.npz")
    parser.add_argument("--skip-set-reranker", action="store_true", default=False)
    parser.add_argument("--rebuild-pools", action="store_true", default=False)
    args = parser.parse_args()

    active_bbs = tuple(b.strip() for b in str(args.backbones).split(",") if b.strip())
    if not active_bbs or any(b not in BACKBONES for b in active_bbs):
        raise ValueError(f"Invalid --backbones: {args.backbones}")

    verify_zero_overlap(args.work_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pools_npz = args.out_dir / str(args.pools_name)

    if pools_npz.is_file() and not args.rebuild_pools:
        print(f"[TrainFastReranker] Reusing cached train_clean pools: {pools_npz}", flush=True)
        d_p = np.load(str(pools_npz), allow_pickle=True)
        features_list = list(d_p["features_list"])
        labels_list = list(d_p["labels_list"])
        source_groups = [str(x) for x in d_p["source_groups"].tolist()]
    else:
        print(f"[TrainFastReranker] Loading train_clean store + query bank (backbones={active_bbs})...", flush=True)
        store = _load_split_feature_store(args.work_root, "train_clean")
        print("[TrainFastReranker] Store loaded, building packed gallery + hubness radii...", flush=True)
        qb_npz = np.load(str(args.work_root / "query_bank_train_clean.npz"), allow_pickle=False)
        qb = {k: qb_npz[k] for k in qb_npz.files}
        packed = build_packed_gallery(store, qb, backbones=active_bbs, k_hub=20, dis_tau=0.05)
        print(f"[TrainFastReranker] Packed gallery ready: {len(packed['vids'])} videos.", flush=True)

        manifest = json.loads((args.work_root / "splits" / "train_clean_manifest.json").read_text(encoding="utf-8"))
        records = list(manifest["activitynet"]["records"])[: int(args.max_queries)]
        tmap = store["text_str_to_idx"]
        tvecs = store["text_vecs"]
        vids_gallery = packed["vids"]
        vid_to_idx = packed["vid_to_idx"]
        reduce_starts = packed["reduce_starts"]

        # Map each video_id to its normalized full-query text embedding for false-negative masking
        vid_q_vecs: dict[str, np.ndarray] = {}
        for r in records:
            qt = str(r["query_text"]).strip()
            if qt in tmap:
                ti = int(tmap[qt])
                qv = l2_normalize_np(
                    np.concatenate([l2_normalize_np(tvecs[b][ti]) for b in active_bbs], axis=0)
                )
                vid_q_vecs[str(r["video_id"])] = qv

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        grounder = JointVPGTransformerGrounder.from_dirs(
            [args.grounder_dir], device=device, apply_order_projection=True
        )
        # Keep FP16 gallery tensors on CUDA for fast Stage-1 shortlist (~2ms vs 500ms CPU)
        frames_gpu: dict[str, torch.Tensor] | None = None
        reduce_starts_gpu: torch.Tensor | None = None
        if device.type == "cuda":
            frames_gpu = {
                b: torch.from_numpy(packed["frames"][b]).to(device=device, dtype=torch.float16)
                for b in active_bbs
            }
            reduce_starts_gpu = torch.from_numpy(reduce_starts).to(device=device)

        features_list = []
        labels_list = []
        source_groups = []
        fn_masked_total = 0
        t0 = time.perf_counter()

        for qi, rec in enumerate(records, start=1):
            gt_vid = str(rec["video_id"])
            sg = str(rec.get("source_group_id") or gt_vid)
            evs = list(rec["events"])
            cids = [str(ev["clause_id"]) for ev in evs]
            etxts = [str(ev["text"]).strip() for ev in evs]
            rels = ["start" if i == 0 else str(ev.get("relation_to_prev", "before")) for i, ev in enumerate(evs)]
            if any(t not in tmap for t in etxts) or gt_vid not in vid_to_idx:
                continue

            t_idxs = [int(tmap[t]) for t in etxts]
            cl_embs = {b: l2_normalize_np(tvecs[b][t_idxs]) for b in active_bbs}

            # Vectorized Stage-1 similarity over all train_clean frames
            n_rows = int(packed["frames"][active_bbs[0]].shape[0])
            if frames_gpu is not None and reduce_starts_gpu is not None:
                s_sum_t = torch.zeros((n_rows, len(etxts)), device=device, dtype=torch.float16)
                for b in active_bbs:
                    qb_t = torch.from_numpy(cl_embs[b]).to(device=device, dtype=torch.float16)
                    s_sum_t += frames_gpu[b] @ qb_t.T
                s_mean_np = (s_sum_t.float() / float(len(active_bbs))).cpu().numpy()
                vid_cl_max = np.maximum.reduceat(s_mean_np, reduce_starts, axis=0)
            else:
                s_sum = np.zeros((n_rows, len(etxts)), dtype=np.float32)
                for b in active_bbs:
                    s_sum += packed["frames"][b] @ cl_embs[b].T
                s_mean = s_sum / float(len(active_bbs))
                vid_cl_max = np.maximum.reduceat(s_mean, reduce_starts, axis=0)
            s1_scores = 0.70 * vid_cl_max.mean(axis=1) + 0.30 * vid_cl_max.min(axis=1)

            top_idx = np.argsort(-s1_scores, kind="mergesort")[: int(args.top_k_pool)]
            cand_vids = [vids_gallery[int(i)] for i in top_idx]
            cand_scores = [float(s1_scores[int(i)]) for i in top_idx]
            if gt_vid not in cand_vids:
                cand_vids[-1] = gt_vid
                cand_scores[-1] = float(s1_scores[vid_to_idx[gt_vid]])

            # False-negative masking: drop high-similarity non-GT captions from negative set
            qt = str(rec["query_text"]).strip()
            q_full = vid_q_vecs.get(gt_vid)
            filtered_vids: list[str] = []
            filtered_scores: list[float] = []
            for v, sc in zip(cand_vids, cand_scores):
                if v != gt_vid and q_full is not None and v in vid_q_vecs:
                    if float(np.dot(q_full, vid_q_vecs[v])) >= float(args.fn_cos_thresh):
                        fn_masked_total += 1
                        continue
                filtered_vids.append(v)
                filtered_scores.append(sc)

            if len(filtered_vids) < 2:
                continue
            x_pool = extract_pool_candidate_features(
                cand_vids=filtered_vids,
                base_scores=filtered_scores,
                clause_embs=cl_embs,
                rels=rels,
                packed=packed,
                store=store,
                grounder=grounder,
                cids=cids,
                etxts=etxts,
            )
            y_pool = np.array([1.0 if v == gt_vid else 0.0 for v in filtered_vids], dtype=np.float32)
            features_list.append(x_pool)
            labels_list.append(y_pool)
            source_groups.append(sg)

            if qi % 100 == 0 or qi == 10 or qi == len(records):
                print(
                    f"  [pools {qi}/{len(records)}] kept={len(features_list)} fn_masked={fn_masked_total} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        del grounder, frames_gpu, reduce_starts_gpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        np.savez_compressed(
            pools_npz,
            features_list=np.array(features_list, dtype=object),
            labels_list=np.array(labels_list, dtype=object),
            source_groups=np.asarray(source_groups),
        )
        print(f"[TrainFastReranker] Saved pools: {pools_npz} (n={len(features_list)})", flush=True)

    # Train LightGBM LambdaRank (CPU)
    lgbm = LightGBMLambdaRankReranker()
    lgbm_info = lgbm.fit(features_list, labels_list, source_groups=source_groups, val_fraction=0.20, seed=42)
    lgbm_path = args.out_dir / str(args.out_model_name)
    lgbm.save(lgbm_path)
    print(f"[TrainFastReranker] LightGBM saved to {lgbm_path}: {lgbm_info}", flush=True)

    if args.skip_set_reranker:
        receipt_1bb = {
            "train_split": "train_clean",
            "backbones": list(active_bbs),
            "num_pools": len(features_list),
            "feature_names": list(LISTWISE_FEATURE_NAMES),
            "lgbm_info": lgbm_info,
            "lgbm_sha256": hashlib.sha256(lgbm_path.read_bytes()).hexdigest(),
            "zero_overlap_verified": True,
        }
        r_name = f"train_receipt_{'_'.join(active_bbs)}.json"
        (args.out_dir / r_name).write_text(json.dumps(receipt_1bb, indent=2), encoding="utf-8")
        return

    # Train Cross-Video Set Transformer (GPU/CPU)
    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    set_reranker = CrossVideoSetReranker(in_dim=len(LISTWISE_FEATURE_NAMES), d_model=64, n_heads=4, n_layers=2)
    set_info = set_reranker.fit_pools(
        features_list,
        labels_list,
        source_groups=source_groups,
        val_fraction=0.20,
        epochs=35,
        lr=2e-3,
        seed=42,
        device=dev_str,
    )
    set_path = args.out_dir / "cross_video_set_reranker.pt"
    set_reranker.save(set_path)
    print(f"[TrainFastReranker] SetTransformer saved to {set_path}: {set_info}", flush=True)

    receipt = {
        "train_split": "train_clean",
        "num_pools": len(features_list),
        "feature_names": list(LISTWISE_FEATURE_NAMES),
        "lgbm_info": lgbm_info,
        "lgbm_sha256": hashlib.sha256(lgbm_path.read_bytes()).hexdigest(),
        "set_info": set_info,
        "set_sha256": hashlib.sha256(set_path.read_bytes()).hexdigest(),
        "zero_overlap_verified": True,
    }
    (args.out_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
