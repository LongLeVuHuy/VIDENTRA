"""CPU-only R2-H2 runner: Official TVR Subtitle BM25 + RRF fusion + Zero-Starvation VCMR postprocess.

Strictly evaluates on `tvr_dev` (`10,920` queries, `2,184` videos) unless `--allow-locked-val`
is explicitly passed with a verified 64-char `--lock-sha256` digest. Never uses CUDA/GPU.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from videntra.benchmarks.tvr.bm25_subtitle import (  # noqa: E402
    SubtitleBM25Index,
    fuse_vr_score_maps,
    rrf_fuse_vr_and_bm25,
)
from videntra.benchmarks.tvr.postprocess_vcmr import (  # noqa: E402
    rerank_from_raw_cache,
    validate_vr_shortlist_path,
)
from videntra.evaluation.tvr_vcmr_evaluator import (  # noqa: E402
    evaluate_tvr_vcmr,
    paired_bootstrap_tvr_vcmr,
    serialize_tvr_predictions,
)
from videntra.runtime.checkpointing import atomic_write_text  # noqa: E402


DEFAULT_DEV_JSONL = REPO_ROOT / "work/external_benchmarks/tvr_dev/tvr_dev.jsonl"
DEFAULT_DEV_V2D = REPO_ROOT / "work/external_benchmarks/tvr_dev/tvr_dev_video2dur_idx.json"
DEFAULT_SUB_JSONL = REPO_ROOT / "data/datasets/tvr/annotations/tvqa_preprocessed_subtitles.jsonl"
DEFAULT_VR_FUSED = REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v2/tvr_dev_vr_fused_top100.json"
DEFAULT_VR_V3 = REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_v3_top100.json"
DEFAULT_RRF_OUT = REPO_ROOT / "work/external_benchmarks/tvr_videntra/tvr_dev_vr_v2_bm25_rrf_top100.json"
DEFAULT_ENS_OUT = REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_ens_bm25_top100.json"


def compute_vr_metrics_from_top_map(
    top_map: Mapping[str, Sequence[Sequence[Any]]],
    rows: Sequence[Mapping[str, Any]],
    cutoffs: Sequence[int] = (1, 5, 10, 30, 50, 100),
) -> dict[str, Any]:
    """Compute VR R@K overall and v/t/vt breakdown from `{desc_id: [[vid, score], ...]}`."""
    ranks = np.empty((len(rows),), dtype=np.int64)
    qtypes = np.empty((len(rows),), dtype=object)
    for idx, r in enumerate(rows):
        did = str(r["desc_id"])
        gt_vid = str(r["vid_name"])
        qtypes[idx] = str(r.get("type", "v"))
        preds = top_map.get(did, ())
        rank = 10**9
        for pos, item in enumerate(preds, start=1):
            if str(item[0]) == gt_vid:
                rank = pos
                break
        ranks[idx] = rank

    overall = {f"VR_R@{k}": round(100.0 * float(np.mean(ranks <= k)), 2) for k in cutoffs}
    by_type: dict[str, dict[str, float]] = {}
    for qt in ("v", "t", "vt"):
        mask = qtypes == qt
        if np.any(mask):
            by_type[qt] = {f"VR_R@{k}": round(100.0 * float(np.mean(ranks[mask] <= k)), 2) for k in cutoffs}
    return {"overall": overall, "by_type": by_type}


def compute_vr_metrics_from_matrix(
    sim_matrix: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    gallery_vids: Sequence[str],
    cutoffs: Sequence[int] = (1, 5, 10, 30, 50, 100),
) -> dict[str, Any]:
    vid_to_col = {v: i for i, v in enumerate(gallery_vids)}
    gt_cols = np.array([vid_to_col[str(r["vid_name"])] for r in rows], dtype=np.int64)
    qtypes = np.array([str(r.get("type", "v")) for r in rows], dtype=object)
    gt_scores = sim_matrix[np.arange(len(rows)), gt_cols][:, None]
    ranks = (sim_matrix > gt_scores).sum(axis=1) + 1

    overall = {f"VR_R@{k}": round(100.0 * float(np.mean(ranks <= k)), 2) for k in cutoffs}
    by_type: dict[str, dict[str, float]] = {}
    for qt in ("v", "t", "vt"):
        mask = qtypes == qt
        if np.any(mask):
            by_type[qt] = {f"VR_R@{k}": round(100.0 * float(np.mean(ranks[mask] <= k)), 2) for k in cutoffs}
    return {"overall": overall, "by_type": by_type}


def run_bm25_and_rrf(
    *,
    eval_jsonl: Path,
    subtitle_jsonl: Path,
    vr_top100_path: Path,
    vr_source: str,
    out_rrf_path: Path,
    w_bm25: float = 0.8,
    k_rrf: int = 20,
    w_speaker: float = 0.4,
    allow_locked_val: bool = False,
    lock_sha256: str | None = None,
) -> dict[str, Any]:
    validate_vr_shortlist_path(eval_jsonl, allow_locked_val=allow_locked_val, lock_sha256=lock_sha256)
    validate_vr_shortlist_path(vr_top100_path, allow_locked_val=allow_locked_val, lock_sha256=lock_sha256)

    t0 = perf_counter()
    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    gallery_vids = sorted({str(r["vid_name"]) for r in rows})
    queries = [str(r["desc"]) for r in rows]
    desc_ids = [int(r["desc_id"]) for r in rows]

    bm25_index = SubtitleBM25Index.from_jsonl(subtitle_jsonl, gallery_vids, w_speaker=w_speaker)
    sim_bm25, bm25_top200 = bm25_index.export_top_k(queries, desc_ids, top_k=200)
    bm25_top100 = {k: v[:100] for k, v in bm25_top200.items()}
    bm25_sec = round(perf_counter() - t0, 2)

    vr_raw_obj = json.loads(vr_top100_path.read_text(encoding="utf-8"))
    vr_top100 = vr_raw_obj[vr_source] if vr_source in vr_raw_obj else vr_raw_obj

    rrf_top100 = rrf_fuse_vr_and_bm25(
        vr_top100,
        bm25_top200,
        k_rrf=int(k_rrf),
        w_neural=1.0,
        w_bm25=float(w_bm25),
        top_k=100,
    )

    m_bm25 = compute_vr_metrics_from_matrix(sim_bm25, rows, gallery_vids)
    m_neural = compute_vr_metrics_from_top_map(vr_top100, rows)
    m_rrf = compute_vr_metrics_from_top_map(rrf_top100, rows)

    payload = {
        "dual_softmax": rrf_top100,
        "bm25_only": bm25_top100,
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "eval_jsonl": str(eval_jsonl),
            "subtitle_jsonl": str(subtitle_jsonl),
            "vr_top100_path": str(vr_top100_path),
            "vr_source": vr_source,
            "n_queries": len(rows),
            "n_videos": len(gallery_vids),
            "k_rrf": int(k_rrf),
            "w_bm25": float(w_bm25),
            "w_speaker": float(w_speaker),
            "bm25_elapsed_sec": bm25_sec,
        },
        "metrics": {
            "bm25_only": m_bm25,
            "neural_input": m_neural,
            "rrf_fused": m_rrf,
        },
    }
    atomic_write_text(json.dumps(payload) + "\n", out_rrf_path)
    return {
        "out_rrf_path": str(out_rrf_path),
        "bm25_elapsed_sec": bm25_sec,
        "n_queries": len(rows),
        "n_videos": len(gallery_vids),
        "bm25_only": m_bm25,
        "neural_input": m_neural,
        "rrf_fused": m_rrf,
    }


def run_offline_raw_cache_rerank_and_eval(
    raw_cache: Mapping[int | str, Sequence[Sequence[Any]]],
    rows: Sequence[Mapping[str, Any]],
    idx2vid: Mapping[int, str],
    *,
    k_cand: int = 50,
    alpha_vr: float = 1.0,
    gamma_vm: float = 0.35,
    beta_iou: float = 0.5,
    tau_vr: float = 1.0,
    tau_vm: float = 1.0,
    lam_rrf: float = 0.0,
) -> tuple[dict[str, Any], dict[int | str, list[tuple[str, float, float, float]]]]:
    """Run GT-free runtime reranking first, then evaluate predictions offline."""
    preds_by_did = rerank_from_raw_cache(
        raw_cache,
        [int(r["desc_id"]) for r in rows],
        idx2vid,
        k_cand=k_cand,
        alpha_vr=alpha_vr,
        gamma_vm=gamma_vm,
        beta_iou=beta_iou,
        tau_vr=tau_vr,
        tau_vm=tau_vm,
        lam_rrf=lam_rrf,
    )
    eval_res = evaluate_tvr_vcmr(rows, preds_by_did, use_upstream_if_available=True)
    return eval_res, preds_by_did


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only R2-H2 BM25 + RRF + Zero-Starvation VCMR Postprocess.")
    parser.add_argument("--eval-jsonl", type=Path, default=DEFAULT_DEV_JSONL)
    parser.add_argument("--v2d-json", type=Path, default=DEFAULT_DEV_V2D)
    parser.add_argument("--subtitle-jsonl", type=Path, default=DEFAULT_SUB_JSONL)
    parser.add_argument("--vr-top100-path", type=Path, default=DEFAULT_VR_FUSED)
    parser.add_argument("--vr-source", default="dual_softmax")
    parser.add_argument("--out-rrf-path", type=Path, default=DEFAULT_RRF_OUT)
    parser.add_argument("--w-bm25", type=float, default=0.8)
    parser.add_argument("--k-rrf", type=int, default=20)
    parser.add_argument("--w-speaker", type=float, default=0.4)
    parser.add_argument("--raw-cache", type=Path, default=None, help="Optional saved Stage-2 raw_cache JSON for CPU R2-H2 postprocess.")
    parser.add_argument("--out-vcmr-dir", type=Path, default=None, help="Optional output dir for R2-H2 VCMR metrics & preds.")
    parser.add_argument("--baseline-preds", type=Path, default=None, help="Optional baseline VCMR preds JSON for paired bootstrap.")
    parser.add_argument("--k-cand", type=int, default=50)
    parser.add_argument("--alpha-vr", type=float, default=1.0)
    parser.add_argument("--gamma-vm", type=float, default=0.35)
    parser.add_argument("--beta-iou", type=float, default=0.5)
    parser.add_argument("--tau-vr", type=float, default=1.0)
    parser.add_argument("--tau-vm", type=float, default=1.0)
    parser.add_argument("--lam-rrf", type=float, default=0.0)
    parser.add_argument("--allow-locked-val", action="store_true")
    parser.add_argument("--lock-sha256", default=None)
    parser.add_argument("--ensemble-vr", action="store_true", help="Export ScoreFuse(vr_v2 + vr_v3_hybrid_bm25 + BM25) under key 'ens_bm25'.")
    parser.add_argument("--ens-v3-path", type=Path, default=DEFAULT_VR_V3)
    parser.add_argument("--ens-v3-source", default="hybrid_bm25")
    parser.add_argument("--ens-weights", default="0.7,1.0,0.25", help="Comma-separated weights for (vr_v2, vr_v3, bm25).")
    parser.add_argument("--out-ens-path", type=Path, default=DEFAULT_ENS_OUT)
    args = parser.parse_args()

    if args.ensemble_vr:
        validate_vr_shortlist_path(args.eval_jsonl, allow_locked_val=args.allow_locked_val, lock_sha256=args.lock_sha256)
        validate_vr_shortlist_path(args.vr_top100_path, allow_locked_val=args.allow_locked_val, lock_sha256=args.lock_sha256)
        validate_vr_shortlist_path(args.ens_v3_path, allow_locked_val=args.allow_locked_val, lock_sha256=args.lock_sha256)

        rows = [json.loads(line) for line in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        gallery_vids = sorted({str(r["vid_name"]) for r in rows})
        bm25_index = SubtitleBM25Index.from_jsonl(args.subtitle_jsonl, gallery_vids, w_speaker=args.w_speaker)
        _, bm25_top100 = bm25_index.export_top_k([str(r["desc"]) for r in rows], [int(r["desc_id"]) for r in rows], top_k=100)

        v2_obj = json.loads(args.vr_top100_path.read_text(encoding="utf-8"))
        v2_map = v2_obj[args.vr_source] if args.vr_source in v2_obj else v2_obj
        v3_obj = json.loads(args.ens_v3_path.read_text(encoding="utf-8"))
        v3_map = v3_obj[args.ens_v3_source] if args.ens_v3_source in v3_obj else v3_obj
        weights = [float(x.strip()) for x in args.ens_weights.split(",")]
        if len(weights) != 3:
            raise ValueError("--ens-weights must have 3 comma-separated floats: w_v2,w_v3,w_bm25")

        ens_top100 = fuse_vr_score_maps(
            [v2_map, v3_map, bm25_top100],
            weights,
            z_normalize=True,
            filter_positive_mask=[False, False, True],
            missing_floor_offset=0.5,
            top_k=100,
        )
        m_ens = compute_vr_metrics_from_top_map(ens_top100, rows)
        ens_payload = {
            "ens_bm25": ens_top100,
            "metadata": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "eval_jsonl": str(args.eval_jsonl),
                "vr_v2_path": str(args.vr_top100_path),
                "vr_v3_path": str(args.ens_v3_path),
                "weights": weights,
                "n_queries": len(rows),
                "n_videos": len(gallery_vids),
            },
            "metrics": m_ens,
        }
        atomic_write_text(json.dumps(ens_payload) + "\n", args.out_ens_path)
        print(json.dumps({"out_ens_path": str(args.out_ens_path), "n_queries": len(ens_top100), "metrics": m_ens}, indent=2))
        return

    res_vr = run_bm25_and_rrf(
        eval_jsonl=args.eval_jsonl,
        subtitle_jsonl=args.subtitle_jsonl,
        vr_top100_path=args.vr_top100_path,
        vr_source=args.vr_source,
        out_rrf_path=args.out_rrf_path,
        w_bm25=args.w_bm25,
        k_rrf=args.k_rrf,
        w_speaker=args.w_speaker,
        allow_locked_val=args.allow_locked_val,
        lock_sha256=args.lock_sha256,
    )

    summary: dict[str, Any] = {"vr_stage": res_vr}

    if args.raw_cache is not None:
        rows = [json.loads(line) for line in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        raw_v2d = json.loads(args.v2d_json.read_text(encoding="utf-8"))
        vmap = raw_v2d["val"] if ("val" in raw_v2d and isinstance(raw_v2d["val"], Mapping)) else raw_v2d
        idx2vid = {
            int(info[1] if isinstance(info, (list, tuple)) else info["idx"]): str(vn)
            for vn, info in vmap.items()
        }
        vid2idx = {vn: idx for idx, vn in idx2vid.items()}
        raw_cache = json.loads(args.raw_cache.read_text(encoding="utf-8"))

        eval_res, preds_by_did = run_offline_raw_cache_rerank_and_eval(
            raw_cache,
            rows,
            idx2vid,
            k_cand=args.k_cand,
            alpha_vr=args.alpha_vr,
            gamma_vm=args.gamma_vm,
            beta_iou=args.beta_iou,
            tau_vr=args.tau_vr,
            tau_vm=args.tau_vm,
            lam_rrf=args.lam_rrf,
        )
        vcmr_summary: dict[str, Any] = {
            "metrics": eval_res["metrics"],
            "metrics_by_type": eval_res["metrics_by_type"],
        }
        if args.baseline_preds is not None and args.baseline_preds.exists():
            base_obj = json.loads(args.baseline_preds.read_text(encoding="utf-8"))
            base_list = base_obj["VCMR"] if "VCMR" in base_obj else base_obj
            base_by_did = {
                int(x["desc_id"]): [
                    (idx2vid[int(p[0])] if isinstance(p[0], int) else str(p[0]), float(p[1]), float(p[2]), float(p[3]))
                    for p in x["predictions"]
                ]
                for x in base_list
            }
            base_eval = evaluate_tvr_vcmr(rows, base_by_did, use_upstream_if_available=True)
            vcmr_summary["bootstrap_0.7_r1"] = paired_bootstrap_tvr_vcmr(
                eval_res["per_query_hits"]["0.7-r1"],
                base_eval["per_query_hits"]["0.7-r1"],
                eval_res["query_vid_names"],
            )
            vcmr_summary["bootstrap_0.7_r100"] = paired_bootstrap_tvr_vcmr(
                eval_res["per_query_hits"]["0.7-r100"],
                base_eval["per_query_hits"]["0.7-r100"],
                eval_res["query_vid_names"],
            )
        summary["vcmr_r2_h2"] = vcmr_summary

        if args.out_vcmr_dir is not None:
            args.out_vcmr_dir.mkdir(parents=True, exist_ok=True)
            payload = serialize_tvr_predictions(rows, preds_by_did, vid2idx, max_pred_per_query=100)
            atomic_write_text(
                json.dumps(payload) + "\n",
                args.out_vcmr_dir / "tvr_dev_r2_h2_preds_top100.json",
            )
            atomic_write_text(json.dumps(vcmr_summary, indent=2) + "\n", args.out_vcmr_dir / "tvr_dev_r2_h2_metrics.json")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
