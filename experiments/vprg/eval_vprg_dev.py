"""Clean VPRG Dev benchmark runner with strict cache integrity & v2.0.0 provenance.

- Imports pure scoring/grounding helpers from `scripts/eval_vprg_benchmark.py` (READ-ONLY; never modifies pinned file).
- Hard-blocks locked `val_2` annotation/manifest SHA-256 before reading JSON labels.
- Enforces `verify_vprg_cached_run` on `--skip-existing` (reuses ONLY fully verified cache; else recomputes atomically).
- Writes `preds.json`, `eval.json`, and v2.0.0 `receipt.json` atomically with real UTC ISO-8601 timestamps.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Read-only import of pure scoring/grounding helpers from hash-pinned script.
from scripts import eval_vprg_benchmark as _pinned  # noqa: E402
from videntra.benchmarks.vprg_cache import (  # noqa: E402
    VPRG_RECEIPT_SCHEMA_VERSION,
    assert_not_locked_val2_manifest,
    compute_checkpoints_sha256,
    compute_combined_code_sha256,
    verify_vprg_cached_run,
    write_json_atomic,
    write_vprg_run_artifacts_atomic,
)
from videntra.evaluation.vprg_evaluator import evaluate_vprg  # noqa: E402

EVALUATOR_VERSION = f"vprg_strict_1p_t2v_{VPRG_RECEIPT_SCHEMA_VERSION}"
PINNED_BENCHMARK_SCRIPT = REPO_ROOT / "scripts/eval_vprg_benchmark.py"
DEV_SCRIPT_PATH = Path(__file__).resolve()

DEV_MODE_SPECS: dict[str, dict[str, Any]] = {
    "vpg_v5_3bb_rr070": {
        "backbones": ("pe_bigg", "pe_l", "sig400"),
        "ret_mode": "calibrated",
        "grounder_dir": _pinned.DEFAULT_V5_DIR,
        "use_dual_softmax": False,
        "zs_kind": "soft_dp",
        "rerank_weight": 0.70,
        "peak_window_radius": 0,
        "h3_local_alpha": 0.0,
        "h3_asym_trim": None,
    },
    "vpg_v5_3bb_ds_rr070": {
        "backbones": ("pe_bigg", "pe_l", "sig400"),
        "ret_mode": "calibrated",
        "grounder_dir": _pinned.DEFAULT_V5_DIR,
        "use_dual_softmax": True,
        "zs_kind": "soft_dp",
        "rerank_weight": 0.70,
        "peak_window_radius": 0,
        "h3_local_alpha": 0.0,
        "h3_asym_trim": None,
    },
    "vpg_v5_pel_1bb_ft_rr050": {
        "backbones": ("pe_l",),
        "ret_mode": "calibrated",
        "grounder_dir": _pinned.DEFAULT_V5_PEL_1BB_DIR,
        "use_dual_softmax": False,
        "zs_kind": "soft_dp",
        "rerank_weight": 0.50,
        "peak_window_radius": 0,
        "h3_local_alpha": 0.0,
        "h3_asym_trim": None,
    },
    "vpg_v5_pel_1bb_ft_rr070": {
        "backbones": ("pe_l",),
        "ret_mode": "calibrated",
        "grounder_dir": _pinned.DEFAULT_V5_PEL_1BB_DIR,
        "use_dual_softmax": False,
        "zs_kind": "soft_dp",
        "rerank_weight": 0.70,
        "peak_window_radius": 0,
        "h3_local_alpha": 0.0,
        "h3_asym_trim": None,
    },
}


def resolve_dev_mode_spec(mode_name: str) -> dict[str, Any]:
    """Resolve Dev-registered mode spec first, else delegate unchanged to pinned benchmark spec."""
    if mode_name in DEV_MODE_SPECS:
        return dict(DEV_MODE_SPECS[mode_name])
    return _pinned.resolve_mode_spec(mode_name)


def _resolve_ds_and_rerank(
    spec: Mapping[str, Any],
    *,
    dual_softmax: str = "auto",
    rerank_weight: float | None = None,
) -> tuple[bool, float, int]:
    if dual_softmax == "auto":
        eff_ds = bool(spec["use_dual_softmax"])
    elif dual_softmax == "on":
        eff_ds = True
    elif dual_softmax == "off":
        eff_ds = False
    else:
        raise ValueError(f"Unsupported dual_softmax value: {dual_softmax!r} (expected 'auto', 'on', or 'off')")

    if rerank_weight is None:
        eff_rr = float(spec["rerank_weight"])
    else:
        eff_rr = float(rerank_weight)
        if not math.isfinite(eff_rr) or eff_rr < 0.0:
            raise ValueError(f"rerank_weight must be finite and >= 0.0, got {rerank_weight!r}")

    rerank_passes = 1 if (eff_rr > 0.0 and spec["grounder_dir"] is not None) else 0
    return eff_ds, eff_rr, rerank_passes


def _resolve_h3_t1_cfg(
    spec: Mapping[str, Any],
    *,
    h3_t1: bool = False,
    h3_window_radius: int | None = None,
    h3_temp: float | None = None,
    h3_local_alpha_override: float | None = None,
) -> dict[str, Any]:
    peak_window_radius = int(spec["peak_window_radius"])
    h3_local_alpha = float(spec["h3_local_alpha"])
    eff_h3_temp = float(h3_temp) if h3_temp is not None else 0.5
    if h3_t1:
        peak_window_radius = int(h3_window_radius) if h3_window_radius is not None else (peak_window_radius or 2)
        h3_local_alpha = float(h3_local_alpha_override) if h3_local_alpha_override is not None else (h3_local_alpha or 0.65)
    else:
        if h3_window_radius is not None:
            peak_window_radius = int(h3_window_radius)
        if h3_local_alpha_override is not None:
            h3_local_alpha = float(h3_local_alpha_override)
    return {
        "enabled": bool(h3_t1 or h3_local_alpha > 0.0),
        "window_radius": int(peak_window_radius),
        "temp": float(eff_h3_temp),
        "local_alpha": float(h3_local_alpha),
    }


def build_dev_expected_provenance(
    mode_name: str,
    *,
    manifest_sha256: str,
    top_k: int = 100,
    h3_t1: bool = False,
    h3_window_radius: int | None = None,
    h3_temp: float | None = None,
    h3_local_alpha_override: float | None = None,
    dual_softmax: str = "auto",
    rerank_weight: float | None = None,
    code_sha256: str | None = None,
) -> dict[str, Any]:
    """Build exact v2.0.0 expected provenance dictionary for a Dev VPRG mode."""
    spec = resolve_dev_mode_spec(mode_name)
    grounder_dir: Path | None = spec["grounder_dir"]
    eff_ds, eff_rr, eff_rr_passes = _resolve_ds_and_rerank(
        spec, dual_softmax=dual_softmax, rerank_weight=rerank_weight
    )
    h3_t1_cfg = _resolve_h3_t1_cfg(
        spec,
        h3_t1=h3_t1,
        h3_window_radius=h3_window_radius,
        h3_temp=h3_temp,
        h3_local_alpha_override=h3_local_alpha_override,
    )
    eff_code_sha = code_sha256 or compute_combined_code_sha256(DEV_SCRIPT_PATH, PINNED_BENCHMARK_SCRIPT)
    return {
        "mode": mode_name,
        "split_kind": "dev",
        "manifest_sha256": manifest_sha256.lower(),
        "code_sha256": eff_code_sha.lower(),
        "evaluator_version": EVALUATOR_VERSION,
        "config": {
            "backbones": list(spec["backbones"]),
            "retrieval_mode": str(spec["ret_mode"]),
            "top_k": int(top_k),
            "dual_softmax": bool(eff_ds),
            "use_dual_softmax": bool(eff_ds),
            "rerank_weight": float(eff_rr),
            "rerank_passes": int(eff_rr_passes),
            "zs_kind": str(spec["zs_kind"]),
            "h3_t1": h3_t1_cfg,
            "h3_asym_trim": list(spec["h3_asym_trim"]) if spec["h3_asym_trim"] is not None else None,
            "grounder_dir": (
                str(grounder_dir.relative_to(REPO_ROOT).as_posix())
                if grounder_dir is not None
                else f"zeroshot_{spec['zs_kind']}"
            ),
            "checkpoints_sha256": compute_checkpoints_sha256(grounder_dir),
        },
    }


def _summary_from_artifacts(
    mode_name: str,
    eval_doc: Mapping[str, Any],
    receipt_doc: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "mode": mode_name,
        "backbones": list(eval_doc["backbones"]),
        "vprg": eval_doc["vprg_metrics_strict_1p_t2v"],
        "vr": eval_doc["vr_metrics"],
        "vprg_reranked": eval_doc.get("vprg_match_reranked_top100"),
        "vr_reranked": eval_doc.get("vr_match_reranked_top100"),
        "valid_span_counts_by_k": eval_doc["valid_span_counts_by_k"],
        "random_baseline_r10_05": eval_doc["random_query_baseline"]["vprg"]["R@10_IoU0.5"],
        "elapsed_sec": round(float(receipt_doc["elapsed_sec"]), 2),
        "peak_vram_allocated_mib": receipt_doc["peak_vram_allocated_mib"],
    }


def _compute_dev_mode_payloads(
    mode_name: str,
    manifest: Mapping[str, Any],
    gallery_feats: Mapping[str, dict[str, Any]],
    text_embs: Mapping[str, dict[str, np.ndarray]],
    *,
    device: str,
    top_k: int,
    h3_t1_cfg: Mapping[str, Any],
    dual_softmax: str = "auto",
    rerank_weight_override: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run blinded inference + evaluator using pure helpers from pinned benchmark script."""
    queries_raw = manifest["queries"]
    gallery_ids = [str(g["video_id"]) for g in manifest["gallery_items"]]

    blinded_queries = [
        {"opaque_qid": f"q_{i:04d}", "sentences": list(q["sentences"])}
        for i, q in enumerate(queries_raw)
    ]
    opaque_qids = [str(bq["opaque_qid"]) for bq in blinded_queries]

    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = perf_counter()

    spec = resolve_dev_mode_spec(mode_name)
    backbones: tuple[str, ...] = tuple(spec["backbones"])
    ret_mode = str(spec["ret_mode"])
    grounder_dir: Path | None = spec["grounder_dir"]
    use_dual_softmax, rerank_weight, expected_rerank_passes = _resolve_ds_and_rerank(
        spec, dual_softmax=dual_softmax, rerank_weight=rerank_weight_override
    )
    single_pass_only = (rerank_weight_override is not None) or (mode_name in DEV_MODE_SPECS)
    zs_kind = str(spec["zs_kind"])
    h3_asym_trim: tuple[float, float] | None = spec["h3_asym_trim"]

    sim_matrix = _pinned.compute_paragraph_similarity_matrix(
        blinded_queries,
        gallery_ids,
        gallery_feats,
        text_embs,
        backbones,
        retrieval_mode=ret_mode,
    )
    if use_dual_softmax:
        sim_matrix = _pinned.apply_dual_softmax_and_qbnorm(sim_matrix)

    topk_gallery_by_q: list[list[str]] = []
    ranked_by_opaque_qid: dict[str, list[tuple[str, float]]] = {}
    for qi, opaque_qid in enumerate(opaque_qids):
        order = sorted(range(len(gallery_ids)), key=lambda gi: (-float(sim_matrix[qi, gi]), gallery_ids[gi]))
        ranked_by_opaque_qid[opaque_qid] = [(gallery_ids[gi], float(sim_matrix[qi, gi])) for gi in order]
        topk_gallery_by_q.append([gallery_ids[gi] for gi in order[:top_k]])

    if grounder_dir is None:
        if zs_kind == "multiscale_dp":
            preds_by_q, valid_counts = _pinned._ground_zeroshot_multiscale_dp(
                blinded_queries, topk_gallery_by_q, gallery_feats, text_embs, backbones
            )
        else:
            preds_by_q, valid_counts = _pinned._ground_zeroshot_soft_dp(
                blinded_queries, topk_gallery_by_q, gallery_feats, text_embs, backbones
            )
        match_scores_by_q = None
    else:
        preds_by_q, match_scores_by_q, valid_counts = _pinned._ground_vpg_model(
            grounder_dir,
            blinded_queries,
            topk_gallery_by_q,
            gallery_feats,
            text_embs,
            backbones,
            device=device,
            peak_window_radius=int(h3_t1_cfg["window_radius"]),
            h3_local_alpha=float(h3_t1_cfg["local_alpha"]),
            h3_temp=float(h3_t1_cfg["temp"]),
        )
        if h3_asym_trim is not None:
            f_st, f_ed = h3_asym_trim
            valid_counts = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}
            for qi, q_map in enumerate(preds_by_q):
                for r_idx, vid in enumerate(topk_gallery_by_q[qi]):
                    dur_v = float(gallery_feats[vid]["duration_sec"])
                    trimmed: list[tuple[float, float]] = []
                    prev_s = 0.0
                    for s0, e0 in q_map[vid]:
                        w = max(0.0, e0 - s0)
                        ns = min(dur_v - 0.5, max(prev_s, s0 + f_st * w))
                        ne = max(ns + 0.5, min(dur_v, e0 - f_ed * w))
                        trimmed.append((ns, ne))
                        prev_s = ns
                        is_ok = int(0.0 <= ns < ne <= dur_v + 1e-2)
                        valid_counts["K100_total"] += 1
                        valid_counts["K100_valid"] += is_ok
                        if r_idx < 10:
                            valid_counts["K10_total"] += 1
                            valid_counts["K10_valid"] += is_ok
                    q_map[vid] = trimmed

    if rerank_weight > 0.0 and match_scores_by_q is not None:
        ranked_by_opaque_qid = _pinned._apply_match_score_rerank(
            ranked_by_opaque_qid,
            opaque_qids,
            match_scores_by_q,
            top_k=top_k,
            rerank_weight=rerank_weight,
        )
        for qi, opaque_qid in enumerate(opaque_qids):
            vid_to_score = dict(ranked_by_opaque_qid[opaque_qid])
            for gi, gv in enumerate(gallery_ids):
                sim_matrix[qi, gi] = vid_to_score[gv]

    extra_reranked_by_opaque_qid: dict[str, list[tuple[str, float]]] | None = None
    if match_scores_by_q is not None and not single_pass_only:
        extra_reranked_by_opaque_qid = _pinned._apply_match_score_rerank(
            ranked_by_opaque_qid,
            opaque_qids,
            match_scores_by_q,
            top_k=top_k,
            rerank_weight=0.35,
        )

    if is_cuda:
        torch.cuda.synchronize()
    elapsed_sec = perf_counter() - t0
    peak_alloc = round(torch.cuda.max_memory_allocated() / (2**20), 2) if is_cuda else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0

    top100_ranked_primary_by_qid: dict[str, list[tuple[str, float]]] = {}
    top100_proposals_by_qid: dict[str, dict[str, list[list[float]]]] = {}
    for qi, opaque_qid in enumerate(opaque_qids):
        top_items = ranked_by_opaque_qid[opaque_qid][:top_k]
        top100_ranked_primary_by_qid[opaque_qid] = top_items
        top100_proposals_by_qid[opaque_qid] = {
            vid: [[round(float(s), 4), round(float(e), 4)] for s, e in preds_by_q[qi].get(vid, ())]
            for vid, _ in top_items
        }

    variants_preds: dict[str, Any] = {
        "h1_primary": {
            "dual_softmax": use_dual_softmax,
            "rerank_weight": float(rerank_weight),
            "rerank_passes": int(expected_rerank_passes),
            "top100_ranked_videos_by_qid": top100_ranked_primary_by_qid,
        }
    }
    if extra_reranked_by_opaque_qid is not None:
        variants_preds["h1_extra_rerank"] = {
            "extra_rerank_weight": 0.35,
            "total_match_rerank_passes": 2 if rerank_weight > 0.0 else 1,
            "top100_ranked_videos_by_qid": {
                opaque_qid: extra_reranked_by_opaque_qid[opaque_qid][:top_k]
                for opaque_qid in opaque_qids
            },
        }

    preds_payload: dict[str, Any] = {
        "mode": mode_name,
        "backbones": list(backbones),
        "top_k_grounded": top_k,
        "query_key_scheme": "opaque_qid_zero_gt_leakage",
        "top100_proposals_by_qid": top100_proposals_by_qid,
        "variants": variants_preds,
    }

    # Evaluator phase: map back from opaque_qid -> gold video_id strictly inside evaluator.
    gt_records = [
        {"video_id": str(q["video_id"]), "sentences": list(q["sentences"]), "timestamps": q["timestamps"]}
        for q in queries_raw
    ]
    q_true_vids = [str(q["video_id"]) for q in queries_raw]
    proposals_by_query = {
        q_true_vid: [(float(sp[0]), float(sp[1])) for sp in top100_proposals_by_qid[opaque_qid].get(q_true_vid, ())]
        for opaque_qid, q_true_vid in zip(opaque_qids, q_true_vids)
    }

    ev_res = evaluate_vprg(
        gt_records,
        similarity_matrix=sim_matrix,
        query_video_ids=q_true_vids,
        gallery_video_ids=gallery_ids,
        proposals_by_query=proposals_by_query,
        mode="strict_1p_t2v",
        iou_thresholds=(0.3, 0.5, 0.7),
        recall_cutoffs=(1, 5, 10, 100),
    )
    vr_metrics = _pinned._compute_vr_metrics(sim_matrix, q_true_vids, gallery_ids)

    rng = random.Random(20261214)
    q_perm = list(range(len(q_true_vids)))
    g_perm = list(range(len(gallery_ids)))
    rng.shuffle(q_perm)
    rng.shuffle(g_perm)
    ev_perm = evaluate_vprg(
        [gt_records[i] for i in q_perm],
        similarity_matrix=sim_matrix[np.ix_(q_perm, g_perm)],
        query_video_ids=[q_true_vids[i] for i in q_perm],
        gallery_video_ids=[gallery_ids[j] for j in g_perm],
        proposals_by_query=proposals_by_query,
        mode="strict_1p_t2v",
        iou_thresholds=(0.3, 0.5, 0.7),
        recall_cutoffs=(1, 5, 10, 100),
    )
    perm_exact = ev_perm["metrics"] == ev_res["metrics"]
    assert perm_exact, f"Permutation invariance failed: {ev_perm['metrics']} vs {ev_res['metrics']}"

    rand_order = list(range(len(q_true_vids)))
    rng.shuffle(rand_order)
    sim_rand = sim_matrix[rand_order, :]
    ev_rand = evaluate_vprg(
        gt_records,
        similarity_matrix=sim_rand,
        query_video_ids=q_true_vids,
        gallery_video_ids=gallery_ids,
        proposals_by_query={
            q_true_vids[i]: preds_by_q[rand_order[i]].get(q_true_vids[i], [])
            for i in range(len(q_true_vids))
        },
        mode="strict_1p_t2v",
        iou_thresholds=(0.3, 0.5, 0.7),
        recall_cutoffs=(1, 5, 10, 100),
    )
    vr_rand = _pinned._compute_vr_metrics(sim_rand, q_true_vids, gallery_ids)

    h1_primary_block = {
        "variant": "h1_primary",
        "dual_softmax": use_dual_softmax,
        "rerank_weight": float(rerank_weight),
        "rerank_passes": int(expected_rerank_passes),
        "metrics": ev_res["metrics"],
        "vr_metrics": vr_metrics,
        "per_sentence_hits": ev_res["per_sentence_hits"],
        "sentence_video_ids": ev_res["sentence_video_ids"],
    }

    rerank_metrics = None
    rerank_vr = None
    h1_extra_rerank_block: dict[str, Any] | None = None
    if extra_reranked_by_opaque_qid is not None:
        reranked_videos_by_q = {
            q_true_vid: extra_reranked_by_opaque_qid[opaque_qid]
            for opaque_qid, q_true_vid in zip(opaque_qids, q_true_vids)
        }
        ev_rr = evaluate_vprg(
            gt_records,
            ranked_videos_by_query=reranked_videos_by_q,
            proposals_by_query=proposals_by_query,
            mode="strict_1p_t2v",
            iou_thresholds=(0.3, 0.5, 0.7),
            recall_cutoffs=(1, 5, 10, 100),
        )
        rerank_metrics = ev_rr["metrics"]
        rerank_vr = {
            f"VR_R@{k}": round(
                100.0
                * sum(1 for qv in q_true_vids if any(v == qv for v, _ in reranked_videos_by_q[qv][:k]))
                / max(1, len(q_true_vids)),
                4,
            )
            for k in (1, 5, 10, 100)
        }
        h1_extra_rerank_block = {
            "variant": "h1_extra_rerank",
            "extra_rerank_weight": 0.35,
            "total_match_rerank_passes": 2 if rerank_weight > 0.0 else 1,
            "metrics": rerank_metrics,
            "vr_metrics": rerank_vr,
            "per_sentence_hits": ev_rr["per_sentence_hits"],
            "sentence_video_ids": ev_rr["sentence_video_ids"],
        }

    eval_payload: dict[str, Any] = {
        "mode": mode_name,
        "backbones": list(backbones),
        "retrieval_mode": ret_mode,
        "grounder_dir": (
            str(grounder_dir.relative_to(REPO_ROOT).as_posix())
            if grounder_dir is not None
            else f"zeroshot_{zs_kind}"
        ),
        "h3_t1": dict(h3_t1_cfg),
        "protocol_alignment": ev_res["protocol_alignment"],
        "h1_primary": h1_primary_block,
        "h1_extra_rerank": h1_extra_rerank_block,
        "vprg_metrics_strict_1p_t2v": ev_res["metrics"],
        "vr_metrics": vr_metrics,
        "vprg_match_reranked_top100": rerank_metrics,
        "vr_match_reranked_top100": rerank_vr,
        "valid_span_counts_by_k": valid_counts,
        "permutation_invariance_passed": perm_exact,
        "random_query_baseline": {"vprg": ev_rand["metrics"], "vr": vr_rand},
        "per_sentence_hits": ev_res["per_sentence_hits"],
        "sentence_video_ids": ev_res["sentence_video_ids"],
    }

    runtime_fields: dict[str, Any] = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if is_cuda else "cpu",
        "num_queries": len(q_true_vids),
        "num_sentences": ev_res["total_sentences"],
        "num_gallery": len(gallery_ids),
        "elapsed_sec": round(elapsed_sec, 3),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "valid_span_counts_by_k": valid_counts,
        "permutation_invariance_passed": perm_exact,
    }
    return preds_payload, eval_payload, runtime_fields


def run_or_reuse_dev_mode(
    mode_name: str,
    *,
    out_dir: Path,
    expected_provenance: Mapping[str, Any],
    manifest_path: str,
    skip_existing: bool,
    compute_fn: Callable[[str], tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]],
) -> dict[str, Any]:
    """Reuse a Dev cache ONLY when full SHA-256 + provenance checks pass; else recompute atomically."""
    run_dir = Path(out_dir) / mode_name
    if skip_existing:
        check = verify_vprg_cached_run(
            run_dir,
            expected_provenance=expected_provenance,
            is_final_locked=False,
        )
        if check.ok and check.receipt is not None:
            ev_old = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
            print(f"[{mode_name}] Reusing verified v2.0.0 cache at {run_dir}", flush=True)
            return _summary_from_artifacts(mode_name, ev_old, check.receipt)
        print(
            f"[{mode_name}] Cache invalid/missing ({'; '.join(check.reasons)}); recomputing atomically.",
            flush=True,
        )

    preds_payload, eval_payload, runtime_fields = compute_fn(mode_name)
    receipt_fields: dict[str, Any] = {
        **runtime_fields,
        "mode": expected_provenance["mode"],
        "split_kind": expected_provenance["split_kind"],
        "manifest_path": manifest_path,
        "manifest_sha256": expected_provenance["manifest_sha256"],
        "code_sha256": expected_provenance["code_sha256"],
        "evaluator_version": expected_provenance["evaluator_version"],
        "config": expected_provenance["config"],
    }
    receipt = write_vprg_run_artifacts_atomic(
        run_dir,
        preds_payload=preds_payload,
        eval_payload=eval_payload,
        receipt_fields=receipt_fields,
    )
    print(
        f"[{mode_name}] R@10_IoU0.5={eval_payload['vprg_metrics_strict_1p_t2v']['R@10_IoU0.5']:.2f} "
        f"R@100_IoU0.5={eval_payload['vprg_metrics_strict_1p_t2v']['R@100_IoU0.5']:.2f} "
        f"VR_R@10={eval_payload['vr_metrics']['VR_R@10']:.2f} "
        f"elapsed={receipt['elapsed_sec']:.1f}s peak_vram={receipt['peak_vram_allocated_mib']:.1f}MiB",
        flush=True,
    )
    return _summary_from_artifacts(mode_name, eval_payload, receipt)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Track 1 VPRG Dev benchmark with verified cache & provenance.")
    parser.add_argument("--manifest", type=Path, default=_pinned.DEFAULT_MANIFEST)
    parser.add_argument("--tune-feat-dir", type=Path, default=_pinned.DEFAULT_TUNE_FEAT_DIR)
    parser.add_argument("--out-dir", type=Path, default=_pinned.DEFAULT_OUT_DIR)
    parser.add_argument("--modes", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--h3-t1", action="store_true")
    parser.add_argument("--h3-window-radius", type=int, default=None)
    parser.add_argument("--h3-temp", type=float, default=None)
    parser.add_argument("--h3-local-alpha", type=float, default=None)
    parser.add_argument("--dual-softmax", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--rerank-weight", type=float, default=None)
    args = parser.parse_args(argv)

    # Hard-block locked val_2 manifest/annotation BEFORE reading JSON labels.
    manifest_sha = assert_not_locked_val2_manifest(args.manifest)

    needed_backbones: list[str] = []
    for mode_name in args.modes:
        for bb in resolve_dev_mode_spec(mode_name)["backbones"]:
            if bb not in needed_backbones:
                needed_backbones.append(bb)
    if not needed_backbones:
        needed_backbones = list(_pinned.ALL_BACKBONES)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    gallery_feats, text_embs = _pinned.load_gallery_features_and_texts(
        manifest, args.tune_feat_dir, tuple(needed_backbones)
    )
    code_sha = compute_combined_code_sha256(DEV_SCRIPT_PATH, PINNED_BENCHMARK_SCRIPT)
    manifest_rel = (
        str(args.manifest.resolve().relative_to(REPO_ROOT).as_posix())
        if args.manifest.resolve().is_relative_to(REPO_ROOT)
        else str(args.manifest.as_posix())
    )

    results: list[dict[str, Any]] = []
    for mode_name in args.modes:
        exp_prov = build_dev_expected_provenance(
            mode_name,
            manifest_sha256=manifest_sha,
            top_k=args.top_k,
            h3_t1=bool(args.h3_t1),
            h3_window_radius=args.h3_window_radius,
            h3_temp=args.h3_temp,
            h3_local_alpha_override=args.h3_local_alpha,
            dual_softmax=args.dual_softmax,
            rerank_weight=args.rerank_weight,
            code_sha256=code_sha,
        )
        res = run_or_reuse_dev_mode(
            mode_name,
            out_dir=args.out_dir,
            expected_provenance=exp_prov,
            manifest_path=manifest_rel,
            skip_existing=bool(args.skip_existing),
            compute_fn=lambda m, _prov=exp_prov: _compute_dev_mode_payloads(
                m,
                manifest,
                gallery_feats,
                text_embs,
                device=args.device,
                top_k=args.top_k,
                h3_t1_cfg=_prov["config"]["h3_t1"],
                dual_softmax=args.dual_softmax,
                rerank_weight_override=args.rerank_weight,
            ),
        )
        results.append(res)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    write_json_atomic(summary_path, results, indent=2)
    print(f"Saved atomic summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
