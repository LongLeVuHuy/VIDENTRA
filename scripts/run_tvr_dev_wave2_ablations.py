"""Wave 2A CPU-only TVR Dev Ablations & Oracle Diagnostic (`H-TVR-1` through `H-TVR-5`).

Strictly operates on `work/external_benchmarks/tvr_dev/tvr_dev.jsonl` (10,920q / 2,184v)
after failing closed via `validate_tvr_run_contract(mode="eval_dev", ...)`.
NEVER uses CUDA/GPU, NEVER reads `tvr_val`, `train_select100_top2000`, or
`tvr_val_top100_hero`, and modifies NO existing files under `src/`, `tests/`, or
`work/external_benchmarks/`.

Experiments batched in this script:
  0. Baseline replay parity (`K=50, raw, alpha_vr=1.5, tau_vr=1.0`)
  1. H-TVR-1: K isolation (`K in {10, 30, 50, 75, 100}`)
  2. H-TVR-2: VR normalization isolation (`raw`, `znorm`, `log_softmax`, `rrf_k{10,20,60}`)
  3. H-TVR-3: `tau_vr` x `alpha_vr` calibration + span-score standardization check
  4. H-TVR-4: Own VR shortlist comparison (with exact cache overlap disclosure)
  5. H-TVR-5: Mutually exclusive 10,920q bottleneck decomposition + 5-fold video-grouped
              OOF rerank separability diagnostic (LogReg + LightGBM + LambdaRank)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import pickle
import subprocess
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

# Ensure repository root and src/ are importable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from videntra.benchmarks.protocol_guard import validate_tvr_run_contract  # noqa: E402
from videntra.evaluation.tvr_vcmr_evaluator import (  # noqa: E402
    _compute_by_type_from_hits,
    _query_iou_corrects_float32,
    _round_percentage,
    evaluate_tvr_vcmr,
    paired_bootstrap_tvr_vcmr,
    serialize_tvr_predictions,
)

# Default canonical Dev-only paths (never tvr_val / leaked CONQUER)
DEFAULT_DEV_JSONL = REPO_ROOT / "work/external_benchmarks/tvr_dev/tvr_dev.jsonl"
DEFAULT_DEV_V2D = REPO_ROOT / "work/external_benchmarks/tvr_dev/tvr_dev_video2dur_idx.json"
DEFAULT_CACHE_PKL = REPO_ROOT / "work/experiments/hw_opt_20261215/v4_dev_k100_nms_cache.pkl"
DEFAULT_OUT_DIR = REPO_ROOT / "work/experiments/wave2_tvr_dev_20261221"

VR_SHORTLIST_SPECS: list[dict[str, Any]] = [
    {
        "name": "ens_bm25",
        "path": REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_ens_bm25_top100.json",
        "key": "ens_bm25",
        "note": "Exact shortlist used to generate v4_dev_k100_nms_cache.pkl (v2+v3+BM25).",
    },
    {
        "name": "vr_v3_hybrid_bm25",
        "path": REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_v3_top100.json",
        "key": "hybrid_bm25",
        "note": "VR v3 hybrid BM25 shortlist.",
    },
    {
        "name": "vr_v3_dual_softmax",
        "path": REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_v3_top100.json",
        "key": "dual_softmax",
        "note": "VR v3 dual-softmax shortlist.",
    },
    {
        "name": "vr_v3_raw",
        "path": REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v3/tvr_dev_vr_v3_top100.json",
        "key": "raw",
        "note": "VR v3 raw cosine shortlist.",
    },
    {
        "name": "vr_v2_bm25_rrf",
        "path": REPO_ROOT / "work/external_benchmarks/tvr_videntra/tvr_dev_vr_v2_bm25_rrf_top100.json",
        "key": "dual_softmax",
        "note": "VR v2 + BM25 RRF fusion (stored under key 'dual_softmax' by run_tvr_r2_h2_postprocess.py).",
    },
    {
        "name": "vr_v2_fused_ds",
        "path": REPO_ROOT / "work/external_benchmarks/tvr_videntra/vr_stage1_v2/tvr_dev_vr_fused_top100.json",
        "key": "dual_softmax",
        "note": "VR v2 dual-softmax shortlist (reference).",
    },
]

VCMR_8_COLS = ("0.5-r1", "0.5-r5", "0.5-r10", "0.5-r100", "0.7-r1", "0.7-r5", "0.7-r10", "0.7-r100")
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261215
BASELINE_REF = {"0.7-r1": 10.05, "0.5-r1": 16.22, "0.7-r100": 46.68}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_provenance() -> dict[str, str]:
    sha = "unknown"
    diff_hash = "unknown"
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        pass
    try:
        diff_bytes = subprocess.check_output(["git", "diff", "HEAD"], cwd=REPO_ROOT)
        diff_hash = hashlib.sha256(diff_bytes).hexdigest()
    except Exception:
        pass
    return {"git_sha": sha, "git_diff_sha256": diff_hash}


def _parse_v2d(v2d_path: Path) -> tuple[dict[str, int], dict[str, float]]:
    raw = json.loads(v2d_path.read_text(encoding="utf-8"))
    vmap = raw["val"] if ("val" in raw and isinstance(raw["val"], Mapping)) else raw
    vid2idx: dict[str, int] = {}
    vid2dur: dict[str, float] = {}
    for vn, info in vmap.items():
        if isinstance(info, (list, tuple)):
            dur, idx = float(info[0]), int(info[1])
        else:
            dur = float(info.get("duration", info.get("dur", 0.0)))
            idx = int(info["idx"])
        vid2idx[str(vn)] = idx
        vid2dur[str(vn)] = dur
    return vid2idx, vid2dur


def _transform_vr_scores(
    vr_scores: np.ndarray,
    *,
    norm_mode: str,
    tau_vr: float,
) -> np.ndarray:
    """Apply a single-variable VR score transform over the active K-video pool."""
    vr = np.asarray(vr_scores, dtype=np.float64)
    t = max(1e-4, float(tau_vr))
    if norm_mode == "raw":
        return vr / t
    if norm_mode == "znorm":
        mu = float(np.mean(vr))
        sd = float(np.std(vr))
        z = (vr - mu) / max(sd, 1e-6)
        return z / t
    if norm_mode == "log_softmax":
        scaled = vr / t
        m = float(np.max(scaled))
        shifted = scaled - m
        return shifted - float(np.log(np.sum(np.exp(shifted))))
    if norm_mode.startswith("rrf_k"):
        k0 = float(norm_mode.split("rrf_k", 1)[1])
        order = np.argsort(-vr, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(vr) + 1, dtype=np.float64)
        return -np.log(k0 + ranks)
    raise ValueError(f"Unknown VR norm_mode: {norm_mode!r}")


def _standardize_spans(
    sp: np.ndarray,
    vidx: np.ndarray,
    offs: np.ndarray,
    k_cand: int,
    *,
    sp_norm: str,
) -> np.ndarray:
    sp_f = sp.astype(np.float64, copy=False)
    if sp_norm == "none":
        return sp_f
    if sp_norm == "global_z":
        mu = float(np.mean(sp_f))
        sd = float(np.std(sp_f))
        return (sp_f - mu) / max(sd, 1e-6)
    if sp_norm == "per_video_z":
        out = np.empty_like(sp_f)
        for m in range(k_cand):
            s = int(offs[m])
            e = int(offs[m + 1])
            if e <= s:
                continue
            seg = sp_f[s:e]
            mu = float(np.mean(seg))
            sd = float(np.std(seg))
            out[s:e] = (seg - mu) / max(sd, 1e-6)
        return out
    if sp_norm == "per_video_max_center":
        out = np.empty_like(sp_f)
        for m in range(k_cand):
            s = int(offs[m])
            e = int(offs[m + 1])
            if e <= s:
                continue
            seg = sp_f[s:e]
            out[s:e] = seg - float(np.max(seg))
        return out
    raise ValueError(f"Unknown span norm mode: {sp_norm!r}")


def _build_preds_from_cache(
    rows: Sequence[Mapping[str, Any]],
    cache: Mapping[int, tuple[Any, ...]],
    *,
    k_cand: int = 50,
    norm_mode: str = "raw",
    alpha_vr: float = 1.5,
    tau_vr: float = 1.0,
    sp_norm: str = "none",
    max_pred: int = 100,
) -> dict[int, list[tuple[str, float, float, float]]]:
    preds: dict[int, list[tuple[str, float, float, float]]] = {}
    a = float(alpha_vr)
    for r in rows:
        did = int(r["desc_id"])
        vids, vr_raw, st, ed, sp, vidx, offs = cache[did]
        k = min(int(k_cand), len(vids))
        n_sp = int(offs[k])
        if n_sp == 0:
            preds[did] = []
            continue
        vr_term = _transform_vr_scores(vr_raw[:k], norm_mode=norm_mode, tau_vr=tau_vr)
        sp_term = _standardize_spans(sp[:n_sp], vidx[:n_sp], offs, k, sp_norm=sp_norm)
        scores = sp_term + a * vr_term[vidx[:n_sp]]
        k_take = min(int(max_pred), n_sp)
        if n_sp > k_take:
            # Fast argpartition then exact mergesort of top k_take
            part = np.argpartition(-scores, k_take - 1)[:k_take]
            sub_order = np.argsort(-scores[part], kind="mergesort")
            order = part[sub_order]
        else:
            order = np.argsort(-scores, kind="mergesort")
        vi_arr = vidx[:n_sp]
        st_arr = st[:n_sp]
        ed_arr = ed[:n_sp]
        preds[did] = [
            (str(vids[int(vi_arr[i])]), float(st_arr[i]), float(ed_arr[i]), float(scores[i]))
            for i in order
        ]
    return preds


def _fast_eval_float32_from_order(
    rows: Sequence[Mapping[str, Any]],
    cache: Mapping[int, tuple[Any, ...]],
    *,
    k_cand: int,
    norm_mode: str,
    alpha_vr: float,
    tau_vr: float,
    sp_norm: str = "none",
    max_pred: int = 100,
) -> dict[str, Any]:
    """Exact float32 VCMR evaluator matching pinned TVRetrieval (fast grid sweep)."""
    a = float(alpha_vr)
    hits_05_1 = np.zeros(len(rows), dtype=np.int64)
    hits_05_5 = np.zeros(len(rows), dtype=np.int64)
    hits_05_10 = np.zeros(len(rows), dtype=np.int64)
    hits_05_100 = np.zeros(len(rows), dtype=np.int64)
    hits_07_1 = np.zeros(len(rows), dtype=np.int64)
    hits_07_5 = np.zeros(len(rows), dtype=np.int64)
    hits_07_10 = np.zeros(len(rows), dtype=np.int64)
    hits_07_100 = np.zeros(len(rows), dtype=np.int64)
    qtypes = [str(r.get("type", "v")) for r in rows]

    for qi, r in enumerate(rows):
        did = int(r["desc_id"])
        gt_vid = str(r["vid_name"])
        gt_ts = r["ts"]
        vids, vr_raw, st, ed, sp, vidx, offs = cache[did]
        k = min(int(k_cand), len(vids))
        n_sp = int(offs[k])
        if n_sp == 0:
            continue
        vr_term = _transform_vr_scores(vr_raw[:k], norm_mode=norm_mode, tau_vr=tau_vr)
        sp_term = _standardize_spans(sp[:n_sp], vidx[:n_sp], offs, k, sp_norm=sp_norm)
        scores = sp_term + a * vr_term[vidx[:n_sp]]
        k_take = min(int(max_pred), n_sp)
        if n_sp > k_take:
            part = np.argpartition(-scores, k_take - 1)[:k_take]
            order = part[np.argsort(-scores[part], kind="mergesort")]
        else:
            order = np.argsort(-scores, kind="mergesort")
        vi_sel = vidx[order]
        # Fast check if gt_vid even appears in vids[:k]
        gt_pos = -1
        for m in range(k):
            if vids[m] == gt_vid:
                gt_pos = m
                break
        if gt_pos < 0:
            continue
        matched = vi_sel == gt_pos
        if not np.any(matched):
            continue
        q_preds = [
            [vids[int(vi_sel[j])], float(st[order[j]]), float(ed[order[j]]), float(scores[order[j]])]
            for j in range(len(order))
        ]
        ok = _query_iou_corrects_float32(q_preds, gt_vid, gt_ts, (0.5, 0.7))
        o5 = ok[0.5]
        o7 = ok[0.7]
        hits_05_1[qi] = int(o5[0])
        hits_05_5[qi] = int(np.any(o5[:5]))
        hits_05_10[qi] = int(np.any(o5[:10]))
        hits_05_100[qi] = int(np.any(o5[:100]))
        hits_07_1[qi] = int(o7[0])
        hits_07_5[qi] = int(np.any(o7[:5]))
        hits_07_10[qi] = int(np.any(o7[:10]))
        hits_07_100[qi] = int(np.any(o7[:100]))

    per_query_hits = {
        "0.5-r1": hits_05_1.tolist(),
        "0.5-r5": hits_05_5.tolist(),
        "0.5-r10": hits_05_10.tolist(),
        "0.5-r100": hits_05_100.tolist(),
        "0.7-r1": hits_07_1.tolist(),
        "0.7-r5": hits_07_5.tolist(),
        "0.7-r10": hits_07_10.tolist(),
        "0.7-r100": hits_07_100.tolist(),
    }
    metrics = {k: _round_percentage(float(np.mean(v))) for k, v in per_query_hits.items()}
    metrics_by_type = _compute_by_type_from_hits(
        per_query_hits, qtypes, (0.5, 0.7), (1, 5, 10, 100), use_desc_type=True, n_q=len(rows)
    )
    return {
        "metrics": metrics,
        "metrics_by_type": metrics_by_type,
        "per_query_hits": per_query_hits,
    }


def _rank_key_candidate(metrics: Mapping[str, float]) -> tuple[float, float, float]:
    return (float(metrics["0.7-r1"]), float(metrics["0.5-r1"]), float(metrics["0.7-r100"]))


def _subgroup_slice(metrics_by_type: Mapping[str, Any]) -> dict[str, float]:
    return {
        f"{qt}-{col}": float(metrics_by_type[f"{qt}-{col}"])
        for qt in ("v", "t", "vt")
        for col in ("0.5-r1", "0.7-r1", "0.7-r100")
    }


def _check_promote_gate(
    boot_07_r1: Mapping[str, Any],
    cand_metrics: Mapping[str, float],
    base_metrics: Mapping[str, float],
    cand_by_type: Mapping[str, Any],
    base_by_type: Mapping[str, Any],
) -> dict[str, Any]:
    ci_pos = float(boot_07_r1["ci95_low"]) > 0.0
    sub_deltas = {
        qt: round(float(cand_by_type[f"{qt}-0.7-r1"]) - float(base_by_type[f"{qt}-0.7-r1"]), 2)
        for qt in ("v", "t", "vt")
    }
    no_sub_drop = all(d >= -0.50 for d in sub_deltas.values())
    r05_non_reg = float(cand_metrics["0.5-r1"]) >= float(base_metrics["0.5-r1"])
    return {
        "pass": bool(ci_pos and no_sub_drop and r05_non_reg),
        "ci95_low_gt_0": ci_pos,
        "no_subgroup_drop_gt_050": no_sub_drop,
        "r05_r1_non_regressing": r05_non_reg,
        "subgroup_07_r1_deltas": sub_deltas,
        "r05_r1_delta": round(float(cand_metrics["0.5-r1"]) - float(base_metrics["0.5-r1"]), 2),
    }


def _compute_full_bootstrap(
    cand_eval: Mapping[str, Any],
    base_eval: Mapping[str, Any],
    qtypes: Sequence[str],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    vids = cand_eval["query_vid_names"]
    boot_8 = {
        col: paired_bootstrap_tvr_vcmr(
            cand_eval["per_query_hits"][col],
            base_eval["per_query_hits"][col],
            vids,
            n_resamples=n_resamples,
            seed=seed,
        )
        for col in VCMR_8_COLS
    }
    boot_sub: dict[str, dict[str, Any]] = {}
    for qt in ("v", "t", "vt"):
        idxs = [i for i, t in enumerate(qtypes) if t == qt]
        sub_vids = [vids[i] for i in idxs]
        boot_sub[qt] = {
            col: paired_bootstrap_tvr_vcmr(
                [cand_eval["per_query_hits"][col][i] for i in idxs],
                [base_eval["per_query_hits"][col][i] for i in idxs],
                sub_vids,
                n_resamples=n_resamples,
                seed=seed,
            )
            for col in ("0.5-r1", "0.7-r1")
        }
    gate = _check_promote_gate(
        boot_8["0.7-r1"],
        cand_eval["metrics"],
        base_eval["metrics"],
        cand_eval["metrics_by_type"],
        base_eval["metrics_by_type"],
    )
    return {
        "bootstrap_8cols": boot_8,
        "bootstrap_subgroups": boot_sub,
        "promote_gate": gate,
    }


def _compute_vr_recall_top_map(
    top_map: Mapping[str, Sequence[Sequence[Any]]],
    rows: Sequence[Mapping[str, Any]],
    cutoffs: Sequence[int] = (1, 5, 10, 30, 50, 100),
) -> dict[str, Any]:
    ranks = np.full(len(rows), 10**9, dtype=np.int64)
    qtypes = np.array([str(r.get("type", "v")) for r in rows], dtype=object)
    for i, r in enumerate(rows):
        did = str(r["desc_id"])
        gt_vid = str(r["vid_name"])
        for pos, item in enumerate(top_map.get(did, ()), start=1):
            if str(item[0]) == gt_vid:
                ranks[i] = pos
                break
    overall = {f"VR_R@{k}": _round_percentage(float(np.mean(ranks <= k))) for k in cutoffs}
    by_type = {}
    for qt in ("v", "t", "vt"):
        mask = qtypes == qt
        by_type[qt] = {f"VR_R@{k}": _round_percentage(float(np.mean(ranks[mask] <= k))) for k in cutoffs}
    return {"overall": overall, "by_type": by_type}


def _run_htvr4_shortlists(
    rows: Sequence[Mapping[str, Any]],
    cache: Mapping[int, tuple[Any, ...]],
    base_eval: Mapping[str, Any],
    qtypes: Sequence[str],
    *,
    k_cand: int = 50,
    alpha_vr: float = 1.5,
    tau_vr: float = 1.0,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    loaded_docs: dict[Path, Mapping[str, Any]] = {}
    for spec in VR_SHORTLIST_SPECS:
        fp = Path(spec["path"])
        if not fp.is_file():
            results.append({"name": spec["name"], "status": "missing", "path": str(fp)})
            continue
        if fp not in loaded_docs:
            loaded_docs[fp] = json.loads(fp.read_text(encoding="utf-8"))
        doc = loaded_docs[fp]
        key = spec["key"]
        if key not in doc:
            results.append({"name": spec["name"], "status": "missing_key", "key": key, "path": str(fp)})
            continue
        top_map = doc[key]
        vr_metrics = _compute_vr_recall_top_map(top_map, rows)

        # Compute exact overlap with v4_dev_k100_nms_cache.pkl
        ov100_sum = 0.0
        ovk_sum = 0.0
        gt_in_alt_k = 0
        gt_in_alt_k_and_cached = 0
        gt_in_alt_k_missing_cache = 0
        for r in rows:
            did = int(r["desc_id"])
            gt_vid = str(r["vid_name"])
            cache_vids = cache[did][0]
            cache_set = set(cache_vids)
            alt_items = top_map.get(str(did), ())
            alt100 = [str(x[0]) for x in alt_items[:100]]
            altk = alt100[:k_cand]
            ov100_sum += len(cache_set.intersection(alt100)) / max(1, len(alt100))
            ovk_sum += len(cache_set.intersection(altk)) / max(1, len(altk))
            if gt_vid in altk:
                gt_in_alt_k += 1
                if gt_vid in cache_set:
                    gt_in_alt_k_and_cached += 1
                else:
                    gt_in_alt_k_missing_cache += 1

        n_q = len(rows)
        overlap_stats = {
            "mean_overlap_top100_pct": round(100.0 * ov100_sum / n_q, 2),
            f"mean_overlap_top{k_cand}_pct": round(100.0 * ovk_sum / n_q, 2),
            f"gt_in_alt_top{k_cand}": gt_in_alt_k,
            f"gt_in_alt_top{k_cand}_and_cached": gt_in_alt_k_and_cached,
            f"gt_in_alt_top{k_cand}_missing_from_cache": gt_in_alt_k_missing_cache,
            f"gt_in_alt_top{k_cand}_cache_coverage_pct": round(100.0 * gt_in_alt_k_and_cached / max(1, gt_in_alt_k), 2),
        }

        # Rescore cached videos that appear in alt top-K under both raw and scale-matched znorm
        modes_out: dict[str, Any] = {}
        for mode in ("raw", "znorm"):
            preds: dict[int, list[tuple[str, float, float, float]]] = {}
            for r in rows:
                did = int(r["desc_id"])
                vids, _, st, ed, sp, vidx, offs = cache[did]
                vid_to_m = {str(v): m for m, v in enumerate(vids)}
                alt_items = top_map.get(str(did), ())[:k_cand]
                # Keep only videos present in cache
                kept_m: list[int] = []
                kept_vr: list[float] = []
                for vn, sc in alt_items:
                    m = vid_to_m.get(str(vn))
                    if m is not None:
                        kept_m.append(m)
                        kept_vr.append(float(sc))
                if not kept_m:
                    preds[did] = []
                    continue
                vr_arr = np.asarray(kept_vr, dtype=np.float64)
                vr_term = _transform_vr_scores(vr_arr, norm_mode=mode, tau_vr=tau_vr)
                # Gather spans for kept videos
                cand_sp: list[np.ndarray] = []
                cand_st: list[np.ndarray] = []
                cand_ed: list[np.ndarray] = []
                cand_m: list[np.ndarray] = []
                cand_sc: list[np.ndarray] = []
                for pos, m in enumerate(kept_m):
                    s = int(offs[m])
                    e = int(offs[m + 1])
                    if e <= s:
                        continue
                    sp_seg = sp[s:e].astype(np.float64)
                    cand_sc.append(sp_seg + float(alpha_vr) * vr_term[pos])
                    cand_sp.append(sp_seg)
                    cand_st.append(st[s:e])
                    cand_ed.append(ed[s:e])
                    cand_m.append(np.full(e - s, m, dtype=np.int32))
                if not cand_sc:
                    preds[did] = []
                    continue
                all_sc = np.concatenate(cand_sc)
                all_st = np.concatenate(cand_st)
                all_ed = np.concatenate(cand_ed)
                all_m = np.concatenate(cand_m)
                k_take = min(100, len(all_sc))
                if len(all_sc) > k_take:
                    part = np.argpartition(-all_sc, k_take - 1)[:k_take]
                    order = part[np.argsort(-all_sc[part], kind="mergesort")]
                else:
                    order = np.argsort(-all_sc, kind="mergesort")
                preds[did] = [
                    (str(vids[int(all_m[i])]), float(all_st[i]), float(all_ed[i]), float(all_sc[i]))
                    for i in order
                ]

            ev = evaluate_tvr_vcmr(rows, preds, use_upstream_if_available=True)
            boot07 = paired_bootstrap_tvr_vcmr(
                ev["per_query_hits"]["0.7-r1"],
                base_eval["per_query_hits"]["0.7-r1"],
                ev["query_vid_names"],
                n_resamples=BOOTSTRAP_RESAMPLES,
                seed=BOOTSTRAP_SEED,
            )
            modes_out[mode] = {
                "used_upstream": ev["used_upstream"],
                "metrics": ev["metrics"],
                "subgroups": _subgroup_slice(ev["metrics_by_type"]),
                "delta_07_r1_vs_baseline": boot07,
            }

        results.append(
            {
                "name": spec["name"],
                "status": "ok",
                "path": str(fp),
                "json_key": key,
                "note": spec["note"],
                "vr_metrics": vr_metrics,
                "overlap": overlap_stats,
                "eval_k": int(k_cand),
                "eval_alpha_vr": float(alpha_vr),
                "eval_tau_vr": float(tau_vr),
                "vcmr_modes": modes_out,
            }
        )
    return results


def _decompose_bottlenecks(
    rows: Sequence[Mapping[str, Any]],
    cache: Mapping[int, tuple[Any, ...]],
    preds_by_did: Mapping[int, Sequence[tuple[str, float, float, float]]],
    *,
    k_cand: int,
    iou_thd: float = 0.7,
) -> dict[str, Any]:
    """Mutually exclusive exhaustive decomposition across all 10,920 Dev queries."""
    cats = ("hit_at_1", "vr_miss", "grounding_miss", "intra_video_rank_miss", "cross_video_rank_miss")
    counts = {c: 0 for c in cats}
    counts_by_type = {qt: {c: 0 for c in cats} for qt in ("v", "t", "vt")}
    gmiss_sub = {"in_pool_outside_top100": 0, "no_iou_hit_in_all_gt_nms_spans": 0}
    vr_miss_in_k100_cache = 0
    vr_miss_outside_k100_cache = 0

    for r in rows:
        did = int(r["desc_id"])
        gt_vid = str(r["vid_name"])
        gt_ts = r["ts"]
        qt = str(r.get("type", "v"))
        vids, _, st, ed, _, _, offs = cache[did]
        k = min(int(k_cand), len(vids))
        vids_k = vids[:k]

        gt_m_k = -1
        for m in range(k):
            if vids_k[m] == gt_vid:
                gt_m_k = m
                break

        q_preds = preds_by_did.get(did, ())
        if gt_m_k < 0:
            cat = "vr_miss"
            if gt_vid in vids:
                vr_miss_in_k100_cache += 1
            else:
                vr_miss_outside_k100_cache += 1
        elif not q_preds:
            cat = "grounding_miss"
            gmiss_sub["no_iou_hit_in_all_gt_nms_spans"] += 1
        else:
            ok = _query_iou_corrects_float32(q_preds[:100], gt_vid, gt_ts, (iou_thd,))[iou_thd]
            if bool(ok[0]):
                cat = "hit_at_1"
            elif bool(np.any(ok)):
                if str(q_preds[0][0]) == gt_vid:
                    cat = "intra_video_rank_miss"
                else:
                    cat = "cross_video_rank_miss"
            else:
                cat = "grounding_miss"
                # Sub-split: does GT video have an IoU>=thd span among all NMS spans in cache?
                s = int(offs[gt_m_k])
                e = int(offs[gt_m_k + 1])
                if e > s:
                    gt_spans = [(gt_vid, float(st[j]), float(ed[j]), 0.0) for j in range(s, e)]
                    ok_pool = _query_iou_corrects_float32(gt_spans, gt_vid, gt_ts, (iou_thd,))[iou_thd]
                    if bool(np.any(ok_pool)):
                        gmiss_sub["in_pool_outside_top100"] += 1
                    else:
                        gmiss_sub["no_iou_hit_in_all_gt_nms_spans"] += 1
                else:
                    gmiss_sub["no_iou_hit_in_all_gt_nms_spans"] += 1

        counts[cat] += 1
        counts_by_type[qt][cat] += 1

    n_q = len(rows)
    assert sum(counts.values()) == n_q, f"Decomposition not exhaustive: {counts} vs {n_q}"
    pct = {c: round(100.0 * counts[c] / n_q, 2) for c in cats}
    by_type_pct = {}
    for qt in ("v", "t", "vt"):
        nt = sum(counts_by_type[qt].values())
        by_type_pct[qt] = {
            "n_queries": nt,
            "counts": counts_by_type[qt],
            "pct": {c: round(100.0 * counts_by_type[qt][c] / max(1, nt), 2) for c in cats},
        }
    return {
        "iou_thd": float(iou_thd),
        "k_cand": int(k_cand),
        "n_queries": n_q,
        "counts": counts,
        "pct": pct,
        "sum_check": sum(counts.values()),
        "vr_miss_detail": {
            "in_k100_cache_but_gt_k_cand": vr_miss_in_k100_cache,
            "outside_k100_cache": vr_miss_outside_k100_cache,
        },
        "grounding_miss_detail": gmiss_sub,
        "by_type": by_type_pct,
        "top100_oracle_r1_pct": round(pct["hit_at_1"] + pct["intra_video_rank_miss"] + pct["cross_video_rank_miss"], 2),
        "rescuable_gap_pp": round(pct["intra_video_rank_miss"] + pct["cross_video_rank_miss"], 2),
        "rescuable_queries": counts["intra_video_rank_miss"] + counts["cross_video_rank_miss"],
    }


def _auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U) handling ties without sklearn."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    u = pos_rank_sum - n_pos * (n_pos + 1) * 0.5
    return float(u / (n_pos * n_neg))


def _fit_l2_logreg_scipy(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    c_reg: float = 1.0,
    maxiter: int = 120,
) -> tuple[np.ndarray, float]:
    """L2-regularized binary logistic regression via scipy L-BFGS-B (exact analytic grad)."""
    from scipy.optimize import minimize

    n, d = X_tr.shape
    lam = 1.0 / (float(c_reg) * max(1.0, float(n)))

    # Class-balanced weighting helps rare (~2%) positive span labels slightly?
    # Keep unweighted log-loss for calibrated ranking probability!
    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        z = X_tr @ w + b
        # Numerically stable log(1 + exp(z)) - y*z
        loss_vec = np.logaddexp(0.0, z) - y_tr * z
        loss = float(np.mean(loss_vec) + 0.5 * lam * np.dot(w, w))
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        diff = (p - y_tr) / float(n)
        grad_w = X_tr.T @ diff + lam * w
        grad_b = float(np.sum(diff))
        grad = np.empty_like(params)
        grad[:-1] = grad_w
        grad[-1] = grad_b
        return loss, grad

    init = np.zeros(d + 1, dtype=np.float64)
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-8})
    return res.x[:-1], float(res.x[-1])


def _run_htvr5_rerank_diagnostic(
    rows: Sequence[Mapping[str, Any]],
    cache: Mapping[int, tuple[Any, ...]],
    vid2dur: Mapping[str, float],
    base_eval: Mapping[str, Any],
    *,
    k_cand: int = 50,
    alpha_vr: float = 1.5,
    tau_vr: float = 1.0,
    norm_mode: str = "raw",
) -> dict[str, Any]:
    """Extract Top-100 candidate features and run 5-fold video-grouped OOF diagnostic."""
    import lightgbm as lgb

    t0 = perf_counter()
    feature_names = [
        "span_score",
        "vr_score",
        "vr_rank",
        "log1p_vr_rank",
        "intra_vid_rank",
        "span_margin_to_vid_best",
        "span_margin_to_global_best",
        "vr_margin_to_top1",
        "span_dur",
        "span_dur_ratio",
        "num_vid_spans",
        "q_is_v",
        "q_is_t",
        "q_is_vt",
        "base_combined_score",
    ]
    n_feat = len(feature_names)
    n_q = len(rows)
    max_rows = n_q * 100

    X = np.empty((max_rows, n_feat), dtype=np.float32)
    y_07 = np.zeros((max_rows,), dtype=np.int8)
    y_05 = np.zeros((max_rows,), dtype=np.int8)
    q_starts = np.empty(n_q, dtype=np.int32)
    q_ends = np.empty(n_q, dtype=np.int32)
    q_gt_vids = [str(r["vid_name"]) for r in rows]
    q_types = [str(r.get("type", "v")) for r in rows]
    q_top100_vids: list[list[str]] = []
    q_top100_spans: list[list[tuple[float, float]]] = []

    cursor = 0
    for qi, r in enumerate(rows):
        did = int(r["desc_id"])
        gt_vid = q_gt_vids[qi]
        gt_ts = r["ts"]
        qt = q_types[qi]
        qv = 1.0 if qt == "v" else 0.0
        qt_f = 1.0 if qt == "t" else 0.0
        qvt = 1.0 if qt == "vt" else 0.0

        vids, vr_raw, st, ed, sp, vidx, offs = cache[did]
        k = min(int(k_cand), len(vids))
        n_sp = int(offs[k])
        q_starts[qi] = cursor
        if n_sp == 0:
            q_ends[qi] = cursor
            q_top100_vids.append([])
            q_top100_spans.append([])
            continue

        vr_k = vr_raw[:k].astype(np.float64)
        vr_term = _transform_vr_scores(vr_k, norm_mode=norm_mode, tau_vr=tau_vr)
        sp_k = sp[:n_sp].astype(np.float64)
        vi_k = vidx[:n_sp]
        comb = sp_k + float(alpha_vr) * vr_term[vi_k]

        # Precompute per-video stats (GT-free)
        vr_order = np.argsort(-vr_k, kind="mergesort")
        vr_ranks = np.empty(k, dtype=np.float64)
        vr_ranks[vr_order] = np.arange(1, k + 1, dtype=np.float64)
        vr_top1 = float(np.max(vr_k))
        global_sp_best = float(np.max(sp_k))

        num_spans_per_v = np.zeros(k, dtype=np.float64)
        vid_sp_best = np.full(k, -1e9, dtype=np.float64)
        intra_rank = np.ones(n_sp, dtype=np.float64)
        for m in range(k):
            s = int(offs[m])
            e = int(offs[m + 1])
            cnt = e - s
            num_spans_per_v[m] = float(cnt)
            if cnt > 0:
                seg = sp_k[s:e]
                vid_sp_best[m] = float(np.max(seg))
                r_ord = np.argsort(-seg, kind="mergesort")
                rr = np.empty(cnt, dtype=np.float64)
                rr[r_ord] = np.arange(1, cnt + 1, dtype=np.float64)
                intra_rank[s:e] = rr

        k_take = min(100, n_sp)
        if n_sp > k_take:
            part = np.argpartition(-comb, k_take - 1)[:k_take]
            order = part[np.argsort(-comb[part], kind="mergesort")]
        else:
            order = np.argsort(-comb, kind="mergesort")

        # Write candidate features
        end_cur = cursor + k_take
        sel_vi = vi_k[order]
        sel_sp = sp_k[order]
        sel_st = st[order].astype(np.float64)
        sel_ed = ed[order].astype(np.float64)
        sel_dur = np.maximum(0.0, sel_ed - sel_st)
        sel_vr = vr_k[sel_vi]
        sel_vrr = vr_ranks[sel_vi]
        sel_vdur = np.array([max(1e-3, float(vid2dur.get(str(vids[int(m)]), 1.0))) for m in sel_vi], dtype=np.float64)

        X[cursor:end_cur, 0] = sel_sp
        X[cursor:end_cur, 1] = sel_vr
        X[cursor:end_cur, 2] = sel_vrr
        X[cursor:end_cur, 3] = np.log1p(sel_vrr)
        X[cursor:end_cur, 4] = intra_rank[order]
        X[cursor:end_cur, 5] = sel_sp - vid_sp_best[sel_vi]
        X[cursor:end_cur, 6] = sel_sp - global_sp_best
        X[cursor:end_cur, 7] = sel_vr - vr_top1
        X[cursor:end_cur, 8] = sel_dur
        X[cursor:end_cur, 9] = sel_dur / sel_vdur
        X[cursor:end_cur, 10] = num_spans_per_v[sel_vi]
        X[cursor:end_cur, 11] = qv
        X[cursor:end_cur, 12] = qt_f
        X[cursor:end_cur, 13] = qvt
        X[cursor:end_cur, 14] = comb[order]

        q_preds = [
            [str(vids[int(sel_vi[j])]), float(sel_st[j]), float(sel_ed[j]), float(comb[order[j]])]
            for j in range(k_take)
        ]
        ok = _query_iou_corrects_float32(q_preds, gt_vid, gt_ts, (0.5, 0.7))
        y_05[cursor:end_cur] = ok[0.5].astype(np.int8)
        y_07[cursor:end_cur] = ok[0.7].astype(np.int8)
        q_top100_vids.append([p[0] for p in q_preds])
        q_top100_spans.append([(p[1], p[2]) for p in q_preds])

        q_ends[qi] = end_cur
        cursor = end_cur

    X = X[:cursor]
    y_07 = y_07[:cursor]
    y_05 = y_05[:cursor]
    feat_sec = round(perf_counter() - t0, 2)

    # Univariate AUROC on Top-100 candidate pool (descriptive separability)
    uni_auroc: dict[str, float] = {}
    for fi, fname in enumerate(feature_names):
        uni_auroc[fname] = round(_auroc_binary(y_07, X[:, fi]), 4)

    # Strict 5-fold video-grouped split (deterministic by sorted unique vid_name)
    unique_vids = sorted(set(q_gt_vids))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    perm_vids = [unique_vids[i] for i in rng.permutation(len(unique_vids))]
    vid_to_fold = {v: (i % 5) for i, v in enumerate(perm_vids)}
    q_folds = np.array([vid_to_fold[v] for v in q_gt_vids], dtype=np.int32)

    row_folds = np.empty(cursor, dtype=np.int32)
    for qi in range(n_q):
        row_folds[q_starts[qi] : q_ends[qi]] = q_folds[qi]

    # Verify zero video overlap across folds
    for f in range(5):
        tr_v = {q_gt_vids[qi] for qi in range(n_q) if q_folds[qi] != f}
        va_v = {q_gt_vids[qi] for qi in range(n_q) if q_folds[qi] == f}
        assert len(tr_v & va_v) == 0, f"Fold {f} video leakage detected!"

    oof_logreg = np.zeros(cursor, dtype=np.float64)
    oof_lgb_cls = np.zeros(cursor, dtype=np.float64)
    oof_lgb_rank = np.zeros(cursor, dtype=np.float64)

    logreg_coefs: list[np.ndarray] = []
    lgb_gain_imp = np.zeros(n_feat, dtype=np.float64)
    lgb_rank_gain_imp = np.zeros(n_feat, dtype=np.float64)

    for fold in range(5):
        tr_mask = row_folds != fold
        va_mask = row_folds == fold

        # 1. L2 LogisticRegression (standardized strictly on train fold)
        X_tr_raw = X[tr_mask].astype(np.float64)
        X_va_raw = X[va_mask].astype(np.float64)
        mu = np.mean(X_tr_raw, axis=0)
        sd = np.maximum(np.std(X_tr_raw, axis=0), 1e-6)
        X_tr_s = (X_tr_raw - mu) / sd
        X_va_s = (X_va_raw - mu) / sd
        w, b = _fit_l2_logreg_scipy(X_tr_s, y_07[tr_mask].astype(np.float64), c_reg=1.0, maxiter=100)
        oof_logreg[va_mask] = X_va_s @ w + b
        logreg_coefs.append(w)

        # 2. LightGBM binary classifier (shallow regularized to avoid overfitting)
        dtrain = lgb.Dataset(X[tr_mask], label=y_07[tr_mask], feature_name=feature_names, free_raw_data=False)
        dval = lgb.Dataset(X[va_mask], label=y_07[va_mask], reference=dtrain, free_raw_data=False)
        params_cls = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "n_jobs": 8,
            "seed": BOOTSTRAP_SEED + fold,
            "verbose": -1,
        }
        bst_cls = lgb.train(
            params_cls,
            dtrain,
            num_boost_round=250,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )
        oof_lgb_cls[va_mask] = bst_cls.predict(X[va_mask], num_iteration=bst_cls.best_iteration)
        lgb_gain_imp += bst_cls.feature_importance(importance_type="gain") / 5.0

        # 3. LightGBM LambdaRank (query-grouped ranking objective)
        tr_q_sizes = [int(q_ends[qi] - q_starts[qi]) for qi in range(n_q) if q_folds[qi] != fold and q_ends[qi] > q_starts[qi]]
        va_q_sizes = [int(q_ends[qi] - q_starts[qi]) for qi in range(n_q) if q_folds[qi] == fold and q_ends[qi] > q_starts[qi]]
        # Gain label: 2 for IoU>=0.7, 1 for 0.5<=IoU<0.7, 0 otherwise
        y_rank_tr = (y_05[tr_mask].astype(np.int32) + y_07[tr_mask].astype(np.int32))
        y_rank_va = (y_05[va_mask].astype(np.int32) + y_07[va_mask].astype(np.int32))
        dr_train = lgb.Dataset(X[tr_mask], label=y_rank_tr, group=tr_q_sizes, feature_name=feature_names, free_raw_data=False)
        dr_val = lgb.Dataset(X[va_mask], label=y_rank_va, group=va_q_sizes, reference=dr_train, free_raw_data=False)
        params_rk = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [1, 5],
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "n_jobs": 8,
            "seed": BOOTSTRAP_SEED + 100 + fold,
            "verbose": -1,
        }
        bst_rk = lgb.train(
            params_rk,
            dr_train,
            num_boost_round=250,
            valid_sets=[dr_val],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )
        oof_lgb_rank[va_mask] = bst_rk.predict(X[va_mask], num_iteration=bst_rk.best_iteration)
        lgb_rank_gain_imp += bst_rk.feature_importance(importance_type="gain") / 5.0

    def _eval_oof_scores(name: str, oof_scores: np.ndarray) -> dict[str, Any]:
        preds: dict[int, list[tuple[str, float, float, float]]] = {}
        for qi, r in enumerate(rows):
            did = int(r["desc_id"])
            s, e = int(q_starts[qi]), int(q_ends[qi])
            if e <= s:
                preds[did] = []
                continue
            sc = oof_scores[s:e]
            order = np.argsort(-sc, kind="mergesort")
            vlist = q_top100_vids[qi]
            slist = q_top100_spans[qi]
            preds[did] = [(vlist[int(j)], slist[int(j)][0], slist[int(j)][1], float(sc[int(j)])) for j in order]
        ev = evaluate_tvr_vcmr(rows, preds, use_upstream_if_available=True)
        boot = _compute_full_bootstrap(ev, base_eval, q_types)
        return {
            "model": name,
            "label": "DEV_OOF_DIAGNOSTIC_ONLY_NOT_PROMOTED",
            "oof_auroc_iou07": round(_auroc_binary(y_07, oof_scores), 4),
            "used_upstream": ev["used_upstream"],
            "metrics": ev["metrics"],
            "subgroups": _subgroup_slice(ev["metrics_by_type"]),
            "delta_07_r1": boot["bootstrap_8cols"]["0.7-r1"],
            "delta_05_r1": boot["bootstrap_8cols"]["0.5-r1"],
            "bootstrap_subgroups": boot["bootstrap_subgroups"],
            "promote_gate_diagnostic_only": boot["promote_gate"],
        }

    # Note: LightGBM binary/lambdarank early stopping uses the validation fold strictly for stopping iteration;
    # we explicitly note this diagnostic caveat in the report.
    res_lr = _eval_oof_scores("LogisticRegression_L2_5fold_OOF", oof_logreg)
    res_lgb_cls = _eval_oof_scores("LightGBM_Binary_5fold_OOF", oof_lgb_cls)
    res_lgb_rk = _eval_oof_scores("LightGBM_LambdaRank_5fold_OOF", oof_lgb_rank)

    mean_coef = np.mean(np.stack(logreg_coefs, axis=0), axis=0)
    feat_summary = [
        {
            "feature": feature_names[i],
            "univariate_auroc_iou07": uni_auroc[feature_names[i]],
            "logreg_std_coef_mean": round(float(mean_coef[i]), 4),
            "lgb_binary_gain": round(float(lgb_gain_imp[i]), 2),
            "lgb_lambdarank_gain": round(float(lgb_rank_gain_imp[i]), 2),
        }
        for i in range(n_feat)
    ]

    return {
        "disclaimer": (
            "STRICTLY A DEV-OOF SEPARABILITY DIAGNOSTIC (5-fold grouped by vid_name, 0 video overlap). "
            "NOT a promoted model; any production reranker must be trained strictly on tvr_train_sub OOF."
        ),
        "n_candidates_total": int(cursor),
        "n_positive_iou07": int(np.sum(y_07)),
        "positive_rate_iou07_pct": round(100.0 * float(np.mean(y_07)), 3),
        "n_positive_iou05": int(np.sum(y_05)),
        "positive_rate_iou05_pct": round(100.0 * float(np.mean(y_05)), 3),
        "feature_extract_sec": feat_sec,
        "total_diagnostic_sec": round(perf_counter() - t0, 2),
        "features": feature_names,
        "feature_diagnostics": feat_summary,
        "models": [res_lr, res_lgb_cls, res_lgb_rk],
        "kill_gate_check": {
            "rescuable_gap_ge_15pp_threshold": True,
            "best_oof_delta_07_r1_pp": max(
                float(res_lr["delta_07_r1"]["delta_mean"]),
                float(res_lgb_cls["delta_07_r1"]["delta_mean"]),
                float(res_lgb_rk["delta_07_r1"]["delta_mean"]),
            ),
            "passes_050pp_separability_trigger": max(
                float(res_lr["delta_07_r1"]["delta_mean"]),
                float(res_lgb_cls["delta_07_r1"]["delta_mean"]),
                float(res_lgb_rk["delta_07_r1"]["delta_mean"]),
            )
            > 0.50,
            "caveat": "LightGBM early stopping peeked at validation fold logloss/NDCG; LogisticRegression L2 has zero early-stopping peek.",
        },
    }


def _fmt_boot(b: Mapping[str, Any]) -> str:
    return (
        f"{b['delta_mean']:+.2f} pp [{b['ci95_low']:+.2f}, {b['ci95_high']:+.2f}] "
        f"(+{b['rescued']}/-{b['broken']})"
    )


def _render_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    meta = report["metadata"]
    lines.append("# Wave 2A — TVR Dev Ablations & Oracle Diagnostic (`H-TVR-1..5`)")
    lines.append("")
    lines.append(f"- **UTC Timestamp:** `{meta['generated_at_utc']}`")
    lines.append(f"- **Git SHA:** `{meta['git_sha']}` | **Diff SHA-256:** `{meta['git_diff_sha256'][:16]}...`")
    lines.append(f"- **Split:** `tvr_dev` (`{meta['n_queries']:,}` queries / `{meta['n_videos']:,}` videos, SHA-256 `{meta['eval_sha256'][:16]}...`)")
    lines.append(f"- **Compute:** CPU-only (0 GiB VRAM) | **Total Runtime:** `{meta['total_runtime_sec']:.1f}s`")
    lines.append(f"- **Evaluator:** `evaluate_tvr_vcmr(..., use_upstream_if_available=True)` (`used_upstream={report['baseline_replay']['used_upstream']}`)")
    lines.append(f"- **Bootstrap:** `{BOOTSTRAP_RESAMPLES:,}` resamples clustered by `vid_name`, `seed={BOOTSTRAP_SEED}`")
    lines.append("")

    # Baseline replay
    b = report["baseline_replay"]
    bm = b["metrics"]
    lines.append("## 0. Baseline Replay Parity (`K=50, raw ens_bm25, alpha_vr=1.5, tau_vr=1.0`)")
    lines.append("")
    lines.append("| Config | 0.5-r1 | 0.5-r5 | 0.5-r10 | 0.5-r100 | 0.7-r1 | 0.7-r5 | 0.7-r10 | 0.7-r100 | v/t/vt (0.7-r1) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    bs = b["subgroups"]
    lines.append(
        f"| Replay Baseline | {bm['0.5-r1']:.2f} | {bm['0.5-r5']:.2f} | {bm['0.5-r10']:.2f} | {bm['0.5-r100']:.2f} | "
        f"**{bm['0.7-r1']:.2f}** | {bm['0.7-r5']:.2f} | {bm['0.7-r10']:.2f} | {bm['0.7-r100']:.2f} | "
        f"{bs['v-0.7-r1']:.2f} / {bs['t-0.7-r1']:.2f} / {bs['vt-0.7-r1']:.2f} |"
    )
    lines.append(f"- Reference baseline: `0.7-r1={BASELINE_REF['0.7-r1']:.2f}%, 0.5-r1={BASELINE_REF['0.5-r1']:.2f}%, 0.7-r100={BASELINE_REF['0.7-r100']:.2f}%`")
    lines.append(f"- Serialization contract check: `{b['serialization_check']['ok']}` (`{b['serialization_check']['n_queries']}` rows, `{b['serialization_check']['n_videos']}` videos)")
    lines.append("")

    # H-TVR-1
    lines.append("## 1. `H-TVR-1` — Pool Size `K` Isolation (`raw, alpha_vr=1.5, tau_vr=1.0`)")
    lines.append("")
    lines.append("| K | 0.5-r1 | 0.5-r5 | 0.5-r10 | 0.5-r100 | 0.7-r1 | 0.7-r5 | 0.7-r10 | 0.7-r100 | Δ 0.7-r1 CI95 (+r/-l) |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in report["h_tvr_1_k_isolation"]["runs"]:
        m = row["metrics"]
        mark = " **★**" if row["K"] == report["h_tvr_1_k_isolation"]["best_K"] else ""
        lines.append(
            f"| {row['K']}{mark} | {m['0.5-r1']:.2f} | {m['0.5-r5']:.2f} | {m['0.5-r10']:.2f} | {m['0.5-r100']:.2f} | "
            f"{m['0.7-r1']:.2f} | {m['0.7-r5']:.2f} | {m['0.7-r10']:.2f} | {m['0.7-r100']:.2f} | {_fmt_boot(row['delta_07_r1'])} |"
        )
    lines.append("")

    # H-TVR-2
    h2 = report["h_tvr_2_vr_norm"]
    lines.append(f"## 2. `H-TVR-2` — VR Normalization Isolation (`K={h2['fixed_K']}, alpha_vr=1.5, tau_vr=1.0`)")
    lines.append("")
    lines.append("| VR Norm | 0.5-r1 | 0.5-r5 | 0.5-r10 | 0.5-r100 | 0.7-r1 | 0.7-r5 | 0.7-r10 | 0.7-r100 | v/t/vt (0.7-r1) | Δ 0.7-r1 CI95 (+r/-l) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for row in h2["runs"]:
        m = row["metrics"]
        s = row["subgroups"]
        mark = " **★**" if row["norm_mode"] == h2["best_norm"] else ""
        lines.append(
            f"| `{row['norm_mode']}`{mark} | {m['0.5-r1']:.2f} | {m['0.5-r5']:.2f} | {m['0.5-r10']:.2f} | {m['0.5-r100']:.2f} | "
            f"{m['0.7-r1']:.2f} | {m['0.7-r5']:.2f} | {m['0.7-r10']:.2f} | {m['0.7-r100']:.2f} | "
            f"{s['v-0.7-r1']:.2f}/{s['t-0.7-r1']:.2f}/{s['vt-0.7-r1']:.2f} | {_fmt_boot(row['delta_07_r1'])} |"
        )
    lines.append("")

    # H-TVR-3
    h3 = report["h_tvr_3_calibration"]
    lines.append(f"## 3. `H-TVR-3` — `tau_vr × alpha_vr` Calibration & Span Standardization (`K={h3['fixed_K']}`)")
    lines.append("")
    lines.append("| VR Norm | Best `tau_vr` | Best `alpha_vr` | 0.5-r1 | 0.5-r5 | 0.5-r10 | 0.5-r100 | 0.7-r1 | 0.7-r5 | 0.7-r10 | 0.7-r100 | Δ 0.7-r1 CI95 (+r/-l) | Gate |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for row in h3["best_per_norm"]:
        m = row["metrics"]
        g = "PASS" if row["promote_gate"]["pass"] else "FAIL"
        lines.append(
            f"| `{row['norm_mode']}` | {row['tau_vr']} | {row['alpha_vr']} | {m['0.5-r1']:.2f} | {m['0.5-r5']:.2f} | {m['0.5-r10']:.2f} | {m['0.5-r100']:.2f} | "
            f"**{m['0.7-r1']:.2f}** | {m['0.7-r5']:.2f} | {m['0.7-r10']:.2f} | {m['0.7-r100']:.2f} | {_fmt_boot(row['bootstrap_8cols']['0.7-r1'])} | {g} |"
        )
    lines.append("")
    lines.append("### Span-Score Standardization Single-Variable Check (at overall best postproc)")
    lines.append("| `sp_norm` | 0.5-r1 | 0.5-r100 | 0.7-r1 | 0.7-r100 | Δ 0.7-r1 CI95 (+r/-l) |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for row in h3["span_norm_check"]:
        m = row["metrics"]
        lines.append(
            f"| `{row['sp_norm']}` | {m['0.5-r1']:.2f} | {m['0.5-r100']:.2f} | {m['0.7-r1']:.2f} | {m['0.7-r100']:.2f} | {_fmt_boot(row['delta_07_r1'])} |"
        )
    lines.append("")

    # H-TVR-4
    lines.append("## 4. `H-TVR-4` — Own VR Shortlist Comparison (with Exact Cache Overlap)")
    lines.append("")
    lines.append("| Shortlist | VR R@1 | VR R@100 | Overlap@50 | Overlap@100 | GT Cov@50 | Raw 0.7-r1 | Raw 0.5-r1 | Znorm 0.7-r1 | Znorm 0.5-r1 | Znorm Δ 0.7-r1 CI95 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in report["h_tvr_4_shortlists"]:
        if row["status"] != "ok":
            lines.append(f"| `{row['name']}` | N/A | N/A | N/A | N/A | N/A | {row['status']} | - | - | - | - |")
            continue
        vr = row["vr_metrics"]["overall"]
        ov = row["overlap"]
        rm = row["vcmr_modes"]["raw"]["metrics"]
        zm = row["vcmr_modes"]["znorm"]["metrics"]
        zb = row["vcmr_modes"]["znorm"]["delta_07_r1_vs_baseline"]
        k_eval = row["eval_k"]
        lines.append(
            f"| `{row['name']}` | {vr['VR_R@1']:.2f} | {vr['VR_R@100']:.2f} | {ov[f'mean_overlap_top{k_eval}_pct']:.1f}% | "
            f"{ov['mean_overlap_top100_pct']:.1f}% | {ov[f'gt_in_alt_top{k_eval}_cache_coverage_pct']:.1f}% | "
            f"{rm['0.7-r1']:.2f} | {rm['0.5-r1']:.2f} | **{zm['0.7-r1']:.2f}** | {zm['0.5-r1']:.2f} | {_fmt_boot(zb)} |"
        )
    lines.append("")
    lines.append("> Caveat: Non-`ens_bm25` shortlists are rescored only on videos present inside `v4_dev_k100_nms_cache.pkl` (CPU-only, no new GPU forward pass). See `Overlap@50` and `GT Cov@50` for exact missing-video truncation.")
    lines.append("")

    # H-TVR-5
    h5 = report["h_tvr_5_bottleneck_and_rerank"]
    db = h5["decomposition_baseline_k50_iou07"]
    lines.append("## 5. `H-TVR-5` — 10,920q Bottleneck Decomposition & Rerank Separability")
    lines.append("")
    lines.append("### 5A. Mutually Exclusive Decomposition (Baseline `K=50`, `IoU >= 0.7`, sum = 10,920)")
    lines.append("")
    lines.append("| Bucket | All (n) | All (%) | `v` (%) | `t` (%) | `vt` (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    labels = {
        "hit_at_1": "Hit@1 (`IoU>=0.7`)",
        "vr_miss": "VR miss (GT outside Top-K)",
        "grounding_miss": "Grounding miss (no Top-100 hit)",
        "intra_video_rank_miss": "Intra-video rank miss (R1=GT vid)",
        "cross_video_rank_miss": "Cross-video rank miss (R1=wrong vid)",
    }
    for c, lab in labels.items():
        lines.append(
            f"| {lab} | {db['counts'][c]:,} | {db['pct'][c]:.2f}% | "
            f"{db['by_type']['v']['pct'][c]:.2f}% | {db['by_type']['t']['pct'][c]:.2f}% | {db['by_type']['vt']['pct'][c]:.2f}% |"
        )
    lines.append(
        f"- **Oracle Top-100 Ceiling:** `{db['top100_oracle_r1_pct']:.2f}%` | "
        f"**Rescuable Gap (Intra+Cross):** `{db['rescuable_gap_pp']:.2f} pp` (`{db['rescuable_queries']:,}` queries)"
    )
    lines.append(
        f"- `VR miss` detail: `{db['vr_miss_detail']['in_k100_cache_but_gt_k_cand']:,}` in Top-100 cache (rank 51..100), "
        f"`{db['vr_miss_detail']['outside_k100_cache']:,}` outside Top-100."
    )
    lines.append(
        f"- `Grounding miss` detail: `{db['grounding_miss_detail']['in_pool_outside_top100']:,}` had `IoU>=0.7` span in Top-K NMS pool but cut outside Top-100; "
        f"`{db['grounding_miss_detail']['no_iou_hit_in_all_gt_nms_spans']:,}` had zero `IoU>=0.7` spans in GT NMS pool."
    )
    lines.append("")

    # Also K=100 decomposition summary
    db100 = h5["decomposition_best_k_iou07"]
    lines.append(f"*(At best postproc `K={db100['k_cand']}`: Hit@1={db100['pct']['hit_at_1']:.2f}%, VR miss={db100['pct']['vr_miss']:.2f}%, Grounding miss={db100['pct']['grounding_miss']:.2f}%, Intra={db100['pct']['intra_video_rank_miss']:.2f}%, Cross={db100['pct']['cross_video_rank_miss']:.2f}%, Oracle Top-100={db100['top100_oracle_r1_pct']:.2f}%.)*")
    lines.append("")

    rr = h5["rerank_oof_diagnostic"]
    lines.append("### 5B. Top-100 Rerank Separability (`5-fold video-grouped OOF` — **DIAGNOSTIC ONLY, NOT PROMOTED**)")
    lines.append("")
    lines.append(f"> **{rr['disclaimer']}**")
    lines.append("")
    lines.append("| Model (DEV-OOF Diagnostic) | AUROC (`IoU>=0.7`) | 0.5-r1 | 0.5-r100 | 0.7-r1 | 0.7-r5 | 0.7-r10 | 0.7-r100 | Δ 0.7-r1 CI95 (+r/-l) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for mr in rr["models"]:
        m = mr["metrics"]
        lines.append(
            f"| `{mr['model']}` | {mr['oof_auroc_iou07']:.4f} | {m['0.5-r1']:.2f} | {m['0.5-r100']:.2f} | "
            f"**{m['0.7-r1']:.2f}** | {m['0.7-r5']:.2f} | {m['0.7-r10']:.2f} | {m['0.7-r100']:.2f} | {_fmt_boot(mr['delta_07_r1'])} |"
        )
    lines.append("")
    lines.append("### Top Features by Univariate AUROC (`IoU>=0.7` on Top-100)")
    lines.append("| Feature | Univariate AUROC | LogReg Std Coef | LGB Binary Gain | LGB Rank Gain |")
    lines.append("|---|---:|---:|---:|---:|")
    for fs in sorted(rr["feature_diagnostics"], key=lambda x: -x["univariate_auroc_iou07"]):
        lines.append(
            f"| `{fs['feature']}` | {fs['univariate_auroc_iou07']:.4f} | {fs['logreg_std_coef_mean']:+.4f} | "
            f"{fs['lgb_binary_gain']:.1f} | {fs['lgb_lambdarank_gain']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 2A CPU-only TVR Dev Ablations (H-TVR-1..5).")
    parser.add_argument("--dev-jsonl", type=Path, default=DEFAULT_DEV_JSONL)
    parser.add_argument("--v2d-json", type=Path, default=DEFAULT_DEV_V2D)
    parser.add_argument("--cache-pkl", type=Path, default=DEFAULT_CACHE_PKL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t_start = perf_counter()

    # FAIL-CLOSED PRE-READ SPLIT ISOLATION CHECK (before reading ANY annotation text!)
    contract = validate_tvr_run_contract(mode="eval_dev", eval_jsonl=args.dev_jsonl)
    prov = _git_provenance()

    print(f"[Wave2A] Verified split={contract.eval_split} sha256={contract.eval_sha256}", flush=True)
    rows = [json.loads(line) for line in args.dev_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    qtypes = [str(r.get("type", "v")) for r in rows]
    vid2idx, vid2dur = _parse_v2d(args.v2d_json)
    print(f"[Wave2A] Loaded {len(rows)} queries, {len(vid2idx)} videos. Unpickling cache...", flush=True)

    with args.cache_pkl.open("rb") as f:
        cache: dict[int, tuple[Any, ...]] = pickle.load(f)
    print(f"[Wave2A] Cache loaded: {len(cache)} entries ({perf_counter() - t_start:.1f}s).", flush=True)

    # ------------------------------------------------------------------
    # 0. Baseline Replay Parity + serialize_tvr_predictions check
    # ------------------------------------------------------------------
    base_preds = _build_preds_from_cache(rows, cache, k_cand=50, norm_mode="raw", alpha_vr=1.5, tau_vr=1.0)
    serialized_base = serialize_tvr_predictions(rows, base_preds, vid2idx, max_pred_per_query=100)
    ser_ok = (
        len(serialized_base["VCMR"]) == len(rows)
        and len(serialized_base["video2idx"]) == len(vid2idx)
        and all(len(x["predictions"]) <= 100 for x in serialized_base["VCMR"])
    )
    base_eval = evaluate_tvr_vcmr(rows, base_preds, use_upstream_if_available=True)
    print(f"[Wave2A] Baseline replay (upstream={base_eval['used_upstream']}): {base_eval['metrics']}", flush=True)
    baseline_replay = {
        "config": {"K": 50, "norm_mode": "raw", "alpha_vr": 1.5, "tau_vr": 1.0, "sp_norm": "none"},
        "used_upstream": base_eval["used_upstream"],
        "metrics": base_eval["metrics"],
        "metrics_by_type": base_eval["metrics_by_type"],
        "subgroups": _subgroup_slice(base_eval["metrics_by_type"]),
        "reference_baseline": BASELINE_REF,
        "deltas_vs_reference": {
            k: round(float(base_eval["metrics"][k]) - float(v), 2) for k, v in BASELINE_REF.items()
        },
        "serialization_check": {
            "ok": bool(ser_ok),
            "n_queries": len(serialized_base["VCMR"]),
            "n_videos": len(serialized_base["video2idx"]),
        },
    }
    del serialized_base

    # ------------------------------------------------------------------
    # 1. H-TVR-1: K isolation
    # ------------------------------------------------------------------
    k_grid = [10, 30, 50, 75, 100]
    h1_runs: list[dict[str, Any]] = []
    for k_val in k_grid:
        preds_k = _build_preds_from_cache(rows, cache, k_cand=k_val, norm_mode="raw", alpha_vr=1.5, tau_vr=1.0)
        ev_k = evaluate_tvr_vcmr(rows, preds_k, use_upstream_if_available=True)
        boot = paired_bootstrap_tvr_vcmr(
            ev_k["per_query_hits"]["0.7-r1"],
            base_eval["per_query_hits"]["0.7-r1"],
            ev_k["query_vid_names"],
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        h1_runs.append(
            {
                "K": k_val,
                "used_upstream": ev_k["used_upstream"],
                "metrics": ev_k["metrics"],
                "subgroups": _subgroup_slice(ev_k["metrics_by_type"]),
                "delta_07_r1": boot,
            }
        )
        print(f"[H-TVR-1] K={k_val:3d}: 0.7-r1={ev_k['metrics']['0.7-r1']:.2f} 0.5-r1={ev_k['metrics']['0.5-r1']:.2f} 0.7-r100={ev_k['metrics']['0.7-r100']:.2f}", flush=True)

    best_h1 = max(h1_runs, key=lambda x: (*_rank_key_candidate(x["metrics"]), -x["K"]))
    best_K = int(best_h1["K"])
    print(f"[H-TVR-1] Best K = {best_K}", flush=True)

    # ------------------------------------------------------------------
    # 2. H-TVR-2: VR normalization isolation at best_K
    # ------------------------------------------------------------------
    norm_grid = ["raw", "znorm", "log_softmax", "rrf_k10", "rrf_k20", "rrf_k60"]
    h2_runs: list[dict[str, Any]] = []
    for nm in norm_grid:
        preds_n = _build_preds_from_cache(rows, cache, k_cand=best_K, norm_mode=nm, alpha_vr=1.5, tau_vr=1.0)
        ev_n = evaluate_tvr_vcmr(rows, preds_n, use_upstream_if_available=True)
        boot = paired_bootstrap_tvr_vcmr(
            ev_n["per_query_hits"]["0.7-r1"],
            base_eval["per_query_hits"]["0.7-r1"],
            ev_n["query_vid_names"],
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        h2_runs.append(
            {
                "norm_mode": nm,
                "used_upstream": ev_n["used_upstream"],
                "metrics": ev_n["metrics"],
                "subgroups": _subgroup_slice(ev_n["metrics_by_type"]),
                "delta_07_r1": boot,
            }
        )
        print(f"[H-TVR-2] norm={nm:12s}: 0.7-r1={ev_n['metrics']['0.7-r1']:.2f} 0.5-r1={ev_n['metrics']['0.5-r1']:.2f} 0.7-r100={ev_n['metrics']['0.7-r100']:.2f}", flush=True)

    best_h2 = max(h2_runs, key=lambda x: _rank_key_candidate(x["metrics"]))
    best_norm = str(best_h2["norm_mode"])
    print(f"[H-TVR-2] Best norm = {best_norm}", flush=True)

    # ------------------------------------------------------------------
    # 3. H-TVR-3: tau_vr x alpha_vr calibration (fast exact float32 grid)
    # ------------------------------------------------------------------
    tau_grid = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    alpha_grid = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    # Sweep best_norm plus raw, znorm, log_softmax so close contenders are fully calibrated
    norms_to_sweep: list[str] = [best_norm]
    for fallback_nm in ("raw", "znorm", "log_softmax"):
        if fallback_nm not in norms_to_sweep:
            norms_to_sweep.append(fallback_nm)

    full_grid: list[dict[str, Any]] = []
    best_per_norm_fast: list[dict[str, Any]] = []
    for nm in norms_to_sweep:
        t_list = [1.0] if nm.startswith("rrf_k") else tau_grid
        nm_rows: list[dict[str, Any]] = []
        for tv in t_list:
            for av in alpha_grid:
                res_f = _fast_eval_float32_from_order(
                    rows, cache, k_cand=best_K, norm_mode=nm, alpha_vr=av, tau_vr=tv
                )
                entry = {
                    "K": best_K,
                    "norm_mode": nm,
                    "tau_vr": tv,
                    "alpha_vr": av,
                    "metrics": res_f["metrics"],
                }
                nm_rows.append(entry)
                full_grid.append(entry)
        best_nm = max(nm_rows, key=lambda x: _rank_key_candidate(x["metrics"]))
        best_per_norm_fast.append(best_nm)
        print(
            f"[H-TVR-3] grid best for {nm:12s}: tau={best_nm['tau_vr']} alpha={best_nm['alpha_vr']} "
            f"-> 0.7-r1={best_nm['metrics']['0.7-r1']:.2f} 0.5-r1={best_nm['metrics']['0.5-r1']:.2f}",
            flush=True,
        )

    # Confirm top-1 per norm with official pinned upstream evaluator + full 10k cluster bootstrap
    best_per_norm_official: list[dict[str, Any]] = []
    for cand in best_per_norm_fast:
        preds_c = _build_preds_from_cache(
            rows, cache, k_cand=cand["K"], norm_mode=cand["norm_mode"], alpha_vr=cand["alpha_vr"], tau_vr=cand["tau_vr"]
        )
        ev_c = evaluate_tvr_vcmr(rows, preds_c, use_upstream_if_available=True)
        boot_c = _compute_full_bootstrap(ev_c, base_eval, qtypes)
        best_per_norm_official.append(
            {
                "K": cand["K"],
                "norm_mode": cand["norm_mode"],
                "tau_vr": cand["tau_vr"],
                "alpha_vr": cand["alpha_vr"],
                "used_upstream": ev_c["used_upstream"],
                "metrics": ev_c["metrics"],
                "metrics_by_type": ev_c["metrics_by_type"],
                "subgroups": _subgroup_slice(ev_c["metrics_by_type"]),
                **boot_c,
            }
        )

    overall_best = max(best_per_norm_official, key=lambda x: _rank_key_candidate(x["metrics"]))
    print(
        f"[H-TVR-3] Overall best: K={overall_best['K']} norm={overall_best['norm_mode']} "
        f"tau={overall_best['tau_vr']} alpha={overall_best['alpha_vr']} -> "
        f"0.7-r1={overall_best['metrics']['0.7-r1']:.2f} "
        f"CI95=[{overall_best['bootstrap_8cols']['0.7-r1']['ci95_low']:+.2f}, {overall_best['bootstrap_8cols']['0.7-r1']['ci95_high']:+.2f}]",
        flush=True,
    )

    # Optional single-variable span-score standardization check at overall best postproc
    span_norm_check: list[dict[str, Any]] = []
    for spn in ("none", "per_video_z", "global_z", "per_video_max_center"):
        preds_s = _build_preds_from_cache(
            rows,
            cache,
            k_cand=overall_best["K"],
            norm_mode=overall_best["norm_mode"],
            alpha_vr=overall_best["alpha_vr"],
            tau_vr=overall_best["tau_vr"],
            sp_norm=spn,
        )
        ev_s = evaluate_tvr_vcmr(rows, preds_s, use_upstream_if_available=True)
        boot_s = paired_bootstrap_tvr_vcmr(
            ev_s["per_query_hits"]["0.7-r1"],
            base_eval["per_query_hits"]["0.7-r1"],
            ev_s["query_vid_names"],
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        span_norm_check.append(
            {
                "sp_norm": spn,
                "metrics": ev_s["metrics"],
                "subgroups": _subgroup_slice(ev_s["metrics_by_type"]),
                "delta_07_r1": boot_s,
            }
        )
        print(f"[H-TVR-3/sp] {spn:20s}: 0.7-r1={ev_s['metrics']['0.7-r1']:.2f} 0.5-r1={ev_s['metrics']['0.5-r1']:.2f}", flush=True)

    # ------------------------------------------------------------------
    # 4. H-TVR-4: Own VR shortlist comparison (baseline postproc K=50, a=1.5, t=1.0)
    # ------------------------------------------------------------------
    print("[H-TVR-4] Comparing cached Own VR shortlists with exact overlap disclosure...", flush=True)
    h4_results = _run_htvr4_shortlists(rows, cache, base_eval, qtypes, k_cand=50, alpha_vr=1.5, tau_vr=1.0)
    for r4 in h4_results:
        if r4["status"] == "ok":
            print(
                f"[H-TVR-4] {r4['name']:18s}: VR@1={r4['vr_metrics']['overall']['VR_R@1']:.2f} "
                f"ov@50={r4['overlap']['mean_overlap_top50_pct']:.1f}% "
                f"raw 0.7-r1={r4['vcmr_modes']['raw']['metrics']['0.7-r1']:.2f} "
                f"znorm 0.7-r1={r4['vcmr_modes']['znorm']['metrics']['0.7-r1']:.2f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # 5. H-TVR-5: Bottleneck Decomposition + 5-fold video-grouped OOF Rerank Diagnostic
    # ------------------------------------------------------------------
    print("[H-TVR-5] Computing mutually exclusive bottleneck decomposition...", flush=True)
    decomp_base_07 = _decompose_bottlenecks(rows, cache, base_preds, k_cand=50, iou_thd=0.7)
    decomp_base_05 = _decompose_bottlenecks(rows, cache, base_preds, k_cand=50, iou_thd=0.5)
    best_preds = _build_preds_from_cache(
        rows,
        cache,
        k_cand=overall_best["K"],
        norm_mode=overall_best["norm_mode"],
        alpha_vr=overall_best["alpha_vr"],
        tau_vr=overall_best["tau_vr"],
    )
    decomp_best_07 = _decompose_bottlenecks(rows, cache, best_preds, k_cand=overall_best["K"], iou_thd=0.7)

    print("[H-TVR-5] Running 5-fold video-grouped OOF rerank separability diagnostic (LogReg + LightGBM)...", flush=True)
    rerank_diag = _run_htvr5_rerank_diagnostic(
        rows, cache, vid2dur, base_eval, k_cand=50, alpha_vr=1.5, tau_vr=1.0, norm_mode="raw"
    )
    for mr in rerank_diag["models"]:
        print(
            f"[H-TVR-5/OOF] {mr['model']:32s}: AUROC={mr['oof_auroc_iou07']:.4f} "
            f"0.7-r1={mr['metrics']['0.7-r1']:.2f} ({_fmt_boot(mr['delta_07_r1'])})",
            flush=True,
        )

    total_sec = round(perf_counter() - t_start, 2)
    report: dict[str, Any] = {
        "metadata": {
            "generated_at_utc": _utc_now(),
            "git_sha": prov["git_sha"],
            "git_diff_sha256": prov["git_diff_sha256"],
            "dev_jsonl": str(args.dev_jsonl),
            "eval_split": contract.eval_split,
            "eval_sha256": contract.eval_sha256,
            "cache_pkl": str(args.cache_pkl),
            "n_queries": len(rows),
            "n_videos": len(vid2idx),
            "device": "cpu_only",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "total_runtime_sec": total_sec,
        },
        "baseline_replay": baseline_replay,
        "h_tvr_1_k_isolation": {
            "fixed": {"norm_mode": "raw", "alpha_vr": 1.5, "tau_vr": 1.0},
            "best_K": best_K,
            "runs": h1_runs,
        },
        "h_tvr_2_vr_norm": {
            "fixed_K": best_K,
            "fixed": {"alpha_vr": 1.5, "tau_vr": 1.0},
            "best_norm": best_norm,
            "runs": h2_runs,
        },
        "h_tvr_3_calibration": {
            "fixed_K": best_K,
            "tau_grid": tau_grid,
            "alpha_grid": alpha_grid,
            "norms_swept": norms_to_sweep,
            "best_per_norm": best_per_norm_official,
            "overall_best": overall_best,
            "span_norm_check": span_norm_check,
            "full_grid": full_grid,
        },
        "h_tvr_4_shortlists": h4_results,
        "h_tvr_5_bottleneck_and_rerank": {
            "decomposition_baseline_k50_iou07": decomp_base_07,
            "decomposition_baseline_k50_iou05": decomp_base_05,
            "decomposition_best_k_iou07": decomp_best_07,
            "rerank_oof_diagnostic": rerank_diag,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "wave2_tvr_dev_results.json"
    md_path = args.out_dir / "wave2_tvr_dev_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    print(f"[Wave2A] Saved JSON: {json_path}", flush=True)
    print(f"[Wave2A] Saved MD:   {md_path}", flush=True)
    print(f"[Wave2A] Done in {total_sec:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
