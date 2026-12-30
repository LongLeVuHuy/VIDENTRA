"""Wave 2A VPRG Dev Isolated Ablations (H-VPRG-1, H-VPRG-2, H-VPRG-3).

Strictly adheres to Zero-Leakage & Single-Variable Ablation rules:
- Calls `assert_not_locked_val2_manifest` BEFORE reading manifest JSON labels.
- Imports pure scoring/grounding helpers read-only from `scripts/eval_vprg_benchmark.py`.
- Never modifies pinned benchmark scripts or `work/external_benchmarks/vprg_dev/baselines/`.
- Runs ONE model/phase on GPU per anchor (peak VRAM <= 2.0 GiB), unloads cleanly,
  and executes all isolated ablations on CPU with exact mathematical parity.
- Zero double-rerank in all H-VPRG-2 arms (`rerank_passes` in {0, 1}).
- Writes v2.0.0 UTC receipt, full JSON, and concise Markdown report atomically.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import eval_vprg_benchmark as _pinned  # noqa: E402
from videntra.benchmarks.vprg_cache import (  # noqa: E402
    VPRG_RECEIPT_SCHEMA_VERSION,
    assert_not_locked_val2_manifest,
    compute_checkpoints_sha256,
    compute_combined_code_sha256,
    write_json_atomic,
)
from videntra.evaluation.vprg_evaluator import (  # noqa: E402
    compute_bounding_iou,
    evaluate_vprg,
    paired_bootstrap_vprg,
)
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder  # noqa: E402
from videntra.runtime.checkpointing import atomic_write_text  # noqa: E402

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_MANIFEST = _pinned.DEFAULT_MANIFEST
DEFAULT_TUNE_FEAT_DIR = _pinned.DEFAULT_TUNE_FEAT_DIR
DEFAULT_BASELINES_DIR = _pinned.DEFAULT_OUT_DIR
DEFAULT_OUT_DIR = REPO_ROOT / "work/experiments/wave2_vprg_dev_20261221"
EVALUATOR_VERSION = f"vprg_strict_1p_t2v_{VPRG_RECEIPT_SCHEMA_VERSION}"

OFFICIAL_CELLS: tuple[str, ...] = (
    "R@10_IoU0.3",
    "R@10_IoU0.5",
    "R@10_IoU0.7",
    "R@100_IoU0.3",
    "R@100_IoU0.5",
    "R@100_IoU0.7",
)
VR_CELLS: tuple[str, ...] = ("VR_R@1", "VR_R@5", "VR_R@10", "VR_R@100")
RERANK_WEIGHT_GRID: tuple[float, ...] = (0.15, 0.25, 0.35, 0.50, 0.70)
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261214


def _git_provenance() -> dict[str, Any]:
    def _run(cmd: list[str]) -> str:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        return proc.stdout if proc.returncode == 0 else ""

    head_sha = _run(["git", "rev-parse", "HEAD"]).strip()
    diff_text = _run(["git", "diff", "HEAD"])
    diff_sha = hashlib.sha256(diff_text.encode("utf-8", errors="replace")).hexdigest()
    return {
        "git_sha": head_sha,
        "git_diff_sha256": diff_sha,
        "git_dirty": bool(diff_text.strip()),
    }


def _query_nvidia_smi_used_mib() -> float | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return float(proc.stdout.strip().splitlines()[0].strip())
    except OSError:
        return None


def _rank_matrix(sim_matrix: np.ndarray, gallery_ids: Sequence[str]) -> tuple[dict[str, list[tuple[str, float]]], list[list[str]]]:
    ranked_by_qid: dict[str, list[tuple[str, float]]] = {}
    topk_by_q: list[list[str]] = []
    for qi in range(sim_matrix.shape[0]):
        opaque_qid = f"q_{qi:04d}"
        order = sorted(range(len(gallery_ids)), key=lambda gi: (-float(sim_matrix[qi, gi]), gallery_ids[gi]))
        ranked_by_qid[opaque_qid] = [(gallery_ids[gi], float(sim_matrix[qi, gi])) for gi in order]
        topk_by_q.append([gallery_ids[gi] for gi in order[:100]])
    return ranked_by_qid, topk_by_q


def _compute_vr_from_ranked(ranked_by_q: Mapping[str, Sequence[tuple[str, float]]], q_true_vids: Sequence[str]) -> dict[str, float]:
    n_q = max(1, len(q_true_vids))
    return {
        f"VR_R@{k}": round(
            100.0 * sum(1 for qv in q_true_vids if any(v == qv for v, _ in ranked_by_q[qv][:k])) / n_q,
            4,
        )
        for k in (1, 5, 10, 100)
    }


def _eval_arm(
    *,
    arm_id: str,
    gt_records: Sequence[Mapping[str, Any]],
    q_true_vids: Sequence[str],
    opaque_qids: Sequence[str],
    ranked_by_opaque_qid: Mapping[str, Sequence[tuple[str, float]]],
    preds_by_q: Sequence[Mapping[str, Sequence[tuple[float, float]]]],
    gallery_ids: Sequence[str],
    sim_matrix_override: np.ndarray | None = None,
    check_perm_invariance: bool = False,
) -> dict[str, Any]:
    """Evaluate strictly under `strict_1p_t2v` using opaque-to-gold mapping inside evaluator only."""
    ranked_videos_by_q = {
        qv: list(ranked_by_opaque_qid[oq]) for oq, qv in zip(opaque_qids, q_true_vids)
    }
    proposals_by_query = {
        qv: [(float(s), float(e)) for s, e in preds_by_q[qi].get(qv, ())]
        for qi, qv in enumerate(q_true_vids)
    }
    if sim_matrix_override is not None:
        ev = evaluate_vprg(
            gt_records,
            similarity_matrix=sim_matrix_override,
            query_video_ids=q_true_vids,
            gallery_video_ids=gallery_ids,
            proposals_by_query=proposals_by_query,
            mode="strict_1p_t2v",
            iou_thresholds=(0.3, 0.5, 0.7),
            recall_cutoffs=(1, 5, 10, 100),
        )
        vr = _pinned._compute_vr_metrics(sim_matrix_override, q_true_vids, gallery_ids)
    else:
        ev = evaluate_vprg(
            gt_records,
            ranked_videos_by_query=ranked_videos_by_q,
            proposals_by_query=proposals_by_query,
            mode="strict_1p_t2v",
            iou_thresholds=(0.3, 0.5, 0.7),
            recall_cutoffs=(1, 5, 10, 100),
        )
        vr = _compute_vr_from_ranked(ranked_videos_by_q, q_true_vids)

    perm_exact = None
    if check_perm_invariance and sim_matrix_override is not None:
        rng = random.Random(BOOTSTRAP_SEED)
        q_perm = list(range(len(q_true_vids)))
        g_perm = list(range(len(gallery_ids)))
        rng.shuffle(q_perm)
        rng.shuffle(g_perm)
        ev_perm = evaluate_vprg(
            [gt_records[i] for i in q_perm],
            similarity_matrix=sim_matrix_override[np.ix_(q_perm, g_perm)],
            query_video_ids=[q_true_vids[i] for i in q_perm],
            gallery_video_ids=[gallery_ids[j] for j in g_perm],
            proposals_by_query=proposals_by_query,
            mode="strict_1p_t2v",
            iou_thresholds=(0.3, 0.5, 0.7),
            recall_cutoffs=(1, 5, 10, 100),
        )
        perm_exact = bool(ev_perm["metrics"] == ev["metrics"])
        assert perm_exact, f"Permutation invariance failed for {arm_id}"

    return {
        "arm_id": arm_id,
        "metrics": ev["metrics"],
        "official_6": {k: ev["metrics"][k] for k in OFFICIAL_CELLS},
        "vr": vr,
        "per_sentence_hits": ev["per_sentence_hits"],
        "sentence_video_ids": ev["sentence_video_ids"],
        "total_sentences": ev["total_sentences"],
        "permutation_invariance_passed": perm_exact,
    }


def _bootstrap_vs_ref(cand_ev: Mapping[str, Any], ref_ev: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    sv = cand_ev["sentence_video_ids"]
    for key in ("R@10_IoU0.5", "R@10_IoU0.7", "R@100_IoU0.5", "R@1_IoU0.5"):
        out[key] = paired_bootstrap_vprg(
            cand_ev["per_sentence_hits"][key],
            ref_ev["per_sentence_hits"][key],
            sv,
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
    return out


def _kill_gate_eval(
    cand_ev: Mapping[str, Any],
    ctrl_ev: Mapping[str, Any],
    boot_vs_ctrl: Mapping[str, Any],
) -> dict[str, Any]:
    ci_lo_r10_05 = float(boot_vs_ctrl["R@10_IoU0.5"]["ci95_low"])
    d_r100_05 = round(float(cand_ev["metrics"]["R@100_IoU0.5"] - ctrl_ev["metrics"]["R@100_IoU0.5"]), 4)
    d_r10_07 = round(float(cand_ev["metrics"]["R@10_IoU0.7"] - ctrl_ev["metrics"]["R@10_IoU0.7"]), 4)
    keep = (ci_lo_r10_05 > 0.0) and (d_r100_05 >= -0.30) and (d_r10_07 >= 0.0)
    return {
        "decision": "KEEP" if keep else "REJECT_OR_NEUTRAL",
        "ci95_low_R@10_IoU0.5_gt_0": bool(ci_lo_r10_05 > 0.0),
        "delta_R@100_IoU0.5_pp": d_r100_05,
        "R@100_IoU0.5_drop_le_0.30pp": bool(d_r100_05 >= -0.30),
        "delta_R@10_IoU0.7_pp": d_r10_07,
        "R@10_IoU0.7_non_regressing": bool(d_r10_07 >= 0.0),
    }


def _compute_boundary_diagnostic(
    manifest: Mapping[str, Any],
    props_by_vid: Mapping[str, Sequence[Sequence[float]]],
    label: str,
) -> dict[str, Any]:
    ds, de, ds_norm, de_norm, ratios, ious = [], [], [], [], [], []
    over_exp = 0
    under_exp = 0
    exact_len = 0
    missing = 0
    near_03_05_over = near_03_05_under = 0
    near_05_07_over = near_05_07_under = 0
    bucket_gt07 = bucket_05_07 = bucket_03_05 = bucket_le03 = 0
    # Also strict pre-registered half-open near-miss buckets [0.3, 0.5) and [0.5, 0.7)
    nm_03_05_ge = nm_05_07_ge = 0

    for q in manifest["queries"]:
        vid = str(q["video_id"])
        spans = props_by_vid.get(vid, ())
        for si, (gs, ge) in enumerate(q["timestamps"]):
            gs_f, ge_f = float(gs), float(ge)
            gl = max(1e-6, ge_f - gs_f)
            if si >= len(spans):
                missing += 1
                continue
            ps_f, pe_f = float(spans[si][0]), float(spans[si][1])
            pl = max(1e-6, pe_f - ps_f)
            ds.append(ps_f - gs_f)
            de.append(pe_f - ge_f)
            ds_norm.append((ps_f - gs_f) / gl)
            de_norm.append((pe_f - ge_f) / gl)
            r = pl / gl
            ratios.append(r)
            iou = compute_bounding_iou((ps_f, pe_f), (gs_f, ge_f))
            ious.append(iou)
            if pl > gl:
                over_exp += 1
            elif pl < gl:
                under_exp += 1
            else:
                exact_len += 1

            if iou > 0.7:
                bucket_gt07 += 1
            elif iou > 0.5:
                bucket_05_07 += 1
            elif iou > 0.3:
                bucket_03_05 += 1
            else:
                bucket_le03 += 1

            if 0.3 <= iou < 0.5:
                nm_03_05_ge += 1
                if r > 1.0:
                    near_03_05_over += 1
                elif r < 1.0:
                    near_03_05_under += 1
            elif 0.5 <= iou < 0.7:
                nm_05_07_ge += 1
                if r > 1.0:
                    near_05_07_over += 1
                elif r < 1.0:
                    near_05_07_under += 1

    n = max(1, len(ious))
    return {
        "label": label,
        "n_evaluated": len(ious),
        "n_missing": missing,
        "start_err_sec": {
            "mean": round(float(np.mean(ds)), 4),
            "median": round(float(np.median(ds)), 4),
            "std": round(float(np.std(ds)), 4),
        },
        "end_err_sec": {
            "mean": round(float(np.mean(de)), 4),
            "median": round(float(np.median(de)), 4),
            "std": round(float(np.std(de)), 4),
        },
        "start_err_norm": {
            "mean": round(float(np.mean(ds_norm)), 4),
            "median": round(float(np.median(ds_norm)), 4),
        },
        "end_err_norm": {
            "mean": round(float(np.mean(de_norm)), 4),
            "median": round(float(np.median(de_norm)), 4),
        },
        "length_ratio": {
            "mean": round(float(np.mean(ratios)), 4),
            "median": round(float(np.median(ratios)), 4),
            "p25": round(float(np.percentile(ratios, 25)), 4),
            "p75": round(float(np.percentile(ratios, 75)), 4),
        },
        "over_expansion_count": over_exp,
        "over_expansion_pct": round(100.0 * over_exp / n, 2),
        "under_expansion_count": under_exp,
        "under_expansion_pct": round(100.0 * under_exp / n, 2),
        "exact_len_count": exact_len,
        "mean_iou_when_gt_in_top100": round(float(np.mean(ious)), 4),
        "strict_buckets": {
            "IoU_gt_0.7": {"count": bucket_gt07, "pct": round(100.0 * bucket_gt07 / n, 2)},
            "0.5_lt_IoU_le_0.7": {"count": bucket_05_07, "pct": round(100.0 * bucket_05_07 / n, 2)},
            "0.3_lt_IoU_le_0.5": {"count": bucket_03_05, "pct": round(100.0 * bucket_03_05 / n, 2)},
            "IoU_le_0.3": {"count": bucket_le03, "pct": round(100.0 * bucket_le03 / n, 2)},
        },
        "near_miss_half_open": {
            "0.3_le_IoU_lt_0.5": {
                "count": nm_03_05_ge,
                "pct": round(100.0 * nm_03_05_ge / n, 2),
                "over_exp": near_03_05_over,
                "under_exp": near_03_05_under,
            },
            "0.5_le_IoU_lt_0.7": {
                "count": nm_05_07_ge,
                "pct": round(100.0 * nm_05_07_ge / n, 2),
                "over_exp": near_05_07_over,
                "under_exp": near_05_07_under,
            },
        },
    }


def _apply_trim_to_preds(
    preds_by_q: Sequence[Mapping[str, Sequence[tuple[float, float]]]],
    topk_by_q: Sequence[Sequence[str]],
    gallery_feats: Mapping[str, Mapping[str, Any]],
    *,
    f_st: float,
    f_ed: float,
    min_span_sec: float = 0.5,
) -> tuple[list[dict[str, list[tuple[float, float]]]], dict[str, int]]:
    out: list[dict[str, list[tuple[float, float]]]] = []
    valid = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}
    for qi, q_map in enumerate(preds_by_q):
        new_map: dict[str, list[tuple[float, float]]] = {}
        for r_idx, vid in enumerate(topk_by_q[qi]):
            dur_v = float(gallery_feats[vid]["duration_sec"])
            trimmed: list[tuple[float, float]] = []
            prev_s = 0.0
            for s0, e0 in q_map[vid]:
                w = max(0.0, float(e0) - float(s0))
                ns = min(dur_v - min_span_sec, max(prev_s, float(s0) + f_st * w))
                ne = max(ns + min_span_sec, min(dur_v, float(e0) - f_ed * w))
                trimmed.append((ns, ne))
                prev_s = ns
                ok = int(0.0 <= ns < ne <= dur_v + 1e-2 and np.isfinite(ns) and np.isfinite(ne))
                valid["K100_total"] += 1
                valid["K100_valid"] += ok
                if r_idx < 10:
                    valid["K10_total"] += 1
                    valid["K10_valid"] += ok
            new_map[vid] = trimmed
        out.append(new_map)
    return out, valid


def _apply_soft_h3_t1_to_preds(
    preds_by_q: Sequence[Mapping[str, Sequence[tuple[float, float]]]],
    signals_by_q: Sequence[Mapping[str, tuple[np.ndarray | None, np.ndarray | None]]],
    topk_by_q: Sequence[Sequence[str]],
    gallery_feats: Mapping[str, Mapping[str, Any]],
    *,
    window_radius: int,
    temp: float,
    local_alpha: float,
) -> tuple[list[dict[str, list[tuple[float, float]]]], dict[str, int]]:
    out: list[dict[str, list[tuple[float, float]]]] = []
    valid = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}
    for qi, q_map in enumerate(preds_by_q):
        new_map: dict[str, list[tuple[float, float]]] = {}
        q_sigs = signals_by_q[qi]
        for r_idx, vid in enumerate(topk_by_q[qi]):
            fd = gallery_feats[vid]
            dur_v = float(fd["duration_sec"])
            ps_pe = q_sigs.get(vid, (None, None))
            ps = ps_pe[0].astype(np.float32) if ps_pe[0] is not None else None
            pe = ps_pe[1].astype(np.float32) if ps_pe[1] is not None else None
            tight = _pinned.tighten_boundaries_h3_t1(
                q_map[vid],
                ps,
                pe,
                fd["pts_sec"],
                dur_v,
                window_radius=window_radius,
                temp=temp,
                local_alpha=local_alpha,
            )
            new_map[vid] = tight
            for ns, ne in tight:
                ok = int(0.0 <= ns < ne <= dur_v + 1e-2 and np.isfinite(ns) and np.isfinite(ne))
                valid["K100_total"] += 1
                valid["K100_valid"] += ok
                if r_idx < 10:
                    valid["K10_total"] += 1
                    valid["K10_valid"] += ok
        out.append(new_map)
    return out, valid


def _infer_anchor_once(
    anchor_mode: str,
    blinded_queries: Sequence[Mapping[str, Any]],
    gallery_ids: Sequence[str],
    gallery_feats: Mapping[str, dict[str, Any]],
    text_embs: Mapping[str, dict[str, np.ndarray]],
    topk_raw_by_q: Sequence[Sequence[str]],
    topk_ds_by_q: Sequence[Sequence[str]],
    *,
    device: str,
    batch_videos: int = 50,
    keep_signals: bool = True,
) -> dict[str, Any]:
    """Load VPG grounder ONCE, infer raw Top-100 (exact baseline batching) + extra DS videos, unload cleanly."""
    spec = _pinned.resolve_mode_spec(anchor_mode)
    backbones: tuple[str, ...] = tuple(spec["backbones"])
    grounder_dir: Path = spec["grounder_dir"]
    assert grounder_dir is not None

    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = perf_counter()

    grounder = JointVPGTransformerGrounder.from_dir(grounder_dir, device=device)

    preds_by_q: list[dict[str, list[tuple[float, float]]]] = []
    match_scores_map_by_q: list[dict[str, float]] = []
    signals_by_q: list[dict[str, tuple[np.ndarray | None, np.ndarray | None]]] = []
    raw_valid = {"K10_total": 0, "K10_valid": 0, "K100_total": 0, "K100_valid": 0}
    extra_count = 0

    for qi, q in enumerate(blinded_queries):
        sents = [str(s).strip() for s in q["sentences"]]
        k_ev = len(sents)
        c_embs = {b: np.stack([text_embs[b][s] for s in sents], axis=0) for b in backbones}
        cids = [f"e{i}" for i in range(k_ev)]
        rels = ["start"] + ["before"] * max(0, k_ev - 1)

        raw_cands = list(topk_raw_by_q[qi])
        raw_set = set(raw_cands)
        extra_cands = [v for v in topk_ds_by_q[qi] if v not in raw_set]
        extra_count += len(extra_cands)

        q_map: dict[str, list[tuple[float, float]]] = {}
        q_ms: dict[str, float] = {}
        q_sigs: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}

        def _run_cands(cands_list: Sequence[str], *, is_raw: bool) -> None:
            for st in range(0, len(cands_list), batch_videos):
                sub_vids = list(cands_list[st : st + batch_videos])
                items = [
                    {
                        "timestamps_sec": gallery_feats[vid]["pts_sec"],
                        "duration_sec": gallery_feats[vid]["duration_sec"],
                        "frame_embeddings_by_backbone": {b: gallery_feats[vid][b] for b in backbones},
                        "frame_ordinals": gallery_feats[vid]["ordinals"].tolist(),
                    }
                    for vid in sub_vids
                ]
                batch_out = grounder.localize_batch_with_signals(
                    items,
                    c_embs,
                    clause_ids=cids,
                    clause_texts=sents,
                    relations_to_prev=rels,
                )
                for local_i, (vid, (res, vid_match, _)) in enumerate(zip(sub_vids, batch_out)):
                    r_idx = st + local_i
                    dur = float(gallery_feats[vid]["duration_sec"])
                    spans = [(round(float(sp.start_sec), 4), round(float(sp.end_sec), 4)) for sp in res.spans]
                    q_map[vid] = spans
                    q_ms[vid] = float(vid_match)
                    if keep_signals and local_i < len(grounder.last_batch_event_signals):
                        s_dict = grounder.last_batch_event_signals[local_i]
                        ps = s_dict.get("p_start_global")
                        pe = s_dict.get("p_end_global")
                        q_sigs[vid] = (
                            np.asarray(ps, dtype=np.float16) if ps is not None else None,
                            np.asarray(pe, dtype=np.float16) if pe is not None else None,
                        )
                    if is_raw:
                        for st_s, en_s in spans:
                            ok = int(0.0 <= st_s < en_s <= dur + 1e-2 and np.isfinite(st_s) and np.isfinite(en_s))
                            raw_valid["K100_total"] += 1
                            raw_valid["K100_valid"] += ok
                            if r_idx < 10:
                                raw_valid["K10_total"] += 1
                                raw_valid["K10_valid"] += ok

        _run_cands(raw_cands, is_raw=True)
        if extra_cands:
            _run_cands(extra_cands, is_raw=False)

        preds_by_q.append(q_map)
        match_scores_map_by_q.append(q_ms)
        signals_by_q.append(q_sigs)
        if (qi + 1) % 100 == 0 or (qi + 1) == len(blinded_queries):
            print(f"  [{anchor_mode}] localized {qi + 1}/{len(blinded_queries)} queries (extra_ds_vids={extra_count})", flush=True)

    if is_cuda:
        torch.cuda.synchronize()
    elapsed_sec = perf_counter() - t0
    peak_alloc = round(torch.cuda.max_memory_allocated() / (2**20), 2) if is_cuda else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (2**20), 2) if is_cuda else 0.0

    grounder = None
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    post_alloc = round(torch.cuda.memory_allocated() / (2**20), 2) if is_cuda else 0.0
    post_res = round(torch.cuda.memory_reserved() / (2**20), 2) if is_cuda else 0.0
    post_smi = _query_nvidia_smi_used_mib() if is_cuda else 0.0

    return {
        "anchor_mode": anchor_mode,
        "backbones": list(backbones),
        "grounder_dir": str(grounder_dir.relative_to(REPO_ROOT).as_posix()),
        "checkpoints_sha256": compute_checkpoints_sha256(grounder_dir),
        "preds_by_q": preds_by_q,
        "match_scores_map_by_q": match_scores_map_by_q,
        "signals_by_q": signals_by_q,
        "raw_valid_span_counts": raw_valid,
        "extra_ds_videos_localized": extra_count,
        "elapsed_sec": round(elapsed_sec, 3),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "post_unload_torch_allocated_mib": post_alloc,
        "post_unload_torch_reserved_mib": post_res,
        "post_unload_nvidia_smi_mib": post_smi,
    }


def _strip_hits(ev_dict: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "arm_id": ev_dict["arm_id"],
        "metrics": ev_dict["metrics"],
        "official_6": ev_dict["official_6"],
        "vr": ev_dict["vr"],
        "total_sentences": ev_dict["total_sentences"],
        "permutation_invariance_passed": ev_dict["permutation_invariance_passed"],
    }


def _pick_best_rw(rw_results: Mapping[float, Mapping[str, Any]]) -> float:
    def _key(w: float) -> tuple[float, float, float, float]:
        ev = rw_results[w]["eval"]
        return (
            float(ev["metrics"]["R@10_IoU0.5"]),
            float(ev["metrics"]["R@10_IoU0.7"]),
            float(ev["vr"]["VR_R@10"]),
            -float(w),
        )

    return max(rw_results.keys(), key=_key)


def _run_anchor_ablations(
    anchor_mode: str,
    *,
    manifest: Mapping[str, Any],
    gt_records: Sequence[Mapping[str, Any]],
    q_true_vids: Sequence[str],
    blinded_queries: Sequence[Mapping[str, Any]],
    opaque_qids: Sequence[str],
    gallery_ids: Sequence[str],
    gallery_feats: Mapping[str, dict[str, Any]],
    text_embs: Mapping[str, dict[str, np.ndarray]],
    baselines_dir: Path,
    device: str,
    run_h3: bool,
    run_h3_grid: bool,
) -> dict[str, Any]:
    print(f"\n=== Running Anchor: {anchor_mode} ===", flush=True)
    spec = _pinned.resolve_mode_spec(anchor_mode)
    backbones = tuple(spec["backbones"])
    ret_mode = str(spec["ret_mode"])

    sim_raw = _pinned.compute_paragraph_similarity_matrix(
        blinded_queries, gallery_ids, gallery_feats, text_embs, backbones, retrieval_mode=ret_mode
    )
    sim_ds = _pinned.apply_dual_softmax_and_qbnorm(sim_raw)
    ranked_raw, topk_raw = _rank_matrix(sim_raw, gallery_ids)
    ranked_ds, topk_ds = _rank_matrix(sim_ds, gallery_ids)

    inf = _infer_anchor_once(
        anchor_mode,
        blinded_queries,
        gallery_ids,
        gallery_feats,
        text_embs,
        topk_raw,
        topk_ds,
        device=device,
        keep_signals=run_h3,
    )
    preds_by_q = inf["preds_by_q"]
    ms_map_by_q = inf["match_scores_map_by_q"]
    signals_by_q = inf["signals_by_q"]

    def _ms_list(topk_list: Sequence[Sequence[str]]) -> list[list[tuple[str, float]]]:
        return [[(v, ms_map_by_q[qi][v]) for v in topk_list[qi]] for qi in range(len(opaque_qids))]

    ms_raw = _ms_list(topk_raw)
    ms_ds = _ms_list(topk_ds)

    arms_eval: dict[str, dict[str, Any]] = {}
    arms_meta: dict[str, dict[str, Any]] = {}

    # 1. Control (raw, DS=False, rw=0.0)
    ctrl_ev = _eval_arm(
        arm_id=f"{anchor_mode}__control",
        gt_records=gt_records,
        q_true_vids=q_true_vids,
        opaque_qids=opaque_qids,
        ranked_by_opaque_qid=ranked_raw,
        preds_by_q=preds_by_q,
        gallery_ids=gallery_ids,
        sim_matrix_override=sim_raw,
        check_perm_invariance=True,
    )
    arms_eval["control"] = ctrl_ev
    arms_meta["control"] = {"use_dual_softmax": False, "rerank_weight": 0.0, "rerank_passes": 0, "h3": None}

    # Check reproduction against frozen baseline eval.json (read-only)
    repro: dict[str, Any] = {}
    base_eval_p = baselines_dir / anchor_mode / "eval.json"
    if base_eval_p.is_file():
        old = json.loads(base_eval_p.read_text(encoding="utf-8"))
        old_m = old["vprg_metrics_strict_1p_t2v"]
        repro["control_vs_baseline_eval_json"] = {
            "baseline_R@10_IoU0.5": old_m["R@10_IoU0.5"],
            "reproduced_R@10_IoU0.5": ctrl_ev["metrics"]["R@10_IoU0.5"],
            "diff_R@10_IoU0.5_pp": round(ctrl_ev["metrics"]["R@10_IoU0.5"] - old_m["R@10_IoU0.5"], 4),
            "baseline_R@10_IoU0.7": old_m["R@10_IoU0.7"],
            "reproduced_R@10_IoU0.7": ctrl_ev["metrics"]["R@10_IoU0.7"],
            "diff_R@10_IoU0.7_pp": round(ctrl_ev["metrics"]["R@10_IoU0.7"] - old_m["R@10_IoU0.7"], 4),
            "exact_all_12_match": bool(old_m == ctrl_ev["metrics"]),
            "exact_vr_match": bool(old["vr_metrics"] == ctrl_ev["vr"]),
        }
    base_h1_p = baselines_dir / f"{anchor_mode}_h1" / "eval.json"
    legacy_h1_ref: dict[str, Any] | None = None
    if base_h1_p.is_file():
        old_h1 = json.loads(base_h1_p.read_text(encoding="utf-8"))
        legacy_h1_ref = {
            "raw_conflated_ds_plus_1x_0.35": old_h1["vprg_metrics_strict_1p_t2v"],
            "raw_conflated_vr": old_h1["vr_metrics"],
            "double_rerank_2x_0.35": old_h1.get("vprg_match_reranked_top100"),
            "double_rerank_vr": old_h1.get("vr_match_reranked_top100"),
        }

    # 2. H-VPRG-1: Dual-Softmax ALONE (DS=True, rw=0.0)
    ds_ev = _eval_arm(
        arm_id=f"{anchor_mode}__h1_ds_only",
        gt_records=gt_records,
        q_true_vids=q_true_vids,
        opaque_qids=opaque_qids,
        ranked_by_opaque_qid=ranked_ds,
        preds_by_q=preds_by_q,
        gallery_ids=gallery_ids,
        sim_matrix_override=sim_ds,
        check_perm_invariance=True,
    )
    arms_eval["h1_ds_only"] = ds_ev
    arms_meta["h1_ds_only"] = {"use_dual_softmax": True, "rerank_weight": 0.0, "rerank_passes": 0, "h3": None}

    # 3. H-VPRG-2: Single-Pass Match-Rerank ALONE (DS=False, strictly 1 pass)
    h2_single: dict[float, dict[str, Any]] = {}
    for w in RERANK_WEIGHT_GRID:
        rr_ranked = _pinned._apply_match_score_rerank(
            ranked_raw, opaque_qids, ms_raw, top_k=100, rerank_weight=w
        )
        key = f"h2_rr_only_{w:.2f}"
        ev_w = _eval_arm(
            arm_id=f"{anchor_mode}__{key}",
            gt_records=gt_records,
            q_true_vids=q_true_vids,
            opaque_qids=opaque_qids,
            ranked_by_opaque_qid=rr_ranked,
            preds_by_q=preds_by_q,
            gallery_ids=gallery_ids,
        )
        arms_eval[key] = ev_w
        arms_meta[key] = {"use_dual_softmax": False, "rerank_weight": w, "rerank_passes": 1, "h3": None}
        h2_single[w] = {"eval": ev_w, "ranked": rr_ranked}

    best_rw = _pick_best_rw(h2_single)

    # Interaction: DS=True + single-pass rw (always include 0.35 + best_rw)
    inter_weights = sorted({round(best_rw, 2), 0.35})
    for w in inter_weights:
        rr_ds_ranked = _pinned._apply_match_score_rerank(
            ranked_ds, opaque_qids, ms_ds, top_k=100, rerank_weight=w
        )
        key = f"h2_ds_plus_rr_{w:.2f}"
        ev_int = _eval_arm(
            arm_id=f"{anchor_mode}__{key}",
            gt_records=gt_records,
            q_true_vids=q_true_vids,
            opaque_qids=opaque_qids,
            ranked_by_opaque_qid=rr_ds_ranked,
            preds_by_q=preds_by_q,
            gallery_ids=gallery_ids,
        )
        arms_eval[key] = ev_int
        arms_meta[key] = {"use_dual_softmax": True, "rerank_weight": w, "rerank_passes": 1, "h3": None}

    if legacy_h1_ref is not None:
        m_got = arms_eval["h2_ds_plus_rr_0.35"]["metrics"]
        repro["h1_single_pass_0.35_vs_legacy_h1"] = {
            "legacy_R@10_IoU0.5": legacy_h1_ref["raw_conflated_ds_plus_1x_0.35"]["R@10_IoU0.5"],
            "reproduced_R@10_IoU0.5": m_got["R@10_IoU0.5"],
            "diff_R@10_IoU0.5_pp": round(m_got["R@10_IoU0.5"] - legacy_h1_ref["raw_conflated_ds_plus_1x_0.35"]["R@10_IoU0.5"], 4),
            "exact_all_12_match": bool(m_got == legacy_h1_ref["raw_conflated_ds_plus_1x_0.35"]),
            "legacy_double_rerank_2x_0.35_R@10_IoU0.5": (
                legacy_h1_ref["double_rerank_2x_0.35"]["R@10_IoU0.5"]
                if legacy_h1_ref["double_rerank_2x_0.35"]
                else None
            ),
        }

    # Check exact double-rerank audit note for DS+0.35 (NOT counted as an ablation arm)
    rr_ds_035_once = _pinned._apply_match_score_rerank(ranked_ds, opaque_qids, ms_ds, top_k=100, rerank_weight=0.35)
    rr_ds_035_twice = _pinned._apply_match_score_rerank(rr_ds_035_once, opaque_qids, ms_ds, top_k=100, rerank_weight=0.35)
    ev_twice = _eval_arm(
        arm_id=f"{anchor_mode}__audit_legacy_double_rerank_2x0.35",
        gt_records=gt_records,
        q_true_vids=q_true_vids,
        opaque_qids=opaque_qids,
        ranked_by_opaque_qid=rr_ds_035_twice,
        preds_by_q=preds_by_q,
        gallery_ids=gallery_ids,
    )
    double_rerank_audit = {
        "passes": 2,
        "metrics": ev_twice["metrics"],
        "vr": ev_twice["vr"],
        "matches_legacy_extra_rerank_exact": bool(
            legacy_h1_ref is not None and ev_twice["metrics"] == legacy_h1_ref["double_rerank_2x_0.35"]
        ),
    }

    # Boundary diagnostic on freshly reproduced anchor preds
    fresh_props_by_vid = {
        q_true_vids[qi]: [[s, e] for s, e in preds_by_q[qi].get(q_true_vids[qi], ())]
        for qi in range(len(q_true_vids))
    }
    boundary_diag_fresh = _compute_boundary_diagnostic(manifest, fresh_props_by_vid, f"{anchor_mode}_fresh_raw")

    # Determine best H1 combo (`ds_only` vs `rr_only` vs `ds_plus_rr`) for stacking H3
    h1_candidates = ["control", "h1_ds_only", f"h2_rr_only_{best_rw:.2f}", f"h2_ds_plus_rr_{best_rw:.2f}"]
    if 0.35 != round(best_rw, 2):
        h1_candidates.append("h2_ds_plus_rr_0.35")
    best_h1_key = max(
        h1_candidates,
        key=lambda k: (
            float(arms_eval[k]["metrics"]["R@10_IoU0.5"]),
            float(arms_eval[k]["metrics"]["R@10_IoU0.7"]),
            float(arms_eval[k]["vr"]["VR_R@10"]),
        ),
    )

    # 4. H-VPRG-3: Gentle single-variable boundary refinements (H1=off first, then stacked on best H1)
    h3_diagnostics_after: dict[str, Any] = {}
    if run_h3:
        best_h1_meta = arms_meta[best_h1_key]
        if best_h1_meta["use_dual_softmax"]:
            best_base_ranked = ranked_ds
            best_base_ms = ms_ds
        else:
            best_base_ranked = ranked_raw
            best_base_ms = ms_raw
        if best_h1_meta["rerank_weight"] > 0.0:
            best_h1_ranked = _pinned._apply_match_score_rerank(
                best_base_ranked,
                opaque_qids,
                best_base_ms,
                top_k=100,
                rerank_weight=float(best_h1_meta["rerank_weight"]),
            )
        else:
            best_h1_ranked = best_base_ranked

        h3_specs: list[tuple[str, dict[str, Any]]] = [
            ("end_trim_0.03", {"kind": "asym_trim", "f_st": 0.0, "f_ed": 0.03}),
        ]
        if run_h3_grid:
            h3_specs.extend([
                ("soft_t1_w2_t0.85_a0.15", {"kind": "soft_t1", "window_radius": 2, "temp": 0.85, "local_alpha": 0.15}),
                ("soft_t1_w2_t0.85_a0.25", {"kind": "soft_t1", "window_radius": 2, "temp": 0.85, "local_alpha": 0.25}),
            ])

        for h3_name, h3_cfg in h3_specs:
            if h3_cfg["kind"] == "asym_trim":
                p_raw_ref, v_raw = _apply_trim_to_preds(
                    preds_by_q, topk_raw, gallery_feats, f_st=h3_cfg["f_st"], f_ed=h3_cfg["f_ed"]
                )
                p_best_ref, _ = _apply_trim_to_preds(
                    preds_by_q,
                    topk_ds if best_h1_meta["use_dual_softmax"] else topk_raw,
                    gallery_feats,
                    f_st=h3_cfg["f_st"],
                    f_ed=h3_cfg["f_ed"],
                )
            else:
                p_raw_ref, v_raw = _apply_soft_h3_t1_to_preds(
                    preds_by_q,
                    signals_by_q,
                    topk_raw,
                    gallery_feats,
                    window_radius=h3_cfg["window_radius"],
                    temp=h3_cfg["temp"],
                    local_alpha=h3_cfg["local_alpha"],
                )
                p_best_ref, _ = _apply_soft_h3_t1_to_preds(
                    preds_by_q,
                    signals_by_q,
                    topk_ds if best_h1_meta["use_dual_softmax"] else topk_raw,
                    gallery_feats,
                    window_radius=h3_cfg["window_radius"],
                    temp=h3_cfg["temp"],
                    local_alpha=h3_cfg["local_alpha"],
                )

            k_off = f"h3_{h3_name}__h1_off"
            arms_eval[k_off] = _eval_arm(
                arm_id=f"{anchor_mode}__{k_off}",
                gt_records=gt_records,
                q_true_vids=q_true_vids,
                opaque_qids=opaque_qids,
                ranked_by_opaque_qid=ranked_raw,
                preds_by_q=p_raw_ref,
                gallery_ids=gallery_ids,
                sim_matrix_override=sim_raw,
            )
            arms_meta[k_off] = {
                "use_dual_softmax": False,
                "rerank_weight": 0.0,
                "rerank_passes": 0,
                "h3": h3_cfg,
                "valid_span_counts": v_raw,
            }
            ref_props = {
                q_true_vids[qi]: [[s, e] for s, e in p_raw_ref[qi].get(q_true_vids[qi], ())]
                for qi in range(len(q_true_vids))
            }
            h3_diagnostics_after[h3_name] = _compute_boundary_diagnostic(
                manifest, ref_props, f"{anchor_mode}__{k_off}"
            )

            k_on = f"h3_{h3_name}__on_{best_h1_key}"
            arms_eval[k_on] = _eval_arm(
                arm_id=f"{anchor_mode}__{k_on}",
                gt_records=gt_records,
                q_true_vids=q_true_vids,
                opaque_qids=opaque_qids,
                ranked_by_opaque_qid=best_h1_ranked,
                preds_by_q=p_best_ref,
                gallery_ids=gallery_ids,
            )
            arms_meta[k_on] = {
                **best_h1_meta,
                "stacked_on": best_h1_key,
                "h3": h3_cfg,
            }

    # Paired bootstrap vs control for every arm
    arms_summary: dict[str, Any] = {}
    for key, ev in arms_eval.items():
        boot_ctrl = _bootstrap_vs_ref(ev, ctrl_ev)
        arms_summary[key] = {
            **_strip_hits(ev),
            "meta": arms_meta[key],
            "bootstrap_vs_control": boot_ctrl,
            "kill_gate_vs_control": _kill_gate_eval(ev, ctrl_ev, boot_ctrl) if key != "control" else {"decision": "CONTROL"},
        }

    # Interaction bootstraps (DS + rw* vs DS alone and vs rw* alone)
    inter_key = f"h2_ds_plus_rr_{best_rw:.2f}"
    rr_key = f"h2_rr_only_{best_rw:.2f}"
    interaction_tests: dict[str, Any] = {
        f"{inter_key}_vs_h1_ds_only": _bootstrap_vs_ref(arms_eval[inter_key], arms_eval["h1_ds_only"]),
        f"{inter_key}_vs_{rr_key}": _bootstrap_vs_ref(arms_eval[inter_key], arms_eval[rr_key]),
    }
    if 0.35 != round(best_rw, 2):
        interaction_tests["h2_ds_plus_rr_0.35_vs_h1_ds_only"] = _bootstrap_vs_ref(
            arms_eval["h2_ds_plus_rr_0.35"], arms_eval["h1_ds_only"]
        )
        interaction_tests["h2_ds_plus_rr_0.35_vs_h2_rr_only_0.35"] = _bootstrap_vs_ref(
            arms_eval["h2_ds_plus_rr_0.35"], arms_eval["h2_rr_only_0.35"]
        )
    if run_h3:
        for h3_name in list(h3_diagnostics_after.keys()):
            k_on = f"h3_{h3_name}__on_{best_h1_key}"
            interaction_tests[f"{k_on}_vs_{best_h1_key}"] = _bootstrap_vs_ref(
                arms_eval[k_on], arms_eval[best_h1_key]
            )

    # Free anchor signals from RAM
    del signals_by_q, preds_by_q
    ms_map_by_q = None
    gc.collect()

    return {
        "anchor_mode": anchor_mode,
        "backbones": inf["backbones"],
        "grounder_dir": inf["grounder_dir"],
        "checkpoints_sha256": inf["checkpoints_sha256"],
        "telemetry": {
            "elapsed_sec": inf["elapsed_sec"],
            "extra_ds_videos_localized": inf["extra_ds_videos_localized"],
            "peak_vram_allocated_mib": inf["peak_vram_allocated_mib"],
            "peak_vram_reserved_mib": inf["peak_vram_reserved_mib"],
            "post_unload_torch_allocated_mib": inf["post_unload_torch_allocated_mib"],
            "post_unload_torch_reserved_mib": inf["post_unload_torch_reserved_mib"],
            "post_unload_nvidia_smi_mib": inf["post_unload_nvidia_smi_mib"],
            "raw_valid_span_counts": inf["raw_valid_span_counts"],
        },
        "reproduction_check": repro,
        "double_rerank_audit": double_rerank_audit,
        "best_single_pass_rerank_weight": best_rw,
        "best_h1_key": best_h1_key,
        "boundary_diagnostic_fresh": boundary_diag_fresh,
        "boundary_diagnostics_after_h3": h3_diagnostics_after,
        "arms": arms_summary,
        "interaction_tests": interaction_tests,
    }


def _fmt_arm_row(name: str, entry: Mapping[str, Any]) -> str:
    m = entry["official_6"]
    vr = entry["vr"]
    b = entry["bootstrap_vs_control"]["R@10_IoU0.5"]
    gate = entry["kill_gate_vs_control"]["decision"]
    meta = entry["meta"]
    ci_str = f"{b['delta_mean']:+.2f} [{b['ci95_low']:+.2f}, {b['ci95_high']:+.2f}] (+{b['rescued']}/-{b['broken']})"
    return (
        f"| `{name}` | {meta['use_dual_softmax']} | {meta['rerank_weight']:.2f} ({meta['rerank_passes']}x) "
        f"| {m['R@10_IoU0.3']:.2f} | **{m['R@10_IoU0.5']:.2f}** | {m['R@10_IoU0.7']:.2f} "
        f"| {m['R@100_IoU0.3']:.2f} | {m['R@100_IoU0.5']:.2f} | {m['R@100_IoU0.7']:.2f} "
        f"| {vr['VR_R@1']:.2f}/{vr['VR_R@5']:.2f}/{vr['VR_R@10']:.2f}/{vr['VR_R@100']:.2f} "
        f"| {ci_str} | `{gate}` |"
    )


def _render_report_md(results: Mapping[str, Any]) -> str:
    lines: list[str] = [
        "# Wave 2A — VPRG Dev Isolated Ablations (`H-VPRG-1`, `H-VPRG-2`, `H-VPRG-3`)",
        "",
        f"- **Generated (UTC):** `{results['receipt']['generated_at_utc']}`",
        f"- **Split:** `dev_4885_manifest.json` (`400q / 1,644 sents / 4,885 gallery`), `sha256={results['receipt']['manifest_sha256'][:16]}...` (val_2 hard-blocked)",
        f"- **Protocol:** `strict_1p_t2v` | Paired bootstrap `{BOOTSTRAP_RESAMPLES}` resamples clustered by `video_id` (`seed={BOOTSTRAP_SEED}`)",
        f"- **Git:** `{results['receipt']['git_sha'][:12]}` (`dirty={results['receipt']['git_dirty']}`, `diff_sha256={results['receipt']['git_diff_sha256'][:16]}...`)",
        f"- **Device:** `{results['receipt']['gpu_name']}` | Final `nvidia-smi` used: `{results['receipt']['final_nvidia_smi_used_mib']} MiB`",
        "",
    ]

    # Boundary diagnostic summary
    lines.extend([
        "## 1. Boundary Error Diagnostic (`vpg_v5_pel_1bb_ft` cached `preds.json`)",
        "",
        "| Model | N | `pred_s-gt_s` med (s) | `pred_e-gt_e` med (s) | norm `ds`/`de` med | `len_ratio` med (mean) | Over-exp % | `0.3<=IoU<0.5` (over/under) | `0.5<=IoU<0.7` (over/under) | mean IoU |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for diag in results["cached_boundary_diagnostics"].values():
        nm35 = diag["near_miss_half_open"]["0.3_le_IoU_lt_0.5"]
        nm57 = diag["near_miss_half_open"]["0.5_le_IoU_lt_0.7"]
        lines.append(
            f"| `{diag['label']}` | {diag['n_evaluated']} | {diag['start_err_sec']['median']:+.3f} "
            f"| {diag['end_err_sec']['median']:+.3f} | {diag['start_err_norm']['median']:+.3f}/{diag['end_err_norm']['median']:+.3f} "
            f"| {diag['length_ratio']['median']:.3f} ({diag['length_ratio']['mean']:.3f}) "
            f"| {diag['over_expansion_pct']:.2f}% | {nm35['count']} ({nm35['over_exp']}/{nm35['under_exp']}) "
            f"| {nm57['count']} ({nm57['over_exp']}/{nm57['under_exp']}) | {diag['mean_iou_when_gt_in_top100']:.4f} |"
        )
    lines.append("")

    for anchor_name, data in results["anchors"].items():
        tel = data["telemetry"]
        repro = data["reproduction_check"]
        lines.extend([
            f"## 2. Anchor: `{anchor_name}` (`{', '.join(data['backbones'])}`)",
            "",
            f"- Elapsed: `{tel['elapsed_sec']}s` | Peak VRAM alloc/res: `{tel['peak_vram_allocated_mib']}/{tel['peak_vram_reserved_mib']} MiB` | Post-unload `nvidia-smi`: `{tel['post_unload_nvidia_smi_mib']} MiB`",
            f"- Extra DS videos localized: `{tel['extra_ds_videos_localized']}` | Best single-pass `rw*`: `{data['best_single_pass_rerank_weight']:.2f}` | Best H1 arm: `{data['best_h1_key']}`",
        ])
        if "control_vs_baseline_eval_json" in repro:
            rc = repro["control_vs_baseline_eval_json"]
            lines.append(
                f"- Baseline repro check: `Δ R@10@0.5={rc['diff_R@10_IoU0.5_pp']:+.4f} pp`, `Δ R@10@0.7={rc['diff_R@10_IoU0.7_pp']:+.4f} pp`, `exact_12={rc['exact_all_12_match']}`, `exact_vr={rc['exact_vr_match']}`"
            )
        if "h1_single_pass_0.35_vs_legacy_h1" in repro:
            rh = repro["h1_single_pass_0.35_vs_legacy_h1"]
            lines.append(
                f"- Legacy `_h1` parity (1-pass `0.35`): `exact_12={rh['exact_all_12_match']}` | Legacy 2-pass audit (`2x0.35`): `R@10@0.5={data['double_rerank_audit']['metrics']['R@10_IoU0.5']:.2f}` (`matches_legacy={data['double_rerank_audit']['matches_legacy_extra_rerank_exact']}`)"
            )
        lines.extend([
            "",
            "| Arm | DS | Rerank | R@10@0.3 | R@10@0.5 | R@10@0.7 | R@100@0.3 | R@100@0.5 | R@100@0.7 | VR R@1/5/10/100 | Δ R@10@0.5 [CI95] (+res/-lost) | Gate |",
            "| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
        ])
        for arm_key, arm_entry in data["arms"].items():
            lines.append(_fmt_arm_row(arm_key, arm_entry))
        lines.extend([
            "",
            "### Interaction Tests",
            "",
            "| Comparison | Δ R@10@0.5 [CI95] (+res/-lost) | Δ R@10@0.7 [CI95] | Δ R@100@0.5 [CI95] |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for comp_name, comp_b in data["interaction_tests"].items():
            b05 = comp_b["R@10_IoU0.5"]
            b07 = comp_b["R@10_IoU0.7"]
            b100 = comp_b["R@100_IoU0.5"]
            lines.append(
                f"| `{comp_name}` | {b05['delta_mean']:+.2f} [{b05['ci95_low']:+.2f}, {b05['ci95_high']:+.2f}] (+{b05['rescued']}/-{b05['broken']}) "
                f"| {b07['delta_mean']:+.2f} [{b07['ci95_low']:+.2f}, {b07['ci95_high']:+.2f}] "
                f"| {b100['delta_mean']:+.2f} [{b100['ci95_low']:+.2f}, {b100['ci95_high']:+.2f}] |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Wave 2A VPRG Dev isolated ablations.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--tune-feat-dir", type=Path, default=DEFAULT_TUNE_FEAT_DIR)
    parser.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    # Hard-block locked val_2 manifest BEFORE reading JSON labels.
    manifest_sha = assert_not_locked_val2_manifest(args.manifest)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))

    # Step 1: Boundary diagnostic on cached legacy preds.json (read-only)
    cached_diags: dict[str, Any] = {}
    for cm in ("vpg_v5_pel_1bb_ft", "vpg_v5_3bb", "vpg_v5_2bb_h1", "vpg_v5_2bb_h1_h3", "vpg_v5_2bb_h1_h3_trim"):
        pp = args.baselines_dir / cm / "preds.json"
        if pp.is_file():
            p_doc = json.loads(pp.read_text(encoding="utf-8"))
            cached_diags[cm] = _compute_boundary_diagnostic(
                manifest, p_doc["proposals_on_gt_video_when_in_top100"], f"{cm}_cached"
            )

    # Load all 3 backbones once (vpg_v5_3bb needs all 3; vpg_v5_pel_1bb_ft uses pe_l)
    gallery_feats, text_embs = _pinned.load_gallery_features_and_texts(
        manifest, args.tune_feat_dir, _pinned.ALL_BACKBONES
    )

    queries_raw = manifest["queries"]
    gallery_ids = [str(g["video_id"]) for g in manifest["gallery_items"]]
    blinded_queries = [
        {"opaque_qid": f"q_{i:04d}", "sentences": list(q["sentences"])}
        for i, q in enumerate(queries_raw)
    ]
    opaque_qids = [str(bq["opaque_qid"]) for bq in blinded_queries]
    gt_records = [
        {"video_id": str(q["video_id"]), "sentences": list(q["sentences"]), "timestamps": q["timestamps"]}
        for q in queries_raw
    ]
    q_true_vids = [str(q["video_id"]) for q in queries_raw]

    anchors_out: dict[str, Any] = {}
    anchors_out["vpg_v5_pel_1bb_ft"] = _run_anchor_ablations(
        "vpg_v5_pel_1bb_ft",
        manifest=manifest,
        gt_records=gt_records,
        q_true_vids=q_true_vids,
        blinded_queries=blinded_queries,
        opaque_qids=opaque_qids,
        gallery_ids=gallery_ids,
        gallery_feats=gallery_feats,
        text_embs=text_embs,
        baselines_dir=args.baselines_dir,
        device=args.device,
        run_h3=True,
        run_h3_grid=True,
    )
    anchors_out["vpg_v5_3bb"] = _run_anchor_ablations(
        "vpg_v5_3bb",
        manifest=manifest,
        gt_records=gt_records,
        q_true_vids=q_true_vids,
        blinded_queries=blinded_queries,
        opaque_qids=opaque_qids,
        gallery_ids=gallery_ids,
        gallery_feats=gallery_feats,
        text_embs=text_embs,
        baselines_dir=args.baselines_dir,
        device=args.device,
        run_h3=True,
        run_h3_grid=False,
    )

    is_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    final_smi = _query_nvidia_smi_used_mib() if is_cuda else 0.0
    git_info = _git_provenance()
    code_sha = compute_combined_code_sha256(
        SCRIPT_PATH,
        REPO_ROOT / "scripts/eval_vprg_dev.py",
        REPO_ROOT / "scripts/eval_vprg_benchmark.py",
    )
    manifest_rel = (
        str(args.manifest.resolve().relative_to(REPO_ROOT).as_posix())
        if args.manifest.resolve().is_relative_to(REPO_ROOT)
        else str(args.manifest.as_posix())
    )
    receipt = {
        "schema_version": VPRG_RECEIPT_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_kind": "dev",
        "manifest_path": manifest_rel,
        "manifest_sha256": manifest_sha,
        "code_sha256": code_sha,
        "evaluator_version": EVALUATOR_VERSION,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if is_cuda else "cpu",
        "num_queries": len(q_true_vids),
        "num_sentences": sum(len(q["timestamps"]) for q in gt_records),
        "num_gallery": len(gallery_ids),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "rerank_weight_grid": list(RERANK_WEIGHT_GRID),
        "final_nvidia_smi_used_mib": final_smi,
        **git_info,
    }

    results = {
        "receipt": receipt,
        "cached_boundary_diagnostics": cached_diags,
        "anchors": anchors_out,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res_sha = write_json_atomic(args.out_dir / "results.json", results, indent=2)
    md_text = _render_report_md(results)
    md_path = atomic_write_text(md_text, args.out_dir / "report.md", encoding="utf-8")
    md_sha = hashlib.sha256(md_path.read_bytes()).hexdigest()
    receipt_full = {
        **receipt,
        "required_files": ["results.json", "report.md"],
        "sha256": {"results.json": res_sha, "report.md": md_sha},
    }
    write_json_atomic(args.out_dir / "receipt.json", receipt_full, indent=2)

    print(f"\nSaved Wave 2A results to {args.out_dir} (final nvidia-smi={final_smi} MiB)", flush=True)


if __name__ == "__main__":
    main()
