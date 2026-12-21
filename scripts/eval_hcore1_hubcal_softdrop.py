"""H-CORE-1 (ALGO-2): HubCal-SoftDrop Controlled CPU Ablation.

Evaluates strictly zero-leakage, single-query-invariant retrieval & alignment on:
1. VPRG Dev (N=4,885 gallery, 400 paragraphs / 1,644 sentences) — both 3-BB and 2-BB.
2. Tune 200q (N=220 gallery, 200 queries / 869 events) — exact reranking of V5_plus_G_e2e Top-20.

Ablation ladder (single variable per step):
- D1-0: Frozen non-transductive baseline (`vpg_v5_3bb` / `vpg_v5_2bb` calibrated, `V5_plus_G_e2e` on Tune)
- D1-1: + Train-only frame hubness calibration (`query_bank_train_clean.npz`, N_Q=2000, seed=20261213)
- D1-2: + Multi-scale windowed Clause-MaxSim (w=(1, 3, 7))
- D1-3: + Concurrence-aware Drop-DTW + Shift-invariant Log-Softmax pool fusion

Strictly NEVER accesses Valid-Confirm, Test, fresh_test, val_2, or tvr_val.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_vprg_benchmark import (  # noqa: E402
    BACKBONE_WEIGHTS,
    compute_paragraph_similarity_matrix,
    load_gallery_features_and_texts,
)
from videntra.benchmarks.vprg_cache import assert_not_locked_val2_manifest  # noqa: E402
from videntra.evaluation.core_research_stats import (  # noqa: E402
    build_experiment_receipt,
    exact_mcnemar_pvalue,
    paired_cluster_bootstrap,
)
from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain  # noqa: E402
from videntra.evaluation.vprg_evaluator import evaluate_vprg  # noqa: E402
from videntra.retrieval.hubcal_alignment import (  # noqa: E402
    FrameHubnessStats,
    apply_frame_hubness_calibration,
    concurrence_drop_dtw,
    fit_frame_hubness_stats,
    log_softmax_pool_fusion,
    score_gallery_multiscale_maxsim,
)
from videntra.runtime.checkpointing import atomic_write_text  # noqa: E402

VPRG_MANIFEST_PATH = REPO_ROOT / "work/external_benchmarks/vprg_dev/dev_4885_manifest.json"
VPRG_BASELINES_DIR = REPO_ROOT / "work/external_benchmarks/vprg_dev/baselines"
TUNE_FEAT_DIR = REPO_ROOT / "work/activitynet_videocomp_20261124/features/tune"
TUNE_MANIFEST_PATH = REPO_ROOT / "work/activitynet_videocomp_20261124/splits/tune_manifest.json"
V5G_PREDS_PATH = REPO_ROOT / "work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_plus_G_e2e/preds.json"
QUERY_BANK_PATH = REPO_ROOT / "work/activitynet_videocomp_20261124/query_bank_train_clean.npz"
DEFAULT_OUT_DIR = REPO_ROOT / "work/experiments/hcore1_hubcal_softdrop"

SEED = 20261213
MAX_HUB_QUERIES = 2000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _l2_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    return arr / np.maximum(1e-8, np.linalg.norm(arr, axis=-1, keepdims=True))


def _row_zscore(s: np.ndarray) -> np.ndarray:
    mu = float(np.mean(s))
    sd = max(1e-6, float(np.std(s)))
    return (s - mu) / sd


def _rank_single_query(scores: np.ndarray, gallery_ids: Sequence[str]) -> list[str]:
    order = np.argsort(-scores, kind="mergesort")
    return [str(gallery_ids[int(i)]) for i in order]


def _compute_vr_hits(
    ranked_ids_by_q: Sequence[Sequence[str]],
    gt_vids: Sequence[str],
) -> tuple[dict[str, float], dict[str, list[int]]]:
    n_q = max(1, len(gt_vids))
    hits: dict[str, list[int]] = {f"VR_R@{k}": [] for k in (1, 5, 10, 100)}
    for ranked, gt in zip(ranked_ids_by_q, gt_vids):
        rank = next((i for i, vid in enumerate(ranked, 1) if vid == gt), None)
        for k in (1, 5, 10, 100):
            hits[f"VR_R@{k}"].append(1 if (rank is not None and rank <= k) else 0)
    rates = {k: round(100.0 * sum(v) / n_q, 4) for k, v in hits.items()}
    return rates, hits


def _eval_vprg_from_ranking(
    manifest: Mapping[str, Any],
    ranked_ids_by_q: Sequence[Sequence[str]],
    gt_proposals_by_vid: Mapping[str, list[list[float]]],
    *,
    tag: str,
) -> dict[str, Any]:
    """Evaluate ranking under exact `strict_1p_t2v` using frozen VPG v5 GT-video spans."""
    gt_list = []
    ranked_map: dict[str, list[str]] = {}
    proposals_map: dict[str, Any] = {}
    missing_prop = 0
    for q, ranked_ids in zip(manifest["queries"], ranked_ids_by_q):
        q_vid = str(q["video_id"])
        gt_list.append({
            "video_id": q_vid,
            "duration": float(q["duration"]),
            "sentences": list(q["sentences"]),
            "timestamps": list(q["timestamps"]),
        })
        ranked_list = list(ranked_ids)
        ranked_map[q_vid] = ranked_list
        if q_vid in gt_proposals_by_vid:
            proposals_map[q_vid] = gt_proposals_by_vid[q_vid]
        else:
            if q_vid in ranked_list[:100]:
                missing_prop += 1
            proposals_map[q_vid] = []
    ev = evaluate_vprg(
        gt_list,
        ranked_videos_by_query=ranked_map,
        proposals_by_query=proposals_map,
        mode="strict_1p_t2v",
        iou_thresholds=(0.3, 0.5, 0.7),
        recall_cutoffs=(1, 5, 10, 100),
    )
    q_gt_vids = [str(q["video_id"]) for q in manifest["queries"]]
    q_groups = [str(q["video_id"]) for q in manifest["queries"]]
    vr_rates, vr_hits = _compute_vr_hits(ranked_ids_by_q, q_gt_vids)
    sent_groups = list(ev["sentence_video_ids"])
    return {
        "tag": tag,
        "vprg_metrics": ev["metrics"],
        "vr_metrics": vr_rates,
        "vr_hits": vr_hits,
        "per_sentence_hits": ev["per_sentence_hits"],
        "q_groups": q_groups,
        "sent_groups": sent_groups,
        "missing_baseline_proposal_in_top100": missing_prop,
    }


def _precompute_per_backbone_vprg_stats(
    blinded_queries: Sequence[Mapping[str, Any]],
    frames_by_bb: Mapping[str, np.ndarray],
    hub_stats: Mapping[str, FrameHubnessStats],
    text_embs: Mapping[str, Mapping[str, np.ndarray]],
    backbones: Sequence[str],
    *,
    sent_chunk: int = 256,
    windows: Sequence[int] = (1, 3, 7),
) -> dict[str, Any]:
    """Compute exact per-sentence stats via chunked BLAS (mathematically identical to single-query)."""
    all_sents: list[str] = []
    sent_to_idx: dict[str, int] = {}
    q_sent_idxs: list[list[int]] = []
    for q in blinded_queries:
        idxs = []
        for s in q["sentences"]:
            st = str(s).strip()
            if st not in sent_to_idx:
                sent_to_idx[st] = len(all_sents)
                all_sents.append(st)
            idxs.append(sent_to_idx[st])
        q_sent_idxs.append(idxs)

    n_sents = len(all_sents)
    n_g, m_f, _ = frames_by_bb[backbones[0]].shape
    k_top = min(6, m_f)

    bb_data: dict[str, dict[str, np.ndarray]] = {}
    for b in backbones:
        tb0 = perf_counter()
        f_flat = frames_by_bb[b].reshape(n_g * m_f, -1)
        t_mat = np.stack([text_embs[b][s] for s in all_sents], axis=0).astype(np.float32)
        mu_f = hub_stats[b].mu[:, :, None]      # (N_g, M, 1)
        sd_f = np.maximum(1e-6, hub_stats[b].sigma[:, :, None])

        raw_max = np.empty((n_g, n_sents), dtype=np.float32)
        raw_top = np.empty((n_g, n_sents), dtype=np.float32)
        raw_msli = np.empty((n_g, n_sents), dtype=np.float32)
        cal_max = np.empty((n_g, n_sents), dtype=np.float32)
        cal_top = np.empty((n_g, n_sents), dtype=np.float32)
        cal_msli = np.empty((n_g, n_sents), dtype=np.float32)

        for s_st in range(0, n_sents, sent_chunk):
            s_en = min(n_sents, s_st + sent_chunk)
            c_sz = s_en - s_st
            raw_blk = (f_flat @ t_mat[s_st:s_en].T).reshape(n_g, m_f, c_sz)

            # Raw pooling (matches eval_vprg_benchmark.py)
            raw_max[:, s_st:s_en] = raw_blk.max(axis=1)
            rp = np.partition(raw_blk, m_f - k_top, axis=1)[:, m_f - k_top :, :]
            raw_top[:, s_st:s_en] = rp.mean(axis=1)

            # Raw MS-LI over frames (axis=1)
            pref_r = np.concatenate([np.zeros((n_g, 1, c_sz), dtype=np.float32), np.cumsum(raw_blk, axis=1)], axis=1)
            best_r = np.full((n_g, c_sz), -np.inf, dtype=np.float32)
            for w_raw in windows:
                w = max(1, min(m_f, int(w_raw)))
                wm = (pref_r[:, w:, :] - pref_r[:, : m_f - w + 1, :]) / float(w)
                best_r = np.maximum(best_r, wm.max(axis=1))
            raw_msli[:, s_st:s_en] = best_r

            # Train-only frame hubness calibration (in-place on chunk)
            cal_blk = (raw_blk - mu_f) / sd_f
            cal_max[:, s_st:s_en] = cal_blk.max(axis=1)
            cp = np.partition(cal_blk, m_f - k_top, axis=1)[:, m_f - k_top :, :]
            cal_top[:, s_st:s_en] = cp.mean(axis=1)

            pref_c = np.concatenate([np.zeros((n_g, 1, c_sz), dtype=np.float32), np.cumsum(cal_blk, axis=1)], axis=1)
            best_c = np.full((n_g, c_sz), -np.inf, dtype=np.float32)
            for w_raw in windows:
                w = max(1, min(m_f, int(w_raw)))
                wm = (pref_c[:, w:, :] - pref_c[:, : m_f - w + 1, :]) / float(w)
                best_c = np.maximum(best_c, wm.max(axis=1))
            cal_msli[:, s_st:s_en] = best_c

        bb_data[b] = {
            "raw_max": raw_max,
            "raw_top": raw_top,
            "raw_msli": raw_msli,
            "cal_max": cal_max,
            "cal_top": cal_top,
            "cal_msli": cal_msli,
        }
        print(f"  [precompute] bb={b} n_sents={n_sents} in {perf_counter()-tb0:.2f}s", flush=True)

    return {
        "q_sent_idxs": q_sent_idxs,
        "all_sents": all_sents,
        "bb_data": bb_data,
    }


def _run_vprg_ablation_for_backbones(
    manifest: Mapping[str, Any],
    gallery_ids: Sequence[str],
    frames_by_bb: Mapping[str, np.ndarray],
    hub_stats: Mapping[str, FrameHubnessStats],
    text_embs: Mapping[str, Mapping[str, np.ndarray]],
    precomp: Mapping[str, Any],
    backbones: Sequence[str],
    baseline_preds: Mapping[str, Any],
    *,
    drop_dtw_top_n: int = 100,
) -> dict[str, Any]:
    """Run D1-0 -> D1-1 -> D1-2 -> D1-3 on VPRG Dev (N=4,885) using precomputed exact arrays."""
    t0 = perf_counter()
    n_q = len(manifest["queries"])
    n_g = len(gallery_ids)
    q_sent_idxs = precomp["q_sent_idxs"]
    bb_data = precomp["bb_data"]
    gt_proposals = baseline_preds["proposals_on_gt_video_when_in_top100"]
    w_sum = sum(BACKBONE_WEIGHTS[b] for b in backbones)

    base_sim = np.zeros((n_q, n_g), dtype=np.float64)
    d1_1_mat = np.zeros((n_q, n_g), dtype=np.float64)
    d1_2_raw_mat = np.zeros((n_q, n_g), dtype=np.float64)
    d1_2_mat = np.zeros((n_q, n_g), dtype=np.float64)

    for b in backbones:
        w_b = BACKBONE_WEIGHTS[b] / w_sum
        bd = bb_data[b]
        for qi, s_idxs in enumerate(q_sent_idxs):
            base_sim[qi] += w_b * (
                0.55 * _row_zscore(bd["raw_max"][:, s_idxs].mean(axis=1))
                + 0.45 * _row_zscore(bd["raw_top"][:, s_idxs].mean(axis=1))
            )
            d1_1_mat[qi] += w_b * (
                0.55 * _row_zscore(bd["cal_max"][:, s_idxs].mean(axis=1))
                + 0.45 * _row_zscore(bd["cal_top"][:, s_idxs].mean(axis=1))
            )
            d1_2_raw_mat[qi] += w_b * _row_zscore(bd["raw_msli"][:, s_idxs].mean(axis=1))
            d1_2_mat[qi] += w_b * _row_zscore(bd["cal_msli"][:, s_idxs].mean(axis=1))

    # Strict single-query invariance check on 5 queries (solo direct compute vs batched precomp)
    solo_diffs: list[float] = []
    for qi in range(min(5, n_q)):
        sents = [str(s).strip() for s in manifest["queries"][qi]["sentences"]]
        check_v = qi * 73 % n_g
        solo_val = 0.0
        for b in backbones:
            w_b = BACKBONE_WEIGHTS[b] / w_sum
            tq = np.stack([text_embs[b][s] for s in sents], axis=0).astype(np.float32)
            raw_1 = (frames_by_bb[b][check_v] @ tq.T).T[None, :, :]
            cal_1 = apply_frame_hubness_calibration(
                raw_1,
                hub_stats[b].mu[check_v : check_v + 1],
                hub_stats[b].sigma[check_v : check_v + 1],
            )
            solo_val += w_b * float(score_gallery_multiscale_maxsim(cal_1, windows=(1, 3, 7))[0])
        batch_val = sum(
            (BACKBONE_WEIGHTS[b] / w_sum) * float(bb_data[b]["cal_msli"][check_v, q_sent_idxs[qi]].mean())
            for b in backbones
        )
        solo_diffs.append(abs(solo_val - batch_val))

    # D1-3: Concurrence-Aware Drop-DTW on Top-N union from D1-0 & D1-2 (CPU-fast!)
    d1_3_pure_mat = np.full((n_q, n_g), -1e9, dtype=np.float64)
    d1_3_fused_mat = np.full((n_q, n_g), -1e9, dtype=np.float64)
    dtw_lat_ms: list[float] = []
    m_f = frames_by_bb[backbones[0]].shape[1]

    for qi in range(n_q):
        td0 = perf_counter()
        sents = [str(s).strip() for s in manifest["queries"][qi]["sentences"]]
        k_ev = len(sents)
        n_dtw = min(n_g, int(drop_dtw_top_n))
        top_b = set(np.argpartition(-base_sim[qi], n_dtw - 1)[:n_dtw].tolist())
        top_h = set(np.argpartition(-d1_2_mat[qi], n_dtw - 1)[:n_dtw].tolist())
        cand_idxs = sorted(top_b | top_h)

        # Compute fused calibrated (N_c, K, M) ONLY for union candidates
        fused_ckm = np.zeros((len(cand_idxs), k_ev, m_f), dtype=np.float64)
        for b in backbones:
            w_b = BACKBONE_WEIGHTS[b] / w_sum
            tq = np.stack([text_embs[b][s] for s in sents], axis=0).astype(np.float32)
            f_sub = frames_by_bb[b][cand_idxs]
            raw_s = np.einsum("kd,nmd->nkm", tq, f_sub, optimize=True).astype(np.float32)
            cal_s = apply_frame_hubness_calibration(
                raw_s, hub_stats[b].mu[cand_idxs], hub_stats[b].sigma[cand_idxs]
            )
            fused_ckm += w_b * cal_s

        s_cand_dtw = np.array(
            [
                concurrence_drop_dtw(fused_ckm[ci], relations_to_prev=None, gamma=0.10, drop_quantile=0.50).normalized_score
                for ci in range(len(cand_idxs))
            ],
            dtype=np.float64,
        )
        dtw_lat_ms.append((perf_counter() - td0) * 1000.0)

        fused_pure = log_softmax_pool_fusion(
            {
                "d11": _row_zscore(d1_1_mat[qi, cand_idxs]),
                "d12": _row_zscore(d1_2_mat[qi, cand_idxs]),
                "dtw": _row_zscore(s_cand_dtw),
            },
            weights={"d11": 0.35, "d12": 0.40, "dtw": 0.25},
            tau=1.0,
        )
        fused_hyb = log_softmax_pool_fusion(
            {
                "base": _row_zscore(base_sim[qi, cand_idxs]),
                "hubcal": _row_zscore(d1_2_mat[qi, cand_idxs]),
                "dtw": _row_zscore(s_cand_dtw),
            },
            weights={"base": 0.50, "hubcal": 0.30, "dtw": 0.20},
            tau=1.0,
        )
        min_p = float(np.min(fused_pure)) - 1.0
        min_h = float(np.min(fused_hyb)) - 1.0
        d1_3_pure_mat[qi] = min_p + 0.01 * _row_zscore(d1_2_mat[qi])
        d1_3_fused_mat[qi] = min_h + 0.01 * _row_zscore(base_sim[qi])
        for ci, gi in enumerate(cand_idxs):
            d1_3_pure_mat[qi, gi] = fused_pure[ci]
            d1_3_fused_mat[qi, gi] = fused_hyb[ci]

        if (qi + 1) % 100 == 0:
            print(f"  [Drop-DTW {'+'.join(backbones)}] {qi+1}/{n_q} ({perf_counter()-t0:.1f}s)", flush=True)

    d1_blend_mat = 0.5 * base_sim + 0.5 * d1_1_mat
    arms_raw = [
        ("D1-0_base_calibrated", base_sim),
        ("D1-1_hubcal_only", d1_1_mat),
        ("D1-1b_base_plus_hubcal", d1_blend_mat),
        ("D1-2_raw_msli", d1_2_raw_mat),
        ("D1-2_hubcal_msli", d1_2_mat),
        ("D1-3_hubcal_softdrop_pure", d1_3_pure_mat),
        ("D1-3_base_plus_hubcal_softdrop", d1_3_fused_mat),
    ]

    arm_evals = {
        tag: _eval_vprg_from_ranking(
            manifest,
            [_rank_single_query(mat[qi], gallery_ids) for qi in range(n_q)],
            gt_proposals,
            tag=tag,
        )
        for tag, mat in arms_raw
    }

    base_ev = arm_evals["D1-0_base_calibrated"]
    comparisons: dict[str, Any] = {}
    for tag, ev in arm_evals.items():
        if tag == "D1-0_base_calibrated":
            continue
        comp: dict[str, Any] = {}
        for metric in ("R@1_IoU0.5", "R@10_IoU0.5", "R@10_IoU0.7", "R@100_IoU0.5"):
            bh = base_ev["per_sentence_hits"][metric]
            ch = ev["per_sentence_hits"][metric]
            comp[metric] = {
                "bootstrap": paired_cluster_bootstrap(bh, ch, base_ev["sent_groups"], n_resamples=10_000, seed=SEED),
                "mcnemar_p": round(exact_mcnemar_pvalue(bh, ch), 6),
            }
        for vr_k in ("VR_R@1", "VR_R@5", "VR_R@10", "VR_R@100"):
            bh = base_ev["vr_hits"][vr_k]
            ch = ev["vr_hits"][vr_k]
            comp[vr_k] = {
                "bootstrap": paired_cluster_bootstrap(bh, ch, base_ev["q_groups"], n_resamples=10_000, seed=SEED),
                "mcnemar_p": round(exact_mcnemar_pvalue(bh, ch), 6),
            }
        comparisons[tag] = comp

    return {
        "backbones": list(backbones),
        "n_queries": n_q,
        "n_gallery": n_g,
        "elapsed_sec": round(perf_counter() - t0, 2),
        "latency_ms_per_query": {
            "d1_3_drop_dtw_union_p50": round(float(np.percentile(dtw_lat_ms, 50)), 2),
            "d1_3_drop_dtw_union_p95": round(float(np.percentile(dtw_lat_ms, 95)), 2),
        },
        "single_query_invariance_max_diff": float(max(solo_diffs)) if solo_diffs else 0.0,
        "arms": {
            tag: {
                "vprg_metrics": ev["vprg_metrics"],
                "vr_metrics": ev["vr_metrics"],
                "missing_baseline_proposal_in_top100": ev["missing_baseline_proposal_in_top100"],
            }
            for tag, ev in arm_evals.items()
        },
        "comparisons_vs_D1_0": comparisons,
    }


def _load_tune_gallery_features_and_texts(
    gallery_ids: Sequence[str],
    needed_texts: set[str],
    backbones: Sequence[str] = ("pe_bigg", "pe_l", "sig400"),
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    g_set = {f"full::{v}" for v in gallery_ids}
    gallery_feats: dict[str, dict[str, Any]] = {}
    for npz_p in sorted(TUNE_FEAT_DIR.glob("tune_s*.npz")):
        with np.load(npz_p, allow_pickle=False) as z:
            vids = z["video_item_ids"]
            cnts = z["video_frame_counts"]
            durs = z["video_durations_sec"]
            ptss = z["video_frame_pts_sec"]
            bb_arrs = {b: z[f"{b}_frames"] for b in backbones}
            off = 0
            for i, raw_id in enumerate(vids):
                c = int(cnts[i])
                fid = str(raw_id)
                if fid in g_set and c > 0:
                    vid = fid.replace("full::", "", 1)
                    entry: dict[str, Any] = {
                        "duration_sec": float(durs[i]),
                        "pts_sec": ptss[i, :c].astype(np.float32),
                    }
                    for b in backbones:
                        entry[b] = bb_arrs[b][off : off + c].astype(np.float16)
                    gallery_feats[vid] = entry
                off += c
        if len(gallery_feats) == len(gallery_ids):
            break

    vocab = json.loads((TUNE_FEAT_DIR / "text_vocab.json").read_text(encoding="utf-8"))
    id_to_text = {str(x["text_id"]): str(x["text"]).strip() for x in vocab}
    text_embs: dict[str, dict[str, np.ndarray]] = {b: {} for b in backbones}
    for npz_p in sorted(TUNE_FEAT_DIR.glob("tune_s*.npz")):
        with np.load(npz_p, allow_pickle=False) as z:
            tids = z["text_ids"]
            if len(tids) == 0:
                continue
            tvs = {b: z[f"{b}_texts"] for b in backbones}
            for idx, tid in enumerate(tids):
                txt = id_to_text.get(str(tid))
                if txt in needed_texts:
                    for b in backbones:
                        vec = np.asarray(tvs[b][idx], dtype=np.float32)
                        text_embs[b][txt] = (vec / max(1e-8, float(np.linalg.norm(vec)))).astype(np.float32)
    return gallery_feats, text_embs


def _compute_hubcal_ablation_tune200(
    qbank: Mapping[str, np.ndarray],
    backbones: Sequence[str] = ("pe_bigg", "pe_l", "sig400"),
) -> dict[str, Any]:
    """Rerank V5_plus_G_e2e Top-20 shortlist on Tune 200q using exact evaluator."""
    v5g_raw = json.loads(V5G_PREDS_PATH.read_text(encoding="utf-8"))
    preds_map = v5g_raw["preds"]
    gallery_ids = list(v5g_raw["gallery"])

    tm = json.loads(TUNE_MANIFEST_PATH.read_text(encoding="utf-8"))
    gt_by_qid = {
        str(r["query_id"]): r
        for r in tm["activitynet"]["records"]
        if r.get("task_kind") == "captions"
    }
    qids = sorted(preds_map.keys())
    gt_records = [gt_by_qid[qid] for qid in qids]
    group_ids = [str(r["source_group_id"]) for r in gt_records]

    # Use ONLY query event text strings for scoring (never gold video_id or timestamps!)
    query_clauses: dict[str, list[str]] = {
        qid: [str(ev["text"]).strip() for ev in gt_by_qid[qid]["events"]]
        for qid in qids
    }
    needed_texts = {t for ts in query_clauses.values() for t in ts}

    gallery_feats, text_embs = _load_tune_gallery_features_and_texts(gallery_ids, needed_texts, backbones=backbones)
    frames_by_bb = {
        b: _l2_rows(np.stack([gallery_feats[v][b].astype(np.float32) for v in gallery_ids], axis=0))
        for b in backbones
    }
    vid_to_gi = {v: i for i, v in enumerate(gallery_ids)}
    m_frames = frames_by_bb[backbones[0]].shape[1]
    w_sum = sum(BACKBONE_WEIGHTS[b] for b in backbones)

    hub_stats = {
        b: fit_frame_hubness_stats(
            frames_by_bb[b],
            qbank[f"{b}_clauses"],
            split_name="train_clean",
            backbone=b,
            max_queries=MAX_HUB_QUERIES,
            seed=SEED,
            video_chunk_size=128,
        )
        for b in backbones
    }

    arms_preds: dict[str, dict[str, Any]] = {
        "D1-0_V5G_baseline": {},
        "D1-1_V5G_rerank_hubcal": {},
        "D1-2_V5G_rerank_hubcal_msli": {},
        "D1-3_V5G_rerank_hubcal_softdrop": {},
    }
    lat_ms: list[float] = []

    for qid in qids:
        entry = preds_map[qid]
        orig_ranked = list(entry["ranked_video_ids"])
        orig_results = list(entry["top_k_results"])
        res_by_vid = {str(x["video_id"]): x for x in orig_results}
        cand_vids = [v for v in orig_ranked if v in vid_to_gi]
        cand_gidx = [vid_to_gi[v] for v in cand_vids]
        sents = [s for s in query_clauses[qid] if s in text_embs[backbones[0]]]

        arms_preds["D1-0_V5G_baseline"][qid] = entry

        if not sents or len(cand_vids) < 2:
            for k in arms_preds:
                arms_preds[k][qid] = entry
            continue

        t0 = perf_counter()
        n_c = len(cand_vids)
        base_rank_sc = np.array([-float(i) for i in range(n_c)], dtype=np.float64)
        s_d11 = np.zeros((n_c,), dtype=np.float64)
        s_d12 = np.zeros((n_c,), dtype=np.float64)
        fused_c_km = np.zeros((n_c, len(sents), m_frames), dtype=np.float64)

        for b in backbones:
            w_b = BACKBONE_WEIGHTS[b] / w_sum
            tq = np.stack([text_embs[b][s] for s in sents], axis=0).astype(np.float32)
            f_sub = frames_by_bb[b][cand_gidx]
            raw_s = np.einsum("kd,nmd->nkm", tq, f_sub, optimize=True).astype(np.float32)
            cal_s = apply_frame_hubness_calibration(raw_s, hub_stats[b].mu[cand_gidx], hub_stats[b].sigma[cand_gidx])

            s_max = cal_s.max(axis=2).mean(axis=1)
            part = np.partition(cal_s, m_frames - 6, axis=2)[:, :, m_frames - 6 :]
            s_top = part.mean(axis=2).mean(axis=1)
            s_d11 += w_b * (0.55 * _row_zscore(s_max) + 0.45 * _row_zscore(s_top))
            s_d12 += w_b * _row_zscore(score_gallery_multiscale_maxsim(cal_s, windows=(1, 3, 7)))
            fused_c_km += w_b * cal_s

        s_dtw = np.array(
            [concurrence_drop_dtw(fused_c_km[ci], relations_to_prev=None, gamma=0.10).normalized_score for ci in range(n_c)],
            dtype=np.float64,
        )
        lat_ms.append((perf_counter() - t0) * 1000.0)

        def _rerank_entry(scores: np.ndarray) -> dict[str, Any]:
            order = np.argsort(-scores, kind="mergesort")
            new_vids = [cand_vids[int(i)] for i in order]
            new_res = [res_by_vid[v] for v in new_vids if v in res_by_vid]
            return {"ranked_video_ids": new_vids, "top_k_results": new_res}

        sc_1 = log_softmax_pool_fusion(
            {"base": _row_zscore(base_rank_sc), "hubcal": _row_zscore(s_d11)},
            weights={"base": 0.65, "hubcal": 0.35},
            tau=1.0,
        )
        sc_2 = log_softmax_pool_fusion(
            {"base": _row_zscore(base_rank_sc), "msli": _row_zscore(s_d12)},
            weights={"base": 0.65, "msli": 0.35},
            tau=1.0,
        )
        sc_3 = log_softmax_pool_fusion(
            {"base": _row_zscore(base_rank_sc), "msli": _row_zscore(s_d12), "dtw": _row_zscore(s_dtw)},
            weights={"base": 0.55, "msli": 0.25, "dtw": 0.20},
            tau=1.0,
        )
        arms_preds["D1-1_V5G_rerank_hubcal"][qid] = _rerank_entry(sc_1)
        arms_preds["D1-2_V5G_rerank_hubcal_msli"][qid] = _rerank_entry(sc_2)
        arms_preds["D1-3_V5G_rerank_hubcal_softdrop"][qid] = _rerank_entry(sc_3)

    arm_reports: dict[str, Any] = {}
    arm_hits: dict[str, dict[str, list[int]]] = {}
    for tag, pmap in arms_preds.items():
        ev = evaluate_activitynet_full_chain(gt_records, pmap, tiou_threshold=0.5)
        fc_hits = [int(x) for x in ev["per_query_hits"]]
        st_hits = [int(x) for x in ev["per_query_strict_hits"]]
        vh1_hits = [1 if str(pmap[q]["ranked_video_ids"][0]) == str(gt_by_qid[q]["video_id"]) else 0 for q in qids]
        arm_hits[tag] = {"FC@1": fc_hits, "Strict_FC@1": st_hits, "VH@1": vh1_hits}
        arm_reports[tag] = {
            "VH@1": round(100.0 * sum(vh1_hits) / len(qids), 2),
            "FC@1": round(100.0 * float(ev["full_chain_hit_at_1"]), 2),
            "Strict_FC@1": round(100.0 * float(ev["full_chain_hit_at_1_strict_order"]), 2),
            "PE@0.5": round(100.0 * float(ev["per_event_tiou_05_rate"]), 2),
            "mIoU": round(100.0 * float(ev["e2e_mean_tiou"]), 2),
        }

    base_h = arm_hits["D1-0_V5G_baseline"]
    comps: dict[str, Any] = {}
    for tag in arms_preds:
        if tag == "D1-0_V5G_baseline":
            continue
        comps[tag] = {
            m: {
                "bootstrap": paired_cluster_bootstrap(base_h[m], arm_hits[tag][m], group_ids, n_resamples=10_000, seed=SEED),
                "mcnemar_p": round(exact_mcnemar_pvalue(base_h[m], arm_hits[tag][m]), 6),
            }
            for m in ("VH@1", "FC@1", "Strict_FC@1")
        }

    return {
        "n_queries": len(qids),
        "n_gallery": len(gallery_ids),
        "latency_ms_per_query_top20": {
            "p50": round(float(np.percentile(lat_ms, 50)), 2) if lat_ms else 0.0,
            "p95": round(float(np.percentile(lat_ms, 95)), 2) if lat_ms else 0.0,
        },
        "arms": arm_reports,
        "comparisons_vs_D1_0": comps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="H-CORE-1 HubCal-SoftDrop CPU ablation")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--drop-dtw-top-n", type=int, default=100)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = perf_counter()

    assert_not_locked_val2_manifest(VPRG_MANIFEST_PATH)
    manifest = json.loads(VPRG_MANIFEST_PATH.read_text(encoding="utf-8"))
    blinded_queries = [{"sentences": list(q["sentences"])} for q in manifest["queries"]]

    qbank_npz = np.load(QUERY_BANK_PATH, allow_pickle=False)
    qbank = {k: np.asarray(qbank_npz[k], dtype=np.float32) for k in qbank_npz.files}

    print("[H-CORE-1] Loading VPRG Dev (N=4,885) 48f features...", flush=True)
    all_bbs = ("pe_bigg", "pe_l", "sig400")
    gallery_ids = [str(g["video_id"]) for g in manifest["gallery_items"]]
    gallery_feats, text_embs = load_gallery_features_and_texts(manifest, TUNE_FEAT_DIR, backbones=all_bbs)

    print("[H-CORE-1] Packing frames & fitting train_clean hubness stats (ONCE per backbone)...", flush=True)
    t_hub0 = perf_counter()
    frames_by_bb: dict[str, np.ndarray] = {}
    hub_stats: dict[str, FrameHubnessStats] = {}
    for b in all_bbs:
        f_mat = _l2_rows(np.stack([gallery_feats[v][b].astype(np.float32) for v in gallery_ids], axis=0))
        frames_by_bb[b] = f_mat
        hub_stats[b] = fit_frame_hubness_stats(
            f_mat,
            qbank[f"{b}_clauses"],
            split_name="train_clean",
            backbone=b,
            max_queries=MAX_HUB_QUERIES,
            seed=SEED,
            video_chunk_size=256,
        )
        print(f"  [hub_fit] bb={b} done (n_q={hub_stats[b].n_queries})", flush=True)
    t_hub_sec = perf_counter() - t_hub0

    print("[H-CORE-1] Precomputing batched per-sentence stats (raw & hubcal)...", flush=True)
    precomp = _precompute_per_backbone_vprg_stats(
        blinded_queries, frames_by_bb, hub_stats, text_embs, all_bbs, sent_chunk=256, windows=(1, 3, 7)
    )

    print("[H-CORE-1] Running VPRG Dev 3-BB ablation...", flush=True)
    preds_3bb = json.loads((VPRG_BASELINES_DIR / "vpg_v5_3bb/preds.json").read_text(encoding="utf-8"))
    vprg_3bb = _run_vprg_ablation_for_backbones(
        manifest, gallery_ids, frames_by_bb, hub_stats, text_embs, precomp, all_bbs, preds_3bb,
        drop_dtw_top_n=args.drop_dtw_top_n,
    )
    vprg_3bb["hub_fit_sec_shared"] = round(t_hub_sec, 3)

    print("[H-CORE-1] Running VPRG Dev 2-BB (pe_l + sig400) ablation...", flush=True)
    preds_2bb = json.loads((VPRG_BASELINES_DIR / "vpg_v5_2bb/preds.json").read_text(encoding="utf-8"))
    vprg_2bb = _run_vprg_ablation_for_backbones(
        manifest, gallery_ids, frames_by_bb, hub_stats, text_embs, precomp, ("pe_l", "sig400"), preds_2bb,
        drop_dtw_top_n=args.drop_dtw_top_n,
    )

    # Free big gallery arrays before Tune 200q
    del frames_by_bb, gallery_feats, precomp

    h1_3bb_ref = json.loads((VPRG_BASELINES_DIR / "vpg_v5_3bb_h1/eval.json").read_text(encoding="utf-8"))
    h1_2bb_ref = json.loads((VPRG_BASELINES_DIR / "vpg_v5_2bb_h1/eval.json").read_text(encoding="utf-8"))

    print("[H-CORE-1] Running Tune 200q Top-20 reranking ablation...", flush=True)
    tune_200 = _compute_hubcal_ablation_tune200(qbank, backbones=all_bbs)

    elapsed = perf_counter() - t_all
    results = {
        "experiment_id": "H-CORE-1_HubCal_SoftDrop",
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "hub_max_queries": MAX_HUB_QUERIES,
        "elapsed_sec": round(elapsed, 2),
        "transductive_references_NOT_single_query_invariant": {
            "vpg_v5_3bb_h1": {
                "vr_metrics": h1_3bb_ref["vr_metrics"],
                "R@10_IoU0.5": h1_3bb_ref["vprg_metrics_strict_1p_t2v"]["R@10_IoU0.5"],
                "R@100_IoU0.5": h1_3bb_ref["vprg_metrics_strict_1p_t2v"]["R@100_IoU0.5"],
            },
            "vpg_v5_2bb_h1": {
                "vr_metrics": h1_2bb_ref["vr_metrics"],
                "R@10_IoU0.5": h1_2bb_ref["vprg_metrics_strict_1p_t2v"]["R@10_IoU0.5"],
                "R@100_IoU0.5": h1_2bb_ref["vprg_metrics_strict_1p_t2v"]["R@100_IoU0.5"],
            },
        },
        "vprg_dev_3bb": vprg_3bb,
        "vprg_dev_2bb": vprg_2bb,
        "tune_200q": tune_200,
    }
    atomic_write_text(json.dumps(results, indent=2), out_dir / "results.json")

    receipt = build_experiment_receipt(
        experiment_id="H-CORE-1_HubCal_SoftDrop",
        hypothesis_id="H-CORE-1",
        split="VPRG Dev (N=4885) + Tune 200q (N=220)",
        n_queries=400,
        seed=SEED,
        metrics={
            "vprg_3bb_d1_0_r10_05": vprg_3bb["arms"]["D1-0_base_calibrated"]["vprg_metrics"]["R@10_IoU0.5"],
            "vprg_3bb_d1_3_pure_r10_05": vprg_3bb["arms"]["D1-3_hubcal_softdrop_pure"]["vprg_metrics"]["R@10_IoU0.5"],
            "vprg_3bb_d1_3_hyb_r10_05": vprg_3bb["arms"]["D1-3_base_plus_hubcal_softdrop"]["vprg_metrics"]["R@10_IoU0.5"],
            "vprg_2bb_d1_0_r10_05": vprg_2bb["arms"]["D1-0_base_calibrated"]["vprg_metrics"]["R@10_IoU0.5"],
            "vprg_2bb_d1_3_hyb_r10_05": vprg_2bb["arms"]["D1-3_base_plus_hubcal_softdrop"]["vprg_metrics"]["R@10_IoU0.5"],
            "tune_d1_0_fc1": tune_200["arms"]["D1-0_V5G_baseline"]["FC@1"],
            "tune_d1_3_fc1": tune_200["arms"]["D1-3_V5G_rerank_hubcal_softdrop"]["FC@1"],
        },
        stats={
            "single_query_invariance_max_diff_3bb": vprg_3bb["single_query_invariance_max_diff"],
            "single_query_invariance_max_diff_2bb": vprg_2bb["single_query_invariance_max_diff"],
            "query_bank_sha256": _sha256_file(QUERY_BANK_PATH),
            "vprg_manifest_sha256": _sha256_file(VPRG_MANIFEST_PATH),
            "v5g_preds_sha256": _sha256_file(V5G_PREDS_PATH),
        },
        compute_telemetry={
            "device": "cpu_only",
            "gpu_vram_mib": 0.0,
            "elapsed_sec": round(elapsed, 2),
        },
    )
    atomic_write_text(json.dumps(receipt, indent=2), out_dir / "receipt.json")

    print(f"\n=== H-CORE-1 COMPLETE in {elapsed:.1f}s (invariance_3bb={vprg_3bb['single_query_invariance_max_diff']:.2e}, 2bb={vprg_2bb['single_query_invariance_max_diff']:.2e}) ===")
    for label, blk in (("VPRG Dev 3-BB", vprg_3bb), ("VPRG Dev 2-BB", vprg_2bb)):
        print(f"\n[{label}] lat={blk['latency_ms_per_query']}")
        for tag, ad in blk["arms"].items():
            vr = ad["vr_metrics"]
            vm = ad["vprg_metrics"]
            comp = blk["comparisons_vs_D1_0"].get(tag, {}).get("R@10_IoU0.5", {})
            ci_str = ""
            if comp:
                b = comp["bootstrap"]
                ci_str = f" | d={b['delta_pp']:+.2f} CI95[{b['ci95_low']:+.2f},{b['ci95_high']:+.2f}] p={comp['mcnemar_p']:.4f}"
            print(
                f"  {tag:32s} | VR@1/10/100={vr['VR_R@1']:5.2f}/{vr['VR_R@10']:5.2f}/{vr['VR_R@100']:5.2f} "
                f"| R@1@0.5={vm['R@1_IoU0.5']:5.2f} R@10@0.5={vm['R@10_IoU0.5']:5.2f} R@10@0.7={vm['R@10_IoU0.7']:5.2f} R@100@0.5={vm['R@100_IoU0.5']:5.2f}{ci_str}"
            )
    print(f"\n[Tune 200q Top-20 Rerank] lat={tune_200['latency_ms_per_query_top20']}")
    for tag, ad in tune_200["arms"].items():
        print(
            f"  {tag:32s} | VH@1={ad['VH@1']:5.2f} FC@1={ad['FC@1']:5.2f} Strict={ad['Strict_FC@1']:5.2f} PE@0.5={ad['PE@0.5']:5.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
