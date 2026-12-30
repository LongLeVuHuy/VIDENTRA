"""Evaluate `H-CORE-3` (`OrderDebiasedVPGTransformer`) on `Tune 200q` (Zero-Leakage).

Reuses frozen `R0_e2e` Stage-1 top-20 candidate videos + `tune_dense128` features (C2F Top-5)
and compares strictly against frozen `R0_e2e` (`29.00% / 8.00%`) and `V5_e2e` / `V5_plus_G_e2e`
using `core_research_stats` (10,000x cluster paired bootstrap + Exact McNemar).
Also evaluates `middle PE@0.5` and `concurrent_separated_pairs` (matching `diagnose_core_bottlenecks.py`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.evaluation.chain_diagnostics import compute_chain_ordering_diagnostics
from videntra.benchmarks.tune_workloads import load_tune200_workload
from videntra.storage.feature_store import (
    load_dense128_frame_data as _load_dense128_frame_data,
    load_split_feature_store as _load_split_feature_store,
)

_TUNE_MANIFEST = Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json")
_TUNE_IDS = Path("work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json")


def _load_tune200_workload() -> tuple[list[dict[str, Any]], dict[str, str]]:
    return load_tune200_workload(_TUNE_MANIFEST, _TUNE_IDS, expected_count=200)
from videntra.localization.vpg_training_utils import BACKBONE_DIMS_3BB
from videntra.benchmarks.vprg_cache import assert_not_locked_val2_manifest
from videntra.evaluation.core_research_stats import (
    build_experiment_receipt,
    exact_mcnemar_pvalue,
    paired_cluster_bootstrap,
)
from videntra.evaluation.multievent_evaluator import (
    compute_tiou,
    evaluate_activitynet_full_chain,
)
from videntra.evaluation.vprg_evaluator import evaluate_vprg
from videntra.localization.multiscale_vpg import load_multiscale_vpg_checkpoint
from videntra.localization.vpg_transformer import RELATION_TO_ID, enforce_monotonic_start_order
from videntra.runtime.checkpointing import atomic_write_text

SEED = 20261213
WORK_ROOT = Path("work/activitynet_videocomp_20261124")
R0_DIR = Path("work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/R0_e2e")
V5_DIR = Path("work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_e2e")
V5G_DIR = Path("work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_plus_G_e2e")


def _compute_middle_pe_and_conc(queries: list[dict[str, Any]], preds: dict[str, Any]) -> dict[str, Any]:
    mid_hits = 0
    mid_tot = 0
    first_hits = 0
    first_tot = 0
    last_hits = 0
    last_tot = 0
    conc_sep = 0
    conc_tot = 0
    id_conf = 0
    adj_merge = 0
    dup_pairs = 0
    over2x = 0
    under05x = 0
    short5_hits = 0
    short5_tot = 0
    ev_tot_top1 = 0

    for q in queries:
        qid = str(q["query_id"])
        gt_vid = str(q["video_id"])
        evs = q["events"]
        k_gt = len(evs)
        top_res = (preds.get(qid, {}).get("top_k_results") or [{}])[0]
        if str(top_res.get("video_id", "")) != gt_vid:
            continue
        sp_list = list(top_res.get("event_spans") or [])
        sp_by_cid = {str(s["clause_id"]): s for s in sp_list if s.get("status") != "missing"}

        ord_d = compute_chain_ordering_diagnostics(evs, sp_list, tiou_threshold=0.5)
        conc_sep += int(ord_d["concurrent_separated_pairs"])
        conc_tot += int(ord_d["n_concurrent_pairs"])
        id_conf += int(ord_d["event_identity_confusion_events"])
        adj_merge += int(ord_d["adjacent_merged_pairs"])
        dup_pairs += int(ord_d["duplicate_span_pairs"])

        for k, ev in enumerate(evs):
            cid = str(ev["clause_id"])
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            gd = max(0.1, ge - gs)
            sp = sp_by_cid.get(cid)
            tiou = compute_tiou(float(sp["start_sec"]), float(sp["end_sec"]), gs, ge) if sp else 0.0
            hit = int(tiou >= 0.5)
            ev_tot_top1 += 1
            if sp:
                pd = max(0.0, float(sp["end_sec"]) - float(sp["start_sec"]))
                if pd > 2.0 * gd:
                    over2x += 1
                elif pd < 0.5 * gd:
                    under05x += 1
            if gd < 5.0:
                short5_tot += 1
                short5_hits += hit
            if k == 0:
                first_tot += 1
                first_hits += hit
            elif k == k_gt - 1:
                last_tot += 1
                last_hits += hit
            else:
                mid_tot += 1
                mid_hits += hit

    return {
        "first_pe_05": round(100.0 * first_hits / max(1, first_tot), 2),
        "middle_pe_05": round(100.0 * mid_hits / max(1, mid_tot), 2),
        "middle_hits": f"{mid_hits}/{mid_tot}",
        "last_pe_05": round(100.0 * last_hits / max(1, last_tot), 2),
        "short_lt5s_pe_05": round(100.0 * short5_hits / max(1, short5_tot), 2),
        "over_2x_count": over2x,
        "under_05x_count": under05x,
        "concurrent_separated_pairs": conc_sep,
        "concurrent_pairs_total": conc_tot,
        "event_identity_confusion_events": id_conf,
        "adjacent_merged_pairs": adj_merge,
        "duplicate_span_pairs": dup_pairs,
        "top1_gt_events": ev_tot_top1,
    }


def extract_k_chain_rates(by_exact_chain_length: dict[str, Any]) -> dict[str, float]:
    """Extract exact `K=3`, `K>=4`, `K>=6` FC@1 rates using official evaluator keys (`queries`, `full_chain_hit_at_1`)."""
    def _hits_and_n(lbl: str) -> tuple[int, int]:
        cell = by_exact_chain_length.get(lbl) or {}
        n_q = int(cell.get("queries", cell.get("count", 0)))
        if "full_chain_hit_count" in cell:
            h_q = int(cell["full_chain_hit_count"])
        else:
            h_q = int(round(float(cell.get("full_chain_hit_at_1", 0.0)) * n_q))
        return h_q, n_q

    k3_h, k3_n = _hits_and_n("3")
    k4_h = sum(_hits_and_n(lbl)[0] for lbl in ("4", "5", ">=6"))
    k4_n = sum(_hits_and_n(lbl)[1] for lbl in ("4", "5", ">=6"))
    k6_h, k6_n = _hits_and_n(">=6")
    return {
        "K=3_FC@1": round(100.0 * k3_h / max(1, k3_n), 2),
        "K>=4_FC@1": round(100.0 * k4_h / max(1, k4_n), 2),
        "K>=4_hits": f"{k4_h}/{k4_n}",
        "K>=6_FC@1": round(100.0 * k6_h / max(1, k6_n), 2),
        "K>=6_hits": f"{k6_h}/{k6_n}",
    }


def eval_vprg_dev_4885(
    model: torch.nn.Module,
    *,
    dev: torch.device,
    out_dir: Path,
    use_bf16: bool,
    proposals_filename: str = "vprg_proposals_hcore4.json",
) -> dict[str, Any]:
    """Evaluate checkpoint on `VPRG Dev (N=4,885, 48f)` using official `evaluate_vprg(strict_1p_t2v)`."""
    from scripts.eval_vprg_benchmark import compute_paragraph_similarity_matrix, load_gallery_features_and_texts
    from videntra.benchmarks.vprg_ranking import (
        DEFAULT_QUERY_BANK_PATH as QUERY_BANK_PATH,
        DEFAULT_TUNE_FEAT_DIR as TUNE_FEAT_DIR,
        DEFAULT_VPRG_BASELINES_DIR as VPRG_BASELINES_DIR,
        DEFAULT_VPRG_MANIFEST_PATH as VPRG_MANIFEST_PATH,
        rank_single_query as _rank_single_query,
        row_zscore as _row_zscore,
    )
    from videntra.retrieval.hubcal_alignment import apply_frame_hubness_calibration, fit_frame_hubness_stats

    assert_not_locked_val2_manifest(VPRG_MANIFEST_PATH)
    manifest = json.loads(VPRG_MANIFEST_PATH.read_text(encoding="utf-8"))
    queries = list(manifest["queries"])
    g_items = list(manifest["gallery_items"])
    g_ids = [str(it["video_id"]) for it in g_items]
    use_bbs = ("pe_bigg", "pe_l", "sig400")
    gallery_feats, text_embs = load_gallery_features_and_texts(manifest, TUNE_FEAT_DIR, backbones=use_bbs)

    # Localize on GT video for each paragraph (strict_1p_t2v protocol matches VPG v5 baseline!)
    proposals_by_vid: dict[str, list[list[float]]] = {}
    short10_hits = 0
    short10_tot = 0
    over15_cnt = 0
    all_ev_cnt = 0

    model.eval()
    with torch.inference_mode():
        for q in queries:
            vid = str(q["video_id"])
            fd = gallery_feats[vid]
            sents = [str(s).strip() for s in q["sentences"]]
            ts_np = np.asarray(fd["pts_sec"], dtype=np.float32)
            dur_v = max(1.0, float(fd.get("duration_sec", 0.0)), float(ts_np[-1]))
            fe_t = {b: torch.from_numpy(np.asarray(fd[b], dtype=np.float32)).unsqueeze(0).to(dev) for b in use_bbs}
            ce_t = {b: torch.from_numpy(np.stack([text_embs[b][s] for s in sents], axis=0)).unsqueeze(0).to(dev) for b in use_bbs}
            pts_t = torch.from_numpy(ts_np).unsqueeze(0).to(dev)
            dur_t = torch.tensor([dur_v], dtype=torch.float32, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(frame_embs=fe_t, clause_embs=ce_t, pts_sec=pts_t, duration_sec=dur_t)
            sp_np = out["pred_spans"][0].float().cpu().numpy().astype(np.float64) * dur_v
            sp_np = enforce_monotonic_start_order(sp_np, dur_v)
            proposals_by_vid[vid] = [[round(float(s), 4), round(float(e), 4)] for s, e in sp_np]
            for (gs, ge), (ps, pe) in zip(q["timestamps"], sp_np):
                gd = max(0.1, float(ge) - float(gs))
                pd = max(0.1, float(pe) - float(ps))
                tiou = compute_tiou(float(ps), float(pe), float(gs), float(ge))
                all_ev_cnt += 1
                if pd > 1.5 * gd:
                    over15_cnt += 1
                if gd < 10.0:
                    short10_tot += 1
                    if tiou >= 0.5:
                        short10_hits += 1

    # Official 3-BB base ranking + video-clustered comparison
    blinded_queries = [{"video_id": str(q["video_id"]), "sentences": [str(s).strip() for s in q["sentences"]]} for q in queries]
    base_sim = compute_paragraph_similarity_matrix(blinded_queries, g_ids, gallery_feats, text_embs, use_bbs)
    ranked_base = {str(q["video_id"]): _rank_single_query(base_sim[qi], g_ids) for qi, q in enumerate(queries)}

    gt_list = [
        {
            "video_id": str(q["video_id"]),
            "duration": float(q["duration"]),
            "sentences": [str(s).strip() for s in q["sentences"]],
            "timestamps": q["timestamps"],
        }
        for q in queries
    ]
    vprg_base = evaluate_vprg(
        gt_list,
        ranked_videos_by_query=ranked_base,
        proposals_by_query=proposals_by_vid,
        mode="strict_1p_t2v",
        iou_thresholds=(0.3, 0.5, 0.7),
        recall_cutoffs=(1, 5, 10, 100),
    )

    # Save proposals for zero-cost D1-1b / H-CORE-6 re-ranking
    atomic_write_text(json.dumps(proposals_by_vid) + "\n", out_dir / proposals_filename)

    # Optional VPRG + D1-1b non-transductive hubcal (using saved train_clean query bank)
    vprg_d11b: dict[str, Any] | None = None
    vprg_d11b_boot: dict[str, Any] | None = None
    if QUERY_BANK_PATH.is_file():
        try:
            qbank_doc = np.load(QUERY_BANK_PATH)
            # Match eval_hcore1_hubcal_softdrop.py exact (N_g, M, D) frame-hubness contract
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

            n_g = len(g_ids)
            n_sents = len(all_sents)
            hub_sim = np.zeros_like(base_sim, dtype=np.float32)
            ok_qb = True
            for b in use_bbs:
                key = f"{b}_clauses" if f"{b}_clauses" in qbank_doc.files else (b if b in qbank_doc.files else None)
                if key is None:
                    ok_qb = False
                    break
                frames_b = np.stack([np.asarray(gallery_feats[vid][b], dtype=np.float32) for vid in g_ids], axis=0)
                m_f = int(frames_b.shape[1])
                qb_arr = qbank_doc[key].astype(np.float32)
                hub_stats = fit_frame_hubness_stats(
                    frames_b, qb_arr, split_name="train_clean", backbone=b, max_queries=2000, seed=SEED
                )
                f_flat = frames_b.reshape(n_g * m_f, -1)
                t_mat = np.stack([text_embs[b][s] for s in all_sents], axis=0).astype(np.float32)
                mu_f = hub_stats.mu[:, :, None]
                sd_f = np.maximum(1e-6, hub_stats.sigma[:, :, None])
                k_top = min(6, m_f)
                cal_top = np.empty((n_g, n_sents), dtype=np.float32)
                for s_st in range(0, n_sents, 256):
                    s_en = min(n_sents, s_st + 256)
                    raw_blk = (f_flat @ t_mat[s_st:s_en].T).reshape(n_g, m_f, s_en - s_st)
                    cal_blk = (raw_blk - mu_f) / sd_f
                    cp = np.partition(cal_blk, m_f - k_top, axis=1)[:, m_f - k_top :, :]
                    cal_top[:, s_st:s_en] = cp.mean(axis=1)
                bb_q = np.empty((len(q_sent_idxs), n_g), dtype=np.float32)
                for qi, idxs in enumerate(q_sent_idxs):
                    bb_q[qi] = cal_top[:, idxs].mean(axis=1)
                hub_sim += (1.0 / len(use_bbs)) * bb_q
                del frames_b, f_flat, cal_top

            if ok_qb:
                ranked_d11b = {
                    str(q["video_id"]): _rank_single_query(0.5 * _row_zscore(base_sim[qi]) + 0.5 * _row_zscore(hub_sim[qi]), g_ids)
                    for qi, q in enumerate(queries)
                }
                ev_d11b = evaluate_vprg(
                    gt_list,
                    ranked_videos_by_query=ranked_d11b,
                    proposals_by_query=proposals_by_vid,
                    mode="strict_1p_t2v",
                    iou_thresholds=(0.3, 0.5, 0.7),
                    recall_cutoffs=(1, 5, 10, 100),
                )
                vprg_d11b = ev_d11b.get("metrics")
                if "R@10_IoU0.5" in ev_d11b.get("per_sentence_hits", {}) and "R@10_IoU0.5" in vprg_base.get("per_sentence_hits", {}):
                    vprg_d11b_boot = paired_cluster_bootstrap(
                        vprg_base["per_sentence_hits"]["R@10_IoU0.5"],
                        ev_d11b["per_sentence_hits"]["R@10_IoU0.5"],
                        ev_d11b["sentence_video_ids"],
                        n_resamples=10000,
                        seed=SEED,
                    )
        except Exception as exc:
            print(f"[Eval VPRG D1-1b] skipped ({exc})", flush=True)

    # Compare vs frozen VPG v5 3-BB baseline metrics if available (video-clustered!)
    ref_summary: dict[str, Any] = {}
    ref_path = VPRG_BASELINES_DIR / "vpg_v5_3bb_strict_1p_t2v.json"
    if not ref_path.is_file():
        candidates = sorted(VPRG_BASELINES_DIR.glob("*3bb*.json"))
        if candidates:
            ref_path = candidates[0]
    if ref_path.is_file():
        ref_summary = json.loads(ref_path.read_text(encoding="utf-8"))

    # Video-clustered bootstrap on VPRG R@10@0.5 vs frozen baseline if sentence hits exist
    ref_hits = ref_summary.get("per_sentence_hits") if isinstance(ref_summary, dict) else None
    vprg_boot: dict[str, Any] | None = None
    if isinstance(ref_hits, dict) and "R@10_IoU0.5" in ref_hits and "R@10_IoU0.5" in vprg_base.get("per_sentence_hits", {}):
        vprg_boot = paired_cluster_bootstrap(
            ref_hits["R@10_IoU0.5"],
            vprg_base["per_sentence_hits"]["R@10_IoU0.5"],
            vprg_base["sentence_video_ids"],
            n_resamples=10000,
            seed=SEED,
        )

    res = {
        "n_paragraphs": len(queries),
        "n_gallery": len(g_ids),
        "n_events": all_ev_cnt,
        "gt_lt10s_cond05": round(100.0 * short10_hits / max(1, short10_tot), 2),
        "gt_lt10s_hits": f"{short10_hits}/{short10_tot}",
        "over_15x_pct": round(100.0 * over15_cnt / max(1, all_ev_cnt), 2),
        "vprg_3bb_raw_ranking": vprg_base.get("metrics"),
        "vprg_3bb_plus_d11b": vprg_d11b,
        "vprg_d11b_vs_raw_r10_05_cluster_boot": vprg_d11b_boot,
        "vprg_r10_05_cluster_boot_vs_ref": vprg_boot,
        "ref_vpg_v5_3bb_path": str(ref_path) if ref_path.is_file() else None,
        "ref_vpg_v5_3bb": ref_summary.get("metrics") or ref_summary.get("vprg_metrics") if isinstance(ref_summary, dict) else None,
    }
    atomic_write_text(json.dumps(res, indent=2) + "\n", out_dir / "vprg_dev_4885.json")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate H-CORE-3/4 OrderDebiased/MSTrident VPG on Tune 200q (+ optional VPRG Dev).")
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("work/experiments/hcore3_order_debiased/eval_tune200q"))
    parser.add_argument("--top-k-rerank", type=int, default=5)
    parser.add_argument("--rerank-alpha", type=float, default=0.25)
    parser.add_argument("--rerank-weight", type=float, default=0.35)
    parser.add_argument("--apply-order-proj", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-vprg-dev", action="store_true")
    parser.add_argument("--vprg-proposals-name", default="vprg_proposals_hcore4.json")
    parser.add_argument("--hypothesis-id", default="")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    queries, _texts = _load_tune200_workload()
    tune_store = _load_split_feature_store(WORK_ROOT, "tune")
    dense_fdata = _load_dense128_frame_data(WORK_ROOT, "tune")
    fdata = tune_store["frame_data"]
    tmap = tune_store["text_str_to_idx"]
    tvecs = tune_store["text_vecs"]

    r0_preds_doc = json.loads((R0_DIR / "preds.json").read_text(encoding="utf-8"))
    r0_preds = r0_preds_doc["preds"]
    gallery = set(r0_preds_doc["gallery"])
    v5_preds = json.loads((V5_DIR / "preds.json").read_text(encoding="utf-8"))["preds"]
    v5g_preds = json.loads((V5G_DIR / "preds.json").read_text(encoding="utf-8"))["preds"]

    model = load_multiscale_vpg_checkpoint(args.ckpt_path, device=dev).eval()
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    preds_new: dict[str, Any] = {}
    state_npz: dict[str, np.ndarray] = {}
    if hasattr(model, "prepost_delta") and getattr(model.prepost_delta, "state_mode", "") == "query_conditioned":
        state_npz["meta__alpha_state"] = np.array([float(model.prepost_delta.alpha_state.detach().cpu().item())], dtype=np.float32)
        state_npz["meta__q_proj_weight"] = model.prepost_delta.q_proj.weight.detach().float().cpu().numpy()
        state_npz["meta__v_proj_weight"] = model.prepost_delta.v_proj.weight.detach().float().cpu().numpy()
    lat_ms: list[float] = []

    with torch.inference_mode():
        for i, q in enumerate(queries, 1):
            qid = str(q["query_id"])
            evs = list(q["events"])
            etxts = [str(ev["text"]).strip() for ev in evs]
            cids = [str(ev["clause_id"]) for ev in evs]
            rels = ["start" if j == 0 else str(ev.get("relation_to_prev", "before")) for j, ev in enumerate(evs)]
            rel_ids = torch.tensor([[RELATION_TO_ID.get(r, 1) for r in rels]], dtype=torch.long, device=dev)
            w_cnt = np.array([max(1.0, float(len(t.split()))) for t in etxts], dtype=np.float32)
            ws_t = torch.from_numpy((w_cnt / max(1.0, float(w_cnt.sum()))).reshape(1, -1)).to(dev)

            t_idxs = [int(tmap[t]) for t in etxts]
            cl_embs = {
                b: torch.from_numpy(np.asarray(tvecs[b][t_idxs], dtype=np.float32)).unsqueeze(0).to(dev)
                for b in BACKBONE_DIMS_3BB
            }

            base_ranked = list(r0_preds[qid]["ranked_video_ids"])
            t_q0 = perf_counter()
            entries: list[dict[str, Any]] = []
            for rank_idx, vid in enumerate(base_ranked):
                if rank_idx < int(args.top_k_rerank):
                    fkey = f"full::{vid}"
                    fd = dense_fdata.get(fkey) or fdata.get(fkey)
                    if fd is None:
                        entries.append({"video_id": vid, "vid_match": 0.0, "event_spans": [], "rank0": rank_idx})
                        continue
                    ts_np = np.asarray(fd["pts_sec"], dtype=np.float32)
                    dur_v = max(1.0, float(fd.get("duration", 0.0)), float(ts_np[-1]))
                    fe_t = {
                        b: torch.from_numpy(np.asarray(fd[b], dtype=np.float32)).unsqueeze(0).to(dev)
                        for b in BACKBONE_DIMS_3BB
                    }
                    pts_t = torch.from_numpy(ts_np).unsqueeze(0).to(dev)
                    dur_t = torch.tensor([dur_v], dtype=torch.float32, device=dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        out = model(
                            frame_embs=fe_t,
                            clause_embs=cl_embs,
                            pts_sec=pts_t,
                            duration_sec=dur_t,
                            word_shares=ws_t,
                            rel_ids=rel_ids,
                        )
                    sp_np = out["pred_spans"][0].float().cpu().numpy().astype(np.float64) * dur_v
                    if args.apply_order_proj:
                        sp_np = enforce_monotonic_start_order(sp_np, dur_v, relations_to_prev=rels)
                    vm_val = float(torch.sigmoid(out["video_match_logit"][0].float()).item())
                    has_pp = "prepost_delta_v" in out
                    has_qdir = "q_state_dir" in out
                    pp_dv = out["prepost_delta_v"][0].float().cpu().numpy() if has_pp else None
                    pp_qdir = out["q_state_dir"][0].float().cpu().numpy() if has_qdir else None
                    pp_cos = out["prepost_state_cos"][0].float().cpu().numpy().tolist() if "prepost_state_cos" in out else None
                    pp_val = out["prepost_valid_mask"][0].cpu().numpy().tolist() if has_pp else None
                    pp_res = out["prepost_logit_resid"][0].float().cpu().numpy().tolist() if has_pp else None
                    if has_qdir and "v_mod" in out:
                        vm_np = out["v_mod"][0].float().cpu().numpy()
                        skey = f"{qid}__{vid}"
                        state_npz[f"v_mod__{skey}"] = vm_np.astype(np.float16)
                        if "meta__v_proj_weight" in state_npz:
                            w_v = state_npz["meta__v_proj_weight"]
                            state_npz[f"v_state_seq__{skey}"] = (vm_np @ w_v.T).astype(np.float16)
                        state_npz[f"pts_sec__{skey}"] = ts_np.astype(np.float32)
                        state_npz[f"duration_sec__{skey}"] = np.array([dur_v], dtype=np.float32)
                    spans_d = []
                    for k in range(len(evs)):
                        sd: dict[str, Any] = {
                            "clause_id": cids[k],
                            "start_sec": round(float(sp_np[k, 0]), 4),
                            "end_sec": round(float(sp_np[k, 1]), 4),
                            "status": "supported",
                        }
                        if pp_qdir is not None:
                            qvec = [round(float(x), 6) for x in pp_qdir[k].tolist()]
                            sd["q_state_dir"] = qvec
                            sd["state_dir_vec"] = qvec
                        if pp_dv is not None and pp_val is not None and pp_res is not None:
                            if pp_qdir is None:
                                sd["state_dir_vec"] = [round(float(x), 6) for x in pp_dv[k].tolist()]
                            else:
                                sd["prepost_delta_vec"] = [round(float(x), 6) for x in pp_dv[k].tolist()]
                            sd["prepost_valid"] = bool(pp_val[k])
                            sd["prepost_logit_resid"] = round(float(pp_res[k]), 6)
                            if pp_cos is not None:
                                sd["prepost_state_cos"] = round(float(pp_cos[k]), 6)
                        spans_d.append(sd)
                    entries.append({"video_id": vid, "vid_match": vm_val, "event_spans": spans_d, "rank0": rank_idx})
                else:
                    entries.append({"video_id": vid, "vid_match": 0.0, "event_spans": [], "rank0": rank_idx})

            # Match-score rerank strictly inside Top-K (same fixed-retrieval ranking base as VPG v5)
            head = entries[: int(args.top_k_rerank)]
            if len(head) >= 2 and float(args.rerank_weight) > 0.0:
                vms = [e["vid_match"] for e in head]
                mu_v, sd_v = float(np.mean(vms)), max(1e-4, float(np.std(vms)))
                # Preserve base rank order prior smoothly + z-scored match score
                head_sorted = sorted(
                    head,
                    key=lambda e: -(
                        -float(args.rerank_alpha) * float(e["rank0"])
                        + float(args.rerank_weight) * ((e["vid_match"] - mu_v) / sd_v)
                    ),
                )
                ordered = head_sorted + entries[int(args.top_k_rerank) :]
            else:
                ordered = entries

            if dev.type == "cuda":
                torch.cuda.synchronize()
            lat_ms.append((perf_counter() - t_q0) * 1000.0)
            preds_new[qid] = {
                "ranked_video_ids": [e["video_id"] for e in ordered],
                "top_k_results": [{"video_id": e["video_id"], "event_spans": e["event_spans"]} for e in ordered],
            }
            if i == 1 or i % 50 == 0:
                print(f"[H-CORE-3 Eval] {i}/200 ms={lat_ms[-1]:.1f}", flush=True)

    vprg_res: dict[str, Any] | None = None
    if args.eval_vprg_dev:
        print("[Eval] Running official VPRG Dev (N=4,885, 48f) evaluation...", flush=True)
        vprg_res = eval_vprg_dev_4885(
            model, dev=dev, out_dir=args.out_dir, use_bf16=use_bf16,
            proposals_filename=args.vprg_proposals_name,
        )

    peak_alloc = round(torch.cuda.max_memory_allocated(dev) / (2**20), 2) if dev.type == "cuda" else 0.0
    peak_resv = round(torch.cuda.max_memory_reserved(dev) / (2**20), 2) if dev.type == "cuda" else 0.0
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    ev_new = evaluate_activitynet_full_chain(queries, preds_new, indexed_video_ids=gallery)
    ev_r0 = evaluate_activitynet_full_chain(queries, r0_preds, indexed_video_ids=gallery)
    ev_v5 = evaluate_activitynet_full_chain(queries, v5_preds, indexed_video_ids=gallery)
    ev_v5g = evaluate_activitynet_full_chain(queries, v5g_preds, indexed_video_ids=gallery)

    diag_new = _compute_middle_pe_and_conc(queries, preds_new)
    diag_r0 = _compute_middle_pe_and_conc(queries, r0_preds)
    diag_v5 = _compute_middle_pe_and_conc(queries, v5_preds)
    diag_v5g = _compute_middle_pe_and_conc(queries, v5g_preds)

    groups = [str(q["source_group_id"]) for q in queries]
    stats_out: dict[str, Any] = {}
    for bname, ev_b in (("R0_e2e", ev_r0), ("V5_e2e", ev_v5), ("V5_plus_G_e2e", ev_v5g)):
        stats_out[f"vs_{bname}"] = {
            "fc1_boot": paired_cluster_bootstrap(ev_b["per_query_hits"], ev_new["per_query_hits"], groups, n_resamples=10000, seed=SEED),
            "fc1_mcnemar_p": round(exact_mcnemar_pvalue(ev_b["per_query_hits"], ev_new["per_query_hits"]), 6),
            "strict_boot": paired_cluster_bootstrap(ev_b["per_query_strict_hits"], ev_new["per_query_strict_hits"], groups, n_resamples=10000, seed=SEED),
            "strict_mcnemar_p": round(exact_mcnemar_pvalue(ev_b["per_query_strict_hits"], ev_new["per_query_strict_hits"]), 6),
        }

    p50, p95 = np.percentile(lat_ms, [50, 95]).round(2).tolist()
    k_rates = extract_k_chain_rates(ev_new["by_exact_chain_length"])

    summary_metrics = {
        "VH@1": round(100.0 * float(ev_new["retrieval"]["r_at_1"]), 2),
        "FC@1": round(100.0 * float(ev_new["full_chain_hit_at_1"]), 2),
        "Strict_FC@1": round(100.0 * float(ev_new["full_chain_hit_at_1_strict_order"]), 2),
        "PE@0.5": round(100.0 * float(ev_new["per_event_tiou_05_rate"]), 2),
        "e2e_mean_tiou": round(100.0 * float(ev_new["e2e_mean_tiou"]), 2),
        **k_rates,
        **diag_new,
    }
    hyp_id = args.hypothesis_id.strip() or ("H-CORE-4" if vprg_res is not None else "H-CORE-3")
    receipt = build_experiment_receipt(
        experiment_id="multiscale_vpg_eval_tune200q",
        hypothesis_id=hyp_id,
        split="tune_200q" + ("+vprg_dev_4885" if vprg_res is not None else ""),
        n_queries=len(queries),
        seed=SEED,
        metrics={
            "tune_200q": summary_metrics,
            "vprg_dev_4885": vprg_res,
            "baselines_diag": {"R0_e2e": diag_r0, "V5_e2e": diag_v5, "V5_plus_G_e2e": diag_v5g},
        },
        stats=stats_out,
        compute_telemetry={"latency_p50_ms": p50, "latency_p95_ms": p95, "peak_vram_alloc_mib": peak_alloc, "peak_vram_resv_mib": peak_resv},
        artifact_paths={"ckpt_path": str(args.ckpt_path), "out_dir": str(args.out_dir)},
    )
    state_npz_path: Path | None = None
    if state_npz:
        state_npz_path = args.out_dir / "state_features_tune200q.npz"
        np.savez_compressed(state_npz_path, **state_npz)
    proposals_payload: dict[str, Any] = {"preds": preds_new, "gallery": sorted(gallery)}
    if state_npz_path is not None:
        proposals_payload["state_features_npz"] = str(state_npz_path)
        proposals_payload["state_dir_source"] = "query_conditioned"
    atomic_write_text(json.dumps({"preds": preds_new, "gallery": sorted(gallery)}, ensure_ascii=False), args.out_dir / "preds.json")
    atomic_write_text(json.dumps(proposals_payload, ensure_ascii=False), args.out_dir / "proposals_tune200q.json")
    atomic_write_text(json.dumps(receipt, indent=2) + "\n", args.out_dir / "eval_receipt.json")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
