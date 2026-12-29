"""Phase 3: Read-only quantitative root-cause analysis on frozen Tune 200q predictions.

Zero Leakage: reads GT only inside this post-inference diagnostic script to decompose
all 16 failure modes, stratify across 12 axes, and verify Hypotheses H1-H6.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import compute_tiou, evaluate_activitynet_full_chain
from videntra.localization.vpg_transformer import (
    JointVPGTransformerGrounder,
    compute_seed_consensus_scores,
    encode_relation_id,
)
from videntra.query.rules import decompose_query_event_chain
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

ROOT = Path("work/activitynet_videocomp_20261124")
MANIFEST = ROOT / "splits/tune_manifest.json"
AUDIT_DIR = Path("work/experiments/audit_20261213")
OUT_DIR = Path("work/experiments/phase3_root_cause_20261213")
DB_PATH = Path("data/processed/catalog/corpus_metadata.db")


def _bucket_k(k: int) -> str:
    return ">=6" if k >= 6 else str(k)


def _bucket_vid_dur(d: float) -> str:
    if d < 60.0:
        return "<60s"
    if d < 120.0:
        return "60-120s"
    if d < 180.0:
        return "120-180s"
    return ">=180s"


def _bucket_ev_dur(d: float) -> str:
    if d < 5.0:
        return "<5s"
    if d < 15.0:
        return "5-15s"
    if d < 30.0:
        return "15-30s"
    return ">=30s"


def _bucket_rel_dur(r: float) -> str:
    if r < 0.10:
        return "<0.10"
    if r < 0.25:
        return "0.10-0.25"
    if r < 0.45:
        return "0.25-0.45"
    return ">=0.45"


def _bucket_tokens(n_tok: int) -> str:
    if n_tok < 30:
        return "<30"
    if n_tok < 50:
        return "30-49"
    if n_tok < 70:
        return "50-69"
    return ">=70"


def _duration_only_ceiling_ok(pred_center: float, gs: float, ge: float, v_dur: float) -> bool:
    """Check whether ANY symmetric span `[c - h, c + h]` around fixed `pred_center` can achieve tIoU >= 0.5."""
    if not (gs <= pred_center <= ge):
        return False
    # Exact check over grid of half-widths h
    gt_len = max(1e-6, ge - gs)
    for h in np.linspace(0.25, max(gt_len, v_dur), 400):
        ps = max(0.0, pred_center - h)
        pe = min(v_dur, pred_center + h)
        if compute_tiou(ps, pe, gs, ge) >= 0.5:
            return True
    return False


def _load_ocr_asr_presence(db_path: Path, video_ids: list[str]) -> dict[str, dict[str, bool]]:
    out = {v: {"ocr": False, "asr": False} for v in video_ids}
    if not db_path.exists():
        return out
    conn = sqlite3.connect(str(db_path))
    try:
        ocr_vids = {str(r[0]) for r in conn.execute("SELECT DISTINCT video_id FROM OCRObservations").fetchall()}
        asr_vids = {str(r[0]) for r in conn.execute("SELECT DISTINCT video_id FROM ASRSegments").fetchall()}
        for v in video_ids:
            out[v] = {"ocr": v in ocr_vids, "asr": v in asr_vids}
    finally:
        conn.close()
    return out


def _extract_dense_curves_and_seed_signals(
    queries: list[dict[str, Any]],
    preds_auto: dict[str, Any],
    telemetry_auto: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Run read-only diagnostic pass on top-1 predicted videos to capture seed uncertainty & dense128 peaks."""
    online_enc = OnlineMultiBackboneTextEncoder(device="cpu")
    helper_pipe = UnifiedMultimodalSearchPipeline(
        lazy_load=True,
        device="cuda",
        rules_only=True,
        multibackbone_features_dir=ROOT / "features/tune",
        multibackbone_dense128_dir=ROOT / "features/tune_dense128",
        online_mb_text_encoder=online_enc,
    )
    mb48 = helper_pipe._load_mb_store_from_dir(ROOT / "features/tune")
    mb128 = helper_pipe._load_mb_store_from_dir(ROOT / "features/tune_dense128", fallback_tvecs_dir=ROOT / "features/tune")
    grounder = JointVPGTransformerGrounder.from_dir(ROOT / "vpg_sota_v4/rl", device="cuda")

    diag_by_qid: dict[str, dict[str, Any]] = {}
    for idx, q in enumerate(queries):
        qid = q["query_id"]
        top1_vid = preds_auto[qid]["top_k_results"][0]["video_id"]
        clauses = decompose_query_event_chain(q["query_text"])
        clause_texts = [c.text for c in clauses]
        rels = [c.relation_to_prev for c in clauses]
        k_ev = len(clauses)

        cl_embs, active_bbs, _ = helper_pipe._resolve_or_encode_mb_clauses(mb48, clause_texts)

        f_key = f"full::{top1_vid}" if f"full::{top1_vid}" in mb128["frame_data"] else top1_vid
        fd = mb128["frame_data"][f_key]
        ts = np.asarray(fd["pts_sec"], dtype=np.float64)
        dur = float(fd["duration"])
        f_embs = {b: np.asarray(fd[b], dtype=np.float32) for b in active_bbs if b in fd}

        # Dense cosine curve averaged over active backbones
        sim_sum = None
        bb_curves: dict[str, np.ndarray] = {}
        for b in active_bbs:
            fe = f_embs[b] / np.maximum(1e-6, np.linalg.norm(f_embs[b], axis=-1, keepdims=True))
            ce = cl_embs[b] / np.maximum(1e-6, np.linalg.norm(cl_embs[b], axis=-1, keepdims=True))
            s_b = (ce @ fe.T).astype(np.float64)
            bb_curves[b] = s_b
            sim_sum = s_b if sim_sum is None else (sim_sum + s_b)
        dense_curve = sim_sum / float(len(active_bbs))

        # Per-seed VPG forward pass (read-only) to extract boundary entropy & seed disagreement
        word_counts = np.array([max(1.0, float(len(t.split()))) for t in clause_texts], dtype=np.float32)
        ws_t = torch.from_numpy(word_counts / max(1.0, float(word_counts.sum()))).unsqueeze(0).to("cuda")
        rel_t = torch.tensor([[encode_relation_id(r) for r in rels]], dtype=torch.long, device="cuda")
        f_tens = {b: torch.from_numpy(f_embs[b]).unsqueeze(0).to("cuda") for b in active_bbs}
        c_tens = {b: torch.from_numpy(cl_embs[b]).unsqueeze(0).to("cuda") for b in active_bbs}
        pts_t = torch.from_numpy(ts.astype(np.float32)).unsqueeze(0).to("cuda")
        dur_t = torch.tensor([dur], dtype=torch.float32, device="cuda")

        seed_spans: list[np.ndarray] = []
        bp_acc = np.zeros((k_ev,), dtype=np.float64)
        p_start_acc = np.zeros((k_ev, len(ts)), dtype=np.float64)
        p_end_acc = np.zeros((k_ev, len(ts)), dtype=np.float64)
        with torch.no_grad():
            for mdl in grounder.models:
                out = mdl(
                    frame_embs=f_tens,
                    clause_embs=c_tens,
                    pts_sec=pts_t,
                    duration_sec=dur_t,
                    word_shares=ws_t,
                    rel_ids=rel_t,
                )
                seed_spans.append(out["pred_spans"][0].detach().cpu().numpy().astype(np.float64) * dur)
                bp_acc += out["clause_boundary_precision"][0].detach().cpu().numpy().astype(np.float64)
                p_start_acc += out["p_start_global"][0].detach().cpu().numpy().astype(np.float64)
                p_end_acc += out["p_end_global"][0].detach().cpu().numpy().astype(np.float64)
        n_m = float(len(grounder.models))
        seed_cons = compute_seed_consensus_scores(seed_spans)
        seed_arr = np.stack(seed_spans, axis=0)  # (3, K, 2)
        center_std = np.std(0.5 * (seed_arr[:, :, 0] + seed_arr[:, :, 1]), axis=0)

        diag_by_qid[qid] = {
            "top1_vid": top1_vid,
            "duration_sec": dur,
            "timestamps_sec": ts,
            "dense_curve": dense_curve,
            "seed_consensus": seed_cons,
            "center_std": center_std,
            "boundary_precision": bp_acc / n_m,
            "p_start_global": p_start_acc / n_m,
            "p_end_global": p_end_acc / n_m,
        }
        if (idx + 1) % 50 == 0:
            print(f"  [diagnostic dense128+seed pass] {idx + 1}/{len(queries)}", flush=True)

    online_enc.unload()
    del grounder
    torch.cuda.empty_cache()
    return diag_by_qid


def analyze_run(
    name: str,
    raw_path: Path,
    queries: list[dict[str, Any]],
    diag_by_qid: dict[str, dict[str, Any]] | None,
    ocr_asr: dict[str, dict[str, bool]],
) -> dict[str, Any]:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    preds = raw["preds"]
    telem = raw["telemetry"]
    gallery = set(raw["gallery"])
    eval_res = evaluate_activitynet_full_chain(queries, preds, indexed_video_ids=gallery)
    per_q_hits = eval_res["per_query_hits"]

    failure_modes: Counter[str] = Counter()
    strat_k: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    strat_vid_dur: dict[str, Counter] = defaultdict(Counter)
    strat_ev_dur: dict[str, Counter] = defaultdict(Counter)
    strat_rel_dur: dict[str, Counter] = defaultdict(Counter)
    strat_gap: dict[str, Counter] = defaultdict(Counter)
    strat_overlap: dict[str, Counter] = defaultdict(Counter)
    strat_tok: dict[str, Counter] = defaultdict(Counter)
    strat_ocr_asr: dict[str, Counter] = defaultdict(Counter)
    strat_pos: dict[str, Counter] = defaultdict(Counter)

    # Hypotheses counters
    chain_miss_hist: Counter[int] = Counter()
    chain_miss_k4: Counter[int] = Counter()
    chain_miss_k6: Counter[int] = Counter()
    oracle_ceilings = Counter()
    dense_peak_hits_on_missed = Counter()
    pred_rel_centers: list[float] = []
    gt_rel_centers: list[float] = []
    chain_idx_fracs: list[float] = []
    seed_cons_correct: list[float] = []
    seed_cons_missed: list[float] = []
    bprec_correct: list[float] = []
    bprec_missed: list[float] = []
    zpeak_correct: list[float] = []
    zpeak_missed: list[float] = []

    confusion_chain = Counter()  # (video_ok, chain_outcome)

    for q, hit in zip(queries, per_q_hits, strict=True):
        qid = q["query_id"]
        gt_vid = q["video_id"]
        gt_events = q["events"]
        k_gt = len(gt_events)
        k_b = _bucket_k(k_gt)
        q_tok = len(q["query_text"].split())
        tok_b = _bucket_tokens(q_tok)

        row = preds[qid]
        ranked_vids = row["ranked_video_ids"]
        top1_res = row["top_k_results"][0]
        pred_vid = top1_res["video_id"]
        pred_spans = top1_res["event_spans"]
        v_dur = float(q.get("duration_sec") or 0.0)
        if v_dur <= 0.0 and diag_by_qid and qid in diag_by_qid:
            v_dur = float(diag_by_qid[qid]["duration_sec"])
        v_dur = max(1.0, v_dur)
        vd_b = _bucket_vid_dur(v_dur)

        strat_k[k_b]["queries"] += 1
        strat_vid_dur[vd_b]["queries"] += 1
        strat_tok[tok_b]["queries"] += 1
        oa = ocr_asr.get(gt_vid, {"ocr": False, "asr": False})
        oa_key = f"ocr={int(oa['ocr'])}_asr={int(oa['asr'])}"
        strat_ocr_asr[oa_key]["queries"] += 1

        # Query decomposition / event count check
        k_pred = len(pred_spans)
        if k_pred != k_gt:
            failure_modes["event_count_mismatch"] += 1
            failure_modes["incorrect_event_decomposition"] += 1

        if pred_vid != gt_vid:
            failure_modes["wrong_video_retrieval"] += 1
            if gt_vid not in ranked_vids[:20]:
                failure_modes["missing_video_from_shortlist"] += 1
            confusion_chain[("wrong_video", "miss")] += 1
            continue

        strat_k[k_b]["video_hit"] += 1
        strat_vid_dur[vd_b]["video_hit"] += 1
        strat_tok[tok_b]["video_hit"] += 1
        strat_ocr_asr[oa_key]["video_hit"] += 1

        if hit:
            strat_k[k_b]["chain_hit"] += 1
            strat_vid_dur[vd_b]["chain_hit"] += 1
            strat_tok[tok_b]["chain_hit"] += 1
            strat_ocr_asr[oa_key]["chain_hit"] += 1
            confusion_chain[("correct_video", "chain_hit")] += 1
            oracle_ceilings["already_hit"] += 1
            oracle_ceilings["dur_only_ceiling"] += 1
            oracle_ceilings["weak1_oracle_ceiling"] += 1
            oracle_ceilings["weak2_oracle_ceiling"] += 1
            oracle_ceilings["center_reloc_ceiling"] += 1
        else:
            confusion_chain[("correct_video", "chain_miss")] += 1

        # Analyze events when top-1 video is correct
        span_by_cid: dict[str, dict[str, Any]] = {}
        seen_cids = set()
        for sp in pred_spans:
            cid = str(sp.get("clause_id") or "")
            if cid in seen_cids:
                failure_modes["duplicate_event"] += 1
            seen_cids.add(cid)
            if cid and sp.get("status") != "missing":
                span_by_cid[cid] = sp

        # Check multi-event semantic collapse & adjacent merging
        valid_pairs = []
        for idx_p, sp in enumerate(pred_spans):
            if sp.get("status") != "missing":
                valid_pairs.append((float(sp["start_sec"]), float(sp["end_sec"])))
        if len(valid_pairs) >= 2:
            adj_merged = 0
            for i_p in range(len(valid_pairs) - 1):
                if compute_tiou(*valid_pairs[i_p], *valid_pairs[i_p + 1]) > 0.5:
                    adj_merged += 1
            if adj_merged > 0:
                failure_modes["adjacent_event_merging"] += adj_merged
            if len(valid_pairs) >= 3 and adj_merged >= len(valid_pairs) - 1:
                failure_modes["multi_event_semantic_collapse"] += 1

        # Check ordering & concurrency
        gt_sorted = sorted(gt_events, key=lambda e: (float(e["start_sec"]), float(e["end_sec"])))
        for idx_g in range(len(gt_sorted) - 1):
            ea, eb = gt_sorted[idx_g], gt_sorted[idx_g + 1]
            ga_s, ga_e = float(ea["start_sec"]), float(ea["end_sec"])
            gb_s, gb_e = float(eb["start_sec"]), float(eb["end_sec"])
            gap = gb_s - ga_e
            ov_flag = "overlapping_gt" if gap < -1e-6 else "disjoint_gt"
            gap_b = "overlap" if gap < 0 else ("gap<5s" if gap < 5.0 else "gap>=5s")
            strat_overlap[ov_flag]["pairs"] += 1
            strat_gap[gap_b]["pairs"] += 1
            sa = span_by_cid.get(str(ea["clause_id"]))
            sb = span_by_cid.get(str(eb["clause_id"]))
            if sa and sb:
                psa, pea = float(sa["start_sec"]), float(sa["end_sec"])
                psb, peb = float(sb["start_sec"]), float(sb["end_sec"])
                if gap >= -1e-6:
                    if not (psa <= psb + 1e-6 and pea <= peb + 1e-6):
                        failure_modes["incorrect_temporal_ordering"] += 1
                else:
                    if min(pea, peb) - max(psa, psb) <= 1e-6:
                        failure_modes["simultaneous_event_confusion"] += 1

        missed_ev_indices: list[int] = []
        dur_feasible_all = True
        center_feasible_all = True
        dt_48f = v_dur / 48.0
        dt_128f = v_dur / 128.0

        diag = diag_by_qid.get(qid) if diag_by_qid else None
        for ev_idx, ev in enumerate(gt_events):
            cid = str(ev["clause_id"])
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            gt_dur = max(1e-3, ge - gs)
            gt_c = 0.5 * (gs + ge)
            ed_b = _bucket_ev_dur(gt_dur)
            rd_b = _bucket_rel_dur(gt_dur / v_dur)
            pos_b = "first" if ev_idx == 0 else ("last" if ev_idx == k_gt - 1 else "middle")
            strat_ev_dur[ed_b]["events"] += 1
            strat_rel_dur[rd_b]["events"] += 1
            strat_pos[pos_b]["events"] += 1

            sp = span_by_cid.get(cid)
            if sp is None:
                failure_modes["missing_event"] += 1
                missed_ev_indices.append(ev_idx)
                dur_feasible_all = False
                center_feasible_all = False
                continue

            ps, pe = float(sp["start_sec"]), float(sp["end_sec"])
            p_dur = max(1e-3, pe - ps)
            p_c = 0.5 * (ps + pe)
            pred_rel_centers.append(p_c / v_dur)
            gt_rel_centers.append(gt_c / v_dur)
            chain_idx_fracs.append(float(ev_idx) / float(max(1, k_gt - 1)))
            tiou = compute_tiou(ps, pe, gs, ge)

            if diag is not None and ev_idx < len(diag["seed_consensus"]):
                sc_val = float(diag["seed_consensus"][ev_idx])
                bp_val = float(diag["boundary_precision"][ev_idx])
                curve = diag["dense_curve"][ev_idx]
                mu_c, sd_c = float(np.mean(curve)), max(1e-6, float(np.std(curve)))
                zp_val = float((np.max(curve) - mu_c) / sd_c)
            else:
                sc_val = bp_val = zp_val = None

            if tiou >= 0.5:
                strat_ev_dur[ed_b]["hits"] += 1
                strat_rel_dur[rd_b]["hits"] += 1
                strat_pos[pos_b]["hits"] += 1
                if sc_val is not None:
                    seed_cons_correct.append(sc_val)
                    bprec_correct.append(bp_val)
                    zpeak_correct.append(zp_val)
                continue

            # Event missed!
            missed_ev_indices.append(ev_idx)
            if sc_val is not None:
                seed_cons_missed.append(sc_val)
                bprec_missed.append(bp_val)
                zpeak_missed.append(zp_val)

            ratio = p_dur / gt_dur
            if ratio > 2.0:
                failure_modes["over_length_span_gt2x"] += 1
            elif ratio > 1.25:
                failure_modes["over_length_span_125_2x"] += 1
            elif ratio < 0.5:
                failure_modes["under_length_span_lt05x"] += 1
            elif ratio < 0.8:
                failure_modes["under_length_span_05_08x"] += 1

            if not (gs <= p_c <= ge):
                failure_modes["center_displacement_outside_gt"] += 1
            if abs(ps - gs) > 0.25 * gt_dur or abs(pe - ge) > 0.25 * gt_dur:
                failure_modes["boundary_displacement"] += 1
            if gt_dur < 2.0 * dt_48f:
                failure_modes["insufficient_temporal_resolution_48f"] += 1
            if gt_dur < 2.0 * dt_128f:
                failure_modes["insufficient_temporal_resolution_128f"] += 1

            # Check event identity confusion (does pred span match another GT event in same video?)
            if any(
                j != ev_idx and compute_tiou(ps, pe, float(other["start_sec"]), float(other["end_sec"])) >= 0.5
                for j, other in enumerate(gt_events)
            ):
                failure_modes["event_identity_confusion"] += 1

            # Oracle checks for H2 & H4
            if not _duration_only_ceiling_ok(p_c, gs, ge, v_dur):
                dur_feasible_all = False

            if diag is not None and ev_idx < diag["dense_curve"].shape[0]:
                ts = diag["timestamps_sec"]
                curve = diag["dense_curve"][ev_idx]
                top1_idx = int(np.argmax(curve))
                top1_t = float(ts[top1_idx])
                if gs <= top1_t <= ge:
                    dense_peak_hits_on_missed["top1_peak_inside_gt"] += 1
                # Top-3 separated peaks (>= 4s apart)
                order = np.argsort(-curve)
                peaks_t: list[float] = []
                for oi in order:
                    t_cand = float(ts[int(oi)])
                    if all(abs(t_cand - pt) >= 4.0 for pt in peaks_t):
                        peaks_t.append(t_cand)
                    if len(peaks_t) >= 5:
                        break
                if any(gs <= pt <= ge for pt in peaks_t[:3]):
                    dense_peak_hits_on_missed["top3_peak_inside_gt"] += 1
                if any(gs <= pt <= ge for pt in peaks_t[:5]):
                    dense_peak_hits_on_missed["top5_peak_inside_gt"] += 1
                # Check if any peak + some window around it achieves tIoU >= 0.5
                if any(_duration_only_ceiling_ok(pt, gs, ge, v_dur) for pt in peaks_t[:5]):
                    dense_peak_hits_on_missed["top5_peak_tiou05_reachable"] += 1

        if not hit:
            n_miss = len(missed_ev_indices)
            chain_miss_hist[n_miss] += 1
            if k_gt >= 4:
                chain_miss_k4[n_miss] += 1
            if k_gt >= 6:
                chain_miss_k6[n_miss] += 1
            if dur_feasible_all:
                oracle_ceilings["dur_only_ceiling"] += 1
            if center_feasible_all:
                oracle_ceilings["center_reloc_ceiling"] += 1
            if n_miss <= 1:
                oracle_ceilings["weak1_oracle_ceiling"] += 1
            if n_miss <= 2:
                oracle_ceilings["weak2_oracle_ceiling"] += 1

    n_q = len(queries)
    return {
        "name": name,
        "metrics": {
            "r_at_1": eval_res["retrieval"]["r_at_1"],
            "r_at_5": eval_res["retrieval"]["r_at_5"],
            "full_chain_hit_at_1": eval_res["full_chain_hit_at_1"],
            "full_chain_hit_at_1_strict_order": eval_res["full_chain_hit_at_1_strict_order"],
            "per_event_tiou_05_rate": eval_res["per_event_tiou_05_rate"],
            "e2e_mean_tiou": eval_res["e2e_mean_tiou"],
            "by_exact_chain_length": eval_res["by_exact_chain_length"],
        },
        "confusion_video_vs_chain": {f"{k[0]}__{k[1]}": v for k, v in confusion_chain.items()},
        "failure_modes": dict(failure_modes),
        "missed_events_per_failed_chain_given_correct_video": {
            "all": dict(sorted(chain_miss_hist.items())),
            "k_ge_4": dict(sorted(chain_miss_k4.items())),
            "k_ge_6": dict(sorted(chain_miss_k6.items())),
        },
        "oracle_ceilings_over_200q": {
            k: {"count": v, "rate": round(v / n_q, 4)} for k, v in oracle_ceilings.items()
        },
        "dense128_peak_recovery_on_missed_events": dict(dense_peak_hits_on_missed),
        "stratification": {
            "by_k": {k: dict(v) for k, v in sorted(strat_k.items())},
            "by_video_duration": {k: dict(v) for k, v in strat_vid_dur.items()},
            "by_event_duration": {k: dict(v) for k, v in strat_ev_dur.items()},
            "by_relative_event_duration": {k: dict(v) for k, v in strat_rel_dur.items()},
            "by_gt_overlap": {k: dict(v) for k, v in strat_overlap.items()},
            "by_query_tokens": {k: dict(v) for k, v in strat_tok.items()},
            "by_ocr_asr": {k: dict(v) for k, v in strat_ocr_asr.items()},
            "by_event_position": {k: dict(v) for k, v in strat_pos.items()},
        },
        "signal_separation_given_top1_video": {
            "seed_consensus_mean_hit": round(float(np.mean(seed_cons_correct)), 4) if seed_cons_correct else None,
            "seed_consensus_mean_miss": round(float(np.mean(seed_cons_missed)), 4) if seed_cons_missed else None,
            "boundary_precision_mean_hit": round(float(np.mean(bprec_correct)), 4) if bprec_correct else None,
            "boundary_precision_mean_miss": round(float(np.mean(bprec_missed)), 4) if bprec_missed else None,
            "dense128_zpeak_mean_hit": round(float(np.mean(zpeak_correct)), 4) if zpeak_correct else None,
            "dense128_zpeak_mean_miss": round(float(np.mean(zpeak_missed)), 4) if zpeak_missed else None,
            "center_pos_pearson_r": round(float(np.corrcoef(pred_rel_centers, gt_rel_centers)[0, 1]), 4)
            if len(pred_rel_centers) > 2
            else None,
            "pred_center_vs_chain_pos_r": round(float(np.corrcoef(pred_rel_centers, chain_idx_fracs)[0, 1]), 4)
            if len(pred_rel_centers) > 2
            else None,
            "gt_center_vs_chain_pos_r": round(float(np.corrcoef(gt_rel_centers, chain_idx_fracs)[0, 1]), 4)
            if len(gt_rel_centers) > 2
            else None,
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    auto_raw = json.loads((AUDIT_DIR / "auto.json").read_text(encoding="utf-8"))
    ids = list(auto_raw["preds"])
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))["activitynet"]["records"]
    queries = [q for q in records if q["task_kind"] == "captions" and q["query_id"] in set(ids)]
    q_map = {q["query_id"]: q for q in queries}
    ordered_queries = [q_map[qid] for qid in ids]

    vids = sorted({q["video_id"] for q in ordered_queries})
    ocr_asr = _load_ocr_asr_presence(DB_PATH, vids)
    print("Running read-only dense128 + 3-seed VPG diagnostic pass on top-1 videos...")
    diag_by_qid = _extract_dense_curves_and_seed_signals(ordered_queries, auto_raw["preds"], auto_raw["telemetry"])

    auto_report = analyze_run("auto", AUDIT_DIR / "auto.json", ordered_queries, diag_by_qid, ocr_asr)
    online_report = analyze_run("online", AUDIT_DIR / "online.json", ordered_queries, diag_by_qid, ocr_asr)

    report = {
        "n_queries": len(ordered_queries),
        "n_events": sum(len(q["events"]) for q in ordered_queries),
        "auto": auto_report,
        "online": online_report,
    }
    out_json = OUT_DIR / "root_cause_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved:", out_json)
    print("AUTO ORACLE CEILINGS:", auto_report["oracle_ceilings_over_200q"])
    print("AUTO MISSED PER CHAIN (K>=4):", auto_report["missed_events_per_failed_chain_given_correct_video"]["k_ge_4"])
    print("AUTO DENSE128 PEAKS ON MISSED:", auto_report["dense128_peak_recovery_on_missed_events"])
    print("AUTO SIGNAL SEPARATION:", auto_report["signal_separation_given_top1_video"])


if __name__ == "__main__":
    main()
