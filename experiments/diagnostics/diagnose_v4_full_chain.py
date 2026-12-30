"""Plan §1 & §2: Grounder v4 Baseline Export & Full-Grid Oracle/A-B2-C1-C2-B1-D Diagnosis."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

from videntra.benchmarks.tune_workloads import load_tune_queries as _load_tune_queries
from videntra.evaluation.chain_diagnostics import (
    score_candidate_path_exact as _score_candidate_path_exact,
)
from videntra.evaluation.moment_selection import select_representative_moments_by_video
from videntra.evaluation.provenance import _safe_sha256_file as _sha256_file
from videntra.runtime.telemetry import (
    free_cuda as _free_cuda,
    get_git_provenance,
    sync_cuda as _sync_cuda,
)


def _git_info() -> dict[str, Any]:
    info = get_git_provenance(_REPO_ROOT)
    return {"head": info.get("git_commit", "unknown"), "dirty_count": info.get("dirty_count", 0)}
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.evaluation.multievent_evaluator import (
    _extract_gt_strict_order_pairs,
    compute_tiou,
    evaluate_activitynet_full_chain,
)
from videntra.indexing.augmented_vector import build_query_864d_vector
from videntra.localization.span_grounder import extract_top_emission_spans
from videntra.query.llm import is_redundant_visual_clause
from videntra.query.rules import decompose_query_clauses, decompose_query_event_chain
from videntra.retrieval.alignment import _solve_pairwise_soft_dp, _voronoi_frame_edges
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def check_full_grid_feasibility(
    emit: np.ndarray,
    good_mask: np.ndarray,
    strict_pairs: Sequence[tuple[int, int]],
    ts: Sequence[float],
    dur: float,
    dp_cfg: Mapping[str, Any],
    *,
    pair_bonus: np.ndarray | None = None,
    enforce_solver_constraints: bool = True,
) -> tuple[bool, float | None, list[tuple[int, int]] | None]:
    """Check whether any sequence of `tIoU>=0.5` spans on the full grid solves eval & optional DP constraints."""
    k_ev, m_v, _ = emit.shape
    if k_ev == 0 or m_v == 0:
        return False, None, None
    tri_mask = np.triu(np.ones((m_v, m_v), dtype=bool))
    masked_good = tri_mask[None, :, :] & np.asarray(good_mask, dtype=bool) & np.isfinite(emit)
    if any(not bool(np.any(masked_good[k])) for k in range(k_ev)):
        return False, None, None

    all_forward = all(ia < ib for ia, ib in strict_pairs)
    if enforce_solver_constraints and all_forward:
        emit_masked = np.where(masked_good, emit, -np.inf)
        sol = _solve_pairwise_soft_dp(
            emit_masked,
            pair_transition_bonus=pair_bonus,
            w_gap=float(dp_cfg["w_gap"]),
            w_ov=float(dp_cfg["w_ov"]),
            w_edge=float(dp_cfg["w_edge"]),
            max_ov_ratio=float(dp_cfg["max_ov_ratio"]),
            enforce_end_order=bool(dp_cfg.get("enforce_end_order", True)),
            k_scale_overlap=bool(dp_cfg.get("k_scale_overlap", False)),
        )
        if sol is None:
            return False, None, None
        return True, float(sol[0]), list(sol[1])

    le_list, re_list = _voronoi_frame_edges(list(ts), v_dur_sec=float(dur))
    le = np.asarray(le_list, dtype=np.float64)
    re_e = np.asarray(re_list, dtype=np.float64)

    eff_max_ov = float(dp_cfg["max_ov_ratio"])
    eff_w_ov = float(dp_cfg["w_ov"])
    eff_w_gap = float(dp_cfg["w_gap"])
    w_edge = float(dp_cfg["w_edge"])
    k_scale = bool(dp_cfg.get("k_scale_overlap", False))
    enforce_end = bool(dp_cfg.get("enforce_end_order", True))
    if k_scale and k_ev >= 4:
        eff_max_ov = min(eff_max_ov, max(0.08, 1.5 / float(k_ev)))
        eff_w_ov *= 1.0 + 0.15 * float(k_ev - 3)
        eff_w_gap /= 1.0 + 0.08 * float(k_ev - 3)
    max_ov_frames = max(0, int(round(eff_max_ov * float(m_v))))

    reqs: list[list[int]] = [[] for _ in range(k_ev)]
    for ia, ib in strict_pairs:
        reqs[ib].append(ia)

    cands_k: list[list[tuple[int, int, float]]] = []
    for k in range(k_ev):
        aa, bb = np.where(masked_good[k])
        rows = [(int(a), int(b), float(emit[k, a, b])) for a, b in zip(aa, bb)]
        rows.sort(key=lambda r: (-r[2], r[0], r[1]))
        cands_k.append(rows)

    chosen: list[tuple[int, int, float]] = []
    found = False
    best_sc = -np.inf
    best_path: list[tuple[int, int]] | None = None
    visited = 0

    def _dfs(k: int) -> None:
        nonlocal found, best_sc, best_path, visited
        if visited > 150_000:
            return
        if k == k_ev:
            visited += 1
            for ia, ib in strict_pairs:
                if le[chosen[ia][0]] > le[chosen[ib][0]] + 1e-6 or re_e[chosen[ia][1]] > re_e[chosen[ib][1]] + 1e-6:
                    return
            found = True
            if not enforce_solver_constraints:
                best_path = [(a, b) for a, b, _ in chosen]
                return
            sc_tot = 0.0
            for j, (a, b, sc) in enumerate(chosen):
                ej = sc
                if j == 0 and k_ev >= 2:
                    ej -= w_edge * (float(a) / float(m_v))
                if j == k_ev - 1 and k_ev >= 2:
                    ej -= w_edge * (float(m_v - 1 - b) / float(m_v))
                sc_tot += ej
                if j > 0:
                    _, bp, _ = chosen[j - 1]
                    ov_fr = max(0, bp - a + 1)
                    gap_f = max(0, a - bp - 1) / float(m_v)
                    tr = -eff_w_gap * gap_f - eff_w_ov * (float(ov_fr) / float(m_v))
                    if pair_bonus is not None and j - 1 < pair_bonus.shape[0]:
                        tr += float(pair_bonus[j - 1, bp, a])
                    sc_tot += tr
            if sc_tot > best_sc or best_path is None:
                best_sc = sc_tot
                best_path = [(a, b) for a, b, _ in chosen]
            return

        for a, b, sc in cands_k[k]:
            if enforce_solver_constraints and k > 0:
                ap, bp, _ = chosen[-1]
                if a < ap or (enforce_end and b < bp):
                    continue
                ov_fr = max(0, bp - a + 1)
                if (eff_max_ov <= 0.0 and bp >= a) or ov_fr > max_ov_frames:
                    continue
            ok_req = True
            for ia in reqs[k]:
                if ia < k:
                    sa, sb, _ = chosen[ia]
                    if le[sa] > le[a] + 1e-6 or re_e[sb] > re_e[b] + 1e-6:
                        ok_req = False
                        break
            if not ok_req:
                continue
            chosen.append((a, b, sc))
            _dfs(k + 1)
            chosen.pop()
            if found and not enforce_solver_constraints:
                return

    _dfs(0)
    return found, (float(best_sc) if found and enforce_solver_constraints else None), best_path


def classify_v4_failure(
    *,
    has_trace: bool,
    n_pred_spans: int,
    k_ev: int,
    emit: np.ndarray | None,
    gt_events: Sequence[Mapping[str, Any]],
    strict_pairs: Sequence[tuple[int, int]],
    clause_ids: Sequence[str],
    ts: Sequence[float],
    dur: float,
    dp_cfg: Mapping[str, Any],
    top5_spans_by_k: Sequence[Sequence[tuple[int, int]]],
    dp_spans_idx: Sequence[tuple[int, int]],
    serving_bounds: Sequence[tuple[float, float]],
    serving_total_score: float | None,
    pair_bonus: np.ndarray | None,
) -> dict[str, Any]:
    """Classify one right-video wrong-chain failure cleanly into A / B2 / C1 / C2 / B1 / D + secondary flags."""
    if not has_trace or n_pred_spans != k_ev or emit is None or len(ts) == 0:
        return {
            "bucket": "A",
            "full_grid_feasible": False,
            "top5_feasible": False,
            "flags": {"too_long": False, "short_event": False, "wrong_occurrence": False},
            "worst_raw_rank": None,
            "worst_nms_rank": None,
            "serving_score": serving_total_score,
            "best_valid_score": None,
        }

    m_v = len(ts)
    le_l, re_l = _voronoi_frame_edges(list(ts), v_dur_sec=float(dur))
    le = np.asarray(le_l, dtype=np.float64)
    re_e = np.asarray(re_l, dtype=np.float64)
    ta, tb = np.triu_indices(m_v)
    starts = le[ta]
    ends = np.maximum(starts + 0.05, re_e[tb])

    good_mask = np.zeros((k_ev, m_v, m_v), dtype=bool)
    too_long = False
    short_event = False
    wrong_occurrence = False

    # Secondary failure flags from serving bounds vs GT
    for k_i, ev in enumerate(gt_events):
        gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
        gdur = max(0.05, ge - gs)
        if gdur < 8.0:
            short_event = True
        inter = np.maximum(0.0, np.minimum(ends, ge) - np.maximum(starts, gs))
        union = np.maximum(ends, ge) - np.minimum(starts, gs)
        tious = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
        good_mask[k_i, ta, tb] = tious >= 0.5
        if k_i < len(serving_bounds):
            ps, pe = serving_bounds[k_i]
            if compute_tiou(ps, pe, gs, ge) < 0.5:
                pdur = max(0.0, pe - ps)
                ratio = pdur / gdur
                if ratio > 1.5:
                    too_long = True
                elif ratio >= 0.5 and abs(0.5 * (ps + pe) - 0.5 * (gs + ge)) > gdur:
                    wrong_occurrence = True

    flags = {"too_long": too_long, "short_event": short_event, "wrong_occurrence": wrong_occurrence}

    # Check raw emission rank & NMS top-1/5/20 rank per clause
    nms_top20 = extract_top_emission_spans(emit, ts, dur, clause_ids=clause_ids, top_n=20, nms_tiou=0.8)
    raw_first_ranks: list[int | None] = []
    nms_first_ranks: list[int | None] = []
    for k_i in range(k_ev):
        sc_flat = emit[k_i, ta, tb]
        order_raw = np.lexsort((tb, ta, -sc_flat))
        r_raw: int | None = None
        for rk, flat_i in enumerate(order_raw, start=1):
            if good_mask[k_i, ta[flat_i], tb[flat_i]]:
                r_raw = rk
                break
        raw_first_ranks.append(r_raw)

        r_nms: int | None = None
        for rk, sp_c in enumerate(nms_top20[k_i]["top_spans"], start=1):
            if good_mask[k_i, int(sp_c["a_idx"]), int(sp_c["b_idx"])]:
                r_nms = rk
                break
        nms_first_ranks.append(r_nms)

    worst_raw = None if any(r is None for r in raw_first_ranks) else max(r for r in raw_first_ranks if r is not None)
    worst_nms = None if any(r is None for r in nms_first_ranks) else max(r for r in nms_first_ranks if r is not None)

    # Order: B2 (full grid lacks >=1 good span) -> C1 (eval impossible on full grid) -> C2 (solver impossible on full grid) -> B1 (top5 U {dp} misses >=1) -> D (solver prefers failing chain)
    if any(not bool(np.any(good_mask[k])) for k in range(k_ev)):
        return {
            "bucket": "B2",
            "full_grid_feasible": False,
            "top5_feasible": False,
            "flags": flags,
            "worst_raw_rank": worst_raw,
            "worst_nms_rank": worst_nms,
            "serving_score": serving_total_score,
            "best_valid_score": None,
        }

    c1_ok, _, _ = check_full_grid_feasibility(
        emit, good_mask, strict_pairs, ts, dur, dp_cfg, pair_bonus=pair_bonus, enforce_solver_constraints=False
    )
    if not c1_ok:
        return {
            "bucket": "C1",
            "full_grid_feasible": False,
            "top5_feasible": False,
            "flags": flags,
            "worst_raw_rank": worst_raw,
            "worst_nms_rank": worst_nms,
            "serving_score": serving_total_score,
            "best_valid_score": None,
        }

    c2_ok, full_best_sc, _ = check_full_grid_feasibility(
        emit, good_mask, strict_pairs, ts, dur, dp_cfg, pair_bonus=pair_bonus, enforce_solver_constraints=True
    )
    if not c2_ok:
        return {
            "bucket": "C2",
            "full_grid_feasible": False,
            "top5_feasible": False,
            "flags": flags,
            "worst_raw_rank": worst_raw,
            "worst_nms_rank": worst_nms,
            "serving_score": serving_total_score,
            "best_valid_score": None,
        }

    # Full grid IS feasible under both eval & solver! Check Top5 U {DP span} feasibility
    top5_mask = np.zeros_like(good_mask)
    for k_i in range(k_ev):
        cands_idx = list(top5_spans_by_k[k_i]) if k_i < len(top5_spans_by_k) else []
        if k_i < len(dp_spans_idx):
            cands_idx.append(dp_spans_idx[k_i])
        for a_i, b_i in cands_idx:
            if 0 <= a_i <= b_i < m_v and good_mask[k_i, a_i, b_i]:
                top5_mask[k_i, a_i, b_i] = True

    top5_ok, top5_best_sc, _ = check_full_grid_feasibility(
        emit, top5_mask, strict_pairs, ts, dur, dp_cfg, pair_bonus=pair_bonus, enforce_solver_constraints=True
    )
    if not top5_ok:
        return {
            "bucket": "B1",
            "full_grid_feasible": True,
            "top5_feasible": False,
            "flags": flags,
            "worst_raw_rank": worst_raw,
            "worst_nms_rank": worst_nms,
            "serving_score": serving_total_score,
            "best_valid_score": full_best_sc,
        }

    return {
        "bucket": "D",
        "full_grid_feasible": True,
        "top5_feasible": True,
        "flags": flags,
        "worst_raw_rank": worst_raw,
        "worst_nms_rank": worst_nms,
        "serving_score": serving_total_score,
        "best_valid_score": top5_best_sc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan §1 & §2: Replicate Grounder v4 (44/200) & run full-grid A-D diagnosis")
    parser.add_argument("--split-manifest", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--grounder-dir", type=Path, default=Path("work/activitynet_videocomp_20261124/grounder_v4_3bb_rank"))
    parser.add_argument("--grid-m", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, default=Path("work/experiments/grounder_v4_diag_20261128"))
    parser.add_argument("--reuse-preds", action="store_true", default=False)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = resolve_env_db_path()
    faiss_path = resolve_env_faiss_path()

    with UnifiedMultimodalSearchPipeline(
        db_path=db_path, faiss_path=faiss_path, device="cpu", use_disk_cache=False,
        rules_only=True, vlm_rerank_enabled=False, enable_grounder_v2=False,
    ) as probe:
        indexed_vids = set(probe.video_durations.keys())
    an_queries, _ = _load_tune_queries(args.split_manifest, indexed_vids=indexed_vids)

    p_cache = args.out_dir / "preds_v4_baseline.json"
    if args.reuse_preds and p_cache.is_file():
        print("[Plan §1] Reusing frozen preds_v4_baseline.json...", flush=True)
        blob = json.loads(p_cache.read_text(encoding="utf-8"))
        preds_by_qid = blob["preds"]
        gv_preds_by_qid = blob["gv"]
        top1_traces_by_qid = blob["top1_traces"]
        telemetry_all = blob["telemetry"]
        lats_off_ms = list(blob.get("lats_off_ms") or [])
    else:
        # Step 1: Check Trace OFF vs Trace ON parity on 10 queries + measure pure serving latency with trace OFF on all 200q
        parity_ok = True
        parity_diffs: list[str] = []
        off_first10: list[Any] = []
        lats_off_ms = []
        preds_by_qid = {}
        gv_preds_by_qid = {}

        with UnifiedMultimodalSearchPipeline(
            db_path=db_path, faiss_path=faiss_path, device="auto", use_disk_cache=False,
            rules_only=True, vlm_rerank_enabled=False, enable_grounder_v2=True,
            grounder_v2_dir=args.grounder_dir, grounder_v2_grid_m=int(args.grid_m),
            grounder_direct_high_res=False, enable_grounder_trace=False,
        ) as pipe_off:
            pipe_off._ensure_text_encoder()
            for idx_q, q in enumerate(an_queries):
                qid = str(q["query_id"])
                gt_vid = str(q["video_id"])
                q_txt = str(q["query_text"])
                _sync_cuda()
                t0 = time.perf_counter()
                res = pipe_off.search_with_metadata(
                    snapshot_id="v4_off", query=q_txt, top_k=20, mode="accurate", ranking_mode="diverse_video"
                )
                _sync_cuda()
                lats_off_ms.append((time.perf_counter() - t0) * 1000.0)

                rep, _ = select_representative_moments_by_video(res["moments"])
                ranked_vids = [str(m.video_id) for m in res["ranked_videos"]] or list(rep.keys())
                top1_vid = ranked_vids[0] if ranked_vids else ""
                preds_by_qid[qid] = {
                    "top_k_results": [
                        {"video_id": str(v), "event_spans": [dict(sp) for sp in rep[str(v)].event_spans] if str(v) in rep else []}
                        for v in ranked_vids[:20]
                    ],
                    "ranked_video_ids": ranked_vids[:20],
                }
                off_first10.append((top1_vid, round(float(rep[top1_vid].ranking_score), 6), [dict(s) for s in rep[top1_vid].event_spans]))

                top_gt = rep.get(gt_vid)
                if top_gt is None:
                    gv_res = pipe_off.search_with_metadata(
                        snapshot_id="v4_off_gv", query=q_txt, top_k=1, mode="accurate", ranking_mode="diverse_video", filters={"video_ids": [gt_vid]}
                    )
                    gv_rep, _ = select_representative_moments_by_video(gv_res["moments"])
                    top_gt = gv_rep.get(gt_vid)
                if top_gt is not None:
                    gv_preds_by_qid[qid] = {
                        "top_k_results": [{"video_id": str(top_gt.video_id), "event_spans": [dict(sp) for sp in top_gt.event_spans]}],
                        "ranked_video_ids": [gt_vid],
                    }
                if (idx_q + 1) % 50 == 0:
                    print(f"  [Trace-OFF serving {idx_q+1}/{len(an_queries)}] avg_lat={np.mean(lats_off_ms):.1f}ms", flush=True)
        _free_cuda()

        # Now run Trace-ON to capture top-1 traces & check 10-query exact parity
        top1_traces_by_qid: dict[str, Any] = {}
        telemetry_all: list[dict[str, Any]] = []
        with UnifiedMultimodalSearchPipeline(
            db_path=db_path, faiss_path=faiss_path, device="auto", use_disk_cache=False,
            rules_only=True, vlm_rerank_enabled=False, enable_grounder_v2=True,
            grounder_v2_dir=args.grounder_dir, grounder_v2_grid_m=int(args.grid_m),
            grounder_direct_high_res=False, enable_grounder_trace=True,
        ) as pipe_on:
            actual_cfg = {
                "grounder_v2_dir": str(pipe_on.grounder_v2_dir),
                "grounder_v2_grid_m": pipe_on.grounder_v2_grid_m,
                "grounder_direct_high_res": pipe_on.grounder_direct_high_res,
                "grounder_k_scale_overlap": pipe_on.grounder_k_scale_overlap,
                "stage5_seq_blend_weight": pipe_on.stage5_seq_blend_weight,
                "grounder_dp_rerank_weight": pipe_on.grounder_dp_rerank_weight,
                "skip_ltr_on_multievent": pipe_on.skip_ltr_on_multievent,
                "dp_locked_cfg": dict(pipe_on._GROUNDER_V2_LOCKED_CFG),
            }
            pipe_on._ensure_text_encoder()
            for idx_q, q in enumerate(an_queries):
                qid = str(q["query_id"])
                res = pipe_on.search_with_metadata(
                    snapshot_id="v4_on", query=str(q["query_text"]), top_k=20, mode="accurate", ranking_mode="diverse_video"
                )
                rep, _ = select_representative_moments_by_video(res["moments"])
                ranked_vids = [str(m.video_id) for m in res["ranked_videos"]] or list(rep.keys())
                top1_vid = ranked_vids[0] if ranked_vids else ""
                if idx_q < len(off_first10):
                    on_row = (top1_vid, round(float(rep[top1_vid].ranking_score), 6), [dict(s) for s in rep[top1_vid].event_spans])
                    if on_row != off_first10[idx_q]:
                        parity_ok = False
                        parity_diffs.append(qid)
                diag = res["diagnostics"]
                top1_traces_by_qid[qid] = (diag.get("grounder_traces") or {}).get(top1_vid)
                for tel in (diag.get("grounder_backend_telemetry") or []):
                    telemetry_all.append({"query_id": qid, "is_top1_vid": str(tel.get("video_id")) == top1_vid, **tel})
        _free_cuda()

        receipt = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git": _git_info(),
            "ckpt_sha256": {p.name: _sha256_file(p) for p in sorted(args.grounder_dir.glob("*")) if p.is_file()},
            "source_sha256": {
                rel: _sha256_file(_REPO_ROOT / rel)
                for rel in (
                    "src/videntra/localization/span_grounder.py",
                    "src/videntra/retrieval/alignment.py",
                    "src/videntra/retrieval/unified_pipeline.py",
                    "scripts/diagnose_v4_full_chain.py",
                )
            },
            "tune_manifest_sha256": _sha256_file(args.split_manifest),
            "pipeline_config": actual_cfg,
            "trace_off_on_parity_ok": parity_ok,
            "trace_off_on_parity_diffs": parity_diffs,
        }
        _atomic_write_json(args.out_dir / "receipt.json", receipt)
        _atomic_write_json(
            p_cache,
            {"preds": preds_by_qid, "gv": gv_preds_by_qid, "top1_traces": top1_traces_by_qid, "telemetry": telemetry_all, "lats_off_ms": lats_off_ms},
        )

    # Evaluator-only step: join GT AFTER freezing predictions
    fc_all = evaluate_activitynet_full_chain(
        an_queries, preds_by_qid, indexed_video_ids=indexed_vids, given_video_predictions_by_qid=gv_preds_by_qid, tiou_threshold=0.5
    )
    fc_hits = fc_all.pop("per_query_hits", [])
    gv_count = int(round(fc_all["given_video_full_chain_hit_at_1"] * len(an_queries)))

    # Load frozen Grounder + pipeline (no search!) to recompute full (K, M, M) emissions on right_video_wrong_chain ONLY
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    from videntra.localization.span_grounder import JointMultiEventGrounder

    grounder = JointMultiEventGrounder.from_dir(args.grounder_dir, device=dev)
    with UnifiedMultimodalSearchPipeline(
        db_path=db_path, faiss_path=faiss_path, device=dev, use_disk_cache=False,
        rules_only=True, vlm_rerank_enabled=False, enable_grounder_v2=False,
    ) as feat_pipe:
        feat_pipe._ensure_text_encoder()

        buckets_overall = {"A": 0, "B2": 0, "C1": 0, "C2": 0, "B1": 0, "D": 0}
        buckets_by_k = {"3": {k: 0 for k in buckets_overall}, ">=4": {k: 0 for k in buckets_overall}}
        flag_counts = {"too_long": 0, "short_event": 0, "wrong_occurrence": 0}
        oracle_feasible_cnt = {"overall": 0, "3": 0, ">=4": 0}
        right_vid_cnt = {"overall": 0, "2": 0, "3": 0, ">=4": 0}
        right_chain_cnt = {"overall": 0, "2": 0, "3": 0, ">=4": 0}
        wrong_vid_cnt = 0
        raw_cov = {"top1": 0, "top5": 0, "top20": 0}
        nms_cov = {"top1": 0, "top5": 0, "top20": 0}
        bad_spans_stats: dict[str, list[float]] = {"tiou": [], "dur_ratio": []}
        per_query_diag: list[dict[str, Any]] = []

        for q, hit_val in zip(an_queries, fc_hits):
            qid = str(q["query_id"])
            gt_vid = str(q["video_id"])
            gt_events = list(q.get("events") or [])
            k_ev = len(gt_events)
            len_key = "2" if k_ev <= 2 else ("3" if k_ev == 3 else ">=4")
            order_pairs = _extract_gt_strict_order_pairs(gt_events, explicit_pairs=q.get("order_pairs"))
            top1_cand = preds_by_qid[qid]["top_k_results"][0]
            pred_vid = str(top1_cand["video_id"])
            if pred_vid != gt_vid:
                wrong_vid_cnt += 1
                continue

            right_vid_cnt["overall"] += 1
            right_vid_cnt[len_key] += 1
            if int(hit_val) == 1:
                right_chain_cnt["overall"] += 1
                right_chain_cnt[len_key] += 1
                continue

            spans = list(top1_cand.get("event_spans") or [])
            tr = top1_traces_by_qid.get(qid)
            qt = str(q["query_text"])
            evs_raw = decompose_query_event_chain(qt)
            filtered = [ec for ec in evs_raw if not is_redundant_visual_clause(ec.text, qt)][:24]
            if len(filtered) >= 2:
                cids = [str(ec.clause_id) for ec in filtered]
                etxts = [str(ec.text) for ec in filtered]
            else:
                rsubs = [c for c in decompose_query_clauses(qt) if not is_redundant_visual_clause(c, qt)][:24]
                cids = [f"e{i}" for i in range(len(rsubs))]
                etxts = list(rsubs)

            emit_q = None
            pb_q = None
            if tr is not None and len(tr.get("pts_sec") or []) >= 8 and len(etxts) == k_ev:
                kf_list = feat_pipe.video_keyframes.get(pred_vid, [])
                fids = feat_pipe._video_kf_fids_arr.get(pred_vid)
                pts_full = feat_pipe.video_kf_pts.get(pred_vid) or [float(kf["pts_time"]) for kf in kf_list]
                m_full = len(pts_full)
                pick = np.unique(np.linspace(0, m_full - 1, int(args.grid_m), dtype=int)) if m_full > int(args.grid_m) else np.arange(m_full, dtype=int)
                fids_sub = fids[pick]
                embs = np.asarray(feat_pipe.all_embeddings[fids_sub], dtype=np.float32)
                vecs_768 = np.asarray(feat_pipe.encode_texts(etxts), dtype=np.float32)
                vecs_864 = np.vstack([build_query_864d_vector(sv, sc, feat_pipe.coco_idf_map).reshape(1, -1) for sv, sc in zip(vecs_768, etxts)]).astype(np.float32)
                s768 = (vecs_768 @ embs.T).astype(np.float32)
                aug_embs = np.asarray(feat_pipe.augmented_embeddings[fids_sub], dtype=np.float32)
                s864 = (vecs_864 @ aug_embs.T).astype(np.float32)
                curves = (0.70 * s768 + 0.30 * s864).astype(np.float32)
                cfg_dp = UnifiedMultimodalSearchPipeline._GROUNDER_V2_LOCKED_CFG
                emit_q, pb_q, _ = grounder.predict_emissions(
                    tr["pts_sec"], tr["duration_sec"], {"sig400": curves},
                    frame_embeddings_by_backbone={"sig400": embs},
                    w_net_iou=cfg_dp["w_net_iou"], w_net_logp=cfg_dp["w_net_logp"],
                    w_lgb_iou=cfg_dp["w_lgb_iou"], w_lgb_logp=cfg_dp["w_lgb_logp"],
                    w_pair_net=cfg_dp["w_pair_net"], direct_high_res=False,
                )

            cid_to_idx = {c: i for i, c in enumerate(cids)}
            pair_idxs = [(cid_to_idx[ca], cid_to_idx[cb]) for ca, cb in order_pairs if ca in cid_to_idx and cb in cid_to_idx]
            top5_by_k = [
                [(int(s["a_idx"]), int(s["b_idx"])) for s in (cl.get("top_spans") or [])[:5]]
                for cl in ((tr or {}).get("clauses") or [])
            ]
            dp_idx = [tuple(x) for x in ((tr or {}).get("dp_spans_idx") or [])]
            serv_bounds = [(float(s["start_sec"]), float(s["end_sec"])) for s in spans]

            for ev, sp in zip(gt_events, spans):
                t = compute_tiou(float(sp["start_sec"]), float(sp["end_sec"]), float(ev["start_sec"]), float(ev["end_sec"]))
                if t < 0.5:
                    bad_spans_stats["tiou"].append(t)
                    bad_spans_stats["dur_ratio"].append((float(sp["end_sec"]) - float(sp["start_sec"])) / max(0.05, float(ev["end_sec"]) - float(ev["start_sec"])))

            diag_q = classify_v4_failure(
                has_trace=(tr is not None),
                n_pred_spans=len(spans),
                k_ev=k_ev,
                emit=emit_q,
                gt_events=gt_events,
                strict_pairs=pair_idxs,
                clause_ids=cids,
                ts=(tr or {}).get("pts_sec") or [],
                dur=float((tr or {}).get("duration_sec") or 1.0),
                dp_cfg=(tr or {}).get("dp_cfg") or {**UnifiedMultimodalSearchPipeline._GROUNDER_V2_LOCKED_CFG, "k_scale_overlap": True},
                top5_spans_by_k=top5_by_k,
                dp_spans_idx=dp_idx,
                serving_bounds=serv_bounds,
                serving_total_score=(tr or {}).get("dp_total_score"),
                pair_bonus=pb_q,
            )
            b = str(diag_q["bucket"])
            buckets_overall[b] += 1
            if len_key in buckets_by_k:
                buckets_by_k[len_key][b] += 1
            for fk, fv in diag_q["flags"].items():
                if fv:
                    flag_counts[fk] += 1
            if diag_q["full_grid_feasible"]:
                oracle_feasible_cnt["overall"] += 1
                if len_key in oracle_feasible_cnt:
                    oracle_feasible_cnt[len_key] += 1
            wr = diag_q["worst_raw_rank"]
            wn = diag_q["worst_nms_rank"]
            for cov_k, thr in (("top1", 1), ("top5", 5), ("top20", 20)):
                if wr is not None and wr <= thr:
                    raw_cov[cov_k] += 1
                if wn is not None and wn <= thr:
                    nms_cov[cov_k] += 1
            per_query_diag.append({"query_id": qid, "k_ev": k_ev, **diag_q})

    del grounder
    _free_cuda()

    tel_top1: dict[str, int] = {}
    for row in telemetry_all:
        if row.get("is_top1_vid"):
            rs = str(row.get("reason"))
            tel_top1[rs] = tel_top1.get(rs, 0) + 1

    f_ceils = oracle_feasible_cnt["overall"]
    cur_hits = fc_all["full_chain_hit_at_1_count"]
    report = {
        "reproduction": {
            "total_queries": len(an_queries),
            "right_video_top1": right_vid_cnt["overall"],
            "wrong_video_top1": wrong_vid_cnt,
            "right_video_wrong_chain": right_vid_cnt["overall"] - right_chain_cnt["overall"],
            "full_chain_hit_at_1": cur_hits,
            "full_chain_hit_at_5": int(round(fc_all["full_chain_hit_at_5"] * len(an_queries))),
            "given_video_hit_at_1": gv_count,
            "by_chain_length": {
                k: {"total": int(fc_all["by_chain_length"][k]["queries"]), "right_vid": right_vid_cnt[k], "full_chain_hit1": right_chain_cnt[k]}
                for k in ("2", "3", ">=4")
            },
        },
        "buckets_overall": buckets_overall,
        "buckets_sum_check": sum(buckets_overall.values()),
        "buckets_by_k": buckets_by_k,
        "full_grid_oracle_ceiling": {
            "f_rescuable_queries": f_ceils,
            "ceiling_total": cur_hits + f_ceils,
            "ceiling_rate": round((cur_hits + f_ceils) / max(1, len(an_queries)), 4),
            "by_k": {
                k: {
                    "current_hits": right_chain_cnt[k],
                    "f_rescuable": oracle_feasible_cnt[k],
                    "ceiling_hits": right_chain_cnt[k] + oracle_feasible_cnt[k],
                }
                for k in ("3", ">=4")
            },
        },
        "worst_clause_rank_coverage": {"raw": raw_cov, "nms": nms_cov},
        "secondary_flags_on_wrong_chains": flag_counts,
        "failed_span_medians": {
            "tiou": round(float(np.median(bad_spans_stats["tiou"])), 4) if bad_spans_stats["tiou"] else None,
            "dur_ratio": round(float(np.median(bad_spans_stats["dur_ratio"])), 4) if bad_spans_stats["dur_ratio"] else None,
            "count": len(bad_spans_stats["tiou"]),
        },
        "latency_trace_off_median_ms": round(float(np.median(lats_off_ms)), 2) if lats_off_ms else None,
        "top1_telemetry": tel_top1,
        "per_query": per_query_diag,
    }
    _atomic_write_json(args.out_dir / "diag_v4_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "per_query"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
