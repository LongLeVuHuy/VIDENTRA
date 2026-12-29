"""Step 0 & Step 1: Baseline Reproduction (39/200) & Mutually Exclusive A/B/C/D Diagnosis."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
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

from videntra.evaluation.moment_selection import select_representative_moments_by_video
from scripts.benchmark_local_unified import (
    _free_cuda,
    _load_tune_queries,
    _sync_cuda,
)
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.evaluation.multievent_evaluator import (
    _check_candidate_full_chain,
    _extract_gt_strict_order_pairs,
    compute_tiou,
    evaluate_activitynet_full_chain,
)
from videntra.retrieval.alignment import _voronoi_frame_edges
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _git_info() -> dict[str, Any]:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--short"], cwd=_REPO_ROOT, text=True).splitlines()
        return {"head": head, "dirty_count": len(dirty), "dirty_files": dirty[:120]}
    except Exception as exc:
        return {"error": str(exc)}


def _score_candidate_path_exact(
    chosen_spans: Sequence[Mapping[str, Any]],
    m_v: int,
    dp_cfg: Mapping[str, Any],
    pair_bonuses_sparse: Mapping[str, float],
) -> float:
    """Recompute exact `_solve_pairwise_soft_dp` total objective for a candidate path."""
    k_ev = len(chosen_spans)
    w_gap = float(dp_cfg["w_gap"])
    w_ov = float(dp_cfg["w_ov"])
    w_edge = float(dp_cfg["w_edge"])
    max_ov_ratio = float(dp_cfg["max_ov_ratio"])
    k_scale = bool(dp_cfg.get("k_scale_overlap", False))

    eff_w_gap = w_gap
    eff_w_ov = w_ov
    eff_max_ov = max_ov_ratio
    if k_scale and k_ev >= 4:
        eff_max_ov = min(eff_max_ov, max(0.08, 1.5 / float(k_ev)))
        eff_w_ov = eff_w_ov * (1.0 + 0.15 * float(k_ev - 3))
        eff_w_gap = eff_w_gap / (1.0 + 0.08 * float(k_ev - 3))

    max_ov_frames = max(0, int(round(eff_max_ov * float(m_v))))
    total = 0.0
    for k, sp in enumerate(chosen_spans):
        a = int(sp["a_idx"])
        b = int(sp["b_idx"])
        ek = float(sp["score"])
        if k == 0 and k_ev >= 2 and w_edge != 0.0:
            ek -= w_edge * (float(a) / float(m_v))
        if k == k_ev - 1 and k_ev >= 2 and w_edge != 0.0:
            ek -= w_edge * (float(m_v - 1 - b) / float(m_v))
        total += ek
        if k > 0:
            bp = int(chosen_spans[k - 1]["b_idx"])
            ap = int(chosen_spans[k - 1]["a_idx"])
            if a < ap:
                return -np.inf
            if bool(dp_cfg.get("enforce_end_order", True)) and b < bp:
                return -np.inf
            ov_frames = max(0, bp - a + 1)
            if eff_max_ov <= 0.0:
                if bp >= a:
                    return -np.inf
            elif ov_frames > max_ov_frames:
                return -np.inf
            gap_f = max(0, a - bp - 1) / float(m_v)
            ov_f = float(ov_frames) / float(m_v)
            trans = -eff_w_gap * gap_f - eff_w_ov * ov_f
            trans += float(pair_bonuses_sparse.get(f"{k - 1}:{bp}:{a}", 0.0))
            total += trans
    return float(total)


def _find_best_valid_chain(
    valid_per_clause: Sequence[Sequence[Mapping[str, Any]]],
    clause_ids: Sequence[str],
    strict_order_pairs: Sequence[tuple[str, str]],
    m_v: int,
    dp_cfg: Mapping[str, Any],
    pair_bonuses_sparse: Mapping[str, float],
    *,
    enforce_solver_constraints: bool,
) -> tuple[bool, float | None, list[dict[str, Any]] | None]:
    """Find whether a sequence of `tIoU>=0.5` spans satisfies eval order (and optionally solver rules) + max DP score."""
    k_ev = len(valid_per_clause)
    if k_ev == 0 or any(len(c) == 0 for c in valid_per_clause):
        return False, None, None

    cid_to_idx = {str(cid): idx for idx, cid in enumerate(clause_ids)}
    later_requirements: list[list[int]] = [[] for _ in range(k_ev)]
    for ca, cb in strict_order_pairs:
        ia = cid_to_idx.get(str(ca))
        ib = cid_to_idx.get(str(cb))
        if ia is not None and ib is not None:
            later_requirements[ib].append(ia)

    w_gap = float(dp_cfg["w_gap"])
    w_ov = float(dp_cfg["w_ov"])
    w_edge = float(dp_cfg["w_edge"])
    max_ov_ratio = float(dp_cfg["max_ov_ratio"])
    k_scale = bool(dp_cfg.get("k_scale_overlap", False))
    enforce_end = bool(dp_cfg.get("enforce_end_order", True))

    eff_w_gap = w_gap
    eff_w_ov = w_ov
    eff_max_ov = max_ov_ratio
    if k_scale and k_ev >= 4:
        eff_max_ov = min(eff_max_ov, max(0.08, 1.5 / float(k_ev)))
        eff_w_ov = eff_w_ov * (1.0 + 0.15 * float(k_ev - 3))
        eff_w_gap = eff_w_gap / (1.0 + 0.08 * float(k_ev - 3))
    max_ov_frames = max(0, int(round(eff_max_ov * float(m_v))))

    def _pair_ok(prev_sp: Mapping[str, Any], curr_sp: Mapping[str, Any]) -> bool:
        if not enforce_solver_constraints:
            return True
        ap, bp = int(prev_sp["a_idx"]), int(prev_sp["b_idx"])
        ac, bc = int(curr_sp["a_idx"]), int(curr_sp["b_idx"])
        if ac < ap:
            return False
        if enforce_end and bc < bp:
            return False
        ov_fr = max(0, bp - ac + 1)
        if eff_max_ov <= 0.0:
            if bp >= ac:
                return False
        elif ov_fr > max_ov_frames:
            return False
        return True

    # If all strict order pairs have ia < ib AND solver constraints hold -> Markov DP in O(K * C^2) is exact!
    all_forward_pairs = all(
        (cid_to_idx.get(str(ca), 0) < cid_to_idx.get(str(cb), 0))
        for ca, cb in strict_order_pairs
        if str(ca) in cid_to_idx and str(cb) in cid_to_idx
    )
    if enforce_solver_constraints and all_forward_pairs:
        dp = [[-np.inf] * len(valid_per_clause[k]) for k in range(k_ev)]
        par = [[-1] * len(valid_per_clause[k]) for k in range(k_ev)]
        for ci, sp in enumerate(valid_per_clause[0]):
            sc = float(sp["score"])
            if k_ev >= 2 and w_edge != 0.0:
                sc -= w_edge * (float(sp["a_idx"]) / float(m_v))
            dp[0][ci] = sc
        for k in range(1, k_ev):
            for ci, sp_c in enumerate(valid_per_clause[k]):
                ac, bc = int(sp_c["a_idx"]), int(sp_c["b_idx"])
                ek = float(sp_c["score"])
                if k == k_ev - 1 and w_edge != 0.0:
                    ek -= w_edge * (float(m_v - 1 - bc) / float(m_v))
                best_v = -np.inf
                best_p = -1
                for pi, sp_p in enumerate(valid_per_clause[k - 1]):
                    if not np.isfinite(dp[k - 1][pi]) or not _pair_ok(sp_p, sp_c):
                        continue
                    # Also check direct strict order if not implied (sa <= sc and ea <= ec holds whenever ap<=ac & bp<=bc)
                    if (
                        float(sp_p["start_sec"]) > float(sp_c["start_sec"]) + 1e-6
                        or float(sp_p["end_sec"]) > float(sp_c["end_sec"]) + 1e-6
                    ):
                        continue
                    bp = int(sp_p["b_idx"])
                    ov_f = float(max(0, bp - ac + 1)) / float(m_v)
                    gap_f = float(max(0, ac - bp - 1)) / float(m_v)
                    trans = -eff_w_gap * gap_f - eff_w_ov * ov_f + float(pair_bonuses_sparse.get(f"{k - 1}:{bp}:{ac}", 0.0))
                    cand_v = dp[k - 1][pi] + trans + ek
                    if cand_v > best_v:
                        best_v = cand_v
                        best_p = pi
                dp[k][ci] = best_v
                par[k][ci] = best_p
        best_last = int(np.argmax(dp[k_ev - 1]))
        if not np.isfinite(dp[k_ev - 1][best_last]):
            return False, None, None
        path: list[dict[str, Any]] = []
        cur = best_last
        for k in range(k_ev - 1, -1, -1):
            path.append(dict(valid_per_clause[k][cur]))
            cur = par[k][cur]
        path.reverse()
        return True, float(dp[k_ev - 1][best_last]), path

    # General pruned DFS (used when checking unconstrained eval-order-only C1 vs C2 or non-forward pairs)
    chosen: list[dict[str, Any]] = []
    found_any = False
    best_sc = -np.inf
    best_path: list[dict[str, Any]] | None = None
    visited_states = 0

    def _dfs(k: int) -> None:
        nonlocal found_any, best_sc, best_path, visited_states
        if visited_states > 50_000:
            return
        if k == k_ev:
            visited_states += 1
            for ca, cb in strict_order_pairs:
                ia, ib = cid_to_idx.get(str(ca)), cid_to_idx.get(str(cb))
                if ia is None or ib is None:
                    return
                if (
                    float(chosen[ia]["start_sec"]) > float(chosen[ib]["start_sec"]) + 1e-6
                    or float(chosen[ia]["end_sec"]) > float(chosen[ib]["end_sec"]) + 1e-6
                ):
                    return
            found_any = True
            sc = _score_candidate_path_exact(chosen, m_v, dp_cfg, pair_bonuses_sparse) if enforce_solver_constraints else 0.0
            if sc > best_sc or best_path is None:
                best_sc = sc
                best_path = [dict(s) for s in chosen]
            return

        for sp in valid_per_clause[k]:
            if k > 0 and enforce_solver_constraints and not _pair_ok(chosen[-1], sp):
                continue
            ok_req = True
            for req_a in later_requirements[k]:
                if req_a < k:
                    sp_a = chosen[req_a]
                    if (
                        float(sp_a["start_sec"]) > float(sp["start_sec"]) + 1e-6
                        or float(sp_a["end_sec"]) > float(sp["end_sec"]) + 1e-6
                    ):
                        ok_req = False
                        break
            if not ok_req:
                continue
            chosen.append(dict(sp))
            _dfs(k + 1)
            chosen.pop()
            if found_any and not enforce_solver_constraints:
                return

    _dfs(0)
    return found_any, (float(best_sc) if found_any and enforce_solver_constraints else None), best_path


def _full_grid_has_good_spans(
    pts_sec: Sequence[float],
    duration_sec: float,
    gt_events: Sequence[Mapping[str, Any]],
    *,
    tiou_threshold: float = 0.5,
) -> tuple[bool, list[int]]:
    le_list, re_list = _voronoi_frame_edges(pts_sec, v_dur_sec=duration_sec)
    le = np.asarray(le_list, dtype=np.float64)
    re_edges = np.asarray(re_list, dtype=np.float64)
    m_v = len(pts_sec)
    ta, tb = np.triu_indices(m_v)
    starts = le[ta]
    ends = np.maximum(starts + 0.05, re_edges[tb])
    per_clause_counts: list[int] = []
    for ev in gt_events:
        gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
        inter = np.maximum(0.0, np.minimum(ends, ge) - np.maximum(starts, gs))
        union = np.maximum(ends, ge) - np.minimum(starts, gs)
        tious = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
        cnt = int(np.sum(tious >= float(tiou_threshold)))
        per_clause_counts.append(cnt)
    return all(c > 0 for c in per_clause_counts), per_clause_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 0 & Step 1: Reproduce 39/200 and diagnose A/B/C/D")
    parser.add_argument("--split-manifest", type=Path, default=Path("work/activitynet_videocomp_20261124/splits/tune_manifest.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("work/experiments/full_chain_v3_abcd_20261128"))
    parser.add_argument("--reuse-preds", action="store_true", default=False)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = resolve_env_db_path()
    faiss_path = resolve_env_faiss_path()

    # Step 0a: Provenance receipt
    receipt_sources = [
        _REPO_ROOT / "src/videntra/localization/span_grounder.py",
        _REPO_ROOT / "src/videntra/retrieval/alignment.py",
        _REPO_ROOT / "src/videntra/retrieval/unified_pipeline.py",
        _REPO_ROOT / "src/videntra/evaluation/multievent_evaluator.py",
        _REPO_ROOT / "scripts/benchmark_local_unified.py",
        _REPO_ROOT / "scripts/diagnose_v3_abcd.py",
    ]
    g3_dir = _REPO_ROOT / "work/activitynet_videocomp_20261124/grounder_v3"
    ckpt_hashes = {p.name: _sha256_file(p) for p in sorted(g3_dir.glob("*")) if p.is_file()}

    # Collect DB indexed vids
    with UnifiedMultimodalSearchPipeline(
        db_path=db_path,
        faiss_path=faiss_path,
        device="cpu",
        use_disk_cache=False,
        rules_only=True,
        vlm_rerank_enabled=False,
        enable_grounder_v2=False,
    ) as probe:
        indexed_vids = set(probe.video_durations.keys())
    an_queries, _ = _load_tune_queries(args.split_manifest, indexed_vids=indexed_vids)

    p_cache = args.out_dir / "preds_and_traces_v3.json"
    if args.reuse_preds and p_cache.is_file():
        print("[Step 0] Reusing saved preds_and_traces_v3.json...", flush=True)
        blob = json.loads(p_cache.read_text(encoding="utf-8"))
        preds_by_qid = blob["preds"]
        gv_preds_by_qid = blob["gv"]
        top1_traces_by_qid = blob["top1_traces"]
        telemetry_all = blob["telemetry"]
        lats_ms = list(blob.get("lats_ms") or [])
    else:
        # Step 0b: Trace-OFF vs Trace-ON parity check on 5 queries
        parity_ok = True
        parity_diffs: list[str] = []
        with UnifiedMultimodalSearchPipeline(
            db_path=db_path, faiss_path=faiss_path, device="auto", use_disk_cache=False,
            rules_only=True, vlm_rerank_enabled=False, enable_grounder_v2=True, enable_grounder_trace=False,
        ) as pipe_off:
            off_out = []
            for q in an_queries[:5]:
                r = pipe_off.search_with_metadata(snapshot_id="p_off", query=str(q["query_text"]), top_k=5, mode="accurate", ranking_mode="diverse_video")
                rep, _ = select_representative_moments_by_video(r["moments"])
                tv = str(r["ranked_videos"][0].video_id)
                off_out.append((tv, float(rep[tv].ranking_score), [dict(s) for s in rep[tv].event_spans]))
        _free_cuda()

        with UnifiedMultimodalSearchPipeline(
            db_path=db_path,
            faiss_path=faiss_path,
            device="auto",
            use_disk_cache=False,
            rules_only=True,
            vlm_rerank_enabled=False,
            enable_grounder_v2=True,
            enable_grounder_trace=True,
        ) as pipe_on:
            actual_cfg = {
                "grounder_v2_dir": str(pipe_on.grounder_v2_dir),
                "grounder_v2_grid_m": pipe_on.grounder_v2_grid_m,
                "grounder_v2_top_k_videos": pipe_on.grounder_v2_top_k_videos,
                "grounder_k_scale_overlap": pipe_on.grounder_k_scale_overlap,
                "grounder_direct_high_res": pipe_on.grounder_direct_high_res,
                "stage5_seq_blend_weight": pipe_on.stage5_seq_blend_weight,
                "grounder_dp_rerank_weight": pipe_on.grounder_dp_rerank_weight,
                "skip_ltr_on_multievent": pipe_on.skip_ltr_on_multievent,
                "multibackbone_features_dir": str(pipe_on.multibackbone_features_dir),
                "dp_locked_cfg": dict(pipe_on._GROUNDER_V2_LOCKED_CFG),
            }
            for i_q, q in enumerate(an_queries[:5]):
                r = pipe_on.search_with_metadata(snapshot_id="p_on", query=str(q["query_text"]), top_k=5, mode="accurate", ranking_mode="diverse_video")
                rep, _ = select_representative_moments_by_video(r["moments"])
                tv = str(r["ranked_videos"][0].video_id)
                on_row = (tv, float(rep[tv].ranking_score), [dict(s) for s in rep[tv].event_spans])
                if on_row != off_out[i_q]:
                    parity_ok = False
                    parity_diffs.append(str(q["query_id"]))

            print(f"[Step 0] Trace OFF/ON parity_ok={parity_ok} (diffs={parity_diffs}); running 200q Rules + Grounder v3...", flush=True)
            preds_by_qid = {}
            gv_preds_by_qid = {}
            top1_traces_by_qid = {}
            telemetry_all = []
            lats_ms = []
            pipe_on._ensure_text_encoder()

            for idx_q, q in enumerate(an_queries):
                qid = str(q["query_id"])
                gt_vid = str(q["video_id"])
                q_txt = str(q["query_text"])
                _sync_cuda()
                t0 = time.perf_counter()
                res = pipe_on.search_with_metadata(
                    snapshot_id="abcd_tune", query=q_txt, top_k=20, mode="accurate", ranking_mode="diverse_video"
                )
                _sync_cuda()
                lats_ms.append((time.perf_counter() - t0) * 1000.0)

                moments = res["moments"]
                rep_by_vid, _ = select_representative_moments_by_video(moments)
                ranked_vids = [str(m.video_id) for m in res["ranked_videos"]] or list(rep_by_vid.keys())
                top1_vid = ranked_vids[0] if ranked_vids else ""
                preds_by_qid[qid] = {
                    "top_k_results": [
                        {
                            "video_id": str(v),
                            "event_spans": [dict(sp) for sp in rep_by_vid[str(v)].event_spans] if str(v) in rep_by_vid else [],
                        }
                        for v in ranked_vids[:20]
                    ],
                    "ranked_video_ids": ranked_vids[:20],
                }
                diag = res["diagnostics"]
                g_traces = diag.get("grounder_traces") or {}
                top1_traces_by_qid[qid] = g_traces.get(top1_vid)
                for tel in (diag.get("grounder_backend_telemetry") or []):
                    telemetry_all.append({"query_id": qid, "is_top1_vid": str(tel.get("video_id")) == top1_vid, **tel})

                top_gt = rep_by_vid.get(gt_vid)
                if top_gt is None:
                    gv_res = pipe_on.search_with_metadata(
                        snapshot_id="abcd_gv", query=q_txt, top_k=1, mode="accurate", ranking_mode="diverse_video", filters={"video_ids": [gt_vid]}
                    )
                    gv_rep, _ = select_representative_moments_by_video(gv_res["moments"])
                    top_gt = gv_rep.get(gt_vid)
                if top_gt is not None:
                    gv_preds_by_qid[qid] = {
                        "top_k_results": [{"video_id": str(top_gt.video_id), "event_spans": [dict(sp) for sp in top_gt.event_spans]}],
                        "ranked_video_ids": [gt_vid],
                    }
                if (idx_q + 1) % 50 == 0:
                    print(f"  [Step 0 inference {idx_q+1}/{len(an_queries)}] avg_lat={np.mean(lats_ms):.1f}ms", flush=True)
        _free_cuda()

        receipt = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git": _git_info(),
            "source_sha256": {str(p.relative_to(_REPO_ROOT)): _sha256_file(p) for p in receipt_sources},
            "grounder_v3_ckpt_sha256": ckpt_hashes,
            "tune_manifest": str(args.split_manifest),
            "tune_manifest_sha256": _sha256_file(args.split_manifest),
            "db_path": str(db_path),
            "faiss_path": str(faiss_path),
            "pipeline_config": actual_cfg,
            "trace_off_on_parity_ok": parity_ok,
            "trace_off_on_parity_diffs": parity_diffs,
            "total_queries": len(an_queries),
            "indexed_videos": len(indexed_vids),
        }
        (args.out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
        p_cache.write_text(
            json.dumps({"preds": preds_by_qid, "gv": gv_preds_by_qid, "top1_traces": top1_traces_by_qid, "telemetry": telemetry_all, "lats_ms": lats_ms}),
            encoding="utf-8",
        )

    # ----------------------------------------------------------------------
    # Evaluator-Only Step 1: Join GT strictly AFTER saving predictions!
    # ----------------------------------------------------------------------
    fc_all = evaluate_activitynet_full_chain(
        an_queries, preds_by_qid, indexed_video_ids=indexed_vids, given_video_predictions_by_qid=gv_preds_by_qid, tiou_threshold=0.5
    )
    fc_hits = fc_all.pop("per_query_hits", [])
    gv_count = int(round(fc_all["given_video_full_chain_hit_at_1"] * len(an_queries)))

    # Telemetry counts
    tel_top1_reasons: dict[str, int] = {}
    tel_all_reasons: dict[str, int] = {}
    for row in telemetry_all:
        rs = str(row.get("reason"))
        tel_all_reasons[rs] = tel_all_reasons.get(rs, 0) + 1
        if row.get("is_top1_vid"):
            tel_top1_reasons[rs] = tel_top1_reasons.get(rs, 0) + 1

    # Classify right-video queries & A/B/C/D
    buckets_overall = {"A": 0, "B": 0, "B1": 0, "B2": 0, "C": 0, "C1": 0, "C2": 0, "D": 0}
    buckets_by_k: dict[str, dict[str, int]] = {
        "3": {k: 0 for k in buckets_overall},
        ">=4": {k: 0 for k in buckets_overall},
    }
    right_vid_cnt = {"overall": 0, "2": 0, "3": 0, ">=4": 0}
    right_chain_cnt = {"overall": 0, "2": 0, "3": 0, ">=4": 0}
    wrong_vid_cnt = 0

    fail_ev_counts = {"0": 0, "1": 0, ">=2": 0}
    pure_order_fail_cnt = 0
    bad_span_stats: dict[str, dict[str, list[float]]] = {
        k: {"tiou": [], "start_err": [], "end_err": [], "dur_ratio": []}
        for k in ("overall", "3", ">=4")
    }
    group_d_details: list[dict[str, Any]] = []
    group_b_grid_rescue_qids: list[str] = []
    examples: dict[str, dict[str, Any]] = {}
    per_query_class: list[dict[str, Any]] = []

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

        # Right top-1 video AND wrong full chain (the 121 target queries!)
        spans = list(top1_cand.get("event_spans") or [])
        span_by_cid = {str(sp.get("clause_id") or ""): sp for sp in spans if sp.get("clause_id")}

        # Failed events count & boundary stats
        n_bad_ev = 0
        for ev in gt_events:
            cid = str(ev["clause_id"])
            sp = span_by_cid.get(cid)
            if sp is None or str(sp.get("status", "supported")) == "missing":
                n_bad_ev += 1
                continue
            ps, pe = float(sp["start_sec"]), float(sp["end_sec"])
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            t = compute_tiou(ps, pe, gs, ge)
            if t < 0.5:
                n_bad_ev += 1
                for bk in ("overall", len_key) if len_key in ("3", ">=4") else ("overall",):
                    bad_span_stats[bk]["tiou"].append(t)
                    bad_span_stats[bk]["start_err"].append(abs(ps - gs))
                    bad_span_stats[bk]["end_err"].append(abs(pe - ge))
                    bad_span_stats[bk]["dur_ratio"].append((pe - ps) / max(0.05, ge - gs))
        if n_bad_ev == 0:
            fail_ev_counts["0"] += 1
            pure_order_fail_cnt += 1
        elif n_bad_ev == 1:
            fail_ev_counts["1"] += 1
        else:
            fail_ev_counts[">=2"] += 1

        trace = top1_traces_by_qid.get(qid)
        # Classification A: missing output / trace / clause mismatch
        if not spans or len(spans) != k_ev or trace is None or len(trace.get("clauses") or []) != k_ev:
            cls_label = "A"
            buckets_overall["A"] += 1
            if len_key in buckets_by_k:
                buckets_by_k[len_key]["A"] += 1
            if "A" not in examples:
                examples["A"] = {"qid_tag": f"ex_A_{len_key}", "k_ev": k_ev, "n_spans": len(spans), "has_trace": trace is not None}
            per_query_class.append({"query_id": qid, "k_ev": k_ev, "bucket": cls_label})
            continue

        # Check valid spans (tIoU >= 0.5) per clause in (top5 U {dp_span})
        valid_per_clause: list[list[dict[str, Any]]] = []
        for k_i, (ev, cl_tr) in enumerate(zip(gt_events, trace["clauses"])):
            gs, ge = float(ev["start_sec"]), float(ev["end_sec"])
            pool_k: dict[tuple[int, int], dict[str, Any]] = {}
            for sp in cl_tr.get("top_spans") or []:
                pool_k[(int(sp["a_idx"]), int(sp["b_idx"]))] = sp
            if cl_tr.get("dp_span") is not None:
                dp_s = cl_tr["dp_span"]
                pool_k[(int(dp_s["a_idx"]), int(dp_s["b_idx"]))] = dp_s
            valids = [
                sp for sp in pool_k.values()
                if compute_tiou(float(sp["start_sec"]), float(sp["end_sec"]), gs, ge) >= 0.5
            ]
            valid_per_clause.append(valids)

        if any(len(v) == 0 for v in valid_per_clause):
            buckets_overall["B"] += 1
            if len_key in buckets_by_k:
                buckets_by_k[len_key]["B"] += 1
            grid_ok, grid_cnts = _full_grid_has_good_spans(trace["pts_sec"], trace["duration_sec"], gt_events, tiou_threshold=0.5)
            sub_b = "B1" if grid_ok else "B2"
            if grid_ok:
                group_b_grid_rescue_qids.append(qid)
            buckets_overall[sub_b] += 1
            if len_key in buckets_by_k:
                buckets_by_k[len_key][sub_b] += 1
            if sub_b not in examples:
                examples[sub_b] = {
                    "qid_tag": f"ex_{sub_b}_{len_key}",
                    "k_ev": k_ev,
                    "m_v": trace["m_v"],
                    "valid_counts_top5": [len(v) for v in valid_per_clause],
                    "valid_counts_full_grid": grid_cnts,
                }
            per_query_class.append({"query_id": qid, "k_ev": k_ev, "bucket": sub_b})
            continue

        # Every clause has >=1 valid span in top5 U dp_span -> check C vs D
        cids_tr = [str(ev["clause_id"]) for ev in gt_events]
        eval_ok, _, _ = _find_best_valid_chain(
            valid_per_clause, cids_tr, order_pairs, trace["m_v"], trace["dp_cfg"], trace["pair_bonuses_sparse"],
            enforce_solver_constraints=False,
        )
        if not eval_ok:
            buckets_overall["C"] += 1
            buckets_overall["C1"] += 1
            if len_key in buckets_by_k:
                buckets_by_k[len_key]["C"] += 1
                buckets_by_k[len_key]["C1"] += 1
            if "C1" not in examples:
                examples["C1"] = {"qid_tag": f"ex_C1_{len_key}", "k_ev": k_ev, "valid_counts_top5": [len(v) for v in valid_per_clause]}
            per_query_class.append({"query_id": qid, "k_ev": k_ev, "bucket": "C1"})
            continue

        solver_ok, valid_best_sc, valid_best_path = _find_best_valid_chain(
            valid_per_clause, cids_tr, order_pairs, trace["m_v"], trace["dp_cfg"], trace["pair_bonuses_sparse"],
            enforce_solver_constraints=True,
        )
        if not solver_ok:
            buckets_overall["C"] += 1
            buckets_overall["C2"] += 1
            if len_key in buckets_by_k:
                buckets_by_k[len_key]["C"] += 1
                buckets_by_k[len_key]["C2"] += 1
            if "C2" not in examples:
                examples["C2"] = {"qid_tag": f"ex_C2_{len_key}", "k_ev": k_ev, "valid_counts_top5": [len(v) for v in valid_per_clause]}
            per_query_class.append({"query_id": qid, "k_ev": k_ev, "bucket": "C2"})
            continue

        # Group D: Solver & Eval allow >=1 valid path in (top5 U {dp}), yet serving DP picked failing chain!
        buckets_overall["D"] += 1
        if len_key in buckets_by_k:
            buckets_by_k[len_key]["D"] += 1
        serv_spans = [cl["dp_span"] for cl in trace["clauses"]]
        serv_sc = _score_candidate_path_exact(serv_spans, trace["m_v"], trace["dp_cfg"], trace["pair_bonuses_sparse"])
        dp_tot = float(trace["dp_total_score"]) if trace["dp_total_score"] is not None else serv_sc
        group_d_details.append({
            "query_id": qid,
            "k_ev": k_ev,
            "serving_score": round(serv_sc, 6),
            "trace_dp_total_score": round(dp_tot, 6),
            "score_diff_check": round(abs(serv_sc - dp_tot), 8),
            "best_valid_score": round(float(valid_best_sc or 0.0), 6),
            "valid_minus_serving": round(float(valid_best_sc or 0.0) - serv_sc, 6),
        })
        if "D" not in examples:
            examples["D"] = {
                "qid_tag": f"ex_D_{len_key}",
                "k_ev": k_ev,
                "serving_score": round(serv_sc, 4),
                "best_valid_score": round(float(valid_best_sc or 0.0), 4),
                "serving_bounds": [[s["start_sec"], s["end_sec"]] for s in serv_spans],
                "best_valid_bounds": [[s["start_sec"], s["end_sec"]] for s in (valid_best_path or [])],
            }
        per_query_class.append({"query_id": qid, "k_ev": k_ev, "bucket": "D"})

    def _agg_stats(d: Mapping[str, list[float]]) -> dict[str, Any]:
        return {
            k: round(float(np.median(v)), 4) if v else None
            for k, v in d.items()
        } | {"failed_span_count": len(d["tiou"])}

    d_valid_higher = sum(1 for r in group_d_details if r["valid_minus_serving"] > 1e-6)
    d_serv_higher = sum(1 for r in group_d_details if r["valid_minus_serving"] <= 1e-6)
    d_max_parity_err = max((r["score_diff_check"] for r in group_d_details), default=0.0)

    report = {
        "reproduction": {
            "total_queries": len(an_queries),
            "right_video_top1": right_vid_cnt["overall"],
            "wrong_video_top1": wrong_vid_cnt,
            "right_video_wrong_chain": right_vid_cnt["overall"] - right_chain_cnt["overall"],
            "full_chain_hit_at_1": fc_all["full_chain_hit_at_1_count"],
            "given_video_hit_at_1": gv_count,
            "by_chain_length": {
                "2": {"total": 1, "right_vid": right_vid_cnt["2"], "full_chain_hit1": right_chain_cnt["2"]},
                "3": {"total": 86, "right_vid": right_vid_cnt["3"], "full_chain_hit1": right_chain_cnt["3"]},
                ">=4": {"total": 113, "right_vid": right_vid_cnt[">=4"], "full_chain_hit1": right_chain_cnt[">=4"]},
            },
        },
        "abcd_overall": buckets_overall,
        "abcd_sum_check": buckets_overall["A"] + buckets_overall["B"] + buckets_overall["C"] + buckets_overall["D"],
        "abcd_by_k": buckets_by_k,
        "failed_events_per_chain": fail_ev_counts,
        "pure_order_failures": pure_order_fail_cnt,
        "failed_span_error_medians": {k: _agg_stats(v) for k, v in bad_span_stats.items()},
        "group_d_score_analysis": {
            "count": len(group_d_details),
            "serving_ge_valid_count": d_serv_higher,
            "valid_gt_serving_count_dp_bug_check": d_valid_higher,
            "max_score_parity_err": d_max_parity_err,
            "median_score_gap_serving_minus_valid": round(float(np.median([-r["valid_minus_serving"] for r in group_d_details])), 6)
            if group_d_details
            else None,
        },
        "backend_telemetry": {"top1_videos": tel_top1_reasons, "all_localized_calls": tel_all_reasons},
        "examples_anonymized": examples,
        "latency_median_ms": round(float(np.median(lats_ms)), 2) if lats_ms else None,
        "per_query_class": per_query_class,
    }
    (args.out_dir / "abcd_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[ABCD REPORT SAVED]", json.dumps({
        "repro": report["reproduction"],
        "abcd_overall": report["abcd_overall"],
        "abcd_sum_check": report["abcd_sum_check"],
        "abcd_by_k": report["abcd_by_k"],
        "group_d": report["group_d_score_analysis"],
        "telemetry_top1": tel_top1_reasons,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
