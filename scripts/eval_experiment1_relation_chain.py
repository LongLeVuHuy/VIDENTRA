"""Experiment 1: Directed QueryGraph relation-chain candidate span scoring on fixed Tune 200q shortlist."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from scripts.run_activitynet_grounder_upgrade import _load_dense128_frame_data
from scripts.run_activitynet_videocomp_pipeline import _load_split_feature_store
from videntra.config.paths import resolve_env_db_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import compute_tiou, evaluate_activitynet_full_chain, paired_source_group_bootstrap_ci
from videntra.evaluation.receipts import assert_receipt_path_available, collect_provenance, default_unique_receipt_path, write_json_exclusive
from videntra.localization.relation_chain_scorer import extract_candidate_spans_from_2d_map, select_relation_consistent_spans
from videntra.localization.vpg_transformer import JointVPGTransformerGrounder, encode_relation_id, refine_spans_with_2d_iou_map


def _build_snapshot_for_condition(
    *,
    grounder: JointVPGTransformerGrounder,
    online_enc: OnlineMultiBackboneTextEncoder,
    mb48: Mapping[str, Any],
    mb128: Mapping[str, Any] | None,
    debug_rows: Sequence[Mapping[str, Any]],
    preds_map: Mapping[str, Sequence[Mapping[str, Any]]],
    top_n_cands: int = 6,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Snapshot per-event top-N span candidates on exact fixed shortlisted videos using frozen Champion."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    snapshots: dict[str, dict[str, Any]] = {}
    t_snap0 = time.perf_counter()
    for row in debug_rows:
        qid = str(row["query_id"])
        clauses = [str(c) for c in (row.get("event_clauses") or ())]
        rels = [str(r) for r in (row.get("event_relations_to_prev") or ())]
        edges = [dict(e) for e in (row.get("temporal_edges") or ())]
        cands = list(preds_map.get(qid) or ())
        if len(clauses) < 2 or not cands:
            snapshots[qid] = {
                "clauses": clauses,
                "rels": rels,
                "edges": edges,
                "videos": [],
            }
            continue

        cl_embs_map = online_enc.encode_clauses(clauses)
        cl_sig = np.asarray(cl_embs_map["sig400"], dtype=np.float32)
        loc_mb = mb128 if (len(clauses) >= 4 and mb128 is not None) else mb48
        k_ev = len(clauses)
        word_counts = np.array([max(1.0, float(len(t.split()))) for t in clauses], dtype=np.float32)
        ws_1 = torch.from_numpy(word_counts / max(1.0, float(word_counts.sum()))).unsqueeze(0).to(grounder.device)
        rel_1 = torch.tensor([[encode_relation_id(r) for r in rels]], dtype=torch.long, device=grounder.device)
        c_tens_1 = {"sig400": torch.from_numpy(cl_sig).unsqueeze(0).to(grounder.device)}

        vid_snaps: list[dict[str, Any]] = []
        valid_cands: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
        for vc in cands:
            vid = str(vc["video_id"])
            fd = loc_mb["frame_data"].get(f"full::{vid}") or loc_mb["frame_data"].get(vid)
            if fd is None:
                fd = mb48["frame_data"].get(f"full::{vid}") or mb48["frame_data"].get(vid)
            if fd is None or "sig400" not in fd or len(fd["pts_sec"]) < 8:
                vid_snaps.append({"video_id": vid, "score": float(vc.get("score", 0.0)), "base_spans": vc.get("event_spans") or [], "candidates": None})
                continue
            valid_cands.append((vc, fd))
            vid_snaps.append({"video_id": vid, "score": float(vc.get("score", 0.0)), "base_spans": vc.get("event_spans") or [], "fd": fd, "candidates": None})

        # Group by M length for batched forward identical to JointVPGTransformerGrounder
        by_m: dict[int, list[int]] = {}
        for idx_s, entry in enumerate(vid_snaps):
            if "fd" in entry:
                by_m.setdefault(len(entry["fd"]["pts_sec"]), []).append(idx_s)

        for m_v, grp_idxs in by_m.items():
            b_sz = len(grp_idxs)
            ts_list = [vid_snaps[i]["fd"]["pts_sec"].astype(np.float64) for i in grp_idxs]
            durs = [max(1.0, float(vid_snaps[i]["fd"].get("duration", 0.0)), float(ts_list[bi][-1])) for bi, i in enumerate(grp_idxs)]
            f_tens = {
                "sig400": torch.from_numpy(
                    np.stack([np.asarray(vid_snaps[i]["fd"]["sig400"], dtype=np.float32) for i in grp_idxs], axis=0)
                ).to(grounder.device)
            }
            c_tens = {"sig400": c_tens_1["sig400"].expand(b_sz, -1, -1).contiguous()}
            pts_t = torch.from_numpy(np.stack([t.astype(np.float32) for t in ts_list], axis=0)).to(grounder.device)
            dur_t = torch.tensor(durs, dtype=torch.float32, device=grounder.device)
            ws_b = ws_1.expand(b_sz, -1)
            rel_b = rel_1.expand(b_sz, -1)

            durs_arr = np.asarray(durs, dtype=np.float64)[:, None, None]
            seed_spans_list: list[np.ndarray] = []
            t2d_acc: np.ndarray | None = None
            p05_acc: np.ndarray | None = None
            ta_np: np.ndarray | None = None
            tb_np: np.ndarray | None = None
            cl_match_acc = np.zeros((b_sz, k_ev), dtype=np.float64)

            with torch.no_grad():
                for mdl in grounder.models:
                    out = mdl(
                        frame_embs=f_tens,
                        clause_embs=c_tens,
                        pts_sec=pts_t,
                        duration_sec=dur_t,
                        word_shares=ws_b,
                        rel_ids=rel_b,
                    )
                    seed_spans_list.append(out["pred_spans"].detach().cpu().numpy().astype(np.float64) * durs_arr)
                    t2d_l, p05_l, ta_t, tb_t = mdl.predict_2d_span_maps(out["grid"], out["tau"])
                    t2d_p = torch.sigmoid(t2d_l).detach().cpu().numpy().astype(np.float64)
                    p05_p = torch.sigmoid(p05_l).detach().cpu().numpy().astype(np.float64)
                    t2d_acc = t2d_p if t2d_acc is None else (t2d_acc + t2d_p)
                    p05_acc = p05_p if p05_acc is None else (p05_acc + p05_p)
                    if ta_np is None:
                        ta_np = ta_t.detach().cpu().numpy()
                        tb_np = tb_t.detach().cpu().numpy()
                    cl_match_acc += torch.sigmoid(out["clause_match_logits"]).detach().cpu().numpy().astype(np.float64)

            n_m = float(len(grounder.models))
            spans_batch = np.mean(seed_spans_list, axis=0)
            t2d_batch = t2d_acc / n_m  # type: ignore[operator]
            p05_batch = p05_acc / n_m  # type: ignore[operator]
            cl_match_batch = cl_match_acc / n_m

            for bi, idx_s in enumerate(grp_idxs):
                entry = vid_snaps[idx_s]
                base_2d = refine_spans_with_2d_iou_map(
                    spans_batch[bi],
                    t2d_batch[bi],
                    p05_batch[bi],
                    ta_np,
                    tb_np,
                    ts_list[bi],
                    durs[bi],
                    gain_thresh=0.20,
                    blend_alpha=1.0,
                    use_pairwise_dp=False,
                    relations_to_prev=rels,
                )
                cands_per_k = [
                    extract_candidate_spans_from_2d_map(
                        base_2d[k],
                        t2d_batch[bi, k],
                        p05_batch[bi, k],
                        ta_np,
                        tb_np,
                        ts_list[bi],
                        durs[bi],
                        top_n=top_n_cands,
                        nms_tiou_thresh=0.75,
                    )
                    for k in range(k_ev)
                ]
                entry["duration_sec"] = durs[bi]
                entry["candidates"] = cands_per_k
                entry["evidence_scores"] = cl_match_batch[bi].tolist()
                entry.pop("fd", None)

        snapshots[qid] = {
            "clauses": clauses,
            "rels": rels,
            "edges": edges,
            "videos": vid_snaps,
        }

    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    _ = time.perf_counter() - t_snap0
    return snapshots, peak_vram


def _score_condition(
    *,
    records: Sequence[Mapping[str, Any]],
    snapshots: Mapping[str, Mapping[str, Any]],
    lambda_rel: float,
    min_evidence: float = 0.15,
    groups_by_qid: Mapping[str, str],
    baseline_fc_hits: Mapping[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[str, int]]:
    preds_by_qid: dict[str, list[dict[str, Any]]] = {}
    lat_ms: list[float] = []
    changed_queries = 0
    total_changed_events = 0
    active_edges_total = 0
    skipped_edges_total = 0

    for rec in records:
        qid = str(rec["query_id"])
        snap = snapshots[qid]
        clauses = snap["clauses"]
        rels = snap["rels"]
        edges = snap["edges"]
        q_preds: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        q_changed = False
        for vi, vs in enumerate(snap["videos"]):
            base_spans_list = [dict(sp) for sp in vs.get("base_spans") or ()]
            cands = vs.get("candidates")
            if cands is None or abs(float(lambda_rel)) <= 1e-12:
                q_preds.append({
                    "video_id": vs["video_id"],
                    "score": float(vs["score"]),
                    "event_spans": base_spans_list,
                })
                continue

            sel_spans, meta = select_relation_consistent_spans(
                cands,
                edges,
                float(vs["duration_sec"]),
                lambda_rel=float(lambda_rel),
                evidence_per_event=vs.get("evidence_scores"),
                min_evidence=float(min_evidence),
                apply_order_projection=True,
                relations_to_prev=rels,
            )
            if vi == 0:
                active_edges_total += int(meta.get("active_edges_count", 0))
                skipped_edges_total += int(meta.get("skipped_edges_count", 0))
                if int(meta.get("changed_events_count", 0)) > 0:
                    q_changed = True
                    total_changed_events += int(meta["changed_events_count"])

            upd_spans: list[dict[str, Any]] = []
            for k in range(len(cands)):
                sp_d = dict(base_spans_list[k]) if k < len(base_spans_list) else {"clause_id": f"e{k}", "clause_text": clauses[k], "relation_to_prev": rels[k]}
                sp_d["start_sec"] = round(float(sel_spans[k, 0]), 4)
                sp_d["end_sec"] = round(float(sel_spans[k, 1]), 4)
                upd_spans.append(sp_d)
            q_preds.append({
                "video_id": vs["video_id"],
                "score": float(vs["score"]),
                "event_spans": upd_spans,
            })

        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if q_changed:
            changed_queries += 1
        preds_by_qid[qid] = q_preds

    ev_res = evaluate_activitynet_full_chain(
        locked_queries=list(records),
        predictions_by_qid=preds_by_qid,
        tiou_threshold=0.5,
    )
    fc_hits: dict[str, int] = {}
    vh_hits: dict[str, int] = {}
    for rec, fc_ok in zip(records, ev_res.get("per_query_hits") or ()):
        qid = str(rec["query_id"])
        gvid = str(rec["video_id"])
        qc = preds_by_qid.get(qid) or ()
        top1 = str(qc[0]["video_id"]) if qc else ""
        fc_hits[qid] = 1 if fc_ok else 0
        vh_hits[qid] = 1 if (top1 == gvid) else 0

    k4_qids = [str(r["query_id"]) for r in records if len(r["events"]) >= 4]
    k4_fc = sum(fc_hits[q] for q in k4_qids)
    n_tot = len(records)
    n_k4 = len(k4_qids)

    ci_block = None
    if baseline_fc_hits is not None:
        qids = sorted(fc_hits.keys())
        ci = paired_source_group_bootstrap_ci(
            [fc_hits[q] for q in qids],
            [baseline_fc_hits[q] for q in qids],
            [groups_by_qid[q] for q in qids],
            n_resamples=2000,
            seed=42,
        )
        rescued = [q for q in qids if baseline_fc_hits[q] == 0 and fc_hits[q] == 1]
        broken = [q for q in qids if baseline_fc_hits[q] == 1 and fc_hits[q] == 0]
        ci_block = {
            "net": len(rescued) - len(broken),
            "rescued_count": len(rescued),
            "broken_count": len(broken),
            "rescued_qids": rescued,
            "broken_qids": broken,
            "ci95_pp": [round(float(ci["ci95_low"]) * 100.0, 2), round(float(ci["ci95_high"]) * 100.0, 2)],
        }

    lat_arr = np.asarray(lat_ms, dtype=np.float64)
    summary = {
        "lambda_rel": float(lambda_rel),
        "n_queries": n_tot,
        "vh1": sum(vh_hits.values()),
        "vh1_pct": round(100.0 * sum(vh_hits.values()) / max(1, n_tot), 2),
        "fc1": sum(fc_hits.values()),
        "fc1_pct": round(100.0 * sum(fc_hits.values()) / max(1, n_tot), 2),
        "given_video_fc1_pct": round(float(ev_res.get("given_video_full_chain_hit_at_1", 0.0)) * 100.0, 2),
        "per_event_tiou05_pct": round(float(ev_res.get("per_event_tiou_05_rate", 0.0)) * 100.0, 2),
        "k4p_n": n_k4,
        "k4p_fc1": k4_fc,
        "k4p_fc1_pct": round(100.0 * k4_fc / max(1, n_k4), 2),
        "top1_changed_queries": changed_queries,
        "top1_changed_events": total_changed_events,
        "top1_active_edges": active_edges_total,
        "top1_skipped_edges": skipped_edges_total,
        "scoring_p95_ms": round(float(np.percentile(lat_arr, 95)) if lat_arr.size else 0.0, 3),
        "vs_baseline": ci_block,
    }
    return summary, preds_by_qid, fc_hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: Directed relation chain scoring on Tune 200q path C")
    parser.add_argument("--live-gap-json", required=True)
    parser.add_argument("--manifest", default="work/activitynet_videocomp_20261124/splits/tune_manifest.json")
    parser.add_argument("--grounder-dir", default="work/activitynet_videocomp_20261124/vpg_sota_v3_span2d")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    out_path = assert_receipt_path_available(
        Path(args.out_json) if args.out_json else default_unique_receipt_path("exp1_relation_chain")
    )
    preds_out_path = assert_receipt_path_available(out_path.with_name(f"{out_path.stem}_predictions.json"))

    live_doc = json.loads(Path(args.live_gap_json).read_text(encoding="utf-8"))
    live_preds = json.loads(Path(live_doc["predictions_file"]).read_text(encoding="utf-8"))

    with sqlite3.connect(str(resolve_env_db_path(None))) as conn:
        indexed_vids = {str(r[0]) for r in conn.execute("SELECT DISTINCT video_id FROM Keyframes")}
    manifest_doc = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    rec_by_qid = {
        str(r["query_id"]): r
        for r in manifest_doc.get("activitynet", {}).get("records", [])
        if r.get("task_kind") == "captions" and str(r.get("video_id")) in indexed_vids
    }
    c_qids = [str(q) for q in live_doc["query_ids"]]
    p_qids = [str(q) for q in live_doc["paraphrase_query_ids"]]
    c_records = [rec_by_qid[q] for q in c_qids]
    p_records = [rec_by_qid[q] for q in p_qids]
    groups_by_qid = {q: str(rec_by_qid[q].get("source_group_id", rec_by_qid[q]["video_id"])) for q in c_qids}

    work_root = Path("work/activitynet_videocomp_20261124")
    mb48 = _load_split_feature_store(work_root, "tune")
    dense_p = work_root / "features" / "tune_dense128"
    mb128 = {"frame_data": _load_dense128_frame_data(work_root, "tune")} if dense_p.exists() else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    online_enc = OnlineMultiBackboneTextEncoder(device=device)
    grounder = JointVPGTransformerGrounder.from_dirs(
        [Path(args.grounder_dir)],
        device=device,
        apply_order_projection=True,
        span2d_mode="gated",
        span2d_gain_thresh=0.20,
        span2d_blend=1.0,
    )

    try:
        snap_c, vram_c = _build_snapshot_for_condition(
            grounder=grounder,
            online_enc=online_enc,
            mb48=mb48,
            mb128=mb128,
            debug_rows=live_doc["results"]["C"]["per_query_debug"],
            preds_map=live_preds["C"],
        )
        snap_en, _ = _build_snapshot_for_condition(
            grounder=grounder,
            online_enc=online_enc,
            mb48=mb48,
            mb128=mb128,
            debug_rows=live_doc["results"]["EN"]["per_query_debug"],
            preds_map=live_preds["EN"],
        )
        snap_vi, _ = _build_snapshot_for_condition(
            grounder=grounder,
            online_enc=online_enc,
            mb48=mb48,
            mb128=mb128,
            debug_rows=live_doc["results"]["VI"]["per_query_debug"],
            preds_map=live_preds["VI"],
        )
    finally:
        if hasattr(online_enc, "unload"):
            online_enc.unload()
        del grounder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    off_sum_c, off_preds_c, base_fc_c = _score_condition(
        records=c_records, snapshots=snap_c, lambda_rel=0.0, groups_by_qid=groups_by_qid
    )
    print(f"[Exp1 OFF C] FC@1={off_sum_c['fc1']}/{off_sum_c['n_queries']} ({off_sum_c['fc1_pct']}%) | K>=4={off_sum_c['k4p_fc1']}/{off_sum_c['k4p_n']} | PE@0.5={off_sum_c['per_event_tiou05_pct']}%", flush=True)

    sweep_rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    best_on_preds_c: dict[str, Any] = off_preds_c
    best_lambda = 0.0
    for lam in (0.05, 0.10, 0.20, 0.35):
        s_on, p_on, _ = _score_condition(
            records=c_records,
            snapshots=snap_c,
            lambda_rel=lam,
            min_evidence=0.15,
            groups_by_qid=groups_by_qid,
            baseline_fc_hits=base_fc_c,
        )
        sweep_rows.append(s_on)
        net = s_on["vs_baseline"]["net"]
        print(
            f"  [lam={lam:.2f}] FC@1={s_on['fc1']}/{s_on['n_queries']} ({s_on['fc1_pct']}%) | net={net:+d} "
            f"(+{s_on['vs_baseline']['rescued_count']}/-{s_on['vs_baseline']['broken_count']}) "
            f"| K>=4={s_on['k4p_fc1']}/{s_on['k4p_n']} | changed_q={s_on['top1_changed_queries']}",
            flush=True,
        )
        if best_row is None or (s_on["fc1"], s_on["k4p_fc1"], s_on["per_event_tiou05_pct"]) > (
            best_row["fc1"], best_row["k4p_fc1"], best_row["per_event_tiou05_pct"]
        ):
            best_row = s_on
            best_on_preds_c = p_on
            best_lambda = lam

    # Also score EN and VI 18 pairs with OFF (0.0) and ON (best_lambda)
    off_sum_en, off_preds_en, base_fc_en = _score_condition(records=p_records, snapshots=snap_en, lambda_rel=0.0, groups_by_qid=groups_by_qid)
    on_sum_en, on_preds_en, _ = _score_condition(records=p_records, snapshots=snap_en, lambda_rel=best_lambda, groups_by_qid=groups_by_qid, baseline_fc_hits=base_fc_en)
    off_sum_vi, off_preds_vi, base_fc_vi = _score_condition(records=p_records, snapshots=snap_vi, lambda_rel=0.0, groups_by_qid=groups_by_qid)
    on_sum_vi, on_preds_vi, _ = _score_condition(records=p_records, snapshots=snap_vi, lambda_rel=best_lambda, groups_by_qid=groups_by_qid, baseline_fc_hits=base_fc_vi)

    provenance = collect_provenance(
        harness_version="exp1_relation_chain_v1",
        workload={"n_tune_c": len(c_records), "n_paraphrase": len(p_records), "fixed_shortlist_from": str(args.live_gap_json)},
    )
    receipt = {
        "provenance": provenance,
        "peak_vram_alloc_mib": vram_c,
        "best_lambda_rel": best_lambda,
        "tune_path_c": {"off": off_sum_c, "best_on": best_row, "sweep": sweep_rows},
        "en_18": {"off": off_sum_en, "on": on_sum_en},
        "vi_18": {"off": off_sum_vi, "on": on_sum_vi},
        "predictions_file": str(preds_out_path),
    }
    preds_doc = {
        "provenance": provenance,
        "best_lambda_rel": best_lambda,
        "off": {"C": off_preds_c, "EN": off_preds_en, "VI": off_preds_vi},
        "on": {"C": best_on_preds_c, "EN": on_preds_en, "VI": on_preds_vi},
    }
    write_json_exclusive(preds_out_path, preds_doc)
    write_json_exclusive(out_path, receipt)
    print(f"[done] Saved Exp1 receipt to {out_path} and predictions to {preds_out_path}", flush=True)


if __name__ == "__main__":
    main()
