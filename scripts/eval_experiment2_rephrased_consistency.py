"""Experiment 2: Rephrased Grounding Consistency + GT Accuracy on 18 Original/EN/VI Triples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from videntra.config.paths import resolve_env_db_path
from videntra.evaluation.multievent_evaluator import compute_tiou, evaluate_activitynet_full_chain
from videntra.evaluation.receipts import assert_receipt_path_available, collect_provenance, default_unique_receipt_path, write_json_exclusive


def _relation_accuracy(pred_rels: Sequence[str], ref_rels: Sequence[str]) -> tuple[int, int]:
    """Compare non-start adjacent relations between parser output and audited reference."""
    p_tail = [str(r).strip().lower() for r in pred_rels[1:]]
    r_tail = [str(r).strip().lower() for r in ref_rels[1:]]
    n_comp = min(len(p_tail), len(r_tail))
    if n_comp == 0:
        return 0, 0
    hits = sum(1 for i in range(n_comp) if p_tail[i] == r_tail[i])
    return hits, len(r_tail)


def _norm_tokens(s: str) -> set[str]:
    return {w for w in "".join(c.lower() if c.isalnum() or c.isspace() else " " for c in str(s)).split() if w}


def _align_events_for_pair(
    spans_orig: Sequence[Mapping[str, Any]],
    spans_para: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[int, int]], int]:
    """Match events 1-to-1 when counts match, else monotonic greedy alignment; return extra/missing count."""
    ko, kp = len(spans_orig), len(spans_para)
    if ko == 0 or kp == 0:
        return [], abs(ko - kp)
    if ko == kp:
        return [(i, i) for i in range(ko)], 0

    # Monotonic chronological greedy matching using proportional index + token similarity
    diff_k = abs(ko - kp)
    pairs: list[tuple[int, int]] = []
    if ko < kp:
        used_p = -1
        for i in range(ko):
            target_j = int(round(i * (kp - 1) / max(1, ko - 1)))
            lo = used_p + 1
            hi = kp - (ko - i)
            if lo > hi:
                break
            toks_o = _norm_tokens(spans_orig[i].get("clause_text", ""))
            best_j = max(
                range(lo, hi + 1),
                key=lambda j: (
                    len(toks_o & _norm_tokens(spans_para[j].get("clause_text", ""))) / max(1, len(toks_o | _norm_tokens(spans_para[j].get("clause_text", "")))),
                    -abs(j - target_j),
                ),
            )
            pairs.append((i, best_j))
            used_p = best_j
    else:
        used_o = -1
        for j in range(kp):
            target_i = int(round(j * (ko - 1) / max(1, kp - 1)))
            lo = used_o + 1
            hi = ko - (kp - j)
            if lo > hi:
                break
            toks_p = _norm_tokens(spans_para[j].get("clause_text", ""))
            best_i = max(
                range(lo, hi + 1),
                key=lambda i: (
                    len(_norm_tokens(spans_orig[i].get("clause_text", "")) & toks_p) / max(1, len(_norm_tokens(spans_orig[i].get("clause_text", "")) | toks_p)),
                    -abs(i - target_i),
                ),
            )
            pairs.append((best_i, j))
            used_o = best_i
    return pairs, diff_k


def _eval_pair_direction(
    *,
    lang_tag: str,
    records_18: Sequence[Mapping[str, Any]],
    audit_by_qid: Mapping[str, Mapping[str, Any]],
    debug_para: Mapping[str, Mapping[str, Any]],
    preds_orig: Mapping[str, Sequence[Mapping[str, Any]]],
    preds_para: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    ev_orig = evaluate_activitynet_full_chain(locked_queries=list(records_18), predictions_by_qid=preds_orig, tiou_threshold=0.5)
    ev_para = evaluate_activitynet_full_chain(locked_queries=list(records_18), predictions_by_qid=preds_para, tiou_threshold=0.5)

    same_video_cnt = 0
    diff_video_cnt = 0
    missing_extra_events_cnt = 0
    comparable_pairs_cnt = 0
    tious_same_vid: list[float] = []
    rel_hits_tot = 0
    rel_ref_tot = 0
    both_fc_hit = 0
    jointly_wrong_same_vid = 0
    per_triple: list[dict[str, Any]] = []

    for rec, fc_o, fc_p in zip(records_18, ev_orig["per_query_hits"], ev_para["per_query_hits"]):
        qid = str(rec["query_id"])
        gt_vid = str(rec["video_id"])
        c_o = (preds_orig.get(qid) or [{}])[0]
        c_p = (preds_para.get(qid) or [{}])[0]
        vo = str(c_o.get("video_id") or "")
        vp = str(c_p.get("video_id") or "")
        same_vid = bool(vo and vp and vo == vp)
        if same_vid:
            same_video_cnt += 1
        else:
            diff_video_cnt += 1

        sp_o = list(c_o.get("event_spans") or ())
        sp_p = list(c_p.get("event_spans") or ())
        aligned, extra_diff = _align_events_for_pair(sp_o, sp_p)

        ref_rels = audit_by_qid[qid]["audited_reference_relations"]
        p_rels = debug_para[qid].get("event_relations_to_prev") or ()
        rh, rt = _relation_accuracy(p_rels, ref_rels)
        rel_hits_tot += rh
        rel_ref_tot += rt

        pair_tious: list[float] = []
        if same_vid:
            missing_extra_events_cnt += extra_diff
            comparable_pairs_cnt += len(aligned)
            for io, ip in aligned:
                val = compute_tiou(
                    float(sp_o[io]["start_sec"]),
                    float(sp_o[io]["end_sec"]),
                    float(sp_p[ip]["start_sec"]),
                    float(sp_p[ip]["end_sec"]),
                )
                pair_tious.append(round(val, 4))
                tious_same_vid.append(val)
            if fc_o and fc_p:
                both_fc_hit += 1
            elif (not fc_o) and (not fc_p):
                jointly_wrong_same_vid += 1

        per_triple.append({
            "query_id": qid,
            "gt_vid": gt_vid,
            "orig_top1": vo,
            "para_top1": vp,
            "same_video": same_vid,
            "orig_pred_k": len(sp_o),
            "para_pred_k": len(sp_p),
            "missing_or_extra_events": extra_diff if same_vid else None,
            "comparable_pairs": len(aligned) if same_vid else 0,
            "mean_pair_tiou": round(float(np.mean(pair_tious)), 4) if pair_tious else None,
            "rel_hits_vs_audit": [rh, rt],
            "orig_fc_hit": bool(fc_o),
            "para_fc_hit": bool(fc_p),
        })

    n = len(records_18)
    return {
        "language": lang_tag,
        "n_triples": n,
        "top1_same_video_count": same_video_cnt,
        "top1_same_video_rate_pct": round(100.0 * same_video_cnt / max(1, n), 2),
        "different_video_count": diff_video_cnt,
        "missing_or_extra_event_count_on_same_video": missing_extra_events_cnt,
        "comparable_event_pairs_count_on_same_video": comparable_pairs_cnt,
        "mean_span_tiou_same_video": round(float(np.mean(tious_same_vid)), 4) if tious_same_vid else 0.0,
        "relation_accuracy_pct": round(100.0 * rel_hits_tot / max(1, rel_ref_tot), 2),
        "relation_hits": rel_hits_tot,
        "relation_total": rel_ref_tot,
        "orig_fc1": int(sum(1 for x in ev_orig["per_query_hits"] if x)),
        "para_fc1": int(sum(1 for x in ev_para["per_query_hits"] if x)),
        "consistent_and_both_fc_hit": both_fc_hit,
        "consistent_but_jointly_wrong": jointly_wrong_same_vid,
        "per_triple": per_triple,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2: Rephrased Grounding Consistency & GT Check")
    parser.add_argument("--audit-json", required=True)
    parser.add_argument("--live-gap-json", required=True)
    parser.add_argument("--exp1-json", required=True)
    parser.add_argument("--manifest", default="work/activitynet_videocomp_20261124/splits/tune_manifest.json")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    out_path = assert_receipt_path_available(
        Path(args.out_json) if args.out_json else default_unique_receipt_path("exp2_rephrased_consistency")
    )

    audit_doc = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
    audit_by_qid = {str(t["query_id"]): t for t in audit_doc["triples"]}
    live_doc = json.loads(Path(args.live_gap_json).read_text(encoding="utf-8"))
    exp1_doc = json.loads(Path(args.exp1_json).read_text(encoding="utf-8"))
    exp1_preds = json.loads(Path(exp1_doc["predictions_file"]).read_text(encoding="utf-8"))

    with sqlite3.connect(str(resolve_env_db_path(None))) as conn:
        indexed = {str(r[0]) for r in conn.execute("SELECT DISTINCT video_id FROM Keyframes")}
    manifest_doc = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    rec_by_qid = {
        str(r["query_id"]): r
        for r in manifest_doc["activitynet"]["records"]
        if r.get("task_kind") == "captions" and str(r.get("video_id")) in indexed
    }
    p_qids = [str(t["query_id"]) for t in audit_doc["triples"]]
    records_18 = [rec_by_qid[q] for q in p_qids]

    dbg_en = {str(d["query_id"]): d for d in live_doc["results"]["EN"]["per_query_debug"]}
    dbg_vi = {str(d["query_id"]): d for d in live_doc["results"]["VI"]["per_query_debug"]}

    results: dict[str, Any] = {}
    for mode_key in ("off", "on"):
        mode_preds = exp1_preds[mode_key]
        res_en = _eval_pair_direction(
            lang_tag="EN_vs_Original_C",
            records_18=records_18,
            audit_by_qid=audit_by_qid,
            debug_para=dbg_en,
            preds_orig=mode_preds["C"],
            preds_para=mode_preds["EN"],
        )
        res_vi = _eval_pair_direction(
            lang_tag="VI_vs_Original_C",
            records_18=records_18,
            audit_by_qid=audit_by_qid,
            debug_para=dbg_vi,
            preds_orig=mode_preds["C"],
            preds_para=mode_preds["VI"],
        )
        results[mode_key] = {"EN": res_en, "VI": res_vi}
        print(
            f"[{mode_key}] EN: sameVid={res_en['top1_same_video_count']}/18 tIoU={res_en['mean_span_tiou_same_video']} "
            f"relAcc={res_en['relation_accuracy_pct']}% FC1={res_en['para_fc1']} (both={res_en['consistent_and_both_fc_hit']}, wrong={res_en['consistent_but_jointly_wrong']})",
            flush=True,
        )
        print(
            f"[{mode_key}] VI: sameVid={res_vi['top1_same_video_count']}/18 tIoU={res_vi['mean_span_tiou_same_video']} "
            f"relAcc={res_vi['relation_accuracy_pct']}% FC1={res_vi['para_fc1']} (both={res_vi['consistent_and_both_fc_hit']}, wrong={res_vi['consistent_but_jointly_wrong']})",
            flush=True,
        )

    receipt = {
        "provenance": collect_provenance(
            harness_version="exp2_rephrased_consistency_v1",
            workload={"n_triples": len(records_18), "audit_file": str(args.audit_json), "exp1_file": str(args.exp1_json)},
        ),
        "results": results,
    }
    write_json_exclusive(out_path, receipt)
    print(f"[done] Saved Exp2 receipt to {out_path}", flush=True)


if __name__ == "__main__":
    main()
