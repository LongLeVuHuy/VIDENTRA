"""CPU evaluation of locked ActivityNet and VideoComp splits."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from videntra.benchmarks.activitynet_stage1 import build_captions_stage1_ctx
from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain, evaluate_videocomp
from videntra.query.rules import decompose_query_event_chain
from videntra.retrieval.alignment import (
    localize_exact_segment_chain_dp,
    score_videocomp_order,
    viterbi_subevent_localization,
)
from videntra.storage.feature_store import load_split_feature_store

DEFAULT_TUNE_HPARAMS: dict[str, Any] = {
    "weights": {"pe_bigg": 1.40, "pe_l": 1.10, "sig400": 0.75},
    "qb_alpha": 0.35,
    "dense_pool_alpha": 0.45,
    "dense_topk": 6,
    "clause_ret_alpha": 0.55,
    "dp_rank_alpha": 2.0,
    "order_rank_alpha": 0.85,
    "dp_lambda_bg": 0.30,
    "dp_lambda_peak": 0.35,
    "dp_lambda_len": 0.04,
    "span_mode": "dp_exact",
    "com_beta": 0.35,
    "order_beta": 1.00,
    "min_beta": 0.45,
    "cov_beta": 0.25,
    "vlm_margin_gamma": 1.25,
    "vlm_captions_alpha": 0.45,
    "vlm_vc_alpha": 0.35,
    "vlm_vc_margin_gamma": 999.0,
    "vlm_vc_use_timestamps": True,
    "use_vlm_captions": True,
    "use_vlm_videocomp": True,
}


def _refine_dp_spans_contrast(
    timestamps_sec: list[float],
    ev_curves: np.ndarray,
    dp_spans: list[dict[str, Any]],
    *,
    v_dur: float,
) -> list[dict[str, Any]]:
    """Refine DP segment bounds around DP centers while keeping chronological precedence."""
    from videntra.localization.refine import expand_boundary_contrast

    refined: list[dict[str, Any]] = []
    ts_arr = np.asarray(timestamps_sec, dtype=np.float32)
    prev_s = 0.0
    prev_e = 0.0
    for k, sp in enumerate(dp_spans):
        mid = 0.5 * (float(sp["start_sec"]) + float(sp["end_sec"]))
        anchor_idx = int(np.argmin(np.abs(ts_arr - mid)))
        cs, ce = expand_boundary_contrast(
            timestamps_sec,
            ev_curves[k].tolist(),
            v_dur=v_dur,
            anchor_idx=anchor_idx,
        )
        # Keep tight valid ordering [start_{k-1} <= start_k, end_{k-1} <= end_k] allowing soft overlap
        cs = max(prev_s, min(float(sp["start_sec"]), cs) if k == 0 else max(prev_s, cs))
        ce = max(cs + 0.5, prev_e, ce)
        ce = min(v_dur, ce)
        cs = min(cs, max(0.0, ce - 0.5))
        refined.append({"clause_id": sp["clause_id"], "start_sec": round(cs, 4), "end_sec": round(ce, 4)})
        prev_s, prev_e = cs, ce
    return refined


def evaluate_split_cpu_methods(
    work_root: Path,
    *,
    split: str,
    hparams: Mapping[str, Any] | None = None,
    query_bank: Mapping[str, np.ndarray] | None = None,
    top_k_rerank_stage1: int = 20,
    include_upgraded_stage1: bool = True,
    run_captions: bool = True,
    run_videocomp: bool = True,
    captions_methods_subset: Sequence[str] | None = None,
    preloaded_manifest: Mapping[str, Any] | None = None,
    preloaded_store: Mapping[str, Any] | None = None,
    dp_precomputed_cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
    precomputed_cap_ctx: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run local CPU baselines & calibrated Semi-Markov/3-Axis upgrades on one locked split."""
    hp = dict(DEFAULT_TUNE_HPARAMS)
    if hparams:
        hp.update(hparams)
    w = dict(hp["weights"])
    w_sum = sum(w.values())
    qb_alpha = float(hp["qb_alpha"])
    dense_pool_alpha = float(hp["dense_pool_alpha"])
    dense_topk = max(1, int(hp["dense_topk"]))
    clause_ret_alpha = float(hp["clause_ret_alpha"])
    dp_rank_alpha = float(hp["dp_rank_alpha"])
    order_rank_alpha = float(hp["order_rank_alpha"])
    dp_lambda_bg = float(hp.get("dp_lambda_bg", 0.30))
    dp_lambda_peak = float(hp.get("dp_lambda_peak", 0.35))
    dp_lambda_len = float(hp.get("dp_lambda_len", 0.04))
    span_mode = str(hp.get("span_mode") or "dp_exact")
    com_beta = float(hp["com_beta"])
    order_beta = float(hp["order_beta"])
    min_beta = float(hp["min_beta"])
    cov_beta = float(hp["cov_beta"])

    manifest = (
        dict(preloaded_manifest)
        if preloaded_manifest is not None
        else json.loads((work_root / "splits" / f"{split}_manifest.json").read_text(encoding="utf-8"))
    )
    store = (
        dict(preloaded_store)
        if preloaded_store is not None
        else load_split_feature_store(work_root, split)
    )
    fdata = store["frame_data"]
    tmap = store["text_str_to_idx"]
    tvecs = store["text_vecs"]

    if precomputed_cap_ctx is not None:
        anet_gallery = list(precomputed_cap_ctx["anet_gallery"])
        indexed_anet = set(precomputed_cap_ctx["indexed_anet"])
    else:
        anet_gallery = [str(v) for v in manifest["activitynet"]["gallery_video_ids"] if f"full::{v}" in fdata]
        indexed_anet = set(anet_gallery)

    default_methods = [
        "whole_paragraph_global",
        "independent_clause_contrast",
        "viterbi_chain",
        "exact_semi_markov_dp",
    ]
    if include_upgraded_stage1:
        default_methods.append("exact_semi_markov_dp_calibrated")
    method_names = [
        m for m in default_methods if (captions_methods_subset is None or m in captions_methods_subset)
    ]

    cap_queries: list[dict[str, Any]] = []
    preds_by_method: dict[str, dict[str, Any]] = {m: {} for m in method_names}
    given_vid_by_method: dict[str, dict[str, Any]] = {m: {} for m in method_names}
    stage1_borderline_candidates: list[dict[str, Any]] = []
    cap_results: dict[str, Any] = {}

    if run_captions:
        ctx = (
            precomputed_cap_ctx
            if precomputed_cap_ctx is not None
            else build_captions_stage1_ctx(manifest, store, query_bank, w, dense_topk)
        )
        vid_to_idx = ctx["vid_to_idx"]
        g_frames_flat = ctx["g_frames_flat"]
        g_vid_slices = ctx["g_vid_slices"]
        hub_mean = ctx["hub_mean"]
        rel_by_vid = ctx["rel_by_vid"]
        cap_queries = list(ctx["cap_queries"])
        cap_text_seen = ctx["cap_text_seen"]
        g_sim_by_b = ctx["g_sim_by_b"]
        f_sim_fused = ctx["f_sim_fused"]
        dense_topk_z_by_b = ctx["dense_topk_z_by_b"]
        clause_topk_z = ctx["clause_topk_z"]

        def _fused_frame_curve(vid: str, txt: str) -> np.ndarray:
            vi = vid_to_idx.get(vid)
            ti = cap_text_seen.get(txt)
            if vi is not None and ti is not None and f_sim_fused.shape[1] > 0:
                st_i, en_i = g_vid_slices[vi]
                return f_sim_fused[st_i:en_i, ti]
            idx = tmap[txt]
            fd = fdata[f"full::{vid}"]
            num = np.zeros(len(fd["pts_sec"]), dtype=np.float32)
            for b in ("pe_bigg", "pe_l", "sig400"):
                num += w[b] * (fd[b] @ tvecs[b][idx])
            return num / w_sum

        from videntra.localization.refine import expand_boundary_contrast

        need_base_glob = "whole_paragraph_global" in method_names
        need_base_ind = "independent_clause_contrast" in method_names
        need_base_vit = "viterbi_chain" in method_names
        need_dp_raw = "exact_semi_markov_dp" in method_names
        need_dp_cal = "exact_semi_markov_dp_calibrated" in method_names
        need_any_dp = need_dp_raw or need_dp_cal

        for q in cap_queries:
            qid = str(q["query_id"])
            qt = str(q["query_text"]).strip()
            gt_vid = str(q["video_id"])
            events = list(q["events"])
            cids = [str(ev["clause_id"]) for ev in events]
            ev_texts = [str(ev["text"]).strip() for ev in events]
            rels = ["start"] + ["before"] * (len(events) - 1)

            if qt not in tmap or qt not in cap_text_seen:
                continue
            qt_loc = cap_text_seen[qt]

            # Baseline Stage-1 global multi-backbone fusion
            vis_scores = np.zeros(len(anet_gallery), dtype=np.float32)
            # Calibrated Stage-1: Query-Bank hubness + dense frame top-K + clause frame matching
            cal_scores = np.zeros(len(anet_gallery), dtype=np.float32)
            for b in ("pe_bigg", "pe_l", "sig400"):
                s_b = g_sim_by_b[b][:, qt_loc]
                mu_b = float(np.mean(s_b))
                sd_b = max(1e-6, float(np.std(s_b)))
                z_global = (s_b - mu_b) / sd_b
                vis_scores += w[b] * z_global

                if include_upgraded_stage1 and len(g_frames_flat[b]) > 0:
                    s_adj = s_b - qb_alpha * hub_mean[b]
                    mu_adj = float(np.mean(s_adj))
                    sd_adj = max(1e-6, float(np.std(s_adj)))
                    z_adj = (s_adj - mu_adj) / sd_adj
                    z_dense = dense_topk_z_by_b[b][:, qt_loc]
                    cal_scores += w[b] * (z_adj + dense_pool_alpha * z_dense)

            if include_upgraded_stage1 and len(anet_gallery) > 0:
                ev_locs = [cap_text_seen[et] for et in ev_texts if et in cap_text_seen]
                if ev_locs:
                    cl_mean = np.mean(clause_topk_z[:, ev_locs], axis=1)
                    cal_scores += clause_ret_alpha * cl_mean * w_sum

            top_order_idx = np.argsort(-vis_scores)[:top_k_rerank_stage1]
            top_vids = [anet_gallery[int(i)] for i in top_order_idx]
            if include_upgraded_stage1:
                cal_order_idx = np.argsort(-cal_scores)[:top_k_rerank_stage1]
                cal_top_vids = [anet_gallery[int(i)] for i in cal_order_idx]
            else:
                cal_top_vids = list(top_vids)

            use_only_cal = need_dp_cal and not (need_base_glob or need_base_ind or need_base_vit or need_dp_raw)
            pool_vids = cal_top_vids if use_only_cal else list(dict.fromkeys(top_vids + cal_top_vids))
            eval_vids = list(dict.fromkeys(pool_vids + ([gt_vid] if gt_vid in indexed_anet else [])))
            cache_vid_spans: dict[str, dict[str, Any]] = {m: {} for m in method_names}

            for vid in eval_vids:
                fd = fdata[f"full::{vid}"]
                ts = fd["pts_sec"].tolist()
                ords = fd["ordinals"].tolist()
                dur = fd["duration"]
                v_pos = vid_to_idx.get(vid, -1)
                base_g = float(vis_scores[v_pos]) if v_pos >= 0 else 0.0
                cal_g = float(cal_scores[v_pos]) if (include_upgraded_stage1 and v_pos >= 0) else base_g

                base_dp_key = (vid, qid, 0.30, 0.35, 0.04)
                cal_dp_key = (vid, qid, dp_lambda_bg, dp_lambda_peak, dp_lambda_len)
                need_base_dp_compute = need_dp_raw and (dp_precomputed_cache is None or base_dp_key not in dp_precomputed_cache)
                need_cal_dp_compute = need_dp_cal and (dp_precomputed_cache is None or cal_dp_key not in dp_precomputed_cache)
                ev_curves = None
                if need_base_ind or need_base_vit or need_base_dp_compute or need_cal_dp_compute:
                    ev_curves = np.vstack([_fused_frame_curve(vid, et) for et in ev_texts])

                ws, we = 0.0, dur
                if need_base_glob or need_base_vit:
                    p_curve = _fused_frame_curve(vid, qt)
                    pk_i = int(np.argmax(p_curve))
                    ws, we = expand_boundary_contrast(ts, p_curve.tolist(), v_dur=dur, anchor_idx=pk_i)

                if need_base_glob:
                    cache_vid_spans["whole_paragraph_global"][vid] = (
                        base_g,
                        [{"clause_id": cid, "start_sec": ws, "end_sec": we} for cid in cids],
                    )

                if need_base_ind and ev_curves is not None:
                    ind_sps = []
                    for k_c, cid in enumerate(cids):
                        ck = ev_curves[k_c]
                        ci = int(np.argmax(ck))
                        cs, ce = expand_boundary_contrast(ts, ck.tolist(), v_dur=dur, anchor_idx=ci)
                        ind_sps.append({"clause_id": cid, "start_sec": cs, "end_sec": ce})
                    cache_vid_spans["independent_clause_contrast"][vid] = (
                        float(np.mean(np.max(ev_curves, axis=1))),
                        ind_sps,
                    )

                if need_base_vit and ev_curves is not None:
                    vit = viterbi_subevent_localization(ts, ev_curves, max_gap_sec=45.0)
                    vit_sc = float(vit.avg_score) if vit is not None else 0.0
                    vit_s = float(vit.start_sec) if vit is not None else ws
                    vit_e = float(max(vit_s + 0.5, vit.end_sec)) if vit is not None else we
                    cache_vid_spans["viterbi_chain"][vid] = (
                        vit_sc,
                        [{"clause_id": cid, "start_sec": vit_s, "end_sec": vit_e} for cid in cids],
                    )

                if need_any_dp:
                    def _solve_dp_for_key(cache_key: tuple[Any, ...], lb: float, lp: float, ll: float) -> dict[str, Any]:
                        if dp_precomputed_cache is not None and cache_key in dp_precomputed_cache:
                            return dp_precomputed_cache[cache_key]
                        assert ev_curves is not None
                        seg_res = localize_exact_segment_chain_dp(
                            timestamps_sec=ts,
                            event_vis_curves=ev_curves,
                            clause_ids=cids,
                            clause_texts=ev_texts,
                            relations_to_prev=rels,
                            frame_ordinals=ords,
                            v_dur_sec=dur,
                            max_gap_sec=45.0,
                            lambda_bg=lb,
                            lambda_peak=lp,
                            lambda_len=ll,
                        )
                        if seg_res is not None:
                            raw_dp_sps = [sp.to_dict() for sp in seg_res.spans]
                            entry = {
                                "ok": True,
                                "avg_score": float(seg_res.avg_score),
                                "order_margin": float(seg_res.directional_order_margin),
                                "dp_exact": raw_dp_sps,
                            }
                        else:
                            entry = {"ok": False}
                        if dp_precomputed_cache is not None:
                            dp_precomputed_cache[cache_key] = entry
                        return entry

                    if need_dp_raw:
                        b_dp = _solve_dp_for_key(base_dp_key, 0.30, 0.35, 0.04)
                        if b_dp.get("ok"):
                            cache_vid_spans["exact_semi_markov_dp"][vid] = (
                                base_g + 2.0 * b_dp["avg_score"] + 0.8 * b_dp["order_margin"],
                                b_dp["dp_exact"],
                            )
                        else:
                            cache_vid_spans["exact_semi_markov_dp"][vid] = (base_g, [])

                    if need_dp_cal:
                        c_dp = _solve_dp_for_key(cal_dp_key, dp_lambda_bg, dp_lambda_peak, dp_lambda_len)
                        if c_dp.get("ok"):
                            raw_dp_sps = c_dp["dp_exact"]
                            if span_mode == "dp_contrast_blend":
                                if "dp_contrast_blend" not in c_dp:
                                    if ev_curves is None:
                                        ev_curves = np.vstack([_fused_frame_curve(vid, et) for et in ev_texts])
                                    c_dp["dp_contrast_blend"] = _refine_dp_spans_contrast(ts, ev_curves, raw_dp_sps, v_dur=dur)
                                cal_sps = c_dp["dp_contrast_blend"]
                            else:
                                cal_sps = raw_dp_sps
                            cache_vid_spans["exact_semi_markov_dp_calibrated"][vid] = (
                                cal_g + dp_rank_alpha * c_dp["avg_score"] + order_rank_alpha * c_dp["order_margin"],
                                cal_sps,
                            )
                        else:
                            cache_vid_spans["exact_semi_markov_dp_calibrated"][vid] = (cal_g, [])

            if need_any_dp:
                primary_m = "exact_semi_markov_dp_calibrated" if need_dp_cal else "exact_semi_markov_dp"
                primary_pool = cal_top_vids if need_dp_cal else top_vids
                primary_ranked = sorted(primary_pool, key=lambda v: -cache_vid_spans[primary_m][v][0])
                if len(primary_ranked) >= 2:
                    s_top3 = [float(cache_vid_spans[primary_m][v][0]) for v in primary_ranked[:3]]
                    stage1_borderline_candidates.append({
                        "query_id": qid,
                        "query_text": qt,
                        "candidate_video_ids": [f"full::{v}" for v in primary_ranked[:3]],
                        "stage1_scores": s_top3,
                        "margin_top1_top2": float(s_top3[0] - s_top3[1]),
                        "rel_paths": {f"full::{v}": rel_by_vid.get(v, "") for v in primary_ranked[:3]},
                        "focus_intervals_by_id": {
                            f"full::{v}": [
                                [float(sp["start_sec"]), float(sp["end_sec"])]
                                for sp in cache_vid_spans[primary_m][v][1]
                            ]
                            for v in primary_ranked[:3]
                        },
                    })

            for mname in method_names:
                if mname == "exact_semi_markov_dp":
                    ranked_vids = sorted(top_vids, key=lambda v: -cache_vid_spans[mname][v][0])
                elif mname == "exact_semi_markov_dp_calibrated":
                    ranked_vids = sorted(cal_top_vids, key=lambda v: -cache_vid_spans[mname][v][0])
                else:
                    ranked_vids = list(top_vids)
                preds_by_method[mname][qid] = {
                    "ranked_video_ids": ranked_vids,
                    "top_k_results": [
                        {"video_id": v, "event_spans": cache_vid_spans[mname][v][1]}
                        for v in ranked_vids[:5]
                    ],
                    "candidate_scores": {v: float(cache_vid_spans[mname][v][0]) for v in ranked_vids},
                }
                if gt_vid in indexed_anet:
                    given_vid_by_method[mname][qid] = {
                        "video_id": gt_vid,
                        "event_spans": cache_vid_spans[mname][gt_vid][1],
                    }

        cap_results = {
            mname: evaluate_activitynet_full_chain(
                cap_queries,
                preds_by_method[mname],
                indexed_video_ids=indexed_anet,
                given_video_predictions_by_qid=given_vid_by_method[mname],
            )
            for mname in method_names
        }

    # 2. VideoComp evaluation (ActivityNet-Comp + YouCook2-Comp)
    comp_pairs: list[dict[str, Any]] = []
    comp_scores: dict[str, dict[str, dict[str, float]]] = {}
    comp_results: dict[str, Any] = {}
    if run_videocomp:
        comp_pairs = [
            r for r in (manifest["activitynet"]["records"] + manifest["youcook2"]["records"])
            if r["task_kind"] == "videocomp"
        ]
        comp_scores = {
            "global_paragraph_3backbone": {},
            "viterbi_forward_dp": {},
            "three_axis_compositional": {},
        }
        for r in comp_pairs:
            pid = str(r["pair_id"])
            clip_key = f"clip::{pid}" if f"clip::{pid}" in fdata else f"full::{r['video_id']}"
            if clip_key not in fdata:
                continue
            fd = fdata[clip_key]
            ts = fd["pts_sec"].tolist()
            pos_t = str(r["positive_text"]).strip()
            neg_t = str(r["negative_text"]).strip()
            if pos_t not in tmap or neg_t not in tmap:
                continue

            def _score_pair_candidate(txt: str) -> dict[str, float]:
                c_idx = tmap[txt]
                g_sc = 0.0
                for b in ("pe_bigg", "pe_l", "sig400"):
                    f_mean = np.mean(fd[b], axis=0)
                    f_mean /= max(1e-12, float(np.linalg.norm(f_mean)))
                    g_sc += w[b] * float(np.dot(f_mean, tvecs[b][c_idx]))
                g_sc /= w_sum

                chain = decompose_query_event_chain(txt)
                c_texts = [ec.text for ec in chain if ec.text in tmap] or [txt]
                c_rels = [("start" if i == 0 else ec.relation_to_prev) for i, ec in enumerate(chain) if ec.text in tmap] or ["start"]

                curves = []
                for ct in c_texts:
                    ci = tmap[ct]
                    c_vec = np.zeros(len(ts), dtype=np.float32)
                    for b in ("pe_bigg", "pe_l", "sig400"):
                        c_vec += w[b] * (fd[b] @ tvecs[b][ci])
                    curves.append(c_vec / w_sum)
                c_mat = np.vstack(curves)

                vit_res = viterbi_subevent_localization(ts, c_mat, max_gap_sec=45.0)
                vit_sc = float(vit_res.avg_score) if vit_res is not None else g_sc

                three_ax = score_videocomp_order(
                    ts,
                    c_mat,
                    relations_to_prev=c_rels,
                    global_score=g_sc,
                    beta_order=order_beta,
                    beta_com=com_beta,
                    beta_min=min_beta,
                    beta_cov=cov_beta,
                    use_segment_dp=True,
                )
                return {
                    "global": g_sc,
                    "viterbi": vit_sc,
                    "three_axis": float(three_ax["combined_score"]),
                }

            sp_p = _score_pair_candidate(pos_t)
            sp_n = _score_pair_candidate(neg_t)
            comp_scores["global_paragraph_3backbone"][pid] = {"positive_score": sp_p["global"], "negative_score": sp_n["global"]}
            comp_scores["viterbi_forward_dp"][pid] = {"positive_score": sp_p["viterbi"], "negative_score": sp_n["viterbi"]}
            comp_scores["three_axis_compositional"][pid] = {"positive_score": sp_p["three_axis"], "negative_score": sp_n["three_axis"]}

        comp_results = {
            mname: evaluate_videocomp(comp_pairs, sc_map)
            for mname, sc_map in comp_scores.items()
        }

    return {
        "split": split,
        "hparams": hp,
        "indexed_anet_videos": indexed_anet,
        "activitynet_captions": cap_results,
        "videocomp": comp_results,
        "captions_queries": cap_queries,
        "captions_preds": preds_by_method,
        "given_vid_preds": given_vid_by_method,
        "comp_pairs": comp_pairs,
        "comp_scores": comp_scores,
        "stage1_borderline_candidates": stage1_borderline_candidates,
    }
