"""Lean 3-stage VPG cascade orchestration (shortlist -> adaptive 48f/128f VPG -> fast/VLM rerank)."""
from __future__ import annotations

from dataclasses import replace as dataclass_replace
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from videntra.query.schemas import ModalityRoutingPlan
from videntra.retrieval.alignment import EventChainLocalizationResult
from videntra.retrieval.result_assembly import (
    resolve_moment_frame_indices as _resolve_moment_frame_indices,
    select_best_scoring_keyframe as _select_best_scoring_keyframe,
)
from videntra.retrieval.visual import RankedMoment

from .context import LeanCascadeConfig, LeanCascadeDeps, LeanCascadeOutput


def _mb_frame_scores_for_video(
    vid_key: str,
    *,
    mb48: Mapping[str, Any],
    mb128: Mapping[str, Any] | None,
    sub_clauses: Sequence[str],
    cl_embs_mb: Mapping[str, np.ndarray],
    active_bbs: Sequence[str],
    prefer_dense: bool = False,
    return_clause_matrix: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    fd_m = None
    if prefer_dense and mb128 is not None:
        fd_m = mb128["frame_data"].get(f"full::{vid_key}") or mb128["frame_data"].get(vid_key)
    if fd_m is None:
        fd_m = mb48["frame_data"].get(f"full::{vid_key}") or mb48["frame_data"].get(vid_key)
    if fd_m is None or "pts_sec" not in fd_m:
        return None, None
    pts_m = np.asarray(fd_m["pts_sec"], dtype=np.float64)
    if return_clause_matrix:
        n_cl = len(sub_clauses)
        c_acc = np.zeros((len(active_bbs), n_cl, len(pts_m)), dtype=np.float32)
        used_cnt = 0
        for b in active_bbs:
            if b in fd_m and b in cl_embs_mb:
                f_m = np.asarray(fd_m[b], dtype=np.float32)
                f_m = f_m / np.maximum(np.linalg.norm(f_m, axis=1, keepdims=True), 1e-8)
                q_m = np.asarray(cl_embs_mb[b], dtype=np.float32)
                q_m = q_m / np.maximum(np.linalg.norm(q_m, axis=1, keepdims=True), 1e-8)
                c_acc[used_cnt] = q_m @ f_m.T
                used_cnt += 1
        if used_cnt == 0:
            return pts_m, None
        return pts_m, np.mean(c_acc[:used_cnt], axis=0)
    s_acc = np.zeros((len(active_bbs), len(pts_m)), dtype=np.float32)
    used_cnt = 0
    for b in active_bbs:
        if b in fd_m and b in cl_embs_mb:
            f_m = np.asarray(fd_m[b], dtype=np.float32)
            f_m = f_m / np.maximum(np.linalg.norm(f_m, axis=1, keepdims=True), 1e-8)
            q_m = np.asarray(cl_embs_mb[b], dtype=np.float32)
            q_m = q_m / np.maximum(np.linalg.norm(q_m, axis=1, keepdims=True), 1e-8)
            s_acc[used_cnt] = np.max(q_m @ f_m.T, axis=0)
            used_cnt += 1
    if used_cnt == 0:
        return pts_m, None
    return pts_m, np.mean(s_acc[:used_cnt], axis=0)


def _build_pts_fallback_spans(
    cvid_fb: str,
    dur_fb: float,
    kf_fb: Sequence[Mapping[str, Any]],
    reason_fb: str,
    *,
    mb48: Mapping[str, Any],
    mb128: Mapping[str, Any] | None,
    sub_clauses: Sequence[str],
    sub_clause_ids: Sequence[str],
    sub_clause_rels: Sequence[str],
    cl_embs_mb: Mapping[str, np.ndarray],
    active_bbs: Sequence[str],
    grounding_fallbacks: list[dict[str, Any]],
) -> tuple[
    dict[str, Any],
    dict[str, tuple[float, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any] | None,
    bool,
    bool,
    float,
    float,
    float,
    dict[str, Any],
]:
    grounding_fallbacks.append({"video_id": str(cvid_fb), "reason": reason_fb})
    fd_fb = mb48["frame_data"].get(f"full::{cvid_fb}") or mb48["frame_data"].get(cvid_fb)
    pts_fb = (
        np.asarray(fd_fb["pts_sec"], dtype=np.float64)
        if (fd_fb is not None and "pts_sec" in fd_fb and len(fd_fb["pts_sec"]) > 0)
        else None
    )
    if pts_fb is None and kf_fb:
        pts_vals = [
            float(k["pts_time"])
            for k in kf_fb
            if k.get("pts_time") is not None and math.isfinite(float(k["pts_time"]))
        ]
        if pts_vals:
            pts_fb = np.asarray(sorted(pts_vals), dtype=np.float64)
    cl_scores_fb: np.ndarray | None = None
    if pts_fb is not None and len(pts_fb) > 0 and fd_fb is not None:
        _, cl_scores_fb = _mb_frame_scores_for_video(
            cvid_fb,
            mb48=mb48,
            mb128=mb128,
            sub_clauses=sub_clauses,
            cl_embs_mb=cl_embs_mb,
            active_bbs=active_bbs,
            prefer_dense=False,
            return_clause_matrix=True,
        )
    k_n = max(1, len(sub_clauses))
    spans_fb: list[dict[str, Any]] = []
    for k_i in range(k_n):
        cid_i = str(sub_clause_ids[k_i]) if k_i < len(sub_clause_ids) else f"e{k_i}"
        txt_i = str(sub_clauses[k_i]) if k_i < len(sub_clauses) else ""
        rel_i = str(sub_clause_rels[k_i]) if k_i < len(sub_clause_rels) else ("start" if k_i == 0 else "before")
        if pts_fb is not None and len(pts_fb) > 0:
            if cl_scores_fb is not None and k_i < cl_scores_fb.shape[0] and cl_scores_fb.shape[1] == len(pts_fb):
                pk_idx = int(np.argmax(cl_scores_fb[k_i]))
            else:
                pk_idx = min(len(pts_fb) - 1, int(round((k_i + 0.5) * len(pts_fb) / float(k_n))) - 1)
                pk_idx = max(0, pk_idx)
            c_t = float(pts_fb[pk_idx])
            half_w = max(1.5, min(6.0, dur_fb / float(2 * k_n + 2)))
            s_fb = max(0.0, min(dur_fb - 0.5, c_t - half_w))
            e_fb = min(dur_fb, max(s_fb + 0.5, c_t + half_w))
            sc_fb = (
                float(cl_scores_fb[k_i, pk_idx])
                if (cl_scores_fb is not None and k_i < cl_scores_fb.shape[0])
                else 0.0
            )
        else:
            seg_w = max(0.5, dur_fb / float(k_n))
            s_fb = min(dur_fb - 0.5, float(k_i) * seg_w)
            e_fb = min(dur_fb, max(s_fb + 0.5, float(k_i + 1) * seg_w))
            sc_fb = 0.0
        spans_fb.append({
            "clause_id": cid_i,
            "text": txt_i,
            "relation_to_prev": rel_i,
            "start_sec": round(s_fb, 2),
            "end_sec": round(e_fb, 2),
            "score": round(sc_fb, 4),
            "status": "fallback_pts_peak",
        })
    return tuple(spans_fb)


def _shortlist_and_augment_lean_candidates(
    config: LeanCascadeConfig,
    deps: LeanCascadeDeps,
    *,
    query: str,
    top_k: int,
    filters: dict[str, Any] | None,
    routing_plan: ModalityRoutingPlan | None,
    mb48: Mapping[str, Any],
    cl_embs_mb: Mapping[str, np.ndarray],
    active_bbs: Sequence[str],
    primary_q_864_mat: np.ndarray | None,
    lazy_864_fn: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None,
) -> tuple[list[tuple[str, float]], list[str], dict[str, float], dict[str, Any], dict[str, int]]:
    """Stage 1 lean: 3-BB shortlist, conditional lazy 768/864, aug backfill, and lexical injection."""
    shortlist_k = max(24, int(top_k))
    shortlist_3bb = deps.shortlist_3bb_candidates_fn(
        mb48,
        (),
        filters,
        cl_embs_override=cl_embs_mb,
        active_backbones=active_bbs,
        top_k=shortlist_k,
    )
    base_3bb_map = {cvid: sc for cvid, sc in shortlist_3bb}
    cand_vids = [cvid for cvid, _ in shortlist_3bb[:20]]
    cand_set = set(cand_vids)

    if (
        config.defer_768_encode_mode == "conditional_fallback"
        and primary_q_864_mat is None
        and lazy_864_fn is not None
    ):
        top1_sc = float(shortlist_3bb[0][1]) if shortlist_3bb else 0.0
        top2_sc = float(shortlist_3bb[1][1]) if len(shortlist_3bb) >= 2 else 0.0
        if len(shortlist_3bb) < 20 or (top1_sc - top2_sc) < 0.015 or top1_sc < 0.22:
            _, _, _, primary_q_864_mat = lazy_864_fn()

    if deps.aug_index is not None and primary_q_864_mat is not None and len(cand_vids) < 24:
        k_aug = min(160, int(deps.aug_index.ntotal))
        if k_aug > 0:
            _, aug_fids = deps.aug_index.search(primary_q_864_mat, k_aug)
            min_3bb = min(base_3bb_map.values(), default=0.0) - 0.01
            for fid_raw in aug_fids[0]:
                fid = int(fid_raw)
                info = deps.keyframe_map.get(fid)
                if info is None:
                    continue
                cvid = str(info["video_id"])
                if cvid in cand_set or not deps.video_passes_filters_fn(cvid, filters):
                    continue
                if (f"full::{cvid}" not in mb48["frame_data"]) and (cvid not in mb48["frame_data"]):
                    continue
                cand_vids.append(cvid)
                cand_set.add(cvid)
                base_3bb_map.setdefault(cvid, float(min_3bb))
                if len(cand_vids) >= 24:
                    break
    for cvid, _ in shortlist_3bb[20:]:
        if len(cand_vids) >= 24:
            break
        if cvid not in cand_set:
            cand_vids.append(cvid)
            cand_set.add(cvid)

    lex_map, lex_counts = deps.query_lexical_candidates_fn(query, routing_plan, filters)
    if lex_map:
        lex_sorted = sorted(
            (
                (vid, info["lex_combined"])
                for vid, info in lex_map.items()
                if info["specificity_ok"]
                and vid not in cand_set
                and ((f"full::{vid}" in mb48["frame_data"]) or (vid in mb48["frame_data"]))
            ),
            key=lambda item: (-item[1], item[0]),
        )
        if lex_sorted:
            for lvid, _ in lex_sorted[:6]:
                cand_vids.append(lvid)
                cand_set.add(lvid)
                if lvid not in base_3bb_map:
                    base_3bb_map[lvid] = min(base_3bb_map.values(), default=0.0) - 0.01
    return shortlist_3bb, cand_vids, base_3bb_map, lex_map, lex_counts


def _ground_lean_candidates(
    config: LeanCascadeConfig,
    deps: LeanCascadeDeps,
    *,
    cand_vids: Sequence[str],
    base_3bb_map: Mapping[str, float],
    sub_clauses: Sequence[str],
    sub_clause_ids: Sequence[str],
    sub_clause_rels: Sequence[str],
    cl_embs_mb: Mapping[str, np.ndarray],
    active_bbs: Sequence[str],
    mb48: Mapping[str, Any],
) -> tuple[
    dict[str, Any],
    dict[str, tuple[float, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any] | None,
    bool,
    bool,
    float,
    float,
    float,
    dict[str, Any],
]:
    """Stage 2 lean: adaptive 48f/128f VPG batch grounding, C2F Top-K fusion, and selective reloc."""
    c2f_k = max(0, int(config.coarse_to_fine_top_k))
    use_dense128 = (len(sub_clauses) >= 4) and (c2f_k == 0)
    mb128 = deps.ensure_mb_dense128_store_fn() if (use_dense128 or c2f_k > 0) else None
    loc_mb = mb128 if (use_dense128 and mb128 is not None) else mb48
    loc_fallback = mb48 if loc_mb is not mb48 else None

    grounder_backend_telemetry: list[dict[str, Any]] = []
    grounder_traces: dict[str, dict[str, Any]] = {}
    vpg_signals: dict[str, tuple[float, float]] = {}
    vpg_extras: dict[str, dict[str, float]] = {}
    coarse_cons_map: dict[str, np.ndarray] = {}
    event_sigs_map: dict[str, dict[str, np.ndarray]] = {}
    rank_hints = {cvid: i for i, cvid in enumerate(cand_vids)}

    should_capture_sigs = bool(
        config.selective_reloc_config
        or config.capture_vpg_signals
        or config.capture_reloc_inputs
    )
    t_vpg_48f_start = time.perf_counter()
    vpg_chains = deps.batch_localize_grounder_v2_fn(
        cand_vids,
        sub_clause_ids,
        sub_clauses,
        sub_clause_rels,
        vpg_signals_out=vpg_signals,
        telemetry_list_out=grounder_backend_telemetry,
        grounder_traces_out=grounder_traces,
        rank_hints=rank_hints,
        stage_tag="lean_stage2_dense128" if loc_mb is mb128 else "lean_stage2_48f",
        mb_store_override=loc_mb,
        fallback_mb_store=loc_fallback,
        cl_embs_override=cl_embs_mb,
        active_backbones=active_bbs,
        seed_consensus_out=coarse_cons_map if config.c2f_multiscale_fusion else None,
        extra_signals_out=vpg_extras,
        event_signals_out=event_sigs_map if should_capture_sigs else None,
    )
    t_vpg_48f_ms = (time.perf_counter() - t_vpg_48f_start) * 1000.0
    if not vpg_chains:
        return (
            vpg_chains,
            vpg_signals,
            vpg_extras,
            event_sigs_map,
            grounder_traces,
            grounder_backend_telemetry,
            mb128,
            use_dense128,
            False,
            t_vpg_48f_ms,
            0.0,
            0.0,
            {},
        )

    c2f_applied = False
    t_c2f_128f_ms = 0.0
    if c2f_k > 0 and mb128 is not None:
        vals_0 = [base_3bb_map.get(v, 0.0) for v in cand_vids]
        mu_0, sd_0 = float(np.mean(vals_0)), max(1e-5, float(np.std(vals_0)))
        vpg_0 = [v for v in cand_vids if v in vpg_signals]
        vm_0 = [vpg_signals[v][0] for v in vpg_0]
        sa_0 = [vpg_signals[v][1] for v in vpg_0]
        mu_vm0, sd_vm0 = (float(np.mean(vm_0)), max(1e-5, float(np.std(vm_0)))) if vm_0 else (0.0, 1.0)
        mu_sa0, sd_sa0 = (float(np.mean(sa_0)), max(1e-5, float(np.std(sa_0)))) if sa_0 else (0.0, 1.0)
        scored_coarse = []
        for v in cand_vids:
            z3 = (base_3bb_map.get(v, 0.0) - mu_0) / sd_0
            if v in vpg_signals:
                vm, sa = vpg_signals[v]
                sc0 = (
                    0.50
                    + 0.15 * z3
                    + float(config.grounder_vpg_alpha) * 0.25 * ((vm - mu_vm0) / sd_vm0)
                    + float(config.grounder_vpg_rerank_weight) * 0.25 * ((sa - mu_sa0) / sd_sa0)
                )
            else:
                sc0 = 0.30 + 0.15 * z3
            scored_coarse.append((sc0, v))
        scored_coarse.sort(key=lambda item: (-item[0], item[1]))
        top_c2f = [
            v
            for _, v in scored_coarse[:c2f_k]
            if (f"full::{v}" in mb128["frame_data"] or v in mb128["frame_data"])
        ]
        if top_c2f:
            fine_cons_map: dict[str, np.ndarray] = {}
            coarse_sig_backup = {v: vpg_signals[v] for v in top_c2f if v in vpg_signals}
            t_c2f_start = time.perf_counter()
            refined = deps.batch_localize_grounder_v2_fn(
                top_c2f,
                sub_clause_ids,
                sub_clauses,
                sub_clause_rels,
                vpg_signals_out=vpg_signals,
                telemetry_list_out=grounder_backend_telemetry,
                grounder_traces_out=grounder_traces,
                rank_hints=rank_hints,
                stage_tag="lean_stage2_c2f_128f",
                mb_store_override=mb128,
                fallback_mb_store=mb48,
                cl_embs_override=cl_embs_mb,
                active_backbones=active_bbs,
                seed_consensus_out=fine_cons_map if config.c2f_multiscale_fusion else None,
                extra_signals_out=vpg_extras,
                event_signals_out=event_sigs_map if should_capture_sigs else None,
            )
            t_c2f_128f_ms = (time.perf_counter() - t_c2f_start) * 1000.0
            if refined:
                if config.c2f_multiscale_fusion:
                    from videntra.localization.vpg_transformer import (
                        JointVPGTransformerGrounder,
                        fuse_multiscale_event_chains,
                    )

                    grounder_obj = deps.ensure_grounder_v2_fn()
                    bb_names = tuple(grounder_obj.backbone_names) if grounder_obj is not None else tuple(active_bbs)
                    for vid_f, res_fine in refined.items():
                        res_coarse = vpg_chains.get(vid_f)
                        if res_coarse is not None and vid_f in coarse_cons_map and vid_f in fine_cons_map:
                            v_dur_f = float(
                                deps.video_durations.get(
                                    vid_f, max(res_coarse.overall_end_sec, res_fine.overall_end_sec, 60.0)
                                )
                            )
                            fused_res = fuse_multiscale_event_chains(
                                res_coarse,
                                res_fine,
                                coarse_consensus=coarse_cons_map[vid_f],
                                fine_consensus=fine_cons_map[vid_f],
                                duration_sec=v_dur_f,
                                temp=config.c2f_fusion_temp,
                                base_fine_weight=config.c2f_base_fine_weight,
                                k4_fine_bonus=config.c2f_k4_fine_bonus,
                            )
                            vpg_chains[vid_f] = fused_res
                            fd_sa = (
                                mb128["frame_data"].get(f"full::{vid_f}")
                                or mb128["frame_data"].get(vid_f)
                                or mb48["frame_data"].get(f"full::{vid_f}")
                            )
                            if fd_sa is not None and vid_f in vpg_signals:
                                sa_fused = JointVPGTransformerGrounder._compute_span_align_score(
                                    fd_sa["pts_sec"].astype(np.float64),
                                    fused_res.spans,
                                    {b: fd_sa[b] for b in bb_names if b in fd_sa},
                                    cl_embs_mb,
                                    bb_names,
                                )
                                vm_c = coarse_sig_backup.get(vid_f, vpg_signals[vid_f])[0]
                                vm_f = vpg_signals[vid_f][0]
                                vpg_signals[vid_f] = (0.5 * (vm_c + vm_f), float(sa_fused))
                        else:
                            vpg_chains[vid_f] = res_fine
                else:
                    vpg_chains.update(refined)
                c2f_applied = True

    t_selective_reloc_ms = 0.0
    selective_reloc_stats: dict[str, Any] = {}
    if config.selective_reloc_config and bool(config.selective_reloc_config.get("enabled", True)) and vpg_chains:
        t_sel_start = time.perf_counter()
        selective_reloc_stats = deps.apply_selective_relocalization_fn(
            vpg_chains=vpg_chains,
            event_sigs_map=event_sigs_map,
            vpg_signals=vpg_signals,
            cand_vids=cand_vids,
            sub_clauses=sub_clauses,
            sub_clause_rels=sub_clause_rels,
            cl_embs_mb=cl_embs_mb,
            active_bbs=active_bbs,
            mb48=mb48,
            mb128=mb128,
        )
        t_selective_reloc_ms = (time.perf_counter() - t_sel_start) * 1000.0

    return (
        vpg_chains,
        vpg_signals,
        vpg_extras,
        event_sigs_map,
        grounder_traces,
        grounder_backend_telemetry,
        mb128,
        use_dense128,
        c2f_applied,
        t_vpg_48f_ms,
        t_c2f_128f_ms,
        t_selective_reloc_ms,
        selective_reloc_stats,
    )


def _apply_lean_fast_rerank_and_lexical(
    config: LeanCascadeConfig,
    deps: LeanCascadeDeps,
    *,
    query: str,
    final_results: list[RankedMoment],
    cand_moments: list[RankedMoment],
    cand_vids: Sequence[str],
    base_3bb_map: Mapping[str, float],
    cl_embs_mb: Mapping[str, np.ndarray],
    active_bbs: Sequence[str],
    sub_clause_rels: Sequence[str],
    mb48: Mapping[str, Any],
    vpg_signals: Mapping[str, tuple[float, float]],
    vpg_extras: Mapping[str, dict[str, float]],
    lex_map: Mapping[str, Any],
    diversity_lambda: float | None,
) -> tuple[list[RankedMoment], list[RankedMoment], dict[str, Any], list[str], float, dict[str, Any]]:
    """Stage 3 lean: fast reranker (LightGBM/training-free), MMR diversity, and lexical boost."""
    t_fast_rerank_ms = 0.0
    fast_rerank_info: dict[str, Any] = {
        "mode": config.fast_reranker_mode,
        "applied": False,
        "mmr_applied": False,
        "active_backbones": list(active_bbs),
    }
    rf_vid_embs: dict[str, np.ndarray] = {}
    rf_q_vec: np.ndarray | None = None
    if config.fast_reranker_mode != "off" and final_results:
        from videntra.ranking.fast_reranker import (
            compute_training_free_pool_scores,
            extract_runtime_pool_features,
            score_offline_narrations,
        )
        from videntra.ranking.relevance_feedback import apply_mmr_rerank

        t_fr0 = time.perf_counter()
        packed_hub = deps.ensure_mb_packed_and_hubness_fn(mb48)
        if packed_hub is not None:
            nar_scores: dict[str, float] | None = None
            if deps.db_conn is not None:
                try:
                    has_fts = deps.db_conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fts_narrations'"
                    ).fetchone()
                    if has_fts is not None:
                        dense_nar_p = config.fast_reranker_dir.parent / "offline_narrations_tune.npz"
                        q_sig = cl_embs_mb["sig400"].mean(axis=0) if "sig400" in cl_embs_mb else None
                        nar_scores = score_offline_narrations(
                            query,
                            cand_vids,
                            db_path=config.db_path,
                            dense_npz_path=dense_nar_p if dense_nar_p.is_file() else None,
                            query_vec=q_sig,
                        )
                except Exception:
                    nar_scores = None

            base_cand_scores = [base_3bb_map.get(v, 0.0) for v in cand_vids]
            pool_mat, rf_vid_embs, rf_q_vec = extract_runtime_pool_features(
                cand_vids=cand_vids,
                base_scores=base_cand_scores,
                clause_embs=cl_embs_mb,
                rels=sub_clause_rels,
                packed=packed_hub,
                vpg_signals=vpg_signals,
                vpg_extras=vpg_extras,
                narration_scores=nar_scores,
            )
            has_full_3bb = all(b in active_bbs for b in ("pe_bigg", "pe_l", "sig400"))
            lgbm_mdl = None
            eff_fr_mode = "training_free"
            if has_full_3bb:
                lgbm_mdl = deps.ensure_fast_reranker_fn("3bb")
                if lgbm_mdl is not None:
                    eff_fr_mode = "lgbm_lambdarank"
            elif "sig400" in active_bbs:
                lgbm_mdl = deps.ensure_fast_reranker_fn("1bb")
                if lgbm_mdl is not None:
                    eff_fr_mode = "lgbm_lambdarank_1bb"
            if lgbm_mdl is not None:
                raw_fr = lgbm_mdl.predict_pool(pool_mat)
            else:
                raw_fr = compute_training_free_pool_scores(pool_mat)
                eff_fr_mode = "training_free"

            mu_fr = float(np.mean(raw_fr)) if raw_fr.size else 0.0
            sd_fr = max(1e-5, float(np.std(raw_fr))) if raw_fr.size else 1.0
            fr_map = {
                vid: round(0.50 + 0.15 * float((sc - mu_fr) / sd_fr), 5)
                for vid, sc in zip(cand_vids, raw_fr.tolist())
            }
            mom_by_vid = {m.video_id: m for m in final_results}
            ordered_fr = sorted(cand_vids, key=lambda v: (-fr_map.get(v, 0.0), v))
            mmr_applied = False
            if diversity_lambda is not None and 0.0 <= float(diversity_lambda) < 1.0 and rf_vid_embs:
                ordered_fr = apply_mmr_rerank(
                    ordered_fr,
                    fr_map,
                    rf_vid_embs,
                    diversity_lambda=float(diversity_lambda),
                    top_k=len(ordered_fr),
                )
                mmr_applied = True
                fr_map = {
                    vid: round(0.95 - 0.015 * float(pos), 5)
                    for pos, vid in enumerate(ordered_fr)
                }

            new_moms = [
                dataclass_replace(
                    mom_by_vid[vid],
                    ranking_score=fr_map[vid],
                    match_status=f"visual+lean_vpg+{eff_fr_mode}",
                )
                for vid in ordered_fr
                if vid in mom_by_vid
            ]
            if new_moms:
                final_results = new_moms
                cand_moments = list(new_moms)
                fast_rerank_info = {
                    "mode": eff_fr_mode,
                    "applied": True,
                    "mmr_applied": mmr_applied,
                    "diversity_lambda": float(diversity_lambda) if diversity_lambda is not None else None,
                    "active_backbones": list(active_bbs),
                }
        t_fast_rerank_ms = round((time.perf_counter() - t_fr0) * 1000.0, 2)

    rf_state = {
        "snapshot_id": "corpus_current",
        "moments_by_vid": {m.video_id: m for m in cand_moments},
        "base_scores": {m.video_id: float(m.ranking_score) for m in cand_moments},
        "video_embs": rf_vid_embs,
        "query_vec": rf_q_vec,
    }
    lex_boosted_vids: list[str] = []
    if lex_map and final_results:
        med_vis_3bb = float(np.median([base_3bb_map.get(v, 0.0) for v in cand_vids])) if cand_vids else 0.0
        boosted_results: list[RankedMoment] = []
        for mom in final_results:
            li = lex_map.get(mom.video_id)
            v_3bb = float(base_3bb_map.get(mom.video_id, 0.0))
            if li is not None and li["specificity_ok"] and v_3bb >= (med_vis_3bb - 0.08):
                lex_bonus = min(
                    0.24,
                    0.125 * min(1.5, float(li["ocr_score"])) + 0.105 * min(1.5, float(li["asr_score"])),
                )
                if lex_bonus > 0.0:
                    tags: list[str] = []
                    if li["ocr_score"] > 0.0 and "ocr" not in mom.match_status:
                        tags.append("ocr")
                    if li["asr_score"] > 0.0 and "asr" not in mom.match_status:
                        tags.append("asr")
                    new_status = f"{mom.match_status}+{'+'.join(tags)}" if tags else mom.match_status
                    new_sc = round(float(mom.ranking_score) + lex_bonus, 5)
                    mom = dataclass_replace(mom, ranking_score=new_sc, match_status=new_status)
                    rf_state["moments_by_vid"][mom.video_id] = mom
                    rf_state["base_scores"][mom.video_id] = float(new_sc)
                    lex_boosted_vids.append(mom.video_id)
            boosted_results.append(mom)
        if lex_boosted_vids:
            boosted_results.sort(key=lambda m: (-float(m.ranking_score), str(m.video_id)))
            final_results = boosted_results
            cand_moments = list(boosted_results)
    return final_results, cand_moments, fast_rerank_info, lex_boosted_vids, t_fast_rerank_ms, rf_state


def run_lean_vpg_cascade(
    config: LeanCascadeConfig,
    deps: LeanCascadeDeps,
    *,
    query: str,
    top_k: int,
    ranking_mode: str,
    filters: dict[str, Any] | None,
    ablation_config: str,
    routing_plan: ModalityRoutingPlan | None,
    modality_intent: str,
    sub_clauses: Sequence[str],
    sub_clause_ids: Sequence[str],
    sub_clause_rels: Sequence[str],
    temporal_edges: Sequence[Mapping[str, Any]] = (),
    event_chain_source: str = "rule_event_chain",
    fallback_reason_out: list[str] | None = None,
    primary_q_864_mat: np.ndarray | None,
    t_start: float,
    t_parse_end: float,
    t_encode_end: float,
    stage_callback: Callable[[str, dict[str, Any]], None] | None = None,
    diversity_lambda: float | None = None,
    lazy_864_fn: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
    ground_full_top_k: bool | None = None,
) -> LeanCascadeOutput | None:
    """Lean 3-stage cascade: 3-BB shortlist -> Adaptive 48f/128f VPG -> Fast/VLM rerank."""
    def _abort(reason: str) -> None:
        if fallback_reason_out is not None:
            fallback_reason_out.append(reason)
        return None

    if len(sub_clauses) < 1 or not config.enable_grounder_v2 or config.multibackbone_features_dir is None:
        return _abort("lean_cascade_preconditions_unmet")
    mb48 = deps.ensure_mb_store_fn()
    if mb48 is None:
        return _abort("missing_mb_store")
    t_cl_enc_start = time.perf_counter()
    cl_embs_mb, active_bbs, online_used = deps.resolve_or_encode_mb_clauses_fn(mb48, sub_clauses)
    t_clause_encode_ms = (time.perf_counter() - t_cl_enc_start) * 1000.0
    if cl_embs_mb is None or not active_bbs:
        return _abort("clause_encoding_unavailable")

    t_s1_start = time.perf_counter()
    shortlist_3bb, cand_vids, base_3bb_map, lex_map, lex_counts = _shortlist_and_augment_lean_candidates(
        config,
        deps,
        query=query,
        top_k=top_k,
        filters=filters,
        routing_plan=routing_plan,
        mb48=mb48,
        cl_embs_mb=cl_embs_mb,
        active_bbs=active_bbs,
        primary_q_864_mat=primary_q_864_mat,
        lazy_864_fn=lazy_864_fn,
    )
    if not cand_vids:
        return _abort("empty_shortlist")
    t_s1_end = time.perf_counter()

    (
        vpg_chains,
        vpg_signals,
        vpg_extras,
        event_sigs_map,
        grounder_traces,
        grounder_backend_telemetry,
        mb128,
        use_dense128,
        c2f_applied,
        t_vpg_48f_ms,
        t_c2f_128f_ms,
        t_selective_reloc_ms,
        selective_reloc_stats,
    ) = _ground_lean_candidates(
        config,
        deps,
        cand_vids=cand_vids,
        base_3bb_map=base_3bb_map,
        sub_clauses=sub_clauses,
        sub_clause_ids=sub_clause_ids,
        sub_clause_rels=sub_clause_rels,
        cl_embs_mb=cl_embs_mb,
        active_bbs=active_bbs,
        mb48=mb48,
    )
    if not vpg_chains:
        return _abort("empty_vpg_chains")

    vals_3bb = [base_3bb_map.get(v, 0.0) for v in cand_vids]
    mu_3bb = float(np.mean(vals_3bb))
    sd_3bb = max(1e-5, float(np.std(vals_3bb)))
    vpg_vids = [v for v in cand_vids if v in vpg_signals]
    vm_arr = [vpg_signals[v][0] for v in vpg_vids]
    sa_arr = [vpg_signals[v][1] for v in vpg_vids]
    mu_vm = float(np.mean(vm_arr)) if vm_arr else 0.0
    sd_vm = max(1e-5, float(np.std(vm_arr))) if vm_arr else 1.0
    mu_sa = float(np.mean(sa_arr)) if sa_arr else 0.0
    sd_sa = max(1e-5, float(np.std(sa_arr))) if sa_arr else 1.0

    final_results: list[RankedMoment] = []
    cand_moments: list[RankedMoment] = []
    q_vec_768_1d = (
        primary_q_864_mat[0, :768]
        if (primary_q_864_mat is not None and primary_q_864_mat.shape[-1] >= 768)
        else None
    )
    eff_ground_full = config.vprg_ground_top_k if ground_full_top_k is None else bool(ground_full_top_k)
    grounding_fallbacks: list[dict[str, Any]] = []

    for cvid in cand_vids:
        z_3bb = (base_3bb_map.get(cvid, 0.0) - mu_3bb) / sd_3bb
        chain_obj = vpg_chains.get(cvid)
        if chain_obj is not None and cvid in vpg_signals:
            vm, sa = vpg_signals[cvid]
            z_vm = (vm - mu_vm) / sd_vm
            z_sa = (sa - mu_sa) / sd_sa
            rank_sc = (
                0.50
                + 0.15 * z_3bb
                + float(config.grounder_vpg_alpha) * 0.25 * z_vm
                + float(config.grounder_vpg_rerank_weight) * 0.25 * z_sa
            )
        else:
            rank_sc = 0.30 + 0.15 * z_3bb

        v_dur = float(deps.video_durations.get(cvid, 60.0))
        kf_list = deps.video_keyframes.get(cvid, [])
        mb_pts_v, mb_fscores_v = _mb_frame_scores_for_video(
            cvid,
            mb48=mb48,
            mb128=mb128,
            sub_clauses=sub_clauses,
            cl_embs_mb=cl_embs_mb,
            active_bbs=active_bbs,
            prefer_dense=(len(sub_clauses) == 1),
        )
        if chain_obj is not None:
            start_sec = max(0.0, min(v_dur, float(chain_obj.overall_start_sec)))
            end_sec = max(start_sec + 0.25, min(v_dur, float(chain_obj.overall_end_sec)))
            ev_spans_tuple = chain_obj.to_dict_list()
            if config.grounder_calibrate_overlength and len(sub_clauses) >= 3 and v_dur > 90.0 and ev_spans_tuple:
                pts_c, cl_mat = _mb_frame_scores_for_video(
                    cvid,
                    mb48=mb48,
                    mb128=mb128,
                    sub_clauses=sub_clauses,
                    cl_embs_mb=cl_embs_mb,
                    active_bbs=active_bbs,
                    prefer_dense=True,
                    return_clause_matrix=True,
                )
                if pts_c is not None and cl_mat is not None:
                    from videntra.localization.vpg_transformer import calibrate_overlength_spans_with_peak_support

                    raw_sp = np.asarray(
                        [[float(d["start_sec"]), float(d["end_sec"])] for d in ev_spans_tuple],
                        dtype=np.float64,
                    )
                    cal_sp, cal_meta = calibrate_overlength_spans_with_peak_support(
                        raw_sp,
                        cl_mat,
                        v_dur,
                        timestamps_sec=pts_c,
                        relations_to_prev=sub_clause_rels,
                    )
                    if cal_meta.get("applied"):
                        new_dicts = []
                        for idx_sp, d_sp in enumerate(ev_spans_tuple):
                            nd = dict(d_sp)
                            nd["start_sec"] = round(float(cal_sp[idx_sp, 0]), 2)
                            nd["end_sec"] = round(float(cal_sp[idx_sp, 1]), 2)
                            new_dicts.append(nd)
                        ev_spans_tuple = tuple(new_dicts)
                        start_sec = max(0.0, float(min(d["start_sec"] for d in ev_spans_tuple)))
                        end_sec = min(v_dur, max(start_sec + 0.25, float(max(d["end_sec"] for d in ev_spans_tuple))))
            if len(sub_clauses) == 1 and mb_pts_v is not None and mb_fscores_v is not None and len(mb_fscores_v) >= 4:
                from videntra.localization.refine import refine_single_event_vpg_span

                start_sec, end_sec = refine_single_event_vpg_span(
                    start_sec, end_sec, mb_pts_v, mb_fscores_v, v_dur
                )
                if ev_spans_tuple and isinstance(ev_spans_tuple[0], dict):
                    sp0 = dict(ev_spans_tuple[0])
                    sp0["start_sec"] = round(start_sec, 2)
                    sp0["end_sec"] = round(end_sec, 2)
                    ev_spans_tuple = (sp0,)
        else:
            if eff_ground_full:
                ev_spans_tuple = _build_pts_fallback_spans(
                    cvid,
                    v_dur,
                    kf_list,
                    "head_grounder_missing_pts_fallback",
                    mb48=mb48,
                    mb128=mb128,
                    sub_clauses=sub_clauses,
                    sub_clause_ids=sub_clause_ids,
                    sub_clause_rels=sub_clause_rels,
                    cl_embs_mb=cl_embs_mb,
                    active_bbs=active_bbs,
                    grounding_fallbacks=grounding_fallbacks,
                )
                start_sec = max(0.0, float(min(sp["start_sec"] for sp in ev_spans_tuple)))
                end_sec = min(v_dur, max(start_sec + 0.25, float(max(sp["end_sec"] for sp in ev_spans_tuple))))
            else:
                rep_fallback = float(kf_list[0]["pts_time"]) if kf_list else 0.5 * v_dur
                start_sec = max(0.0, rep_fallback - 4.0)
                end_sec = min(v_dur, rep_fallback + 4.0)
                ev_spans_tuple = ()

        if kf_list:
            best_idx, rep_t, _ = _select_best_scoring_keyframe(
                kf_list,
                start_sec,
                end_sec,
                mb_pts=mb_pts_v,
                mb_frame_scores=mb_fscores_v,
                kf_matrix=deps.video_kf_matrix.get(cvid),
                query_vec_768=q_vec_768_1d,
            )
            s_orig_idx, e_orig_idx, rep_orig_idx, ev_indices = _resolve_moment_frame_indices(
                kf_list, start_sec, end_sec, best_idx
            )
        else:
            rep_t = 0.5 * (start_sec + end_sec)
            s_orig_idx, e_orig_idx, rep_orig_idx, ev_indices = 0, 0, 0, ()

        mom = RankedMoment(
            moment_id=f"{cvid}_{round(start_sec, 1)}_{round(end_sec, 1)}",
            video_id=cvid,
            moment_start_seconds=round(start_sec, 2),
            moment_end_seconds=round(end_sec, 2),
            start_original_frame_index=s_orig_idx,
            end_original_frame_index=e_orig_idx,
            representative_original_frame_index=rep_orig_idx,
            representative_timestamp_seconds=round(rep_t, 2),
            ranking_score=round(float(rank_sc), 5),
            match_status="visual+lean_vpg",
            evidence_frame_indices=ev_indices,
            event_spans=ev_spans_tuple,
        )
        final_results.append(mom)
        cand_moments.append(mom)

    final_results.sort(key=lambda m: (-float(m.ranking_score), str(m.video_id)))
    cand_moments.sort(key=lambda m: (-float(m.ranking_score), str(m.video_id)))

    final_results, cand_moments, fast_rerank_info, lex_boosted_vids, t_fast_rerank_ms, rf_state = (
        _apply_lean_fast_rerank_and_lexical(
            config,
            deps,
            query=query,
            final_results=final_results,
            cand_moments=cand_moments,
            cand_vids=cand_vids,
            base_3bb_map=base_3bb_map,
            cl_embs_mb=cl_embs_mb,
            active_bbs=active_bbs,
            sub_clause_rels=sub_clause_rels,
            mb48=mb48,
            vpg_signals=vpg_signals,
            vpg_extras=vpg_extras,
            lex_map=lex_map,
            diversity_lambda=diversity_lambda,
        )
    )

    if int(top_k) > len(final_results):
        seen_top = {m.video_id for m in final_results}
        min_top_sc = min((float(m.ranking_score) for m in final_results), default=0.5)
        tail_candidates = [cvid for cvid, _ in shortlist_3bb if cvid not in seen_top][
            : max(0, int(top_k) - len(final_results))
        ]
        tail_vpg_chains: dict[str, EventChainLocalizationResult] = {}
        if eff_ground_full and tail_candidates:
            for chunk_s in range(0, len(tail_candidates), 32):
                chunk_vids = tail_candidates[chunk_s : chunk_s + 32]
                chunk_chains = deps.batch_localize_grounder_v2_fn(
                    chunk_vids,
                    sub_clause_ids,
                    sub_clauses,
                    sub_clause_rels,
                    vpg_signals_out=vpg_signals,
                    telemetry_list_out=grounder_backend_telemetry,
                    grounder_traces_out=grounder_traces,
                    rank_hints={cv: len(cand_vids) + chunk_s + i for i, cv in enumerate(chunk_vids)},
                    stage_tag="lean_stage2_tail_48f",
                    mb_store_override=mb48,
                    fallback_mb_store=None,
                    cl_embs_override=cl_embs_mb,
                    active_backbones=active_bbs,
                    extra_signals_out=vpg_extras,
                )
                tail_vpg_chains.update(chunk_chains)
                vpg_chains.update(chunk_chains)

        extra_offset = 0
        for cvid in tail_candidates:
            if len(final_results) >= int(top_k):
                break
            if cvid in seen_top:
                continue
            seen_top.add(cvid)
            extra_offset += 1
            v_dur = float(deps.video_durations.get(cvid, 60.0))
            kf_list = deps.video_keyframes.get(cvid, [])
            mb_pts_v, mb_fscores_v = _mb_frame_scores_for_video(
                cvid,
                mb48=mb48,
                mb128=mb128,
                sub_clauses=sub_clauses,
                cl_embs_mb=cl_embs_mb,
                active_bbs=active_bbs,
            )
            tail_chain = tail_vpg_chains.get(cvid)
            if eff_ground_full and tail_chain is not None and tail_chain.spans:
                start_sec = max(0.0, min(v_dur, float(tail_chain.overall_start_sec)))
                end_sec = max(start_sec + 0.25, min(v_dur, float(tail_chain.overall_end_sec)))
                ev_spans_tuple = tail_chain.to_dict_list()
                tail_status = "visual+lean_vpg+tail_grounded"
            elif eff_ground_full:
                ev_spans_tuple = _build_pts_fallback_spans(
                    cvid,
                    v_dur,
                    kf_list,
                    "tail_insufficient_frames_or_grounder_pts_fallback",
                    mb48=mb48,
                    mb128=mb128,
                    sub_clauses=sub_clauses,
                    sub_clause_ids=sub_clause_ids,
                    sub_clause_rels=sub_clause_rels,
                    cl_embs_mb=cl_embs_mb,
                    active_bbs=active_bbs,
                    grounding_fallbacks=grounding_fallbacks,
                )
                start_sec = max(0.0, float(min(sp["start_sec"] for sp in ev_spans_tuple)))
                end_sec = min(v_dur, max(start_sec + 0.25, float(max(sp["end_sec"] for sp in ev_spans_tuple))))
                tail_status = "visual+tail_pts_fallback"
            else:
                ev_spans_tuple = ()
                tail_status = "visual+shortlist_top_kf"

            if kf_list:
                best_idx, rep_t, _ = _select_best_scoring_keyframe(
                    kf_list,
                    start_sec if eff_ground_full else 0.0,
                    end_sec if eff_ground_full else v_dur,
                    mb_pts=mb_pts_v,
                    mb_frame_scores=mb_fscores_v,
                    kf_matrix=deps.video_kf_matrix.get(cvid),
                    query_vec_768=q_vec_768_1d,
                )
                if not eff_ground_full:
                    start_sec = max(0.0, rep_t - 4.0)
                    end_sec = min(v_dur, max(start_sec + 1.0, rep_t + 4.0))
                s_orig_idx, e_orig_idx, rep_orig_idx, ev_indices = _resolve_moment_frame_indices(
                    kf_list, start_sec, end_sec, best_idx
                )
            else:
                rep_t = 0.5 * (start_sec + end_sec) if eff_ground_full else 0.5 * v_dur
                if not eff_ground_full:
                    start_sec, end_sec = max(0.0, rep_t - 4.0), min(v_dur, rep_t + 4.0)
                s_orig_idx, e_orig_idx, rep_orig_idx, ev_indices = 0, 0, 0, ()

            ext_sc = round(min_top_sc - 0.01 - 0.001 * float(extra_offset), 5)
            mom_ext = RankedMoment(
                moment_id=f"{cvid}_{round(start_sec, 1)}_{round(end_sec, 1)}",
                video_id=cvid,
                moment_start_seconds=round(start_sec, 2),
                moment_end_seconds=round(end_sec, 2),
                start_original_frame_index=s_orig_idx,
                end_original_frame_index=e_orig_idx,
                representative_original_frame_index=rep_orig_idx,
                representative_timestamp_seconds=round(rep_t, 2),
                ranking_score=ext_sc,
                match_status=tail_status,
                evidence_frame_indices=ev_indices,
                event_spans=ev_spans_tuple,
            )
            final_results.append(mom_ext)
            cand_moments.append(mom_ext)
            rf_state["moments_by_vid"][cvid] = mom_ext
            rf_state["base_scores"][cvid] = float(ext_sc)
            if mb_fscores_v is not None:
                fd_e = mb48["frame_data"].get(f"full::{cvid}") or mb48["frame_data"].get(cvid) or {}
                if "sig400" in fd_e:
                    arr_e = np.asarray(fd_e["sig400"], dtype=np.float32)
                    nrm_e = np.linalg.norm(arr_e.mean(axis=0))
                    if nrm_e > 1e-8:
                        rf_state["video_embs"][cvid] = (arr_e.mean(axis=0) / nrm_e).astype(np.float32)

    t_s2_end = time.perf_counter()
    t_vpg_neural_ms = t_vpg_48f_ms + t_c2f_128f_ms

    captured_reloc_inputs: dict[str, dict[str, Any]] | None = None
    if config.capture_reloc_inputs or config.capture_vpg_signals:
        cap_map: dict[str, dict[str, Any]] = {}
        for m_cap in final_results[:5]:
            cvid = str(m_cap.video_id)
            chain_cap = vpg_chains.get(cvid)
            if chain_cap is None or not chain_cap.spans:
                continue
            fd_c = deps.select_matching_frame_data_fn(cvid, event_sigs_map, mb48, mb128)
            if fd_c is None or "pts_sec" not in fd_c:
                continue
            ts_c = np.asarray(fd_c["pts_sec"], dtype=np.float64)
            dur_c = float(deps.video_durations.get(cvid, fd_c.get("duration", ts_c[-1] if ts_c.size else 60.0)))
            ev_sig_c = event_sigs_map.get(cvid) or {}
            cap_entry = deps.build_reloc_payload_fn(
                fd=fd_c,
                chain=chain_cap,
                ev_sig=ev_sig_c,
                cl_embs_mb=cl_embs_mb,
                active_bbs=active_bbs,
                sub_clause_rels=sub_clause_rels,
                duration_sec=dur_c,
            )
            if cap_entry is not None:
                cap_map[cvid] = cap_entry
        captured_reloc_inputs = cap_map

    if stage_callback is not None:
        pool_interim = list(final_results[:20])
        t_parse_p = (t_parse_end - t_start) * 1000.0
        t_encode_p = (t_encode_end - t_parse_end) * 1000.0
        t_s1_p = (t_s1_end - t_s1_start) * 1000.0
        t_s2_p = (t_s2_end - t_s1_end) * 1000.0
        t_s2_overhead_p = max(0.0, t_s2_p - t_vpg_neural_ms)
        interim_timings = {
            "t_parse_ms": t_parse_p,
            "t_encode_ms": t_encode_p,
            "t_clause_encode_ms": t_clause_encode_ms,
            "t_faiss_ms": t_s1_p,
            "t_fts5_ms": 0.0,
            "t_fusion_ms": 0.0,
            "t_boundary_ms": t_s2_overhead_p,
            "t_vpg_ms": t_vpg_neural_ms,
            "t_vpg_48f_ms": t_vpg_48f_ms,
            "t_c2f_128f_ms": t_c2f_128f_ms,
            "t_selective_reloc_ms": t_selective_reloc_ms,
            "t_vlm_ms": 0.0,
            "t_non_neural_ms": t_s1_p + t_s2_overhead_p,
            "t_total_ms": (t_s2_end - t_start) * 1000.0,
        }
        interim_diag = {
            "original_query": config.original_query or query,
            "stage2_retrieval_path": (
                "lean_vpg_cascade_dense128" if (use_dense128 and mb128 is not None) else "lean_vpg_cascade_48f"
            ),
            "lean_vpg_cascade_used": True,
            "coarse_to_fine_applied": bool(c2f_applied),
            "adaptive_density_mode": (
                "dense128"
                if (use_dense128 and mb128 is not None)
                else ("c2f_48f_to_128f" if c2f_applied else "48f")
            ),
            "vlm_pending": bool(config.vlm_rerank_enabled),
            "evidence_pool_scores": [round(float(m.ranking_score), 5) for m in pool_interim],
            "evidence_pool_raw_visual_scores": [
                round(float(base_3bb_map.get(m.video_id, getattr(m, "visual_score", 0.0) or 0.0)), 5)
                for m in pool_interim
            ],
            "evidence_pool_video_ids": [str(m.video_id) for m in pool_interim],
            "top_raw_visual_scores": {
                str(m.video_id): round(float(base_3bb_map.get(m.video_id, getattr(m, "visual_score", 0.0) or 0.0)), 5)
                for m in pool_interim
            },
        }
        qg_p = getattr(routing_plan, "query_graph", None) if routing_plan is not None else None
        p_status_p = str(getattr(getattr(qg_p, "parser", None), "status", None) or "validated")
        try:
            stage_callback(
                "stage1_vpg",
                {
                    "moments": list(final_results[:top_k]),
                    "timings": interim_timings,
                    "diagnostics": interim_diag,
                    "query_graph": qg_p.to_dict() if qg_p is not None else None,
                    "parser_status": p_status_p,
                },
            )
        except Exception:
            pass

    final_results, cand_moments, vlm_rerank_stats = deps.apply_vlm_reranker_fn(
        query,
        final_results,
        cand_moments,
        vpg_chains,
        ablation_config,
    )
    t_end = time.perf_counter()

    t_parse_ms = (t_parse_end - t_start) * 1000.0
    t_encode_ms = (t_encode_end - t_parse_end) * 1000.0
    t_s1_ms = (t_s1_end - t_s1_start) * 1000.0
    t_s2_vpg_ms = (t_s2_end - t_s1_end) * 1000.0
    t_s2_non_neural_ms = max(0.0, t_s2_vpg_ms - t_vpg_neural_ms)
    t_vlm_ms = (t_end - t_s2_end) * 1000.0
    t_total_ms = (t_end - t_start) * 1000.0

    timings = {
        "t_parse_ms": t_parse_ms,
        "t_encode_ms": t_encode_ms,
        "t_clause_encode_ms": t_clause_encode_ms,
        "t_faiss_ms": t_s1_ms,
        "t_fts5_ms": 0.0,
        "t_fusion_ms": 0.0,
        "t_boundary_ms": t_s2_non_neural_ms,
        "t_vpg_ms": t_vpg_neural_ms,
        "t_vpg_48f_ms": t_vpg_48f_ms,
        "t_c2f_128f_ms": t_c2f_128f_ms,
        "t_selective_reloc_ms": t_selective_reloc_ms,
        "t_fast_rerank_ms": t_fast_rerank_ms,
        "t_vlm_ms": t_vlm_ms,
        "t_non_neural_ms": t_s1_ms + t_s2_non_neural_ms,
        "t_total_ms": t_total_ms,
    }
    pool_moments = list(final_results[:20])
    ranked_vids_out = [m.video_id for m in final_results[:top_k]]
    qg_obj = getattr(routing_plan, "query_graph", None) if routing_plan is not None else None
    parser_status = str(getattr(getattr(qg_obj, "parser", None), "status", None) or "unknown")

    def _has_valid_spans(mom_chk: RankedMoment) -> bool:
        if not mom_chk.event_spans or len(mom_chk.event_spans) != len(sub_clauses):
            return False
        for sp in mom_chk.event_spans:
            try:
                s_v = float(sp.get("start_sec"))
                e_v = float(sp.get("end_sec"))
            except (TypeError, ValueError):
                return False
            if not (math.isfinite(s_v) and math.isfinite(e_v) and e_v > s_v >= 0.0):
                return False
        return True

    returned_moments = final_results[:top_k]
    valid_flags = [_has_valid_spans(m) for m in returned_moments]
    k_targets = sorted({10, 20, 100, int(top_k)})
    valid_by_k = {str(kv): int(sum(valid_flags[:kv])) for kv in k_targets}
    vprg_protocol_diag = {
        "ground_full_top_k": bool(eff_ground_full),
        "requested_top_k": int(top_k),
        "shortlist_count": len(shortlist_3bb),
        "returned_count": len(returned_moments),
        "valid_span_counts_by_k": valid_by_k,
        "candidate_coverage": round(float(sum(valid_flags)) / float(max(1, len(returned_moments))), 4),
        "grounding_fallbacks": grounding_fallbacks,
        "fallback_count": len(grounding_fallbacks),
    }

    diagnostics = {
        "original_query": config.original_query or query,
        "selective_reloc": dict(selective_reloc_stats or {}),
        "vprg_protocol": vprg_protocol_diag,
        "lexical_status": (
            "lean_ocr_asr_fused"
            if lex_boosted_vids
            else (
                "lean_ocr_asr_checked"
                if (lex_counts["ocr_hits"] or lex_counts["asr_hits"] or lex_counts["e5_hits"])
                else "lean_no_lexical_hits"
            )
        ),
        "lexical_lean": {**lex_counts, "boosted_vids": lex_boosted_vids[:10]},
        "modality_intent": modality_intent,
        "p85_coverage_mode": config.p85_coverage_mode,
        "stage2_retrieval_path": (
            "lean_vpg_cascade_dense128" if (use_dense128 and mb128 is not None) else "lean_vpg_cascade_48f"
        ),
        "lean_vpg_cascade_used": True,
        "online_text_encoded": bool(online_used),
        "embedding_source": "online" if online_used else ("store" if active_bbs else "none"),
        "active_mb_backbones": list(active_bbs),
        "event_clauses": list(sub_clauses),
        "event_clause_ids": list(sub_clause_ids),
        "event_relations_to_prev": list(sub_clause_rels),
        "temporal_edges": [dict(e) for e in temporal_edges],
        "event_chain_source": event_chain_source,
        "parser_status": parser_status,
        "fallback_reason": None,
        "coarse_to_fine_applied": bool(c2f_applied),
        "adaptive_density_mode": (
            "dense128"
            if (use_dense128 and mb128 is not None)
            else ("c2f_48f_to_128f" if c2f_applied else "48f")
        ),
        "visual_candidate_ids": cand_vids,
        "evidence_pool_scores": [round(float(m.ranking_score), 5) for m in pool_moments],
        "evidence_pool_raw_visual_scores": [
            round(float(base_3bb_map.get(m.video_id, getattr(m, "visual_score", 0.0) or 0.0)), 5)
            for m in pool_moments
        ],
        "evidence_pool_video_ids": [str(m.video_id) for m in pool_moments],
        "top_raw_visual_scores": {
            str(m.video_id): round(float(base_3bb_map.get(m.video_id, getattr(m, "visual_score", 0.0) or 0.0)), 5)
            for m in pool_moments
        },
        "union_candidate_ids": cand_vids,
        "union_dedup_vids": cand_vids,
        "pre_rerank_video_ids": cand_vids,
        "shortlist_before_rerank_vids": cand_vids,
        "ranked_video_ids": ranked_vids_out,
        "all_candidate_moments": cand_moments,
        "grounder_traces": grounder_traces,
        "grounder_backend_telemetry": grounder_backend_telemetry,
        "vlm_rerank_enabled": bool(config.vlm_rerank_enabled),
        "vlm_rerank_stats": vlm_rerank_stats,
        "fast_reranker": fast_rerank_info,
        "query_plan_mode": routing_plan.routing_mode if routing_plan is not None else None,
        "query_plan_cache_hit": routing_plan.cache_hit if routing_plan is not None else None,
        "llm_enabled": bool(getattr(getattr(deps.query_decomposer, "llm_backend", None), "enabled", False)),
        "degraded": deps.build_degraded_diagnostics_fn(ablation_config),
        "translation": dict(config.last_translation_info) if config.last_translation_info else None,
        "feature_flags": {
            "lean_vpg_cascade": True,
            "grounder_vpg_alpha": config.grounder_vpg_alpha,
            "grounder_vpg_rerank_weight": config.grounder_vpg_rerank_weight,
        },
    }
    return LeanCascadeOutput(
        moments=final_results[:top_k],
        timings=timings,
        diagnostics=diagnostics,
        rf_state=rf_state,
        captured_reloc_inputs=captured_reloc_inputs,
        selective_reloc_stats=selective_reloc_stats,
    )
