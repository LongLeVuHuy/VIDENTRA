"""Stage 4 multimodal temporal clustering and Stage 5 gated lexical-visual fusion."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

import numpy as np

from videntra.indexing.text_store import split_compound_tokens
from videntra.query.schemas import ModalityRoutingPlan
from videntra.retrieval.result_assembly import compute_order_invariant_rrf
from videntra.retrieval.videoprism_branch import VideoPrismRetrievalResult

_WORD_TOK_RE = re.compile(r"\b[a-z0-9à-ỹ]+\b")
_PURE_VIS_SET = {"visual"}


@dataclass(slots=True)
class CandidateClusteringOutput:
    """Output of Stage 4 multimodal temporal clustering."""

    clusters: list[dict[str, Any]]
    clusters_by_video: dict[str, list[dict[str, Any]]]
    vis_ordered_vids: list[str]
    lex_ordered_vids: list[str]
    per_video_ocr_rank: dict[str, int]
    per_video_asr_rank: dict[str, int]
    per_video_caption_rank: dict[str, int]


@dataclass(slots=True)
class FusionStageOutput:
    """Output of Stage 5 gated lexical-visual fusion."""

    by_video_raw: dict[str, list[tuple[float, float, float, float, str]]]
    vid_ltr_eligible: set[str]
    per_video_exact_span: dict[str, bool]
    per_video_evidence_status: dict[str, str]


def cluster_multimodal_candidates(
    *,
    videoprism_union_k: int,
    video_keyframes: dict[str, Any] | Any,
    lookup_true_visual_sim_fn: Any,
    visual_candidates: list[dict[str, Any]],
    ocr_candidates: list[dict[str, Any]],
    asr_candidates: list[dict[str, Any]],
    caption_only_candidates: list[dict[str, Any]],
    caption_ordered_vids: Sequence[str],
    vp_retrieval_res: VideoPrismRetrievalResult | None,
    vp_rank_map: dict[str, int],
    primary_q_864: np.ndarray,
    primary_q_768: np.ndarray,
    video_curve_cache: dict[str, tuple[list[float], np.ndarray]],
    k_rrf: int = 60,
) -> CandidateClusteringOutput:
    """Stage 4: align visual, caption, VideoPrism, OCR, and ASR candidates into temporal clusters."""
    visual_candidates.sort(key=lambda x: (-float(x["score"]), str(x["video_id"])))
    ocr_candidates.sort(key=lambda x: (-float(x["score"]), str(x["video_id"])))
    asr_candidates.sort(key=lambda x: (-float(x["score"]), str(x["video_id"])))

    vis_ordered_vids = list(dict.fromkeys(c["video_id"] for c in visual_candidates))
    lex_combined = sorted(ocr_candidates + asr_candidates, key=lambda x: x["score"], reverse=True)
    lex_ordered_vids = list(dict.fromkeys(c["video_id"] for c in lex_combined))

    per_video_ocr_rank: dict[str, int] = {}
    for r_idx, c in enumerate(ocr_candidates, 1):
        per_video_ocr_rank.setdefault(str(c["video_id"]), r_idx)
    per_video_asr_rank: dict[str, int] = {}
    for r_idx, c in enumerate(asr_candidates, 1):
        per_video_asr_rank.setdefault(str(c["video_id"]), r_idx)
    per_video_caption_rank: dict[str, int] = {
        vid: r_idx for r_idx, vid in enumerate(caption_ordered_vids, 1)
    }

    clusters: list[dict[str, Any]] = []
    clusters_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rank, c in enumerate(visual_candidates, 1):
        rrf_val = 1.0 / (k_rrf + rank)
        rrf_vis_cap = float(c.get("rrf_vis_caption", 0.0))
        vid_c = str(c["video_id"])
        vp_r = vp_rank_map.get(vid_c)
        rrf_vp = (1.0 / (k_rrf + vp_r)) if vp_r is not None else 0.0
        prov = set(c.get("branch_provenance") or {c.get("branch", "visual")})
        if vp_r is not None and vp_r <= videoprism_union_k:
            prov.add("videoprism")
        cl_obj = {
            "video_id": vid_c,
            "rep_timestamp": c["timestamp_sec"],
            "visual_sim": c["score"],
            "faiss_id": c.get("faiss_id"),
            "obj_boost": float(c.get("obj_boost", 0.0)),
            "rrf_vis": rrf_val,
            "rrf_vp": rrf_vp,
            "vp_score": float(vp_retrieval_res.combined_scores.get(vid_c, 0.0)) if vp_retrieval_res else 0.0,
            "rrf_caption": rrf_vis_cap,
            "rrf_vis_caption": rrf_vis_cap,
            "ocr_rrfs": [],
            "asr_rrfs": [],
            "lex_qualities": [],
            "matched_idfs": [],
            "branches": prov,
            "matched_texts": [],
        }
        clusters.append(cl_obj)
        clusters_by_video[vid_c].append(cl_obj)

    caption_only_candidates.sort(
        key=lambda x: (-float(x.get("rrf_vis_caption", 0.0)), -float(x["score"]), str(x["video_id"]))
    )
    for c in caption_only_candidates:
        rrf_vis_cap = float(c.get("rrf_vis_caption", 0.0))
        vid_c = str(c["video_id"])
        vp_r = vp_rank_map.get(vid_c)
        rrf_vp = (1.0 / (k_rrf + vp_r)) if vp_r is not None else 0.0
        prov = set(c.get("branch_provenance") or {"caption"})
        prov.discard("visual")
        if not prov:
            prov = {"caption"}
        cl_obj = {
            "video_id": vid_c,
            "rep_timestamp": c["timestamp_sec"],
            "visual_sim": c["score"],
            "faiss_id": c.get("faiss_id"),
            "obj_boost": float(c.get("obj_boost", 0.0)),
            "rrf_vis": 0.0,
            "rrf_vp": rrf_vp,
            "vp_score": float(vp_retrieval_res.combined_scores.get(vid_c, 0.0)) if vp_retrieval_res else 0.0,
            "rrf_caption": rrf_vis_cap,
            "rrf_vis_caption": rrf_vis_cap,
            "ocr_rrfs": [],
            "asr_rrfs": [],
            "lex_qualities": [],
            "matched_idfs": [],
            "branches": prov,
            "matched_texts": [],
        }
        clusters.append(cl_obj)
        clusters_by_video[vid_c].append(cl_obj)

    if vp_retrieval_res is not None and vp_retrieval_res.status == "ok" and videoprism_union_k > 0:
        for vp_rank, (vp_vid, vp_sc) in enumerate(vp_retrieval_res.ranked_videos[: videoprism_union_k], 1):
            if vp_vid in clusters_by_video:
                continue
            best_win = vp_retrieval_res.best_subclip_windows.get(vp_vid)
            if best_win is not None:
                rep_t_vp = 0.5 * (float(best_win[0]) + float(best_win[1]))
                v_sim_vp = lookup_true_visual_sim_fn(
                    vp_vid,
                    rep_t_vp,
                    start_sec=float(best_win[0]),
                    end_sec=float(best_win[1]),
                    primary_q_864=primary_q_864,
                    primary_q_768=primary_q_768,
                    curve_cache=video_curve_cache,
                )
                vp_pts, vp_sims = video_curve_cache.get(vp_vid, ([], np.zeros(0, dtype=np.float32)))
                if len(vp_sims) > 0:
                    pk_i = int(np.argmax(vp_sims))
                    if float(vp_sims[pk_i]) > v_sim_vp:
                        v_sim_vp = float(vp_sims[pk_i])
                        rep_t_vp = float(vp_pts[pk_i])
            else:
                kf_list_vp = video_keyframes.get(vp_vid, [])
                rep_t_vp = float(kf_list_vp[len(kf_list_vp) // 2]["pts_time"]) if kf_list_vp else 0.0
                v_sim_vp = lookup_true_visual_sim_fn(
                    vp_vid,
                    rep_t_vp,
                    primary_q_864=primary_q_864,
                    primary_q_768=primary_q_768,
                    curve_cache=video_curve_cache,
                )
            cl_obj = {
                "video_id": vp_vid,
                "rep_timestamp": rep_t_vp,
                "visual_sim": float(v_sim_vp),
                "faiss_id": None,
                "obj_boost": 0.0,
                "rrf_vis": 0.0,
                "rrf_vp": 1.0 / (k_rrf + vp_rank),
                "vp_score": float(vp_sc),
                "rrf_caption": 0.0,
                "rrf_vis_caption": 0.0,
                "ocr_rrfs": [],
                "asr_rrfs": [],
                "lex_qualities": [],
                "matched_idfs": [],
                "branches": {"videoprism"},
                "matched_texts": [],
            }
            clusters.append(cl_obj)
            clusters_by_video[vp_vid].append(cl_obj)

    for rank, c in enumerate(ocr_candidates, 1):
        lex_q = float(c.get("lex_quality", 1.0))
        idf_m = float(c.get("matched_idf_mean", 1.0))
        rrf_val = (1.0 / (k_rrf + rank)) * (0.65 + 0.35 * min(1.2, lex_q))
        vid_c = str(c["video_id"])
        best_cl = None
        best_diff = float("inf")
        for cl in clusters_by_video.get(vid_c, ()):
            diff = abs(cl["rep_timestamp"] - c["timestamp_sec"])
            if diff <= 3.0 and diff < best_diff:
                best_diff = diff
                best_cl = cl
        if best_cl is not None:
            best_cl["ocr_rrfs"].append(rrf_val)
            best_cl.setdefault("lex_qualities", []).append(lex_q)
            best_cl.setdefault("matched_idfs", []).append(idf_m)
            best_cl["branches"].add("ocr")
            best_cl["fts_score"] = max(best_cl.get("fts_score", 0.0), c.get("score", 0.0))
            if c.get("matched_text"):
                best_cl["matched_texts"].append(c["matched_text"])
        else:
            v_sim = lookup_true_visual_sim_fn(
                vid_c,
                c["timestamp_sec"],
                primary_q_864=primary_q_864,
                primary_q_768=primary_q_768,
                curve_cache=video_curve_cache,
            )
            vp_r = vp_rank_map.get(vid_c)
            cl_obj = {
                "video_id": vid_c,
                "rep_timestamp": c["timestamp_sec"],
                "visual_sim": v_sim,
                "rrf_vis": 0.0,
                "rrf_vp": (1.0 / (k_rrf + vp_r)) if vp_r is not None else 0.0,
                "vp_score": float(vp_retrieval_res.combined_scores.get(vid_c, 0.0)) if vp_retrieval_res else 0.0,
                "rrf_caption": 0.0,
                "rrf_vis_caption": 0.0,
                "ocr_rrfs": [rrf_val],
                "asr_rrfs": [],
                "lex_qualities": [lex_q],
                "matched_idfs": [idf_m],
                "branches": {"ocr"},
                "fts_score": c.get("score", 0.0),
                "matched_texts": [c["matched_text"]] if c.get("matched_text") else [],
            }
            clusters.append(cl_obj)
            clusters_by_video[vid_c].append(cl_obj)

    for rank, c in enumerate(asr_candidates, 1):
        lex_q = float(c.get("lex_quality", 1.0))
        idf_m = float(c.get("matched_idf_mean", 1.0))
        rrf_val = (1.0 / (k_rrf + rank)) * (0.65 + 0.35 * min(1.2, lex_q))
        vid_c = str(c["video_id"])
        st = c.get("start_sec", c["timestamp_sec"] - 1.0)
        et = c.get("end_sec", c["timestamp_sec"] + 1.0)
        merged = False
        for cl in clusters_by_video.get(vid_c, ()):
            tol = 8.0 if ("ocr" in cl["branches"] and "visual" not in cl["branches"]) else 4.5
            if (st - tol) <= cl["rep_timestamp"] <= (et + tol):
                cl["asr_rrfs"].append(rrf_val)
                cl.setdefault("lex_qualities", []).append(lex_q)
                cl.setdefault("matched_idfs", []).append(idf_m)
                cl["branches"].add("asr")
                cl["fts_score"] = max(cl.get("fts_score", 0.0), c.get("score", 0.0))
                if c.get("matched_text"):
                    cl["matched_texts"].append(c["matched_text"])
                merged = True
        if not merged:
            v_sim = lookup_true_visual_sim_fn(
                vid_c,
                c["timestamp_sec"],
                start_sec=st,
                end_sec=et,
                primary_q_864=primary_q_864,
                primary_q_768=primary_q_768,
                curve_cache=video_curve_cache,
            )
            vp_r = vp_rank_map.get(vid_c)
            cl_obj = {
                "video_id": vid_c,
                "rep_timestamp": c["timestamp_sec"],
                "visual_sim": v_sim,
                "rrf_vis": 0.0,
                "rrf_vp": (1.0 / (k_rrf + vp_r)) if vp_r is not None else 0.0,
                "vp_score": float(vp_retrieval_res.combined_scores.get(vid_c, 0.0)) if vp_retrieval_res else 0.0,
                "rrf_caption": 0.0,
                "rrf_vis_caption": 0.0,
                "ocr_rrfs": [],
                "asr_rrfs": [rrf_val],
                "lex_qualities": [lex_q],
                "matched_idfs": [idf_m],
                "branches": {"asr"},
                "fts_score": c.get("score", 0.0),
                "matched_texts": [c["matched_text"]] if c.get("matched_text") else [],
            }
            clusters.append(cl_obj)
            clusters_by_video[vid_c].append(cl_obj)

    for cl in clusters:
        cl["rrf_ocr"] = compute_order_invariant_rrf(cl["ocr_rrfs"]) if cl["ocr_rrfs"] else 0.0
        cl["rrf_asr"] = compute_order_invariant_rrf(cl["asr_rrfs"]) if cl["asr_rrfs"] else 0.0

    return CandidateClusteringOutput(
        clusters=clusters,
        clusters_by_video=clusters_by_video,
        vis_ordered_vids=vis_ordered_vids,
        lex_ordered_vids=lex_ordered_vids,
        per_video_ocr_rank=per_video_ocr_rank,
        per_video_asr_rank=per_video_asr_rank,
        per_video_caption_rank=per_video_caption_rank,
    )


def fuse_lexical_visual_clusters(
    clusters: list[dict[str, Any]],
    *,
    high_spec_tokens: set[str],
    low_spec_tokens: set[str],
    proper_nouns_lower: set[str],
    quoted_phrases: Sequence[str],
    modality_intent: str,
    routing_plan: ModalityRoutingPlan | None,
    disable_pure_visual_lexical_bonus: bool,
) -> FusionStageOutput:
    """Stage 5: apply gated lexical-visual fusion (Case A/B/C and pure-ASR/OCR suppression)."""
    s_vis_max = max((cl["visual_sim"] for cl in clusters), default=0.0)
    s_vis_floor = s_vis_max - 0.065
    by_video_raw: dict[str, list[tuple[float, float, float, float, str]]] = defaultdict(list)
    vid_ltr_eligible: set[str] = set()
    per_video_exact_span: dict[str, bool] = defaultdict(bool)
    per_video_evidence_status: dict[str, str] = {}
    k_high_len = len(high_spec_tokens)
    precleaned_qps = (
        [split_compound_tokens(qp).strip().lower() for qp in quoted_phrases if split_compound_tokens(qp).strip()]
        if quoted_phrases
        else []
    )

    for cl in clusters:
        v_sim = cl["visual_sim"]
        rrf_ocr = cl["rrf_ocr"]
        rrf_asr = cl["rrf_asr"]
        if rrf_ocr == 0.0 and rrf_asr == 0.0 and cl["branches"] == _PURE_VIS_SET:
            cl["lex_reliability_score"] = 0.0
            cl["matched_idf_mean"] = 1.0
            cl["evidence_status"] = "visual_only"
            vid_cl = cl["video_id"]
            per_video_evidence_status[vid_cl] = "visual_only"
            cl["m_high"] = 0
            cl["k_high"] = max(1, k_high_len)
            cl["anchor_match"] = 0.0
            cl["num_consist"] = 1.0
            rrf_primary_fast = float(cl["rrf_vis"]) + 0.85 * float(cl.get("rrf_vp", 0.0))
            score_fast = v_sim + 2.5 * rrf_primary_fast
            vid_ltr_eligible.add(vid_cl)
            rep_t_fast = float(cl["rep_timestamp"])
            by_video_raw[vid_cl].append((
                float(score_fast),
                max(0.0, rep_t_fast - 1.0),
                rep_t_fast + 1.0,
                rep_t_fast,
                "visual",
            ))
            continue

        delta_vis = max(0.0, s_vis_max - v_sim)
        gamma_vis = float(math.exp(-max(0.0, delta_vis - 0.012) * 35.0))
        lex_qs = cl.get("lex_qualities") or []
        lex_idfs = cl.get("matched_idfs") or []
        cl_lex_q = max(lex_qs) if lex_qs else 0.0
        cl_idf_mean = (sum(lex_idfs) / len(lex_idfs)) if lex_idfs else 1.0
        cl["lex_reliability_score"] = float(cl_lex_q)
        cl["matched_idf_mean"] = float(cl_idf_mean)
        raw_base_lex = max(1.6 * rrf_ocr, 1.4 * rrf_asr) + 0.35 * min(1.6 * rrf_ocr, 1.4 * rrf_asr)
        lex_rel_scale = (0.75 + 0.25 * min(1.4, cl_lex_q)) if cl_lex_q > 0.0 else 1.0
        base_lex = raw_base_lex * lex_rel_scale
        is_visually_anchored = ("visual" in cl["branches"]) or (
            "videoprism" in cl["branches"] and v_sim >= s_vis_max - 0.04
        )
        has_unmatched_query_number = False

        if base_lex <= 0.0:
            lex_boost = 0.0
            has_quoted_match = False
            has_proper_noun_match = False
            single_common_only = False
            can_enter_case_a = False
            m_high = 0
            fts_sc = 0.0
        else:
            texts_combined = " ".join(cl.get("matched_texts", []))
            clean_cand_text = split_compound_tokens(texts_combined).lower()
            cand_words = set(_WORD_TOK_RE.findall(clean_cand_text))
            has_quoted_match = any(cqp in clean_cand_text for cqp in precleaned_qps)
            m_high = sum(1 for ht in high_spec_tokens if ht in cand_words or (len(ht) >= 4 and ht in clean_cand_text))
            m_low = sum(1 for lt in low_spec_tokens if lt in cand_words or (len(lt) >= 4 and lt in clean_cand_text))
            m_pn = sum(1 for pn in proper_nouns_lower if pn in cand_words or (len(pn) >= 4 and pn in clean_cand_text))
            fts_sc = float(cl.get("fts_score", 0.0))
            if len(proper_nouns_lower) >= 3 and m_pn == 1 and fts_sc < 15.0:
                has_proper_noun_match = False
            elif (
                len(proper_nouns_lower) == 1
                and m_pn == 1
                and m_high == 1
                and k_high_len >= 2
                and fts_sc < 15.0
                and len(cl["branches"]) == 1
            ):
                has_proper_noun_match = False
            else:
                has_proper_noun_match = m_pn >= 1

            single_common_only = (
                not has_quoted_match
                and not has_proper_noun_match
                and m_high == 1
                and m_low == 0
                and (
                    (k_high_len == 1 and next(iter(high_spec_tokens), "").endswith("ing"))
                    or (k_high_len == 2 and fts_sc < 19.0)
                    or (k_high_len >= 6 and fts_sc < 15.0)
                )
            )
            can_enter_case_a = False

            if is_visually_anchored:
                if has_quoted_match or (has_proper_noun_match and m_high >= 1) or m_high >= 2:
                    pn_multiplier = 1.30 if (has_proper_noun_match and m_high >= 1) else 1.0
                    rare_bm25_bonus = 2.00 if fts_sc >= 20.0 else (1.45 if fts_sc >= 12.0 else 1.0)
                    ocr_title_bonus = 1.15 if ("ocr" in cl["branches"] and m_high >= 2) else 1.0
                    multi_tok = (
                        ((1.0 + 0.45 * min(m_high - 1, 3)) if m_high > 1 else 1.0)
                        * pn_multiplier
                        * rare_bm25_bonus
                        * ocr_title_bonus
                    )
                    vis_factor = (
                        (0.75 + 0.25 * gamma_vis)
                        if (has_quoted_match or (has_proper_noun_match and (m_high >= 2 or fts_sc >= 10.0)))
                        else (0.35 + 0.65 * gamma_vis)
                    )
                    if v_sim < s_vis_floor and not has_quoted_match and fts_sc < 18.0:
                        vis_factor *= max(0.25, gamma_vis)
                    lex_boost = 5.5 * base_lex * vis_factor * multi_tok
                elif m_high == 1 and k_high_len >= 1:
                    if single_common_only:
                        lex_boost = 0.25 * gamma_vis * base_lex
                    else:
                        cov_ratio = 1.0 / math.sqrt(float(max(1, k_high_len)))
                        bm25_factor = 1.35 if fts_sc >= 15.0 else 1.0
                        gap_damp = (
                            gamma_vis
                            if (
                                not has_proper_noun_match
                                and k_high_len >= 2
                                and (s_vis_max - v_sim) > 0.020
                                and fts_sc < 18.0
                            )
                            else 1.0
                        )
                        lex_boost = 2.0 * cov_ratio * gamma_vis * gap_damp * base_lex * bm25_factor
                else:
                    lex_boost = 0.15 * gamma_vis * base_lex
            else:
                q_numbers = {t for t in high_spec_tokens if t.isdigit()}
                has_unmatched_query_number = bool(q_numbers and not (q_numbers & cand_words))
                can_enter_case_a = not has_unmatched_query_number and (
                    has_quoted_match
                    or (has_proper_noun_match and (m_high >= 2 or fts_sc >= 22.0 or len(cl["branches"]) >= 2))
                    or (
                        m_high >= 2
                        and gamma_vis >= 0.45
                        and (has_proper_noun_match or fts_sc >= 22.0 or m_high >= max(3, int(math.ceil(0.6 * k_high_len))))
                    )
                )
                if can_enter_case_a:
                    pn_multiplier = 1.30 if (has_proper_noun_match and m_high >= 1) else 1.0
                    rare_bm25_bonus = 2.00 if fts_sc >= 20.0 else (1.45 if fts_sc >= 12.0 else 1.0)
                    multi_tok = (
                        ((1.0 + 0.45 * min(m_high - 1, 3)) if m_high > 1 else 1.0)
                        * pn_multiplier
                        * rare_bm25_bonus
                    )
                    vis_factor = (0.55 + 0.45 * gamma_vis) if (has_quoted_match or has_proper_noun_match) else gamma_vis
                    if v_sim < s_vis_floor and not has_quoted_match and fts_sc < 18.0:
                        vis_factor *= max(0.25, gamma_vis)
                    lex_boost = 5.5 * base_lex * vis_factor * multi_tok
                elif m_high >= 1 and k_high_len >= 1:
                    cov_ratio = 1.0 / math.sqrt(float(max(1, k_high_len)))
                    lex_boost = 2.0 * cov_ratio * gamma_vis * base_lex * 0.45
                else:
                    lex_boost = 0.15 * gamma_vis * base_lex * 0.45

        pure_visual_suppression = bool(
            disable_pure_visual_lexical_bonus
            and modality_intent == "pure_visual"
            and not has_quoted_match
            and not has_proper_noun_match
        )
        if pure_visual_suppression:
            lex_boost = 0.0

        is_llm_compact = routing_plan is not None and routing_plan.routing_mode == "llm_compact"
        has_explicit_intent = (
            is_visually_anchored
            and is_llm_compact
            and (
                (routing_plan.has_explicit_ocr_intent and "ocr" in cl["branches"])
                or (routing_plan.has_explicit_asr_intent and "asr" in cl["branches"])
            )
        )
        purely_visual_intent = (
            is_llm_compact
            and not routing_plan.has_explicit_ocr_intent
            and not routing_plan.has_explicit_asr_intent
        )
        if base_lex > 0.0 and lex_boost > 0.0 and has_explicit_intent:
            lex_boost *= 1.15
        elif base_lex > 0.0 and lex_boost > 0.0 and purely_visual_intent and single_common_only:
            lex_boost *= 0.85

        if (
            base_lex > 0.0
            and lex_boost > 0.0
            and not has_quoted_match
            and not has_proper_noun_match
            and m_high <= 1
            and cl_idf_mean < 0.65
            and v_sim < (s_vis_max - 0.045)
        ):
            lex_boost *= 0.35

        if has_quoted_match:
            per_video_exact_span[cl["video_id"]] = True

        has_vis_b = "visual" in cl["branches"]
        has_cap_b = bool(cl["branches"] & {"caption", "caption_lexical", "caption_dense"})
        has_lex_b = bool(cl["branches"] & {"ocr", "asr"})
        if has_vis_b and has_lex_b and has_cap_b:
            ev_status = "visual+lexical+caption"
        elif has_vis_b and has_lex_b:
            ev_status = "visual+lexical"
        elif has_vis_b and has_cap_b:
            ev_status = "visual+caption"
        elif has_vis_b:
            ev_status = "visual_only"
        elif has_lex_b and has_cap_b:
            ev_status = "lexical+caption"
        elif has_cap_b:
            ev_status = "caption_only"
        elif has_lex_b:
            ev_status = "lexical_only"
        else:
            ev_status = "unknown"
        cl["evidence_status"] = ev_status
        if cl["video_id"] not in per_video_evidence_status or has_vis_b:
            per_video_evidence_status[cl["video_id"]] = ev_status

        cl["m_high"] = m_high
        cl["k_high"] = max(1, k_high_len)
        cl["anchor_match"] = 1.0 if (has_quoted_match or has_proper_noun_match) else 0.0
        cl["num_consist"] = -1.0 if (not is_visually_anchored and has_unmatched_query_number) else 1.0

        rrf_cap_term = 0.5 * gamma_vis * float(cl.get("rrf_caption", 0.0))
        rrf_vp_term = 0.85 * float(cl.get("rrf_vp", 0.0))
        rrf_vis_eff = float(cl["rrf_vis"]) + rrf_vp_term + rrf_cap_term
        if pure_visual_suppression:
            rrf_primary = rrf_vis_eff
        elif is_visually_anchored or has_quoted_match or ((has_proper_noun_match or fts_sc >= 22.0) and can_enter_case_a):
            if (
                is_visually_anchored
                and not has_quoted_match
                and not has_proper_noun_match
                and ((m_high <= 1 and k_high_len >= 5) or single_common_only)
            ):
                rrf_primary = rrf_vis_eff if single_common_only else max(
                    rrf_vis_eff, 0.35 * gamma_vis * max(cl["rrf_asr"], cl["rrf_ocr"])
                )
            else:
                rrf_primary = max(rrf_vis_eff, 0.70 * cl["rrf_asr"], 0.70 * cl["rrf_ocr"])
        else:
            rrf_primary = rrf_vis_eff if single_common_only else max(
                rrf_vis_eff, 0.35 * gamma_vis * max(cl["rrf_asr"], cl["rrf_ocr"])
            )

        synergy_branches = (cl["branches"] - {"ocr", "asr"}) if pure_visual_suppression else cl["branches"]
        synergy_bonus = (
            0.0055
            if (len(synergy_branches) >= 2 and not ((m_high <= 1 and k_high_len >= 5) or single_common_only))
            else 0.0
        )
        score = v_sim + 2.5 * rrf_primary + lex_boost + synergy_bonus
        branch_str = "+".join(sorted(cl["branches"])) if cl["branches"] else "visual"
        pure_asr_suppressed = bool(base_lex > 0.0 and not is_visually_anchored and not can_enter_case_a)
        if not pure_asr_suppressed:
            vid_ltr_eligible.add(cl["video_id"])

        rep_t_cl = float(cl["rep_timestamp"])
        by_video_raw[cl["video_id"]].append((
            float(score),
            max(0.0, rep_t_cl - 1.0),
            rep_t_cl + 1.0,
            rep_t_cl,
            branch_str,
        ))

    return FusionStageOutput(
        by_video_raw=by_video_raw,
        vid_ltr_eligible=vid_ltr_eligible,
        per_video_exact_span=per_video_exact_span,
        per_video_evidence_status=per_video_evidence_status,
    )
