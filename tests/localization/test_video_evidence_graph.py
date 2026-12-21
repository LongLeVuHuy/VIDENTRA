"""TDD tests for Sparse Candidate-Local VideoEvidenceGraph & 3-pillar fixed-proposal ablation."""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np
import pytest

from videntra.localization.video_evidence_graph import (
    ABLATION_MODES,
    EvidenceNode,
    PillarWeights,
    VideoEvidenceGraph,
    build_video_evidence_graph,
    compute_pillar_potentials,
    decode_with_evidence_graph,
    extract_state_transition_cues,
    fit_corpus_global_mean,
    fit_pillar_weights_oof,
)
from videntra.query.relation_graph import RelationEdge


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def test_vfr_pts_preservation_and_provenance_metadata() -> None:
    # Irregular VFR timestamps (NOT uniform idx / fps)
    vfr_ts = np.array([0.0, 0.35, 1.8, 2.1, 7.5, 12.0, 12.4, 20.0], dtype=np.float64)
    embs = np.eye(len(vfr_ts), dtype=np.float64)
    ev_nodes = [
        EvidenceNode(
            node_id="ocr_1",
            kind="ocr",
            text="EXIT",
            start_sec=1.8,
            end_sec=2.1,
            pts_source="pts_x_time_base",
            provenance="OCREvidenceGroups:vietocr",
            confidence=0.92,
            calibrated=False,
        ),
        EvidenceNode(
            node_id="obj_1",
            kind="object",
            text="bottle",
            start_sec=7.5,
            end_sec=7.5,
            pts_source="pts_x_time_base",
            provenance="FrameObjects:yolo",
            confidence=0.81,
            calibrated=False,
        ),
    ]
    gv = build_video_evidence_graph(
        video_id="vid_vfr",
        duration_sec=25.0,
        timestamps_sec=vfr_ts,
        frame_embeddings=embs,
        candidates_per_event=[[(1.5, 3.0), (7.0, 9.0)]],
        candidate_hit_probs=[np.array([0.6, 0.6])],
        event_uncertainties=np.array([0.2]),
        evidence_nodes=ev_nodes,
        shot_boundaries_sec=[1.8, 12.0],
        has_ocr_index=True,
        has_asr_index=False,
        has_object_index=True,
    )
    assert np.allclose(gv.timestamps_sec, vfr_ts)
    assert gv.pts_source == "pts_x_time_base"
    assert gv.evidence_nodes[0].provenance == "OCREvidenceGroups:vietocr"
    assert gv.evidence_nodes[0].start_sec == 1.8
    assert gv.has_asr_index is False
    assert gv.shot_boundaries_sec == (1.8, 12.0)


def test_unknown_missing_evidence_is_strictly_neutral_zero() -> None:
    ts = np.linspace(0.0, 40.0, 40)
    embs = np.ones((40, 8)) / math.sqrt(8.0)
    cands = [[(2.0, 10.0), (20.0, 28.0)], [(12.0, 18.0), (30.0, 38.0)]]
    gv_missing = build_video_evidence_graph(
        video_id="vid_miss",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=cands,
        candidate_hit_probs=[np.array([0.6, 0.6]), np.array([0.6, 0.6])],
        event_uncertainties=np.array([0.25, 0.25]),
        clause_texts=['woman reads sign "HELLO"', 'she says "GOODBYE"'],
        evidence_nodes=[],
        has_ocr_index=False,
        has_asr_index=False,
        has_object_index=False,
    )
    w = PillarWeights(w_temporal=0.0, w_entity=1.0, w_state=1.0, w_evidence=1.0)
    pots = compute_pillar_potentials(gv_missing, [], w, mode="sparse_gv_evidence")
    # Missing OCR/ASR index => strictly 0.0 (UNKNOWN != FALSE)
    for u in pots["unary_extra"]:
        assert np.allclose(u, 0.0)
    for mat in pots["pairwise"].values():
        assert np.allclose(mat, 0.0)


def test_actor_swap_discrimination_via_entity_consistency() -> None:
    # Event 0 anchored to Actor A; Event 1 has 2 candidates: cand0 = Actor A (right), cand1 = Actor B (actor swap!)
    d = 8
    actor_a = np.zeros(d); actor_a[0] = 1.0
    actor_b = np.zeros(d); actor_b[1] = 1.0
    bg = np.zeros(d); bg[2] = 0.5
    ts = np.linspace(0.0, 40.0, 40)
    embs = np.tile(bg, (40, 1))
    embs[2:10] = actor_a
    embs[15:23] = actor_a  # same actor
    embs[28:36] = actor_b  # swapped actor
    cands = [[(2.0, 9.0)], [(15.0, 22.0), (28.0, 35.0)]]
    edges = [
        RelationEdge(src=1, dst=0, family="coreference", rel="same_entity", explicit=True, confidence=1.0),
    ]
    gv = build_video_evidence_graph(
        video_id="vid_actor",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=cands,
        candidate_hit_probs=[np.array([0.7]), np.array([0.65, 0.65])],
        event_uncertainties=np.array([0.1, 0.1]),
        clause_texts=["A man opens the fridge.", "He drinks from the bottle."],
    )
    res = decode_with_evidence_graph(gv, edges, mode="entity_consistency", weights=PillarWeights(w_entity=1.0))
    assert res["chosen_indices"] == [0, 0]


def test_state_reversal_discrimination_and_zero_interior_double_counting() -> None:
    # State cue: "open" -> expect transition from CLOSED (-e0) before [s,e] to OPEN (+e0) after [s,e]
    d = 8
    closed = np.zeros(d); closed[0] = -1.0
    opened = np.zeros(d); opened[0] = 1.0
    interior_a = np.zeros(d); interior_a[3] = 1.0
    interior_b = np.zeros(d); interior_b[4] = 1.0
    ts = np.linspace(0.0, 40.0, 40)
    embs = np.zeros((40, d))
    # Cand 0: (5, 11) has CLOSED before (1..4) and OPEN after (12..15) => valid open transition
    embs[1:5] = closed
    embs[5:12] = interior_a
    embs[12:16] = opened
    # Cand 1: (22, 28) has OPEN before (18..21) and CLOSED after (29..32) => REVERSED transition!
    embs[18:22] = opened
    embs[22:29] = interior_a
    embs[29:33] = closed

    cands = [[(5.0, 11.0), (22.0, 28.0)]]
    cues = extract_state_transition_cues(["A man opens the door."])
    assert cues[0] == "open_state"

    gv_a = build_video_evidence_graph(
        video_id="vid_st",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=cands,
        candidate_hit_probs=[np.array([0.65, 0.65])],
        event_uncertainties=np.array([0.1]),
        clause_texts=["A man opens the door."],
        state_direction_vec=opened - closed,
    )
    # Perturb interior ONLY — Pre->Post state score MUST remain identically unchanged (zero unary double-counting!)
    embs_pert = embs.copy()
    embs_pert[5:12] = interior_b
    embs_pert[22:29] = interior_b
    gv_b = build_video_evidence_graph(
        video_id="vid_st",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs_pert,
        candidates_per_event=cands,
        candidate_hit_probs=[np.array([0.65, 0.65])],
        event_uncertainties=np.array([0.1]),
        clause_texts=["A man opens the door."],
        state_direction_vec=opened - closed,
    )
    w = PillarWeights(w_temporal=0.0, w_entity=0.0, w_state=1.0, w_evidence=0.0)
    pa = compute_pillar_potentials(gv_a, [], w, mode="object_state_transition")
    pb = compute_pillar_potentials(gv_b, [], w, mode="object_state_transition")
    assert np.allclose(pa["unary_extra"][0], pb["unary_extra"][0], atol=1e-12)
    assert pa["unary_extra"][0][0] > pa["unary_extra"][0][1]


def test_occlusion_and_reappearance_links_visible_events_only() -> None:
    d = 8
    actor_a = np.zeros(d); actor_a[0] = 1.0
    actor_b = np.zeros(d); actor_b[1] = 1.0
    bg = np.zeros(d); bg[2] = 0.4
    ts = np.linspace(0.0, 60.0, 60)
    embs = np.tile(bg, (60, 1))
    embs[2:10] = actor_a
    embs[20:28] = bg  # occluded middle event
    embs[38:46] = actor_a  # reappearance
    embs[50:58] = actor_b  # wrong actor distractor
    cands = [[(2.0, 9.0)], [(20.0, 27.0)], [(38.0, 45.0), (50.0, 57.0)]]
    edges = [
        RelationEdge(src=1, dst=0, family="coreference", rel="same_entity", explicit=True, confidence=1.0),
        RelationEdge(src=2, dst=0, family="coreference", rel="same_entity", explicit=True, confidence=1.0),
    ]
    gv = build_video_evidence_graph(
        video_id="vid_occ",
        duration_sec=60.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=cands,
        candidate_hit_probs=[np.array([0.8]), np.array([0.4]), np.array([0.65, 0.65])],
        event_uncertainties=np.array([0.1, 1.0, 0.1]),  # event 1 fully occluded!
        clause_texts=["A man enters.", "He is behind the wall.", "He sits down."],
    )
    w = PillarWeights(w_temporal=0.0, w_entity=1.0, w_state=0.0, w_evidence=0.0)
    pots = compute_pillar_potentials(gv, edges, w, mode="entity_consistency")
    # Edge (0, 1) involving occluded middle event MUST be 0.0
    assert np.allclose(pots["pairwise"][(0, 1)], 0.0)
    # Edge (0, 2) links visible events 0 and 2 and picks reappearance cand 0!
    assert pots["pairwise"][(0, 2)][0, 0] > pots["pairwise"][(0, 2)][0, 1]
    res = decode_with_evidence_graph(gv, edges, mode="entity_consistency", weights=w)
    assert res["chosen_indices"][2] == 0


def test_all_ablation_modes_run_fixed_proposals_under_10ms() -> None:
    rng = np.random.default_rng(7)
    k, c, m, d = 6, 10, 128, 32
    ts = np.linspace(0.0, 120.0, m)
    embs = rng.normal(size=(m, d))
    embs /= np.linalg.norm(embs, axis=-1, keepdims=True)
    cands = []
    probs = []
    for i in range(k):
        base = i * 18.0
        cands.append([(base + j * 1.0, min(120.0, base + j * 1.0 + 10.0)) for j in range(c)])
        probs.append(rng.uniform(0.2, 0.85, size=(c,)))
    edges = [
        RelationEdge(src=i, dst=i + 1, family="temporal_allen", rel="precedes_monotonic", explicit=False, confidence=0.5)
        for i in range(k - 1)
    ] + [
        RelationEdge(src=0, dst=k - 1, family="coreference", rel="same_entity", explicit=False, confidence=0.7),
    ]
    gv = build_video_evidence_graph(
        video_id="vid_perf",
        duration_sec=120.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=cands,
        candidate_hit_probs=probs,
        event_uncertainties=rng.uniform(0.1, 0.5, size=(k,)),
        clause_texts=[f"A man opens door {i}." for i in range(k)],
        evidence_nodes=[
            EvidenceNode(node_id="ocr_0", kind="ocr", text="door 0", start_sec=2.0, end_sec=5.0,
                         pts_source="pts_x_time_base", provenance="OCREvidenceGroups", confidence=0.9)
        ],
        has_ocr_index=True,
        has_asr_index=False,
        has_object_index=True,
    )
    for mode in ABLATION_MODES:
        t0 = perf_counter()
        res = decode_with_evidence_graph(gv, edges, mode=mode)
        ms = (perf_counter() - t0) * 1000.0
        assert len(res["chosen_indices"]) == k
        assert len(res["chosen_spans"]) == k
        assert ms < 10.0, f"mode={mode} exceeded 10ms budget: {ms:.2f}ms"


def test_oof_weight_fit_rejects_non_train_split() -> None:
    with pytest.raises(ValueError, match="Zero-leakage"):
        fit_pillar_weights_oof([], split_name="tune")
    with pytest.raises(ValueError, match="Zero-leakage"):
        fit_pillar_weights_oof([], split_name="valid_confirm")
    w_fit, info = fit_pillar_weights_oof([], split_name="train_clean")
    assert isinstance(w_fit, PillarWeights)
    assert info["split_name"] == "train_clean"


def test_sparse_gv_ubiquitous_object_zero_bias_and_rare_literal_contrast() -> None:
    # Ubiquitous "person" appears every second across the entire 40s video (100% coverage > 60%)
    # Rare "umbrella" appears ONLY at t=11..13s (7.5% coverage <= 60%)
    # Quoted OCR "SALE 50%" appears at t=22..24s
    ts = np.linspace(0.0, 40.0, 41)
    embs = np.ones((41, 8)) / math.sqrt(8.0)
    ev_nodes = [
        EvidenceNode(
            node_id=f"p_{t}", kind="object", text="person",
            start_sec=float(t), end_sec=float(t),
            pts_source="pts_x_time_base", provenance="FrameObjects:yolo", confidence=0.9,
        )
        for t in range(41)
    ] + [
        EvidenceNode(
            node_id=f"u_{t}", kind="object", text="umbrella",
            start_sec=float(t), end_sec=float(t),
            pts_source="pts_x_time_base", provenance="FrameObjects:yolo", confidence=0.9,
        )
        for t in (11, 12, 13)
    ] + [
        EvidenceNode(
            node_id="ocr_sale", kind="ocr", text="SALE 50%",
            start_sec=22.0, end_sec=24.0,
            pts_source="pts_x_time_base", provenance="OCREvidenceGroups:vietocr", confidence=0.9,
        ),
        EvidenceNode(
            node_id="ocr_noise", kind="ocr", text="walks into room",
            start_sec=30.0, end_sec=35.0,
            pts_source="pts_x_time_base", provenance="OCREvidenceGroups:vietocr", confidence=0.9,
        ),
    ]

    # Case 1: Ubiquitous "person" ONLY — short [2, 6] and long [0, 38] MUST both get exact 0.0 bonus!
    gv_ubiq = build_video_evidence_graph(
        video_id="v_ubiq",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=[[(2.0, 6.0), (0.0, 38.0)]],
        candidate_hit_probs=[np.array([0.5, 0.5])],
        event_uncertainties=np.array([0.2]),
        clause_texts=["A person walks across the room."],
        evidence_nodes=ev_nodes,
        shot_boundaries_sec=[],
        has_ocr_index=True,
        has_object_index=True,
    )
    w = PillarWeights(w_temporal=0.0, w_entity=0.0, w_state=0.0, w_evidence=1.0, w_shot_snap=0.0)
    pots_ubiq = compute_pillar_potentials(gv_ubiq, [], w, mode="sparse_gv_evidence")
    assert np.allclose(pots_ubiq["unary_extra"][0], 0.0, atol=1e-12), (
        f"Ubiquitous class + unquoted OCR leaked nonzero bias: {pots_ubiq['unary_extra'][0]}"
    )

    # Case 2: Rare localized "umbrella" — span [10, 14] MUST beat empty span [28, 36] & diluted span [0, 38]
    gv_rare = build_video_evidence_graph(
        video_id="v_rare",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=[[(10.0, 14.0), (0.0, 38.0), (28.0, 36.0)]],
        candidate_hit_probs=[np.array([0.5, 0.5, 0.5])],
        event_uncertainties=np.array([0.2]),
        clause_texts=["A person holds an umbrella."],
        evidence_nodes=ev_nodes,
        shot_boundaries_sec=[],
        has_ocr_index=True,
        has_object_index=True,
    )
    pots_rare = compute_pillar_potentials(gv_rare, [], w, mode="sparse_gv_evidence")
    sc_rare = pots_rare["unary_extra"][0][:-1]
    assert sc_rare[0] > 0.0
    assert sc_rare[0] > sc_rare[1]
    assert sc_rare[0] > sc_rare[2]

    # Case 3: Quoted OCR literal — matching span [21, 25] MUST strictly beat non-matching [5, 10]
    gv_lit = build_video_evidence_graph(
        video_id="v_lit",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs,
        candidates_per_event=[[(21.0, 25.0), (5.0, 10.0)]],
        candidate_hit_probs=[np.array([0.5, 0.5])],
        event_uncertainties=np.array([0.2]),
        clause_texts=['A sign shows "SALE 50%".'],
        evidence_nodes=ev_nodes,
        shot_boundaries_sec=[],
        has_ocr_index=True,
        has_object_index=True,
    )
    pots_lit = compute_pillar_potentials(gv_lit, [], w, mode="sparse_gv_evidence")
    sc_lit = pots_lit["unary_extra"][0][:-1]
    assert sc_lit[0] > 0.0 and sc_lit[0] <= 0.75
    assert sc_lit[1] == 0.0


def test_entity_consistency_no_within_video_inversion_and_corpus_centering() -> None:
    # 2-event video filling 100% of the timeline (no dominant background!):
    # Event 0 [0, 10]: shared actor_a + scene_0
    # Event 1 [10, 20]: SAME actor_a + scene_1
    # Cross-video distractor: different actor_b + scene_2
    d = 8
    actor_a = np.zeros(d); actor_a[0] = 1.0
    actor_b = np.zeros(d); actor_b[1] = 1.0
    scene_0 = np.zeros(d); scene_0[2] = 0.8
    scene_1 = np.zeros(d); scene_1[3] = 0.8
    scene_2 = np.zeros(d); scene_2[4] = 0.8
    bg_common = np.zeros(d); bg_common[5] = 0.5  # shared corpus background direction

    ts = np.linspace(0.0, 20.0, 20)
    embs_v = np.zeros((20, d))
    embs_v[:10] = actor_a + scene_0 + bg_common
    embs_v[10:] = actor_a + scene_1 + bg_common

    embs_other = np.tile(actor_b + scene_2 + bg_common, (20, 1))
    edges = [RelationEdge(src=0, dst=1, family="coreference", rel="same_entity", explicit=True, confidence=1.0)]

    # Zero-leakage guard on fit_corpus_global_mean
    with pytest.raises(ValueError, match="Zero-leakage"):
        fit_corpus_global_mean([embs_v, embs_other], split_name="tune")
    mu_corpus = fit_corpus_global_mean([embs_v, embs_other], split_name="train_clean")
    assert mu_corpus.shape == (d,)

    # Case A: mu_corpus=None -> raw L2 cosine fallback (NEVER within-video mean inversion!)
    gv_raw = build_video_evidence_graph(
        video_id="v_same",
        duration_sec=20.0,
        timestamps_sec=ts,
        frame_embeddings=embs_v,
        candidates_per_event=[[(0.0, 9.0)], [(10.0, 19.0)]],
        candidate_hit_probs=[np.array([0.7]), np.array([0.7])],
        event_uncertainties=np.array([0.1, 0.1]),
        clause_texts=["A man opens a jar.", "He walks away."],
        mu_corpus=None,
    )
    gv_other_raw = build_video_evidence_graph(
        video_id="v_other",
        duration_sec=20.0,
        timestamps_sec=ts,
        frame_embeddings=embs_other,
        candidates_per_event=[[(0.0, 9.0)]],
        candidate_hit_probs=[np.array([0.7])],
        event_uncertainties=np.array([0.1]),
        mu_corpus=None,
    )
    pots_raw = compute_pillar_potentials(gv_raw, edges, PillarWeights(w_entity=1.0), mode="entity_consistency")
    pos_raw = float(pots_raw["pairwise"][(0, 1)][0, 0])
    neg_raw = float(0.81 * np.dot(gv_raw.base_afg.span_centered_embs[0][0], gv_other_raw.base_afg.span_centered_embs[0][0]))
    assert pos_raw > 0.0, f"Within-video mean inversion leaked! pos_raw={pos_raw:.4f}"
    assert pos_raw > neg_raw, f"Same-actor pair ({pos_raw:.4f}) failed to beat cross-video distractor ({neg_raw:.4f})"

    # Case B: train-only corpus global mean centering (mu_corpus)
    gv_corp = build_video_evidence_graph(
        video_id="v_same",
        duration_sec=20.0,
        timestamps_sec=ts,
        frame_embeddings=embs_v,
        candidates_per_event=[[(0.0, 9.0)], [(10.0, 19.0)]],
        candidate_hit_probs=[np.array([0.7]), np.array([0.7])],
        event_uncertainties=np.array([0.1, 0.1]),
        clause_texts=["A man opens a jar.", "He walks away."],
        mu_corpus=mu_corpus,
    )
    gv_other_corp = build_video_evidence_graph(
        video_id="v_other",
        duration_sec=20.0,
        timestamps_sec=ts,
        frame_embeddings=embs_other,
        candidates_per_event=[[(0.0, 9.0)]],
        candidate_hit_probs=[np.array([0.7])],
        event_uncertainties=np.array([0.1]),
        mu_corpus=mu_corpus,
    )
    pots_corp = compute_pillar_potentials(gv_corp, edges, PillarWeights(w_entity=1.0), mode="entity_consistency")
    pos_corp = float(pots_corp["pairwise"][(0, 1)][0, 0])
    neg_corp = float(0.81 * np.dot(gv_corp.base_afg.span_centered_embs[0][0], gv_other_corp.base_afg.span_centered_embs[0][0]))
    assert pos_corp > 0.0, f"Corpus-centered same-actor pair should be positive! pos_corp={pos_corp:.4f}"
    assert pos_corp > neg_corp, f"Corpus-centered same-actor ({pos_corp:.4f}) must beat distractor ({neg_corp:.4f})"


def test_query_conditioned_opposite_state_directions_and_zero_interior_dependence() -> None:
    """H-CORE-7: q_open = -q_close must give exact opposite signed scores on the same Pre->Post with 0.0 interior dependence."""
    d = 8
    closed = np.zeros(d, dtype=np.float64); closed[0] = -1.0
    opened = np.zeros(d, dtype=np.float64); opened[0] = 1.0
    int_a = np.zeros(d, dtype=np.float64); int_a[3] = 1.0
    int_b = np.zeros(d, dtype=np.float64); int_b[5] = 1.0
    ts = np.linspace(0.0, 40.0, 40)

    embs_a = np.zeros((40, d), dtype=np.float64)
    # Candidate 0: [5, 11] has CLOSED before (1..4) -> OPEN after (12..15)
    embs_a[1:5] = closed
    embs_a[5:12] = int_a
    embs_a[12:16] = opened
    # Candidate 1: [22, 28] has OPEN before (18..21) -> CLOSED after (29..32)
    embs_a[18:22] = opened
    embs_a[22:29] = int_a
    embs_a[29:33] = closed

    embs_b = embs_a.copy()
    embs_b[5:12] = int_b
    embs_b[22:29] = int_b

    q_open = _unit(opened - closed)
    q_close = -q_open
    cands = [[(5.0, 11.0), (22.0, 28.0)]]
    w = PillarWeights(w_temporal=0.0, w_entity=0.0, w_state=1.0, w_evidence=0.0)

    gv_open_a = build_video_evidence_graph(
        video_id="v_qc",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs_a,
        candidates_per_event=cands,
        candidate_hit_probs=[np.array([0.5, 0.5])],
        event_uncertainties=np.array([0.1]),
        clause_texts=["A man opens the box."],
        state_direction_vecs=[q_open],
    )
    gv_open_b = build_video_evidence_graph(
        video_id="v_qc",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs_b,
        candidates_per_event=cands,
        candidate_hit_probs=[np.array([0.5, 0.5])],
        event_uncertainties=np.array([0.1]),
        clause_texts=["A man opens the box."],
        state_direction_vecs=[q_open],
    )
    gv_close = build_video_evidence_graph(
        video_id="v_qc",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs_a,
        candidates_per_event=cands,
        candidate_hit_probs=[np.array([0.5, 0.5])],
        event_uncertainties=np.array([0.1]),
        clause_texts=["A man closes the box."],
        state_direction_vecs=[q_close],
    )

    p_open_a = compute_pillar_potentials(gv_open_a, [], w, mode="object_state_transition")["unary_extra"][0][:-1]
    p_open_b = compute_pillar_potentials(gv_open_b, [], w, mode="object_state_transition")["unary_extra"][0][:-1]
    p_close = compute_pillar_potentials(gv_close, [], w, mode="object_state_transition")["unary_extra"][0][:-1]

    # Exact zero interior dependence
    np.testing.assert_allclose(p_open_a, p_open_b, atol=1e-12, rtol=0.0)
    # Exact opposite signed scores for q_open = -q_close on the same Pre->Post transitions
    np.testing.assert_allclose(p_open_a, -p_close, atol=1e-12, rtol=0.0)
    assert p_open_a[0] > 0.0 and p_open_a[1] < 0.0
    assert p_close[0] < 0.0 and p_close[1] > 0.0

    # Multi-clause video where clause 0 uses q_open and clause 1 uses q_close on the SAME span!
    gv_mix = build_video_evidence_graph(
        video_id="v_qc_mix",
        duration_sec=40.0,
        timestamps_sec=ts,
        frame_embeddings=embs_a,
        candidates_per_event=[[(5.0, 11.0), (22.0, 28.0)], [(5.0, 11.0), (22.0, 28.0)]],
        candidate_hit_probs=[np.array([0.5, 0.5]), np.array([0.5, 0.5])],
        event_uncertainties=np.array([0.1, 0.1]),
        clause_texts=["A person unlatches it.", "A person latches it."],  # non-regex verbs still work!
        state_direction_vecs=[q_open, q_close],
    )
    p_mix = compute_pillar_potentials(gv_mix, [], w, mode="object_state_transition")["unary_extra"]
    np.testing.assert_allclose(p_mix[0][:-1], -p_mix[1][:-1], atol=1e-12, rtol=0.0)
    assert p_mix[0][0] > p_mix[0][1]
    assert p_mix[1][1] > p_mix[1][0]
