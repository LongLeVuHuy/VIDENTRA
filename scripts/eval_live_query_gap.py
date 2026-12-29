"""Measure benchmark-vs-live query gap on Tune (A/B/C + EN/VI paraphrases) on RTX 3060 6GB."""
from __future__ import annotations

import argparse
import gc
import hashlib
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

from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.evaluation.multievent_evaluator import evaluate_activitynet_full_chain
from videntra.evaluation.receipts import (
    assert_receipt_path_available,
    collect_provenance,
    default_unique_receipt_path,
    write_json_exclusive,
)
from videntra.query.llm import AdaptiveQueryDecomposer, LocalSmallLLMBackend, ModalityRoutingPlan
from videntra.query.schemas import LogicNode, ParserMetadata, Predicate, QueryGraph
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline


# 18 paired natural EN / VI user paraphrases across K=3 (6), K=4 (6), K>=5 (6) on Tune
PARAPHRASE_PAIRS: list[dict[str, str]] = [
    # K=3
    {
        "query_id": "anet_cap_train_-4VuHlphgL4",
        "en": "a guy wearing head protection stands behind a sofa then wraps the couch with plastic and tapes it down before talking to the camera",
        "vi": "một người đàn ông đội đồ bảo hộ đầu đứng sau ghế sofa, sau đó bọc ghế bằng nilon và dán băng dính rồi nói chuyện với máy quay",
    },
    {
        "query_id": "anet_cap_train_-XCESzrIWXA",
        "en": "people play indoor soccer then two men hug on the field and someone kicks the ball into the net",
        "vi": "mọi người đang chơi bóng đá trong nhà, hai người đàn ông ôm nhau trên sân rồi có người sút bóng vào khung thành",
    },
    {
        "query_id": "anet_cap_train_-vKXPND_mD8",
        "en": "a man in green leads a camel while two riders sit on its back and another man walks beside the camel",
        "vi": "một người đàn ông mặc đồ xanh lá dắt lạc đà trong khi hai người ngồi trên lưng lạc đà và một người khác đi bộ bên cạnh",
    },
    {
        "query_id": "anet_cap_train_0OxOI3sAIrM",
        "en": "a woman sits on a floor mat while a man explains how to use a bowflex machine then she lies back and does situps as he keeps speaking",
        "vi": "một người phụ nữ ngồi trên thảm sàn, người đàn ông hướng dẫn cách dùng máy tập bowflex rồi cô nằm xuống gập bụng trong khi anh tiếp tục nói",
    },
    {
        "query_id": "anet_cap_train_0PyY_iHBZHk",
        "en": "a host talks to the camera over water polo footage then clips show players hitting the ball and the host interviewing another man followed by players laughing in the pool",
        "vi": "một người dẫn chương trình nói trước máy quay xen kẽ cảnh chơi bóng nước, sau đó chiếu cảnh vận động viên đánh bóng và người dẫn nói chuyện với người khác rồi cảnh mọi người cười đùa trong hồ bơi",
    },
    {
        "query_id": "anet_cap_train_0gm_g4rYCic",
        "en": "a big group rides a raft down a river with a kayaker beside them and then they drift into the river rapids",
        "vi": "một nhóm đông người ngồi trên bè trên sông, có người chèo thuyền kayak bên cạnh rồi cả nhóm trôi vào đoạn thác ghềnh",
    },
    # K=4
    {
        "query_id": "anet_cap_train_0_GpcrCLdag",
        "en": "a boy eats a thin waffle then an older woman drinks water from a small glass next a young boy dips his hand into a parfait and eats it with a spoon and finally a boy eats a spoonful of milkshake with waffles",
        "vi": "đầu tiên một cậu bé ăn bánh quế mỏng, sau đó một bà cụ uống nước từ cốc nhỏ, tiếp theo một cậu bé khác dùng thìa ăn parfait và cuối cùng một cậu bé ăn một thìa sữa lắc có bánh quế",
    },
    {
        "query_id": "anet_cap_train_1SouLWwpbvU",
        "en": "people in workout clothes step up and down on stair steps then turn around dancing faster on the steps midway the instructor walks around the room and afterward they put the steps against the wall and return to their spots",
        "vi": "nhiều người mặc đồ tập bước lên xuống trên bục tập, sau đó xoay người nhảy nhanh hơn, giữa buổi huấn luyện viên bước xuống đi quanh lớp rồi cuối cùng họ cất bục tập sát tường và quay lại vị trí",
    },
    {
        "query_id": "anet_cap_train_1Y1pKGFm-pQ",
        "en": "a young man applies lipstick then two TV reporters speak in a studio with an audience next the young man brushes makeup onto his face while audience members talk and finally he shows his made-up face",
        "vi": "một thanh niên thoa son môi, tiếp theo hai phóng viên nói chuyện trên trường quay có khán giả, sau đó chàng trai đánh phấn lên mặt trong lúc khán giả trò chuyện và cuối cùng khoe khuôn mặt đã trang điểm",
    },
    {
        "query_id": "anet_cap_train_1bcm3LHTI_w",
        "en": "colored title text appears on a black screen then a man sits outside tapping a wooden box with his fingers and bouncing his feet next a lookalike man comes out a door to play a bongo beside him and a third lookalike comes out to play bongo too",
        "vi": "màn hình đen hiện dòng chữ nhiều màu, sau đó một người đàn ông ngồi ngoài trời gõ tay lên thùng gỗ, tiếp theo một người giống hệt bước ra cửa ngồi đánh trống bongo bên cạnh và người thứ ba giống hệt cũng bước ra đánh trống",
    },
    {
        "query_id": "anet_cap_train_1dFLeGRT0NQ",
        "en": "a boy speaks into a microphone at a podium then girls gather on stage and start dancing with hula hoops and when they finish one girl collects the hoops while the audience applauds as the curtain closes",
        "vi": "một cậu bé đứng trên bục nói vào micro, sau đó một nhóm bé gái lên sân khấu bắt đầu nhảy múa với vòng lắc, khi kết thúc một bạn gom vòng lại và khán giả vỗ tay lúc màn kéo đóng",
    },
    {
        "query_id": "anet_cap_train_2Mw-3jScc0M",
        "en": "an aerial shot shows a field and animals then people gather near a dartboard and chop logs next they prepare a boat and go water skiing and wakeboarding and at the end everyone relaxes on the boat",
        "vi": "cảnh quay từ trên cao cho thấy cánh đồng và động vật, sau đó mọi người tụ tập quanh bảng phi tiêu rồi bổ củi, tiếp theo họ chuẩn bị thuyền để lướt ván nước và cuối cùng thư giãn trên thuyền",
    },
    # K>=5
    {
        "query_id": "anet_cap_train_0MtST08F2Xc",
        "en": "someone in blue pants rakes fallen leaves while a black dog and a white dog jump around then the white dog tries to bite the rake both dogs play around trying to bite it and the person moves the rake in circles as they jump",
        "vi": "một người mặc quần xanh đang cào lá rụng, hai chú chó đen và trắng nhảy xung quanh, chú chó trắng cố cắn chiếc cào, cả hai con chó đùa nghịch đòi cắn cào và người đó xoay chiếc cào thành vòng tròn khi chúng nhảy quanh",
    },
    {
        "query_id": "anet_cap_train_0qTzoVjsMpQ",
        "en": "a man fills a hookah with water on a table puts tobacco in the bowl covered with foil pokes holes in the foil places it on top of the hookah and then takes a puff and blows out smoke",
        "vi": "một người đàn ông đổ nước vào bình shisha đặt trên bàn, cho thuốc vào chén và bọc giấy bạc, chọc nhiều lỗ lên giấy bạc, đặt lên đỉnh bình shisha rồi hút và thổi khói",
    },
    {
        "query_id": "anet_cap_train_19fGZFUE7yE",
        "en": "a man in a black tuxedo talks to the camera while someone walks behind him then a group walks past in the background next a poker game is shown an odd man appears in front of the camera and finally cards are dealt before fading to black",
        "vi": "một người đàn ông mặc vest đen nói trước máy quay trong khi một người đi ngang phía sau rồi một nhóm người đi qua nền, tiếp theo là cảnh chơi bài poker, một người đàn ông lạ xuất hiện trước ống kính và cuối cùng người đầu tiên xuất hiện lại rồi chia bài trước khi màn hình tối dần",
    },
    {
        "query_id": "anet_cap_train_-yOwB5rvMAo",
        "en": "a blonde woman yells near a bridge then a brunette hands her purple and red yarn next the blonde woman imagines it and is in an interview after a group in a classroom happily knits with yarn the blonde woman laughs hysterically imagining the yarn woman and the group shows off their yarn",
        "vi": "một phụ nữ tóc vàng la hét bên cây cầu, một phụ nữ tóc nâu đưa len tím và đỏ cho cô, cô tóc vàng tưởng tượng cảnh đó rồi trả lời phỏng vấn, tiếp theo một nhóm người trong lớp vui vẻ đan len, cô tóc vàng cười ngặt nghẽo khi tưởng tượng thấy người phụ nữ đưa len và cả nhóm giơ len lên khoe",
    },
    {
        "query_id": "anet_cap_train_-L-LiCO1v-s",
        "en": "a man talks in front of orange flowers a small dog lies on the floor a shower head is shown a woman sits on a bed with the dog then they get in the shower she sprays the dog holds up a bottle dries the dog with a white towel and a robot dances on screen",
        "vi": "một người đàn ông nói trước hoa màu cam, chú chó nhỏ nằm trên sàn, cảnh vòi hoa sen, người phụ nữ ngồi trên giường cùng chó rồi bế chó vào phòng tắm xịt nước, giơ chai sữa tắm, lau khô chó bằng khăn trắng và một con robot nhảy trên màn hình",
    },
    {
        "query_id": "anet_cap_train_-rKS00dzFxQ",
        "en": "a man and woman talk by a table with a mashed potato recipe he peels and cuts potatoes into a yellow pot adds salt garlic and leaves she cuts butter and pours milk into a saucepan he cooks them on the stove then mashes the potatoes with salt milk pepper and water until the finished mashed potatoes sit on the counter",
        "vi": "một người đàn ông và phụ nữ nói chuyện bên bàn có công thức khoai tây nghiền, anh gọt cắt khoai vào nồi vàng thêm muối tỏi và lá, cô cắt bơ đổ sữa vào chảo, anh đun trên bếp rồi nghiền khoai với muối sữa tiêu và nước cho đến khi món khoai tây nghiền hoàn thành trên bàn",
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_dir_checkpoints(dir_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(dir_path.glob("*.pt")):
        out[p.name] = _sha256_file(p)
    return out


def _build_canonical_routing_plan(clauses: Sequence[str], raw_query: str) -> ModalityRoutingPlan:
    """Build ModalityRoutingPlan + QueryGraph from canonical clause texts ONLY (no GT video IDs/timestamps)."""
    clean_clauses = [str(c).strip() for c in clauses if str(c).strip()]
    predicates: list[Predicate] = []
    ev_ids: list[str] = []
    for i, c in enumerate(clean_clauses):
        pid = f"action_e{i + 1}"
        ev_ids.append(pid)
        predicates.append(
            Predicate(
                id=pid,
                kind="action",
                operator="generic_action",
                roles={},
                value=c,
                source_span=c,
                polarity="positive",
                modality_options=[["visual"]],
            )
        )
    for i in range(max(0, len(ev_ids) - 1)):
        predicates.append(
            Predicate(
                id=f"temporal_{i + 1}",
                kind="temporal",
                operator="before",
                roles={"event_a": ev_ids[i], "event_b": ev_ids[i + 1]},
                value=None,
                source_span="",
                polarity="positive",
                modality_options=[["visual"]],
            )
        )
    root_node = LogicNode(id="node_root", op="AND", children=[p.id for p in predicates])
    qg = QueryGraph(
        original_query=raw_query,
        language="en",
        entities=[],
        predicates=predicates,
        logic=[root_node],
        root_id="node_root",
        ambiguities=[],
        residual_constraints=[],
        parser=ParserMetadata(status="validated", model_revision="canonical_manifest", prompt_version="canonical"),
        schema_version="1.0",
    )
    return ModalityRoutingPlan(
        original_query=raw_query,
        query_length_tier="long" if len(clean_clauses) >= 3 else "medium",
        visual_clauses=tuple(clean_clauses),
        ocr_phrases=(),
        asr_phrases=(),
        object_requirements=(),
        has_explicit_ocr_intent=False,
        has_explicit_asr_intent=False,
        has_spatial_constraints=False,
        has_temporal_constraints=len(clean_clauses) >= 2,
        query_graph=qg,
        routing_mode="canonical_clauses",
    )


class _CanonicalClauseDecomposer:
    """Deterministic decomposer that returns canonical manifest clauses by query_text (no GT labels)."""

    def __init__(self, clause_map: Mapping[str, list[str]]) -> None:
        self._clause_map = {str(k): list(v) for k, v in clause_map.items()}

    def decompose(self, query: str, mode: str | None = None, dataset: str | None = None) -> ModalityRoutingPlan:
        clauses = self._clause_map.get(str(query))
        if not clauses:
            raise KeyError(f"Missing canonical clauses for query: {query[:80]!r}")
        return _build_canonical_routing_plan(clauses, str(query))


def _paired_bootstrap_ci(
    hits_a: Mapping[str, int],
    hits_b: Mapping[str, int],
    groups: Mapping[str, str],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap CI 95% for (B - A) clustered by source_group_id."""
    qids = sorted(set(hits_a.keys()) & set(hits_b.keys()))
    if not qids:
        return {"n": 0, "diff": 0.0, "ci95": [0.0, 0.0], "rescued": [], "broken": []}
    rescued = [q for q in qids if hits_a[q] == 0 and hits_b[q] == 1]
    broken = [q for q in qids if hits_a[q] == 1 and hits_b[q] == 0]
    by_grp: dict[str, list[float]] = {}
    for q in qids:
        g = str(groups.get(q, q))
        by_grp.setdefault(g, []).append(float(hits_b[q] - hits_a[q]))
    grp_keys = sorted(by_grp.keys())
    grp_diffs = [by_grp[g] for g in grp_keys]
    obs = float(np.mean([hits_b[q] - hits_a[q] for q in qids]))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_resamples, dtype=np.float64)
    n_g = len(grp_diffs)
    for i in range(n_resamples):
        idxs = rng.integers(0, n_g, size=n_g)
        vals: list[float] = []
        for idx in idxs:
            vals.extend(grp_diffs[int(idx)])
        boots[i] = float(np.mean(vals))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": len(qids),
        "n_groups": n_g,
        "diff_pp": round(obs * 100.0, 2),
        "ci95_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
        "rescued_count": len(rescued),
        "broken_count": len(broken),
        "rescued_qids": rescued,
        "broken_qids": broken,
    }


def _select_primary_by_vid(moments: Sequence[Any]) -> dict[str, Any]:
    best: dict[str, Any] = {}
    best_key: dict[str, tuple[int, int, float, int]] = {}
    for idx, m in enumerate(moments):
        vid = str(getattr(m, "video_id", ""))
        if not vid:
            continue
        is_primary = 1 if "+multi_window" not in str(getattr(m, "match_status", "")) else 0
        has_spans = 1 if bool(getattr(m, "event_spans", ())) else 0
        score = float(getattr(m, "ranking_score", 0.0))
        key = (is_primary, has_spans, score, -idx)
        if vid not in best_key or key > best_key[vid]:
            best[vid] = m
            best_key[vid] = key
    return best


class _PrecomputedPlanDecomposer:
    """Serve precomputed ModalityRoutingPlan objects (from sequential Phase-1 live parser)."""

    def __init__(self, plan_map: Mapping[str, ModalityRoutingPlan]) -> None:
        self._plan_map = dict(plan_map)

    def decompose(self, query: str, mode: str | None = None, dataset: str | None = None) -> ModalityRoutingPlan:
        return self._plan_map[str(query)]


def _run_condition(
    name: str,
    pipe: UnifiedMultimodalSearchPipeline,
    records: Sequence[Mapping[str, Any]],
    query_texts: Mapping[str, str],
    *,
    online_encoder: OnlineMultiBackboneTextEncoder | None = None,
    extra_parse_ms_by_qid: Mapping[str, float] | None = None,
    extra_parse_vram_mib: float = 0.0,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if online_encoder is not None:
        online_encoder.cache_hits = 0
        online_encoder.cache_misses = 0

    latencies_ms: list[float] = []
    preds_by_qid: dict[str, list[dict[str, Any]]] = {}
    path_counts: dict[str, int] = {}
    parser_status_counts: dict[str, int] = {}
    backbones_counts: dict[str, int] = {}
    clause_count_exact = 0
    clause_count_under = 0
    clause_count_over = 0
    fallback_qids: list[str] = []
    per_query_debug: list[dict[str, Any]] = []

    for rec in records:
        qid = str(rec["query_id"])
        qtext = str(query_texts[qid])
        gt_k = len(rec["events"])

        t0 = time.perf_counter()
        res = pipe.search_with_metadata(
            snapshot_id="tune_live_gap_20261203",
            query=qtext,
            top_k=20,
            mode="accurate",
            lean_vpg=True,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0 + float((extra_parse_ms_by_qid or {}).get(qid, 0.0))
        latencies_ms.append(dt_ms)

        diag = res.get("diagnostics") or {}
        path = str(diag.get("stage2_retrieval_path") or "unknown")
        path_counts[path] = path_counts.get(path, 0) + 1
        if "lean_vpg" not in path:
            fallback_qids.append(qid)

        p_status = str(diag.get("parser_status") or "unknown")
        r_mode = str(diag.get("query_plan_mode") or "unknown")
        p_key = f"{p_status}:{r_mode}"
        parser_status_counts[p_key] = parser_status_counts.get(p_key, 0) + 1
        used_clauses = [str(c) for c in (diag.get("event_clauses") or ())]
        used_rels = [str(r) for r in (diag.get("event_relations_to_prev") or ())]
        used_edges = [dict(e) for e in (diag.get("temporal_edges") or ())]
        pred_k = len(used_clauses)
        if pred_k == gt_k:
            clause_count_exact += 1
        elif pred_k < gt_k:
            clause_count_under += 1
        else:
            clause_count_over += 1

        bbs_used = diag.get("active_mb_backbones")
        emb_source = str(
            diag.get("embedding_source")
            or ("online" if diag.get("online_text_encoded", False) else ("store" if bbs_used else "none"))
        )
        if bbs_used:
            bbs_key = f"{'+'.join(str(b) for b in bbs_used)}({emb_source})"
        else:
            bbs_key = "non_3bb_fallback"
        backbones_counts[bbs_key] = backbones_counts.get(bbs_key, 0) + 1

        moments = res.get("moments") or []
        by_vid = _select_primary_by_vid(moments)
        ordered_vids: list[str] = []
        seen: set[str] = set()
        for m in moments:
            vid = str(getattr(m, "video_id", ""))
            if vid and vid not in seen:
                seen.add(vid)
                ordered_vids.append(vid)

        q_preds: list[dict[str, Any]] = []
        for vid in ordered_vids[:20]:
            m = by_vid[vid]
            spans_out = [dict(sp) for sp in (getattr(m, "event_spans", None) or ())]
            q_preds.append({
                "video_id": vid,
                "score": float(getattr(m, "ranking_score", 0.0)),
                "event_spans": spans_out,
            })
        preds_by_qid[qid] = q_preds
        per_query_debug.append({
            "query_id": qid,
            "gt_k": gt_k,
            "pred_k": pred_k,
            "parser_status": p_key,
            "path": path,
            "embedding_source": emb_source,
            "active_mb_backbones": list(bbs_used) if bbs_used else [],
            "active_mb_backbones_key": bbs_key,
            "event_chain_source": diag.get("event_chain_source"),
            "fallback_reason": diag.get("fallback_reason"),
            "event_clauses": used_clauses,
            "event_relations_to_prev": used_rels,
            "temporal_edges": used_edges,
            "top1_vid": ordered_vids[0] if ordered_vids else None,
            "latency_ms": round(dt_ms, 2),
        })

    eval_res = evaluate_activitynet_full_chain(
        locked_queries=list(records),
        predictions_by_qid=preds_by_qid,
        tiou_threshold=0.5,
    )
    arr = np.asarray(latencies_ms, dtype=np.float64)
    peak_alloc = round(max(extra_parse_vram_mib, torch.cuda.max_memory_allocated() / (1024.0 ** 2)), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0

    fc_hits: dict[str, int] = {}
    vh1_hits: dict[str, int] = {}
    per_q_fc = list(eval_res.get("per_query_hits") or [])
    for rec, fc_ok in zip(records, per_q_fc):
        qid = str(rec["query_id"])
        gt_vid = str(rec["video_id"])
        q_cands = preds_by_qid.get(qid) or []
        top1_vid = str(q_cands[0]["video_id"]) if q_cands else ""
        fc_hits[qid] = 1 if fc_ok else 0
        vh1_hits[qid] = 1 if (top1_vid == gt_vid) else 0

    by_k: dict[str, dict[str, Any]] = {}
    for bucket_name, cond_fn in (
        ("K=3", lambda k: k == 3),
        ("K=4", lambda k: k == 4),
        ("K>=5", lambda k: k >= 5),
        ("K>=4", lambda k: k >= 4),
    ):
        sub_qids = [str(r["query_id"]) for r in records if cond_fn(len(r["events"]))]
        n_sub = len(sub_qids)
        fc_n = sum(fc_hits[q] for q in sub_qids)
        vh_n = sum(vh1_hits[q] for q in sub_qids)
        by_k[bucket_name] = {
            "n": n_sub,
            "vh1": vh_n,
            "vh1_pct": round(100.0 * vh_n / max(1, n_sub), 2),
            "fc1": fc_n,
            "fc1_pct": round(100.0 * fc_n / max(1, n_sub), 2),
        }

    n_total = len(records)
    return {
        "name": name,
        "n_queries": n_total,
        "video_hit_at_1": sum(vh1_hits.values()),
        "video_hit_at_1_pct": round(100.0 * sum(vh1_hits.values()) / max(1, n_total), 2),
        "full_chain_hit_at_1": sum(fc_hits.values()),
        "full_chain_hit_at_1_pct": round(100.0 * sum(fc_hits.values()) / max(1, n_total), 2),
        "given_video_fc1_pct": round(float(eval_res.get("given_video_full_chain_hit_at_1", 0.0)) * 100.0, 2),
        "per_event_tiou05_pct": round(float(eval_res.get("per_event_tiou_05_rate", 0.0)) * 100.0, 2),
        "by_k": by_k,
        "clause_count_exact": clause_count_exact,
        "clause_count_under": clause_count_under,
        "clause_count_over": clause_count_over,
        "path_counts": path_counts,
        "parser_status_counts": parser_status_counts,
        "backbones_counts": backbones_counts,
        "fallback_count": len(fallback_qids),
        "fallback_qids": fallback_qids,
        "online_cache_hits": online_encoder.cache_hits if online_encoder is not None else 0,
        "online_cache_misses": online_encoder.cache_misses if online_encoder is not None else 0,
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 2) if arr.size else 0.0,
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2) if arr.size else 0.0,
        "peak_vram_alloc_mib": peak_alloc,
        "peak_vram_res_mib": peak_res,
        "fc_hits": fc_hits,
        "vh1_hits": vh1_hits,
        "preds_by_qid": preds_by_qid,
        "per_query_debug": per_query_debug,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure benchmark vs live query gap on Tune")
    parser.add_argument("--manifest", default="work/activitynet_videocomp_20261124/splits/tune_manifest.json")
    parser.add_argument("--grounder-dir", default="work/activitynet_videocomp_20261124/vpg_sota_v3_span2d")
    parser.add_argument("--mb48-dir", default="work/activitynet_videocomp_20261124/features/tune")
    parser.add_argument("--mb128-dir", default="work/activitynet_videocomp_20261124/features/tune_dense128")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--max-queries", type=int, default=200)
    args = parser.parse_args()

    out_path = assert_receipt_path_available(
        Path(args.out_json) if args.out_json else default_unique_receipt_path("live_gap")
    )
    preds_out_path = assert_receipt_path_available(out_path.with_name(f"{out_path.stem}_predictions.json"))

    manifest_path = Path(args.manifest)
    grounder_dir = Path(args.grounder_dir)
    db_path = resolve_env_db_path(None)
    faiss_path = resolve_env_faiss_path(None)

    with sqlite3.connect(str(db_path)) as conn:
        indexed_vids = {str(r[0]) for r in conn.execute("SELECT DISTINCT video_id FROM Keyframes")}

    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_records = [
        r for r in manifest_doc.get("activitynet", {}).get("records", [])
        if r.get("task_kind") == "captions" and str(r.get("video_id")) in indexed_vids
    ][: args.max_queries]

    qid_list = [str(r["query_id"]) for r in all_records]
    groups_by_qid = {str(r["query_id"]): str(r.get("source_group_id", r["video_id"])) for r in all_records}
    raw_texts = {str(r["query_id"]): str(r["query_text"]) for r in all_records}
    canon_clause_map = {
        str(r["query_text"]): [str(ev["text"]).strip() for ev in r["events"] if str(ev.get("text", "")).strip()]
        for r in all_records
    }

    print(f"[setup] Tune indexed captions queries={len(all_records)}, DB videos={len(indexed_vids)}", flush=True)

    rec_by_qid = {str(r["query_id"]): r for r in all_records}
    pair_records = [rec_by_qid[p["query_id"]] for p in PARAPHRASE_PAIRS if p["query_id"] in rec_by_qid]
    en_texts = {p["query_id"]: p["en"] for p in PARAPHRASE_PAIRS if p["query_id"] in rec_by_qid}
    vi_texts = {p["query_id"]: p["vi"] for p in PARAPHRASE_PAIRS if p["query_id"] in rec_by_qid}

    # --- Sequential Phase 0: Live Serving Parser (Qwen2.5-1.5B NF4 + fast_sentence_bypass) ---
    print("[Phase 0] Running live serving parser (1 model/phase) on C (200q) + EN (18q) + VI (18q)...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    llm_backend = LocalSmallLLMBackend(
        enabled=True,
        quant="auto",
        deadline_ms=4500,
        max_new_tokens=96,
        prompt_version="event-chunk-aligned-v2",
    )
    live_decomposer = AdaptiveQueryDecomposer(
        llm_backend=llm_backend,
        rules_only=False,
        enable_disk_cache=False,
        prompt_version="event-chunk-aligned-v2",
        fast_sentence_bypass=True,
    )
    live_decomposer.preload()
    c_plans: dict[str, ModalityRoutingPlan] = {}
    c_parse_ms: dict[str, float] = {}
    en_plans: dict[str, ModalityRoutingPlan] = {}
    en_parse_ms: dict[str, float] = {}
    vi_plans: dict[str, ModalityRoutingPlan] = {}
    vi_parse_ms: dict[str, float] = {}

    def _drain_llm_lock() -> None:
        deadline_wait = time.perf_counter() + 3.0
        while llm_backend._infer_lock.locked() and time.perf_counter() < deadline_wait:
            time.sleep(0.05)

    for rec in all_records:
        qid = str(rec["query_id"])
        qt = raw_texts[qid]
        _drain_llm_lock()
        t0 = time.perf_counter()
        c_plans[qt] = live_decomposer.decompose(qt, mode="accurate")
        c_parse_ms[qid] = (time.perf_counter() - t0) * 1000.0
    c_stats = dict(live_decomposer.get_stats())

    for rec in pair_records:
        qid = str(rec["query_id"])
        _drain_llm_lock()
        t0 = time.perf_counter()
        en_plans[en_texts[qid]] = live_decomposer.decompose(en_texts[qid], mode="accurate")
        en_parse_ms[qid] = (time.perf_counter() - t0) * 1000.0
        _drain_llm_lock()
        t0 = time.perf_counter()
        vi_plans[vi_texts[qid]] = live_decomposer.decompose(vi_texts[qid], mode="accurate")
        vi_parse_ms[qid] = (time.perf_counter() - t0) * 1000.0
    all_parse_stats = dict(live_decomposer.get_stats())

    parser_peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if torch.cuda.is_available() else 0.0
    print(f"  [Phase 0 done] parser_peak_vram={parser_peak_vram} MiB | C_parse_p50={np.median(list(c_parse_ms.values())):.1f}ms | EN_parse_p50={np.median(list(en_parse_ms.values())):.1f}ms | VI_parse_p50={np.median(list(vi_parse_ms.values())):.1f}ms | stats={all_parse_stats}", flush=True)
    llm_backend.unload()
    del live_decomposer, llm_backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    online_enc = OnlineMultiBackboneTextEncoder(device="cuda", cache_size=0)
    canon_decomposer = _CanonicalClauseDecomposer(canon_clause_map)

    # Parity check: offline store sig400 vs online sig400 on first 50 unique Tune clauses
    from videntra.storage.feature_store import load_split_feature_store as _load_split_feature_store
    tune_store = _load_split_feature_store(_REPO_ROOT / "work/activitynet_videocomp_20261124", "tune")
    tmap = tune_store["text_str_to_idx"]
    tvecs_sig400 = tune_store["text_vecs"]["sig400"]
    parity_clauses: list[str] = []
    for r in all_records:
        for ev in r["events"]:
            txt = str(ev.get("text", "")).strip()
            if txt and txt in tmap and txt not in parity_clauses:
                parity_clauses.append(txt)
            if len(parity_clauses) >= 50:
                break
        if len(parity_clauses) >= 50:
            break
    off_vecs = np.vstack([tvecs_sig400[tmap[c]] for c in parity_clauses]).astype(np.float32)
    off_vecs /= np.maximum(np.linalg.norm(off_vecs, axis=-1, keepdims=True), 1e-12)
    on_vecs = online_enc.encode_clauses(parity_clauses)["sig400"]
    cos_vals = np.sum(off_vecs * on_vecs, axis=-1)
    l2_vals = np.linalg.norm(off_vecs - on_vecs, axis=-1)
    sig400_parity = {
        "n_clauses": len(parity_clauses),
        "device": "cuda",
        "cos_min": round(float(cos_vals.min()), 6),
        "cos_median": round(float(np.median(cos_vals)), 6),
        "cos_mean": round(float(cos_vals.mean()), 6),
        "l2_max": round(float(l2_vals.max()), 6),
        "l2_mean": round(float(l2_vals.mean()), 6),
    }
    online_enc.cache_hits = 0
    online_enc.cache_misses = 0
    del tune_store, tmap, tvecs_sig400, off_vecs, on_vecs
    gc.collect()

    # Common pipeline kwargs (Champion 48f serving config, VLM off to isolate encoder/parser)
    common_kwargs: dict[str, Any] = {
        "db_path": db_path,
        "faiss_path": faiss_path,
        "device": "cuda",
        "text_encoder_device": "cpu",
        "enable_grounder_v2": True,
        "grounder_v2_dir": grounder_dir,
        "multibackbone_features_dir": Path(args.mb48_dir),
        "multibackbone_dense128_dir": Path(args.mb128_dir),
        "lean_vpg_cascade": True,
        "coarse_to_fine_top_k": 0,
        "span2d_mode": "gated",
        "span2d_gain_thresh": 0.20,
        "span2d_blend": 1.0,
        "vlm_reranker": None,
        "online_mb_text_encoder": online_enc,
    }

    # --- Condition A: Canonical clauses + 3-BB store ---
    print("[A] Running canonical clauses + 3-BB store...", flush=True)
    pipe_a = UnifiedMultimodalSearchPipeline(
        **common_kwargs,
        query_decomposer=canon_decomposer,
        disable_mb_text_store_lookup=False,
    )
    res_a = _run_condition("A_canonical_3bb_store", pipe_a, all_records, raw_texts, online_encoder=online_enc)
    print(f"  [A] VH@1={res_a['video_hit_at_1']}/{res_a['n_queries']} ({res_a['video_hit_at_1_pct']}%) | FC@1={res_a['full_chain_hit_at_1']}/{res_a['n_queries']} ({res_a['full_chain_hit_at_1_pct']}%) | p50={res_a['latency_p50_ms']}ms p95={res_a['latency_p95_ms']}ms | VRAM={res_a['peak_vram_alloc_mib']} MiB", flush=True)

    # --- Condition B: Canonical clauses + Sig400 online ONLY ---
    print("[B] Running canonical clauses + Sig400 online only...", flush=True)
    pipe_a.disable_mb_text_store_lookup = True
    res_b = _run_condition("B_canonical_sig400_online", pipe_a, all_records, raw_texts, online_encoder=online_enc)
    print(f"  [B] VH@1={res_b['video_hit_at_1']}/{res_b['n_queries']} ({res_b['video_hit_at_1_pct']}%) | FC@1={res_b['full_chain_hit_at_1']}/{res_b['n_queries']} ({res_b['full_chain_hit_at_1_pct']}%) | p50={res_b['latency_p50_ms']}ms p95={res_b['latency_p95_ms']}ms | VRAM={res_b['peak_vram_alloc_mib']} MiB", flush=True)

    # --- Condition C: Raw query through live serving parser + Sig400 online ONLY ---
    print("[C] Running raw queries (pre-parsed by live serving parser) + Sig400 online only...", flush=True)
    pipe_a.query_decomposer = _PrecomputedPlanDecomposer(c_plans)
    pipe_a.disable_mb_text_store_lookup = True

    res_c = _run_condition(
        "C_raw_live_parser_sig400_online",
        pipe_a,
        all_records,
        raw_texts,
        online_encoder=online_enc,
        extra_parse_ms_by_qid=c_parse_ms,
        extra_parse_vram_mib=parser_peak_vram,
    )
    print(f"  [C] VH@1={res_c['video_hit_at_1']}/{res_c['n_queries']} ({res_c['video_hit_at_1_pct']}%) | FC@1={res_c['full_chain_hit_at_1']}/{res_c['n_queries']} ({res_c['full_chain_hit_at_1_pct']}%) | exactK={res_c['clause_count_exact']} under={res_c['clause_count_under']} over={res_c['clause_count_over']} | p50={res_c['latency_p50_ms']}ms p95={res_c['latency_p95_ms']}ms | VRAM={res_c['peak_vram_alloc_mib']} MiB", flush=True)

    # --- Paraphrase subsets (EN and VI) paired with original 18 Tune records ---
    print(f"[EN] Running {len(pair_records)} natural English paraphrases through live parser + Sig400 online...", flush=True)
    pipe_a.query_decomposer = _PrecomputedPlanDecomposer(en_plans)
    res_en = _run_condition(
        "EN_paraphrase_live_sig400",
        pipe_a,
        pair_records,
        en_texts,
        online_encoder=online_enc,
        extra_parse_ms_by_qid=en_parse_ms,
        extra_parse_vram_mib=parser_peak_vram,
    )
    print(f"  [EN] VH@1={res_en['video_hit_at_1']}/{res_en['n_queries']} ({res_en['video_hit_at_1_pct']}%) | FC@1={res_en['full_chain_hit_at_1']}/{res_en['n_queries']} ({res_en['full_chain_hit_at_1_pct']}%) | exactK={res_en['clause_count_exact']} under={res_en['clause_count_under']} over={res_en['clause_count_over']} | p50={res_en['latency_p50_ms']}ms p95={res_en['latency_p95_ms']}ms", flush=True)

    print(f"[VI] Running {len(pair_records)} natural Vietnamese paraphrases through live parser + Sig400 online...", flush=True)
    pipe_a.query_decomposer = _PrecomputedPlanDecomposer(vi_plans)
    res_vi = _run_condition(
        "VI_paraphrase_live_sig400",
        pipe_a,
        pair_records,
        vi_texts,
        online_encoder=online_enc,
        extra_parse_ms_by_qid=vi_parse_ms,
        extra_parse_vram_mib=parser_peak_vram,
    )
    print(f"  [VI] VH@1={res_vi['video_hit_at_1']}/{res_vi['n_queries']} ({res_vi['video_hit_at_1_pct']}%) | FC@1={res_vi['full_chain_hit_at_1']}/{res_vi['n_queries']} ({res_vi['full_chain_hit_at_1_pct']}%) | exactK={res_vi['clause_count_exact']} under={res_vi['clause_count_under']} over={res_vi['clause_count_over']} | p50={res_vi['latency_p50_ms']}ms p95={res_vi['latency_p95_ms']}ms", flush=True)

    # Paired bootstrap comparisons
    pair_qids = [str(r["query_id"]) for r in pair_records]
    sub_a_fc = {q: res_a["fc_hits"][q] for q in pair_qids}
    sub_b_fc = {q: res_b["fc_hits"][q] for q in pair_qids}
    sub_c_fc = {q: res_c["fc_hits"][q] for q in pair_qids}
    sub_a_vh = {q: res_a["vh1_hits"][q] for q in pair_qids}
    sub_c_vh = {q: res_c["vh1_hits"][q] for q in pair_qids}

    comparisons = {
        "A_to_B_fc1": _paired_bootstrap_ci(res_a["fc_hits"], res_b["fc_hits"], groups_by_qid),
        "A_to_B_vh1": _paired_bootstrap_ci(res_a["vh1_hits"], res_b["vh1_hits"], groups_by_qid),
        "B_to_C_fc1": _paired_bootstrap_ci(res_b["fc_hits"], res_c["fc_hits"], groups_by_qid),
        "B_to_C_vh1": _paired_bootstrap_ci(res_b["vh1_hits"], res_c["vh1_hits"], groups_by_qid),
        "A_to_C_fc1": _paired_bootstrap_ci(res_a["fc_hits"], res_c["fc_hits"], groups_by_qid),
        "A_to_C_vh1": _paired_bootstrap_ci(res_a["vh1_hits"], res_c["vh1_hits"], groups_by_qid),
        "sub18_C_to_EN_fc1": _paired_bootstrap_ci(sub_c_fc, res_en["fc_hits"], groups_by_qid),
        "sub18_C_to_EN_vh1": _paired_bootstrap_ci(sub_c_vh, res_en["vh1_hits"], groups_by_qid),
        "sub18_A_to_EN_fc1": _paired_bootstrap_ci(sub_a_fc, res_en["fc_hits"], groups_by_qid),
        "sub18_C_to_VI_fc1": _paired_bootstrap_ci(sub_c_fc, res_vi["fc_hits"], groups_by_qid),
        "sub18_C_to_VI_vh1": _paired_bootstrap_ci(sub_c_vh, res_vi["vh1_hits"], groups_by_qid),
        "sub18_A_to_VI_fc1": _paired_bootstrap_ci(sub_a_fc, res_vi["fc_hits"], groups_by_qid),
        "sub18_summary": {
            "n": len(pair_qids),
            "A_vh1": sum(sub_a_vh.values()),
            "A_fc1": sum(sub_a_fc.values()),
            "B_fc1": sum(sub_b_fc.values()),
            "C_vh1": sum(sub_c_vh.values()),
            "C_fc1": sum(sub_c_fc.values()),
            "EN_vh1": res_en["video_hit_at_1"],
            "EN_fc1": res_en["full_chain_hit_at_1"],
            "VI_vh1": res_vi["video_hit_at_1"],
            "VI_fc1": res_vi["full_chain_hit_at_1"],
        },
    }

    provenance = collect_provenance(
        harness_version="live_query_gap_v2",
        workload={
            "manifest_path": str(manifest_path),
            "n_queries": len(all_records),
            "n_paraphrase_pairs": len(pair_records),
            "query_ids": qid_list,
        },
        cache_policy={"clear_sig400_cache_between_conditions": True},
    )

    def _norm_toks(s: str) -> set[str]:
        return {w for w in "".join(c.lower() if c.isalnum() or c.isspace() else " " for c in str(s)).split() if w}

    def _clause_content_mismatch(res_cand: Mapping[str, Any], res_ref: Mapping[str, Any]) -> dict[str, Any]:
        ref_by_q = {d["query_id"]: d for d in res_ref.get("per_query_debug", [])}
        cand_by_q = {d["query_id"]: d for d in res_cand.get("per_query_debug", [])}
        same_k_total = 0
        same_k_exact_mismatch = 0
        same_k_low_jaccard = 0
        rel_mismatch_same_k = 0
        mean_jaccards: list[float] = []
        for qid_i, cd in cand_by_q.items():
            rd = ref_by_q.get(qid_i)
            if not rd:
                continue
            cc = [str(x).strip().lower() for x in (cd.get("event_clauses") or ())]
            rc = [str(x).strip().lower() for x in (rd.get("event_clauses") or ())]
            if len(cc) != len(rc) or not cc:
                continue
            same_k_total += 1
            if cc != rc:
                same_k_exact_mismatch += 1
            pair_j = []
            for a_s, b_s in zip(cc, rc):
                ta, tb = _norm_toks(a_s), _norm_toks(b_s)
                pair_j.append(len(ta & tb) / max(1, len(ta | tb)))
            mj = float(np.mean(pair_j))
            mean_jaccards.append(mj)
            if mj < 0.70:
                same_k_low_jaccard += 1
            if list(cd.get("event_relations_to_prev") or ()) != list(rd.get("event_relations_to_prev") or ()):
                rel_mismatch_same_k += 1
        return {
            "same_k_total": same_k_total,
            "same_k_exact_text_mismatch": same_k_exact_mismatch,
            "same_k_low_jaccard_lt07": same_k_low_jaccard,
            "same_k_relation_mismatch": rel_mismatch_same_k,
            "mean_clause_token_jaccard": round(float(np.mean(mean_jaccards)) if mean_jaccards else 0.0, 4),
        }

    # Note: Condition C/EN/VI latency is composed sequentially on 6GB VRAM: Phase 0 parse + Phase 1 search
    receipt = {
        "provenance": provenance,
        "timestamp": provenance["timestamp"],
        "hardware": provenance["hardware"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "grounder_dir": str(grounder_dir),
        "checkpoint_sha256": _sha256_dir_checkpoints(grounder_dir),
        "config": {
            "span2d_mode": "gated",
            "span2d_gain_thresh": 0.20,
            "span2d_blend": 1.0,
            "lean_vpg_cascade": True,
            "coarse_to_fine_top_k": 0,
            "vlm_reranker": None,
            "iou_threshold": 0.5,
            "seed": 42,
            "db_video_count": len(indexed_vids),
            "latency_composition_note": "Sequential 2-phase (Phase 0 Qwen2.5-1.5B parse + Phase 1 VPG search) on 6GB VRAM",
        },
        "query_ids": qid_list,
        "paraphrase_query_ids": pair_qids,
        "sig400_parity": sig400_parity,
        "phase0_parser_stats": {"after_C": c_stats, "after_C_EN_VI": all_parse_stats},
        "content_and_relation_diagnostics": {
            "C_vs_A": _clause_content_mismatch(res_c, res_a),
            "B_vs_A": _clause_content_mismatch(res_b, res_a),
        },
        "results": {
            "A": {k: v for k, v in res_a.items() if k not in ("fc_hits", "vh1_hits", "preds_by_qid")},
            "B": {k: v for k, v in res_b.items() if k not in ("fc_hits", "vh1_hits", "preds_by_qid")},
            "C": {k: v for k, v in res_c.items() if k not in ("fc_hits", "vh1_hits", "preds_by_qid")},
            "EN": {k: v for k, v in res_en.items() if k not in ("fc_hits", "vh1_hits", "preds_by_qid")},
            "VI": {k: v for k, v in res_vi.items() if k not in ("fc_hits", "vh1_hits", "preds_by_qid")},
        },
        "comparisons": comparisons,
        "predictions_file": str(preds_out_path),
    }

    preds_payload = {
        "provenance": provenance,
        "A": res_a["preds_by_qid"],
        "B": res_b["preds_by_qid"],
        "C": res_c["preds_by_qid"],
        "EN": res_en["preds_by_qid"],
        "VI": res_vi["preds_by_qid"],
    }
    write_json_exclusive(preds_out_path, preds_payload)
    write_json_exclusive(out_path, receipt)
    print(f"[done] Saved receipt to {out_path} and predictions to {preds_out_path}", flush=True)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
