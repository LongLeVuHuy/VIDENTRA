"""Shared chain-ordering diagnostics, bucket error analysis, and evaluation utilities."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

FORBIDDEN_SPLIT_TOKENS: tuple[str, ...] = (
    "valid_confirm",
    "valid-confirm",
    "fresh_test",
    "tvr_val",
    "val_2",
    "test_manifest",
    "/test/",
    "\\test\\",
)

# 18 paired natural EN / VI user paraphrases across K=3 (6), K=4 (6), K>=5 (6) on Tune.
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


def assert_permitted_split_path(path: str | Path) -> None:
    """Fail-closed guard preventing accidental access to sealed/forbidden splits."""
    norm = str(path).replace("/", "\\").lower()
    for tok in FORBIDDEN_SPLIT_TOKENS:
        tok_n = tok.replace("/", "\\").lower()
        if tok_n in norm:
            raise ValueError(f"Zero-leakage violation: forbidden split token '{tok}' in path '{path}'")
    parts = [p for p in norm.split("\\") if p]
    for p in parts:
        if p in ("test", "test.json", "test_preds.json", "val2", "val2.json", "fresh_test.json"):
            raise ValueError(f"Zero-leakage violation: forbidden split segment '{p}' in path '{path}'")


def zscore_array(vals: Sequence[float] | np.ndarray) -> np.ndarray:
    """Standardize a 1D array to zero mean and unit std (returns zeros when flat)."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return arr
    mu = float(np.mean(arr))
    sd = float(np.std(arr))
    if sd < 1e-6:
        return np.zeros_like(arr)
    return (arr - mu) / sd


def summarize_latency_ms(vals: Sequence[float], warmup: int = 5) -> dict[str, Any]:
    """Compute latency percentile summary excluding optional initial warmup samples."""
    arr = np.asarray(list(vals[warmup:]) if len(vals) > warmup else list(vals), dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "warmup_excluded": warmup, "median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    return {
        "count": int(arr.size),
        "warmup_excluded": int(min(warmup, len(vals))),
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def select_primary_by_video(moments: Sequence[Any]) -> dict[str, Any]:
    """Select primary ranked moment per video ID (preferring non-multi-window with spans)."""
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


def compute_chain_ordering_diagnostics(
    gt_events: Sequence[Mapping[str, Any]],
    pred_spans: Sequence[Mapping[str, Any]],
    *,
    tiou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Decompose monotonic vs strict ordering, overlap violations, reversed order, and concurrent pairs."""
    from videntra.evaluation.multievent_evaluator import (
        _extract_gt_concurrent_pairs,
        _extract_gt_strict_order_pairs,
        _inspect_candidate_spans,
        compute_tiou,
    )

    order_pairs = _extract_gt_strict_order_pairs(gt_events)
    conc_pairs = _extract_gt_concurrent_pairs(gt_events)
    info = _inspect_candidate_spans(
        gt_events,
        order_pairs,
        pred_spans,
        tiou_threshold=tiou_threshold,
        concurrent_pairs=conc_pairs,
    )
    iv_by_cid: dict[str, tuple[float, float]] = {}
    for sp in pred_spans:
        cid = str(sp.get("clause_id") or "")
        if not cid or cid in iv_by_cid:
            continue
        try:
            s, e = float(sp["start_sec"]), float(sp["end_sec"])
            if math.isfinite(s) and math.isfinite(e) and e > s:
                iv_by_cid[cid] = (s, e)
        except Exception:
            continue

    disjoint_mono_fail = 0
    disjoint_strict_only_overlap = 0
    disjoint_reversed = 0
    overlap_secs: list[float] = []
    overlap_fracs: list[float] = []
    for a, b in order_pairs:
        if a not in iv_by_cid or b not in iv_by_cid:
            continue
        sa, ea = iv_by_cid[a]
        sb, eb = iv_by_cid[b]
        mono_ok = (sa <= sb + 1e-6) and (ea <= eb + 1e-6)
        strict_ok = mono_ok and (ea <= sb + 1e-6)
        if not mono_ok:
            disjoint_mono_fail += 1
            if sb + 1e-6 < sa and eb + 1e-6 < ea:
                disjoint_reversed += 1
        elif not strict_ok:
            disjoint_strict_only_overlap += 1
            ov = max(0.0, ea - sb)
            overlap_secs.append(ov)
            overlap_fracs.append(ov / max(1e-6, min(ea - sa, eb - sb)))

    conc_separated = 0
    for a, b in conc_pairs:
        if a not in iv_by_cid or b not in iv_by_cid:
            continue
        sa, ea = iv_by_cid[a]
        sb, eb = iv_by_cid[b]
        if min(ea, eb) - max(sa, sb) <= 1e-6:
            conc_separated += 1

    adj_merged = 0
    for k in range(len(gt_events) - 1):
        ca, cb = str(gt_events[k]["clause_id"]), str(gt_events[k + 1]["clause_id"])
        if ca not in iv_by_cid or cb not in iv_by_cid:
            continue
        gt_pair_iou = compute_tiou(
            float(gt_events[k]["start_sec"]), float(gt_events[k]["end_sec"]),
            float(gt_events[k + 1]["start_sec"]), float(gt_events[k + 1]["end_sec"]),
        )
        pr_pair_iou = compute_tiou(iv_by_cid[ca][0], iv_by_cid[ca][1], iv_by_cid[cb][0], iv_by_cid[cb][1])
        if pr_pair_iou > 0.5 and gt_pair_iou < 0.2:
            adj_merged += 1

    dup_span_pairs = 0
    cids = [str(ev["clause_id"]) for ev in gt_events if str(ev["clause_id"]) in iv_by_cid]
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            si, ei = iv_by_cid[cids[i]]
            sj, ej = iv_by_cid[cids[j]]
            if compute_tiou(si, ei, sj, ej) > 0.8:
                dup_span_pairs += 1

    identity_confusion = 0
    for k, ev_k in enumerate(gt_events):
        ck = str(ev_k["clause_id"])
        if ck not in iv_by_cid:
            continue
        ps, pe = iv_by_cid[ck]
        if compute_tiou(ps, pe, float(ev_k["start_sec"]), float(ev_k["end_sec"])) >= tiou_threshold:
            continue
        for j, ev_j in enumerate(gt_events):
            if j == k:
                continue
            if compute_tiou(ps, pe, float(ev_j["start_sec"]), float(ev_j["end_sec"])) >= tiou_threshold:
                identity_confusion += 1
                break

    gt_non_mono_idx_pairs = 0
    for i in range(len(gt_events)):
        for j in range(i + 1, len(gt_events)):
            if float(gt_events[j]["start_sec"]) + 1e-6 < float(gt_events[i]["start_sec"]):
                gt_non_mono_idx_pairs += 1

    return {
        "n_strict_order_pairs": len(order_pairs),
        "n_concurrent_pairs": len(conc_pairs),
        "mono_ok": bool(info["monotonic_ok"]),
        "strict_ok": bool(info["strict_ok"]),
        "all_ev_hit": bool(int(info["matched_thresh"]) >= len(gt_events)),
        "mono_only_gap": bool(info["monotonic_ok"] and not info["strict_ok"]),
        "disjoint_mono_fail_pairs": disjoint_mono_fail,
        "disjoint_strict_only_overlap_pairs": disjoint_strict_only_overlap,
        "disjoint_reversed_pairs": disjoint_reversed,
        "overlap_secs": overlap_secs,
        "overlap_fracs": overlap_fracs,
        "concurrent_separated_pairs": conc_separated,
        "adjacent_merged_pairs": adj_merged,
        "duplicate_span_pairs": dup_span_pairs,
        "event_identity_confusion_events": identity_confusion,
        "gt_non_mono_idx_pairs": gt_non_mono_idx_pairs,
    }


def detailed_bucket_metrics(
    queries: Sequence[Mapping[str, Any]],
    e2e_preds: Mapping[str, Any],
    gv_preds: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute E2E and given-video full-chain metrics segmented by event-chain length."""
    from videntra.evaluation.multievent_evaluator import (
        _check_candidate_full_chain,
        _extract_gt_strict_order_pairs,
    )

    bkts = ("ALL", "K=2", "K=3", "K=4", "K>=5", "K>=4")
    st: dict[str, dict[str, int]] = {
        b: {"n": 0, "vh1": 0, "e2e_fc1": 0, "gv_fc1": 0, "e2e_ev_ok": 0, "gv_ev_ok": 0, "ev_tot": 0}
        for b in bkts
    }
    for q in queries:
        qid = str(q["query_id"])
        gvid = str(q["video_id"])
        gevs = list(q["events"])
        k_ev = len(gevs)
        op = _extract_gt_strict_order_pairs(gevs, explicit_pairs=q.get("order_pairs"))

        ep = e2e_preds.get(qid) or {}
        evid = (ep.get("ranked_video_ids") or [""])[0]
        esp = ((ep.get("top_k_results") or [{}])[0]).get("event_spans") or []
        rv = (evid == gvid)
        ok_e, mc_e, _ = _check_candidate_full_chain(gevs, op, esp, tiou_threshold=0.5) if rv else (False, 0, False)

        gp = gv_preds.get(qid) or {}
        gsp = ((gp.get("top_k_results") or [{}])[0]).get("event_spans") or []
        ok_g, mc_g, _ = _check_candidate_full_chain(gevs, op, gsp, tiou_threshold=0.5) if gsp else (False, 0, False)

        keys = ["ALL", "K=3" if k_ev == 3 else ("K=4" if k_ev == 4 else ("K>=5" if k_ev >= 5 else "K=2"))]
        if k_ev >= 4:
            keys.append("K>=4")
        for b in keys:
            if b in st:
                st[b]["n"] += 1
                st[b]["vh1"] += int(rv)
                st[b]["e2e_fc1"] += int(ok_e)
                st[b]["gv_fc1"] += int(ok_g)
                st[b]["e2e_ev_ok"] += int(mc_e)
                st[b]["gv_ev_ok"] += int(mc_g)
                st[b]["ev_tot"] += int(k_ev)

    out: dict[str, Any] = {}
    for b, s in st.items():
        n = max(1, s["n"])
        et = max(1, s["ev_tot"])
        out[b] = {
            **s,
            "vh1_rate": round(s["vh1"] / n, 6),
            "e2e_fc1_rate": round(s["e2e_fc1"] / n, 6),
            "gv_fc1_rate": round(s["gv_fc1"] / n, 6),
            "e2e_pe_rate": round(s["e2e_ev_ok"] / et, 6),
            "gv_pe_rate": round(s["gv_ev_ok"] / et, 6),
        }
    return out


def _bucket_detailed(k: int) -> str:
    if k == 2:
        return "K=2"
    if k == 3:
        return "K=3"
    if k == 4:
        return "K=4"
    if k >= 5:
        return "K>=5"
    return f"K={k}"


def diagnose_predictions_by_bucket(
    queries_gt: Sequence[Mapping[str, Any]],
    preds_by_qid: Mapping[str, Any],
    *,
    refinement_meta: Mapping[str, Any] | None = None,
    pre_preds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit frozen predictions against GT strictly in post-hoc evaluation."""
    from videntra.evaluation.multievent_evaluator import (
        _check_candidate_full_chain,
        _extract_gt_strict_order_pairs,
        compute_tiou,
    )

    buckets = ("ALL", "K=2", "K=3", "K=4", "K>=5", "K>=4")
    stats: dict[str, dict[str, int]] = {
        b: {"total": 0, "vh1": 0, "fc1": 0, "rv_wc": 0, "m1": 0, "mm": 0, "ord": 0, "ev_ok": 0, "ev_tot": 0}
        for b in buckets
    }
    one_miss: dict[str, list[dict[str, Any]]] = {b: [] for b in buckets if b != "K=2"}

    vlm_skip_q = vlm_skip_rv = vlm_skip_rv_wc = vlm_skip_wrong_ev = vlm_skip_tot_ev = vlm_skip_hi_wrong = 0
    vlm_applied: list[dict[str, Any]] = []
    vlm_no_span = 0

    for q in queries_gt:
        qid = str(q["query_id"])
        gvid = str(q["video_id"])
        gevs = list(q["events"])
        k_ev = len(gevs)
        op = _extract_gt_strict_order_pairs(gevs, explicit_pairs=q.get("order_pairs"))
        ep = preds_by_qid.get(qid) or {}
        evid = (ep.get("ranked_video_ids") or [""])[0]
        esp = ((ep.get("top_k_results") or [{}])[0]).get("event_spans") or []

        rv = (evid == gvid)
        ok, mc, _ = _check_candidate_full_chain(gevs, op, esp, tiou_threshold=0.5) if rv else (False, 0, False)

        b_keys = ["ALL", _bucket_detailed(k_ev)]
        if k_ev >= 4:
            b_keys.append("K>=4")
        for b in b_keys:
            if b in stats:
                stats[b]["total"] += 1
                stats[b]["vh1"] += int(rv)
                stats[b]["fc1"] += int(ok)
                stats[b]["ev_ok"] += int(mc)
                stats[b]["ev_tot"] += int(k_ev)

        ri = ((refinement_meta or {}).get(qid) or {}).get("ref_info") or {}
        reason = str(ri.get("reason") or "")
        if bool(ri.get("applied")):
            pok = False
            if pre_preds and qid in pre_preds:
                pp = pre_preds[qid]
                pvid = (pp.get("ranked_video_ids") or [""])[0]
                psp = ((pp.get("top_k_results") or [{}])[0]).get("event_spans") or []
                if pvid == gvid:
                    pok, _, _ = _check_candidate_full_chain(gevs, op, psp, tiou_threshold=0.5)
            vlm_applied.append({"query_id": qid, "k": k_ev, "pre_pass": bool(pok), "post_pass": bool(ok)})
        elif reason == "all_events_confident":
            vlm_skip_q += 1
            if rv:
                vlm_skip_rv += 1
                if not ok:
                    vlm_skip_rv_wc += 1
        elif refinement_meta and qid in refinement_meta:
            vlm_no_span += 1

        if rv and not ok:
            by_cid = {str(s.get("clause_id")): s for s in esp}
            ious, s_errs, e_errs, d_rats, conf_adj, gt_durs = [], [], [], [], [], []
            for i, ev in enumerate(gevs):
                s = by_cid.get(str(ev["clause_id"]), esp[i] if i < len(esp) else {"start_sec": 0.0, "end_sec": 0.0, "score": 1.0})
                p0, p1 = float(s["start_sec"]), float(s["end_sec"])
                g0, g1 = float(ev["start_sec"]), float(ev["end_sec"])
                iou = compute_tiou(p0, p1, g0, g1)
                ious.append(iou)
                s_errs.append(p0 - g0)
                e_errs.append(p1 - g1)
                d_rats.append((p1 - p0) / max(1e-6, g1 - g0))
                gt_durs.append(g1 - g0)
                adj_best = max(
                    (compute_tiou(p0, p1, float(gevs[j]["start_sec"]), float(gevs[j]["end_sec"])) for j in (i - 1, i + 1) if 0 <= j < k_ev),
                    default=0.0,
                )
                conf_adj.append(adj_best > iou + 0.05 and adj_best >= 0.35)
                if reason == "all_events_confident":
                    vlm_skip_tot_ev += 1
                    if iou < 0.5:
                        vlm_skip_wrong_ev += 1
                        if float(s.get("score", 1.0)) >= 0.85:
                            vlm_skip_hi_wrong += 1
            misses = [i for i, x in enumerate(ious) if x < 0.5]
            for b in b_keys:
                if b in stats:
                    stats[b]["rv_wc"] += 1
                    if len(misses) == 0:
                        stats[b]["ord"] += 1
                    elif len(misses) == 1:
                        stats[b]["m1"] += 1
                    else:
                        stats[b]["mm"] += 1
            if len(misses) == 1:
                idx = misses[0]
                rec1 = {
                    "iou": ious[idx],
                    "start_err": s_errs[idx],
                    "end_err": e_errs[idx],
                    "dur_ratio": d_rats[idx],
                    "gt_dur": gt_durs[idx],
                    "confused_adj": conf_adj[idx],
                }
                for b in b_keys:
                    if b in one_miss:
                        one_miss[b].append(rec1)
        elif rv and ok and reason == "all_events_confident":
            vlm_skip_tot_ev += k_ev

    table: dict[str, Any] = {}
    for b, s in stats.items():
        n = max(1, s["total"])
        et = max(1, s["ev_tot"])
        table[b] = {
            **s,
            "vh1_rate": round(s["vh1"] / n, 6),
            "fc1_rate": round(s["fc1"] / n, 6),
            "pe_rate": round(s["ev_ok"] / et, 6),
        }

    one_miss_summary: dict[str, Any] = {}
    for b, xs in one_miss.items():
        n = len(xs)
        if n == 0:
            one_miss_summary[b] = {"count": 0}
            continue
        one_miss_summary[b] = {
            "count": n,
            "start_early_lt_neg2s": sum(1 for x in xs if x["start_err"] < -2.0),
            "end_late_gt_pos2s": sum(1 for x in xs if x["end_err"] > 2.0),
            "both_wide": sum(1 for x in xs if x["start_err"] < -2.0 and x["end_err"] > 2.0),
            "too_long_gt_1_25x": sum(1 for x in xs if x["dur_ratio"] > 1.25),
            "short_gt_lt10s_and_wide": sum(1 for x in xs if x["gt_dur"] < 10.0 and x["dur_ratio"] > 1.25),
            "too_short_lt_0_80x": sum(1 for x in xs if x["dur_ratio"] < 0.80),
            "confused_adjacent_event": sum(1 for x in xs if x["confused_adj"]),
            "near_05_ge_045": sum(1 for x in xs if x["iou"] >= 0.45),
            "near_05_ge_040": sum(1 for x in xs if x["iou"] >= 0.40),
            "near_05_ge_035": sum(1 for x in xs if x["iou"] >= 0.35),
        }

    return {
        "by_bucket": table,
        "one_miss_anatomy": one_miss_summary,
        "vlm_gate_audit": {
            "all_events_confident_queries": vlm_skip_q,
            "all_events_confident_right_vid": vlm_skip_rv,
            "all_events_confident_wrong_chains": vlm_skip_rv_wc,
            "all_events_confident_wrong_events": vlm_skip_wrong_ev,
            "all_events_confident_total_events_on_rv": vlm_skip_tot_ev,
            "all_events_confident_high_score_ge_085_wrong_events": vlm_skip_hi_wrong,
            "no_refined_span_queries": vlm_no_span,
            "applied_cases": vlm_applied,
        },
    }


def score_candidate_path_exact(
    chosen_spans: Sequence[Mapping[str, Any]],
    m_v: int,
    dp_cfg: Mapping[str, Any],
    pair_bonuses_sparse: Mapping[str, float],
) -> float:
    """Recompute exact ``_solve_pairwise_soft_dp`` total objective for a candidate path."""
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


def evaluate_vpg_packed_buckets(
    model: Any,
    buckets: Mapping[int, Mapping[str, Any]],
    *,
    device: Any,
    apply_order_projection: bool = True,
    max_queries: int | None = None,
) -> dict[str, float]:
    """Evaluate packed VPG buckets using exact multi-event evaluator rules."""
    import torch

    from videntra.evaluation.multievent_evaluator import (
        _check_candidate_full_chain,
        _extract_gt_strict_order_pairs,
    )
    from videntra.localization.vpg_training_utils import slice_vpg_gpu_batch
    from videntra.localization.vpg_transformer import enforce_monotonic_start_order

    model.eval()
    chain_hits = 0
    total_q = 0
    ev_hits = 0
    ev_tot = 0
    dur_ratios: list[float] = []
    k3_hits, k3_tot = 0, 0
    k4_hits, k4_tot = 0, 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    with torch.no_grad():
        for k_ev, bk in buckets.items():
            n_bk = int(bk["count"])
            for st in range(0, n_bk, 64):
                if max_queries is not None and total_q >= max_queries:
                    break
                en = min(n_bk, st + 64)
                idx = torch.arange(st, en, dtype=torch.long)
                batch = slice_vpg_gpu_batch(bk, idx, augment=False, target_device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(
                        frame_embs=batch["frame_embs"],
                        clause_embs=batch["clause_embs"],
                        pts_sec=batch["pts_sec"],
                        duration_sec=batch["duration_sec"],
                        word_shares=batch["word_shares"],
                        rel_ids=batch["rel_ids"],
                    )
                preds_np = out["pred_spans"].float().cpu().numpy().astype(np.float64)
                for i in range(en - st):
                    it = bk["items"][st + i]
                    dur = float(it["duration_sec"])
                    sp_sec = preds_np[i] * dur
                    if apply_order_projection:
                        sp_sec = enforce_monotonic_start_order(sp_sec, dur)
                    gt_evs = it["gt_events"]
                    order_pairs = _extract_gt_strict_order_pairs(gt_evs)
                    pred_dicts = [
                        {
                            "clause_id": str(gt_evs[k]["clause_id"]),
                            "start_sec": float(sp_sec[k, 0]),
                            "end_sec": float(sp_sec[k, 1]),
                            "status": "supported",
                        }
                        for k in range(k_ev)
                    ]
                    ok, m_cnt, _ = _check_candidate_full_chain(
                        gt_evs, order_pairs, pred_dicts, tiou_threshold=0.5
                    )
                    total_q += 1
                    ev_tot += k_ev
                    ev_hits += m_cnt
                    if ok:
                        chain_hits += 1
                    if k_ev == 3:
                        k3_tot += 1
                        k3_hits += int(ok)
                    elif k_ev >= 4:
                        k4_tot += 1
                        k4_hits += int(ok)
                    for k in range(k_ev):
                        gd = max(0.1, float(gt_evs[k]["end_sec"]) - float(gt_evs[k]["start_sec"]))
                        pd = max(0.1, float(sp_sec[k, 1] - sp_sec[k, 0]))
                        dur_ratios.append(pd / gd)

    return {
        "val_chain_hit_at_1": round(chain_hits / max(1, total_q), 6),
        "val_per_event_tiou_05": round(ev_hits / max(1, ev_tot), 6),
        "val_k3_hit_at_1": round(k3_hits / max(1, k3_tot), 6),
        "val_k4_hit_at_1": round(k4_hits / max(1, k4_tot), 6),
        "val_dur_ratio_median": round(float(np.median(dur_ratios)) if dur_ratios else 1.0, 4),
    }
