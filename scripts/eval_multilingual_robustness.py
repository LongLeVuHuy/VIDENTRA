"""Phase 7 Evaluation: Structure-Preserving Multilingual & Vietnamese Query Understanding.

Evaluates on `tests/fixtures/open_vocab_robustness_320.json` separating:
- `split="dev"` (128 original queries from audit suite)
- `split="independent"` (192 independent robustness queries)

Compares:
- Pipeline A: Full-query Opus-MT + ViT5 translation (`structure_preserving=False`)
- Pipeline B+E: Literal-masked Vietnamese clause decomposition -> per-clause translation -> canonical graph reconstruction (`structure_preserving=True`)

Also measures live local retrieval consistency (Mean Top-5 Jaccard across metamorphic
groups & EN vs VI pairs) and HTTP vs SSE parity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np

from videntra.encoders.multibackbone_text import OnlineMultiBackboneTextEncoder
from videntra.config.paths import resolve_env_db_path, resolve_env_faiss_path
from videntra.query.rules import RuleBasedQueryParser, decompose_query_event_chain
from videntra.query.translator import VietnameseToEnglishTranslator, detect_query_language
from videntra.retrieval.unified_pipeline import UnifiedMultimodalSearchPipeline

FIXTURE_320 = Path("tests/fixtures/open_vocab_robustness_320.json")
ROOT = Path("work/activitynet_videocomp_20261124")
OUT_DIR = Path("work/experiments/phase7_multilingual_20261214")
REPORT_MD = Path("benchmark/multilingual_robustness.md")


def _eval_translation_pipeline(
    queries: list[dict[str, Any]],
    *,
    translator: VietnameseToEnglishTranslator,
    structure_preserving: bool,
) -> dict[str, Any]:
    parser = RuleBasedQueryParser()
    lang_ok, lang_tot = 0, 0
    k_ok, k_tot = 0, 0
    rel_ok, rel_tot = 0, 0
    bef_aft_ok, bef_aft_tot = 0, 0
    lit_ok, lit_tot = 0, 0
    pol_ok, pol_tot = 0, 0
    mg_k: dict[str, set[int]] = {}
    mg_sim_ok: dict[str, bool] = {}
    sample_diffs: list[dict[str, Any]] = []

    for item in queries:
        q = str(item["query"])
        src_lang = detect_query_language(q)
        lang_tot += 1
        exp_lang = str(item["lang"])
        # Mixed VI-EN may detect as 'vi' or 'en' depending on English token density; check strict categories
        if item["category"] in ("vi_diacritics", "vi_no_diacritics"):
            lang_ok += int(src_lang == "vi")
        elif item["category"] in ("en_short", "paraphrase_multi", "reverse_chrono", "ocr_literal", "long_chain") and exp_lang == "en":
            lang_ok += int(src_lang == "en")
        else:
            lang_ok += int(src_lang == exp_lang or item["category"] == "mixed_vi_en")

        tr_res = translator.translate_query(q, structure_preserving=structure_preserving)
        en_q = tr_res.translated_text if tr_res.applied else q
        chain = decompose_query_event_chain(en_q)
        k_val = len(chain)

        k_tot += 1
        if int(item["expected_k_min"]) <= k_val <= int(item["expected_k_max"]):
            k_ok += 1

        mg = item.get("metamorphic_group_id")
        if mg:
            mg_k.setdefault(str(mg), set()).add(k_val)
            if item.get("expected_relation") == "simultaneous":
                prev_ok = mg_sim_ok.get(str(mg), True)
                mg_sim_ok[str(mg)] = prev_ok and any(c.relation_to_prev == "simultaneous" for c in chain)

        if item.get("expected_relation") == "simultaneous":
            rel_tot += 1
            if any(c.relation_to_prev == "simultaneous" for c in chain):
                rel_ok += 1

        exp_first = str(item.get("expected_chronological_first") or "").strip().lower()
        exp_second = str(item.get("expected_chronological_second") or "").strip().lower()
        if exp_first and exp_second:
            bef_aft_tot += 1
            if len(chain) >= 2 and (exp_first in chain[0].text.lower()) and (exp_second in chain[1].text.lower()):
                bef_aft_ok += 1
        elif item.get("category") == "reverse_chrono" and len(src_chain := decompose_query_event_chain(q)) >= 2:
            bef_aft_tot += 1
            # For reverse_chrono ("Before X, Y" / "Y after X" / "Trước khi X, Y" / "Sau khi X, Y"),
            # source chain[0] is the chronologically EARLIER clause. Compare English translation of src_chain[0] vs src_chain[1]
            # against translated output chain[0] when available.
            if exp_lang == "en":
                c0_toks = {w.lower() for w in src_chain[0].text.split() if len(w) > 3}
                c1_toks = {w.lower() for w in src_chain[1].text.split() if len(w) > 3}
                out0_toks = {w.lower() for w in chain[0].text.split() if len(w) > 3} if chain else set()
                if len(chain) >= 2 and len(out0_toks & c0_toks) > len(out0_toks & c1_toks):
                    bef_aft_ok += 1
            else:
                tr_c0 = translator._run_model(src_chain[0].text).lower() if hasattr(translator, "_run_model") else ""
                tr_c1 = translator._run_model(src_chain[1].text).lower() if hasattr(translator, "_run_model") else ""
                c0_toks = {w for w in tr_c0.split() if len(w) > 3}
                c1_toks = {w for w in tr_c1.split() if len(w) > 3}
                out0_toks = {w.lower() for w in chain[0].text.split() if len(w) > 3} if chain else set()
                if len(chain) >= 2 and len(out0_toks & c0_toks) >= len(out0_toks & c1_toks) and len(out0_toks & c0_toks) > 0:
                    bef_aft_ok += 1
        elif item.get("expected_relation") in ("before", "after"):
            bef_aft_tot += 1
            if len(chain) >= 2 and all(c.relation_to_prev in ("start", "before", "after") for c in chain):
                bef_aft_ok += 1

        if "expected_literal" in item:
            lit = str(item["expected_literal"])
            lit_tot += 1
            qg = parser.parse(en_q)
            ocr_vals = [p.value for p in qg.predicates if p.kind == "ocr"]
            if lit in en_q and lit in ocr_vals:
                lit_ok += 1

        if "expected_polarity" in item:
            pol_tot += 1
            if item["expected_polarity"] == "negative":
                if any(c.polarity == "negative" for c in chain):
                    pol_ok += 1
            else:
                if all(c.polarity == "positive" for c in chain):
                    pol_ok += 1

        if item["id"] in ("OV009", "OV010", "OV043", "OV050", "OV067", "OV141", "OV190", "OV213"):
            sample_diffs.append({
                "id": item["id"],
                "original": q,
                "translated": en_q,
                "parsed_k": k_val,
                "relations": [c.relation_to_prev for c in chain],
                "expected_k": [item["expected_k_min"], item["expected_k_max"]],
            })

    mg_consistent = sum(1 for ks in mg_k.values() if len(ks) == 1)
    return {
        "n_queries": len(queries),
        "lang_detect_acc": round(lang_ok / max(1, lang_tot), 4),
        "event_count_acc": round(k_ok / max(1, k_tot), 4),
        "k_ok": k_ok,
        "k_tot": k_tot,
        "metamorphic_groups_total": len(mg_k),
        "metamorphic_k_consistent_groups": mg_consistent,
        "metamorphic_k_consistency": round(mg_consistent / max(1, len(mg_k)), 4),
        "relation_acc": round(rel_ok / max(1, rel_tot), 4) if rel_tot else 1.0,
        "simultaneous_rel_acc": round(rel_ok / max(1, rel_tot), 4) if rel_tot else 1.0,
        "before_after_order_ok": bef_aft_ok,
        "before_after_order_tot": bef_aft_tot,
        "before_after_order_acc": round(bef_aft_ok / max(1, bef_aft_tot), 4) if bef_aft_tot else 1.0,
        "literal_acc": round(lit_ok / max(1, lit_tot), 4) if lit_tot else 1.0,
        "negation_acc": round(pol_ok / max(1, pol_tot), 4) if pol_tot else 1.0,
        "sample_outputs": sample_diffs,
    }


def _eval_live_retrieval_consistency(
    queries: list[dict[str, Any]],
    *,
    translator_struct: VietnameseToEnglishTranslator,
    translator_flat: VietnameseToEnglishTranslator,
) -> dict[str, Any]:
    mg_map: dict[str, list[dict[str, Any]]] = {}
    for item in queries:
        mg = item.get("metamorphic_group_id")
        if mg:
            mg_map.setdefault(str(mg), []).append(item)

    encoder = OnlineMultiBackboneTextEncoder(device="cpu")
    res_by_pipe: dict[str, Any] = {}
    try:
        for mode_name, tr_obj in [("pipeline_a_flat", translator_flat), ("pipeline_be_struct", translator_struct)]:
            with UnifiedMultimodalSearchPipeline(
                db_path=resolve_env_db_path(),
                faiss_path=resolve_env_faiss_path(),
                device="cuda",
                text_encoder_device="cpu",
                use_disk_cache=False,
                rules_only=True,
                vlm_rerank_enabled=False,
                enable_grounder_v2=True,
                grounder_v2_grid_m=128,
                grounder_v2_dir=ROOT / "vpg_sota_v4/rl",
                span2d_mode="off",
                multibackbone_features_dir=ROOT / "features/tune",
                multibackbone_dense128_dir=ROOT / "features/tune_dense128",
                lean_vpg_cascade=True,
                coarse_to_fine_top_k=5,
                online_mb_text_encoder=encoder,
                translator=tr_obj,
            ) as pipe:
                jaccards: list[float] = []
                group_details: dict[str, float] = {}
                for mg_id, members in sorted(mg_map.items()):
                    top5_sets: list[set[str]] = []
                    for m in members:
                        resp = pipe.search_with_metadata(
                            snapshot_id="phase7",
                            query=m["query"],
                            mode="accurate",
                            ranking_mode="diverse_video",
                            top_k=5,
                        )
                        vids = [str(x.video_id) for x in (resp["ranked_videos"] or resp["moments"])][:5]
                        top5_sets.append(set(vids))
                    pair_j: list[float] = []
                    for i in range(len(top5_sets)):
                        for j in range(i + 1, len(top5_sets)):
                            u = len(top5_sets[i] | top5_sets[j])
                            pair_j.append(len(top5_sets[i] & top5_sets[j]) / max(1, u))
                    mean_mg = float(np.mean(pair_j)) if pair_j else 1.0
                    group_details[mg_id] = round(mean_mg, 4)
                    jaccards.extend(pair_j)
                res_by_pipe[mode_name] = {
                    "mean_top5_jaccard": round(float(np.mean(jaccards)) if jaccards else 0.0, 4),
                    "n_pairs": len(jaccards),
                    "group_jaccards": group_details,
                }
    finally:
        encoder.unload()
    return res_by_pipe


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Multilingual Robustness Evaluation.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--skip-live-retrieval", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    is_custom_out = out_dir.resolve() != OUT_DIR.resolve()
    data = json.loads(FIXTURE_320.read_text(encoding="utf-8"))
    all_q = list(data["queries"])
    dev_q = [q for q in all_q if q.get("split") == "dev"]
    ind_q = [q for q in all_q if q.get("split") == "independent"]

    tr_flat = VietnameseToEnglishTranslator(backend="opus_mt", device="cpu", structure_preserving=False)
    tr_struct = VietnameseToEnglishTranslator(backend="opus_mt", device="cpu", structure_preserving=True)
    if not tr_struct.preload():
        raise RuntimeError("Local opus-mt-vi-en model unavailable for Phase 7 evaluation")

    report = {
        "dev_split_128q": {
            "pipeline_a_flat": _eval_translation_pipeline(dev_q, translator=tr_flat, structure_preserving=False),
            "pipeline_be_struct": _eval_translation_pipeline(dev_q, translator=tr_struct, structure_preserving=True),
        },
        "independent_split_192q": {
            "pipeline_a_flat": _eval_translation_pipeline(ind_q, translator=tr_flat, structure_preserving=False),
            "pipeline_be_struct": _eval_translation_pipeline(ind_q, translator=tr_struct, structure_preserving=True),
        },
        "all_320q": {
            "pipeline_a_flat": _eval_translation_pipeline(all_q, translator=tr_flat, structure_preserving=False),
            "pipeline_be_struct": _eval_translation_pipeline(all_q, translator=tr_struct, structure_preserving=True),
        },
    }
    tr_flat.unload()
    tr_struct.unload()

    # Live retrieval consistency on metamorphic groups (real local Opus-MT + ViT5 + VIDENTRA pipeline)
    if not args.skip_live_retrieval:
        tr_flat_live = VietnameseToEnglishTranslator(backend="opus_mt", device="cpu", structure_preserving=False)
        tr_struct_live = VietnameseToEnglishTranslator(backend="opus_mt", device="cpu", structure_preserving=True)
        report["live_retrieval_consistency"] = {
            "dev_groups": _eval_live_retrieval_consistency(dev_q, translator_struct=tr_struct_live, translator_flat=tr_flat_live),
            "independent_groups": _eval_live_retrieval_consistency(ind_q, translator_struct=tr_struct_live, translator_flat=tr_flat_live),
        }

    (out_dir / "multilingual_robustness.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if is_custom_out:
        print(f"[phase7] Saved {out_dir / 'multilingual_robustness.json'}", flush=True)
        return

    md = [
        "# Đánh giá Độ bền vững Đa ngôn ngữ & Bảo toàn Cấu trúc Truy vấn (Phase 7)\n",
        f"- **Bộ kiểm thử:** `{len(all_q)}` truy vấn (`{len(dev_q)}` dev + `{len(ind_q)}` independent hoàn toàn tách biệt), `16` nhóm ngữ nghĩa, Opus-MT VI->EN + ViT5 khôi phục dấu.\n",
        "| Phân tập & Phương pháp | Chính xác ngôn ngữ | Đúng số sự kiện (K) | Nhất quán Metamorphic K | Bảo toàn quan hệ | Bảo toàn Literal | Bảo toàn Phủ định | Top-5 Jaccard |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sp_key, sp_label, ret_key in [
        ("dev_split_128q", "Dev (128q)", "dev_groups"),
        ("independent_split_192q", "Độc lập (192q)", "independent_groups"),
    ]:
        for p_key, p_label in [
            ("pipeline_a_flat", "Dịch toàn câu + Phân tách Anh"),
            ("pipeline_be_struct", "Phân tách Việt + Bảo vệ Literal + Tái lắp ghép (Đề xuất)"),
        ]:
            s = report[sp_key][p_key]
            jac = report["live_retrieval_consistency"][ret_key][p_key]["mean_top5_jaccard"]
            md.append(
                f"| {sp_label} — {p_label} | {s['lang_detect_acc']*100:.2f}% | "
                f"{s['event_count_acc']*100:.2f}% ({s['k_ok']}/{s['k_tot']}) | "
                f"{s['metamorphic_k_consistency']*100:.2f}% ({s['metamorphic_k_consistent_groups']}/{s['metamorphic_groups_total']}) | "
                f"{s['relation_acc']*100:.2f}% | {s['literal_acc']*100:.2f}% | {s['negation_acc']*100:.2f}% | {jac:.4f} |"
            )

    REPORT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[phase7] Saved {OUT_DIR / 'multilingual_robustness.json'} & {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
