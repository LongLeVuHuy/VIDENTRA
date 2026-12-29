# Công Cụ Điều Phối, Vận Hành & Thực Nghiệm (`scripts/` & `experiments/`)

Toàn bộ `84/84` script của VIDENTRA được phân tách rõ ràng giữa:
- **Lệnh vận hành (`scripts/{prepare,train,evaluate,benchmark,maintenance}/`):** 31 script chuẩn hóa phục vụ chuẩn bị dữ liệu, huấn luyện, đánh giá, benchmark và kiểm toán.
- **Runner nghiên cứu (`experiments/{activitynet,ablations,diagnostics}/`):** 19 runner thực nghiệm theo dataset/giả thuyết/chẩn đoán.
- **Shim tương thích (`scripts/<name>.py`):** 50 shim chuyển tiếp mỏng đảm bảo `from scripts.<name> import ...` và `python scripts/<name>.py` tiếp tục hoạt động 100% (với `scripts/evaluate/` re-export `main` trong `__init__.py` để tránh đụng tên package).
- **Giữ nguyên tại `scripts/`:** 34 script gồm cloud workers (Modal/Kaggle), file có ràng buộc test đọc nguồn / monkeypatch trực tiếp (`offline_processor.py`, `audit_decoded_timeline.py`, `propose_timeline_repairs.py`, `benchmark_sse_concurrency.py`, `eval_live_query_gap.py`, `ablate_single_event_boundary_refine.py`), `5` script đang có sửa đổi sẵn (`M`) và `14` script untracked (`??`) của chủ repo.

> **Lưu ý kiến trúc:** Thư viện `src/videntra/` tuyệt đối không import ngược từ `scripts/` hay `experiments/` (khóa bằng `tests/test_architecture_invariants.py`).

---

## 1. Chuẩn bị Dữ liệu & Chỉ mục (`scripts/prepare/` — 11)

| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`prepare/prepare_activitynet_videocomp_splits.py`](prepare/prepare_activitynet_videocomp_splits.py) | `scripts/prepare_activitynet_videocomp_splits.py` | Khóa split `40/40/20` theo `source_group_id` kèm SHA-256 |
| [`prepare/extract_all_keyframes.py`](prepare/extract_all_keyframes.py) | `scripts/extract_all_keyframes.py` | Trích xuất keyframe PyAV presentation-order, kiểm tra JPEG và ghi atomic |
| [`prepare/rebuild_corpus_hybrid_adaptive.py`](prepare/rebuild_corpus_hybrid_adaptive.py) | `scripts/rebuild_corpus_hybrid_adaptive.py` | Tái trích xuất toàn corpus theo `hybrid_adaptive` & remap `OCR`/`ASR` |
| [`prepare/build_e5_text_index.py`](prepare/build_e5_text_index.py) | `scripts/build_e5_text_index.py` | Xây chỉ mục dense `multilingual-e5-small` (`384d`) cho `OCR`/`ASR`/narrations |
| [`prepare/build_offline_vlm_narrations.py`](prepare/build_offline_vlm_narrations.py) | `scripts/build_offline_vlm_narrations.py` | Sinh chỉ mục mô tả VLM ngoại tuyến lưới `2×2` chống ảo giác |
| [`prepare/backfill_local_asr.py`](prepare/backfill_local_asr.py) | `scripts/backfill_local_asr.py` | Sửa ASR lệch script (non-Latin drift) và backfill audio bằng `Faster-Whisper` |
| [`prepare/backfill_local_dense128.py`](prepare/backfill_local_dense128.py) | `scripts/backfill_local_dense128.py` | Trích bổ sung shard `dense128` 3-BB cục bộ trên RTX 3060 6GB |
| [`prepare/extract_train_clean_ext_local.py`](prepare/extract_train_clean_ext_local.py) | `scripts/extract_train_clean_ext_local.py` | Trích đặc trưng 3-BB cục bộ cho `train_clean_ext` (Zero Leakage) |
| [`prepare/prewarm_llm_query_cache.py`](prepare/prewarm_llm_query_cache.py) | `scripts/prewarm_llm_query_cache.py` | Tiền tính cache phân rã `QueryGraph` cho `Qwen2.5-1.5B` |
| [`prepare/package_kaggle_inputs.py`](prepare/package_kaggle_inputs.py) | `scripts/package_kaggle_inputs.py` | Đóng gói keyframes & query đẩy lên Kaggle GPU |
| [`prepare/prepare_clip_vp_kaggle_bundle.py`](prepare/prepare_clip_vp_kaggle_bundle.py) | `scripts/prepare_clip_vp_kaggle_bundle.py` | Đóng gói bundle `VideoPrism-LvT-B` an toàn cho inference trên Kaggle |

## 2. Huấn luyện (`scripts/train/` — 4)

| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`train/train_vpg_transformer.py`](train/train_vpg_transformer.py) | `scripts/train_vpg_transformer.py` | Huấn luyện `CrossModalVPGTransformer` (`vpg_sota_v3`, `v4/rl`, `v5`) |
| [`train/train_fast_rerankers.py`](train/train_fast_rerankers.py) | `scripts/train_fast_rerankers.py` | Huấn luyện `LightGBM LambdaRank` (3-BB / 1-BB) & `CrossVideoSetReranker` |
| [`train/train_cross_space_text_projector.py`](train/train_cross_space_text_projector.py) | `scripts/train_cross_space_text_projector.py` | Huấn luyện `CrossSpaceTextProjector` (`sig400` → `pe_l` / `pe_bigg`) |
| [`train/train_selective_relocalization_models.py`](train/train_selective_relocalization_models.py) | `scripts/train_selective_relocalization_models.py` | Huấn luyện `EventUncertaintyEstimator` & `CandidateSpanQualityScorer` trên `train_clean` |

## 3. Đánh giá (`scripts/evaluate/` — 5)

| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`evaluate/evaluate.py`](evaluate/evaluate.py) | `scripts/evaluate.py` (`scripts.evaluate:main`) | Evaluator độc lập đọc JSONL dự đoán và ground truth |
| [`evaluate/eval_full_groundtruth_comparison.py`](evaluate/eval_full_groundtruth_comparison.py) | `scripts/eval_full_groundtruth_comparison.py` | Đánh giá read-only toàn bộ `1,199q / 4,877` events (`SHA-256` verified) |
| [`evaluate/eval_open_vocab_functional_qa.py`](evaluate/eval_open_vocab_functional_qa.py) | `scripts/eval_open_vocab_functional_qa.py` | Kiểm thử chức năng truy vấn live open-vocab & tiếng Việt |
| [`evaluate/eval_phase6_abstention.py`](evaluate/eval_phase6_abstention.py) | `scripts/eval_phase6_abstention.py` | Hiệu chuẩn độ tin cậy bằng chứng & phát hiện no-answer |
| [`evaluate/eval_multiscale_vpg.py`](evaluate/eval_multiscale_vpg.py) | `scripts/eval_multiscale_vpg.py` | Đánh giá `H-CORE-3` (`OrderDebiasedVPGTransformer`) trên `Tune 200q` |

## 4. Benchmark & Profiling (`scripts/benchmark/` — 7)

| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`benchmark/benchmark_local_unified.py`](benchmark/benchmark_local_unified.py) | `scripts/benchmark_local_unified.py` | Benchmark E2E Unified Pipeline trên RTX 3060 6GB |
| [`benchmark/run_validation_benchmark.py`](benchmark/run_validation_benchmark.py) | `scripts/run_validation_benchmark.py` | Runner benchmark chuẩn trên các split validation |
| [`benchmark/benchmark_keyframe_strategies.py`](benchmark/benchmark_keyframe_strategies.py) | `scripts/benchmark_keyframe_strategies.py` | Benchmark 3 tầng so sánh 5 chiến lược chọn keyframe |
| [`benchmark/benchmark_vlm_free_reranking.py`](benchmark/benchmark_vlm_free_reranking.py) | `scripts/benchmark_vlm_free_reranking.py` | Benchmark VLM-free reranking & Rocchio/MMR |
| [`benchmark/benchmark_vi_translation.py`](benchmark/benchmark_vi_translation.py) | `scripts/benchmark_vi_translation.py` | Benchmark dịch `VI→EN` (`Opus-MT`, `Qwen2.5-1.5B NF4`, `VinAI v2`) |
| [`benchmark/profile_text_encoder.py`](benchmark/profile_text_encoder.py) | `scripts/profile_text_encoder.py` | Đo throughput & latency text encoder trên truy vấn tổng hợp |
| [`benchmark/profile_pipeline_stages.py`](benchmark/profile_pipeline_stages.py) | `scripts/profile_pipeline_stages.py` | Profile latency, RAM & VRAM theo từng stage |

## 5. Kiểm toán & Bảo trì (`scripts/maintenance/` — 4)

| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`maintenance/verify_asset_roots.py`](maintenance/verify_asset_roots.py) | `scripts/verify_asset_roots.py` | Kiểm tra tính hợp lệ media trong `asset_roots.json` |
| [`maintenance/audit_timeline_dependencies.py`](maintenance/audit_timeline_dependencies.py) | `scripts/audit_timeline_dependencies.py` | Kiểm toán phụ thuộc decode/timeline (`PyAV`, `FFmpeg`) |
| [`maintenance/audit_kaggle_provenance.py`](maintenance/audit_kaggle_provenance.py) | `scripts/audit_kaggle_provenance.py` | Đối soát hash, row mapping và time base artifact Kaggle |
| [`maintenance/export_to_aic_format.py`](maintenance/export_to_aic_format.py) | `scripts/export_to_aic_format.py` | Xuất chỉ mục sang định dạng cuộc thi AIC |

## 6. Runner Nghiên cứu (`experiments/` — 19)

| Nhóm | Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- | :--- |
| `activitynet` | [`../experiments/activitynet/run_activitynet_videocomp_pipeline.py`](../experiments/activitynet/run_activitynet_videocomp_pipeline.py) | `scripts/run_activitynet_videocomp_pipeline.py` | Điều phối chuẩn `40/40/20` Zero Leakage ActivityNet & VideoComp |
| `activitynet` | [`../experiments/activitynet/run_activitynet_grounder_upgrade.py`](../experiments/activitynet/run_activitynet_grounder_upgrade.py) | `scripts/run_activitynet_grounder_upgrade.py` | Xây manifest `train_clean`, trích feature & train `Grounder v2` |
| `activitynet` | [`../experiments/activitynet/capture_msr_candidate_pools.py`](../experiments/activitynet/capture_msr_candidate_pools.py) | `scripts/capture_msr_candidate_pools.py` | Capture candidate pool cho replay `VideoPrism` |
| `activitynet` | [`../experiments/activitynet/compare_msr_runs.py`](../experiments/activitynet/compare_msr_runs.py) | `scripts/compare_msr_runs.py` | So sánh paired bootstrap các run replay |
| `activitynet` | [`../experiments/activitynet/run_clip_vp_replay.py`](../experiments/activitynet/run_clip_vp_replay.py) | `scripts/run_clip_vp_replay.py` | Replay CPU cho `A5` / Clip-Reserve / `VideoPrism` |
| `ablations` | [`../experiments/ablations/ablate_h1_multiscale_fusion.py`](../experiments/ablations/ablate_h1_multiscale_fusion.py) | `scripts/ablate_h1_multiscale_fusion.py` | Ablation H1 multi-scale `48f + 128f` fusion |
| `ablations` | [`../experiments/ablations/evaluate_multimodal_ablations.py`](../experiments/ablations/evaluate_multimodal_ablations.py) | `scripts/evaluate_multimodal_ablations.py` | Ablation đa phương thức (Visual + OCR + ASR) |
| `ablations` | [`../experiments/ablations/run_phase9_ablations.py`](../experiments/ablations/run_phase9_ablations.py) | `scripts/run_phase9_ablations.py` | Ablations Phase 9/10 (`A0–A9`) trên `Tune 200q` |
| `ablations` | [`../experiments/ablations/eval_hcore1_hubcal_softdrop.py`](../experiments/ablations/eval_hcore1_hubcal_softdrop.py) | `scripts/eval_hcore1_hubcal_softdrop.py` | Ablation `H-CORE-1` (`D1-1b` HubCal-SoftDrop) |
| `ablations` | [`../experiments/ablations/eval_hcore2_calibrated_afg.py`](../experiments/ablations/eval_hcore2_calibrated_afg.py) | `scripts/eval_hcore2_calibrated_afg.py` | Ablation `H-CORE-2` (`Gq-Lite` + `Calibrated-AFG`) |
| `ablations` | [`../experiments/ablations/eval_hcore6_fixed_proposal_ablation.py`](../experiments/ablations/eval_hcore6_fixed_proposal_ablation.py) | `scripts/eval_hcore6_fixed_proposal_ablation.py` | Ablation cố định proposal 3 trụ (`H-CORE-6/7`) |
| `ablations` | [`../experiments/ablations/eval_hcore7_complementary_fusion.py`](../experiments/ablations/eval_hcore7_complementary_fusion.py) | `scripts/eval_hcore7_complementary_fusion.py` | Fusion bổ trợ `V5 + H-CORE-4b + D1-1b` |
| `diagnostics` | [`../experiments/diagnostics/analyze_full_chain_root_causes.py`](../experiments/diagnostics/analyze_full_chain_root_causes.py) | `scripts/analyze_full_chain_root_causes.py` | Phân tích nguyên nhân gốc full-chain trên `Tune 200q` |
| `diagnostics` | [`../experiments/diagnostics/diagnose_chain_buckets.py`](../experiments/diagnostics/diagnose_chain_buckets.py) | `scripts/diagnose_chain_buckets.py` | Taxonomy lỗi theo độ dài chuỗi (`K=3/4/5+`) |
| `diagnostics` | [`../experiments/diagnostics/diagnose_core_bottlenecks.py`](../experiments/diagnostics/diagnose_core_bottlenecks.py) | `scripts/diagnose_core_bottlenecks.py` | Chẩn đoán nút thắt lõi (CPU-only, Zero-Leakage) |
| `diagnostics` | [`../experiments/diagnostics/diagnose_entity_state_errors.py`](../experiments/diagnostics/diagnose_entity_state_errors.py) | `scripts/diagnose_entity_state_errors.py` | Kiểm toán nhất quán thực thể & trạng thái `Pre→Post` |
| `diagnostics` | [`../experiments/diagnostics/diagnose_v3_abcd.py`](../experiments/diagnostics/diagnose_v3_abcd.py) | `scripts/diagnose_v3_abcd.py` | Chẩn đoán lỗi A / B1 / B2 / C / D |
| `diagnostics` | [`../experiments/diagnostics/diagnose_v4_full_chain.py`](../experiments/diagnostics/diagnose_v4_full_chain.py) | `scripts/diagnose_v4_full_chain.py` | Chẩn đoán full-grid Oracle Grounder v4 |
| `diagnostics` | [`../experiments/diagnostics/profile_deferred_768d_ab.py`](../experiments/diagnostics/profile_deferred_768d_ab.py) | `scripts/profile_deferred_768d_ab.py` | Profile A/B hoãn mã hóa 768d |

## 7. Giữ nguyên tại `scripts/` — Hạ tầng, Ràng buộc Test & Cloud Workers (15)

| Script | Lý do giữ tại chỗ & Vai trò |
| :--- | :--- |
| [`modal_app_functions.py`](modal_app_functions.py) | Mount remote `/root/scripts` trên Modal; chứa `build_modal_app()` (đã gỡ cycle) |
| [`modal_videntra_worker.py`](modal_videntra_worker.py) | Worker GPU/CPU Modal `L4`/`L40S` (độc lập, không còn import `modal_app_functions`) |
| [`kaggle_multimodal_offline_worker.py`](kaggle_multimodal_offline_worker.py) | Bundle GPU Kaggle (OCR/ASR/Florence-2/embeddings) |
| [`kaggle_videoprism_worker.py`](kaggle_videoprism_worker.py) | Bundle Kaggle `VideoPrism-LvT-B` |
| [`ingest_kaggle_offline_results.py`](ingest_kaggle_offline_results.py) | Nạp kết quả Kaggle vào SQLite/FAISS (nhiều test import trực tiếp) |
| [`offline_processor.py`](offline_processor.py) | `tests/indexing/test_offline_processor_safety.py` đọc trực tiếp đường dẫn nguồn |
| [`audit_decoded_timeline.py`](audit_decoded_timeline.py) | Test monkeypatch `scripts.audit_decoded_timeline.av.open` |
| [`propose_timeline_repairs.py`](propose_timeline_repairs.py) | Test monkeypatch `scripts.propose_timeline_repairs.av.open` |
| [`benchmark_sse_concurrency.py`](benchmark_sse_concurrency.py) | `tests/scripts/test_benchmark_receipts.py` đọc trực tiếp đường dẫn |
| [`eval_live_query_gap.py`](eval_live_query_gap.py) | `tests/scripts/test_benchmark_receipts.py` đọc trực tiếp đường dẫn |
| [`ablate_single_event_boundary_refine.py`](ablate_single_event_boundary_refine.py) | `tests/scripts/test_benchmark_receipts.py` đọc trực tiếp đường dẫn |
| [`train_ltr_ranker_cv.py`](train_ltr_ranker_cv.py) | Huấn luyện 32d Monotonic LightGBM (nhiều test import trực tiếp) |
| [`train_multiscale_vpg.py`](train_multiscale_vpg.py) | Huấn luyện `H-CORE-3..8` (giữ cùng `train_tvr_vcmr_v4.py` / `run_tvr_h6_continuation.py` để tránh xáo trộn phụ thuộc untracked) |
| [`train_tvr_vcmr_v4.py`](train_tvr_vcmr_v4.py) | Huấn luyện Track 2 `VIDENTRA-VCMR-TVR v4` (phụ thuộc module `videntra.benchmarks.tvr` đang untracked) |
| [`run_tvr_h6_continuation.py`](run_tvr_h6_continuation.py) | Điều phối continuation `H-TVR-6` (phụ thuộc module `videntra.benchmarks.tvr` đang untracked) |

## 8. Giữ nguyên tại `scripts/` — Đang sửa sẵn (`M`) hoặc Untracked (`??`) của chủ repo (19)

**Đang sửa sẵn trước refactor (`M`, 5):** `eval_multilingual_robustness.py`, `eval_phase8_evidence_reliability.py`, `eval_vpg_v5_e2e.py`, `run_adaptive_grounding_experiments.py`, `run_corrected_relocalization_ablation.py`.

**Untracked có sẵn (`??`, 14):** `benchmark_hardware_optimizations.py`, `eval_tvr_vcmr_v4_final.py`, `eval_vprg_benchmark.py`, `eval_vprg_dev.py`, `extract_vprg_pel_features.py`, `run_main_tune_h2_local_peak_gate.py`, `run_main_tune_wave2_diagnostic.py`, `run_track_d_hw_parity.py`, `run_tvr_dev_wave2_ablations.py`, `run_tvr_r2_h2_postprocess.py`, `run_vprg_dev_wave2_ablations.py`, `run_vprg_h4_peakwin4.py`, `train_tvr_vcmr_v3.py`, `train_tvr_vr_v3.py`.
