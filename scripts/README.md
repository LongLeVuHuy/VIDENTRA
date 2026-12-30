# Công Cụ Điều Phối, Vận Hành & Thực Nghiệm (`scripts/` & `experiments/`)

Sau đợt tái cấu trúc **P7–P12** (30/12/2026), toàn bộ `84/84` script của VIDENTRA được phân tách rõ ràng:
- **Lệnh vận hành (`scripts/{prepare,train,evaluate,benchmark,maintenance}/`):** **42** script chuẩn hóa (`prepare`: 12, `train`: 6, `evaluate`: 9, `benchmark`: 9, `maintenance`: 6).
- **Runner nghiên cứu (`experiments/{activitynet,tvr,vprg,ablations,diagnostics}/`):** **35** runner thực nghiệm (`activitynet`: 5, `tvr`: 7, `vprg`: 3, `ablations`: 11, `diagnostics`: 9).
- **Shim tương thích (`scripts/<name>.py`):** **77** shim chuyển tiếp mỏng (`_TARGET = "..."`, `runpy.run_module` / `importlib.import_module`) đảm bảo `from scripts.<name> import ...` và `python scripts/<name>.py` tiếp tục hoạt động 100% (kiểm khóa tại [`tests/scripts/test_entrypoint_parity.py`](../tests/scripts/test_entrypoint_parity.py)).
- **Giữ tại `scripts/` gốc (`7` ngoại lệ được khóa cứng):** locked SHA-256, worker cloud Modal/Kaggle và `offline_processor.py` (khóa tại `test_scripts_root_only_contains_shims_and_allowed_exceptions` trong [`tests/test_architecture_invariants.py`](../tests/test_architecture_invariants.py)).

> **Lưu ý kiến trúc:** Thư viện `src/videntra/` tuyệt đối không import ngược từ `scripts/` hay `experiments/`, không có vòng import, và mọi cạnh giữa script/runner ngoài 16 ngoại lệ bắt buộc đều bị chặn bởi [`tests/test_architecture_invariants.py`](../tests/test_architecture_invariants.py).

---

## 1. Chuẩn bị Dữ liệu & Chỉ mục (`scripts/prepare/` — 12)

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
| [`prepare/ingest_kaggle_offline_results.py`](prepare/ingest_kaggle_offline_results.py) | `scripts/ingest_kaggle_offline_results.py` | Nạp kết quả OCR/ASR/P85 từ Kaggle vào SQLite/FAISS *(chuyển ở P10)* |

## 2. Huấn luyện (`scripts/train/` — 6)

| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`train/train_vpg_transformer.py`](train/train_vpg_transformer.py) | `scripts/train_vpg_transformer.py` | Huấn luyện `CrossModalVPGTransformer` (`vpg_sota_v3`, `v4/rl`, `v5`) |
| [`train/train_fast_rerankers.py`](train/train_fast_rerankers.py) | `scripts/train_fast_rerankers.py` | Huấn luyện `LightGBM LambdaRank` (3-BB / 1-BB) & `CrossVideoSetReranker` |
| [`train/train_cross_space_text_projector.py`](train/train_cross_space_text_projector.py) | `scripts/train_cross_space_text_projector.py` | Huấn luyện `CrossSpaceTextProjector` (`sig400` → `pe_l` / `pe_bigg`) |
| [`train/train_selective_relocalization_models.py`](train/train_selective_relocalization_models.py) | `scripts/train_selective_relocalization_models.py` | Huấn luyện `EventUncertaintyEstimator` & `CandidateSpanQualityScorer` trên `train_clean` |
| [`train/train_ltr_ranker_cv.py`](train/train_ltr_ranker_cv.py) | `scripts/train_ltr_ranker_cv.py` | Huấn luyện 32d Monotonic LightGBM với GroupKFold CV *(chuyển ở P10)* |
| [`train/train_multiscale_vpg.py`](train/train_multiscale_vpg.py) | `scripts/train_multiscale_vpg.py` | Huấn luyện các mô hình `H-CORE-3..8` *(chuyển ở P10)* |

## 3. Đánh giá (`scripts/evaluate/` — 9)

| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`evaluate/evaluate.py`](evaluate/evaluate.py) | `scripts/evaluate.py` (`scripts.evaluate:main`) | Evaluator độc lập đọc JSONL dự đoán và ground truth |
| [`evaluate/eval_full_groundtruth_comparison.py`](evaluate/eval_full_groundtruth_comparison.py) | `scripts/eval_full_groundtruth_comparison.py` | Đánh giá read-only toàn bộ `1,199q / 4,877` events (`SHA-256` verified) |
| [`evaluate/eval_open_vocab_functional_qa.py`](evaluate/eval_open_vocab_functional_qa.py) | `scripts/eval_open_vocab_functional_qa.py` | Kiểm thử chức năng truy vấn live open-vocab & tiếng Việt |
| [`evaluate/eval_phase6_abstention.py`](evaluate/eval_phase6_abstention.py) | `scripts/eval_phase6_abstention.py` | Hiệu chuẩn độ tin cậy bằng chứng & phát hiện no-answer |
| [`evaluate/eval_multiscale_vpg.py`](evaluate/eval_multiscale_vpg.py) | `scripts/eval_multiscale_vpg.py` | Đánh giá `H-CORE-3` (`OrderDebiasedVPGTransformer`) trên `Tune 200q` |
| [`evaluate/eval_live_query_gap.py`](evaluate/eval_live_query_gap.py) | `scripts/eval_live_query_gap.py` | Đo khoảng cách giữa truy vấn live và offline *(chuyển ở P10)* |
| [`evaluate/eval_multilingual_robustness.py`](evaluate/eval_multilingual_robustness.py) | `scripts/eval_multilingual_robustness.py` | Đánh giá độ bền vững đa ngôn ngữ & dịch `VI→EN` *(chuyển ở P10)* |
| [`evaluate/eval_phase8_evidence_reliability.py`](evaluate/eval_phase8_evidence_reliability.py) | `scripts/eval_phase8_evidence_reliability.py` | Đánh giá độ tin cậy bằng chứng Phase 8 & hard negatives *(chuyển ở P10)* |
| [`evaluate/eval_vpg_v5_e2e.py`](evaluate/eval_vpg_v5_e2e.py) | `scripts/eval_vpg_v5_e2e.py` | Đánh giá end-to-end `VPG v5` *(chuyển ở P10)* |

## 4. Benchmark & Profiling (`scripts/benchmark/` — 9)

| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`benchmark/benchmark_local_unified.py`](benchmark/benchmark_local_unified.py) | `scripts/benchmark_local_unified.py` | Benchmark E2E Unified Pipeline trên RTX 3060 6GB |
| [`benchmark/run_validation_benchmark.py`](benchmark/run_validation_benchmark.py) | `scripts/run_validation_benchmark.py` | Runner benchmark chuẩn trên các split validation |
| [`benchmark/benchmark_keyframe_strategies.py`](benchmark/benchmark_keyframe_strategies.py) | `scripts/benchmark_keyframe_strategies.py` | Benchmark 3 tầng so sánh 5 chiến lược chọn keyframe |
| [`benchmark/benchmark_vlm_free_reranking.py`](benchmark/benchmark_vlm_free_reranking.py) | `scripts/benchmark_vlm_free_reranking.py` | Benchmark VLM-free reranking & Rocchio/MMR |
| [`benchmark/benchmark_vi_translation.py`](benchmark/benchmark_vi_translation.py) | `scripts/benchmark_vi_translation.py` | Benchmark dịch `VI→EN` (`Opus-MT`, `Qwen2.5-1.5B NF4`, `VinAI v2`) |
| [`benchmark/profile_text_encoder.py`](benchmark/profile_text_encoder.py) | `scripts/profile_text_encoder.py` | Đo throughput & latency text encoder trên truy vấn tổng hợp |
| [`benchmark/profile_pipeline_stages.py`](benchmark/profile_pipeline_stages.py) | `scripts/profile_pipeline_stages.py` | Profile latency, RAM & VRAM theo từng stage |
| [`benchmark/benchmark_hardware_optimizations.py`](benchmark/benchmark_hardware_optimizations.py) | `scripts/benchmark_hardware_optimizations.py` | Microbenchmark tối ưu phần cứng cục bộ *(chuyển ở P10)* |
| [`benchmark/benchmark_sse_concurrency.py`](benchmark/benchmark_sse_concurrency.py) | `scripts/benchmark_sse_concurrency.py` | Benchmark đồng thời hàng đợi SSE *(chuyển ở P10)* |

## 5. Kiểm toán & Bảo trì (`scripts/maintenance/` — 6)

| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`maintenance/verify_asset_roots.py`](maintenance/verify_asset_roots.py) | `scripts/verify_asset_roots.py` | Kiểm tra tính hợp lệ media trong `asset_roots.json` |
| [`maintenance/audit_timeline_dependencies.py`](maintenance/audit_timeline_dependencies.py) | `scripts/audit_timeline_dependencies.py` | Kiểm toán phụ thuộc decode/timeline (`PyAV`, `FFmpeg`) |
| [`maintenance/audit_kaggle_provenance.py`](maintenance/audit_kaggle_provenance.py) | `scripts/audit_kaggle_provenance.py` | Đối soát hash, row mapping và time base artifact Kaggle |
| [`maintenance/export_to_aic_format.py`](maintenance/export_to_aic_format.py) | `scripts/export_to_aic_format.py` | Xuất chỉ mục sang định dạng cuộc thi AIC |
| [`maintenance/audit_decoded_timeline.py`](maintenance/audit_decoded_timeline.py) | `scripts/audit_decoded_timeline.py` | Kiểm toán PTS/presentation-order khi decode PyAV *(chuyển ở P10)* |
| [`maintenance/propose_timeline_repairs.py`](maintenance/propose_timeline_repairs.py) | `scripts/propose_timeline_repairs.py` | Đề xuất sửa lỗi timeline/PTS *(chuyển ở P10)* |

## 6. Runner Nghiên cứu (`experiments/` — 35)

### `experiments/activitynet/` (5)
| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`../experiments/activitynet/run_activitynet_videocomp_pipeline.py`](../experiments/activitynet/run_activitynet_videocomp_pipeline.py) | `scripts/run_activitynet_videocomp_pipeline.py` | Điều phối chuẩn `40/40/20` Zero Leakage ActivityNet & VideoComp |
| [`../experiments/activitynet/run_activitynet_grounder_upgrade.py`](../experiments/activitynet/run_activitynet_grounder_upgrade.py) | `scripts/run_activitynet_grounder_upgrade.py` | Xây manifest `train_clean`, trích feature & train `Grounder v2` |
| [`../experiments/activitynet/capture_msr_candidate_pools.py`](../experiments/activitynet/capture_msr_candidate_pools.py) | `scripts/capture_msr_candidate_pools.py` | Capture candidate pool cho replay `VideoPrism` |
| [`../experiments/activitynet/compare_msr_runs.py`](../experiments/activitynet/compare_msr_runs.py) | `scripts/compare_msr_runs.py` | So sánh paired bootstrap các run replay |
| [`../experiments/activitynet/run_clip_vp_replay.py`](../experiments/activitynet/run_clip_vp_replay.py) | `scripts/run_clip_vp_replay.py` | Replay CPU cho `A5` / Clip-Reserve / `VideoPrism` |

### `experiments/tvr/` (7 — chuyển ở P10)
| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`../experiments/tvr/eval_tvr_vcmr_v4_final.py`](../experiments/tvr/eval_tvr_vcmr_v4_final.py) | `scripts/eval_tvr_vcmr_v4_final.py` | Đánh giá khóa, ensemble & bootstrap TVR VCMR v4 |
| [`../experiments/tvr/run_tvr_dev_wave2_ablations.py`](../experiments/tvr/run_tvr_dev_wave2_ablations.py) | `scripts/run_tvr_dev_wave2_ablations.py` | Ablation Wave 2 trên TVR Dev |
| [`../experiments/tvr/run_tvr_h6_continuation.py`](../experiments/tvr/run_tvr_h6_continuation.py) | `scripts/run_tvr_h6_continuation.py` | Điều phối continuation `H-TVR-6` kèm stall watchdog |
| [`../experiments/tvr/run_tvr_r2_h2_postprocess.py`](../experiments/tvr/run_tvr_r2_h2_postprocess.py) | `scripts/run_tvr_r2_h2_postprocess.py` | Postprocess offline TVR `R2/H2` |
| [`../experiments/tvr/train_tvr_vcmr_v3.py`](../experiments/tvr/train_tvr_vcmr_v3.py) | `scripts/train_tvr_vcmr_v3.py` | Huấn luyện `TVR VCMR v3` |
| [`../experiments/tvr/train_tvr_vcmr_v4.py`](../experiments/tvr/train_tvr_vcmr_v4.py) | `scripts/train_tvr_vcmr_v4.py` | Huấn luyện `TVR VCMR v4` có resume & checksum |
| [`../experiments/tvr/train_tvr_vr_v3.py`](../experiments/tvr/train_tvr_vr_v3.py) | `scripts/train_tvr_vr_v3.py` | Huấn luyện `TVR VR v3` |

### `experiments/vprg/` (3 — chuyển ở P10)
| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`../experiments/vprg/eval_vprg_dev.py`](../experiments/vprg/eval_vprg_dev.py) | `scripts/eval_vprg_dev.py` | Đánh giá VPRG Dev kèm cache provenance `v2.0.0` |
| [`../experiments/vprg/run_vprg_dev_wave2_ablations.py`](../experiments/vprg/run_vprg_dev_wave2_ablations.py) | `scripts/run_vprg_dev_wave2_ablations.py` | Ablation Wave 2A VPRG Dev (`H-VPRG-1..3`) |
| [`../experiments/vprg/run_vprg_h4_peakwin4.py`](../experiments/vprg/run_vprg_h4_peakwin4.py) | `scripts/run_vprg_h4_peakwin4.py` | Thực nghiệm `H-VPRG-4` (`peak_window_radius=4`) |

### `experiments/ablations/` (11)
| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`../experiments/ablations/ablate_h1_multiscale_fusion.py`](../experiments/ablations/ablate_h1_multiscale_fusion.py) | `scripts/ablate_h1_multiscale_fusion.py` | Ablation H1 multi-scale `48f + 128f` fusion |
| [`../experiments/ablations/evaluate_multimodal_ablations.py`](../experiments/ablations/evaluate_multimodal_ablations.py) | `scripts/evaluate_multimodal_ablations.py` | Ablation đa phương thức (Visual + OCR + ASR) |
| [`../experiments/ablations/run_phase9_ablations.py`](../experiments/ablations/run_phase9_ablations.py) | `scripts/run_phase9_ablations.py` | Ablations Phase 9/10 (`A0–A9`) trên `Tune 200q` |
| [`../experiments/ablations/eval_hcore1_hubcal_softdrop.py`](../experiments/ablations/eval_hcore1_hubcal_softdrop.py) | `scripts/eval_hcore1_hubcal_softdrop.py` | Ablation `H-CORE-1` (`D1-1b` HubCal-SoftDrop) |
| [`../experiments/ablations/eval_hcore2_calibrated_afg.py`](../experiments/ablations/eval_hcore2_calibrated_afg.py) | `scripts/eval_hcore2_calibrated_afg.py` | Ablation `H-CORE-2` (`Gq-Lite` + `Calibrated-AFG`) |
| [`../experiments/ablations/eval_hcore6_fixed_proposal_ablation.py`](../experiments/ablations/eval_hcore6_fixed_proposal_ablation.py) | `scripts/eval_hcore6_fixed_proposal_ablation.py` | Ablation cố định proposal 3 trụ (`H-CORE-6/7`) |
| [`../experiments/ablations/eval_hcore7_complementary_fusion.py`](../experiments/ablations/eval_hcore7_complementary_fusion.py) | `scripts/eval_hcore7_complementary_fusion.py` | Fusion bổ trợ `V5 + H-CORE-4b + D1-1b` |
| [`../experiments/ablations/ablate_single_event_boundary_refine.py`](../experiments/ablations/ablate_single_event_boundary_refine.py) | `scripts/ablate_single_event_boundary_refine.py` | Ablation tinh chỉnh biên đơn sự kiện *(chuyển ở P10)* |
| [`../experiments/ablations/run_adaptive_grounding_experiments.py`](../experiments/ablations/run_adaptive_grounding_experiments.py) | `scripts/run_adaptive_grounding_experiments.py` | Thực nghiệm grounding thích nghi *(chuyển ở P10)* |
| [`../experiments/ablations/run_corrected_relocalization_ablation.py`](../experiments/ablations/run_corrected_relocalization_ablation.py) | `scripts/run_corrected_relocalization_ablation.py` | Ablation tái định vị chọn lọc *(chuyển ở P10)* |
| [`../experiments/ablations/run_main_tune_h2_local_peak_gate.py`](../experiments/ablations/run_main_tune_h2_local_peak_gate.py) | `scripts/run_main_tune_h2_local_peak_gate.py` | Ablation H2 local peak gate trên `Tune` *(chuyển ở P10)* |

### `experiments/diagnostics/` (9)
| Đường dẫn chuẩn | Shim cũ | Mục đích |
| :--- | :--- | :--- |
| [`../experiments/diagnostics/analyze_full_chain_root_causes.py`](../experiments/diagnostics/analyze_full_chain_root_causes.py) | `scripts/analyze_full_chain_root_causes.py` | Phân tích nguyên nhân gốc full-chain trên `Tune 200q` |
| [`../experiments/diagnostics/diagnose_chain_buckets.py`](../experiments/diagnostics/diagnose_chain_buckets.py) | `scripts/diagnose_chain_buckets.py` | Taxonomy lỗi theo độ dài chuỗi (`K=3/4/5+`) |
| [`../experiments/diagnostics/diagnose_core_bottlenecks.py`](../experiments/diagnostics/diagnose_core_bottlenecks.py) | `scripts/diagnose_core_bottlenecks.py` | Chẩn đoán nút thắt lõi (CPU-only, Zero-Leakage) |
| [`../experiments/diagnostics/diagnose_entity_state_errors.py`](../experiments/diagnostics/diagnose_entity_state_errors.py) | `scripts/diagnose_entity_state_errors.py` | Kiểm toán nhất quán thực thể & trạng thái `Pre→Post` |
| [`../experiments/diagnostics/diagnose_v3_abcd.py`](../experiments/diagnostics/diagnose_v3_abcd.py) | `scripts/diagnose_v3_abcd.py` | Chẩn đoán lỗi A / B1 / B2 / C / D |
| [`../experiments/diagnostics/diagnose_v4_full_chain.py`](../experiments/diagnostics/diagnose_v4_full_chain.py) | `scripts/diagnose_v4_full_chain.py` | Chẩn đoán full-grid Oracle Grounder v4 |
| [`../experiments/diagnostics/profile_deferred_768d_ab.py`](../experiments/diagnostics/profile_deferred_768d_ab.py) | `scripts/profile_deferred_768d_ab.py` | Profile A/B hoãn mã hóa 768d |
| [`../experiments/diagnostics/run_main_tune_wave2_diagnostic.py`](../experiments/diagnostics/run_main_tune_wave2_diagnostic.py) | `scripts/run_main_tune_wave2_diagnostic.py` | Chẩn đoán Wave 2 trên `Tune` *(chuyển ở P10)* |
| [`../experiments/diagnostics/run_track_d_hw_parity.py`](../experiments/diagnostics/run_track_d_hw_parity.py) | `scripts/run_track_d_hw_parity.py` | Kiểm tra tương đương phần cứng Track D *(chuyển ở P10)* |

## 7. Giữ nguyên tại `scripts/` gốc — 7 Ngoại lệ Bắt buộc

| Script | Lý do giữ nguyên |
| :--- | :--- |
| [`eval_vprg_benchmark.py`](eval_vprg_benchmark.py) | Khóa **SHA-256** (`a849b5b8e000b26abf585d80081f074609ca175722ac9d43ec43f572578c0972`); không sửa nội dung hoặc xuống dòng |
| [`extract_vprg_pel_features.py`](extract_vprg_pel_features.py) | Khóa **SHA-256** (`bfcf324c24753137f66edc1d87d5ed3246a88037bf8c450907aa96e9034bbdb7`); không sửa nội dung hoặc xuống dòng |
| [`modal_app_functions.py`](modal_app_functions.py) | Mount remote `/root/scripts` trên Modal; chứa `build_modal_app()` (đã gỡ cycle) |
| [`modal_videntra_worker.py`](modal_videntra_worker.py) | Worker GPU/CPU Modal `L4`/`L40S` (độc lập, không còn import `modal_app_functions`) |
| [`kaggle_multimodal_offline_worker.py`](kaggle_multimodal_offline_worker.py) | Bundle độc lập cho GPU Kaggle (OCR/ASR/Florence-2/embeddings) |
| [`kaggle_videoprism_worker.py`](kaggle_videoprism_worker.py) | Bundle độc lập cho Kaggle `VideoPrism-LvT-B` |
| [`offline_processor.py`](offline_processor.py) | [`tests/indexing/test_offline_processor_safety.py`](../tests/indexing/test_offline_processor_safety.py) đọc trực tiếp `Path("scripts/offline_processor.py").read_text()` |
