# Công Cụ Điều Phối & Thực Nghiệm (`scripts/`)

Thư mục `scripts/` phân theo 5 nhóm chức năng chính. Các tệp `.py` giữ nguyên ở cấp `scripts/` để bảo đảm tương thích import trực tiếp (`from scripts.<module> import ...`) trong hệ thống test và pipeline.

## 1. Pipeline Chính & Benchmark (`[Chính]`)

| Script | Vai trò |
| :--- | :--- |
| [`benchmark_local_unified.py`](benchmark_local_unified.py) | Benchmark end-to-end Unified Pipeline trên máy local RTX 3060 6GB (`ActivityNet` + `YouCook2`) |
| [`run_activitynet_videocomp_pipeline.py`](run_activitynet_videocomp_pipeline.py) | Điều phối chuẩn `40/40/20` Zero Leakage (`lock-splits`, `tune-and-ablate`, `confirm-and-lock`, `eval-sealed-test`) |
| [`run_activitynet_grounder_upgrade.py`](run_activitynet_grounder_upgrade.py) | Chuỗi xây dựng manifest `train_clean`, trích xuất đặc trưng, train và đánh giá `Grounder v2` |
| [`prepare_activitynet_videocomp_splits.py`](prepare_activitynet_videocomp_splits.py) | Tạo split `40/40/20` không trùng `source_group_id` kèm SHA-256 checksum |
| [`run_validation_benchmark.py`](run_validation_benchmark.py) | Runner benchmark chuẩn trên phân vùng validation |
| [`benchmark_keyframe_strategies.py`](benchmark_keyframe_strategies.py) | Đánh giá 3 tầng so sánh 5 chiến lược trích xuất keyframe (`hybrid_adaptive`, `sharpness_lookahead`, ...) |

## 2. Chẩn Đoán, Huấn Luyện & Ablation Grounder (`[Chẩn đoán & Huấn luyện]`)

| Script | Vai trò |
| :--- | :--- |
| [`diagnose_v3_abcd.py`](diagnose_v3_abcd.py) | Phân loại lỗi A / B1 / B2 / C / D trên các truy vấn đúng video nhưng trượt chuỗi |
| [`diagnose_full_chain_upgrade.py`](diagnose_full_chain_upgrade.py) | Chẩn đoán đa điểm nghẽn (§1–§5: capture, 1bb vs 3bb, lưới 48/128, fusion, Rules vs LLM) |
| [`train_vpg_transformer.py`](train_vpg_transformer.py) | Huấn luyện `CrossModalVPGTransformer` (`vpg_sota_v3`, `vpg_sota_v3_span2d`, `vpg_sota_v4/rl`, `--w1-reward-weight`) |
| [`train_fast_rerankers.py`](train_fast_rerankers.py) | Huấn luyện `LightGBM LambdaRank` (31 đặc trưng, `--backbones` 3-BB / `sig400` 1-BB) & `CrossVideoSetReranker` trên `train_clean` (`0` overlap) |
| [`train_cross_space_text_projector.py`](train_cross_space_text_projector.py) | Huấn luyện MLP `CrossSpaceTextProjector` chiếu truy vấn `Sig400` sang không gian `PE-bigG` / `PE-L` (opt-in) |
| [`build_offline_vlm_narrations.py`](build_offline_vlm_narrations.py) | Tạo chỉ mục mô tả VLM ngoại tuyến batched `Qwen2.5-VL-3B NF4` (`2×2` + điểm `faithfulness`) |
| [`backfill_local_asr.py`](backfill_local_asr.py) | Kiểm tra & chạy lại `Faster-Whisper` cho video bị lệch script (non-Latin drift) hoặc thiếu `ASR` |
| [`backfill_local_dense128.py`](backfill_local_dense128.py) | Trích xuất bổ sung đặc trưng `dense128` 3-backbone cục bộ trên RTX 3060 6GB cho các video DB còn thiếu (Zero Leakage) |
| [`benchmark_vlm_free_reranking.py`](benchmark_vlm_free_reranking.py) | Benchmark đối chứng VLM-free reranking & Rocchio/MMR trên `Tune` và `Valid-Confirm` |
| [`benchmark_vi_translation.py`](benchmark_vi_translation.py) | Benchmark dịch truy vấn `VI→EN` (`Opus-MT`, `Qwen2.5-1.5B NF4`, `VinAI v2`) trên RTX 3060 6GB |
| [`eval_live_query_gap.py`](eval_live_query_gap.py) | Đo khoảng cách benchmark A/B/C giữa cached embeddings và truy vấn live open-vocab |
| [`eval_full_groundtruth_comparison.py`](eval_full_groundtruth_comparison.py) | Đánh giá read-only toàn bộ `1,199q / 4,877` events (`SHA-256` verified) & đối chứng SOTA |
| [`train_grounder_v3_local.py`](train_grounder_v3_local.py) | Huấn luyện `Grounder v3` (`use_span_2d_conv=True`) cục bộ trên RTX 3060 |
| [`train_grounder_v4_rank.py`](train_grounder_v4_rank.py) | Huấn luyện `Grounder v4` với differentiable chain-margin ranking loss và sweep `Tune` / `Valid-Confirm` |
| [`run_v4_tune_ablations.py`](run_v4_tune_ablations.py) | Chạy ablation cố định rank trên `Tune` cho các biến thể Grounder v4 & lưới `M=128` |
| [`train_ltr_ranker_cv.py`](train_ltr_ranker_cv.py) | Huấn luyện bộ xếp hạng 32d Monotonic LightGBM (`5-Fold GroupKFold OOF`) |
| [`evaluate_multimodal_ablations.py`](evaluate_multimodal_ablations.py) | Đo ablation đa phương thức (Visual + OCR + ASR) |
| [`evaluate.py`](evaluate.py) | Entry point đánh giá tối giản |

## 3. Xử Lý Ngoại Tuyến, Ingestion & Xây Dựng Chỉ Mục (`[Ingest & Index]`)

| Script | Vai trò |
| :--- | :--- |
| [`offline_processor.py`](offline_processor.py) | Pipeline streaming giải mã PyAV, lấy mẫu `hybrid_adaptive` và ghi SQLite/FAISS |
| [`extract_all_keyframes.py`](extract_all_keyframes.py) | Trích xuất keyframe PyAV theo presentation-order, kiểm tra JPEG hợp lệ và ghi atomic |
| [`rebuild_corpus_hybrid_adaptive.py`](rebuild_corpus_hybrid_adaptive.py) | Tái xây dựng toàn corpus theo chiến lược `hybrid_adaptive` và remap `ASR`/`OCR` |
| [`build_e5_text_index.py`](build_e5_text_index.py) | Tạo chỉ mục dense text `multilingual-e5-small` (`384d`) cho bằng chứng `OCR`/`ASR` & `OfflineVideoNarrations` |
| [`build_videoprism_corpus_index.py`](build_videoprism_corpus_index.py) | Tạo và nạp chỉ mục clip/sub-clip `VideoPrism` |
| [`prewarm_llm_query_cache.py`](prewarm_llm_query_cache.py) | Tiền tính cache kế hoạch phân rã câu hỏi (`QueryGraph`) cho `Qwen2.5-1.5B` |
| [`export_to_aic_format.py`](export_to_aic_format.py) | Xuất kết quả theo định dạng chuẩn cuộc thi AI Challenge (`aic_kis`) |

## 4. Cloud Workers — Kaggle & Modal (`[Cloud Worker]`)

> **Lưu ý:** Theo [`AGENTS.md`](../AGENTS.md), mặc định hệ thống chạy Local-First trên RTX 3060 6GB; chỉ gọi các worker dưới đây khi người dùng yêu cầu hoặc đồng ý cho tác vụ bulk vượt ngân sách 6 GiB.

| Script | Vai trò |
| :--- | :--- |
| [`modal_app_functions.py`](modal_app_functions.py) & [`modal_videntra_worker.py`](modal_videntra_worker.py) | Định nghĩa app và worker đồng bộ/trích xuất/huấn luyện trên Modal (`L4`/`L40S`) |
| [`package_kaggle_inputs.py`](package_kaggle_inputs.py) & [`prepare_clip_vp_kaggle_bundle.py`](prepare_clip_vp_kaggle_bundle.py) | Đóng gói dữ liệu đầu vào đẩy lên Kaggle Dataset/Kernel |
| [`kaggle_multimodal_offline_worker.py`](kaggle_multimodal_offline_worker.py) & [`kaggle_videoprism_worker.py`](kaggle_videoprism_worker.py) | Worker trích xuất đặc trưng đa phương thức và `VideoPrism` trên Kaggle GPU |
| [`ingest_kaggle_offline_results.py`](ingest_kaggle_offline_results.py) | Kiểm tra và nạp artifact từ Kaggle về kho cục bộ |

## 5. Kiểm Toán, Replay & Tiện Ích (`[Kiểm toán]`)

| Script | Vai trò |
| :--- | :--- |
| [`audit_decoded_timeline.py`](audit_decoded_timeline.py) | Kiểm toán presentation-order PTS trên tệp video mẫu |
| [`audit_timeline_dependencies.py`](audit_timeline_dependencies.py) | Kiểm tra phụ thuộc decode/timeline (`PyAV`, `FFmpeg`) |
| [`propose_timeline_repairs.py`](propose_timeline_repairs.py) | Đề xuất sửa lỗi đồng bộ timeline khi phát hiện bất thường |
| [`audit_kaggle_provenance.py`](audit_kaggle_provenance.py) | Đối soát hash & provenance của kết quả trích xuất từ Kaggle |
| [`verify_asset_roots.py`](verify_asset_roots.py) | Kiểm tra tính hợp lệ của cấu hình `asset_roots.json` |
| [`profile_text_encoder.py`](profile_text_encoder.py) | Đo throughput & latency của text encoder |
| [`capture_msr_candidate_pools.py`](capture_msr_candidate_pools.py), [`run_clip_vp_replay.py`](run_clip_vp_replay.py), [`compare_msr_runs.py`](compare_msr_runs.py) | Bộ công cụ capture candidate pool, replay và so sánh run (giữ lại cho các test kiểm toán `tests/evaluation/test_clip_vp_replay.py`) |
