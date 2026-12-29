# Danh sách Kiểm tra Khả năng Tái lập Thực nghiệm (Reproducibility Checklist — VIDENTRA)

Tài liệu đối chiếu chuẩn tái lập khoa học cho toàn bộ thực nghiệm và mô hình trong phiên bản hoàn thiện ngày `2026-12-14` trên phần cứng đích cục bộ.

## 1. Phần cứng & Môi trường Xác minh
- **GPU:** `NVIDIA GeForce RTX 3060 Laptop GPU` (`6,143.5 MiB` VRAM), CUDA `12.6`, cuDNN, PyTorch `2.14.1+cu126`.
- **CPU / RAM / OS:** `AMD Ryzen 9 5900HX`, `31.42 GiB` (~32 GB) RAM, `Windows 11`, Python `3.12.10`.
- **Chiến lược bộ nhớ:** Tuần tự **1 model/pha** trên CUDA, giữ peak serving VRAM `<= 5,500 MiB` (`527.4 MiB` E2E serving, `1,116.25 MiB` VPG v5 training), gọi `unload()` + `torch.cuda.empty_cache()` khi chuyển pha.
- **Khóa môi trường:** `doctor --strict` (`ready_for_serving: true`), `dataset verify` (`ok: true`: `activitynet` 200, `youcook2` 20). Kiểm toán `pip check` phát hiện 10 cảnh báo metadata của `faster-whisper`/`rapidocr-onnxruntime` (do môi trường dùng `onnxruntime-gpu 1.24.4` thay vì `onnxruntime` CPU) và `vietocr 0.3.13` thiếu extra OCR (`albumentations`, `imgaug`, `lmdb`, `prefetch-generator`, `scikit-image`, version pin `einops`/`gdown`/`pillow`); không tự sửa `.venv` để tránh làm gãy thư viện CUDA đang hoạt động.

## 2. Giao thức Dữ liệu & Zero Leakage
- **Split lock & Provenance:**
  - `train_clean` (`2,400` captions) & `train_clean_ext` (`6,807` captions, xác minh `0` giao nhau cả `video_id` lẫn `source_group_id` với `Tune`, `Valid-Confirm`, `Test`, `fresh_test`).
  - `Tune 200q` (`200` truy vấn, `200` `source_group_id`, `869` sự kiện, gallery `220` video = `200` ActivityNet + `20` YouCook2 distractors): chỉ dùng cho ablation, hyperparameter selection và error analysis.
  - `Valid-Confirm`, `Test`, `fresh_test`: giữ niêm phong hoàn toàn trong toàn bộ nghiên cứu thực nghiệm.
- **2-Stage Cross-Fitting:** Stage 1 (`uncertainty_lgbm.txt`) tạo dự đoán bất định **out-of-fold** theo `source_group_id` trên `raw_score=True` trước khi nạp vào Stage 2 (`candidate_tiou_lgbm.txt`, `candidate_ranker_lgbm.txt`).
- **Isolation Ground Truth:** Evaluator (`src/videntra/evaluation/multievent_evaluator.py`) là Single Source of Truth duy nhất đọc Ground Truth; xuất trực tiếp `per_query_strict_hits` và kiểm chứng tổng hit khớp tuyệt đối với aggregate rate.

## 3. Hạt giống, Bootstrap & Bất biến Timeline
- **Seed mặc định:** `20261213` cho mọi evaluation & training scripts (`--seeds 42,102,202` cho ensemble 3-seed VPG).
- **Kiểm định thống kê:** Paired bootstrap theo `source_group_id` tối thiểu `10,000` resamples (`paired_source_group_bootstrap_ci`), ghi nhận đầy đủ `rescued`, `harmed`, `CI95` và guardrails số nguyên (`evaluate_promotion_guardrails`).
- **Contract Thời gian & Văn bản:**
  - Frame boundary dùng Voronoi edges trên presentation-order `pts_sec` (không `timestamp * FPS` cho VFR).
  - Kiểm thử bất biến: 3 irregular PTS cases + 5 temporal inverse cases khôi phục đầy đủ trong `tests/test_system_audit.py`.

## 4. Commits Mốc, Fingerprint & Đường dẫn Receipts Bất biến
- **Lịch sử Commit Mốc (chỉ trên nhánh cục bộ, chưa push):**
  - `aa7e04e`: Phase 0 evaluator `per_query_strict_hits` & khôi phục 8 audit tests.
  - `4a2fd57`: Phase 1 vá lỗi `P0-01..P0-08`.
  - `5779ce1`: Phase 2 re-ablation kiểm soát (Giao thức A & B).
  - `f47ea46`: Wave 2A / Phase 6 `vpg_multihyp` + Sinkhorn OT + `VPG v5` strict disjoint/focal losses.
  - `0b65022`: Phase 7 dịch bảo toàn cấu trúc VI→EN + bộ kiểm thử 320 truy vấn.
  - `06f29ac`: Phase 8 hiệu chuẩn 2 tầng kiểm chứng literal & OOD z-standardized.
  - `a7501b3`: Phase 10 cấu hình `defer_768_encode_mode` & profiling A/B cùng commit.
- **Thư mục Receipts & Báo cáo:**
  - Phase 0 Baseline Lock: `work/experiments/phase0_baseline_lock_20261214/`
  - Phase 1 Receipts: `work/experiments/phase1_corrected_receipts_20261214/`
  - Phase 2 Models, Calibration & Re-Ablation: `work/experiments/phase2_models_20261214/`, `work/experiments/phase2_uncertainty_20261214/`, `work/experiments/phase2_reablation_20261214/`, `benchmark/corrected_relocalization_ablation.{json,md}`
  - Phase 6 Adaptive Grounding & VPG v5: `work/experiments/phase6_adaptive_grounding_20261214/`, `work/experiments/phase6_vpg_v5_20261214/`, `benchmark/adaptive_grounding_results.{json,md}`
  - Phase 7 Multilingual Robustness: `work/experiments/phase7_multilingual_20261214/`, `benchmark/multilingual_robustness.md`
  - Phase 8 Evidence Reliability: `work/experiments/phase8_evidence_20261214/`, `benchmark/evidence_reliability_results.md`
  - Phase 10 Deferred 768d A/B: `work/experiments/phase10_deferred768_20261214/deferred_768d_ab.json`
