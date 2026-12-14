# Báo Cáo Sửa Toàn Bộ Lỗi Đúng Đắn Cốt Lõi (Phases 0–1: P0-01..P0-08)

- **Ngày thực hiện:** 2026-12-14
- **Commits:**
  - Phase 0 (`aa7e04e`): Cam kết official evaluator ([`multievent_evaluator.py`](../../src/videntra/evaluation/multievent_evaluator.py)) xuất `per_query_strict_hits`, khôi phục 8 test bị loại trong [`test_system_audit.py`](../../tests/test_system_audit.py), xác minh clean checkout snapshot (`48/48` pass) và khóa baseline (`work/experiments/phase0_baseline_lock_20261214/baseline_lock_receipt.json`).
  - Phase 1 (`4a2fd57`): Sửa triệt để `P0-01`–`P0-08` theo TDD Red-Green-Refactor (`190 passed` trên toàn bộ nhóm evaluation/API/ranking/localization/audit).

---

## Tổng Hợp 8 Lỗi Đã Sửa

| Mã | Vấn đề | Nguyên nhân gốc | Module & Hàm bị ảnh hưởng | Kiểm thử hồi quy |
|---|---|---|---|---|
| **P0-01** | Xếp hạng cao bị xác minh sai (`OV126` đổi kết quả theo `top_k`, `OV121` ra `supported`) | `search.py` đưa list đã cắt theo `top_k` vào `assess_search_evidence`, không truyền `required_literals` & `original_query`, lấy `boosted_vids` làm literal hit; `evidence_reliability.py` suy `ev_cov=1.0` từ `top1 >= 0.55` và bỏ qua `raw_top1 < 0.16` khi `raw_margin >= 0.02`. | [`evidence_reliability.py`](../../src/videntra/ranking/evidence_reliability.py) (`extract_required_literals`, `assess_search_evidence`), [`lexical_evidence.py`](../../src/videntra/retrieval/lexical_evidence.py) (`verify_literal_evidence`), [`unified_pipeline.py`](../../src/videntra/retrieval/unified_pipeline.py), [`search.py`](../../src/videntra/api/search.py) | [`test_evidence_reliability.py`](../../tests/ranking/test_evidence_reliability.py), [`test_evidence_verification_p0.py`](../../tests/api/test_evidence_verification_p0.py) (`top_k=1,5,10,20` HTTP/SSE parity) |
| **P0-02** | Áp dụng sigmoid 2 lần khi hiệu chuẩn bất định | `train_selective_relocalization_models.py` fit Platt trên `raw_score=True`, nhưng `EventUncertaintyEstimator.score` gọi `mdl.predict(arr)` (trả xác suất `[0,1]`) rồi áp sigmoid lần 2 -> nén đầu ra về `[0.4997, 0.7015]`, vượt ngưỡng `0.35` trên `100%` sự kiện. | [`selective_relocalization.py`](../../src/videntra/localization/selective_relocalization.py) (`EventUncertaintyEstimator`), [`train_selective_relocalization_models.py`](../../scripts/train_selective_relocalization_models.py) | `test_p0_02_platt_calibration_uses_raw_score_and_validates_booster` trong [`test_selective_relocalization.py`](../../tests/localization/test_selective_relocalization.py) |
| **P0-03** | Lệch feature giữa train và serving của `CandidateSpanQualityScorer` | Train gán `event_uncertainty = u_mat[k, 0]` (`seed_disagreement`), trong khi inference truyền `unc[k]` (đầu ra estimator). | [`train_selective_relocalization_models.py`](../../scripts/train_selective_relocalization_models.py) (`_train_two_stage_oof`), [`selective_relocalization.py`](../../src/videntra/localization/selective_relocalization.py) | Schema SHA256 validation trong [`selective_relocalization.py`](../../src/videntra/localization/selective_relocalization.py) + drift report |
| **P0-04** | Lỗi ngân sách & ngưỡng chọn sự kiện | `budget >= K` bỏ qua `uncertainty_thresh`; `max_events_to_refine=0` vẫn chọn 1 sự kiện do `max(1, budget)`. | [`selective_relocalization.py`](../../src/videntra/localization/selective_relocalization.py) (`select_events_to_refine`, `selective_relocalize_chain`) | `test_p0_04_event_selection_budget_and_threshold_edge_cases` (13 trường hợp `K=1..12`, `budget=0,1,>K`, `thresh=0,1`, NaN, tie-break) |
| **P0-05** | DP đảo sai hướng quan hệ `after` và gộp `unknown` thành `before` | `decode_multicandidate_chain_dp` kiểm tra `rel in ("before", "after")` theo cùng chiều `si > sj` và mặc định chuỗi rỗng thành `before`. | [`selective_relocalization.py`](../../src/videntra/localization/selective_relocalization.py) (`decode_multicandidate_chain_dp`, `_normalize_dp_relation`) | `test_p0_05_directional_dp_and_bruteforce_oracle` (regression `E0=[10,12]` + brute-force $3^4$ oracle) |
| **P0-06** | Vector Strict Hit của Phase 9 lệch với official evaluator (`3/200` vs `16/200`) | `run_phase9_ablations.py` tự viết vòng lặp tính `strict_hits` sai thay vì xuất `per_query_strict_hits` từ evaluator duy nhất. | [`multievent_evaluator.py`](../../src/videntra/evaluation/multievent_evaluator.py), [`run_phase9_ablations.py`](../../scripts/run_phase9_ablations.py) | `test_per_query_strict_hits_matches_aggregate_count`, `test_p0_06_official_strict_hits_sum_consistency` |
| **P0-07** | Guardrail chỉ xét `K=4` và lỗi làm tròn dấu phẩy động tại `-0.005` | Chỉ lấy bucket `"4"` thay vì gộp `K>=4` (`4`, `5`, `>=6` = 113 câu) và so `0.285 - 0.29 = -0.0050000000000000044 >= -0.005`. | [`provenance.py`](../../src/videntra/evaluation/provenance.py) (`aggregate_k_ge_4`, `evaluate_promotion_guardrails`), [`run_phase9_ablations.py`](../../scripts/run_phase9_ablations.py) | `test_p0_07_promotion_guardrails_integer_hits_and_k_ge_4_aggregation` |
| **P0-08** | Tái sử dụng cache thử nghiệm chỉ theo tên thư mục | Runner kiểm tra `eval.json` tồn tại thay vì khớp SHA256 code/patch/dataset/model/schema/hyperparameters và không phát hiện trùng prediction (`A6 == A8`). | [`provenance.py`](../../src/videntra/evaluation/provenance.py) (`compute_run_fingerprint`, `can_resume_run`, `hash_predictions`), [`run_phase9_ablations.py`](../../scripts/run_phase9_ablations.py) | `test_p0_08_run_fingerprint_prevents_stale_resume_and_detects_duplicates` |

---

## Kết Quả Kiểm Chứng Trước / Sau Sửa Lỗi

### 1. Xác Minh Bằng Chứng Sống (`P0-01`, `work/experiments/phase1_corrected_receipts_20261214/p0_01_live_verification.json`)
- `"   "` -> HTTP `422`.
- `OV121` (`A purple penguin plays a crystal violin on the surface of Neptune.`, `raw_visual_top1=0.0745`, `top1_score=0.9762`): trước đây `supported`/`evidence_verified=True` → nay **`unknown`**, `evidence_verified=False`, `insufficient_evidence=True`.
- `OV126` (`The exact text "KLMNONEXIST99412" flashes across a medieval castle wall.`, `raw_visual_top1=0.1453`, `top1_score=1.1038`): kiểm tra ở `top_k = 1, 5, 10` trên cả `POST /v1/search` và `POST /v1/search/stream` cho kết quả **đồng nhất 100%**: `evidence_status="unknown"`, `evidence_verified=False`, `insufficient_evidence=True`, `literal_verification.missing_literals=["KLMNONEXIST99412"]`, và toàn bộ `signals` bất biến theo `top_k`.

### 2. Hiệu Chuẩn Bất Định & OOF 2 Tầng (`P0-02` & `P0-03`, `work/experiments/phase2_uncertainty_20261214/calibration_before_after.json`)
Huấn luyện lại tuyệt đối chỉ trên `train_clean` (`13,400` dòng bất định / `2,400` nhóm, `100,025` dòng ứng viên / `2,223` nhóm) bằng cross-fitting 5-fold theo `source_group_id` (lồng inner 3-fold Platt trong mỗi training fold). Đánh giá trên `806` sự kiện của `183` video Top-1 đúng (`Tune 200q`, `review_20261214/auto.json`):

| Cấu hình | AUROC | AUPRC | Brier Score | ECE (10-bin) | NLL | Khoảng điểm `[min, max]` | Tỷ lệ chọn `@0.35` |
|---|---:|---:|---:|---:|---:|---|---:|
| Trước (Legacy Double Sigmoid) | 0.7918 | 0.7531 | 0.2471 | 0.2399 | 0.6863 | `[0.4997, 0.7015]` | **100.00%** |
| Legacy Booster (Sửa `raw_score=True`) | 0.7918 | 0.7531 | 0.1819 | 0.0743 | 0.5454 | `[0.0186, 0.8897]` | 37.47% |
| **Sau (OOF Mới + `raw_score=True` Platt)** | 0.7911 | 0.7503 | **0.1815** | **0.0711** | **0.5445** | `[0.0144, 0.8984]` | **37.97%** |
| Rule-based Heuristic | 0.7414 | 0.7037 | 0.2072 | 0.0824 | 0.6039 | `[0.0821, 0.7467]` | 45.91% |
| Standardized Z-Score | 0.7406 | 0.6808 | 0.2204 | 0.1204 | 0.6311 | `[0.0637, 0.7341]` | 22.21% |

- **Khớp phân phối Train vs Serving cho `event_uncertainty` (`P0-03`):** `train_mean = 0.3616` (`std = 0.2432`) vs `serve_mean = 0.3346` (`std = 0.2206`), độ lệch chuẩn hóa `std_mean_diff = -0.1110`. Mô hình `candidate_tiou_lgbm.txt` mới đạt **OOF RMSE = `0.1636`** (cũ `0.1649`), **OOF Pearson `r = 0.7775`** (cũ `0.7736`).

### 3. Chấm Lại Đọc-Chỉ Dự Đoán Phase 9 (`P0-06`, `P0-07`, `P0-08`, `work/experiments/phase1_corrected_receipts_20261214/phase9_corrected_receipts.json`)
- `sum(per_strict_hits)` của `A0` khớp chính xác **`16`** (`8.00%`) với official evaluator (trước đây báo nhầm `3`).
- `A5` vượt guardrail `-0.50pp` khi dùng integer hit count (`57` vs `58` trên `200` câu = `-1` hit hợp lệ).
- Tự động phát hiện `A8` có `prediction_sha256` trùng hoàn toàn với `A6`.
