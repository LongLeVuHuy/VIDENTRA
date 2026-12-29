# Báo Cáo Tiếp Nối Kiểm Toán Hệ Thống VIDENTRA (2026-12-13)

- **Báo cáo gốc:** [`docs/audit/system_review_20261213.md`](system_review_20261213.md) (commit kiểm toán `96ef413`)
- **Phạm vi thực hiện:** Xác minh Baseline Audit (Phase 0), sửa triệt để 7 lỗi audit theo TDD (Phase 1), phân tích nguyên nhân gốc `Tune 200q` (Phase 3), tái cấu trúc kiến trúc pipeline (Phase 7), hiệu chỉnh telemetry & tăng tốc Phase 8, thực nghiệm kiểm soát `A0–A9` (Phases 9–10).
- **Zero Leakage:** Mọi bước chỉnh sửa/tuning đều cô lập trên `Tune 200q` (`seed=20261213`) và `train_clean` (`2,400` captions). `Valid-Confirm`, `Test`, và `fresh_test` tuyệt đối không được mở.

---

## 1. Tái Lập Baseline Kiểm Toán (Phase 0)

- `benchmark/audit_tune.py score work/experiments/audit_20261213` khớp chính xác 100% với [`benchmark/system_audit_20261213.json`](../../benchmark/system_audit_20261213.json):
  - `auto`: Video Hit@1 `91.50%`, Hit@5 `99.00%`, Full-Chain Hit@1 `29.00%` (`58/200`), Strict `8.00%` (`16/200`), PE tIoU>=0.5 `56.50%`, P50/P95/P99 `720.47 / 1056.36 / 1873.55 ms`.
  - `online`: Video Hit@1 `90.50%`, Full-Chain Hit@1 `27.50%` (`55/200`), Strict `7.50%`, PE tIoU>=0.5 `51.21%`, P50 `1589.62 ms`.
- Báo cáo khác biệt 7 đường chạy (CLI search, serve, API search, API streaming, cached, online open-vocab, given-video) xem [`docs/audit/phase0_reproduction_20261213.md`](phase0_reproduction_20261213.md).

---

## 2. Xử Lý Triệt Để Toàn Bộ 7 Lỗi Audit (Phase 1 — TDD)

| Lỗi Audit | Mô tả lỗi gốc | Khắc phục triển khai | Tập test xác minh |
|---|---|---|---|
| **#1 API empty / whitespace 500** | Query chỉ gồm space/tab/newline/Unicode whitespace vượt `min_length=1` gây lỗi HTTP 500 khi `verify_relations=True` | Thêm `_validate_non_blank_text` + `@field_validator` cho `SearchRequest`, `RelevanceFeedbackRequest`, `SimilarSearchRequest` trong [`src/videntra/api/search.py`](../../src/videntra/api/search.py) | [`tests/api/test_search_validation.py`](../../tests/api/test_search_validation.py) |
| **#2 Streaming vs Search validation drift** | Đường `/v1/search/stream` không đồng nhất validate whitespace với `/v1/search` | Dùng chung Pydantic validator & queue guard trước khi đưa vào `SearchInferenceQueue` | [`tests/api/test_search_validation.py`](../../tests/api/test_search_validation.py) |
| **#3 Evaluator NaN/Inf/String crash** | Khoảng dự đoán chứa `NaN`, `inf`, `"invalid"`, khoảng đảo ngược hoặc `bool` gây `ValueError` | Thêm `_parse_valid_predicted_interval` chuẩn hóa & chặn mọi khoảng bất hợp lệ trong [`src/videntra/evaluation/multievent_evaluator.py`](../../src/videntra/evaluation/multievent_evaluator.py) mà giữ nguyên mẫu số cố định | [`tests/evaluation/test_evaluator_numeric_safety.py`](../../tests/evaluation/test_evaluator_numeric_safety.py) |
| **#4 Missing span tính overlap đúng** | Sự kiện `status="missing"` vẫn được chấm thỏa cặp đồng thời | Loại trừ `status="missing"` khỏi hỗ trợ cặp đồng thời trong `multievent_evaluator.py` (không chuyển missing thành supported) | [`tests/test_system_audit.py`](../../tests/test_system_audit.py) |
| **#5 Đảo thứ tự `Before B, A` / `Trước khi B, A` / `A after B`** | `rules.py` tách theo thứ tự bề mặt thay vì thứ tự thời gian thực | Chuẩn hóa thứ tự theo `_LEADING_AFTER_RE` / `_LEADING_BEFORE_RE` trước `_normalize_clause_fragment` trong [`src/videntra/query/rules.py`](../../src/videntra/query/rules.py), giữ nguyên `simultaneous`, `polarity`, `original_query` | [`tests/query/test_rules_temporal_quotes.py`](../../tests/query/test_rules_temporal_quotes.py) |
| **#6 Tách sai operator nằm trong ngoặc kép OCR/ASR** | `"BEFORE AND AFTER"`, `"NOW, THEN AND FOREVER"` bị tách sai thành nhiều event | Thêm `_mask_quoted_literals` / `_unmask_quoted_literals` bảo toàn ngoặc kép ASCII & Unicode (`“...”`, `«...»`), dấu phẩy, thập phân, giờ số và chữ `'s` | [`tests/query/test_rules_temporal_quotes.py`](../../tests/query/test_rules_temporal_quotes.py) |
| **#7 `pip check` cảnh báo metadata** | Gói bên thứ ba `onnxruntime` / `vietocr` có cảnh báo version metadata | Đã ghi nhận giới hạn môi trường ở Phase 0; giữ nguyên không gỡ thư viện vì `VietOCR`/`ONNX` đang dùng cho runtime | `videntra doctor --strict` (exit 0) |

- Gỡ toàn bộ 7 marker `xfail` trong [`tests/test_system_audit.py`](../../tests/test_system_audit.py): **28/28 passed**, tổng bộ Phase 1 đạt **295 passed, 0 failed**.
- Chấm lại frozen predictions `work/experiments/audit_20261213` xác nhận **ZERO_DRIFT** trên `Full-Chain Hit@1` (`29.00%` auto / `27.50%` online) và toàn bộ metric hợp lệ.

---

## 3. Tái Cấu Trúc Kiến Trúc & Sửa Telemetry (Phases 7–8)

1. **Unified Pipeline Factory (`pipeline_factory.py`):** Dùng chung cho cả `videntra search`, `videntra serve`, API `/v1/search` và `/v1/search/stream`; bổ sung [`tests/api/test_real_factory_parity.py`](../../tests/api/test_real_factory_parity.py) khởi tạo pipeline thật qua factory (không monkeypatch cả hai về 1 mock object).
2. **Tách module hóa từ `unified_pipeline.py` (~8,551 dòng → ~7,315 dòng):**
   - [`src/videntra/retrieval/query_understanding.py`](../../src/videntra/retrieval/query_understanding.py)
   - [`src/videntra/retrieval/lexical_evidence.py`](../../src/videntra/retrieval/lexical_evidence.py)
   - [`src/videntra/retrieval/result_assembly.py`](../../src/videntra/retrieval/result_assembly.py)
   - [`src/videntra/retrieval/diagnostics_support.py`](../../src/videntra/retrieval/diagnostics_support.py)
   - [`src/videntra/localization/selective_relocalization.py`](../../src/videntra/localization/selective_relocalization.py)
   - [`src/videntra/ranking/evidence_reliability.py`](../../src/videntra/ranking/evidence_reliability.py)
3. **Sửa lỗi Telemetry `t_non_neural_ms`:** Trước đây `t_non_neural_ms` cộng cả thời gian VPG và VLM. Đã tách `t_vpg_48f_ms`, `t_c2f_128f_ms`, `t_selective_reloc_ms`, `t_clause_encode_ms` và loại trừ hoàn toàn `t_vpg_ms` + `t_vlm_ms` khỏi `t_non_neural_ms` (kiểm chứng bằng characterization test TDD).
4. **Tối ưu hoãn mã hóa 768d khi Lean VPG Cascade khả dụng ([`benchmark/performance_profile_20261213.json`](../../benchmark/performance_profile_20261213.json)):**
   - Warm median `auto`: **`696.00 ms → 349.28 ms` (`1.99×` nhanh hơn, `-49.82%`)**; Cold-start **`34,430.72 ms → 10,094.27 ms` (`3.41×`)**; Peak RAM **`-1,079.84 MiB`**.
   - Tune 200q parity check sau tối ưu: **`VH@1 = 91.00% (+0.50pp)`**, **`FC@1 = 29.00%` (`58/200`, 0 drift)**, **`Strict = 8.00%`**, `P50 = 340.34 ms`, `P95 = 377.32 ms`, `P99 = 962.74 ms`.

---

## 4. Open-Vocabulary & Tiếng Việt QA + Evidence Reliability (Phases 5–6)

- **Phase 5 Functional QA sống 128 truy vấn × 16 nhóm ([`benchmark/open_vocab_functional_qa_20261213.json`](../../benchmark/open_vocab_functional_qa_20261213.json)):** Chạy thật qua `pipeline_factory` + `/v1/search` (`opus_mt` + `ViT5` + `SigLIP2-SO400M` online):
  - `api_contract_pass_rate = 100%` (`128/128`), `original_query_preserved_rate = 100%` (`128/128`), nhận diện ngôn ngữ khớp `128/128`, `embedding_source = "online"` `128/128`, `fallback_rate = 0%`, `no_answer_insufficient_rate = 75%`, `P50 = 384.69 ms`, `Peak VRAM = 1,925.08 / 2,168.0 MiB`.
  - **Giới hạn định lượng phát hiện được:** `Opus-MT` VI→EN biến liên từ `rồi`/`sau đó` thành `"and"` (làm `k_bounds_rate = 85.16%`) và làm sai 1 trích dẫn (`OV067` `literal_preserved_rate = 99.22%`).
- **Phase 6 Evidence Reliability ([`work/experiments/phase6_abstention_20261213/abstention_eval.json`](../../work/experiments/phase6_abstention_20261213/abstention_eval.json)):**
  - Bộ phân tách thô `SigLIP2` top-1 đạt **AUROC = `0.8411`**, cao hơn logistic calibrator 5 đặc trưng fit trên `train_clean` (`AUROC = 0.7146`, `AUPRC = 0.9042`), vì các câu no-answer tổng hợp vẫn kích hoạt điểm VPG trung bình. Giữ `calibrator=None` mặc định kèm truyền trực tiếp `top_raw_visual_scores` từ Lean Cascade sang `assess_search_evidence()`.
