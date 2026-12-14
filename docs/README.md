# Trung Tâm Tài Liệu VIDENTRA (`docs/`)

Thư mục `docs/` được tổ chức theo vai trò và mức độ ưu tiên để bất kỳ thành viên hoặc AI agent nào cũng nắm bắt nhanh cấu trúc hệ thống.

## Thứ Tự Đọc Đề Xuất cho Người Mới

1. [`../README.md`](../README.md) — Tổng quan kiến trúc, sơ đồ Offline/Online, phân tải **RTX 3060 6GB** và bảng benchmark chính thức.
2. [`../AGENTS.md`](../AGENTS.md) — `[Bắt buộc đọc]` Quy tắc bất biến: Zero Leakage `40/40/20`, Timeline VFR (`PTS × time_base`), phần cứng Local-First và quy chuẩn đặt tên.
3. [`architecture/repository_layout_guide.md`](architecture/repository_layout_guide.md) — `[Bắt buộc đọc]` Sơ đồ cấu trúc toàn bộ repository.
4. [`plans/full_chain_hit1_improvement_plan.md`](plans/full_chain_hit1_improvement_plan.md) — `[Đang triển khai]` Kế hoạch chẩn đoán 115 chuỗi trượt của Grounder v4 và lộ trình nâng `Full-Chain Hit@1` lên mốc 50%.
5. [`PROGRESS.md`](PROGRESS.md) — `[Nhật ký]` Lịch sử tiến độ thực nghiệm (chỉ đọc ~50–100 dòng đầu để xem mốc mới nhất).

---

## Danh Mục Tài Liệu Chi Tiết

### 1. Kiến trúc & Hợp đồng Dữ liệu (`docs/architecture/`)

| Tệp | Mức độ | Nội dung |
| :--- | :--- | :--- |
| [`architecture/repository_layout_guide.md`](architecture/repository_layout_guide.md) | `[Bắt buộc đọc]` | Cây thư mục chuẩn, phân tách mã nguồn/dữ liệu/nhãn và quy ước đặt tên |
| [`architecture/storage_and_database_schema.md`](architecture/storage_and_database_schema.md) | `[Quan trọng]` | Phân vùng lưu trữ `data/datasets/`, `data/processed/`, `data/cache/` và schema SQLite WAL + FTS5 + `OfflineVideoNarrations` |
| [`architecture/data_contracts_and_timestamps.md`](architecture/data_contracts_and_timestamps.md) | `[Hợp đồng dữ liệu]` | Định danh bất biến, hệ quy chiếu thời gian VFR (`0-based presentation-order`, `PTS × time_base`) và schema evidence |
| [`architecture/full_chain_metric_specification.md`](architecture/full_chain_metric_specification.md) | `[Phase 3 Spec]` | Định nghĩa chính xác `Full-Chain Hit@1` (Monotonic vs Strict Non-Overlapping), edge cases & metrics chuẩn hóa |
| [`architecture/pipeline_architecture.md`](architecture/pipeline_architecture.md) | `[Tham chiếu sâu]` | Đặc tả chi tiết toàn bộ luồng Offline (`O01–O08`), Online Retrieval, hợp đồng lỗi và ngân sách 6GB VRAM |

### 2. Kế hoạch Nghiên cứu, Đánh giá & Báo cáo (`docs/`)

| Tệp | Mức độ | Nội dung |
| :--- | :--- | :--- |
| [`FULL_CHAIN_UPGRADE_REPORT.md`](FULL_CHAIN_UPGRADE_REPORT.md) | `[Báo cáo Chốt]` | Tổng kết nâng cấp toàn chuỗi `CrossModalVPGTransformer` và cấu hình Champion VLM-free `v4/rl + LightGBM LambdaRank` |
| [`audit/phase0_repository_audit_and_baseline_freeze.md`](audit/phase0_repository_audit_and_baseline_freeze.md) | `[Phase 0 Audit]` | Kiểm toán toàn bộ 17 nhóm thành phần repo, drift code↔docs, dọn dẹp an toàn & đóng băng baseline `2026-12-06` |
| [`audit/dataset_zero_leakage_audit_20261206.md`](audit/dataset_zero_leakage_audit_20261206.md) | `[Phase 4 Audit]` | Kiểm toán Zero-Leakage 15 cặp splits (`0` trùng lặp), khắc phục `B-01` (`dataset verify`) & hồ sơ `fresh_test` |
| [`research/vpg_sota_full_chain_methods.md`](research/vpg_sota_full_chain_methods.md) | `[Nghiên cứu SOTA]` | Tổng hợp 14 bài báo VPG/Temporal Grounding (`HSCNet`, `PR-DETR`, `GIRL-DETR`, `ABRR`, `CCL`, ...) & BibTeX |
| [`audit/critical_correctness_fixes.md`](audit/critical_correctness_fixes.md) | `[Phase 1–2 Audit]` | Nguyên nhân gốc, bản sửa & đối chứng trước/sau toàn bộ 8 lỗi `P0-01..P0-08` |
| [`research/continuous_literature_review.md`](research/continuous_literature_review.md) & [`method_adaptation_matrix.md`](research/method_adaptation_matrix.md) | `[Phase 3 Literature]` | Tổng hợp bài báo mới & ma trận ánh xạ thích nghi cho `VPG v5`, `Sinkhorn OT`, `VI→EN`, `OOD Calibration` |
| [`research/temporal_grounding_improvements.md`](research/temporal_grounding_improvements.md) | `[Phase 6 Grounding]` | Phân tích `vpg_multihyp + Sinkhorn OT` (oracle `33.3% → 51.2%`) và huấn luyện `VPG v5` (`Strict FC@1: 8.00% → 12.50%`, `K>=6: 0% → 6.06%`) |
| [`research/experimental_findings.md`](research/experimental_findings.md) & [`novelty_assessment.md`](research/novelty_assessment.md) | `[Phase 11–12 Synthesis]` | Tổng hợp phát hiện định lượng toàn chuỗi, phân loại đóng góp khoa học & bản nháp khung paper kèm [`reproducibility_checklist.md`](research/reproducibility_checklist.md) |
| [`plans/master_upgrade_plan.md`](plans/master_upgrade_plan.md) | `[SSOT Upgrade Plan]` | Kế hoạch điều phối Phases 0–13, bảng task có QA Gate, ngưỡng dung sai & khả năng resume |
| [`plans/full_chain_hit1_improvement_plan.md`](plans/full_chain_hit1_improvement_plan.md) | `[Đang triển khai]` | Kế hoạch chẩn đoán A/B1/B2/C/D cho 115 ca trượt của Grounder v4 + 6 đề xuất kỹ thuật đẩy Full-Chain Hit@1 lên 50% |
| [`plans/implementation_roadmap.md`](plans/implementation_roadmap.md) | `[Tham chiếu]` | Lộ trình các cột mốc M0–M9, điều kiện Go/No-Go và tiêu chuẩn kiểm định |
| [`PROGRESS.md`](PROGRESS.md) | `[Nhật ký]` | Lịch sử tiến độ, benchmark E2E mới nhất (`benchmark/e2e_latency_accuracy_tiou_20261205.md`) & đối chứng full GT (`benchmark/full_groundtruth_and_sota_comparison_20261205.md`) |

### 3. JSON Schemas & Fixtures (`docs/schemas/`)

| Tệp | Mức độ | Nội dung |
| :--- | :--- | :--- |
| [`schemas/dataset.schema.json`](schemas/dataset.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho metadata gói dataset |
| [`schemas/media_asset.schema.json`](schemas/media_asset.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho asset video/audio gốc và trạng thái bản quyền |
| [`schemas/frame_record.schema.json`](schemas/frame_record.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho keyframe (`source_frame_index`, `pts`, `time_base`, `phash`) |
| [`schemas/query_graph.schema.json`](schemas/query_graph.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho cấu trúc đồ thị truy vấn đa sự kiện (`QueryGraph`) |
| [`schemas/result.schema.json`](schemas/result.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho kết quả truy xuất và định vị đầu ra |
| `schemas/*.synthetic.json` | `[Fixtures test]` | Dữ liệu mẫu tiếng Việt/Anh dùng trong bộ test `tests/contracts/` & `tests/query/` |
