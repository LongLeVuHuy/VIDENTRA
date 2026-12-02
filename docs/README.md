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
| [`architecture/storage_and_database_schema.md`](architecture/storage_and_database_schema.md) | `[Quan trọng]` | Phân vùng lưu trữ `data/datasets/`, `data/processed/`, `data/cache/` và schema SQLite WAL + FTS5 |
| [`architecture/data_contracts_and_timestamps.md`](architecture/data_contracts_and_timestamps.md) | `[Hợp đồng dữ liệu]` | Định danh bất biến, hệ quy chiếu thời gian VFR (`0-based presentation-order`, `PTS × time_base`) và schema evidence |
| [`architecture/pipeline_architecture.md`](architecture/pipeline_architecture.md) | `[Tham chiếu sâu]` | Đặc tả chi tiết toàn bộ luồng Offline (`O01–O08`), Online Retrieval, hợp đồng lỗi và ngân sách 6GB VRAM |

### 2. Kế hoạch Nghiên cứu & Lộ trình (`docs/plans/`)

| Tệp | Mức độ | Nội dung |
| :--- | :--- | :--- |
| [`plans/full_chain_hit1_improvement_plan.md`](plans/full_chain_hit1_improvement_plan.md) | `[Đang triển khai]` | Kế hoạch chẩn đoán A/B1/B2/C/D cho 115 ca trượt của Grounder v4 + 6 đề xuất kỹ thuật đẩy Full-Chain Hit@1 lên 50% |
| [`plans/implementation_roadmap.md`](plans/implementation_roadmap.md) | `[Tham chiếu]` | Lộ trình các cột mốc M0–M9, điều kiện Go/No-Go và tiêu chuẩn kiểm định |

### 3. JSON Schemas & Fixtures (`docs/schemas/`)

| Tệp | Mức độ | Nội dung |
| :--- | :--- | :--- |
| [`schemas/dataset.schema.json`](schemas/dataset.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho metadata gói dataset |
| [`schemas/media_asset.schema.json`](schemas/media_asset.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho asset video/audio gốc và trạng thái bản quyền |
| [`schemas/frame_record.schema.json`](schemas/frame_record.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho keyframe (`source_frame_index`, `pts`, `time_base`, `phash`) |
| [`schemas/query_graph.schema.json`](schemas/query_graph.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho cấu trúc đồ thị truy vấn đa sự kiện (`QueryGraph`) |
| [`schemas/result.schema.json`](schemas/result.schema.json) | `[Hợp đồng dữ liệu]` | JSON Schema cho kết quả truy xuất và định vị đầu ra |
| `schemas/*.synthetic.json` | `[Fixtures test]` | Dữ liệu mẫu tiếng Việt/Anh dùng trong bộ test `tests/contracts/` & `tests/query/` |
