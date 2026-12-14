# Báo cáo Thực nghiệm Tái Định Vị Chọn Lọc Sau Khi Sửa Toàn Bộ Lỗi P0 (Phase 2)

- **Seed:** `20261213` · **Bootstrap:** `10,000` lần theo `source_group_id` · **Workload:** `Tune 200q` (`869` sự kiện, `220` video)
- **Zero Leakage:** Các mô hình mới huấn luyện hoàn toàn trên `train_clean` với OOF 2 tầng (`work/experiments/phase2_models_20261214/`). `Valid-Confirm`, `Test`, `fresh_test` giữ nguyên niêm phong.

## Giao thức A — Cố định Truy hồi (Fixed Retrieval)

| Phương pháp | Video Hit@1 | Full-Chain Hit@1 | Strict Hit@1 | PE tIoU>=0.5 | E2E mIoU | K>=4 FC@1 | K>=6 FC@1 | ΔFC@1 vs R0 (CI95) | Cứu / Phá |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Chuỗi VPG 3-Backbone Chuẩn (Baseline Cố định Retrieval) | 92.00% | 29.00% | 8.00% | 56.39% | 52.38% | 14.16% | 0.00% | Baseline | — |
| Tái định vị cũ (Tái lập lỗi double-sigmoid + budget + feature + DP) | 92.00% | 29.00% | 8.00% | 56.50% | 52.10% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] | +0 / -0 |
| Sửa hiệu chuẩn Platt logit thô (giữ model/budget/DP cũ) | 92.00% | 29.00% | 8.00% | 56.50% | 52.31% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] | +0 / -0 |
| Sửa hiệu chuẩn Platt + Sửa ngân sách & ngưỡng chọn sự kiện | 92.00% | 29.00% | 8.00% | 56.39% | 52.34% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] | +0 / -0 |
| Sửa Platt + Ngân sách + Huấn luyện OOF 2 tầng (chưa sửa DP) | 92.00% | 29.00% | 8.00% | 56.39% | 52.34% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] | +0 / -0 |
| Sửa hướng DP quan hệ thời gian (trên cấu hình cũ) | 92.00% | 29.00% | 8.00% | 56.50% | 52.10% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] (trùng R1) | +0 / -0 |
| Tái định vị chọn lọc đầy đủ đã sửa lỗi + DP đa ứng viên | 92.00% | 29.00% | 8.00% | 56.39% | 52.34% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] (trùng R4) | +0 / -0 |
| Chấm điểm ứng viên OOF đã sửa lỗi (Không dùng DP) | 92.00% | 29.00% | 8.00% | 56.39% | 52.38% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] (trùng R0) | +0 / -0 |
| DP đa ứng viên đã sửa lỗi (Không dùng scorer học, Training-free) | 92.00% | 29.00% | 8.00% | 56.39% | 52.36% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] | +0 / -0 |
| Co giãn độ dài quanh tâm cố định (Bất biến tâm) | 92.00% | 29.00% | 8.00% | 56.39% | 52.38% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] | +0 / -0 |
| Tái định vị tâm giữ nguyên độ dài (Bất biến độ dài) | 92.00% | 29.00% | 8.00% | 56.39% | 52.38% | 14.16% | 0.00% | +0.00pp [+0.00, +0.00] (trùng R0) | +0 / -0 |

## Giao thức B — Toàn chuỗi End-to-End (Cho phép cập nhật tín hiệu xếp hạng)

| Phương pháp | Video Hit@1 | Full-Chain Hit@1 | Strict Hit@1 | PE tIoU>=0.5 | K>=6 FC@1 | ΔFC@1 vs R0_e2e (CI95) | Cứu / Phá | P50 (ms) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Chuỗi VPG 3-Backbone Chuẩn (Baseline Đông Cứng) | 92.00% | 29.00% | 8.00% | 56.39% | 0.00% | Baseline | — | 346.2 | 518.5 |
| Tái định vị chọn lọc đầy đủ đã sửa lỗi + DP (E2E) | 92.00% | 29.00% | 8.00% | 56.96% | 0.00% | +0.00pp [+0.00, +0.00] | +0 / -0 | 428.3 | 517.8 |
| Tái định vị chọn lọc OOF không DP (E2E) | 91.00% | 27.50% | 8.00% | 56.27% | 0.00% | -1.50pp [-3.50, +0.00] | +0 / -3 | 427.9 | 517.8 |
| DP đa ứng viên đã sửa lỗi không scorer học (E2E) | 91.50% | 29.50% | 8.00% | 57.08% | 0.00% | +0.50pp [+0.00, +1.50] | +1 / -0 | 441.1 | 517.8 |
| Tái định vị đầy đủ đã sửa lỗi trên mã hóa trực tuyến (Online E2E) | 91.00% | 28.00% | 7.50% | 51.44% | 3.03% | -1.00pp [-5.00, +3.00] | +7 / -9 | 1345.4 | 502.2 |
