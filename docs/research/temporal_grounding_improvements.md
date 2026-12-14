# Báo cáo Nghiên cứu & Cải tiến Định vị Thời gian Thích nghi (Phase 6 — Wave 2A)

## 1. Phân tích Nguyên nhân Gốc từ Phase 2 & Giao thức A
Sau khi sửa toàn bộ lỗi P0 ở Phase 2, dữ liệu đối chứng trên `Tune 200q` (`869` sự kiện, `220` video) cho thấy cấu hình tái định vị chọn lọc cũ bị nghẽn bởi ba nút thắt định lượng:
1. **Độ phủ chọn lọc thấp:** Với `uncertainty_thresh = 0.35`, `budget = 2` trên xác suất Platt đã hiệu chuẩn, mô hình chỉ chọn `62` sự kiện (`miss_selected_recall = 11.25%`), bỏ sót `88.75%` sự kiện sai (đặc biệt ở chuỗi dài `K >= 4`, `K >= 6`).
2. **Độ vươn ứng viên (Oracle Reachability) hẹp:** Bộ sinh heuristic cũ (`full_selective`) chỉ chứa ít nhất 1 ứng viên `tIoU >= 0.5` trong **`33.33%`** các sự kiện sai được chọn.
3. **Neo bám `is_original_vpg` / `iou_with_base`:** Bộ chấm điểm cũ khóa chặt vào span gốc khiến bộ giải hầu như không dám hoán đổi ngay cả khi phát hiện đúng ứng viên tốt hơn.

## 2. Phương pháp Đề xuất & Thích nghi từ Tài liệu (2024–2026)
Dựa trên tổng hợp tài liệu (`docs/research/continuous_literature_review.md`), chúng tôi triển khai hai lớp cải tiến phối hợp:

### A. Tầng Hậu xử lý: Multi-Hypothesis `vpg_multihyp` + Unbalanced Sinkhorn OT + Adaptive Budget
- **Sinh đa giả thuyết (`vpg_multihyp`):** Bổ sung các ứng viên trực tiếp từ phân phối biên nơ-ron VPG (`top-4 × top-4` cặp mode `(p_start, p_end)`), các thành phần liên thông của đầu ra foreground `inside_probs` tại ngưỡng `{0.35, 0.50, 0.65}`, span từng seed (`seed_spans`), và span căn chỉnh từ **Unbalanced Sinkhorn Optimal Transport (`compute_event_frame_ot_alignment`)** có hàng nền *dustbin* (`bg_penalty = 0.15`, damping `0.65`).
- **Kết quả Độ vươn Ứng viên:**
  - Trên `train_clean` 3-BB (`8,932` sự kiện): Oracle recall `tIoU >= 0.5` tăng từ **`71.80%`** (baseline) lên **`89.99%`** (**`+18.19 pp`**).
  - Trên `Tune 200q` (các sự kiện sai được chọn): Oracle reachability tăng từ **`33.33%`** (`G1_full_sel`) lên **`51.20%`** (`G3_ot_multihyp`, **`+17.87 pp`**), còn `miss_selected_recall` tăng từ `11.3%` lên **`53.3%`** nhờ ngân sách khối bất định thích nghi (`uncertainty_mass = 2.0`, `thresh = 0.20`, `max = 6`).
- **Phát hiện Giới hạn (Negative Finding cho Post-hoc Scorer & Hard Strict DP):**
  - Dù huấn luyện LightGBM `lambdarank` trên 20 đặc trưng không thiên lệch (`DEBIASED_CANDIDATE_FEATURE_NAMES`), bảng điểm dựa trên đường cong cosine 1D vẫn vấp phải đánh đổi giữa *sửa lỗi* và *phá sự kiện đang đúng* (tại `anchor = 0.0`, sửa `20` sự kiện nhưng phá `30` sự kiện; tại `anchor = 0.05`, chỉ đạt `FC@1 = 29.50%`, `+2/-1`).
  - Áp dụng phạt chồng lấn cứng hậu kỳ (`strict_overlap_penalty` `0.2..1.0`) vào DP làm tụt mạnh `FC@1` từ `29.50%` xuống `26.00% -> 24.00% -> 23.50%` mà không tăng `Strict FC@1` (`8.00%`).

### B. Tầng Mạng Nơ-ron: VPG v5 (`compute_strict_disjoint_order_loss` + `compute_boundary_focal_distribution_loss` + `K>=4` Boost)
Để giải quyết tận gốc tình trạng chồng lấn giữa các sự kiện tuần tự và biên mờ của chuỗi dài:
1. **`compute_strict_disjoint_order_loss`:** Phạt khả vi `relu(pred[k-1].end - pred[k].start)` chỉ trên các cặp nối tiếp không đồng thời mà GT thực sự tách rời (bảo toàn 100% các cặp `simultaneous` / GT overlap).
2. **`compute_boundary_focal_distribution_loss`:** Focal-weighted KL divergence trên phân phối Gaussian mục tiêu (`sigma=0.03`, `gamma=2.0`) cho biên `p_start_global` / `p_end_global`.
3. **`k4_chain_boost = 1.35`:** Tăng trọng số gradient cho các chuỗi dài `K >= 4`.
4. **Dữ liệu huấn luyện sạch:** Khởi tạo từ `vpg_sota_v4/rl`, fine-tune 12 epochs trên `train_clean + train_clean_ext` (`8,907` train / `300` internal val, 0 overlap với Tune/Valid-Confirm/Test), peak VRAM **`1,116.25 MiB`** (`<< 5,500 MiB`).

## 3. Bảng Kết quả Đối chứng End-to-End trên Tune 200q (`seed=20261213`)

| Phương pháp | VH@1 | FC@1 | Strict FC@1 | PE@0.5 | E2E mIoU | K=3 | K>=4 | K>=6 | ΔFC@1 (CI95) | ΔStrict (CI95) | Cứu / Phá | P50 (ms) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| Chuẩn VPG v4 (Baseline Đông Cứng) | 91.00% | 29.00% | 8.00% | 55.70% | 51.77% | 48.8% | 14.2% | 0.0% | Baseline | Baseline | — | 347.3 | 527.4 |
| VPG v5 (Strict Disjoint + Focal + K>=4) | 91.50% | 27.50% | 11.00% | 57.42% | 52.03% | 44.2% | 15.0% | 0.0% | -1.50pp [-4.00, +1.00] | +3.00pp [+0.50, +6.00] | +2/-5 | 349.8 | 527.9 |
| **VPG v5 + Tái định vị Sinkhorn OT** | **91.50%** | **29.50%** | **12.50%** | **58.11%** | **52.79%** | 47.7% | **15.9%** | **6.1%** | **+0.50pp [-3.50, +4.50]** | **+4.50pp [+1.50, +8.00]** | **+9/-8** | 477.8 | 527.4 |
| VPG v5 Mã hóa Trực tuyến (Online CPU) | 90.50% | 26.00% | 12.00% | 50.75% | 48.01% | 44.2% | 12.4% | 0.0% | -3.00pp [-7.50, +1.50] | +4.00pp [+1.00, +7.50] | +8/-14 | 1205.0 | 510.7 |

## 4. Kết luận Khoa học cho Wave 2A
1. **Tính bổ trợ rõ rệt giữa Mạng nơ-ron (VPG v5) và Tái định vị Thích nghi (Sinkhorn OT):** Riêng `VPG v5` supervised đẩy mạnh `PE@0.5` (`+1.72 pp`) và `Strict FC@1` (`+3.00 pp`) nhưng làm `K=3` giảm nhẹ (`48.8% -> 44.2%`). Khi ghép với tái định vị đa giả thuyết Sinkhorn OT (`V5_plus_G_e2e`), hệ thống đạt cân bằng tốt nhất: đạt toàn bộ **promotion guardrails**, nâng `Strict FC@1` lên **`12.50%`** (`+4.50 pp`, có ý nghĩa thống kê với `CI95 = [+1.50, +8.00] pp`), nâng `PE@0.5` lên **`58.11%`** (`+2.41 pp`), và mở khóa được **`K>=6 = 6.06% (2/33)`** từ `0%` (`PE@0.5` trên `K>=6` tăng `46.24% -> 51.88%`).
2. **Đánh đổi độ trễ:** Tái định vị Sinkhorn OT + LightGBM trên Top-5 video làm `P50` tăng từ `347.3 ms` lên `477.8 ms` (`+130.5 ms`); đây là cấu hình *Accuracy-Best* (ứng viên Champion mới cho bước đánh giá mở `Valid-Confirm` khi được phép), trong khi `VPG v4/rl` hoặc `VPG v5` thuần giữ `P50 ~ 347–350 ms`.
3. **Kỳ vọng tăng thêm:** Vì `VPG v5` mới trải qua supervised fine-tuning (chưa chạy GIRL-RL chain reward trên nền `V5`), kết quả trên cho thấy hướng RL có ràng buộc `Strict Order` giữ nguyên `K=3` là bước tiếp theo tiềm năng.
