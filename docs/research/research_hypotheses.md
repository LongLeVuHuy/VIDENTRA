# Giả Thuyết Nghiên Cứu Wave 2 (Research Hypotheses — 2026-12-14)

Tất cả giả thuyết dưới đây được thiết kế trực tiếp từ phân rã lỗi đã kiểm chứng ở Phase 2 (`benchmark/corrected_relocalization_ablation.json`) và tuân thủ tuyệt đối nguyên tắc Zero Leakage (`train_clean` + `train_clean_ext` để học; chỉ đánh giá trên `Tune 200q`, `seed=20261213`; `Valid-Confirm`, `Test`, `fresh_test` giữ niêm phong).

---

### Giả thuyết H-A — Sinh giả thuyết đa nguồn nội tại VPG (`vpg_multihyp`) phá vỡ trần reachability `33.3%`
- **Quan sát:** Bộ sinh ứng viên Phase 2 chỉ dựa trên đỉnh `dense_curve` thô nên chỉ đạt `33.33%` reachability trên các sự kiện sai được chọn (`C_only=2.78%`, `D_only=16.87%`). Khi đầu ra `p_start_global`/`p_end_global` có phân phối hai đỉnh, kỳ vọng `sum(p * tau)` rơi vào vùng nền giữa hai đỉnh.
- **Giả thuyết:** Kết hợp ứng viên trực tiếp từ VPG gồm (1) từng seed riêng lẻ trong ensemble, (2) top-`4×4` cặp cực trị cục bộ của `(p_start_global, p_end_global)`, (3) các thành phần liên thông của `inside_probs` ở các ngưỡng `{0.35, 0.50, 0.65}`, và (4) đỉnh bất đối xứng `dense_curve`, sẽ tăng **candidate oracle reachability trên missed events** vượt rõ rệt mức `51.4%` toàn cục / `33.3%` nhóm chọn.
- **Biến độc lập & Tiêu chí chấp nhận:** So sánh oracle recall@candidate giữa `full_selective` và `vpg_multihyp` trên `Tune 200q`.

### Giả thuyết H-B — Ngân sách chọn lọc thích ứng (`proportional` / `uncertainty_mass` / `threshold_all`) cứu chuỗi dài `K >= 4` và `K >= 6`
- **Quan sát:** Với `max_events_to_refine=2`, chỉ `11.25%` sự kiện sai được chọn, trong khi `18/33` chuỗi `K>=6` trượt ít nhất 3 sự kiện.
- **Giả thuyết:** Cho phép ngân sách tỷ lệ theo `K` hoặc tích lũy khối lượng bất định (`uncertainty_mass` / `threshold_all` với ngưỡng `0.20–0.35`) sẽ mở rộng số chuỗi `K>=4` và `K>=6` có cơ hội sửa chữa mà không làm tăng tỷ lệ phá hỏng sự kiện đúng nếu ghép với bộ chấm ứng viên phi thiên kiến và DP bảo toàn quan hệ.
- **Biến độc lập:** `budget_strategy` ∈ `{fixed, proportional, uncertainty_mass, threshold_all}` và `uncertainty_thresh` ∈ `{0.20, 0.25, 0.30, 0.35}`.

### Giả thuyết H-C — Xếp hạng ứng viên LambdaRank phi thiên kiến + Sinkhorn OT + DP phạt chồng lấn rời rạc
- **Quan sát:** Mô hình hồi quy `candidate_tiou_lgbm` cũ phụ thuộc nặng vào `is_original_vpg` và `iou_with_base`, dẫn tới `R7 == R0`, trong khi `R8_e2e` (training-free + DP) đạt `29.50% FC@1` (`+1/-0`).
- **Giả thuyết:**
  1. Huấn luyện `LambdaRank` loại bỏ hoàn toàn `is_original_vpg` và `iou_with_base` (thay bằng `inside_prob_mean/contrast` và `ot_mass_ratio` từ Sinkhorn OT) giúp chọn đúng ứng viên tốt hơn mà không bị khóa neo giả.
  2. Bổ sung `strict_overlap_penalty > 0` trong `decode_multicandidate_chain_dp` chỉ cho cặp `before`/`after` (giữ nguyên `simultaneous` & `unknown`) cải thiện `Strict Full-Chain Hit@1` trên đường Pareto kiểm soát.

### Giả thuyết H-D — VPG v5 trên dữ liệu sạch mở rộng `9,207` video (`train_clean + train_clean_ext`) với Boundary Focal + Strict Disjoint Order Loss
- **Quan sát:** `vpg_sota_v4/rl` chỉ huấn luyện trên `2,400` video `train_clean` và dùng `compute_order_margin_loss` chủ yếu ràng buộc `s_i <= s_j`, dẫn tới `Strict FC@1 = 8.00%` (trượt `21 pp` so với `29.00%` monotonic) và suy giảm mạnh ở `K>=4` (`14.16%`). Đã xác minh `train_clean_ext` (`6,807` video, `25,132` sự kiện) có **0 chồng lấn** `video_id`/`source_group_id` với `Tune`, `Valid-Confirm`, `Test`, `fresh_test`.
- **Giả thuyết:** Bổ sung `compute_strict_disjoint_order_loss` (chỉ áp dụng cho cặp GT thực sự rời rạc `ge_i <= gs_j`) + `compute_boundary_focal_distribution_loss` (TriDet/DFL) + trọng số tăng cường chuỗi dài `k4_chain_boost` và huấn luyện trên `9,207` video sạch sẽ cải thiện đồng thời `Full-Chain Hit@1`, `Strict Full-Chain Hit@1`, `K>=4`, và `Per-Event Recall` trong ngân sách VRAM `<= 5,500 MiB`.
