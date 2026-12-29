# Tổng hợp Phát hiện Thực nghiệm Toàn chuỗi VIDENTRA (2026-12-14)

Tài liệu này tổng hợp toàn bộ kết quả kiểm chứng thực nghiệm có receipt đối chứng trên **`Tune 200q`** (`200` `source_group_id`, `869` sự kiện, `220` video = `200` ActivityNet + `20` YouCook2 distractors, `seed=20261213`, bootstrap `10,000` lần theo `source_group_id`) và trên các tập huấn luyện sạch `train_clean` (`2,400`) + `train_clean_ext` (`6,807`). `Valid-Confirm`, `Test` và `fresh_test` giữ nguyên niêm phong.

## 1. Phase 0–2: Khôi phục Tái lập, Sửa Lỗi P0 và Tái Đánh Giá Kiểm Soát
- **Phase 0 (`aa7e04e`):** Xuất `per_query_strict_hits` từ evaluator chính thức, khôi phục 8 audit test bị loại (`3` irregular PTS + `5` temporal inverse), khóa snapshot sạch (`48 passed`).
- **Phase 1–2 (`4a2fd57`, `5779ce1`):** Sửa toàn bộ 8 lỗi P0 (`evidence_reliability` bất biến `top_k`, Platt `raw_score=True` giảm Tune `ECE = 0.2399 -> 0.0711` & `Brier = 0.2471 -> 0.1815`, Stage-1->2 OOF `train_clean` cross-fitting, `budget=0` no-op, DP `before`/`after`/`simultaneous` đối xứng brute-force, strict metric nhất quán, guardrail số nguyên, provenance fingerprint).
- **Bài học từ Giao thức A & B (`benchmark/corrected_relocalization_ablation.json`):**
  - Khi sửa lỗi P0 ở các cấu hình tái định vị cũ (`R6`..`R8` trên cố định retrieval), toàn bộ cấu hình giữ nguyên `FC@1 = 29.00%`, `Strict FC@1 = 8.00%` vì ngưỡng chọn lọc cũ (`0.35`, `budget=2`) chỉ chạm được `11.25%` sự kiện sai, còn bộ sinh heuristic cũ chỉ có **`33.33%`** cơ hội chứa span đúng.
  - Ở Giao thức B (E2E), bộ chấm phi huấn luyện kết hợp DP có hướng (`R8_e2e`) nâng nhẹ `FC@1 = 29.50%` (`+1/-0`), `PE@0.5 = 57.08%`, nhưng vẫn giữ nguyên `Strict FC@1 = 8.00%` và `K>=6 = 0.00%`.

## 2. Phase 6: Tái Định Vị Đa Giả Thuyết Sinkhorn OT & Nâng cấp Neural VPG v5 (`f47ea46`)
1. **Bước nhảy Oracle Reachability với `vpg_multihyp` + Unbalanced Sinkhorn OT:**
   - Kết hợp `seed_spans`, `top-4×4` cặp mode `(p_start, p_end)`, thành phần liên thông `inside_probs` (`0.35/0.50/0.65`) và **Unbalanced Sinkhorn OT** có hàng *dustbin* (`compute_event_frame_ot_alignment`):
   - Trên `train_clean` 3-BB (`8,932` sự kiện): Oracle `tIoU >= 0.5` tăng **`71.80% -> 89.99%` (`+18.19 pp`)**.
   - Trên `Tune 200q` (các miss được chọn): Oracle reachability tăng **`33.33% -> 51.20%` (`+17.87 pp`)**, còn `miss_selected_recall` tăng **`11.3% -> 53.3%`** với ngân sách khối bất định `uncertainty_mass = 2.0` (`thresh = 0.20`, `max = 6`).
2. **Phát hiện Âm (Negative Findings) Cần Minh Bạch:**
   - Huấn luyện bộ chấm LightGBM `lambdarank` 20 chiều không thiên lệch (`DEBIASED_CANDIDATE_FEATURE_NAMES`) vẫn gặp **giới hạn phân biệt đặc trưng 1D**: khi tắt phạt neo (`anchor = 0`), sửa được `20` sự kiện sai nhưng phá `30` sự kiện đúng; khi giữ `anchor = 0.05`, Giao thức A trên nền VPG v4 chỉ đạt `FC@1 = 29.50%` (`+2/-1`).
   - Áp đặt `strict_overlap_penalty` cứng ở hậu kỳ DP (`G4_strict_02/05/10`) làm `FC@1` tụt thẳng từ `29.50%` xuống `26.00% -> 24.00% -> 23.50%` mà không cải thiện `Strict FC@1` (`8.00%`).
3. **Đột phá từ Mạng Nơ-ron End-to-End VPG v5 + Kết hợp Sinkhorn OT (`benchmark/adaptive_grounding_results.json`):**
   - Huấn luyện `vpg_v5_strict_focal` (`compute_strict_disjoint_order_loss` + `compute_boundary_focal_distribution_loss` + `k4_chain_boost = 1.35`) trên `train_clean + train_clean_ext` (`8,907` train / `300` val, peak VRAM **`1,116.25 MiB`**):
   - Riêng **`VPG v5` thuần** đẩy `PE@0.5` lên `57.42% (+1.72 pp)` và `Strict FC@1` lên `11.00% (+3.00 pp)`, nhưng chuỗi `K=3` giảm `48.84% -> 44.19%` khiến `FC@1 = 27.50%` (trượt guardrail `-0.5 pp`).
   - Khi ghép **`VPG v5 + Tái định vị Đa giả thuyết Sinkhorn OT` (`V5_plus_G_e2e`)**, cả hai tầng bổ trợ trực tiếp cho nhau và **vượt mọi promotion guardrails**:
     * `Video Hit@1`: **`91.50%`** (`+0.50 pp` vs `R0_e2e`)
     * `Full-Chain Hit@1`: **`29.50%`** (`+0.50 pp`, `+9/-8`, `CI95 = [-3.50, +4.50]`)
     * **`Strict Full-Chain Hit@1`**: **`12.50%`** (**`+4.50 pp`**, `+10 rescued / -1 harmed`, **`CI95 = [+1.50, +8.00]`**, có ý nghĩa thống kê `p < 0.05`!)
     * **`PE tIoU >= 0.5`**: **`58.11%`** (`+2.41 pp`, từ `484` lên `505` sự kiện đúng)
     * **`E2E mIoU`**: **`52.79%`** (`+1.02 pp`), **`K >= 4`**: **`15.93%`** (`+1.77 pp`), **`K >= 6`**: **`6.06% (2/33)`** từ **`0.00% (0/33)`** (`K>=6 PE@0.5` tăng `46.24% -> 51.88%`).
     * Peak VRAM **`527.38 MiB`**, đánh đổi `P50 = 477.78 ms` (`+130.52 ms` so với `347.26 ms` của baseline).

## 3. Phase 7: Dịch Tiếng Việt Bảo Toàn Cấu Trúc & Kiểm Thử Metamorphic 320 Câu (`0b65022`)
- Bằng kỹ thuật **Bảo vệ Literal bằng Sentinel Số học có dấu ngoặc (`"99100"`) + Phân rã Mệnh đề Tiếng Việt trước Dịch + Tái lắp ghép Kết nối Chuẩn hóa + Bảo vệ Mệnh đề 1 Từ** trong [`translator.py`](../../src/videntra/query/translator.py) trên Opus-MT + ViT5 thật (`benchmark/multilingual_robustness.md`):
  - **Tập Dev (128q):** Chính xác số sự kiện `K` tăng **`84.38% -> 99.22% (127/128)`**; nhất quán Metamorphic `K` tăng **`16.67% (1/6) -> 100.00% (6/6)`** (`+83.33 pp`); bảo toàn quan hệ đồng thời `77.78% -> 100.00%`; bảo toàn Literal & Phủ định `100.00%`.
  - **Tập Độc lập Mới (192q):** Chính xác `K` tăng **`83.85% -> 98.96% (190/192)`**; nhất quán Metamorphic `K` tăng **`50.00% (4/8) -> 87.50% (7/8)`**; bảo toàn quan hệ `78.57% -> 100.00%`; Literal & Phủ định `100.00%`; Mean Top-5 Jaccard truy hồi tăng nhẹ `0.2776 -> 0.2806`.
  - **Giới hạn ghi nhận:** Độ tương đồng Top-5 Jaccard giữa truy vấn Việt-dịch và Anh-gốc còn ở mức `~0.27–0.28` do văn phong dịch máy theo từng mệnh đề khác từ vựng so với câu mô tả tự nhiên của người bản ngữ trên không gian `SigLIP2/PE-Core`.

## 4. Phase 8: Độ Tin Cậy Bằng Chứng & Từ Chối Không Đáp Án (`06f29ac`)
- Khắc phục hoàn toàn lỗi trộn xác minh literal với ngưỡng cosine chưa chuẩn hóa của Phase 6 cũ (nơi `AUROC` rớt `0.8411 -> 0.7146` và từ chối nhầm `48.33%`):
  - **Tầng 1 (Exact Literal Verification):** Kiểm tra tiền định `verify_literal_evidence` khi truy vấn yêu cầu literal -> phát hiện **`6/6 = 100.0%`** truy vấn literal không tồn tại ở trạng thái `unknown`.
  - **Tầng 2 (Z-Standardized Platt + Calibrated OOF Event Uncertainty, 5-fold CV trên `80` Tune answerable vs `14` visual OOD):** Đạt **`AUROC = 0.9991`**, **`AUPRC = 0.9998`**, **`Brier = 0.0105`**, **`ECE = 0.0398`** (`Isotonic PAV`: `ECE = 0.0174`), giảm **từ chối nhầm xuống `0.00%` tại ngưỡng `0.50`** và **`1.25%` (`1/80`) tại ngưỡng bắt `100%` no-answer**. *(Lưu ý: bộ no-answer là mẫu synthetic OOD/impossible, không báo cáo như độ chính xác mở ngoài thực tế.)*

## 5. Phase 10: Phân Tích A/B Hoãn Mã Hóa 768d Cùng Commit (`a7501b3`)
- So sánh trực tiếp 3 chế độ `defer_768_encode_mode` trên `Tune 200q`:
  - `always` (`200/200` mã hóa 768d): `VH@1 = 91.00%`, `R@20 = 99.50%`, `FC@1 = 29.00%`, `P50 = 601.29 ms`, `RAM = 9,536.9 MiB`.
  - `deferred` (`0/200` mã hóa 768d): `Top-20 Jaccard = 0.8319` (`179/200` đổi thứ tự/danh sách Top-20 vì bỏ qua `aug_index.search` slots `[20:24]` & 768d repr scoring), **nhưng** giúp `VH@1 = 91.50%`, `R@20 = 100.00%`, `FC@1 = 29.00%`, **`P50 = 348.24 ms` (`-253.05 ms`, nhanh `1.73×`)**, **`RAM = 8,491.1 MiB` (`-1,045.8 MiB`)**.
  - `conditional_fallback` (`152/200` kích hoạt lười): giữ `Top-1` trùng 100% với `always` (`Jaccard = 0.9541`, `0` đổi Top-1), `P50 = 585.85 ms`.
- **Phán quyết:** `deferred` **không phải tối ưu giữ nguyên hành vi ứng viên**, nhưng mang lại đánh đổi Pareto vượt trội cả tốc độ (`-253 ms`), bộ nhớ RAM (`-1.02 GiB`) và `Recall@20` (`100%`), nên giữ làm mặc định có cấu hình lựa chọn rõ ràng.
