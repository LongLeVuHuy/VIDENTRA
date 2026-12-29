# Root-Cause Analysis cho Full-Chain Retrieval & Grounding (`Tune 200q`, 2026-12-13)

- **Nguồn dữ liệu đóng băng:** `work/experiments/audit_20261213/{auto,online}.json` (`200` queries, `869` events, `220` gallery videos, seed `20261213`).
- **Receipt phân tích chi tiết:** [`work/experiments/phase3_root_cause_20261213/root_cause_report.json`](../../work/experiments/phase3_root_cause_20261213/root_cause_report.json) · Script read-only: [`scripts/analyze_full_chain_root_causes.py`](../../scripts/analyze_full_chain_root_causes.py).
- **Zero Leakage:** Phân tích hoàn toàn read-only hậu suy luận; không đưa tín hiệu GT vào bất kỳ đường inference nào; không mở `Valid-Confirm`, `Test`, hay `fresh_test`.

---

## 1. Ma trận Nhầm lẫn Video vs. Full-Chain (`200` Queries)

| Trạng thái Video Top-1 \ Full-Chain | `auto` Đạt chuỗi (`FC@1`) | `auto` Trượt chuỗi | `online` Đạt chuỗi (`FC@1`) | `online` Trượt chuỗi |
|---|---:|---:|---:|---:|
| **Đúng Video Top-1** | **58** (`29.0%`) | **125** (`62.5%`) | **55** (`27.5%`) | **126** (`63.0%`) |
| **Sai Video Top-1** | 0 | **17** (`8.5%`) | 0 | **19** (`9.5%`) |

> **Kết luận tầng 1:** `88.0%` tổng số ca thất bại ở `auto` (`125/142`) và `86.9%` ở `online` (`126/145`) xảy ra **sau khi đã chọn đúng video Top-1**.

---

## 2. Phân Rã Đủ 16 Failure Modes

| Failure Mode | `auto` (`183` video đúng, `808` events) | `online` (`181` video đúng, `802` events) | Ghi chú định lượng |
|---|---:|---:|---|
| 1. `wrong_video_retrieval` | 17 | 19 | R@1 `91.5%` / `90.5%` |
| 2. `missing_video_from_shortlist` (ngoài Top-20) | 1 | 2 | R@20 `99.5%` / `99.0%` |
| 3. `incorrect_temporal_ordering` (trên các cặp GT rời rạc) | 12 cặp | 9 cặp | Sai thứ tự monotonic trên cặp không chồng lấn |
| 4. `incorrect_event_decomposition` | 1 | 1 | `k_pred != k_gt` |
| 5. `missing_event` | 6 | 6 | Thiếu `clause_id` tương ứng |
| 6. `duplicate_event` | 0 | 0 | Không có trùng `clause_id` |
| 7. `event_count_mismatch` | 1 | 1 | `K` dự đoán khác `K` GT |
| 8. `over_length_span` (`>2×` / `1.25–2×`) | **237** / 23 (**260**) | **248** / 27 (**275**) | Mode thống trị tuyệt đối |
| 9. `under_length_span` (`<0.5×` / `0.5–0.8×`) | 23 / 13 (36) | 38 / 11 (49) | — |
| 10. `center_displacement_outside_gt` | **195** | **232** | Tâm dự đoán rơi hoàn toàn ngoài `[gs, ge]` |
| 11. `boundary_displacement` (`|Δs|` hoặc `|Δe| > 0.25·dur_gt`) | **311** | **351** | Lệch biên trên đa số sự kiện trượt |
| 12. `event_identity_confusion` (khớp GT khác cùng video) | 43 | 49 | Dự đoán trượt sự kiện `k` nhưng khớp GT `j != k` (`tIoU>=0.5`) |
| 13. `adjacent_event_merging` (2 span kế cận `tIoU > 0.5`) | 26 cặp | 34 cặp | Hai sự kiện liên tiếp nhập chồng lên nhau |
| 14. `simultaneous_event_confusion` | 6 cặp | 11 cặp | Cặp GT giao nhau bị tách rời hoàn toàn |
| 15. `multi_event_semantic_collapse` (`K>=3`, mọi cặp `tIoU>0.5`) | 0 | 0 | Không bị sụp toàn chuỗi, chỉ sụp cục bộ từng cặp |
| 16. `insufficient_temporal_resolution` (`gt_dur < 2Δt`) | `48f`: 102 · `128f`: 37 | `48f`: 107 · `128f`: 37 | `128f` giảm `2.8×` số sự kiện thiếu độ phân giải so với `48f` |

---

## 3. Phân Tầng Theo 12 Trục (`auto` vs `online`)

### 3.1 Theo độ dài chuỗi (`K`), vị trí sự kiện, độ dài sự kiện & thời lượng tương đối (`auto`)

| Trục phân tầng | Nhóm | Tổng (`q` hoặc `ev`) | Video Hit@1 | Event/Chain Hit (`tIoU>=0.5` / `FC@1`) |
|---|---|---:|---:|---:|
| **Exact `K`** | `K=2` | 1 q | 0 (0.0%) | 0 (0.0%) |
| **Exact `K`** | `K=3` | 86 q | 78 (90.7%) | **42 (48.8%)** |
| **Exact `K`** | `K=4` | 57 q | 51 (89.5%) | **11 (19.3%)** |
| **Exact `K`** | `K=5` | 23 q | 22 (95.7%) | **5 (21.7%)** |
| **Exact `K`** | `K>=6` | 33 q | 32 (97.0%) | **0 (0.0%)** |
| **Video Duration** | `<60s` | 32 q | 30 | 8 (25.0%) |
| **Video Duration** | `60–120s` | 58 q | 49 | 16 (27.6%) |
| **Video Duration** | `120–180s` | 57 q | 54 | 17 (29.8%) |
| **Video Duration** | `>=180s` | 53 q | 50 | 17 (32.1%) |
| **Event Duration** | `<5s` | 132 ev | — | **27 (20.5%)** |
| **Event Duration** | `5–15s` | 236 ev | — | **124 (52.5%)** |
| **Event Duration** | `15–30s` | 182 ev | — | 128 (70.3%) |
| **Event Duration** | `>=30s` | 258 ev | — | **212 (82.2%)** |
| **Relative Event Dur** | `<0.10` | 300 ev | — | **98 (32.7%)** |
| **Relative Event Dur** | `0.10–0.25` | 230 ev | — | 161 (70.0%) |
| **Relative Event Dur** | `0.25–0.45` | 163 ev | — | **137 (84.0%)** |
| **Relative Event Dur** | `>=0.45` | 115 ev | — | 95 (82.6%) |
| **Event Position** | `first` (`k=0`) | 183 ev | — | **140 (76.5%)** |
| **Event Position** | `middle` (`0<k<K-1`) | 442 ev | — | **223 (50.5%)** |
| **Event Position** | `last` (`k=K-1`) | 183 ev | — | **128 (69.9%)** |
| **Query Tokens** | `<30` / `30-49` / `50-69` / `>=70` | 21 / 69 / 71 / 39 | 18 / 63 / 65 / 37 | 6 (28.6%) / 24 (34.8%) / 20 (28.2%) / 8 (20.5%) |
| **OCR/ASR DB Presence** | `ocr=1, asr=0` vs `ocr=0, asr=0` | 170 q / 30 q | 155 / 28 | 51 (30.0%) / 7 (23.3%) |
| **GT Pair Overlap** | `disjoint` vs `overlapping` | 493 / 132 cặp | — | 21.1% cặp GT chồng lấn thực sự |

- **Ngôn ngữ & Cached vs Online:** Toàn bộ 200 câu Tune thuộc ngôn ngữ tiếng Anh (`en`); `auto` dùng 3-BB store (`198/200`) + `online sig400` (`2/200`) đạt `29.0%` FC@1 (`56.50%` PE@0.5), trong khi `online` dùng `sig400` cho `200/200` đạt `27.5%` FC@1 (`51.21%` PE@0.5).

---

## 4. Kiểm Chứng 6 Giả Thuyết (H1–H6) & Trần Hình Học Oracle (Chỉ Dùng Trong Evaluator)

| Giả thuyết | Bằng chứng định lượng đo được | Kết luận |
|---|---|---|
| **H1: Over-length là failure mode phổ biến** | `237/317` (`74.8%`, `auto`) và `248/357` (`69.5%`, `online`) sự kiện trượt dài hơn `>2×` GT; nhóm `<5s` chỉ đạt `20.5%` và nhóm tỷ lệ `<0.10` chỉ đạt `32.7%` vs `84.0%` ở nhóm `0.25–0.45`. | **XÁC NHẬN** |
| **H2: Center displacement khiến duration-only không đủ** | `195/317` (`61.5%`, `auto`) và `232/357` (`65.0%`, `online`) sự kiện trượt có tâm nằm ngoài GT. Trần hình học: **Duration-only = `83/200 (41.5%)` (`auto`) / `72/200 (36.0%)` (`online`)**, trong khi **Center re-localization ceiling = `182/200 (91.0%)` / `180/200 (90.0%)`**. | **XÁC NHẬN** |
| **H3: 1–2 sự kiện yếu làm hỏng phần lớn chuỗi dài** | Trong `125` chuỗi sai trên video đúng (`auto`): `48` chuỗi trượt **1 sự kiện** (`weak1_oracle = 106/200 = 53.0%`), `31` chuỗi trượt **2 sự kiện** (`weak2_oracle = 137/200 = 68.5%`). Riêng `K>=4` (`93` ca sai video đúng): `27` trượt 1, `22` trượt 2 (`49/93 = 52.7%`). Riêng `K>=6` (`32` ca): `8` trượt 1, `5` trượt 2 (`13/32 = 40.6%`). | **XÁC NHẬN** |
| **H4: C2F theo video chưa đủ tập trung vào sự kiện khó** | Trên lưới `dense128` hiện tại (không cần thêm feature mới), top-5 đỉnh cục bộ cosine chứa ít nhất 1 đỉnh nằm trong GT và đạt được `tIoU>=0.5` cho **`215/317` (`67.8%`) sự kiện trượt (`auto`)** và **`255/357` (`71.4%`) (`online`)** (`top1_peak_inside_gt = 122 / 153`). Tuy nhiên z-score đỉnh đơn `dense128_zpeak` giữa hit (`2.1153`) và miss (`2.2236`) không tách biệt một mình → cần kết hợp nhiều tín hiệu bất định và chỉnh biên. | **XÁC NHẬN CÓ ĐIỀU KIỆN** |
| **H5: Event representation bị ảnh hưởng bởi temporal position bias** | Sự kiện `middle` chỉ đạt **`50.5%`** (`223/442` `auto`; `44.5%` `online`), thấp hơn `first = 76.5%` (`140/183`) và `last = 69.9%` (`128/183`). Tương quan vị trí tương đối dự đoán theo chỉ số `k/(K-1)` đạt `r = 0.9236` (`auto`) / `0.9348` (`online`), cao hơn tương quan thực của GT (`0.8851` / `0.8809`). | **XÁC NHẬN** |
| **H6: Nhạy cảm với cấu trúc câu annotation-style** | `200/200` câu Tune dùng nhiều câu ngắn ngăn cách bởi `. `, nhờ vậy rule splitter đạt `199/200` (`99.5%`) khớp số sự kiện `K` (`k_mismatch = 1`). Khi chuyển sang câu phức tạp một câu hoặc tiếng Việt đảo ngược (`Phase 1` & `Phase 5`), hệ thống phụ thuộc trực tiếp vào chất lượng clause decomposition. | **XÁC NHẬN** |

### Tín hiệu Bất định Không Dùng GT (`Signal Separation` Trên 183 Video Đúng)
- **`seed_consensus` (IoU đồng thuận 3 seed `vpg_sota_v4/rl`):** Hit mean = **`0.8131`** vs Miss mean = **`0.6813`** (`auto`); **`0.8149`** vs **`0.6921`** (`online`).
- **`clause_boundary_precision` (`1 - H(P_start, P_end)`):** Hit mean = **`0.3391`** vs Miss mean = **`0.3044`**.

> **Định hướng trực tiếp cho Phase 4:** Vì `215/317` sự kiện trượt đã có đỉnh rõ trên `dense128` nhưng VPG 3-seed bị kéo lệch tâm về phía `k/(K-1)` và hedge quá rộng trên sự kiện `middle`/`<5s`, cần thiết kế **bộ ước lượng bất định sự kiện đa tín hiệu** để chọn lọc các sự kiện yếu nhất, tìm lại **nhiều đỉnh cục bộ trên toàn hành lang PTS hợp lệ**, chỉnh **biên trái/phải bất đối xứng theo change-point**, và giải mã **DP đa ứng viên bảo toàn quan hệ**.
