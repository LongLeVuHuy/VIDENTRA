# Báo Cáo Tiến Độ & Kết Quả Sửa Lỗi Full-Chain Hit@1 (`VIDENTRA`)

> **Thời điểm lập báo cáo:** `28/11/2026 15:52 (UTC+7)`  
> **Trạng thái thực thi:** **Đã dừng toàn bộ tác vụ nền (`0` task đang chạy)** để lưu trạng thái hiện tại, sẵn sàng tiếp tục ở lượt làm việc sau.  
> **Phần cứng đo thực tế:** `NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)`, `32 GB RAM` (`HF_HUB_OFFLINE=1`, Local-First, chạy tuần tự từng pha).  
> **Nguyên tắc Zero Leakage `40/40/20`:** Toàn bộ chẩn đoán, huấn luyện bổ sung (`train_clean` `2.100/300`) và ablation/kiểm chứng trong đợt này chỉ dùng **`Tune`**. Hai tập **`Test`** và **`fresh_test`** chưa từng bị chạm tới.

---

## 1. Tóm Tắt Trạng Thái Hiện Tại Theo `ANTIGRAVITY_FULL_CHAIN_PLAN.md`

### Đã hoàn thành
1. **Bước 0 — Tái lập mốc đối chứng & Provenance:** Khóa receipt ([`receipt.json`](work/experiments/full_chain_v3_abcd_20261128/receipt.json)), kiểm tra `trace_off_on_parity_ok = true` (`0` sai khác trên `5` truy vấn đầu), tái lập mốc Rules + `Grounder v3` (`159/200` đúng video top 1, `38/200` Full-Chain Hit@1, `47/200` Given-Video).
2. **Bước 1 — Phân loại nguyên nhân A/B/C/D trên `121` ca đúng video nhưng trượt chuỗi:** Hoàn tất 100% phép phân rã loại trừ lẫn nhau (`A+B+C+D = 121`) kèm ví dụ ẩn nhãn ([`abcd_report.json`](work/experiments/full_chain_v3_abcd_20261128/abcd_report.json)).
3. **Bước 2, 3 & 4b — Sửa đường truyền, thêm telemetry, vector hóa loss xếp hạng chuỗi & huấn luyện `Grounder v4`:**
   - Bổ sung `extract_top_emission_spans`, `direct_high_res`, `trace_out` trong [`src/videntra/localization/span_grounder.py`](src/videntra/localization/span_grounder.py).
   - Bổ sung telemetry chọn backend & isolation namespace trong `TextEmbeddingDiskCache(namespace=...)` tại [`src/videntra/retrieval/unified_pipeline.py`](src/videntra/retrieval/unified_pipeline.py) (chưa tự thay đổi default serving `grounder_v3` / `grid_m=48`).
   - Vector hóa hoàn toàn `_compute_batch_chain_rank_loss` (tăng tốc >`2.4x` mỗi epoch trên RTX 3060) và hỗ trợ `--direct-high-res` / `--receipt-dir` tại [`scripts/train_grounder_v4_rank.py`](scripts/train_grounder_v4_rank.py) + [`scripts/run_activitynet_grounder_upgrade.py`](scripts/run_activitynet_grounder_upgrade.py).
   - Huấn luyện xong 3 biến thể trên `train_clean` (`2.100/300`, 3 seeds `42, 102, 202` + `SpanGrounderLGBM`): `grounder_v4_1bb`, `grounder_v4_1bb_rank`, `grounder_v4_3bb_rank`.
   - Bổ sung unit test Step 2.4 và vượt qua **`43 passed in 9.31s`** trên bộ kiểm thử mục tiêu.
4. **Ablation đơn thành phần (`11` cấu hình) trên `Tune (200q)` cố định thứ hạng video:** Hoàn tất tại [`ablation_report.json`](work/experiments/full_chain_v4_ablations_20261128/ablation_report.json) với **parity 100%** (`38/200`).
5. **Kiểm chứng thực tế qua Unified Pipeline (`Tune 200q` với Stage 1–6 rerank thật):** Chạy xong cho ứng viên local đứng đầu (`grounder_v4_3bb_rank` + `grounder_v2_grid_m=128`) tại [`unified_tune_candidate.json`](work/experiments/full_chain_v4_ablations_20261128/unified_tune_candidate.json).

### Chưa thực hiện (tạm dừng tại đây để viết báo cáo)
- Chưa promote mặc định `grounder_v4_3bb_rank` + `grid_m=128` vào [`src/videntra/retrieval/unified_pipeline.py`](src/videntra/retrieval/unified_pipeline.py) và chưa ghi đè [`benchmark/local_unified_benchmark_results.json`](benchmark/local_unified_benchmark_results.json) / [`README.md`](README.md).
- Chưa chạy kiểm chứng `Valid-Confirm` (do trên nhánh 3-backbone ở Tune `200q`, chưa có cấu hình nào vượt `Grounder v3 (3-bb M=48)` trên **cả tổng tập và `K>=4`**; xem phân tích Mục 4).
- Chưa cập nhật [`docs/PROGRESS.md`](docs/PROGRESS.md), chưa chạy lại toàn bộ suite `pytest` cuối (kể cả `tests/ranking/test_vlm_p0_p1_upgrades.py`) và chưa commit Git.

---

## 2. Kết Quả Bước 0 & Bước 1 — Chẩn Đoán `121` Chuỗi Trượt (`Grounder v3` Local Baseline)

- **Tái lập trên `Tune (200q)` (`Rules + Grounder v3`):** Đúng video top 1 = **`159/200`**, Sai video = `41/200`, Full-Chain Hit@1 = **`38/200 (19.00%)`** (`K=2: 1/1`, `K=3: 32/86 = 37.21%`, `K>=4: 5/113 = 4.42%`), Given-Video = **`47/200 (23.50%)`** -> Còn đúng **`121` chuỗi** (`159 - 38 = 121`) đúng video top 1 nhưng trượt chuỗi.
- **Telemetry backend (`Grounder v3` local):** `197/200` video top 1 chạy `local_siglip2_1bb_ok` (mặc định `multibackbone_features_dir=None`), `3` ca video quá ngắn (`< 8` frames -> `insufficient_frames`, trong đó có `1` ca đúng video thuộc nhóm `A`).

### 2.1. Bảng Phân Loại Độc Lập A / B / C / D (`121` ca, `A+B+C+D = 121`)

| Nhóm nguyên nhân | Tổng (`121` ca) | Tỷ lệ / `121` | `K = 3` (`36` ca trượt / `68` đúng video) | `K >= 4` (`85` ca trượt / `90` đúng video) | Kết luận kỹ thuật |
|---|---:|---:|---:|---:|---|
| **A. Thiếu đầu ra / fallback** | `1` | `0.83%` | `1` | `0` | Video `< 8` keyframes không chạy Grounder |
| **B. Thiếu span đạt `tIoU >= 0.5` trong `top5 U {dp}`** | **`100`** | **`82.64%`** | **`27`** | **`73`** | Chiếm đa số tuyệt đối; tập trung ở `B1` |
| &nbsp;&nbsp;• **`B1`:** Full grid `M=48` CÓ span `tIoU >= 0.5`, nhưng `top5 U {dp}` trượt >=1 clause | **`82`** | **`67.77%`** | **`23`** | **`59`** | **Nút cổ chai #1:** Thứ hạng emission / scorer span bỏ sót span đúng |
| &nbsp;&nbsp;• **`B2`:** Ngay cả full grid `M=48` cũng thiếu span `tIoU >= 0.5` ở >=1 clause | `18` | `14.88%` | `4` | `14` | Cần tăng độ phân giải `M=128` hoặc khớp đặc trưng |
| **C. Không ghép được chuỗi hợp lệ** (`C1=0`, `C2=0`) | **`0`** | **`0.00%`** | `0` | `0` | Ràng buộc cứng DP **không** chặn đường đúng (loại trừ nhánh 4a) |
| **D. Chọn sai chuỗi** (đã có đường hợp lệ qua cả evaluator & solver) | **`20`** | **`16.53%`** | **`8`** | **`12`** | **Nút cổ chai #2:** Mục tiêu DP ưu tiên nhầm chuỗi (`serving >= valid` ở `20/20`) |

### 2.2. Phân Tích Chuyên Sâu Nhóm `K >= 4`, Độ Sai Lệch Span & Kiểm Chứng Điểm Nhóm `D`

| Chỉ số chẩn đoán (`121` chuỗi trượt) | Toàn tập (`121` ca) | Chuỗi `K = 3` (`36` ca) | Chuỗi `K >= 4` (`85` ca) |
|---|---:|---:|---:|
| Lỗi thuần thứ tự (`0` span trượt nhưng sai `strict_order_pairs`) | `0` | `0` | `0` |
| Số sự kiện trượt trên mỗi chuỗi (`0` / `1` / `>=2`) | `0` / `27` / `94` | - | - |
| Số span trượt có đối ứng GT | `360` | `71` | `289` |
| Median `tIoU` của các span trượt | `0.2218` | `0.2506` | `0.2106` |
| Median sai lệch biên đầu (`start_err`) | `9.785 s` | `11.810 s` | `8.974 s` |
| Median sai lệch biên cuối (`end_err`) | `11.700 s` | `14.050 s` | `10.903 s` |
| **Median tỷ số độ dài dự đoán / nhãn (`dur_ratio`)** | **`2.2157x`** | **`2.7142x`** | **`2.1849x`** |

- **Kiểm tra DP nhóm `D` (`20/20` ca):** `serving_ge_valid_count = 20/20`, `valid_gt_serving_count_dp_bug_check = 0`, sai số tái tính mục tiêu DP `max_score_parity_err = 0.0`, chênh lệch điểm trung vị `serving - best_valid = +0.047206` -> Solver tìm đúng cực đại toàn cục, nguyên nhân hoàn toàn thuộc hàm chấm điểm (Bước 4b).
- **Ví dụ ẩn nhãn đại diện từng nhóm (từ `abcd_report.json`):**
  - `A` (`ex_A_3`, `k_ev=3`): `n_spans=3`, `has_trace=false` (rơi fallback vì video dưới ngưỡng frame).
  - `B1` (`ex_B1_3`, `k_ev=3, m_v=48`): Số span `tIoU >= 0.5` trong `top5 U {dp}` = `[0, 6, 5]`, trong khi trên full grid `M=48` là **`[16, 466, 50]`** — clause 0 có tới `16` span đạt trên lưới nhưng bị đẩy khỏi top 5.
  - `B2` (`ex_B2_3`, `k_ev=3, m_v=48`): Số span đạt trên `top5` = `[3, 0, 0]`, trên full grid `M=48` = `[301, 0, 0]` — lưới `M=48` không tạo nổi biên đạt cho 2 clause sau.
  - `D` (`ex_D_>=4`, `k_ev=4`): Chuỗi serving đạt `1.2333` với `[0.0–14.67, 9.67–49.17, 49.17–103.17, 103.17–130.0]s` so với chuỗi khả thi tốt nhất đạt `1.1745` (`[0.0–14.67, 9.67–49.17, 47.17–91.67, 94.33–130.0]s`).

---

## 3. Kết Quả Huấn Luyện `Grounder v4` Trên RTX 3060 (`train_clean` `2.100/300`)

Cả 3 mô hình đều train 35 epochs trên `train_clean` (`2.100` train / `300` internal val, 3 seeds `42, 102, 202`) + `SpanGrounderLGBM`, đều gói gọn trong ngân sách `6 GB VRAM`:

| Biến thể đã huấn luyện | Chế độ đặc trưng train | Chain Rank Loss (`margin=0.12`) | Thời gian (3 seeds + LGBM) | Peak VRAM (alloc / reserved) | Internal Val `chain Hit@1` (`s42 / s102 / s202`) | Thư mục lưu |
|---|---|---:|---:|---:|---|---|
| **Grounder v3** (Champion cũ) | `3bb` (`pe_bigg+pe_l+sig400`) | `0.00` | `250.80 s` | `1,375 / 2,660 MiB` | `0.3533 / 0.3467 / 0.3567` | [`grounder_v3`](work/activitynet_videocomp_20261124/grounder_v3) |
| **Grounder v4-1bb** | `1bb_sig400` (khớp local) | `0.00` | `290.97 s` | `1,384 / 2,668 MiB` | **`0.3767 / 0.3700 / 0.3567`** | [`grounder_v4_1bb`](work/activitynet_videocomp_20261124/grounder_v4_1bb) |
| **Grounder v4-1bb + ChainRank** | `1bb_sig400` | `0.15` (`1,957` cặp) | `362.01 s` | `1,384 / 2,670 MiB` | `0.3500 / 0.3500 / 0.3567` | [`grounder_v4_1bb_rank`](work/activitynet_videocomp_20261124/grounder_v4_1bb_rank) |
| **Grounder v4-3bb + ChainRank** | `3bb` (`pe_bigg+pe_l+sig400`) | `0.15` (`1,957` cặp) | `327.40 s` | `1,384 / 2,670 MiB` | `0.3400 / 0.3500 / 0.3433` | [`grounder_v4_3bb_rank`](work/activitynet_videocomp_20261124/grounder_v4_3bb_rank) |

*(Ghi chú: Đã hủy sớm lần chạy unvectorized `w_rank=0.35, margin=0.25` do scale margin quá lớn ~5x so với khoảng cách điểm thực `0.047` ở nhóm D và chậm ~`8.5s/epoch`; bản vector hóa với `w_rank=0.15, margin=0.12` chạy nhanh hơn `>2.4x` và hội tụ ổn định).*

---

## 4. Bảng Ablation Đơn Thành Phần Trên `Tune (200q)` Với Thứ Hạng Video Cố Định

Nguồn đo: [`ablation_report.json`](work/experiments/full_chain_v4_ablations_20261128/ablation_report.json) (dùng chung 1 tập top-20 video cố định của baseline để cô lập thuần túy chất lượng localization).

| Phương pháp | Full-Chain Hit@1 (`tIoU >= 0.5`) | `K = 3` (`86`q) | `K >= 4` (`113`q) | Given-Video Hit@1 | Per-Event `tIoU >= 0.5` | Cứu / Mất vs Baseline (theo nhóm) | CI95 (`source_group_id`) | Latency Med / P95 | Peak VRAM |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| **Grounder v3 (local 1-backbone, M=48, Baseline)** | 19.00% (`38/200`) | 37.21% (`32/86`) | 4.42% (`5/113`) | 23.50% | 38.55% | - | - | 359.6 / 729.5 ms | 720 MiB |
| **Grounder v4 train 1-backbone (local 1-bb, M=48)** | 22.00% (`44/200`) | **40.70%** (`35/86`) | 7.08% (`8/113`) | 27.50% | 39.70% | `10` (`D:9, B1:1`) / `4` | [-0.50%, +7.00%] | **324.3** / 692.3 ms | **680 MiB** |
| **Grounder v4 1-backbone + ChainRank (local 1-bb, M=48)** | 21.50% (`43/200`) | 38.37% (`33/86`) | 7.96% (`9/113`) | 27.50% | 39.47% | `9` (`D:8, B1:1`) / `4` | [-1.00%, +6.00%] | 329.0 / **681.5 ms** | **680 MiB** |
| **Grounder v4 3-backbone + ChainRank (local 1-bb, M=48)** | 22.00% (`44/200`) | 39.53% (`34/86`) | 7.96% (`9/113`) | 28.00% | 40.05% | `6` (`D:5, B1:1`) / **`0`** | **[+1.00%, +5.50%]** | 348.9 / 752.3 ms | **680 MiB** |
| **Grounder v4 3-backbone + ChainRank (local 1-bb, M=128 nội suy)** ★ | **23.00%** (`46/200`) | **40.70%** (`35/86`) | **8.85%** (`10/113`) | 28.00% | 40.28% | `10` (`D:9, B1:1`) / `2` | **[+1.00%, +7.50%]** | 587.5 / 1195.7 ms | **680 MiB** |
| **Grounder v4 3-backbone + ChainRank (local 1-bb, M=128 chấm trực tiếp)** | 22.00% (`44/200`) | 39.53% (`34/86`) | 7.96% (`9/113`) | 26.00% | 40.16% | `11` (`D:8, B1:3`) / `5` | [-1.00%, +7.00%] | 670.0 / 1326.7 ms | 1,180 MiB |
| **Grounder v4 3-backbone + ChainRank (local 1-bb, M=48 + tinh chỉnh biên)** | 22.50% (`45/200`) | 39.53% (`34/86`) | **8.85%** (`10/113`) | 28.00% | 39.70% | `7` (`D:6, B1:1`) / **`0`** | **[+1.49%, +6.00%]** | 478.5 / 982.2 ms | **680 MiB** |
| **Grounder v3 (3-backbone Tune Hook, M=48)** | **23.50%** (`47/200`) | **44.19%** (`38/86`) | 7.08% (`8/113`) | **31.50%** | **44.65%** | `13` (`D:10, B1:3`) / `4` | **[+0.50%, +8.50%]** | 392.6 / 740.8 ms | **680 MiB** |
| **Grounder v3 (3-backbone Dense-128 chấm trực tiếp)** | 20.00% (`40/200`) | 38.37% (`33/86`) | 5.31% (`6/113`) | 26.50% | 44.19% | `9` (`D:7, B1:2`) / `7` | [-3.00%, +5.00%] | 759.1 / 1537.4 ms | 1,180 MiB |
| **Grounder v4 3-backbone + ChainRank (3-bb Tune Hook, M=48)** | 21.50% (`43/200`) | 38.37% (`33/86`) | 7.96% (`9/113`) | 29.00% | 43.84% | `12` (`D:9, B1:3`) / `7` | [-2.00%, +7.00%] | 390.0 / 731.5 ms | **680 MiB** |
| **Grounder v4 3-backbone + ChainRank (3-bb Dense-128 chấm trực tiếp)** | 23.00% (`46/200`) | 41.86% (`36/86`) | 7.96% (`9/113`) | 30.00% | 44.53% | `13` (`D:8, B1:5`) / `5` | [0.00%, +8.00%] | 748.0 / 1472.1 ms | 1,180 MiB |

### Nhận xét rút ra từ Ablation
1. **Trên chế độ mặc định Local 1-Backbone (`SigLIP2-Base-224`):**
   - `Grounder v4-3bb + ChainRank` kết hợp lưới `M=128` nội suy (`direct_high_res=False`) đạt **`46/200 (23.00%)`** (`+8` ca ròng, `CI95 = [+1.00%, +7.50%]` có ý nghĩa thống kê `> 0`), nâng `K=3` lên `40.70%` và **nhân đôi `K>=4` từ `4.42%` lên `8.85%`** mà vẫn giữ `680 MiB` VRAM.
   - `M=128` **nội suy** (`46/200`, `680 MiB`) vượt **`M=128` chấm trực tiếp** (`44/200`, `1,180 MiB`) vì `CrossEventSpanNet` được huấn luyện ở `base_m=48`; giữ nguyên nhánh neural ở lưới `48` rồi nội suy sang `128` để `SpanGrounderLGBM` và `DP` tinh chỉnh biên ổn định hơn.
   - Tinh chỉnh biên cục bộ trên `M=48` (`Step 3.3`) đạt **`45/200 (22.50%)`** với **`0` ca mất (`+7` ròng, `CI95 = [+1.49%, +6.00%]`)** và độ trễ trung vị thấp hơn `M=128` toàn phần (`478.5 ms` vs `587.5 ms`).
   - Đa số ca được cứu ở cả nhánh `v4` (`D: 8–10`) đến từ nhóm **`D`** (giải đúng ranking chuỗi); nhóm `B1` mới cứu được `1–5` ca vì cả `v3` lẫn `v4` vẫn đánh giá trên feature `train_clean` 3-backbone và lưới `M=48` khi train neural net.
2. **Trên nhánh 3-Backbone (`Tune Hook`):** `199/200` video top 1 khớp shard 3-backbone (`exact=645`, `norm=221`, chỉ `1` ca thiếu clause). Tuy nhiên chưa có ứng viên `3-bb` nào vượt được `Grounder v3 (3-bb M=48)` (`47/200`) về tổng thể (vì `v4` mới train `1` cấu hình `w_rank=0.15, margin=0.12` hơi làm giảm `K=3` trên 3-backbone dù cải thiện `K>=4` lên `7.96%`).

---

## 5. Kết Quả Kiểm Chứng End-to-End Qua `UnifiedMultimodalSearchPipeline`

Chạy ứng viên local thắng cuộc (**`Grounder v4-3bb + ChainRank`, `grid_m=128`**) qua toàn bộ Stage 1–6 rerank của `scripts/benchmark_local_unified.py` (`--skip-llm-chunking --run-vlm-slice 0`):

| Phương pháp (`Tune`, `200`q AN + `20`q YC2) | Video Hit@1 | Recall@20 | Full-Chain Hit@1 (`tIoU >= 0.5`) | Full-Chain Hit@5 | Given-Video Hit@1 | `K = 3` (`86`q) | `K >= 4` (`113`q) | Per-Event `tIoU >= 0.5` | Latency Med | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unified + Rules + Grounder v3 (`M=48`, Baseline đang lưu)** | **80.00%** | 99.50% | 19.50% (`39/200`) | 23.00% | 23.50% (`47/200`) | 37.21% (`32/86`) | 5.31% (`6/113`) | 39.01% | **1,859.7 ms** | 898 MiB |
| **Unified + Rules + Grounder v4-3bb + ChainRank (`M=128`)** ★ | 79.50% | 99.50% | **22.00% (`44/200`)** | **27.50%** | **28.00% (`56/200`)** | **39.53% (`34/86`)** | **7.96% (`9/113`)** | **40.28%** | 2,502.8 ms | 898 MiB |
| **Unified + Qwen2.5-1.5B Aligned v2 + Grounder v3 (`M=48`)** | **79.00%** | 99.50% | 19.00% (`38/200`) | 22.00% | 23.00% | 36.05% | 5.31% | 38.55% | **1,858.7 ms** | 1,668 MiB |
| **Unified + Qwen2.5-1.5B Aligned v2 + Grounder v4-3bb + ChainRank (`M=128`)** ★ | 78.00% | 99.50% | **20.00% (`40/200`)** | **25.00%** | **26.00%** | 36.05% | **7.08%** | **39.47%** | 2,499.6 ms | 1,668 MiB |

- Trên **`YouCook2 (20q)` (`Rules`):** giữ nguyên `Video Hit@1 = 80.00%`, `Recall@20 = 100.00%`, `MRR@20 = 0.8850`.
- Trên **`ActivityNet Rules`**, ứng viên mới tăng **`+2.50 pp` Full-Chain Hit@1 (`39 -> 44/200`)**, **`+4.50 pp` Full-Chain Hit@5**, **`+4.50 pp` Given-Video (`47 -> 56/200`)**, tăng đồng thời cả **`K=3` (`+2.32 pp`)** lẫn **`K>=4` (`+2.65 pp`, tăng 50% tương đối)**, giữ đỉnh VRAM không đổi (`898 MiB`), đánh đổi `+643 ms` độ trễ trung vị do `grid_m=128`.

---

## 6. Trạng Thái Mã Nguồn, Kiểm Thử & Artifacts Hiện Có

- **Mã nguồn lõi đã chỉnh sửa (chưa commit):**
  - [`src/videntra/localization/span_grounder.py`](src/videntra/localization/span_grounder.py): `extract_top_emission_spans`, `direct_high_res`, `trace_out`.
  - [`src/videntra/retrieval/unified_pipeline.py`](src/videntra/retrieval/unified_pipeline.py): telemetry backend, `enable_grounder_trace`, `grounder_direct_high_res`, `TextEmbeddingDiskCache(namespace=...)`. *(Defaults sản phẩm vẫn đang giữ `grounder_v3`, `grounder_v2_grid_m=48`)*.
  - [`scripts/train_grounder_v4_rank.py`](scripts/train_grounder_v4_rank.py), [`scripts/diagnose_v3_abcd.py`](scripts/diagnose_v3_abcd.py), [`scripts/run_v4_tune_ablations.py`](scripts/run_v4_tune_ablations.py), [`scripts/run_activitynet_grounder_upgrade.py`](scripts/run_activitynet_grounder_upgrade.py), [`scripts/benchmark_local_unified.py`](scripts/benchmark_local_unified.py).
  - Tests: [`tests/localization/test_span_grounder.py`](tests/localization/test_span_grounder.py), [`tests/retrieval/test_full_chain_upgrades.py`](tests/retrieval/test_full_chain_upgrades.py).
- **Kiểm thử gần nhất đã chạy sau chỉnh sửa code lõi:**
  - `.\.venv\Scripts\python.exe -B -m pytest -q tests/evaluation/test_multievent_evaluator.py tests/evaluation/test_vlm_capture_representative.py tests/localization/test_span_grounder.py tests/retrieval/test_multievent_chain.py tests/retrieval/test_full_chain_upgrades.py tests/retrieval/test_unified_pipeline.py` -> **`43 passed in 9.31s`**.
- **Artifacts quan trọng được bảo toàn nguyên vẹn:**
  - Chẩn đoán A–D: [`work/experiments/full_chain_v3_abcd_20261128/`](work/experiments/full_chain_v3_abcd_20261128/)
  - Ablation & Unified Tune Candidate: [`work/experiments/full_chain_v4_ablations_20261128/`](work/experiments/full_chain_v4_ablations_20261128/)
  - Checkpoints (`v2`, `v3`, `v4_1bb`, `v4_1bb_rank`, `v4_3bb_rank`): [`work/activitynet_videocomp_20261124/`](work/activitynet_videocomp_20261124/)

---

## 7. Việc Cần Làm Tiếp Khi Tiếp Tục

1. **Chốt quyết định Promote mặc định local & Re-benchmark chính thức:**
   - Nếu chấp nhận mức đánh đổi latency (`1.86s -> 2.50s` median), promote mặc định trong [`unified_pipeline.py`](src/videntra/retrieval/unified_pipeline.py) sang `grounder_v4_3bb_rank` + `grounder_v2_grid_m=128` (`44/200` Full-Chain Hit@1, `7.96%` ở `K>=4`) hoặc `M=48 + Grounder v4-3bb` (`348.9 ms`, `0` ca mất so với baseline) tùy ưu tiên tốc độ/độ chính xác, sau đó chạy lại [`benchmark_local_unified.py`](scripts/benchmark_local_unified.py) (kèm `Phase C Qwen2.5-VL-3B NF4` slice `30q`).
2. **Hướng nâng trần `B1` (`82/121`) & `dur_ratio = 2.22x` ở bước tiếp theo (nếu muốn đẩy vượt ngưỡng `25–30%+`):**
   - Trong `Grounder v4`, 82 ca `B1` mới giảm nhẹ vì `SpanNet` vẫn dự đoán span rộng gấp ~`2.2x` GT và trên `M=128` vẫn đang nội suy từ `48`. Huấn luyện `CrossEventSpanNet` trực tiếp trên lưới `M=128` hoặc phạt/hiệu chuẩn trực tiếp tỷ lệ độ dài span (`dur_ratio` / duration penalty) là hướng nhắm thẳng vào `B1`.
3. **Khóa nghiệm thu cuối:**
   - Chạy đủ 4 bộ test xác minh cuối (gồm `tests/ranking/test_vlm_p0_p1_upgrades.py`).
   - Cập nhật [`docs/PROGRESS.md`](docs/PROGRESS.md) và [`README.md`](README.md) (nếu đổi benchmark/default), xóa tệp tạm nếu có trước khi commit.
