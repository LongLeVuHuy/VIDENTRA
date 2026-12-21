# Báo cáo Ablation: End-to-End Combined & Cuộc đua Graph vs Non-Graph

> **Phạm vi & Tuân thủ Zero Leakage:** Toàn bộ số liệu lấy trực tiếp từ receipts đã xác minh trên `Tune 200q` (`N=220` gallery) và `VPRG Dev` (`N=4.885` gallery / `400` đoạn / `1.644` câu). Các phân vùng niêm phong **`Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val`** hoàn toàn chưa chạm.
> **Môi trường phần cứng:** `NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)`, `32 GB RAM` (local-first).
> **Lưu ý thống kê `VPRG Dev`:** Các câu trong cùng đoạn chia sẻ chung hạng video (~`4.1` câu/video); mọi CI95 đều dùng **video-clustered `10.000×` paired bootstrap** (`seed=20261213`). Exact McNemar chỉ áp dụng ở cấp **video** (`VR_R@1`/`VR_R@10`), **không** áp dụng ở cấp câu chưa cluster.

---

## 1. Bảng Tổng hợp Toàn Hệ thống (Graph vs Non-Graph vs Hybrid)

| Phương pháp | Nhóm | Split đánh giá | Chỉ số chính | Chênh lệch (`Δ`, `CI95` cluster `10.000×`) | Compute / VRAM / Latency | Trạng thái |
|---|---|---|---|---|---|---|
| `VPG v5` raw (`3-BB` / `2-BB`) | Baseline (Non-Graph) | `VPRG Dev` (`4.885`) | `R@10@0.5`: `58.94%` / `58.76%` · `VR@10`: `90.75%` / `90.00%` | Baseline | — | Tham chiếu |
| **`VPG v5 + HubCal` (`H-CORE-1 D1-1b`, `0.5*raw + 0.5*train_only_frame_hubcal`)** | **Non-Graph (Track D)** | `VPRG Dev` (`4.885`) | **`R@10@0.5`: `60.16%` (`3-BB`) / `60.22%` (`2-BB`)** · **`VR@1`: `69.25%` / `64.75%`** · **`VR@10`: `92.00%` / `92.25%`** | `3-BB`: `+1.22pp [-0.06, +2.58]` · `2-BB`: **`+1.46pp [+0.12, +2.94]`** (`VR@10 +2.25pp [+0.25, +4.50], vid_p=0.0636`) | **CPU-only, `0 MiB` VRAM, `<1 ms/q`** | **Thắng `4/4` bộ proposals** |
| `VPG v5` transductive `h1` *(KHÔNG single-query invariant)* | Ref Transductive | `VPRG Dev` (`4.885`) | `R@10@0.5`: `60.16%` (`3-BB`) / `59.61%` (`2-BB`) | Không hợp lệ để serving đơn lẻ | Batch corpus-dependent | Chỉ tham chiếu |
| **`H-CORE-4b + D1-1b`** (`48f`, 1-seed) | Non-Graph + Trident | `VPRG Dev` (`4.885`) | `R@10@0.5`: `58.27%` (`3-BB`) / `58.33%` (`2-BB`) · `GT<10s`: **`42.71%`** | vs `H-CORE-4b raw`: `3-BB +1.34pp [+0.00, +2.77]` · `2-BB` **`+1.58pp [+0.18, +3.15]`** | CPU-only `0 MiB` (`D1-1b`) | Xác nhận `D1-1b` (`2/4`) |
| **`H-CORE-5 + D1-1b`** (`48f`, 1-seed) | Hybrid CHNM + Non-Graph | `VPRG Dev` (`4.885`) | `R@10@0.5`: `59.37%` · `R@10@0.7`: `39.72%` | vs `H-CORE-5 raw`: **`+1.46pp [+0.29, +2.80]`** (`32W/8L`) | Eval `196.90 ms`, `66.76 MiB` VRAM | Xác nhận `D1-1b` (`3/4`) |
| **`H-CORE-5b + D1-1b`** (`48f`, 1-seed) | Hybrid CHNM + Non-Graph | `VPRG Dev` (`4.885`) | **`R@10@0.5`: `59.67%`** · **`R@10@0.7`: `40.21%`** · **`R@100@0.7`: `43.25%`** | vs `H-CORE-5b raw`: **`+1.46pp [+0.29, +2.80]`** (`32W/8L`) | Eval `194.39 ms`, `66.76 MiB` VRAM | Xác nhận `D1-1b` (`4/4`) · `HOLD` (`NR-21`) |
| **`[EXPLORATORY] V5 + H-CORE-4b DurGateTight + D1-1b`** (`h4b<0.15 & <0.75*v5`) | Zero-Retrain Fusion | `VPRG Dev` (`4.885`) | **`R@10@0.5`: `60.58%` (`3-BB`) / `60.64%` (`2-BB`)** · **`GT<10s`: `42.61%` / `41.97%`** · **`over>1.5x`: `30.59%` / `28.89%`** | vs `V5+D1-1b`: `+0.43pp [-0.86, +1.73]` (`3-BB`) / `[-0.56, +1.43]` (`2-BB`) | **CPU-only, `0 MiB`, `0.004 ms/para`** | `[EXPLORATORY]` (chờ `Valid-Confirm`) |
| `VPG v5` + `Gq-Lite` (`AC_a_GqLite_Markov1`, `H-CORE-2`) | Graph (`Gq-Lite`) | `Tune 200q` (`220`) | `FC@1`: `28.50%` · `Strict`: `13.00%` · `PE@0.5`: `58.11%` · `ConcSep`: `94/212` | vs `V5_cpu_base`: `FC@1 +0.00pp [-3.50, +3.50]`, `Strict +1.00pp [-1.00, +3.00] p=0.625` | CPU `0.201 ms` (`Gq-Lite` parse) | `HOLD` (`NR-14`) |
| `VPG v5` + `Calibrated-AFG` (`AC_d_AFG_Full_fit`, `H-CORE-2`) | Graph (`Gq-Lite + AFG`) | `Tune 200q` (`220`) | `FC@1`: `28.50%` · `Strict`: `13.50%` · `PE@0.5`: `57.19%` · `mIoU`: `52.98%` | vs `V5+G`: `FC@1 -1.00pp [-5.50, +3.50]`, `Strict +1.00pp [-2.50, +4.50] p=0.774` | CPU `78.13s` tổng fit+eval (`250` train) | `HOLD` (`NR-14`) |
| `V5 + G` + `H-CORE-1 D1-1` / `D1-2` (Top-20 rerank) | Non-Graph Rerank | `Tune 200q` (`220`) | `VH@1`: `92.00%` (`+0.50pp`) · `FC@1`: `29.50%` · `Strict`: `12.50%` · `PE@0.5`: `58.57%` | Baseline `V5+G`: `VH@1=91.50%, FC@1=29.50%, Strict=12.50%, PE@0.5=58.11%` | CPU `0 MiB` | Trung tính–dương nhẹ |

*Ghi chú `H-CORE-1`:* Single-query invariance được kiểm chứng tuyệt đối (`max_diff = 1.61e-07` trên `3-BB`, `2.84e-07` trên `2-BB`). Các nhánh `D1-1_hubcal_only`, `D1-2_hubcal_msli`, `D1-3_softdrop` đã bị loại ở `NR-15` (riêng `D1-1b` thắng ổn định **`4/4`** bộ proposals: `V5`, `H-CORE-4b`, `H-CORE-5`, `H-CORE-5b`).

---

## 2. Chi tiết Zero-Retrain Complementary Proposal Fusion (`V5 + H-CORE-4b + D1-1b`)

Receipt: [v5_plus_hcore4b_d11b_vprg.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore1_hubcal_softdrop/v5_plus_hcore4b_d11b_vprg.json) (`79.86s` CPU-only, `0 MiB` VRAM, giữ nguyên availability mask của `V5` trên tất cả arm để cô lập thuần chất lượng span, **KHÔNG tuning trên `VPRG Dev`**).

| BB | Arm | `Sw%` | `R@1/5/10/100 @ 0.5` | `R@1/10/100 @ 0.7` | `GT<10s Cond0.5` | `over>1.5x` | `mIoU` | `Δ R@10@0.5 (CI95)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **3-BB** | `V5 + D1-1b` | 0.0% | 46.84 / 56.57 / 60.16 / 64.29 | 30.84 / 39.42 / 42.34 | 36.62% (`171/467`) | 35.23% (`577`) | 57.93% | base |
| **3-BB** | `H-CORE-4b + D1-1b` *(V5 mask)* | 100.0% | 45.07 / 54.74 / 58.27 / 62.17 | 30.23 / 38.08 / 40.75 | 41.97% (`196/467`) | 32.11% (`526`) | 56.53% | `-1.89 [-3.94, +0.17]` |
| **3-BB** | `[EXPL] DurGate(h4b<0.15)` | 33.9% | 46.72 / 56.57 / 60.16 / 64.29 | 31.02 / 39.17 / 42.03 | 41.97% (`196/467`) | 30.95% (`507`) | 57.94% | `+0.00 [-1.52, +1.52]` |
| **3-BB** | **`[EXPL] DurGateTight(<0.15 & <0.75*v5)`** | **15.1%** | **46.96 / 57.06 / 60.58 / 64.72** | **31.45 / 39.96 / 42.82** | **42.61% (`199/467`)** | **30.59% (`501`)** | **58.29%** | `+0.43 [-0.86, +1.73]` |
| **3-BB** | `[EXPL] SpanAvg(0.5/0.5)` | 100.0% | 46.59 / 56.51 / 60.04 / 64.17 | **31.63 / 40.02 / 42.94** | 37.05% (`173/467`) | 33.94% (`556`) | 58.02% | `-0.12 [-1.47, +1.19]` |
| **2-BB** | `V5 + D1-1b` | 0.0% | 43.86 / 56.08 / 60.22 / 64.23 | 28.71 / 39.48 / 42.27 | 36.83% (`172/467`) | 32.87% (`538`) | 57.89% | base |
| **2-BB** | `H-CORE-4b + D1-1b` *(V5 mask)* | 100.0% | 42.27 / 54.20 / 58.33 / 62.17 | 28.04 / 38.08 / 40.75 | 42.18% (`197/467`) | 32.07% (`525`) | 56.54% | `-1.89 [-3.85, +0.06]` |
| **2-BB** | `[EXPL] DurGate(h4b<0.15)` | 33.8% | 43.73 / 56.27 / 60.46 / 64.48 | 28.89 / 39.36 / 42.21 | 42.18% (`197/467`) | 29.51% (`483`) | 57.78% | `+0.24 [-0.98, +1.51]` |
| **2-BB** | **`[EXPL] DurGateTight(<0.15 & <0.75*v5)`** | **13.7%** | **44.04 / 56.51 / 60.64 / 64.66** | **29.01 / 39.72 / 42.58** | **41.97% (`196/467`)** | **28.89% (`473`)** | **58.13%** | `+0.43 [-0.56, +1.43]` |
| **2-BB** | `[EXPL] SpanAvg(0.5/0.5)` | 100.0% | 43.43 / 56.02 / 60.16 / 64.29 | **29.93 / 40.75 / 43.49** | 38.12% (`178/467`) | 32.99% (`540`) | 58.03% | `-0.06 [-1.43, +1.29]` |

- **Điểm mạnh bổ trợ rõ rệt:** `DurGateTight` chỉ chuyển `13.7–15.1%` sự kiện (`0.004 ms/para`) nhưng vượt `V5 + D1-1b` trên **tất cả** metric `R@K@0.5`, `R@K@0.7`, `mIoU`, `GT<10s` (`+5.99pp` `3-BB` / `+5.14pp` `2-BB`), và `over>1.5x` (`-4.64pp` / `-3.98pp`). Dù vậy, `CI95` tổng thể trên `R@10@0.5` vẫn cắt qua `0` — giữ nhãn **`[EXPLORATORY]`** cho tới khi kiểm chứng độc lập.
- **Boundary ensembling không siêu tham số:** `SpanAvg(0.5/0.5)` đẩy `IoU 0.7` tăng mạnh (`2-BB R@10@0.7 = 40.75% (+1.28pp)`, `R@100@0.7 = 43.49% (+1.22pp)`).

---

## 3. Chi phí Tính toán trên RTX 3060 6GB + 32GB RAM

| Thành phần | Thiết bị | Thời gian chạy | Peak VRAM (alloc / resv) | Nhiệt độ GPU tối đa | Latency phục vụ |
|---|---|---:|---:|---:|---:|
| `H-CORE-1 D1-1b` (hub stats fit + eval `4.885`) | CPU-only | `281.95s` (full ladder) / `81.66s` (`H4b`) / `79.86s` (fusion) | `0.0 MiB` | — | `<1 ms/q` (`0.004 ms/para` fusion) |
| `H-CORE-2` (`Gq-Lite + Calibrated-AFG`, `250` fit + `200q`) | CPU-only | `78.13s` | `0.0 MiB` | — | `0.201 ms` (`Gq-Lite`) |
| `H-CORE-3` (15 ep, `order_debiased`, `eco`) | RTX 3060 6GB | `1002.15s` | `1094.16 / 1352.0 MiB` | — | — |
| `H-CORE-4b` (15 ep, adaptive Trident, `eco`) | RTX 3060 6GB | `955.16s` | `1195.60 / 1506.0 MiB` | `55.0°C` | `180.51 / 189.56 ms` (`66.64 MiB`) |
| `H-CORE-5` (10 ep, flat `5e-5` warm-start, `eco`) | RTX 3060 6GB | `929.38s` | `1888.46 / 2340.0 MiB` | `56.0°C` | `196.90 / 211.22 ms` (`66.76 MiB`) |
| `H-CORE-5b` (2+8 ep, diff-LR + 32.6K bank, `eco`) | RTX 3060 6GB | `1032.93s` | `1867.77 / 2314.0 MiB` | `57.0°C` | `194.39 / 213.46 ms` (`66.76 MiB`) |

---

## 4. Receipts Chính & Trạng thái Khóa Champion

- **Receipts xác minh:**
  - `H-CORE-1`: [receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore1_hubcal_softdrop/receipt.json), [results.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore1_hubcal_softdrop/results.json), [hcore4b_plus_d11b_vprg.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore1_hubcal_softdrop/hcore4b_plus_d11b_vprg.json), [v5_plus_hcore4b_d11b_vprg.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore1_hubcal_softdrop/v5_plus_hcore4b_d11b_vprg.json)
  - `H-CORE-2`: [hcore2_results.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore2_calibrated_afg/hcore2_results.json), [train_clean_weights.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore2_calibrated_afg/train_clean_weights.json)
  - `H-CORE-3`: [train_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore3_order_debiased/full_s20261213/train_receipt.json), [eval_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore3_order_debiased/full_s20261213/eval_tune200q/eval_receipt.json)
  - `H-CORE-4b` / `H-CORE-5` / `H-CORE-5b`: [hcore4b train_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore4b_adaptive_trident/full_s20261213/train_receipt.json), [hcore5 eval_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore5_chnm/s42_warmstart/eval_tune_vprg/eval_receipt.json), [hcore5b eval_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore5b_diff_lr_bank/s42_warmstart/eval_tune_vprg/eval_receipt.json)
- **Trạng thái Champion (NGHIÊM NGẶT):** **Champion mặc định hiện tại (`vpg_sota_v4/rl`) được giữ NGUYÊN KHÔNG ĐỔI.** Không thăng hạng bất kỳ mô hình mới nào (kể cả ứng viên thắng `4/4` `H-CORE-1 D1-1b` hay `[EXPLORATORY] DurGateTight`) lên Champion production trước khi chạy **single-shot verification trên `Valid-Confirm`** và chốt khóa theo đúng quy trình `AGENTS.md`.

---

## 5. Wave 7–8: Tích hợp `D1-1b` Feature Flag (`6/6` models), Fusion `H-CORE-7 + H-CORE-4b` & Giao thức `Valid-Confirm`

- **Tích hợp `D1-1b` an toàn tuyệt đối (rollbackable feature flag, mặc định `OFF`):**
  - `src/videntra/retrieval/hubcal_alignment.py`: thêm `blend_raw_and_hubcal_scores()` & `load_per_backbone_hubness_stats()` (chặn `ValueError("Zero-leakage")` ngoài `ALLOWED_HUB_SPLITS`).
  - `src/videntra/retrieval/unified_pipeline.py`: thêm `enable_train_only_hubcal=False`, `hubcal_stats_path=None`, `hubcal_alpha=0.5` trong `_shortlist_3bb_candidates` (bit-for-bit giống baseline khi `OFF`, single-query invariant `atol=1e-6`, `<2 ms` overhead, fallback an toàn khi thiếu file stats).
- **Xác nhận `D1-1b` thắng `6/6` mô hình độc lập trên `VPRG Dev (N=4.885)` (video-clustered `10.000×` CI95):**
  - Bổ sung từ Wave 7–8: **`H-CORE-7`** (`+1.46pp [+0.29,+2.80], 32W/8L, 58.64→60.10%`) và **`H-CORE-8`** (`@0.3 +1.70pp [+0.29,+3.30]`, **`@0.5 +1.46pp [+0.29,+2.80], 32W/8L, 58.64→60.10%`**, **`@0.7 +1.09pp [+0.06,+2.23], 24W/6L, 39.29→40.39%`**).
- **`H-CORE-7 (1s) + H-CORE-4b (1s) + D1-1b` trên `VPRG Dev (N=4.885)`** (receipt: [hcore7_plus_hcore4b_d11b_vprg.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore7_fusion/hcore7_plus_hcore4b_d11b_vprg.json), `142.2s` CPU, giữ `V5` availability mask):
  - **`h7_plus_h4b_span_avg` (0 hyperparams):** **`R@10@0.5 = 60.71%` (`3-BB`) / `60.64%` (`2-BB`)**, **`R@100@0.5 = 64.72%`** *(mốc số học cao nhất trên `VPRG Dev`; vs `h7_only`: `R@10@0.3 +1.09pp [+0.06,+2.14]`; vs `v5_only`: `+0.55pp [-0.79,+1.88]` — tất cả delta vs `v5`/`v5+h4b` cắt qua `0`)*.
  - **`h7_plus_h4b_dgt_oof` (`tau=0.2, ratio=0.75`):** `60.34% @0.5 / 40.15% @0.7 / GT<10s 41.97% / over>1.5x 29.85%` (`3-BB`), `60.40% / 40.15% / 42.18% / 29.81%` (`2-BB`) *(vs `h7_only`: `R@10@0.3 +1.22pp [+0.18,+2.34]`)*.
- **Giao thức Single-Shot `Valid-Confirm` / `val_2` (`Holm-Bonferroni M=2, α=0.025/0.05` — CHƯA CHẠY):**
  - **Nhánh Chính (`H_confirm_1` — Ứng viên thăng hạng duy nhất):** **`D1-1b`** (`enable_train_only_hubcal=True, alpha=0.5`, `6/6` models, `0 MiB` VRAM, `<2 ms` CPU, `0` extra checkpoint).
  - **Nhánh Phụ Đồng kiểm chứng (`H_confirm_2` — Read-only co-eval, KHÔNG mặc định serving):** **`V5 + H-CORE-4b (dur_gate_tight_oof: tau=0.2, ratio=0.75) + D1-1b`** (chỉ thăng hạng nếu `H_confirm_2 > H_confirm_1` với `CI95_low > 0` sau Holm-Bonferroni).
  - **Champion mặc định (`vpg_sota_v4/rl`)** và mọi tập niêm phong **`Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val`** tiếp tục giữ nguyên **100% chưa chạm**.
