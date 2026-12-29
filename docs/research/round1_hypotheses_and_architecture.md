# Vòng 1 — Phân rã Lỗi `VPRG Dev`, 3 Giả thuyết Track 1 & Đặc tả Kiến trúc `VIDENTRA-TVR` (Track 2)

- **Ngày thực hiện:** 2026-12-14
- **Vai trò:** `bench-researcher` (Gemini 4 Neon High — chỉ CPU, không chỉnh sửa `src/`/`tests/`/`scripts/`, không chạy GPU)
- **Skill áp dụng:** `experiment-design` (global) + `reproducibility-check` (global)
- **Ràng buộc Zero-Leakage đã tuân thủ tuyệt đối:**
  - Track 1 chỉ phân tích trên `work/external_benchmarks/vprg_dev/dev_4885_manifest.json` (`400` truy vấn `tune` + `4.485` distractor `train_clean_ext`, **0/4.885** chồng lấn `val_2`).
  - Track 2 chỉ phân tích thống kê trên `work/external_benchmarks/tvr_dev/{tvr_train_sub.jsonl,tvr_dev.jsonl}` (**0** chồng lấn video/episode với `tvr_val_release.jsonl`). **Tuyệt đối không đọc nhãn `val_2` hay `tvr_val` để phân tích lỗi.**

---

## Phần I. Phân rã Lỗi Track 1 trên `VPRG Dev (N = 4.885)`

### 1.1. Đặc tính dữ liệu & Trần lượng tử hóa 48f (Oracle Ceiling)
- Quy mô `VPRG Dev`: `400` video-paragraph (`1.644` câu; trung bình `4,11` câu/paragraph), gallery `N = 4.885` video (`48f` thực theo `PTS × time_base`).
- Thời lượng video: median `130,5s`, mean `130,6s`, p90 `212,2s`, max `238,3s` → độ rộng bin `48f` trung bình là **`2,72s`** (p90 = `4,42s`).
- Phân bố độ dài GT moment (`1.644` câu): `<10s`: `473` (`28,8%`), `10–30s`: `561` (`34,1%`), `>30s`: `610` (`37,1%`).
- **Kiểm tra trần lượng tử hóa lưới 48f (Voronoi bin edges từ `PTS`):**
  - Toàn tập (`1.644` câu): **`IoU > 0,5 = 96,72%`**, **`IoU > 0,7 = 93,43%`**, `mIoU = 91,23%`.
  - Theo độ dài GT:
    - `GT < 10s` (`n=473`): `IoU > 0,5 = 88,58%`, `IoU > 0,7 = 77,17%`, `mIoU = 79,48%`.
    - `GT 10–30s` (`n=561`): **`IoU > 0,5 = 100,00%`**, **`IoU > 0,7 = 100,00%`**, `mIoU = 94,17%`.
    - `GT > 30s` (`n=610`): **`IoU > 0,5 = 100,00%`**, **`IoU > 0,7 = 100,00%`**, `mIoU = 97,63%`.
- **Kết luận quan trọng #1:** Lưới `48f` **KHÔNG phải trần nghẽn chính** (chỉ mất `3,28 pp` ở `IoU > 0,5` và `6,57 pp` ở `IoU > 0,7`, chủ yếu ở nhóm `<10s`). Khoảng trống thực tế của `vpg_v5` (`64,29%` vs trần `96,72%` ở `R@100 IoU>0,5`) nằm ở **sai số định vị biên của mô hình (~32,4 pp)**, chứ không phải thiếu độ phân giải 48f!

### 1.2. Bảng Phân rã Tỷ lệ Mất điểm (VR Miss vs Sai Biên & Hình học Biên)
*(Đơn vị tính trên tổng `1.644` câu theo giao thức `strict_1p_t2v`; `HIT + VR_miss + Bnd_miss = 100%`)*

| Mô hình Baseline | VR miss `>Top10` | VR miss `>Top100` | **R@10 @0.5** (HIT / Bnd_miss) | **R@10 @0.7** (HIT / Bnd_miss) | **R@100 @0.5** (Cond `mIoU`) | Phân bố IoU (`\|Top100`): `<=0.3` / `(0.3,0.5]` / `(0.5,0.7]` / `>0.7` | Hình học biên (`\|Top100`): `\|Δst\|` (bias), `\|Δed\|` (bias), `med(p/g)` | Over `>1.5×` / Under `<0.67×` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `zeroshot_sig400` (1-BB) | 13,56% | 1,58% | 27,37% / 59,06% | 15,63% / 70,80% | 29,87% (33,0%) | 54,6 / 15,1 / 13,1 / 17,2% | `20,25s` (-0,17s), `23,45s` (-3,00s), **`0,84×`** | 26,6% / **42,5%** |
| `zeroshot_pel` (1-BB) | 9,67% | 0,73% | 30,17% / 60,16% | 17,27% / 73,05% | 32,18% (34,6%) | 52,3 / 15,3 / 14,0 / 18,4% | `19,64s` (+2,22s), `22,77s` (-1,58s), **`0,86×`** | 25,9% / **41,8%** |
| `zeroshot_2bb` (`pe_l+sig400`) | 9,49% | 0,97% | 31,08% / 59,43% | 17,40% / 73,11% | 32,36% (35,0%) | 51,7 / 15,6 / 14,5 / 18,2% | `19,17s` (+0,56s), `22,19s` (-2,23s), **`0,89×`** | 26,8% / **40,2%** |
| `zeroshot_3bb` | 7,85% | 0,36% | 32,79% / 59,37% | 19,16% / 72,99% | 34,43% (36,6%) | 49,2 / 16,2 / 14,5 / 20,0% | `18,27s` (-0,16s), `21,42s` (-2,95s), **`0,91×`** | 26,4% / **39,1%** |
| `vpg_v4_rl_2bb` | 8,27% | 0,43% | 57,66% / 34,06% | 38,26% / 53,47% | 63,44% (58,0%) | 20,5 / 15,8 / 21,3 / 42,4% | `8,45s` (-2,30s), `11,67s` (+3,25s), **`1,18×`** | **35,3%** / 8,9% |
| `vpg_v4_rl_3bb` | 7,85% | 0,36% | 58,88% / 33,27% | 38,69% / 53,47% | 64,42% (58,3%) | 20,0 / 15,3 / 21,9 / 42,7% | `8,47s` (-2,71s), `11,62s` (+3,90s), **`1,20×`** | **36,8%** / 7,9% |
| **`vpg_v5_2bb`** | **8,27%** | **0,43%** | **58,76% / 32,97%** | **38,32% / 53,41%** | **64,23% (57,9%)** | **20,6 / 14,8 / 22,1 / 42,5%** | `8,32s` (**-1,58s**), `11,74s` (**+3,26s**), **`1,14×`** | **32,9%** / 10,0% |
| **`vpg_v5_3bb`** | **7,85%** | **0,36%** | **58,94% / 33,21%** | **38,50% / 53,65%** | **64,29% (57,9%)** | **20,5 / 15,0 / 22,0 / 42,5%** | `8,40s` (**-1,89s**), `11,97s` (**+4,29s**), **`1,17×`** | **35,2%** / 8,5% |

**Phát hiện hình học biên đối nghịch giữa Zero-Shot và Supervised `vpg_v5`:**
1. **`vpg_v5` bị lệch giãn biên hệ thống (Systematic Over-Expansion Bias):** `start` dự đoán **sớm hơn GT `-1,58s` đến `-1,89s`**, `end` **trễ hơn GT `+3,26s` đến `+4,29s`** → tổng độ dài phình trung bình **`+4,84s` đến `+6,18s`** (`med(pred/gt) = 1,14–1,17×`, **`32,9–35,2%` câu bị phình `>1,5×`** trong khi chỉ `8,5–10,0%` bị ngắn `<0,67×`)! Ngoài ra, `22,0%` câu nằm đúng vùng cận biên `(0,5, 0,7]` và `15,0%` nằm vùng `(0,3, 0,5]`.
2. **Zero-Shot Soft-DP bị lệch co cụm ngược lại:** `med(pred/gt) = 0,84–0,91×`, **`39,1–42,5%` câu bị quá ngắn (`<0,67×`)** và **`49–55%` câu có `IoU <= 0,3`** do chưa có trừ nền liên-câu + tương phản trong/ngoài span.

### 1.3. Phân tầng Lỗi theo Độ dài GT Moment, Độ dài Paragraph & Thời lượng Video

| Phân nhóm | Số câu (`n`) | `zeroshot_2bb` (VR@10 / R@10@0.5 / Cond0.5) | `vpg_v5_2bb` (VR@10 / R@10@0.5 / R@10@0.7 / Cond0.5 / mIoU) | `vpg_v5_3bb` (VR@10 / R@10@0.5 / R@10@0.7 / Cond0.5 / mIoU) | Nhận định nút thắt |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`GT < 10s`** | 473 | 89,4 / 27,7 / 29,1% | 91,3 / **33,0** / **20,5** / **36,8%** / 39,5% | 91,1 / **33,0** / **19,7** / **36,6%** / 38,7% | **NÚT THẮT SỐ 1:** Phình biên `+5–6s` phá hủy IoU moment `<10s` (giảm `-45,9 pp` so với `GT > 30s`, dù oracle 48f đạt `88,6%`!) |
| **`GT 10–30s`** | 561 | 92,2 / 29,1 / 30,8% | 93,8 / 64,3 / 39,2 / 68,6% / 60,6% | 93,2 / 63,1 / 39,0 / 68,3% / 60,2% | Tốt, nhưng còn `31,7%` sai biên |
| **`GT > 30s`** | 610 | 89,8 / 35,6 / 37,2% | 90,2 / 73,6 / 51,3 / 81,9% / 69,5% | 92,0 / 75,2 / 52,6 / 82,5% / 70,6% | Rất mạnh (`82,5%` đạt `IoU>0,5`) |
| **`Para <= 3` câu** | 569 | **84,9** / 27,8 / 30,4% | **85,4** / 65,2 / 46,0 / 76,5% / 65,3% | **87,3** / 68,0 / 46,0 / 77,4% / 65,5% | **Nút thắt VR:** Ít câu nên VR@10 hụt `12,7–14,6%`, nhưng grounding rất chính xác (`77,4%`) |
| **`Para 4–5` câu** | 661 | 90,3 / 30,7 / 32,1% | 92,9 / 58,1 / 35,7 / 62,3% / 56,9% | 92,3 / 56,7 / 35,7 / 61,9% / 57,1% | Cân bằng |
| **`Para >= 6` câu** | 414 | **98,6** / 36,2 / 36,8% | **98,6** / **51,0** / **31,9** / **51,7%** / 49,3% | **98,6** / **50,0** / **32,6** / **51,2%** / 48,9% | **Nút thắt Grounding dày:** VR@10 gần hoàn hảo (`98,6%`), nhưng nhiều sự kiện ngắn chen chúc làm `Cond0.5` rớt `-26,2 pp`! |
| **`Vid < 60s`** | 223 | **81,6** / 28,3 / 31,0% | **87,0** / 55,6 / 37,2 / 64,8% / 58,1% | **84,8** / 55,6 / 36,3 / 65,9% / 58,1% | VR@10 thấp nhất (`84,8–87,0%`) do ít ngữ cảnh thị giác |
| **`Vid 60–150s`** | 708 | 90,0 / 32,2 / 34,5% | 91,1 / 59,2 / 39,4 / 65,8% / 59,1% | 92,1 / 60,2 / 41,2 / 66,1% / 59,4% | Tối ưu nhất |
| **`Vid > 150s`** | 713 | 93,8 / 30,9 / 31,4% | 93,8 / 59,3 / 37,6 / 63,1% / 56,7% | 94,5 / 58,8 / 36,5 / 62,6% / 56,4% | `Cond0.7` giảm `-6,3 pp` do độ rộng bin `>3,1s` |

### 1.4. Phân tích So sánh 1-BB vs 2-BB vs 3-BB (Paired Bootstrap 10.000× theo `video_id`) & Quyết định Trích xuất `val_2`

| So sánh ghép cặp (`A - B`) | `Δ R@10 IoU>0.5` (CI95%) | Rescued / Broken | `Δ R@100 IoU>0.5` (CI95%) | `Δ R@10 IoU>0.7` (CI95%) | Kết luận thống kê |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`vpg_v5_3bb` − `vpg_v5_2bb`** | **`+0,18 pp`** `[-1,46, +1,80]` | 58 / 55 | **`+0,06 pp`** `[-1,20, +1,30]` | **`+0,18 pp`** `[-1,53, +1,90]` | **KHÔNG có ý nghĩa thống kê** (gần như bằng 0; thậm chí sau match-rerank `2bb=59,37` > `3bb=59,31`!) |
| **`vpg_v5_2bb` − `vpg_v4_rl_2bb`** | **`+1,09 pp`** `[+0,12, +2,10]` | 44 / 26 | `+0,79 pp` `[-0,25, +1,86]` | `+0,06 pp` `[-1,35, +1,44]` | **Ý nghĩa thống kê (`p < 0,05`)** — khóa `vpg_v5` làm nền |
| **`zeroshot_2bb` − `zeroshot_pel`** | `+0,91 pp` `[-0,67, +2,50]` | 81 / 66 | `+0,18 pp` `[-1,25, +1,63]` | `+0,12 pp` `[-1,05, +1,33]` | Khác biệt nhỏ trên Zero-Shot (nhỉnh hơn ở VR@1 `+1,75 pp`) |
| **`zeroshot_3bb` − `zeroshot_2bb`** | `+1,70 pp` `[+0,53, +2,91]` | 60 / 32 | `+2,07 pp` `[+0,74, +3,40]` | `+1,76 pp` `[+0,91, +2,66]` | Ý nghĩa cho Zero-Shot thuần túy, nhưng đã bão hòa khi qua `vpg_v5` |

- **Khuyến nghị trích xuất cho `val_2` (`4.885` video, local RTX 3060 6GB):**
  1. **LOẠI `PE-Core-bigG-14-448` khỏi trích xuất `val_2` cục bộ:** `3-BB` chỉ hơn `2-BB` `+0,18 pp` (`CI95` chứa 0 rộng rãi), không bù nổi rủi ro VRAM (`9,2 GB` weights) hay chi phí cloud.
  2. **Quyết định giữa `1-BB (PE-Core-L, ~2,04h)` vs `2-BB (PE-Core-L + SigLIP2-SO400M, ~4,65h)`:**
     - Chờ số liệu thử nghiệm `(1A)` của `bench-infra` cho `vpg_v5 (1-BB PE-Core-L)`.
     - **Ngưỡng quyết định trước (pre-registered):** Nếu `vpg_v5 (1-BB PE-Core-L)` cách `vpg_v5 (2-BB)` **`<= 1,5 pp`** ở `R@10 IoU=0,5` và **`>= 57,0%`** (đã vượt DMR-JRG `14,05%` hơn `+42 pp`!), ưu tiên trích xuất **`1-BB PE-Core-L` (~2,04 giờ local)** trước để nhanh chóng có mốc `val_2` chính thức đầu tiên, sau đó trích xuất bổ sung `SigLIP2-SO400M` (~2,65 giờ) thành `2-BB` hoàn chỉnh nếu cần tối đa hóa độ ổn định! Nếu `1-BB` hụt `> 1,5 pp` (vì `vpg_v5` đã học cross-backbone gating `pe_l + sig400`), trích xuất thẳng **`2-BB` (~4,65 giờ local, peak VRAM `<= 2,51 GiB`)**.

### 1.5. Chốt 3 Giả thuyết Track 1 (Có Dự đoán Bác bỏ Được)

| ID | Giả thuyết & Nguồn gốc kỹ thuật | Nút thắt mục tiêu | Chi phí triển khai | Dự đoán định lượng (`VPRG Dev`, paired bootstrap 10.000×) | Tiêu chí Bác bỏ (Falsification) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **H1-T1** | **Train-Querybank QB-Norm + Dual-Softmax + VPG Match-Score Top-100 Rerank** *(Bogolin et al. CVPR 2022 `arXiv:2112.12777`; Cheng et al. AAAI 2022 `arXiv:2109.04290`; DMR-JRG GRRM)* — Chuẩn hóa cột theo **train-only query bank** (từ `train_clean` — tuyệt đối **0 transductive leakage** giữa các truy vấn eval!) + cộng `VPG video_match_logit` top-100 | `8,27%` VR miss ở Top-10 (đặc biệt `Para<=3` mất `14,6%` & `Vid<60s` mất `13,0%`) | Thấp (CPU + sẵn `vpg_v5` match logit, ~0 MiB VRAM thêm) | Tăng `VR R@10` từ `90,0–90,75%` lên **`>= 92,0%`** và tăng **`R@10 IoU=0.5` thêm `>= +0,8 pp`** với `CI95_low > 0` | Bác bỏ nếu `Δ R@10 IoU=0.5 < +0,3 pp` hoặc `CI95` chứa `0` (hoặc nếu bản non-transductive QB-Norm thua xa bản transductive) |
| **H2-T1** | **Zero-Shot Training-Free Multi-Scale Background-Subtracted Contrastive Span-DP** — Thay Soft-DP thô bằng phát xạ `s_in/M + w*(mean_in - α*mean_out)` trên ma trận z-score trừ nền liên-câu (`z_k - β*mean_{j≠k} z_j`) + Monotonic DP (0 tham số học từ GT) | `40,2%` câu Zero-Shot bị co ngắn (`<0,67×`) và `51,7%` rơi `IoU <= 0,3` | Rất thấp (CPU-only, ~80s cho 400q×100v) | Đẩy Zero-Shot `2-BB` từ `31,08 / 32,36` lên **`>= 37,0 / 39,0%`** ở `R@10 / R@100 @0.5`, vượt mạnh DMR-JRG weakly-sup (`14,05 / 48,04` ở `R@10`, áp sát `R@100` mà không cần train!) | Bác bỏ nếu `Δ R@10 IoU=0.5 < +2,0 pp` so với `zeroshot_2bb` hoặc `under<0.67x` không giảm `>= 8 pp` |
| **H3-T1** | **Anti-Over-Expansion Boundary Tightening (Temperature-Sharpened Local-Window Soft-Argmax / Parabolic Sub-Bin Peak + Length-Calibrated Prior)** *(PRVG CVIU 2024; BAM-DETR ECCV 2024)* — Thay expectation toàn cục trên đuôi dài `p_start/p_end` (nguyên nhân kéo `st -1,89s`, `ed +4,29s`) bằng cửa sổ cục bộ quanh đỉnh xác suất `argmax ± W` (`W ∈ {2,3}` bins, temperature `T < 1`) hoặc nội suy parabol 3 điểm + tùy chọn fine-tune nhẹ **Short-Event Focused GIoU** (tăng trọng số `1.5×` cho GT `<10s` và `Para >= 6` trên `train_clean + train_clean_ext`, ~12 phút RTX 3060) | **Nút thắt số 1:** `33,0%` sai biên của `vpg_v5`, phình `+4,8–6,2s` (`over>1.5x = 32,9–35,2%`), khiến `GT < 10s` chỉ đạt `Cond0.5 = 36,6%` | Thấp (inference-only 0 train trước; nếu cần fine-tune nhẹ `vpg_v5`: `<1,5 GiB VRAM`, ~12 phút) | Giảm `over > 1,5×` từ `32,9%` xuống **`< 24%`**, tăng `GT < 10s Cond0.5` từ `36,6%` lên **`>= 42%`**, tăng toàn cục **`R@10 IoU=0.5` thêm `>= +1,0 pp`** và **`R@10 IoU=0.7` thêm `>= +1,5 pp`** (`CI95_low > 0`) | Bác bỏ nếu `GT < 10s` không tăng `>= +2,5 pp` hoặc gây sụt `GT > 30s` quá `-1,0 pp` khiến `Δ R@10 IoU=0.5 <= 0` |

---

## Phần II. Kiểm toán Thống kê `tvr_train_sub` / `tvr_dev` & Đặc tả Kiến trúc `VIDENTRA-TVR` (Track 2 — 100% Matched Features)

### 2.1. Kiểm toán Thống kê TVR (Chỉ `tvr_train_sub` & `tvr_dev` — Zero Access `tvr_val`)

1. **Phân bố thời lượng moment & truy vấn (`tvr_train_sub`: 76.255q / 15.251v; `tvr_dev`: 10.920q / 2.184v):**
   - `tvr_dev` khớp sát `tvr_train_sub` về mọi phân vị:
     - **Thời lượng moment (`ed - st`):** min `0,27s`, p10 `2,07s`, p25 `3,08s`, **median `5,02s`**, mean `9,03s`, p75 `9,52s`, p90 `20,08s`, p95 `30,83s`, p99 `65,11s`.
     - **Tỷ lệ theo độ dài (`tvr_dev`):** `< 3s`: **`23,71%`**, `3–6s`: **`35,15%`** → **`58,86%` toàn bộ moment ngắn hơn `6 giây` (`< 4 clips`)!** Khoảng `6–15s`: `26,63%`; `15–36s`: `10,73%`; **`> 36s` (`> 24` clips của DeMUL): `3,78%`** (`> 42s`: `2,83%`; `> 48s`: `2,15%`).
     - **Khác biệt cực lớn giữa 3 loại truy vấn (`tvr_dev`):**
       - `v` (Visual-only, `8.095q` = `74,13%`): **median `4,50s`**, **`49,8% < 4,5s`** (chưa đầy 3 clip!), `> 36s`: `3,37%`.
       - `t` (Subtitle-only, `970q` = `8,88%`): **median `10,36s`** (dài gấp `2,3×` so với `v`!), mean `14,47s`, `> 36s`: `5,15%`.
       - `vt` (Both, `1.855q` = `16,99%`): median `6,30s`, mean `10,74s`, `> 36s`: `4,85%`.
2. **Thống kê LMDB features trên `tvr_dev` (`2.184` videos):**
   - Visual `resnet_slowfast_1.5` (`4352-d`, `1,5s/clip`): `L` min `4`, p10 `39`, **median `51`**, mean `50,8`, p95 `64`, max `118`, chỉ **`0,55%` video dài `> 100` clips** → `max_ctx_len = 100` phủ `99,45%` và độ dài thực trung bình chỉ `51` clips (rất nhẹ cho RTX 3060 6GB!).
   - Subtitle `tvr_sub_pretrained_w_sub_query_max_cl-1.5` (`768-d`): **`0` video thiếu**, **`87,3%` clip có vector khác 0** đồng đều ở cả `v` (`87,1%`), `t` (`87,8%`), `vt` (`88,0%`). **Hệ quả thiết kế:** `87,1%` clip trong các câu hỏi thuần hình ảnh `v` vẫn có lời thoại không liên quan → **bắt buộc tách luồng Visual & Subtitle độc lập trước khi gate theo truy vấn**, tránh nhiễu sớm!
   - Query `tvr_query_pretrained_w_sub_query` (`768-d` RoBERTa): median `14` tokens, p95 `23`, **max `28`** (`0,00% > 30`) → `max_desc_len = 30` không cắt bất kỳ token nào.

3. **PHÁT HIỆN ĐỘT PHÁ — Trần Lượng tử hóa Nhãn `floor` của DeMUL / CONQUER trên `tvr_dev` (`10.920` queries):**

| Cách mã hóa nhãn biên & độ dài tối đa | Trần `IoU >= 0,5` | **Trần `IoU >= 0,7`** | Trần `mIoU` | **Trần `IoU >= 0,7` nhóm ngắn `< 6s` (`58,9%` queries)** |
| :--- | :---: | :---: | :---: | :---: |
| **DeMUL / CONQUER `floor` label** (`st=floor(st/1.5)`, `ed=floor(ed/1.5)` → `[st*1.5, (ed+1)*1.5]`, `max_l=24`) | 94,43% | **`71,06%`** *(mất 28,94 pp!)* | 77,59% | **`51,21%`** *(mất gần một nửa!)* |
| **Optimal 1.5s discrete grid (`max_l = 24` clips / `36s`)** | 96,06% | 86,20% | 82,91% | 80,55% |
| **Round-edge discrete label (`st=round(st/1.5)`, `ed=round(ed/1.5)-1`)** | 97,82% | **87,46%** (`+16,40 pp`) | 84,89% | **78,73%** (`+27,52 pp`) |
| **Optimal 1.5s discrete grid (`max_l = 36` clips / `54s`)** | 97,31% | 87,45% | 84,22% | 80,55% |
| **Continuous sub-clip offset (`max_l = 36`, `δ ∈ [-0.75s, +0.75s]`)** | **99,98%** | **99,33%** (**`+28,27 pp`**) | **99,58%** | **99,98%** (**`+48,77 pp`**) |

> **Giải thích nguyên nhân cốt lõi:** Trong `TCSVT26-DeMUL/data_loader/dataset.py#L181-L182`, tác giả gán `ed_idx = floor(ts[1] / 1.5)` nhưng tại `inference.py#L391` lại giải mã `ed_sec = (ed_idx + 1) * 1.5`, tạo ra **lỗi phình đuôi trung bình `+0,75s` (và `+0,75s` ở đầu = `+1,5s` tổng cộng)** trên mọi moment! Với `58,9%` moment TVR ngắn `< 6s`, phình `+1,5s` đủ kéo IoU rớt xuống dưới `0,70` ngay cả khi phân loại đúng 100% clip index!

---

### 2.2. Đặc tả Kiến trúc `VIDENTRA-TVR` (100% Matched Features, Tối ưu cho RTX 3060 6GB)

**Ràng buộc tài nguyên & tính công bằng:**
- **100% Matched Features** từ `data/datasets/tvr/features/tvr_feature_release/`: Visual `RN152+SF` (`4352-d`), Subtitle `RoBERTa` (`768-d`), Query `RoBERTa` (`768-d`) — **KHÔNG dùng CLIP, KHÔNG dùng LLM, KHÔNG dùng thêm dữ liệu ngoài**.
- **2 chế độ công bố bắt buộc tách biệt:**
  1. **`VIDENTRA-TVR (Own Exhaustive VR)`:** Không dùng HERO; Stage-1 tự xếp hạng toàn bộ corpus (`2.184` dev / `2.179` val) → Stage-2 localize top-`K_cand` (`30` hoặc `50`) video.
  2. **`VIDENTRA-TVR (Own + HERO VR Fusion)`:** Hợp nhất xác suất Stage-1 VR với HERO top-100 (cùng tài nguyên shortlist với DeMUL/CONQUER/PREM†) → Stage-2 localize top-`K_cand` (`30` hoặc `50`) video (phá vỡ trần `max_vcmr_video=10` của DeMUL!).

#### A. Stage 1 — `VIDENTRA-VR-TVR` (Decoupled Dual-Stream Corpus Video Retriever)
*(Đang được `bench-infra` triển khai bước đầu tại `work/external_benchmarks/tvr_videntra/train_vr_stage1.py`; giữ đồng bộ interface)*
- **Input:** Visual `V ∈ R^{B×T×4352}` (`T <= 100`), Subtitle `S ∈ R^{B×T×768}` (kèm `sub_nonzero_mask ∈ {0,1}^{B×T}`), Query `Q ∈ R^{B×L_q×768}` (`L_q <= 30`), L2-normalized.
- **Kiến trúc (`d = 384`, ~7,8M params):**
  - Input projections + LayerNorm + GELU + Dropout(0.15) + Sinusoidal/Learned PE (`100` clip positions): `V → H_v ∈ R^{B×T×384}`, `S → H_s ∈ R^{B×T×384}`, `Q → H_q ∈ R^{B×L_q×384}`.
  - Temporal encoders **độc lập**: 2-layer Pre-LN Transformer (`H=8, d_ff=1024`) cho `H_v`, 2-layer cho `H_s` (masked theo `sub_mask`), 2-layer cho `H_q`.
  - **Multi-Granularity Scoring (Global Attentive Pool + Late-Interaction Clip MaxSim):**
    - Query-level vectors: `q_v = AttPool_v(H_q)`, `q_s = AttPool_s(H_q)` (tách 2 không gian chiếu riêng cho thị giác và hội thoại!).
    - Global clip similarity: `s_v^{glob} = cos(q_v, AttPool(H_v))`, `s_s^{glob} = cos(q_s, AttPool(H_s))`.
    - Fine-grained Late Interaction (kiểu ColBERT / Event-MaxSim): `s_v^{loc} = mean_{w ∈ Q} max_{t ∈ V} cos(H_{q,w}, H_{v,t})` (tương tự cho `s_s^{loc}` trên clip có subtitle).
    - **Query-Conditioned Modality Gate:** `[g_v(q), g_s(q)] = softmax(MLP(q_pool))` (hoặc sigmoid chuẩn hóa + fallback khi video không có subtitle).
    - Điểm VR tổng: `R(q, v) = g_v(q)·(0.5 s_v^{glob} + 0.5 s_v^{loc}) + g_s(q)·(0.5 s_s^{glob} + 0.5 s_s^{loc})`.
- **Training Stage 1:** Batch `B = 128` videos (**same-show hard-negative batching**: 50% batch từ cùng 1 TV show để học phân biệt tập/nhân vật, học từ DiTraR §3.2!), Symmetric InfoNCE + Margin Triplet (`margin=0.2`), `τ` learnable (khởi tạo `0.07`), AdamW `lr=2e-4`, cosine decay, `15 epochs`, FP16 AMP (`~1,8 GiB VRAM`, ~15–25s/epoch).
- **Inference Stage 1:** Chấm toàn bộ `2.184` video (`tvr_dev`) + **Train-Querybank QB-Norm** (hoặc Dual-Softmax), xuất top-100 video + calibrated VR scores cho Stage 2.

#### B. Stage 2 — `VIDENTRA-VCMR-TVR` (Decoupled Dual-Stream Cross-Modal Span & Continuous-Offset Grounder)
Thiết kế khắc phục **cả 3 nút thắt của DeMUL** trong một mô hình gọn **~16,5M params** (`< 2,9 GiB` peak VRAM training FP16 trên RTX 3060 6GB):

```text
Inputs per query q & M = (1 + N_neg) candidate videos (N_neg = 10 hard negatives from Stage-1 top-100):
  V: (B, M, T, 4352)  ──► Linear(4352→384)+LN+PE ──► [2× Decoupled Cross-Modal Block (Local+Global Self-Attn + Q→V Cross-Attn)] ──► Z_v (B·M, T, 384)
  S: (B, M, T,  768)  ──► Linear( 768→384)+LN+PE ──► [2× Decoupled Cross-Modal Block (Local+Global Self-Attn + Q→S Cross-Attn)] ──► Z_s (B·M, T, 384)
  Q: (B, L_q,   768)  ──► Linear( 768→384)+LN    ──► [2× Query Self-Attn Transformer] ──► H_q (B, L_q, 384) ──► Query MoE Gate [w_v, w_s]

Modality Fusion with Missing-Clip Fallback (preserving DeMUL's decoupled strength):
  Z_fus = w_v * Z_v + w_s * Z_s;  replace positions where sub_nonzero_mask==0 with Z_v (and vice versa)

Shared Unified Localization & Calibration Heads (applied to Z_fus at eval; to Z_v, Z_s, Z_fus during train):
  ├── (1) Boundary Head: 2-layer BiGRU(384→192×2) + ConvSE(k=5,k=1) ──► b_st, b_ed ∈ R^{B×M×T}
  ├── (2) Continuous Sub-Clip Offset Head: Conv1d(384→128→2) + 0.75·tanh ──► δ_st, δ_ed ∈ [-0.75s, +0.75s]^{B×M×T}
  ├── (3) Multi-Scale 2D Span & IoU-Quality Head (l ∈ {1..36} clips = 1.5s..54s):
  │        Prefix-sum clip pooling + boundary-concat [h_s, h_e, mean(h_{s:e}), pe_len(l)]
  │        ──► MLP(384×3+32 → 256 → 2) ──► span_logit S_{s,l} (cross-video) & iou_pred q̂_{s,l} ∈ [0,1]
  └── (4) Video-Level Match Head: AttPool(Z_fus) → scalar v_match ∈ R^{B×M} (auxiliary cross-video ranking)
```

#### C. Công thức Hàm Mất mát Chính xác (Exact Losses)
Với mỗi truy vấn $q$, tập ứng viên gồm 1 video dương ($m=0$, GT $[t_s^*, t_e^*]$) và $N_{\text{neg}} = 10$ video âm khó lấy từ Stage-1 top-100 (ưu tiên 6 hard negatives hạng 1–30 + 4 semi-hard hạng 31–100):

1. **Nhãn biên Round-Edge + Soft Gaussian (`σ = 0.65` clips) thay cho `floor`:**
   - Tâm liên tục trong hệ tọa độ clip: $c_s^* = t_s^* / 1.5$, $c_e^* = \max(c_s^*, t_e^* / 1.5 - 1.0)$ (vì clip `j` kết thúc tại `(j+1)*1.5s`!).
   - Chỉ số mục tiêu gần nhất: $i_s^* = \text{clip}(\lfloor c_s^* + 0.5 \rfloor, 0, T-1)$, $i_e^* = \text{clip}(\max(i_s^*, \lfloor c_e^* + 0.5 \rfloor), 0, T-1)$.
   - Phân bố mềm chuẩn hóa trên toàn bộ $M \cdot T$ vị trí (trải khối xác suất trên 3 clip lân cận của $i_s^*$ trong video dương, 0 ở mọi video âm):
     $$\mathcal{L}_{\text{SN-CE}}(b) = -\sum_{m=0}^{M-1}\sum_{t=0}^{T-1} y_{m,t}^{\text{soft}} \log \frac{\exp(b_{m,t})}{\sum_{m',t'} \exp(b_{m',t'})}$$
   - Áp dụng thống nhất (Unified Localization): $\mathcal{L}_{\text{bnd}} = \mathcal{L}_{\text{SN-CE}}^{\text{fus}} + 0.5\,(\mathcal{L}_{\text{SN-CE}}^{\text{vis}} + \mathcal{L}_{\text{SN-CE}}^{\text{sub}})$ (chỉ tính nhánh `sub` trên các mẫu có lời thoại trong vùng GT hoặc query `t`/`vt` để không phạt vô lý ở `v`!).
2. **Cross-Video Multi-Scale Span Shared-Norm Loss ($\mathcal{L}_{\text{span-SN}}$):**
   - Với mọi cặp hợp lệ $(m, s, e)$ có $1 \le e - s + 1 \le 36$, định nghĩa năng lượng khoảng $E_{m,s,e} = b_{m,s}^{\text{st}} + b_{m,e}^{\text{ed}} + \gamma \cdot S_{m,s,e}$.
   - Lấy softmax **chung trên toàn bộ các khoảng của cả $M = 11$ video** (học trực tiếp hiệu chuẩn liên-video kiểu DiTraR Eq. 6!), cực tiểu hóa $-\log \sum_{(s,e) \in \mathcal{P}^+} p(m=0, s, e)$ với $\mathcal{P}^+$ là các khoảng có $\text{IoU} \ge 0.7$ (hoặc khoảng tốt nhất nếu rỗng).
3. **IoU-Aware Quality Focal / BCE Loss ($\mathcal{L}_{\text{IoU}}$):**
   - Trên video dương (và các span điểm cao ở video âm với target `IoU = 0`): $\mathcal{L}_{\text{IoU}} = \text{BCE}(\hat{q}_{m,s,e},\, \text{IoU}_{\text{gt}}(m,s,e))$ giúp mô hình tự lượng định xác suất đạt `IoU >= 0.7` và triệt tiêu false positive ở video âm!
4. **Continuous Sub-Clip Boundary Offset Loss ($\mathcal{L}_{\text{GIoU}} + \mathcal{L}_{\text{L1}}$):**
   - Tại vị trí biên dương $(i_s^*, i_e^*)$ (và top-3 lân cận có $\text{IoU} \ge 0.5$):
     $$\hat{t}_s = \text{clip}(i_s^* \cdot 1.5 + \delta_{\text{st}}[i_s^*],\; 0,\; D_v), \qquad \hat{t}_e = \text{clip}((i_e^* + 1) \cdot 1.5 + \delta_{\text{ed}}[i_e^*],\; \hat{t}_s + 0.25,\; D_v)$$
     $$\mathcal{L}_{\text{off}} = 1.5 \cdot \big(1 - \text{GIoU}([\hat{t}_s, \hat{t}_e], [t_s^*, t_e^*])\big) + 1.0 \cdot \text{SmoothL1}(\delta_{\text{st}},\, t_s^* - 1.5 i_s^*) + 1.0 \cdot \text{SmoothL1}(\delta_{\text{ed}},\, t_e^* - 1.5(i_e^*+1))$$
5. **Tổng hàm mất mát:**
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{bnd}} + 0.5\,\mathcal{L}_{\text{span-SN}} + 1.0\,\mathcal{L}_{\text{IoU}} + \mathcal{L}_{\text{off}} + 0.3\,\mathcal{L}_{\text{vid-CE}}$$

#### D. Suy luận (Inference), Calibration & Dự toán Phần cứng RTX 3060 6GB
- **Ứng viên video:** Lấy `K_cand ∈ {10, 30, 50}` video hàng đầu từ Stage-1 (`Own VR` hoặc `Own + HERO VR` — tinh chỉnh `K_cand` & trọng số pha trộn $\alpha_{\text{vr}}, \beta_{\text{iou}}$ **chỉ trên `tvr_dev`**!).
- **Công thức điểm xếp hạng moment liên-video:**
  $$\text{Score}(q, v, s, e) = \log p_{\text{SN}}(v, s, e \mid q) + \beta_{\text{iou}}\,\log(\hat{q}_{v,s,e} + \epsilon) + \alpha_{\text{vr}}\,\tilde{r}_{\text{VR}}(q, v)$$
  Tọa độ giây cuối cùng: $[\hat{t}_s, \hat{t}_e] = [1.5 s + \delta_{\text{st}}(v,s),\; 1.5(e+1) + \delta_{\text{ed}}(v,e)]$.
- **Hậu xử lý chuẩn giao thức TVR:** Lấy `max_before_nms = 600` moment điểm cao nhất toàn cục → **Per-Video Temporal NMS (`IoU > 0.7`, cho phép nhiều moment cùng video, không ép `diverse_video`)** → sắp xếp giảm dần toàn cục lấy **Top-100** → chấm trực tiếp bằng `work/external_benchmarks/upstream/TVRetrieval/standalone_eval/eval.py`.
- **Dự toán bộ nhớ & thời gian trên RTX 3060 Laptop 6GB + 32 GB RAM:**
  - **RAM cache:** Nạp toàn bộ `17.435` visual features (float16: ~7,6 GB) + subtitle features (float16: ~1,4 GB) + query features (~2,0 GB) = **~11 GB / 32 GB RAM** → loại bỏ 100% nghẽn I/O LMDB!
  - **Training Stage 2 (`B = 24`, `M = 11` → `264` sequences × `T_pad ≈ 68`, `d = 384`, FP16 AMP, `grad_accum = 2` → effective `B = 48`):**
    - Weights + AdamW + grads: `~265 MiB`
    - Activations (`264 × 68 × 384` × 2 layers + 2D span `264 × 68 × 36 × 256` fp16): `~1,85–2,35 GiB`
    - **Peak VRAM dự kiến: `2,4–3,0 GiB` (an toàn sâu dưới ngưỡng 6 GiB)**
    - **Thời gian train dự kiến:** `76.255 / 24 ≈ 3.177` steps/epoch × `~22 ms/step` ≈ **`70 giây/epoch`** → **`18 epochs ≈ 21 phút`** (early stop theo `tvr_dev VCMR R@1@0.7`!).
  - **Inference `tvr_dev` (`10.920`q × `K_cand = 30`):** `~140–180 giây`, peak VRAM `<= 2,6 GiB`.

### 2.3. Chốt 3 Giả thuyết Track 2 (Kiểm chứng Từng Biến trên `tvr_dev`, Paired Bootstrap 10.000× theo `vid_name`)

| ID | Biến độc lập (Ablation từng biến trên `tvr_dev`) | Đối chứng (Control) | Dự đoán định lượng trên `tvr_dev` (`10.920`q / `2.184`v) | Tiêu chí Bác bỏ (Falsification) |
| :-: | :--- | :--- | :--- | :--- |
| **H1-T2** | **Mở rộng Shortlist `K_cand = 10 → 30 / 50` + Stage-1 `VIDENTRA-VR-TVR` (báo tách biệt `Own VR` vs `Own + HERO VR`)** | Stage-2 giữ nguyên, chỉ đổi `K_cand = 10` vs `30` vs `50` | Tăng `VCMR R@10@0.7` `>= +3,0 pp`, `R@100@0.7` `>= +6,0 pp` (phá trần `VR R@10=63,07%` của DeMUL), và tăng `VCMR R@1@0.7 >= +0,4 pp` (`CI95_low > 0`) | Bác bỏ nếu mở rộng `K_cand > 10` làm tụt `VCMR R@1@0.7` quá `-0,2 pp` (chứng tỏ calibration liên-video chưa đủ chặt) |
| **H2-T2** | **Round-Edge Soft-Gaussian Target + Continuous Sub-Clip Offset Regression (`δ_st, δ_ed ∈ [-0.75s, +0.75s]`, `max_l = 36`)** | Cùng backbone Stage-2 nhưng train bằng nhãn `floor` (`max_l = 24`, không offset) như DeMUL | Tăng **`VCMR R@1@0.7` thêm `>= +1,5 pp`** (và **`>= +2,5 pp` trên nhóm `< 6s`**), đồng thời tăng `VCMR R@1@0.5 >= +0,5 pp` (`CI95_low > 0`) | Bác bỏ nếu `Δ VCMR R@1@0.7 < +0,5 pp` hoặc `CI95` chứa `0` |
| **H3-T2** | **Joint Multi-Scale 2D Span + IoU-Aware Quality Head + Cross-Video Span Shared-Norm** | Cùng Stage-2 (có H2-T2) nhưng chỉ chấm bằng tích biên độc lập `p_st * p_ed` (không có 2D Span/IoU head) | Tăng **`VCMR R@1@0.7` thêm `>= +0,8 pp`** và **`VCMR R@1@0.5 >= +1,0 pp`** nhờ lọc đúng moment có độ phủ nội-khoảng tốt giữa nhiều video (`CI95_low > 0`) | Bác bỏ nếu `Δ VCMR R@1@0.7 < +0,3 pp` hoặc chi phí VRAM vượt `3,8 GiB` |

---

## Phần III. Lộ trình Thực thi Khuyến nghị cho Vòng 2 (`bench-infra`)

1. **Track 1 (ngay sau khi xong Vòng 1 của `bench-infra`):**
   - Kiểm tra kết quả `1-BB PE-Core-L`, `H1-T1` (Dual-Softmax/QB-Norm + Match-Rerank) và `H2-T1` (Zero-Shot Contrastive Span-DP).
   - Triển khai **H3-T1** (inference-only local-window/parabolic boundary tightening trên `vpg_v5` trong `scripts/eval_vprg_benchmark.py` — chạy 2 phút trên `dev_4885`!), chốt cấu hình thắng trên `VPRG Dev` rồi mới khóa model và tiến hành trích xuất `val_2` (`1-BB` ~2h hoặc `2-BB` ~4,6h theo ngưỡng đã đăng ký ở Mục 1.4).
2. **Track 2 (Vòng 2 — ngay sau khi Stage-1 `VIDENTRA-VR-TVR` có checkpoint trên `tvr_dev`):**
   - Triển khai `work/external_benchmarks/tvr_videntra/model_vcmr.py` và `train_vcmr_stage2.py` theo đúng đặc tả Mục 2.2 (RAM cache float16 ~11 GB, FP16 AMP, peak VRAM `< 3,0 GiB`).
   - Chạy kiểm chứng từng biến **H2-T2** (floor vs round+continuous offset) → **H3-T2** (+ 2D Span & IoU-Aware Quality) → **H1-T2** (`K_cand = 10/30/50`, `Own VR` vs `Own + HERO VR`) trên `tvr_dev` (`10.920`q / `2.184`v) kèm paired bootstrap 10.000×.
   - Chỉ khi vượt mốc mục tiêu trên `tvr_dev` một cách ổn định, tiến hành train lại trên toàn bộ `tvr_train_release.jsonl` (`87.175`q) với cùng siêu tham số đã khóa và chấm **`tvr_val_release.jsonl` ĐÚNG MỘT LẦN** qua `TVRetrieval/standalone_eval/eval.py` để đối chiếu với `DeMUL` (`21,37 / 11,92`) và `DiTraR`!
