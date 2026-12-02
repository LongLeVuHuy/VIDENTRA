# Chẩn đoán Lỗi Định vị `vpg_sota_v4` & Ablation Khử Thiên lệch Over-Length / Tắt VLM Boundary Refine (`02/12/2026`)

- **Ngày thực nghiệm:** `2026-12-02`
- **Phần cứng kiểm chứng:** `NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB)` (chạy tuần tự từng model trên local)
- **Receipt JSON gốc:** [`vpg_overlength_debias_ablation_20261202.json`](vpg_overlength_debias_ablation_20261202.json)
- **Nguyên tắc Zero Leakage:** Toàn bộ chẩn đoán và ablation chỉ thực hiện trên **`Tune`** (`Tune 200q` cho E2E Cascade; `Tune 400q` cho `3-Backbone 48f`). Vì không có biến thể debiased nào vượt Champion `vpg_sota_v3` (`33.25%`) trên `Tune 400q`, **`Valid-Confirm` không bị mở lại**, còn **`Test` và `fresh_test` giữ nguyên trạng thái niêm phong**. Toàn bộ kết quả âm được giữ lại đầy đủ.

---

## 1. Chẩn đoán Định lượng Lỗi `vpg_sota_v4` E2E (`Tune 200q`, `220` video)

Trên bộ dự đoán đóng băng `work/experiments/vpg_v4_error_diagnosis_20261202/v4_e2e_preds.json` (tách biệt Ground Truth qua `scripts/diagnose_vpg_v4_errors.py`):
- **Trước VLM:** `Video Hit@1 = 177/200 (88.50%)`, `Full-Chain Hit@1 = 59/200 (29.50%)`, `Per-Event tIoU ≥ 0.5 = 55.24%`.
- **Sau VLM (`margin_gate=0.32` + `C2F Top-5` + `--vlm-refine-weakest`):** `Video Hit@1 = 188/200 (94.00%)`, `MRR@20 = 0.9632`, `Full-Chain Hit@1 = 61/200 (30.50%)` (`K=3: 43/86 = 50.00%`; `K≥4: 18/113 = 15.93%`; `K=2: 0/1`), `Per-Event tIoU ≥ 0.5 = 58.34%`.

### 1.1 Phân rã `127` ca đúng video (`188`) nhưng trượt cả chuỗi (`188 - 61 = 127`)

| Nhóm lỗi chuỗi | Tất cả (`127` ca) | `K=3` (`36` ca trượt / `79` đúng video) | `K≥4` (`91` ca trượt / `109` đúng video) |
| :--- | :---: | :---: | :---: |
| **Trượt đúng 1 sự kiện (`exactly_1_event_missed`)** | **`49/127` (`38.58%`)** | **`22/36` (`61.1%`)** | `27/91` (`29.7%`) |
| **Trượt từ 2 sự kiện trở lên (`multi_event_missed`)** | **`78/127` (`61.42%`)** | `14/36` (`38.9%`) | **`64/91` (`70.3%`)** |
| **Đạt mọi `tIoU ≥ 0.5` nhưng sai thứ tự (`order_only_missed`)** | **`0/127` (`0.0%`)** | `0/36` | `0/91` |

Phân bố số sự kiện trượt trong nhóm `127` ca: `1:49`, `2:31`, `3:23`, `4:12`, `5:2`, `6:3`, `7:1`, `8:2`, `9:3`, `15:1`.

### 1.2 Giải phẫu lỗi biên: **Short-Event Over-Length Hedging**

| Phép đo giải phẫu span | Nhóm trượt đúng 1 sự kiện (`49` ca) | `K=3` (1-miss, `22` ca) | `K≥4` (1-miss, `27` ca) | Toàn bộ sự kiện trượt (`321` events) | Đối chiếu: sự kiện ĐẠT (`507` events) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Quá dài (`too_long > 1.25×`)** | **`42/49` (`85.7%`)** | **`20/22` (`90.9%`)** | **`22/27` (`81.5%`)** | **`264/321` (`82.2%`)** | — |
| **Quá ngắn (`too_short < 0.80×`)** | `3/49` (`6.1%`) | `1/22` | `2/27` | `40/321` (`12.5%`) | — |
| **Độ dài tương đương nhưng lệch (`0.80–1.25×`)** | `4/49` (`8.2%`) | `1/22` | `3/27` | `17/321` (`5.3%`) | — |
| **`dur_ratio_median` (`pred_dur / gt_dur`)** | **`2.7098×`** | `2.6401×` | **`2.9054×`** | **`3.0210×`** | **`1.0784×`** |
| **Trung vị độ dài GT / Dự đoán (giây)** | `9.43s` / `23.55s` | `12.54s` / `32.00s` | `7.67s` / `22.40s` | `8.00s` / `28.50s` | `25.48s` / — |
| **Lệch biên `start_err` / `end_err` trung vị (s)** | `-4.763s` / `+5.990s` | `-5.591s` / `+4.571s` | `-4.449s` / `+5.990s` | `-4.013s` / `+6.884s` | — |
| **`zero_overlap (tIoU = 0)`** | `0/49` (`0.0%`) | `0/22` | `0/27` | `32/321` (`10.0%`) | — |
| **Trung vị `tIoU` & số ca sát `0.5`** | `0.3571` (`≥0.35: 26`, `≥0.40: 15`, `≥0.45: 8`) | `0.3685` (`≥0.40: 8`) | `0.3292` (`≥0.40: 7`) | `0.2591` (`≥0.40: 64`) | — |
| **Dominant drift (`start` / `end` / `balanced`)** | `22` / `25` / `2` | `13` / `9` / `0` | `9` / `16` / `2` | `133` / `178` / `10` | — |
| **Vị trí chuỗi (`first` / `middle` / `last`)** | `8` / `31` / `10` | `6` / `8` / `8` | `2` / `23` / `2` | `45` / `219` / `57` | — |

**Kết luận chẩn đoán định vị:** Mô hình định vị rất trúng vùng thời gian (trong 49 ca trượt 1 sự kiện không có ca nào `tIoU = 0`, và lỗi thứ tự là `0`), nhưng có xu hướng **"phòng thủ quá rộng" trên các sự kiện ngắn (`GT ~ 8–9s`)**, kéo dài dự đoán lên trung vị `22–28s` (`2.71×–3.02×`).

### 1.3 Kiểm chứng bước VLM Rerank & `--vlm-refine-weakest` (`200` truy vấn)

- **VLM Rerank (`margin_gate=0.32`):** đổi Video Hit@1 `False -> True = 13`, `True -> False = 2` (lời ròng **`+11`** video); đổi Full-Chain `False -> True = 3`, `True -> False = 1` (lời ròng **`+2`** chuỗi).
- **`--vlm-refine-weakest` (`conf_gate=0.85`):**
  - **`all_events_confident`: `186/200`**, trong đó **`116` ca thực chất đúng video nhưng trượt chuỗi** và **`46/49` ca trượt 1 sự kiện** bị bỏ qua. Lý do: `sp["score"] = sigmoid(clause_match_logits)` là đầu ra của `match_head` phân biệt video dương vs video âm nên **bão hòa gần `1.0` trên video đúng** (trung vị `0.9987`, `p10 = 0.9873` ở sự kiện trượt vs `0.9995`, `p10 = 0.9940` ở sự kiện đạt; chỉ `19/49` ca trượt 1 sự kiện mang score thấp nhất chuỗi).
  - **`no_refined_span`: `10/200`**.
  - **`applied`: `4/200`** (`anet_cap_train_5rlLaok_U5M`, `CX5QUmM97DI`, `F4eF_nO2UFs`, `FaKQvJBhMPg`) → **`0` ca đổi trượt → đạt**, **`0` ca đổi đạt → trượt**, và `3/4` ca làm giảm `tIoU` của chính sự kiện được chỉnh (`0.3098 → 0.2450`, `0.5431 → 0.4149`, `0.9137 → 0.7013`; chỉ `5rlLaok_U5M` tăng `0.0823 → 0.1342` và vẫn trượt).

---

## 2. Cơ sở Tài liệu Liên quan & Giả thuyết Thử nghiệm

1. **BAM-DETR** (`Lee et al., ECCV 2024`, `Pilhyeon/BAM-DETR`) & **PRVG** (`Shi et al., CVIU 2024`, `MCG-NJU/PRVG`):
   - Phân tích cơ chế hồi quy song song biên liên tục & soft boundary expectation. Khi phân phối biên phẳng trên các sự kiện ngắn, kỳ vọng toàn cục kéo hai biên ra xa làm span phình to; đồng thời dùng **tổn thất độ dài bất đối xứng (`asymmetric duration debiasing`)** để phạt nặng dự đoán quá dài (`w_over = 1.0 > w_under = 0.25`) và **độ sắc nét cửa sổ đỉnh biên** tỷ lệ theo độ phân giải `M/48`.
   - *VIDENTRA đã có:* đầu ra biên liên tục chuẩn hóa PTS (`_peak_anchored_boundary_prob`), khởi tạo center-of-mass không center-pull.
2. **HSCNet** (`Tan et al., CVPR 2023`):
   - Dùng dense attention alignment buộc bản đồ cross-attention tập trung gọn vào khoảng nhãn gốc `[s_k, e_k]`.
   - *VIDENTRA đã có:* `compute_attention_alignment_loss` nhưng đang giãn biên (`dilated target`); thêm chế độ `sharp_targets=True` để không tự nới rộng vùng chú ý vượt ra ngoài GT ngắn.
3. **DMR-JRG** (`Wang et al., IEEE TMM 2025`, `X7J92/DMR-JRG`):
   - Nhấn mạnh điểm `clause_match` phân biệt video ở cấp đoạn văn không đồng nghĩa với độ tin cậy biên nội tại (`boundary sharpness` / `duration calibration`). Vì vậy tắt `--vlm-refine-weakest` vốn đọc nhầm `sigmoid(clause_match_logits)` sẽ giữ nguyên hiệu năng truy xuất của VLM rerank mà loại bỏ chi phí suy luận dư ở đuôi độ trễ `p99`.

**Giả thuyết kiểm chứng:**
- **H1 (E2E Gate/Pipeline):** Tắt `--vlm-refine-weakest` trên `v4` sẽ giữ nguyên `Full-Chain Hit@1` (`61/200`), không làm giảm `Video Hit@1`, và giảm mạnh latency `p99`.
- **H2 (Grounder Debiasing):** Huấn luyện thêm mất mát độ dài bất đối xứng (`dur_loss_weight=0.8`, `w_over=1.0`, `w_under=0.25`) + `sharp_targets=True` (và tùy chọn thu hẹp `peak_window_radius=4`) sẽ giảm `dur_ratio_median` và tỷ lệ `too_long`, từ đó kiểm chứng xem có tăng `Full-Chain Hit@1` hay bị đánh đổi bởi `too_short` / `zero_overlap`.

---

## 3. Thiết lập Ablation & Kết quả Thực nghiệm (`Tune`, RTX 3060 6GB)

### 3.1 Mã nguồn & Tests TDD

- `src/videntra/localization/vpg_transformer.py`: bổ sung `compute_asymmetric_duration_loss()`, mở rộng `sharp_targets: bool = False` trong `compute_attention_alignment_loss()`, và scale bán kính `_peak_anchored_boundary_prob` theo `M / 48.0`.
- `scripts/train_vpg_transformer.py`: bổ sung `--init-from-dir`, `--override-peak-radius`, `--dur-loss-weight`, `--dur-w-over`, `--dur-w-under`, `--sharp-targets`, log latency `mean/p95/p99` và `best_per_query_hits` / `source_group_ids`.
- `scripts/benchmark_local_unified.py`: bổ sung `--export-vlm-preds` để đóng băng dự đoán trước/sau VLM mà không đổi luồng chạy chuẩn.
- `scripts/diagnose_vpg_v4_errors.py`: tách biệt Ground Truth, chỉ đọc `*_preds.json` và `tune_manifest.json`.
- `tests/localization/test_vpg_transformer.py`: viết 3 unit test fail trước khi cài code (`test_asymmetric_duration_loss_penalizes_overlength_more_than_underlength`, `test_peak_anchored_boundary_prob_scales_with_resolution`, `test_attention_alignment_sharp_targets_no_dilation`); chạy pass **`26/26`** sau khi hoàn thiện.

### 3.2 Checkpoints & SHA-256

| Nhóm Checkpoint | Seed 42 (SHA-256) | Seed 102 (SHA-256) | Seed 202 (SHA-256) |
| :--- | :--- | :--- | :--- |
| `vpg_sota_v3` *(Champion 48f)* | `5e8c74afc2b55f1495b9dbb18219d578c495ac8be8201ab3eaa38973d142ba51` | `505d2193b9c4f1640e72c294aa274bf2987597c89f560a8199ff19fab174ff1a` | `f15aa9d595e2da90d13cfb6619158a5dfa8a33b8ce3541b56acccecc1667f735` |
| `vpg_sota_v4/rl` *(Baseline E2E)* | `753a77c09c0d77687425f328a9d1255cb3cd2710a1114f7611ef419e1d1832f3` | `5caea78fed29b5cd3a9bc2211583961f0c0b27d85df11b2d3078e7a6b4984c7e` | `2b075982ea174c3de98cf8ea2fa2e5bb0cd5e46802527c5c528496dfc9590fe6` |
| `vpg_v3_debiased_dur` *(Abl A)* | `44d66877787e02c349d86f439e04c6967105d473dbb54ff52e488ce688c35c05` | `5b2b93037c35f4bdd5a24b1d2468fbb5238afe1524e541cbbd26c0a2be36b52e` | `32f898e135f4b88ffb1ee0e43d2c7e371a567f7bd826a372af195f7a125d8b9f` |
| `vpg_v3_debiased_dur_peak4` *(Abl B)* | `79961fa5b943b04dbe0c94563526ba13e06353bf457d968428f0c7d60893349e` | `0c15863db1986a092e1bf608124537676d9ea93a45945b8d9b032d434cb263d0` | `9f0f13d16974bf35d05fac97e07919b986ad87e50f530a97465a0b337b590ff6` |
| `vpg_v4_debiased` *(Abl E2)* | `74412ed3da1617bfe62d4967af09de9c0fc6e3701e77dab385f5206ec2462b11` | `2a86add99edc641e3d090204254ffe507c602391ef376405844af1788b5f1cc3` | `61440dbdaac033d228facdb694dda4134565bf55fe089ef97153b8ae0a253c49` |

*(Lưu ý: SHA-256 trên trích nguyên văn từ receipt `benchmark/vpg_overlength_debias_ablation_20261202.json`.)*

### 3.3 Giao thức 1: `3-Backbone 48f` (`Tune 400q`, `9,207` video sạch train, `alpha=0.0, beta=1.0`)

| Phương pháp | Đúng chuỗi / Tổng | `Full-Chain Hit@1` | `Video Hit@1` | `K=3 Hit@1` | `K≥4 Hit@1` | `Per-Event tIoU ≥ 0.5` | `dur_ratio` trung vị | Latency `med / p95 / p99` | Peak VRAM alloc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vpg_sota_v3` (Baseline Champion `48f`)** | **`133/400`** | **`33.25%`** | 90.25% | **51.34%** | **16.75%** | **59.25%** | `1.2017×` | `89.74 / 124.37 / 225.20 ms` | `171.33 MiB` |
| **Ablation A (`v3` + AsymDur `0.8` + SharpTargets)** | `126/400` | `31.50%` | 91.00% | 49.20% | 15.31% | 59.06% | `1.1314×` | `106.41 / 135.94 / 156.38 ms` | `180.69 MiB` |
| **Ablation B (`Abl A` + `override_peak_radius 4`)** | `124/400` | `31.00%` | **91.25%** | 46.52% | **16.75%** | 58.64% | `1.1232×` | `94.62 / 101.50 / 105.17 ms` | `180.69 MiB` |
| **`vpg_v4_debiased` (`48f` direct eval)** | `130/400` | `32.50%` | 91.00% | 50.27% | 16.27% | **59.25%** | **`1.1165×`** | `81.83 / 88.27 / 94.44 ms` | `181.50 MiB` |

**Paired Bootstrap CI 95% theo `source_group_id` (`n = 400` nhóm):**
- `Abl A − v3`: `-1.75 pp` (`CI95 [-3.50%, -0.25%]`), `rescued = 3`, `lost = 10`, `net = -7`.
- `Abl B − v3`: `-2.25 pp` (`CI95 [-5.00%, +0.50%]`), `rescued = 11`, `lost = 20`, `net = -9` (`Abl B − Abl A`: `-0.50 pp`, `net = -2`).
- `v4_debiased − v3`: `-0.75 pp` (`CI95 [-3.25%, +1.50%]`), `rescued = 10`, `lost = 13`, `net = -3`.

### 3.4 Giao thức 2: `E2E Lean Cascade + C2F Top-5 + VLM margin_gate=0.32` (`Tune 200q`, `220` video, VLM cache rỗng đầu mỗi lượt)

| Phương pháp | Pre-VLM (`VH@1 / FC@1 / PE`) | Post-VLM Đúng chuỗi | `FC@1` | `VH@1` / `MRR@20` | `K=3` / `K≥4` | `Per-Event tIoU ≥ 0.5` | Latency `med / mean / p95 / p99` (E2E) | Peak VRAM (`alloc / res`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v4` Baseline (`+ VLM refine`)** | `88.50% / 29.50% (59) / 55.24%` | **`61/200`** | **`30.50%`** | **`94.00%`** / **`0.9632`** | `50.00%` / `15.93%` | `58.34%` | `377.91 / 1,360.12 / 2,895.09 / 4,178.77 ms` | `3,053.7 / 4,210.0 MiB` |
| **Ablation E1 (`v4` TẮT `--vlm-refine-weakest`)** | `88.50% / 29.50% (59) / 55.24%` | **`61/200`** | **`30.50%`** | **`94.00%`** / **`0.9632`** | `50.00%` / `15.93%` | **`58.46%`** | **`336.23 / 1,204.83 / 2,703.86 / 2,788.33 ms`** | `3,053.7 / 4,210.0 MiB` |
| **Ablation E2 (`vpg_v4_debiased + VLM refine`)** | **`90.00%` / `28.00% (56)` / `57.42%`** | `56/200` | `28.00%` | `91.50%` / `0.9507` | `47.67%` / `13.27%` | `58.11%` | `334.02 / 1,339.96 / 2,844.29 / 4,053.76 ms` | `3,053.7 / 4,212.0 MiB` |

**Paired Bootstrap CI 95% theo `source_group_id` (`n = 200` nhóm):**
- `Abl E1 − v4 Baseline`: `0.00 pp` (`CI95 [0.00%, 0.00%]`), `rescued = 0`, `lost = 0`, `net = 0`; cắt **`-1,390.44 ms` ở `p99`** (`4,178.77 → 2,788.33 ms`) và **`-155.29 ms` mean**, đồng thời nhích `Per-Event` (`58.34% → 58.46%`, riêng `K≥4` events `53.53% → 53.69%`).
- `Abl E2 − Abl E1` (và `Abl E2 − v4`): `-2.50 pp` (`CI95 [-6.50%, +1.00%]`), `rescued = 5`, `lost = 10`, `net = -5`. Giải phẫu lỗi E2 xác nhận mục tiêu debias chạy đúng hướng ở mặt hình học (`too_long` 1-miss giảm `85.7% → 74.0%`, `dur_ratio` 1-miss giảm `2.71× → 2.42×`, `>=0.40` tăng `15/49 → 22/50`), nhưng làm tăng cắt hụt (`too_short`: `40 → 58`, `zero_overlap`: `32 → 43`) nên kéo tụt tỷ lệ qua ngưỡng cứng `tIoU ≥ 0.5`.

### 3.5 Lệnh Chạy Đối chứng Đại diện

```powershell
# 1) Đóng băng dự đoán v4 baseline & Ablation E1 (tắt --vlm-refine-weakest) trên Tune 200q
.\.venv\Scripts\python.exe scripts/benchmark_local_unified.py --lean-vpg-cascade --coarse-to-fine-top-k 5 --grounder-dir work/activitynet_videocomp_20261124/vpg_sota_v4/rl --vlm-margin-gate 0.32 --export-vlm-preds work/experiments/vpg_v4_error_diagnosis_20261202/e1_v4_no_vlm_refine_preds.json --out-json work/experiments/vpg_v4_error_diagnosis_20261202/e1_v4_no_vlm_refine_report.json

# 2) Chẩn đoán tách biệt Ground Truth trên dự đoán đóng băng
.\.venv\Scripts\python.exe scripts/diagnose_vpg_v4_errors.py --preds-json work/experiments/vpg_v4_error_diagnosis_20261202/v4_e2e_preds.json --out-json work/experiments/vpg_v4_error_diagnosis_20261202/diagnosis.json

# 3) Fine-tune & đánh giá debiasing trên giao thức 48f (Ablation A)
.\.venv\Scripts\python.exe scripts/train_vpg_transformer.py --cpu-buckets --train-splits train_clean,train_clean_ext --init-from-dir work/activitynet_videocomp_20261124/vpg_sota_v3 --out-dir work/activitynet_videocomp_20261124/vpg_v3_debiased_dur --dur-loss-weight 0.8 --dur-w-over 1.0 --dur-w-under 0.25 --sharp-targets --epochs 12 --lr 2e-4 --eval-split tune --eval-tag 48f_direct_tune400
```

---

## 4. Kết luận Quyết định Champion (`Zero Leakage`)

- **Không thay Champion `48f`:** `vpg_sota_v3` giữ vững mốc **`133/400 (33.25%)`** trên `Tune` (và **`123/400 = 30.75%`** trên `Valid-Confirm`). Do `Ablation A/B` và `vpg_v4_debiased` đều thấp hơn trên `Tune`, **không đủ bằng chứng để đổi Champion** và không chạm vào `Valid-Confirm`, `Test`, `fresh_test`.
- **Áp dụng cấu hình E2E Lean Cascade `v4` tối ưu (`Ablation E1`):** giữ **tắt `--vlm-refine-weakest`** (đây cũng là mặc định sẵn trong `src/videntra/cli.py`), giữ nguyên **`61/200 (30.50%)`** `Full-Chain Hit@1` và **`94.00%`** `Video Hit@1`, nâng `Per-Event` lên **`58.46%`**, và rút ngắn latency **`p99`** từ **`4,178.77 ms` xuống `2,788.33 ms`** trên RTX 3060 Laptop 6GB.
