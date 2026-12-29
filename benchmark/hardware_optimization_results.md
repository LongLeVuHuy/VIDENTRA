# Kết quả Tối ưu Hiệu năng Phần cứng (`Wave A` Micro-Benchmark & Parity Verification)

- **Ngày đo:** `2026-12-15`
- **Phần cứng đích:** `NVIDIA GeForce RTX 3060 Laptop GPU (6 GiB VRAM, WDDM)` + `32 GiB RAM`
- **Thư mục receipts:** `work/experiments/hw_opt_20261215/`
- **Tài liệu thiết kế:** [docs/research/hardware_performance_audit.md](../docs/research/hardware_performance_audit.md)

## 1. Real Workload: `VIDENTRAVCMRStage2V4` + `TVRFeatureBank` (`tvr_train_sub`)

Thiết lập cố định: `seed=20261215`, `batch_size=12`, `long_batch_size=6`, `grad_accum=3`, `n_neg=8`, `20` warm-up steps + `150` measured steps.
Baseline chạy trên mã `VCMR v4` nguyên bản trước Wave A2; các cấu hình tối ưu bật `P0-1` (branchless masked CE + deferred GPU scalar loss), `P0-2` (giới hạn luồng CPU/OpenMP/MKL theo profile), `P0-3` (`AdamW(fused=True)` + Ampere `TF32`), `P1-1` (precompute static `sub_nz_by_vid` + `lengths_cpu`), và `P1-2` (`WindowsPinnedPrefetcher` + async H2D copy stream).

| Phương pháp / Profile | `sec/step` | `steps/s` | Speedup | GPU Util Avg / p95 (%) | `sys_cpu` Avg (%) | Peak VRAM (`nvidia-smi` / Torch MiB) | Temp Avg / Max (°C) | Power Avg (W) | `J/step` (Δ%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Unmodified (FP16) | `0.2856` | `3.502` | `1.000×` | `52.28 / 65.0` | `55.26` | `2975 / 2820` | `67.04 / 74.0` | `79.84` | `22.80` |
| Profile `eco` (`2` threads, FP16) | **`0.2359`** | **`4.238`** | **`1.210×`** | **`60.02 / 74.0`** | **`31.62`** | `3269 / 3102` | `69.00 / 75.0` | `86.73` | **`20.46 (-10.25%)`** |
| Profile `balanced` (`4` threads, FP16) | `0.2463` | `4.060` | `1.159×` | `57.40 / 70.0` | `39.01` | `3433 / 3266` | `67.55 / 74.0` | `84.13` | `20.72 (-9.13%)` |
| Profile `performance` (`6` threads, FP16) | `0.2470` | `4.049` | `1.156×` | `56.89 / 70.0` | `47.07` | `3555 / 3388` | `67.91 / 75.0` | `84.13` | `20.78 (-8.87%)` |
| Probe `P3-1` (`balanced`, BF16) | `0.2479` | `4.033` | `1.152×` | `55.76 / 73.0` | `41.54` | `3489 / 3318` | `67.11 / 75.0` | `83.41` | `20.68 (-9.30%)` |

### Phân rã Thời gian Pha (`PhaseTimer`, mean ms/step)

| Profile | `data_wait` (ms) | `h2d` (ms) | `fwd_loss` (ms) | `bwd` (ms) | `opt` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Unmodified (FP16) | `43.87` (`14.44%`) | `13.58` (`4.47%`) | `88.17` (`29.03%`) | `155.85` (`51.32%`) | `2.21` (`0.73%`) |
| Profile `eco` (FP16) | `0.25` (`-99.4%`) | `0.08` (`-99.4%`) | `89.41` | `143.93` | `1.29` |
| Profile `balanced` (FP16) | `0.20` (`-99.6%`) | `0.12` (`-99.1%`) | `94.16` | `149.77` | `1.34` |
| Profile `performance` (FP16) | `0.23` (`-99.5%`) | `0.12` (`-99.1%`) | `95.43` | `149.19` | `1.32` |

- `WindowsPinnedPrefetcher` + static precomputation xóa bỏ hầu như toàn bộ CPU data wait (`43.87 ms -> 0.20–0.25 ms`) và H2D blocking (`13.58 ms -> 0.08–0.12 ms`).
- Trên laptop chung ống tản nhiệt CPU/GPU, `eco` (`cpu_threads=2, interop=1`) đạt hiệu năng thực tế cao nhất (`+21.0%` throughput, `-23.64 pp` system CPU, `-10.25%` năng lượng/bước, Peak VRAM `3269 MiB < 4096 MiB`) vì loại bỏ tranh chấp thread OpenMP với prefetcher và giảm tải nhiệt CPU.

### Cổng Kiểm chứng Tương đương Số học (Numerical Parity Gate)

| Profile | `step_50_loss` (`|Δ|`) | `mean_loss_50` (`|Δ|`) | `final_loss` (`|Δ|`) | `grad_norm_step51` (`rel Δ`) | Gate (`<= 1e-3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Unmodified (FP16) | `23.984781` | `24.334621` | `25.026495` | `5.869102` | — |
| `eco` (FP16) | `23.984730` (`5.1e-5`) | `24.334621` (`0.0`) | `25.026503` (`8.0e-6`) | `5.870162` (`1.8e-4`) | **PASS** |
| `balanced` (FP16) | `23.984743` (`3.8e-5`) | `24.334620` (`1.0e-6`) | `25.026611` (`1.16e-4`) | `5.869993` (`1.5e-4`) | **PASS** |
| `performance` (FP16) | `23.984783` (`2.0e-6`) | `24.334625` (`4.0e-6`) | `25.026602` (`1.07e-4`) | `5.869677` (`9.8e-5`) | **PASS** |
| `balanced` (BF16 probe) | `23.984648` (`1.33e-4`) | `24.334468` (`1.53e-4`) | `25.025522` (`9.73e-4`) | `5.859622` (`1.6e-3`) | Chậm hơn FP16; giữ **FP16 mặc định** |

*(Lưu ý: `mean_loss_150` trong `vcmr_v4_baseline_receipt.json` tính trên `[20:170]` = `24.223448`, còn `benchmark_hardware_optimizations.py` tính trên `[:150]` = `24.282559–24.282596`; parity step-khớp trực tiếp tại `step_50`, `mean_50`, và `final_loss` đều `< 1.2e-4` cho mọi profile FP16.)*

## 2. Synthetic Micro-Benchmark (`20` warm-up + `150` steps × `3` trials)

| Profile | `sec_per_step_mean` | `steps/s` | Speedup | `final_loss` (`|Δ|`) | `J/step` (Δ%) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `0.001981` | `523.40` | `1.000×` | `3.114997` | `0.0522` | — |
| `eco` | `0.001737` | `570.14` | `1.090×` | `3.114998` (`1e-6`) | `0.0469 (-10.15%)` | **PASS** |
| `balanced` | `0.001753` | `566.56` | `1.083×` | `3.114998` (`1e-6`) | `0.0474 (-9.20%)` | **PASS** |
| `performance` | `0.001568` | `631.67` | `1.207×` | `3.114998` (`1e-6`) | `0.0425 (-18.58%)` | **PASS** |

## 3. Khuyến nghị Vận hành (`Wave C`)

- **Chạy huấn luyện `VCMR v4` 14-epoch (`Wave C`):** Dùng `--runtime-profile eco` (hoặc `balanced`), vừa nhanh hơn **`+21.0%`** (`~0.236 s/step`, rút ngắn `14` epoch xuống còn ~`6.0–6.2h` thay vì `~7.5h`), vừa hạ `sys_cpu` xuống `~31.6%` và tiết kiệm `10.25%` điện năng với `Peak VRAM = 3269 MiB < 4.0 GiB`.
- **Giữ nguyên FP16 AMP mặc định** (không bật BF16 cho `VCMR v4` trên Ampere Laptop GPU).
