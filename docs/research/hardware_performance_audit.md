# VIDENTRA Hardware Performance Audit, Post-`task-604` Profiling Plan & Sustainable Runtime Profiles

- **Ngày lập:** `2026-12-15`
- **Tác giả:** `research-lead` (phối hợp telemetry từ `@ops-keeper` `#72` và trạng thái training từ `@tvr-trainer` `#71`)
- **Phạm vi tuân thủ:** Audit **read-only 100%** — tuyệt đối không can thiệp tiến trình đang chạy `task-604` (`vcmr_stage2_v4_fixed`), không chỉnh sửa bất kỳ module nào đang được `task-604` import, không chạy lệnh GPU trong lúc chờ hoàn tất `task-604`.
- **Ràng buộc an toàn phần cứng & khoa học:**
  - **CẤM** thay đổi BIOS, NVIDIA driver, CUDA Toolkit, power limit (`nvidia-smi -pl`), undervolt, overclock hay Windows Power Plan.
  - **100% tối ưu phần mềm** (Python / PyTorch / DataLoader / CUDA Stream / Runtime Profiles / Thermal Pacing).
  - **Zero Compromise:** Không đánh đổi chất lượng mô hình, khả năng tái lập (`seed` / determinism / receipt) hay bất biến Zero Leakage.

---

## 1. Baseline Hardware Telemetry & Hot-Path Audit (Read-Only)

### 1.1. Phần cứng đích & Snapshot Telemetry Thực tế (`VCMR v4`, `task-604`)

| Thông số | Phần cứng / Đo đạc trực tiếp (`#70` & `#72`, `2026-12-15T17:41:57+07:00`) | Mục tiêu bền vững (cần kiểm chứng thực nghiệm sau `task-604`) |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen 9 5900HX (`8 cores / 16 logical threads`) | — |
| **GPU** | NVIDIA GeForce RTX 3060 Laptop GPU (`Ampere SM 8.6`, `6,144 MiB VRAM`) | — |
| **System RAM** | `31.42 GiB` tổng; đang dùng **`23.13 GiB` (`73.6%`)** | Peak hệ thống `< 20 GiB` (tránh paging/OOM) |
| **Training Process RSS** | PID `33608` (`train_tvr_vcmr_v4.py`): **`10.334 GiB RSS`** (`TVRFeatureBank` in-memory) | Không nhân bản `TVRFeatureBank` qua `spawn` |
| **CPU Utilization** | System `46.44%`; riêng Python training **`38.83–44.1%`** (`706.4%` psutil ≈ `7–9` threads hoạt động liên tục) | Python training avg **`15–25%`** (~`2–4` threads), laptop mượt mà |
| **GPU Utilization** | Avg **`51–52.2%`** (peak `75%`) — bị nghẽn CPU & CUDA sync | Tăng hiệu suất sử dụng GPU (giảm idle bubble) |
| **VRAM Peak** | Torch peak `2,824 MiB`; `nvidia-smi` **`2,979 / 6,144 MiB`** | `< 5.0 GiB` (giữ trần an toàn `< 4.0 GiB` cho training dài) |
| **GPU Temp / Power** | **`82–85°C`**, **`82.11–91 W`** (chia sẻ ống đồng tản nhiệt với CPU `~7` cores đang chạy) | `ECO`: ưu tiên **`< 80°C`** bằng software pacing; `BALANCED`: ổn định `< 83°C` |
| **Training Throughput** | `0.311 s/step` (`1,860.1 s` ≈ `31 min/ep`, `6,494` micro-steps/ep) | Kỳ vọng **`1.5–2.0×`** throughput ở `BALANCED`/`PERFORMANCE` (đo thực tế sau `task-604`) |

> **Ghi nhận tiến độ khoa học của `task-604` (`#71`):** Ở `ep 06`, `VCMR v4` đã vượt ngưỡng `R3-H1` Dev gate (`15.0 / 9.2`) với `SVMR 0.5/0.7-r1 = 44.00 / 26.53` và `VCMR-K30 0.5/0.7-r1 = 15.17 / 9.41` (`0.7-r10 = 25.98`, `0.5/0.7-r100 = 55.19 / 44.97`). Tiến trình đang ở cuối `ep 08` (ETA hoàn tất `ep 10 + final eval` ~1.35h) và được giữ nguyên tuyệt đối không gián đoạn.

---

### 1.2. Kết quả Read-Only Hot-Path Audit trên 5 Script Chính

1. **[train_tvr_vcmr_v4.py](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v4.py) & [model_vcmr_v4.py](file:///d:/PROJECT/VIDENTRA/src/videntra/benchmarks/tvr/model_vcmr_v4.py) (TVR Stage-2 VCMR v4):**
   - **8 điểm chặn đồng bộ CUDA→CPU trên MỖI micro-step (`~51,952` lần/epoch!):**
     - [model_vcmr_v4.py#L413](file:///d:/PROJECT/VIDENTRA/src/videntra/benchmarks/tvr/model_vcmr_v4.py#L413): `if eff_rows is not None and not bool(eff_rows.any()):` được gọi **2 lần/step** (`l_vis` tại `#L436`, `l_sub` tại `#L440`) → ép đồng bộ D2H + `cudaStreamSynchronize` ngay giữa forward/loss trước cả `.backward()`.
     - [model_vcmr_v4.py#L453-L458](file:///d:/PROJECT/VIDENTRA/src/videntra/benchmarks/tvr/model_vcmr_v4.py#L453-L458): gọi `.detach().item()` **6 lần liên tiếp mỗi micro-step** (`total`, `bnd`, `bnd_fus`, `bnd_vis`, `bnd_sub`, `off`), xả cạn toàn bộ GPU command queue trước `.backward()`.
   - **Thiếu cấu hình giới hạn CPU threads & Ampere Tensor Cores:**
     - Không có `torch.set_num_threads` / `torch.set_num_interop_threads` / `OMP_NUM_THREADS` / `MKL_NUM_THREADS` → OpenMP mặc định bung `8` threads + spin-wait trên Ryzen 9 5900HX (`706.4%` CPU).
     - [train_tvr_vcmr_v4.py#L459](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v4.py#L459): `torch.optim.AdamW(...)` chưa bật `fused=is_cuda` (RTX 3060 Ampere SM 8.6 hỗ trợ fused multi-tensor AdamW giảm mạnh CPU kernel-launch overhead).
     - Chưa bật `torch.backends.cuda.matmul.allow_tf32 = True` / `cudnn.allow_tf32 = True` cho phần tính toán FP32 (LayerNorm, loss, head).
   - **DataLoader đồng bộ trên main thread (`num_workers=0`) & cấp phát/copy trùng lặp ~60–110 MB/step:**
     - [train_tvr_vcmr_v4.py#L457](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v4.py#L457): `DataLoader(..., num_workers=0, pin_memory=is_cuda)` dựng toàn bộ batch **tuần tự trên main thread khi GPU ngồi không**, sau đó `pin_memory=True` gọi `cudaHostAlloc` mới và copy lần 2 mỗi step.
     - [train_tvr_vcmr_v3.py#L94-L118](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v3.py#L94-L118): `_sample_negs` chạy list comprehension lọc `v in self.train_vid_set and v != pos_vn` trên `12 × 100 = 1,200` phần tử chuỗi mỗi micro-step dù `hard_negs_map` tĩnh qua mọi epoch.
     - [train_tvr_vcmr_v3.py#L144](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v3.py#L144) & [L209](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v3.py#L209): tính lại `np.abs(s_pos).sum(axis=-1) > 1e-3` và `compute_nonzero_sub_mask(sa_t)` (FP16 trên CPU — không có SIMD FP16 nhanh nên OpenMP phải ép kiểu FP16→FP32) tới **`108` lần/step** trên dữ liệu subtitle tĩnh!
   - **Vòng Eval (`evaluate_vcmr_dev_v4`, `evaluate_svmr_dev_v4`):**
     - [train_tvr_vcmr_v4.py#L110](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v4.py#L110), [#L248](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v4.py#L248): dùng `@torch.no_grad()` thay vì `@torch.inference_mode()`.
     - [train_tvr_vcmr_v4.py#L180-L197](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v4.py#L180-L197): bắn tới `bs × cur_m = 80` lệnh H2D nhỏ lẻ `.to(device)` trong vòng `for` lồng nhau thay vì đóng gói 1 tensor CPU/pinned liên tục rồi chuyển 1 lần `non_blocking=True`.
     - [train_tvr_vcmr_v4.py#L216-L239](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vcmr_v4.py#L216-L239) & [model_vcmr_v4.py#L504-L520](file:///d:/PROJECT/VIDENTRA/src/videntra/benchmarks/tvr/model_vcmr_v4.py#L504-L520): gọi `decode_vcmr_v4_spans` lặp lại `3` lần cho `k_list=(10, 30, 50)` trên cùng `b_st_all`/`b_ed_all`, mỗi lần phát sinh `4` lượt `.cpu().numpy()` sync cho từng query.

2. **[train_tvr_vr_v3.py](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vr_v3.py) (TVR Stage-1 VR v3):**
   - Lặp lại cùng nhóm bottleneck: không giới hạn CPU threads, `num_workers=0` ([L393](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vr_v3.py#L393)), unfused `AdamW` ([L395](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vr_v3.py#L395)), không bật TF32, `.item()` sync mỗi step trong `compute_vr_v3_loss` ([L449](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vr_v3.py#L449)), và copy từng query đơn lẻ lên GPU trong `_score_queries_v3` ([L229-L234](file:///d:/PROJECT/VIDENTRA/scripts/train_tvr_vr_v3.py#L229-L234)).

3. **[eval_vprg_benchmark.py](file:///d:/PROJECT/VIDENTRA/scripts/eval_vprg_benchmark.py) (Track 1 VPRG ActivityNet `val_2` / Dev, `N=4,885` video, `~17,031` câu):**
   - **CẢNH BÁO RAM NGHIÊM TRỌNG ([L162-L176](file:///d:/PROJECT/VIDENTRA/scripts/eval_vprg_benchmark.py#L162-L176)):**
     - `sim_gms = (f_mat.reshape(n_g * m_frames, -1) @ t_mat.T).reshape(n_g, m_frames, len(all_sents))` cấp phát một ma trận đơn kích thước `4,885 × 48 × 17,031 × 4 bytes` ≈ **`15.97 GiB` RAM**!
     - Khi `retrieval_mode == "calibrated"`, dòng `np.partition(sim_gms, ...)` ([L174](file:///d:/PROJECT/VIDENTRA/scripts/eval_vprg_benchmark.py#L174)) nhân bản thêm **`~16 GiB` RAM** nữa → đỉnh RAM **~`32+ GiB`**, gây swap thrashing/OOM trên máy `32 GiB` (vượt xa trần `< 20 GiB`)!
     - **Giải pháp:** Chia khối theo câu (`sent_chunk = 512` hoặc `1024`) — chỉ giữ kết quả rút gọn `sim_max_gs (4885, S)` và `sim_topk_gs (4885, S)` (`~330 MB` mỗi ma trận) → giảm đỉnh RAM của bước này từ **`~16–32 GiB` xuống `< 1.0 GiB`** (giảm ~`20–30×`) và tăng tốc nhờ vừa L3 cache (hoặc thực thi GEMM FP16 trên GPU theo chunk).
   - Ngoài ra, vòng lặp Python `for qi in range(n_q): sorted(...)` tại [L779-L782](file:///d:/PROJECT/VIDENTRA/scripts/eval_vprg_benchmark.py#L779-L782) có thể tăng tốc bằng `np.argpartition` / `np.argsort` theo lô, và `_ground_vpg_model` ([L487-L505](file:///d:/PROJECT/VIDENTRA/scripts/eval_vprg_benchmark.py#L487-L505)) gọi `gallery_feats[vid]["ordinals"].tolist()` lặp lại `~488,500` lần (100 lần/video × 4,885 queries) trên mảng tĩnh.

4. **[extract_vprg_pel_features.py](file:///d:/PROJECT/VIDENTRA/scripts/extract_vprg_pel_features.py) (Track 1 `PE-Core-L-14-336` Extractor):**
   - **Model Reload mỗi Shard ([L293-L298](file:///d:/PROJECT/VIDENTRA/scripts/extract_vprg_pel_features.py#L293-L298)):** gọi `encoder(...)` (`_encode_openclip_frames_and_texts`) bên trong vòng lặp shard khiến model `PE-Core-L-14-336` bị nạp lại từ ổ cứng lên GPU **49 lần** cho `val_2` (`4,885` video / `100` shard), lãng phí phút chờ nạp trọng số và gây phân mảnh CUDA allocator.
   - **Nén zlib đồng bộ trên FP16 mật độ cao ([L66](file:///d:/PROJECT/VIDENTRA/scripts/extract_vprg_pel_features.py#L66)):** `np.savez_compressed` chạy đơn luồng CPU nén embeddings FP16 ngẫu nhiên (tỷ lệ nén rất thấp) trong khi GPU chờ rỗi.
   - **Pipeline Decode → Encode → Save tuần tự ([L263-L321](file:///d:/PROJECT/VIDENTRA/scripts/extract_vprg_pel_features.py#L263-L321)):** `decode_workers=6` (cần giới hạn `2–3` ở `ECO`), GPU đứng yên 0% suốt pha decode shard và pha ghi đĩa; thêm 1-shard-ahead background decoder + background writer (giữ tối đa 1 shard đang chờ trên RAM) sẽ chồng lấp CPU/IO với GPU sạch sẽ.

---

## 2. Phân tích Nguyên nhân Gốc (Root-Cause Analysis): Vì sao `~44%` CPU (`7–9` threads) nhưng GPU chỉ `~51–52%` & Nhiệt độ `82–85°C`?

```mermaid
flowchart LR
    A["Main Thread Synchronous Collate\n(num_workers=0, 1200 set lookups\n+ 108x FP16 CPU abs().sum()\n+ 60-110MB copy + pin_memory alloc)"] -->|"GPU Idle Bubble #1"| B["GPU Forward\n(Windowed Attn + Packed BiGRU)"]
    B -->|"2x bool(eff_rows.any())\n+ 6x .item() D2H Sync!"| C["GPU Pipeline Drain\n(Idle Bubble #2)"]
    C --> D["Backward + Unfused AdamW\n(100+ small param kernels\n+ GradScaler sync)"]
    D -->|"Shared Laptop Heatpipe"| E["CPU 7-9 OpenMP Threads (~40W)\n+ GPU (~82-91W)\n=> GPU Temp 82-85°C"]
```

1. **Nguyên nhân #1 — GPU Starvation do 8 lần D2H Sync/step + Synchronous Collate (`GPU Util 51–52%`):**
   - Mỗi micro-step `0.311s`, GPU chỉ thực sự tính toán một phần cửa sổ thời gian; phần còn lại bị chặn cứng bởi: (a) chờ main thread dựng và pin `~60–110 MB` batch (`num_workers=0`), và (b) 2 lần `bool(eff_rows.any())` + 6 lần `.item()` ép `cudaStreamSynchronize` giữa `forward` và `backward`.
2. **Nguyên nhân #2 — OpenMP Spin-Wait & CPU FP16 Emulation (`706.4%` CPU = ~`7–9` threads):**
   - Không có `torch.set_num_threads(...)` khiến PyTorch gọi toàn bộ `8` physical cores cho mọi phép toán tensor CPU nhỏ trong `collate_vcmr_v4_batch`, đặc biệt là `compute_nonzero_sub_mask(sa_t)` chạy `abs().sum()` trên `float16` ở CPU 108 lần mỗi step.
3. **Nguyên nhân #3 — Shared Laptop Thermal Coupling (`82–85°C` dù GPU chỉ `51%`):**
   - Trên laptop Ryzen 9 5900HX + RTX 3060, CPU và GPU dùng chung cụm ống đồng tản nhiệt. Khi CPU đốt công suất vô ích ở `~7` threads OpenMP spin-wait song song với GPU `82–91W`, tổng nhiệt lượng đẩy nhiệt độ GPU chạm `85°C` và khiến máy phản hồi chậm.
   - **Hệ quả quan trọng:** Chỉ riêng việc **giảm CPU xuống `15–25%` (`2–4` threads) + loại bỏ tính lại mask FP16 trên CPU** đã vừa tăng tốc nạp dữ liệu, vừa cắt trực tiếp nhiệt lượng thừa trên ống đồng dùng chung — trước cả khi cần kích hoạt `ThermalWatchdog` pacing ở chế độ `ECO`.
4. **Nguyên nhân #4 — Bẫy `spawn` RAM trên Windows (Tại sao KHÔNG được đặt `num_workers=4`):**
   - Với `train_tvr_vcmr_v4.py` giữ `10.334 GiB RSS` và hệ thống đang dùng `23.13 / 31.42 GiB`, tăng `DataLoader(num_workers=2..4)` trên Windows (`spawn`, không có copy-on-write `fork`) sẽ nhân bản `TVRFeatureBank` lên `30–50 GiB` → treo máy/OOM ngay lập tức. Mọi giải pháp prefetch trên Windows bắt buộc phải là **single-process / shared-memory / thread-backed**.

---

## 3. Kế hoạch Profiling & Kiểm chứng Hậu-`task-604` (Micro-Benchmark Protocol)

> **Quy tắc bất di bất dịch:** Chỉ chạy profiling GPU **SAU KHI `task-604` hoàn tất và lưu đủ checkpoint/eval**. Tuyệt đối KHÔNG retrain toàn bộ mô hình nhiều epoch chỉ để đo tốc độ.

### 3.1. Thiết lập Micro-Benchmark Chuẩn (Reproducible, Fixed-Seed)
- **Workload:** Đúng mô hình `VIDENTRAVCMRStage2V4` + `TVRFeatureBank` thật (`tvr_train_sub`), cố định `seed = 20261215`, cố định `batch_size=12`, `long_batch_size=6`, `grad_accum=3`, `n_neg=8`.
- **Số bước đo:** **`20` bước warm-up** (loại trừ hoàn toàn khỏi thống kê để bỏ qua CUDA context init, cuDNN heuristic search và allocator warm-up) + **`150` bước đo chính thức** (trong khoảng `100–200` steps), lặp lại **`3` trials độc lập** để báo cáo `mean ± std`, `p50 / p95 / p99` step latency.
- **Tách thời gian chính xác bằng `torch.cuda.Event(enable_timing=True)` + `perf_counter()`:**
  1. `t_data_wait_ms`: thời gian CPU chờ `next(loader)` (bao gồm `__getitem__` + `collate` + `pin_memory`).
  2. `t_h2d_ms`: thời gian chuyển tensor CPU→GPU (đo bằng CUDA Events).
  3. `t_fwd_loss_ms`: thời gian `model(...)` + `compute_vcmr_losses_v4(...)`.
  4. `t_bwd_ms`: thời gian `scaler.scale(loss).backward()`.
  5. `t_opt_ms`: thời gian `unscale_ + clip_grad_norm_ + step + update + zero_grad`.
  6. `t_sync_bubble_ms`: phần chênh wall-clock vs tổng CUDA kernel time (định lượng trực tiếp GPU starvation).
- **Trace chi tiết (1 trial ngắn 15 steps):** `torch.profiler.profile(activities=[CPU, CUDA], record_shapes=True, profile_memory=True)` xuất bảng top-15 CPU/CUDA ops và kiểm chứng số lần `cudaStreamSynchronize` giảm từ `~8/step` xuống `0/step` (trừ log step).
- **Telemetry nền (sampling mỗi `0.5s` ở luồng riêng không khóa GIL nặng):**
  - `psutil`: process CPU%, system CPU%, process RSS (GiB), system RAM used (GiB).
  - `nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw`: GPU util avg/p95, VRAM peak (MiB), GPU temp avg/max (°C), GPU power avg (W), và **năng lượng chuẩn hóa `Joules/step = avg_power_W × sec_per_step`**.

### 3.2. Cổng Kiểm chứng Đúng đắn & Tương đương Số học (Numerical Parity Gate)
Mỗi hạng mục tối ưu khi bật tăng dần (incremental A/B) PHẢI vượt qua tất cả các cổng sau (nếu fail → rollback hạng mục đó ngay):
1. **Loss Parity:** Với cùng seed & cùng batch sequence (FP16 vs FP16 optimized), sai lệch tuyệt đối của `total_loss` sau `50` steps phải thỏa `|Δloss| <= 1e-3` (cho TF32/fused AdamW/branchless CE) và `0.0` (exact bit-for-bit khi chỉ đổi thread cap/prefetcher/deferred `.item()`).
2. **Gradient Norm & Param Parity:** Relative L2 diff của gradient norm `< 1e-3`; không có `NaN`/`Inf` mới.
3. **BF16 Parity Gate (riêng P3):** Chỉ chấp nhận BF16 nếu `500`-step mini-run + `200`-query dev eval không lệch `> 0.15 pp` so với FP16 baseline và tốc độ thực sự nhanh hơn.
4. **Determinism & Resume:** `resume-ckpt` sau tối ưu vẫn khôi phục RNG & bước tiến đồng nhất; không làm hỏng bất kỳ unit test nào hiện có (`pytest -q`).

---

## 4. Optimization Backlog Xếp hạng (Impact vs Risk)

| Ưu tiên | Hạng mục tối ưu | File đích (áp dụng SAU `task-604`) | Tác động kỳ vọng (cần đo thực nghiệm) | Rủi ro & Biện pháp kiểm soát |
| :--- | :--- | :--- | :--- | :--- |
| **P0-1** | **Loại bỏ 8× D2H Sync/step:** Branchless masked CE thay `bool(eff_rows.any())`; tích lũy 6 loss scalars trên GPU, chỉ `.item()` mỗi `log_every` steps | `model_vcmr_v4.py`, `train_tvr_vcmr_v4.py`, `train_tvr_vr_v3.py` | **Rất cao:** Xóa toàn bộ sync bubble giữa forward/backward; tăng GPU util & throughput đáng kể | **Rất thấp:** Tương đương toán học 100%; unit test kiểm chứng parity `< 1e-6` cả trường hợp `eff_rows` toàn False |
| **P0-2** | **Giới hạn CPU/OpenMP/MKL Threads qua Runtime Profile:** Quét thực nghiệm `threads ∈ {2, 4, 6}` + `interop ∈ {1, 2}` | `src/videntra/runtime/hardware_profiles.py` (tích hợp mọi script) | **Rất cao cho CPU & Nhiệt:** Kỳ vọng cắt Python CPU từ `~44%` xuống `15–25%`, hạ nhiệt ống đồng chung & giữ laptop mượt | **Thấp:** Chỉ chỉnh số luồng BLAS/OpenMP; không đổi toán học |
| **P0-3** | **Bật Ampere `AdamW(fused=True)` + `TF32` (`allow_tf32=True`, `matmul_precision="high"`)** | `hardware_profiles.py`, `train_tvr_vcmr_v4.py`, `train_tvr_vr_v3.py` | **Trung bình–Cao:** Giảm overhead launch kernel optimizer trên CPU & tăng tốc ops FP32 trên RTX 3060 SM 8.6 | **Thấp:** Kiểm chứng parity `< 1e-3`; fallback an toàn nếu CPU-only |
| **P1-1** | **Precompute Dữ liệu Tĩnh trong Dataset/Bank:** Pre-filter `clean_hard_negs` (int32), precompute `sub_nonzero_mask` (bool/video, ~2 MB), precompute `i_s/i_e/use_vis/use_sub` | `train_tvr_vcmr_v3.py`, `train_tvr_vcmr_v4.py` | **Cao:** Xóa 100% `1,200` set lookups/step và `108×` CPU FP16 `abs().sum()`/step | **Rất thấp:** Dữ liệu hoàn toàn tĩnh; unit test so khớp 100% output batch với bản cũ |
| **P1-2** | **Windows-Safe Double-Buffered Pinned Prefetcher + Non-Blocking CUDA Copy Stream:** 1 background thread dựng sẵn batch `t+1` vào 2 pinned host buffers tái sử dụng + H2D async stream (`record_stream`) | `src/videntra/runtime/prefetcher.py` (standalone mới) | **Cao:** Chồng lấp 100% CPU collate + PCIe H2D với GPU compute; **0 GiB** nhân bản `TVRFeatureBank` (`+0.25 GiB` buffer cố định) | **Trung bình:** Cần test kỹ `record_stream()`, cleanup khi dừng sớm/exception, và thứ tự batch deterministic |
| **P1-3** | **Chunked `compute_paragraph_similarity_matrix` trong `eval_vprg_benchmark.py`** (chunk `sent_chunk=512` trên CPU hoặc GPU FP16) | `scripts/eval_vprg_benchmark.py` | **Sống còn cho Track 1 `val_2`:** Cắt đỉnh RAM từ **`~16–32 GiB` xuống `< 1.0 GiB`** và tăng tốc rõ rệt | **Rất thấp:** Kết quả số học khớp `< 1e-5` với phép nhân nguyên khối; kiểm chứng trên synthetic & Dev |
| **P2-1** | **Vector hóa & `@torch.inference_mode()` cho Eval (`evaluate_vcmr_dev_v4`, `evaluate_svmr_dev_v4`, `_score_queries_v3`)** — ghép 1 tensor pinned H2D/chunk, loại bỏ lặp decode 3 lần cho `K=(10,30,50)` | `train_tvr_vcmr_v4.py`, `model_vcmr_v4.py`, `train_tvr_vr_v3.py` | **Trung bình–Cao cho thời gian Eval:** Rút ngắn đáng kể thời gian eval cuối epoch (hiện ~6 min) | **Thấp:** Unit test so khớp top-100 predictions giống hệt bản cũ |
| **P2-2** | **Tối ưu `extract_vprg_pel_features.py`:** Giữ model `PE-Core-L` resident xuyên suốt các shard (tránh reload 49 lần), chuyển `np.savez` không nén (hoặc background writer) + 1-shard-ahead decode | `scripts/extract_vprg_pel_features.py` | **Trung bình–Cao cho pha trích xuất `val_2`:** Bỏ 48 lần reload model + bỏ CPU zlib bottleneck + chồng lấp decode/GPU | **Thấp:** Bảo toàn 100% định dạng `.npz`, `PTS * time_base`, `video_valid_frame_mask`, và atomic SHA-256 receipt |
| **P3-1** | **Khảo sát `bfloat16` Autocast (không cần `GradScaler`) trên RTX 3060 Ampere** | Thử nghiệm trong micro-benchmark trước | **Trung bình:** Bỏ hoàn toàn `GradScaler` unscale/overflow check & sync | **Trung bình:** Bắt buộc vượt qua BF16 Parity Gate (`§3.2`) mới cân nhắc bật; mặc định giữ `fp16` nếu có bất kỳ sai lệch nào |
| **P3-2** | **`torch.compile` (Tùy chọn/Probe-only trên Windows)** | Chỉ probe trên `model_vcmr_v4` nếu Triton/Inductor khả dụng | Chưa chắc có lợi trên Windows với độ dài biến thiên + `pack_padded_sequence` | **Cao trên Windows:** Không đưa vào default; chỉ giữ cờ opt-in sau khi benchmark chứng minh lợi ích ròng |

---

## 5. Thiết kế Project-Wide Sustainable Runtime Profiles & Standalone Modules (TDD-Ready cho `@tvr-builder`)

> **Tất cả các module dưới đây là file MỚI 100% dưới `src/videntra/runtime/` và `tests/`** — không chỉnh sửa hay chạm bất kỳ file nào `task-604` đang import. `@tvr-builder` có thể triển khai và chạy `pytest -q` trên CPU ngay lập tức!

### 5.1. Ba Cấu hình Vận hành Toàn Dự án (`VIDENTRA_RUNTIME_PROFILE`)

Mọi script trong VIDENTRA (training, evaluation, feature extraction) đọc một nguồn cấu hình duy nhất qua `resolve_runtime_profile()` với thứ tự ưu tiên: **Explicit CLI/Kwargs > `VIDENTRA_*` Env Vars > Preset của `VIDENTRA_RUNTIME_PROFILE` (mặc định `BALANCED`)**.

| Tham số / Env Var | `ECO` (Mát mẻ / Laptop tương tác / Chạy đêm) | `BALANCED` (**Mặc định**) | `PERFORMANCE` (Thông lượng tối đa, vẫn có Guard) |
| :--- | :---: | :---: | :---: |
| `VIDENTRA_RUNTIME_PROFILE` | `eco` | `balanced` | `performance` |
| `VIDENTRA_CPU_THREADS` (`torch.set_num_threads`, `OMP/MKL`) | `2` | `4` | `6` |
| `VIDENTRA_INTEROP_THREADS` (`torch.set_num_interop_threads`) | `1` | `1` | `2` |
| `VIDENTRA_DECODE_WORKERS` (cho PyAV video decode) | `2` | `4` | `6` |
| `VIDENTRA_PREFETCH_DEPTH` (pinned double-buffer queue) | `1` | `2` | `2` |
| `VIDENTRA_USE_COPY_STREAM` (async CUDA H2D stream) | `true` | `true` | `true` |
| `VIDENTRA_ALLOW_TF32` (Ampere SM 8.0+) | `true` | `true` | `true` |
| `VIDENTRA_FUSED_ADAMW` (CUDA-only) | `true` | `true` | `true` |
| `VIDENTRA_AMP_DTYPE` | `fp16` | `fp16` | `fp16` (`bf16` opt-in sau parity gate) |
| `VIDENTRA_VRAM_CAP_MIB` (soft ceiling cảnh báo/kiểm tra) | `3800` | `4096` | `5120` |
| `VIDENTRA_RAM_CAP_GIB` (process/system soft ceiling) | `18.0` | `20.0` | `24.0` |
| `VIDENTRA_TEMP_POLL_SEC` (chu kỳ poll `nvidia-smi` nhẹ) | `15.0` | `25.0` | `30.0` |
| `VIDENTRA_TEMP_SOFT_C` (ngưỡng kích hoạt soft cooldown pacing) | **`77`** | **`82`** | **`86`** |
| `VIDENTRA_TEMP_HARD_C` (ngưỡng tạm dừng hạ nhiệt / checkpoint) | **`83`** | **`87`** | **`90`** |
| `VIDENTRA_TEMP_RESUME_C` (ngưỡng nhiệt độ được phép chạy tiếp) | **`74`** | **`78`** | **`82`** |
| `VIDENTRA_SOFT_COOLDOWN_SEC` (nghỉ ngắn mỗi chu kỳ poll khi nóng) | `2.5` | `1.5` | `0.5` |
| `VIDENTRA_HARD_COOLDOWN_SEC` (nghỉ dài để xả nhiệt ống đồng) | `30.0` | `30.0` | `20.0` |
| `VIDENTRA_MAX_HARD_THERMAL_HITS` (số lần liên tiếp chạm hard → dừng sạch + lưu ckpt) | `3` | `3` | `4` |
| `VIDENTRA_MAX_STEP_STALL_SEC` (watchdog phát hiện kẹt bước) | `180.0` | `180.0` | `180.0` |

**Lưu ý bảo toàn an toàn tuyệt đối:**
- `ThermalWatchdog` hoạt động hoàn toàn ở lớp ứng dụng bằng **nhịp nghỉ phần mềm (`time.sleep`) khi `temp >= temp_soft_c` hoặc `temp >= temp_hard_c`** — tuyệt đối **KHÔNG** gọi lệnh điều chỉnh driver/clock/power-limit hay power plan hệ điều hành.
- Chu kỳ poll mặc định `15–30s` đảm bảo chi phí gọi `nvidia-smi` `< 0.1%` tổng thời gian chạy (tuyệt đối không gọi `nvidia-smi` mỗi step!).

---

### 5.2. Đặc tả API & TDD cho 3 Module Standalone Mới (`@tvr-builder`)

#### Module 1: `src/videntra/runtime/hardware_profiles.py`
- **Dataclass `RuntimeProfile` (frozen, JSON-serializable via `.to_dict()`):**
  - Chứa đầy đủ các trường ở bảng `§5.1` (`name`, `cpu_threads`, `interop_threads`, `decode_workers`, `prefetch_depth`, `use_copy_stream`, `allow_tf32`, `fused_adamw`, `amp_dtype`, `vram_cap_mib`, `ram_cap_gib`, `temp_poll_sec`, `temp_soft_c`, `temp_hard_c`, `temp_resume_c`, `soft_cooldown_sec`, `hard_cooldown_sec`, `max_hard_thermal_hits`, `max_step_stall_sec`).
- **`resolve_runtime_profile(profile_name: str | None = None, *, env: Mapping[str, str] | None = None, overrides: Mapping[str, Any] | None = None) -> RuntimeProfile`:**
  - Validate tên profile (`eco`, `balanced`, `performance`; không hợp lệ → `ValueError`).
  - Parse `VIDENTRA_*` env vars với kiểm tra biên an toàn (`cpu_threads >= 1`, `temp_resume_c < temp_soft_c < temp_hard_c`, `vram_cap_mib > 0`, `ram_cap_gib > 0`).
- **`apply_runtime_profile(profile: RuntimeProfile, *, set_env_vars: bool = True) -> dict[str, Any]`:**
  - Thiết lập `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` (khi `set_env_vars=True`).
  - Gọi `torch.set_num_threads(profile.cpu_threads)` và bảo vệ `torch.set_num_interop_threads(profile.interop_threads)` trong `try/except RuntimeError` (vì PyTorch chỉ cho phép set interop threads một lần trước parallel work).
  - Nếu `torch.cuda.is_available()`: bật/tắt `torch.backends.cuda.matmul.allow_tf32` & `torch.backends.cudnn.allow_tf32` và `torch.set_float32_matmul_precision("high" if profile.allow_tf32 else "highest")`.
  - Trả về dict receipt ghi nhận cấu hình thực tế đã áp dụng (để lưu kèm vào `history` / `receipt.json`).
- **`build_adamw_kwargs(profile: RuntimeProfile, *, is_cuda: bool) -> dict[str, Any]`:**
  - Trả về `{"fused": True}` chỉ khi `is_cuda and profile.fused_adamw` và phiên bản PyTorch hỗ trợ `fused` (kiểm tra `inspect.signature(torch.optim.AdamW)`), ngược lại `{}`.
- **`class ThermalAndReliabilityGuard`:**
  - Nhận `profile: RuntimeProfile`, injectable `gpu_probe: Callable[[], dict[str, float] | None] | None = None` (mặc định đọc `nvidia-smi` nhẹ), injectable `ram_probe: Callable[[], dict[str, float]] | None = None` (mặc định `psutil`), injectable `sleep_fn: Callable[[float], None] = time.sleep`, injectable `clock_fn: Callable[[], float] = time.monotonic`.
  - Method **`check_step(*, step: int, loss_value: float | None = None) -> GuardAction`:**
    - Kiểm tra `NaN`/`Inf` ngay trên `loss_value` (khi được truyền vào ở log steps) → trả `GuardAction(status="abort_nan", should_checkpoint=True, ...)`.
    - Chỉ gọi `gpu_probe`/`ram_probe` khi `now - last_poll >= profile.temp_poll_sec` (zero overhead trên 99% steps!).
    - Nếu `temp_c >= profile.temp_hard_c`: tăng `consecutive_hard_hits`; gọi `sleep_fn(profile.hard_cooldown_sec)`; nếu vượt `max_hard_thermal_hits` → trả `GuardAction(status="stop_thermal", should_checkpoint=True, ...)`.
    - Ngược lại nếu `temp_c >= profile.temp_soft_c`: reset `consecutive_hard_hits = 0`, gọi `sleep_fn(profile.soft_cooldown_sec)` và ghi nhận `total_cooldown_sec`, trả `GuardAction(status="paced_thermal", ...)`.
    - Nếu `sys_ram_gib > profile.ram_cap_gib` hoặc `vram_used_mib > profile.vram_cap_mib`: ghi cảnh báo có cấu trúc vào `warnings` (không crash oan, kèm cờ `memory_pressure=True` để caller tùy chọn `gc.collect()`).
    - Trả thống kê cuối phiên qua `.summary() -> dict[str, Any]` (số lần poll, `max_temp_c`, `max_power_w`, `max_vram_mib`, `max_ram_gib`, `soft_pace_count`, `hard_pause_count`, `total_cooldown_sec`).

#### Module 2: `src/videntra/runtime/telemetry_profiler.py`
- **`class PhaseTimer`:**
  - Hỗ trợ `with timer.phase("data_wait" | "h2d" | "fwd_loss" | "bwd" | "opt"):` dùng `torch.cuda.Event(enable_timing=True)` khi `use_cuda=True` và tự động fallback sang `time.perf_counter()` khi chạy CPU-only.
  - Quản lý cờ `warmup_steps`: các bước `step < warmup_steps` bị loại khỏi thống kê cuối; xuất `mean_ms`, `std_ms`, `p50_ms`, `p95_ms`, `p99_ms`, `total_ms`, `share_pct` cho từng pha.
- **`class HardwareTelemetrySampler`:**
  - Context manager chạy `1` daemon thread nhẹ lấy mẫu `psutil` (system CPU%, process CPU%, system RAM GiB, process RSS GiB) + injectable/default `nvidia-smi` probe (GPU util%, VRAM MiB, temp °C, power W) theo chu kỳ `interval_sec=0.5`.
  - Xuất `.summary(measured_steps: int, elapsed_sec: float) -> dict[str, Any]` gồm `steps_per_sec`, `sec_per_step`, `gpu_util_avg_pct`, `gpu_util_p95_pct`, `gpu_temp_avg_c`, `gpu_temp_max_c`, `gpu_power_avg_w`, `energy_joules_per_step`, `vram_peak_mib`, `proc_cpu_avg_pct`, `sys_ram_peak_gib`, `proc_rss_peak_gib`.
- **`compare_benchmark_receipts(baseline: Mapping[str, Any], candidate: Mapping[str, Any], *, max_loss_delta: float = 1e-3) -> dict[str, Any]`:**
  - Tính tỷ lệ `speedup_x`, `delta_cpu_pct`, `delta_gpu_util_pct`, `delta_temp_max_c`, `delta_vram_mib`, `delta_energy_pct`, `loss_parity_ok`, và quyết định tổng hợp `verdict: "PASS" | "FAIL_PARITY" | "REGRESSION"`.
- **`write_benchmark_receipt(path: Path, payload: Mapping[str, Any]) -> Path`:** dùng atomic write (`tmp + os.replace`).

#### Module 3: `src/videntra/runtime/prefetcher.py`
- **`class WindowsPinnedPrefetcher`:**
  - Single-process, Windows-safe (tuyệt đối KHÔNG dùng `multiprocessing.spawn`!).
  - Bao bọc một `Iterable[Mapping[str, Any]]` (ví dụ `DataLoader(num_workers=0, pin_memory=False)` hoặc generator batch có thứ tự deterministic), dùng **1 daemon `threading.Thread`** + `queue.Queue(maxsize=prefetch_depth)` để:
    1. Gọi `collate` / nhận batch `t+1` trên CPU trong khi GPU xử lý batch `t`.
    2. Pin host tensor (khi `is_cuda=True`) và tùy chọn thực hiện async H2D copy trên `torch.cuda.Stream()` riêng (có gọi `tensor.record_stream(torch.cuda.current_stream())` cho mọi tensor chuyển giao sang compute stream để tránh memory corruption của caching allocator!).
    3. Propagate ngoại lệ từ worker thread về main thread sạch sẽ và dừng thread gọn trong `finally:` kể cả khi caller `break` sớm (ví dụ `--max-steps 150`).
  - Hỗ trợ chế độ `device=torch.device("cpu")` (chạy thuần background thread queue không cần CUDA) để unit test 100% trên CPU!

#### Yêu cầu Bộ Unit Tests (`tests/test_runtime_hardware_profiles.py` — 100% CPU-safe, nhanh `< 3s`):
1. `test_resolve_runtime_profiles_defaults_and_env_overrides`: Kiểm tra đủ 3 preset `eco`/`balanced`/`performance`, mặc định `balanced`, override qua `VIDENTRA_*`, và báo `ValueError` khi cấu hình sai biên (`temp_soft_c >= temp_hard_c`, profile lạ).
2. `test_apply_runtime_profile_sets_threads_and_env`: Kiểm tra `torch.get_num_threads()` và `OMP_NUM_THREADS`/`MKL_NUM_THREADS` khớp profile, không lỗi khi gọi lặp lại nhiều lần (an toàn cho `set_num_interop_threads`).
3. `test_thermal_guard_soft_pacing_and_hard_stop`: Dùng mock `gpu_probe` + mock `sleep_fn` + mock `clock_fn` xác nhận: (a) không poll trước `temp_poll_sec`, (b) `temp >= soft` gọi `soft_cooldown_sec`, (c) `temp >= hard` lặp `max_hard_thermal_hits` lần trả `stop_thermal` + `should_checkpoint=True`, (d) `NaN` loss trả `abort_nan`.
4. `test_phase_timer_excludes_warmup_and_computes_percentiles`: Xác nhận warm-up steps bị loại bỏ, `p50/p95/p99` và `share_pct` hợp lệ trên CPU.
5. `test_telemetry_sampler_and_receipt_comparator`: Dùng mock probes xác nhận tính đúng `energy_joules_per_step`, `speedup_x`, và `verdict` (`PASS` vs `FAIL_PARITY` khi `|Δloss| > 1e-3`).
6. `test_windows_pinned_prefetcher_order_early_break_and_exception`: Xác nhận bảo toàn thứ tự batch 100% deterministic, không leak thread khi `break` giữa chừng, và truyền đúng ngoại lệ nếu iterator nguồn báo lỗi.
7. `test_branchless_shared_norm_ce_parity_spec`: Kiểm tra đặc tả toán học của P0-1 (`reduction="none"` masked CE khớp `< 1e-6` với bản hiện tại cả khi `eff_rows` có 1 phần tử, đủ phần tử, và toàn `False`).

---

## 6. Lộ trình Thực thi An toàn Theo Trình tự

1. **Ngay bây giờ (trong lúc `task-604` chạy nốt `ep 08–10`):**
   - `@tvr-builder` tạo mới và chạy TDD (`pytest -q tests/test_runtime_hardware_profiles.py`) trên CPU cho 3 module standalone: `hardware_profiles.py`, `telemetry_profiler.py`, `prefetcher.py`. **Tuyệt đối không chạm bất kỳ file nào `task-604` đang dùng.**
2. **Ngay sau khi `task-604` kết thúc & khóa kết quả `VCMR v4` trên `tvr_dev`:**
   - `@tvr-trainer` + `@tvr-builder` chạy **Baseline Micro-Benchmark** (`20` warm-up + `150` steps × `3` trials trên `train_tvr_vcmr_v4.py` bản hiện tại) và lưu receipt `work/benchmarks/hardware_perf/baseline_vcmr_v4.json`.
   - Áp dụng lần lượt từng nhóm tối ưu **P0 → P1 → P2** (và kiểm chứng **P3 BF16** riêng biệt), sau mỗi bước đo lại micro-benchmark cùng seed & kiểm tra **Numerical Parity Gate (`§3.2`)**.
   - Áp dụng **P1-3** (chunked similarity matrix) và **P2-2** (resident `PE-Core-L` + non-blocking shard save) trước khi chạy pha `val_2` cuối cho Track 1.
   - Chốt bảng **Before vs After** đầy đủ (throughput, GPU util, CPU%, VRAM peak, RAM peak, GPU temp/power, J/step, parity delta) cho cả `ECO`, `BALANCED` và `PERFORMANCE`.
