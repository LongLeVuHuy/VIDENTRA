# Báo Cáo Chẩn Đoán & Nâng Cấp Full-Chain Hit@1 (`Tune 200q`, RTX 3060 6GB)

Báo cáo tổng hợp kết quả thực thi [implementation_roadmap.md](plans/implementation_roadmap.md) và [full_chain_hit1_improvement_plan.md](plans/full_chain_hit1_improvement_plan.md) theo quy trình Zero Leakage `40/40/20` (chỉ huấn luyện trên `train_clean`, chẩn đoán và chọn cấu hình trên `Tune`, không chạm `Test` và `fresh_test`).

## 1. Chẩn đoán Baseline `Grounder v4` & Trần Oracle (`scripts/diagnose_v4_full_chain.py`)

- **Tái lập baseline `Grounder v4-3bb ChainRank (M=128)`** (`work/experiments/grounder_v4_diag_20261128/diag_v4_report.json`, `trace_off_on_parity_ok = true`):
  - `160/200` đúng video Top-1 (`40` sai video), **`Full-Chain Hit@1 = 44/200 (22.00%)`** (`FC@5 = 55/200`, `Given-Video = 56/200`, `K=3: 34/86 = 39.53%`, `K>=4: 9/113 = 7.96%`).
  - **`116` ca đúng video nhưng trượt chuỗi:**
    - `A` (thiếu trace/số span): `1` (`K=3: 1`)
    - `B2` (trên lưới `M=128` không tồn tại span đạt `tIoU>=0.5` cho ít nhất 1 clause): `5` (`K>=4: 5`)
    - `C1` (tồn tại từng clause nhưng thiếu chuỗi hợp lệ về mặt hình học): `0`
    - `C2` (bị chặn bởi ràng buộc solver DP `max_ov_ratio` / `k_scale_overlap`): **`20`** (`K=3: 2`, `K>=4: 18`)
    - `B1` (chuỗi đạt tồn tại nhưng emission DP chọn đường khác, ngoài NMS Top-5): **`75`** (`K=3: 23`, `K>=4: 52`)
    - `D` (chuỗi đạt có trong NMS Top-5 nhưng thua điểm DP): **`15`** (`K=3: 7`, `K>=4: 8`)
  - **Full-Grid Oracle Ceiling:** **`134/200 (67.00%)`** (`90` ca có thể cứu trên lưới hiện có: `K=3: 30`, `K>=4: 60`).
  - **Lỗi phụ áp đảo:** **`100/116` (`86.2%`) chuỗi trượt mắc cờ `too_long`** (`median dur_ratio = 2.0974x`, `median tIoU = 0.24` trên `355` span trượt); `short_event = 79/116`, `wrong_occurrence = 14/116`. Độ phủ hạng đơn clause ở clause tệ nhất rất thấp (Raw Top-1/5/20 = `4/8/10`, NMS Top-1/5/20 = `4/16/38`).

## 2. Huấn luyện `Grounder v5` & Kết quả Ablation + Sweep (`Tune 200q`)

- **`Grounder v5` (`scripts/train_grounder_v5.py`):** Cài đặt đủ nâng cấp `32d` đặc trưng liên mệnh đề & đa tỷ lệ (`NUM_FRAME_FEATURES_V5 = 32`), `ListNet KL (w=0.15)`, `Asymmetric Over-Length Penalty (w=0.50)`, `Chain-Weighted LGBM (sqrt(k_ev/3))`, `Multi-Res {32, 48, 64}` (`p=0.35`), và chọn epoch theo serving-aligned validation (`val_chain_hit_at_1` đạt `0.3600` cho `v5-3bb` và `0.3700` cho `v5-1bb`, peak VRAM `5360.0 MiB`).
- **Kết quả Ablation (`work/experiments/grounder_v5_ablations_20261128/ablation_v5_report.json` & `focused_sweep_report.json`):**
  - `Grounder v5-3bb Direct High-Res` giảm mạnh độ phình span (`failed_dur_ratio_median: 2.0944x -> 1.4420x`), và trên `3-bb Tune Hook (M=48)` tăng `Per-Event tIoU>=0.5` lên **`45.34%`** (`+4.83 pp`), nhưng thua `Grounder v4` & `Grounder v3` ở chỉ số chuỗi chặt `Full-Chain Hit@1` (`35–40/200`, `rescued` ở `B1`/`D` nhỏ hơn số ca `lost`), nên **không promote `v5` và giữ nguyên `Grounder v3` cho 3-backbone**.
  - `PTS-Space DP` (`w_gap=0.35/0.20`), `Frame Heads`, và `Exact LGBM` cô lập trên `v4` đều làm giảm `-2` đến `-7` câu so với `44/200`.
  - **`PTS-Uniform Sampling (M=128)`** trên `v4` tăng **`44/200 -> 46/200 (23.00%)`**, `Given-Video = 29.50%`, `K=3 = 41.86%`, `K>=4 = 7.96%`, `rescued = 2, lost = 0`, giảm latency `554.3 ms -> 480.9 ms`.
  - **Cấu hình thắng cuộc — `Grounder v4-3bb ChainRank + PTS-Uniform Sampling (M=128) + Strong P05` (`w_net_iou=0.25, w_net_logp=0.30, w_lgb_iou=0.35, w_lgb_logp=0.30`):** Cải thiện **cả tổng thể lẫn `K>=4`**: **`46/200 (23.00%)`**, **`K=3 = 40.70%`**, **`K>=4 = 8.85%` (`10/113`)**, `Given-Video = 28.50%`, `rescued = 5 (D=4, B1=1), lost = 3`, latency `477.3 ms`, VRAM `680.0 MiB`.

## 3. Kiểm chứng End-to-End & Solo Stage-2 `Qwen2.5-VL-3B NF4` (`200q`)

| Phương pháp | Video Hit@1 | MRR@20 | Full-Chain Hit@1 (`tIoU>=0.5`) | `K=3` | `K>=4` | Per-Event `tIoU>=0.5` | Latency Median | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified + Rules + Grounder v4 (`v4` trước nâng cấp) | 79.50% | 0.8701 | 22.00% (`44/200`) | 39.53% | 7.96% | 40.28% | 2502.8 ms | 898.0 MiB |
| **Unified + Rules + Grounder v4 + PTS-Uniform M=128 + Strong P05 (Mặc định mới)** | **81.50%** | **0.8798** | **23.50%** (`47/200`) | **41.86%** | **8.85%** | **41.89%** | **2153.7 ms** | **898.0 MiB** |
| **Sau Solo Stage-2 `Qwen2.5-VL-3B NF4` Top-5 Rerank (`N=200`, `pre_vlm_parity_ok=true`)** | **90.00%** | **0.9397** | **26.00%** (`52/200`) | **47.67%** | **9.73%** | **48.68%** | 2450.7 ms *(VLM)* | **3730.0 MiB** |

- Đã promote `grounder_pts_uniform_sampling=True` và `_GROUNDER_LOCAL_1BB_DEFAULT_CFG` (`Strong P05`) cho chế độ local 1-backbone trong [`UnifiedMultimodalSearchPipeline`](../src/videntra/retrieval/unified_pipeline.py) (bảo toàn nguyên vẹn cấu hình 3-backbone `Grounder v3` + `_GROUNDER_V2_LOCKED_CFG`).
- Bảo tồn toàn bộ `grounder_v2`, `grounder_v3`, `grounder_v4_*`, `grounder_v5_*` và bản benchmark `benchmark/local_unified_benchmark_results_v4_20261128.{json,md}`. Không chạm `Test` hay `fresh_test`.

## 4. `CrossModalVPGTransformer` (`vpg_axial_v1/rl`) + GIRL-RL + Multi-Signal DMR-JRG (`02/12/2026`)

- **Kiến trúc & Nghiên cứu ([`vpg_sota_full_chain_methods.md`](research/vpg_sota_full_chain_methods.md), [`vpg_transformer.py`](../src/videntra/localization/vpg_transformer.py)):** Khắc phục nút cổ chai scalar-curve & discrete 2D grid hedging của `CrossEventSpanNet`/`DP` bằng Axial `K × M` attention có decoupled multi-backbone adapters (`FDAP`), paragraph discourse FiLM (`HSCNet`), Dual-Pathway continuous boundary distribution regression, PAVA monotonic start projection, Soft-Min Chain loss và post-training GRPO RL (`GIRL-DETR`) tối ưu trực tiếp Full-Chain `tIoU >= 0.5` + `min_k tIoU_k`, kết hợp `video_match_logit` (`DMR-JRG`) tái xếp hạng Top-K video.
- **Kết quả `Tune 400q` vs `Valid-Confirm 400q` (3-backbone `48f`, `Zero Leakage`, `Test` & `fresh_test` giữ nguyên niêm phong):**

| Phân vùng | Phương pháp | Video Hit@1 | Full-Chain Hit@1 (`tIoU>=0.5`) | Hit@5 | Given-Video Hit@1 | `K=3` | `K>=4` | Per-Event `tIoU>=0.5` | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Tune` (`400q`) | Grounder v3 (BiGRU + LGBM + K-Scaled DP) | — | 28.50% (`114/400`) | 32.75% | 32.75% | 46.52% | **11.96%** | 52.43% | — |
| `Tune` (`400q`) | **`CrossModalVPGTransformer` + GIRL-RL + Multi-Signal DMR-JRG** | **90.50%** | **30.75%** (`123/400`) | **33.50%** | **33.75%** | **51.34%** | **11.96%** | **55.23%** | **80.9 MiB** |
| `Valid-Confirm` (`400q`) | Grounder v3 (BiGRU + LGBM + K-Scaled DP) | — | 24.75% (`99/400`) | 27.00% | 27.00% | 35.50% | **12.89%** | 49.06% | — |
| `Valid-Confirm` (`400q`) | **`CrossModalVPGTransformer` + GIRL-RL + Multi-Signal DMR-JRG** | **92.25%** | **26.25%** (`105/400`) | **29.25%** | **29.25%** | **41.50%** | 9.79% | **52.00%** | **80.9 MiB** |

- **Xác nhận paired bootstrap 95% CI trên `Valid-Confirm 400q`:** `+1.50 pp` (`rescued=36 / lost=30`, `net=+6`, `95% CI = [-2.25%, +5.50%]`), median latency `499.14 ms`.
- **Benchmark Local Unified Pipeline RTX 3060 6GB (`benchmark/vpg_transformer_benchmark_results.{json,md}`, `200q` Tune, `w_vpg=0.15`):**
  - Stage-1: `Video Hit@1 = 89.50%` (tăng `+8.00 pp` vs `81.50%`), `Video Hit@5 = 99.00%`, `MRR@20 = 0.9360`, `Full-Chain Hit@1 = 25.00% (50/200)`, `K=3 = 47.67%`, `K>=4 = 7.96%`, `Per-Event tIoU>=0.5 = 50.29%` (`+8.40 pp` vs `41.89%`), median `1490.26 ms`, peak VRAM `874.0 MiB`.
  - Stage-2 Solo `Qwen2.5-VL-3B NF4`: `Video Hit@1 = 93.00%` (`MRR@20 = 0.9575`), `Full-Chain Hit@1 = 26.00% (52/200)`, `K=3 = 50.00%`, `K>=4 = 7.96%`, `Per-Event = 52.13%` (`K=3: 69.77%`, `K>=4: 44.83%`), VLM median `2478.7 ms` (E2E `3987.95 ms`), peak VRAM `3770.0 MiB`.
- **Nút thắt để vượt mốc >50% toàn tập:** Với `K=3`, mô hình đã đạt **`51.34%`** trên `Tune 400q` (`69.34%` Per-Event) và **`50.00%`** kèm Solo VLM trên local `200q`. Tuy nhiên, `K>=4` mới đạt `11.96%` (`Tune`) / `9.79%` (`Valid-Confirm`) do `train_clean` chỉ có `2.400` video huấn luyện (mẫu `K>=4` hạn chế, dẫn tới overfit nặng khi train lâu: `train_sample_chain = 79.5%` vs `val = 43.7%`).

## 5. `CrossModalVPGTransformer` Quy Mô `9.207` Video + `PR-DETR` Relation Prior + `CCL` Consistency (`vpg_sota_v3`, `02/12/2026`)

- **Dữ liệu & Cải tiến SOTA (`train_clean + train_clean_ext` = `9.207` video sạch):** Mở rộng thêm `6.807` video ActivityNet sạch (ưu tiên `2.599` chuỗi `K>=4`), tích hợp 6D pairwise location-relation prior (`PR-DETR`, bias trực tiếp lên axial clause self-attention), EMA Mean Teacher + Sentence-Removal Context Consistency (`CCL`, bước mỗi 4 step trên chuỗi `K>=4`), `ABRR` boundary sharpness metric, và tối ưu I/O + dynamic batching (`bk_cap=192`, `neg_every=6`, vectorized `torch._foreach_lerp_`) giúp huấn luyện 3 seeds trên RTX 3060 6GB ở tốc độ `~38s/epoch`, peak VRAM `1,858.4 MiB`.
- **Kết quả `Tune 400q` & Kiểm chứng Một lần `Valid-Confirm 400q` (3-backbone `48f`, `Zero Leakage`, `Test` & `fresh_test` niêm phong):**

| Phân vùng | Phương pháp | Video Hit@1 | Full-Chain Hit@1 (`tIoU>=0.5`) | Hit@5 | Given-Video Hit@1 | `K=3` | `K>=4` | Per-Event `tIoU>=0.5` | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Tune` (`400q`) | `CrossModalVPGTransformer` + GIRL-RL (`2.4K` videos) | **90.50%** | 30.75% (`123/400`) | 33.50% | 33.75% | **51.34%** | 11.96% | 55.23% | 80.9 MiB |
| `Tune` (`400q`) | **`CrossModalVPGTransformer` (`9.2K` videos + `PR-DETR` Relation Prior + `CCL`)** | 90.25% | **33.25%** (`133/400`) | **36.50%** | **36.75%** | **51.34%** | **16.75%** | **59.25%** | 92.0 MiB |
| `Valid-Confirm` (`400q`) | `CrossModalVPGTransformer` + GIRL-RL (`2.4K` videos) | 92.25% | 26.25% (`105/400`) | 29.25% | 29.25% | 41.50% | 9.79% | 52.00% | 80.9 MiB |
| `Valid-Confirm` (`400q`) | **`CrossModalVPGTransformer` (`9.2K` videos + `PR-DETR` Relation Prior + `CCL`)** | **92.50%** | **30.75%** (`123/400`) | **34.00%** | **34.00%** | **45.00%** | **15.46%** | **57.34%** | 83.9 MiB |

- **Xác nhận paired source-group bootstrap 95% CI trên `Valid-Confirm 400q`:**
  - Vượt `Grounder v3` (`24.75% = 99/400`): **`+6.00 pp`** (`95% CI = [+2.50%, +10.00%]`, `rescued=41 / lost=17`, `net=+24`, `significant_gt_zero=true`).
  - Vượt `CrossModalVPGTransformer` + GIRL-RL `2.4K` (`26.25% = 105/400`): **`+4.50 pp`** (`95% CI = [+1.25%, +7.75%]`, `rescued=33 / lost=15`, `net=+18`, `significant_gt_zero=true`).
- **Benchmark Local Unified Pipeline RTX 3060 6GB (`benchmark/vpg_sota_v3_benchmark_results.{json,md}`, `200q` Tune, `w_vpg=0.15`):**
  - Stage-1: `Video Hit@1 = 89.50%`, `Hit@5 = 99.00%`, `MRR@20 = 0.9363`, **`Full-Chain Hit@1 = 27.00% (54/200)`**, `K=3 = 46.51%`, **`K>=4 = 12.39%`**, **`Per-Event tIoU>=0.5 = 56.39%`**, median `2046.5 ms`, peak VRAM `876.0 MiB`.
  - Stage-2 Solo `Qwen2.5-VL-3B NF4`: `Video Hit@1 = 93.00%` (`MRR@20 = 0.9567`), **`Full-Chain Hit@1 = 28.00% (56/200)`**, `K=3 = 46.51%`, **`K>=4 = 14.16%`** (`16/113`, gần gấp đôi mốc `7.96%`), **`Per-Event = 58.34%`** (`K=3: 68.99%`, `K>=4: 54.02%`), VLM median `2579.3 ms` (E2E `4657.1 ms`), peak VRAM `3,772.0 MiB`.

## 6. Tối ưu Latency (`< 5s`), Lean 3-Stage VPG Cascade (`48f/128f`), Weakest-Event VLM & Web Workstation

- **Tối ưu GPU Batching & Hoisted `.npz` (`benchmark/vpg_sota_v3_latency_optimized_results.json`):** Gộp inference GPU theo batch trong `JointVPGTransformerGrounder.localize_batch_with_signals()`, loại bỏ vòng lặp đọc lặp `.npz`, bỏ DP đuôi thừa khi `vpg_batch_active` và căn chỉnh `margin_gate=0.20` (chỉ gọi VLM ở `34%` ca khó). Trên `Tune 200q` (RTX 3060 6GB, live uncached VLM `bs=1`):
  - **Stage-1 median `247.7 ms` (`p95 = 393.4 ms`, tăng tốc `8.26×`)**, **E2E median `281.9 ms` (`16.52×`)**, mean `1,108.8 ms`, **`p95 = 2,795.4 ms`**, **`p99 = 3,179.8 ms`**, `Video Hit@1 = 93.50%`, `Full-Chain Hit@1 = 28.00% (56/200)`, `Per-Event = 58.69%`, peak VRAM `3,984.0 MiB`.
- **Lean 3-Stage VPG Cascade + Adaptive `48f`/`128f` (`benchmark/vpg_sota_v3_lean_cascade_results.json`):**
  - Rút gọn pipeline truy xuất đa sự kiện thành 3 tầng không làm mờ tín hiệu: *(1)* `_shortlist_3bb_candidates()` cosine 3-backbone chuẩn hóa `< 2ms` (+ SigLIP2 safety net); *(2)* `JointVPGTransformerGrounder` theo mật độ thích ứng dựa trên đối chứng `Tune 400q` (`48f` thắng ở `K<=3`: `51.34%` vs `49.20%`; `dense128` thắng ở `K>=4`: `17.22%` vs `16.75%` và rơi về `48f` từng video nếu shard `dense128` không phủ); *(3)* Weakest-Event VLM Storyboard (`focus_weights` dồn tile vào span điểm tin cậy thấp nhất).
  - Kết quả `Tune 200q` (RTX 3060 6GB, live uncached VLM `margin_gate=0.32`): Stage-1+2 đạt **`Video Recall@20 = 99.50%`**, **`Full-Chain Hit@1 = 28.50% (57/200)`** (`K>=4 = 15.04%`), median `310.0 ms` (`p95 = 567.3 ms`); E2E sau VLM đạt **`Video Hit@1 = 91.50%`**, **`Per-Event = 57.65%`**, `Full-Chain Hit@1 = 27.50%`, E2E median **`381.0 ms`**, **`p95 = 2,909.4 ms`**, **`p99 = 3,138.4 ms`**, peak VRAM `4,052.0 MiB`.
- **Nâng cấp REST API, Export `aic_trake` & Web Inspector Workstation (`src/videntra/api/`, `src/videntra/cli.py`):** Bổ sung telemetry `/health`, `lean_vpg` & `video_durations` trên `/v1/search`, format `aic_trake` (thoát ký tự công thức CSV) trên `/v1/exports`, tự động nhận diện Champion `vpg_sota_v3` + startup warmup trên `videntra serve`, và giao diện VBS/HCMC Dark OLED Slate (`#0F172A`, `IBM Plex Sans`/`JetBrains Mono`, thanh chuỗi sự kiện `E1..EK` đa màu trên card/modal, `Shortlist Pinning`, `Grid Density 2/3/4/5`, thanh phân rã latency thực tế, phím tắt `/`, `1–9`, `[`/`]`, `P`).

## 7. `vpg_sota_v4` (Motion Tokens + Multi-Res `48f<->128f`), Coarse-to-Fine, VLM Boundary Refinement & Online Open-Vocab (`02/12/2026`)

- **Kiến trúc mới (`src/videntra/localization/vpg_transformer.py`, `src/videntra/ranking/vlm_reranker.py`, `src/videntra/encoders/multibackbone_text.py`):**
  1. Bổ sung **Temporal Motion / Frame-Difference Tokens** (`d_fwd`, `d_bwd`, `d_2`, `accel`, zero-init residual projection) cùng `resample_temporal_features()` và `multi_res_128` (`p=0.35`, `M in {64, 96, 128}`) trong huấn luyện `vpg_sota_v4` (`9,207` video sạch, `3` seeds `42/102/202` + RL `5` epochs, peak VRAM `2,171.9 MiB`).
  2. Triển khai **Coarse-to-Fine 2-Pass (`48f -> dense128 Top-K`)** trên `JointVPGTransformerGrounder`, giữ tốc độ nhanh ở Pass-1 `48f` và tinh lọc Top-5 ứng viên trên `dense128`.
  3. Triển khai **Weakest-Event VLM Boundary Refinement** (`parse_vlm_frame_pair()`, `_generate_short_text()`, `refine_event_chain_boundaries()` kèm PAVA monotonic projection) tinh chỉnh trực tiếp `[start_sec, end_sec]` của sự kiện kém tự tin nhất dựa trên storyboard phóng to có gắn mốc frame `#1..#N`.
  4. Triển khai **`OnlineMultiBackboneTextEncoder`** dùng `google/siglip2-so400m-patch14-384` (`1152-d` FP16 CUDA, `mean_cos = 0.999999` vs cache offline) kèm subset-backbone gating mask (`-1e4` cho backbone khuyết) trong `CrossModalVPGTransformer.forward`, giúp Lean 3-Stage VPG Cascade phục vụ mượt mọi câu truy vấn *open-vocabulary* chưa có trong `text_vocab.json`.
- **Đối chứng `Tune 400q` & `Valid-Confirm 400q` (`Zero Leakage`, `Test` & `fresh_test` giữ nguyên niêm phong):**
  - Trên `Tune 400q`, `vpg_sota_v4` đạt **`33.00%`** (`direct` & `rl`), nâng **`K>=4`** từ `16.75% -> 18.18%` (`rl`), **`Video Hit@1 = 91.50%`** (`91.75%` với Ensemble `v3+v4` + C2F `top_k=5`) và **`Per-Event tIoU>=0.5 = 59.67%`** (với C2F `top_k=5` / `dense128`). Trên `Valid-Confirm 400q`, `vpg_sota_v4/rl` đạt **`30.50%`** (`Video Hit@1 = 92.25%`), trong khi `vpg_sota_v3` vẫn giữ mức cao nhất tổng thể (`33.25%` Tune / `30.75%` Valid-Confirm) nên tiếp tục là Champion mặc định cho `cli.py`, còn `vpg_sota_v4/rl` phục vụ mạnh các chuỗi `K>=4` và chế độ Coarse-to-Fine.
- **Benchmark End-to-End Local RTX 3060 6GB (`benchmark/vpg_sota_v4_upgrade_results.{json,md}`, `Tune 200q`, live uncached VLM `margin_gate=0.32`, `--coarse-to-fine-top-k 5 --vlm-refine-weakest`):**
  - **Stage-1+2 (Trước VLM):** `Video Hit@1 = 88.50%`, `Recall@20 = 99.50%`, **`Full-Chain Hit@1 = 29.50% (59/200)`**, `K=3 = 47.67%`, **`K>=4 = 15.93%`**, `Given-Video = 33.00%`, median **`323.19 ms`** (`p95 = 347.07 ms`, `p99 = 371.27 ms`).
  - **Sau VLM + Weakest-Event Boundary Refinement (End-to-End):** **`Video Hit@1 = 94.00% (188/200)`**, **`MRR@20 = 0.9632`**, **`nDCG@10 = 0.9712`**, **`Full-Chain Hit@1 = 30.50% (61/200)`** (`+3.00 pp` so với Lean Cascade trước nâng cấp), **`K=3 = 50.00%` (`Per-Event = 70.16%`)**, **`K>=4 = 15.93%`**, **`Per-Event = 58.34%`** (`+3.10 pp`), E2E median **`336.43 ms`**, mean **`1,338.97 ms`**, **`p95 = 2,866.04 ms`**, **`p99 = 3,885.86 ms`** (`< 5s`), peak VRAM **`3,053.7 MiB` alloc**.

---

## Phụ Lục Cập Nhật 05/12/2026 — Chốt Production VLM-Free (`vpg_sota_v4/rl` + `LightGBM LambdaRank`) & Đánh Giá Full Ground Truth (`1,199q / 4,877 events`)

- **Chốt kiến trúc phục vụ mặc định (`videntra serve --backend unified`):** Tắt VLM trực tuyến mặc định (`enable_vlm=False`), ưu tiên **`vpg_sota_v4/rl`** (`span2d=off`) + **`LightGBM LambdaRank`** (31 đặc trưng, huấn luyện Zero Leakage trên `train_clean`) + **`Opus-MT VI→EN` (`Apache-2.0`)**, phát H.264 clip-only (`/v1/media/{video_id}/clip`), chọn keyframe đỉnh và xuất CSV đúng 2 cột `video_id,frame_index` (khử trùng 100 dòng, giữ nguyên ID bắt đầu bằng `-`) trên Web UI nền trắng tối giản.
- **Đo E2E mới nhất trên RTX 3060 6GB (`benchmark/e2e_latency_accuracy_tiou_20261205.md`):** `Tune 200q` đạt **`92.50%` Video Hit@1**, **`99.00%` Hit@5**, **`0.9553` MRR@20**, **`52.66%` E2E mIoU**, **`29.00%` Full-Chain Hit@1** (`56.73%` Per-Event `tIoU ≥ 0.5`), độ trễ trung vị **`385.99 ms`** (`p99 = 452.90 ms`), peak VRAM **`851.02 MiB`**.
- **Đánh giá toàn bộ Ground Truth (`benchmark/full_groundtruth_and_sota_comparison_20261205.md`, `SHA-256` trước/sau khớp 100%):**
  - `Valid-Confirm 400q` (độc lập): **`91.75%` R@1**, `99.50%` R@5, `55.37%` GV mIoU, `60.16%` GV R1@0.5.
  - `Test 399q` (niêm phong): **`92.23%` R@1**, **`59.24%` GV mIoU**, **`65.45%` GV R1@0.5**, **`43.57%` GV R1@0.7**, `35.59%` E2E FC@1.
  - `Full 1,199q` gộp cả 3 tập (`4,877` events): **`84.65%` R@1** (`MedR = 1.0`, `220.1 ms`) trên `1,000` GT videos và **`79.65%` R@1** (`96.16%` R@5, `63.38%` GV R1@0.5, `57.62%` mIoU, `374.18 ms`) trên `2,674` videos.

### Phụ Lục Khắc Phục 9 Vấn Đề P0–P2 & Kiểm Chứng Toàn Hệ Thống (`05/12/2026 — Đợt 2`)

- **9 hạng mục P0–P2 đã hoàn tất & kiểm chứng (`780 passed, 4 warnings in 93.59s`, `videntra doctor --strict` OK):**
  1. **#1 (P0):** Vá `AxisError` khi preload tại `src/videntra/cli.py` (`(0,)` → `[0]`) và chuẩn hóa 2D tại `_shortlist_3bb_candidates`.
  2. **#2 (P0):** Khử trùng tuyệt đối `video_id` ở chế độ `diverse_video` và bật Lean VPG Cascade cho cả truy vấn 1 sự kiện (`K >= 1`) kèm `expand_boundary_contrast`.
  3. **#3 (P0):** Hợp nhất `fts_ocr`/`fts_asr`/`E5` vào `_run_lean_vpg_cascade` (`IDF >= 1.50`, bonus `<= 0.24` có cổng Visual Consensus).
  4. **#4 (P0):** Huấn luyện & bật mặc định `lgbm_lambdarank_1bb.txt` cho truy vấn open-vocab `1-BB` (`Tune 200q` `VH@1 = 90.50%`), kèm `CrossSpaceTextProjector` (`val_cos = 0.9050/0.8930`, opt-in `enable_projector=False` vì `VH@1 = 88.50%`).
  5. **#5 (P1):** Pinned `hao0256/vit5-vietnamese-diacritics` (`MIT`, CPU `0 MiB` VRAM) khôi phục dấu tiếng Việt + `_collapse_consecutive_word_repeats` cho `Opus-MT`.
  6. **#6 (P1):** Bổ sung Content-Token Coverage Guard (`>= 0.82`), luật `"A after B1 and B2"` và sửa regex `_FAST_BYPASS_MODAL_RE` để không nuốt `"inside"`.
  7. **#7 (P1):** Thêm `compute_temporal_w1_reward` (`vpg_sota_v4_w1` đạt `90.50% VH@1`, `55.81% Ev>=0.5`, `28.00% FC@1`) và `calibrate_overlength_spans_with_peak_support` (opt-in); giữ `vpg_sota_v4/rl` mặc định (`28.50% FC@1`, `373.4 ms`).
  8. **#8 (P2):** Bổ sung `normalize_ocr_text_for_index` (`5,655` dòng `fts_ocr`), tái tạo `220/220` `OfflineVideoNarrations` lưới `2×2` kèm cổng `faithfulness >= 0.14` (`44/220` gated), và vá lỗi ASR lệch script qua `FasterWhisperTranscriber` (`scripts/backfill_local_asr.py`, sửa `-q9qwqV7onA` từ `59` Devanagari sang `125` English segs).
  9. **#9 (P2):** Tách `models/siglip2_so400m_text_only` (`4,366.5 -> 2,732.8 MB`, `0` warning, `cos=1.000000`, cold load+encode `11,810.4ms -> 4,055.8ms`) và thêm Stage-1 2-level centroid pre-filter (`prefilter_min_videos=5000`, `Top-600`).
- **Kết quả E2E trên 18 truy vấn mới (RTX 3060 6GB, cấu hình phục vụ mặc định):** **`Hit@1 = 15/18 (83.3%)`**, **`Hit@5 = 17/18 (94.4%)`**, **`Hit@10/20 = 18/18 (100.0%)`**, **`MRR@20 = 0.8812`**, `Unique Top-5 = 18/18`, `Event tIoU (n=39) = 0.372`, median **`1,678.3 ms`** (`p95 = 4,246.8 ms`), peak VRAM `3,323.8 MiB` alloc.
- **Kiểm chứng không hồi quy `Tune 200q` (`vpg_sota_v4/rl`, `--rules-only-eval`):** `VH@1 = 89.50%`, `VH@5 = 99.00%`, `Recall@20 = 99.50%`, `MRR@20 = 0.9353`, `FC@1 = 28.50%`, `GV Hit@1 = 32.00%`, `Per-Event tIoU>=0.5 = 55.01%`, median **`373.4 ms`**.
