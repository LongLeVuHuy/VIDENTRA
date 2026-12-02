# Báo Cáo & Kết Quả Benchmark (`benchmark/`)

Thư mục này lưu giữ các kết quả đo kiểm chính thức của hệ thống **VIDENTRA** (tuyệt đối tách biệt khỏi nhãn thô; chỉ ghi tổng hợp và receipt tái lập).

## Các Báo Cáo Hiện Hành

| Tệp | Trạng thái | Phạm vi đánh giá |
| :--- | :--- | :--- |
| [`activitynet_videocomp_benchmark_results.md`](activitynet_videocomp_benchmark_results.md) & [`.json`](activitynet_videocomp_benchmark_results.json) | `[Chính thức · Sealed Test]` | Kết quả Multi-Backbone (`PE-bigG` + `PE-L` + `SigLIP2-SO400M`) trên **ActivityNet Captions** (`200` queries) và **VideoComp** (`628` cặp) thuộc phân vùng niêm phong `Test` |
| [`local_unified_benchmark_results.md`](local_unified_benchmark_results.md) & [`.json`](local_unified_benchmark_results.json) | `[Hiện hành · Local RTX 3060 6GB]` | Kết quả chạy Unified Pipeline local (`Rules` & `Qwen2.5-1.5B` + `Grounder v4-3bb ChainRank` + lưới `128`) trên `Tune` (`200` ActivityNet + `20` YouCook2) |
| [`vpg_transformer_benchmark_results.md`](vpg_transformer_benchmark_results.md) & [`.json`](vpg_transformer_benchmark_results.json) | `[Lịch sử · Local RTX 3060 6GB]` | Đối chứng `CrossModalVPGTransformer` (`2.4K` videos + GIRL-RL + Solo `Qwen2.5-VL-3B NF4`) trên `Tune` (`200` ActivityNet) |
| [`vpg_sota_v3_benchmark_results.md`](vpg_sota_v3_benchmark_results.md) & [`.json`](vpg_sota_v3_benchmark_results.json) | `[Lịch sử Baseline VPG 9.2K · RTX 3060 6GB]` | Kết quả `CrossModalVPGTransformer` (`9.2K` videos + PR-DETR Prior + CCL + Solo `Qwen2.5-VL-3B NF4`) trước khi tối ưu batch GPU/margin gate |
| [`vpg_sota_v3_latency_optimized_results.md`](vpg_sota_v3_latency_optimized_results.md) & [`.json`](vpg_sota_v3_latency_optimized_results.json) | `[Champion Latency `< 5s` · RTX 3060 6GB]` | Kết quả `CrossModalVPGTransformer` (`9.2K`) + GPU Batched VPG + Hoisted `.npz` + `margin_gate=0.20` (`Video Hit@1 = 93.50%`, `FC@1 = 28.00%`, `E2E median = 281.9 ms`, `p95 = 2,795.4 ms`, `p99 = 3,179.8 ms`) |
| [`vpg_sota_v3_lean_cascade_results.md`](vpg_sota_v3_lean_cascade_results.md) & [`.json`](vpg_sota_v3_lean_cascade_results.json) | `[Kiến trúc Lean VPG + Adaptive 48f/128f · RTX 3060 6GB]` | Kết quả **Lean 3-Stage VPG Cascade** (3-BB Shortlist + Adaptive `48f`/`128f` + Weakest-Event VLM `margin_gate=0.32`: `Stage-1 FC@1 = 28.50%` / `Recall@20 = 99.50%` ở `310.0 ms`, `E2E Hit@1 = 91.50%`, `E2E median = 381.0 ms`, `p99 = 3,138.4 ms`) |
| [`vpg_sota_v4_upgrade_results.md`](vpg_sota_v4_upgrade_results.md) & [`.json`](vpg_sota_v4_upgrade_results.json) | `[Hiện hành · Record E2E RTX 3060 6GB]` | Kết quả **Lean 3-Stage VPG Cascade + `vpg_sota_v4` RL (`+Motion Tokens +MultiRes`) + Coarse-to-Fine `48f->128f` (`top_k=5`) + Weakest-Event VLM Boundary Refinement** (`margin_gate=0.32`, live uncached): Stage-1+2 `FC@1 = 29.50%` (`K>=4 = 15.93%`) ở `323.2 ms`; **E2E `Video Hit@1 = 94.00%`, `MRR@20 = 0.9632`, `Full-Chain Hit@1 = 30.50%`, `K=3 = 50.00%`, E2E median `336.4 ms`, mean `1,339.0 ms`, `p95 = 2,866.0 ms`, `p99 = 3,885.9 ms` (`< 5s`), peak VRAM `3,053.7 MiB` alloc** |
| [Kiểm chứng v3 và v4](vpg_upgrade_audit_20261202.json) | Đối chứng ghép cặp trên RTX 3060 | Tune E2E, 200 truy vấn. Full-chain tăng từ 55 lên 61 ca, khoảng tin cậy 95% cho chênh lệch [−0,5, +6,5] điểm phần trăm. |
| [`vpg_overlength_debias_ablation_20261202.md`](vpg_overlength_debias_ablation_20261202.md) & [`.json`](vpg_overlength_debias_ablation_20261202.json) | `[Chẩn đoán & Ablation Zero-Leakage · RTX 3060 6GB]` | Chẩn đoán 127 ca đúng video/trượt chuỗi (`49` 1-miss / `78` multi-miss / `0` order-only; `too_long = 85.7%` ở `2.71×`), audit VLM refine (`186` skipped, `4` applied, `0` rescued), ablation tắt VLM refine (**E1**: giữ `61/200 = 30.50%`, `PE = 58.46%`, giảm **`p99` `-1,390.4 ms`** còn **`2,788.3 ms`**) & các ablation khử over-length âm trên `Tune` (giữ `vpg_sota_v3` Champion `48f`). |

## Lưu Trữ Lịch Sử (`archive/`)

Chứa các mốc benchmark trước đó được bảo toàn nguyên vẹn để đối chiếu hồi quy (không xóa hay ghi đè):

- [`archive/local_unified_benchmark_results_v3_20261128.md`](archive/local_unified_benchmark_results_v3_20261128.md) & [`.json`](archive/local_unified_benchmark_results_v3_20261128.json) — Mốc đối chứng trước khi nâng cấp lên `Grounder v4` (`M=48`, gồm cả slice `Phase C Qwen2.5-VL-3B NF4` trên `30` queries).
