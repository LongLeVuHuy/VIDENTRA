# Kết quả Benchmark Local Unified Pipeline Sau Nâng Cấp (RTX 3060 6GB)

- **Corpus (`Tune`, zero-leakage):** `220` videos đánh giá (`200` ActivityNet Captions + `20` YouCook2 từ [`work/activitynet_videocomp_20261124/splits/tune_manifest.json`](../work/activitynet_videocomp_20261124/splits/tune_manifest.json)).
- **Cấu hình mặc định local 1-backbone (`SigLIP2-Base-224`):** `Grounder v4-3bb ChainRank` (`work/activitynet_videocomp_20261124/grounder_v4_3bb_rank`) + lấy mẫu đồng đều theo thời gian `PTS-Uniform Sampling (M=128)` + trọng số xác suất span `Strong P05` (`w_net_iou=0.25, w_net_logp=0.30, w_lgb_iou=0.35, w_lgb_logp=0.30`, K-Scaled Soft-Overlap DP + Stage-5/6 Rerank). Chế độ **3-backbone** giữ nguyên Champion `Grounder v3`.
- **Lưu trữ đối chiếu:** Bản benchmark `Grounder v4` trước khi nâng cấp được bảo tồn nguyên vẹn tại [`local_unified_benchmark_results_v4_20261128.md`](local_unified_benchmark_results_v4_20261128.md) và [`local_unified_benchmark_results_v4_20261128.json`](local_unified_benchmark_results_v4_20261128.json); bản `Grounder v3` lưu tại [`archive/local_unified_benchmark_results_v3_20261128.md`](archive/local_unified_benchmark_results_v3_20261128.md).

## 1. ActivityNet Captions (`200` truy vấn `Tune`, chạy End-to-End thật)

| Phương pháp | Video Hit@1 | Video Hit@5 | Recall@20 | MRR@20 | Full-Chain Hit@1 (`tIoU>=0.5`) | Given-Video Hit@1 | `K=3` Hit@1 | `K>=4` Hit@1 | Per-Event `tIoU>=0.5` | Latency Median | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified + Rules + Grounder v4 ChainRank + Lưới 128 (`v4` trước nâng cấp) | 79.50% | 97.50% | 99.50% | 0.8701 | 22.00% (`44/200`) | 28.00% | 39.53% | 7.96% | 40.28% | 2502.8 ms | 898.0 MiB |
| **Unified + Rules + Grounder v4 ChainRank + PTS-Uniform Lưới 128 + Strong P05 (Stage-1 Mặc định mới)** | **81.50%** | **98.00%** | 99.00% | **0.8798** | **23.50%** (`47/200`) | **28.50%** | **41.86%** | **8.85%** | **41.89%** | **2153.7 ms** | **898.0 MiB** |
| **Unified + Rules + Grounder v4 ChainRank (PTS-Uniform + Strong P05) + Solo Qwen2.5-VL-3B NF4 Top-5 Rerank** | **90.00%** | **98.00%** | 99.00% | **0.9397** | **26.00%** (`52/200`) | 28.00% | **47.67%** | **9.73%** | **48.68%** | 2450.7 ms *(VLM)* / 4621.2 ms *(E2E)* | **3730.0 MiB** |

- **Tính nhất quán Pre-VLM:** `pre_vlm_parity_ok = true` (`Video Hit@1` trước VLM `81.50%`, `Full-Chain Hit@1 = 23.50%` = `47/200`), sử dụng đúng score margin thực từ Stage-1 vào `Qwen2.5-VL-3B NF4`.
- **Chi tiết chuỗi dài `K>=4` (`113` queries):** Tăng từ `9/113 (7.96%)` -> `10/113 (8.85%)` ở Stage-1, và **`11/113 (9.73%)`** sau Solo Stage-2 VLM Top-5 Rerank (`Per-Event tIoU>=0.5 = 42.53%`).
- **Tài nguyên đo thật trên RTX 3060 6GB (`HF_HUB_OFFLINE=1`):** Stage-1 sử dụng đỉnh `898.0 MiB` reserved (`823.12 MiB` allocated); pha Solo `Qwen2.5-VL-3B-Instruct` 4-bit NF4 sử dụng đỉnh `3730.0 MiB` reserved (`3323.66 MiB` allocated, `0` OOM).
