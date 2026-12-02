# Kết quả Benchmark Local Unified Pipeline Sau Nâng Cấp (RTX 3060 6GB)

- **Corpus (`Tune`, zero-leakage):** `220` videos đánh giá (`200` ActivityNet + `20` YouCook2 từ `work\activitynet_videocomp_20261124\splits\tune_manifest.json`)
- **Cấu hình mặc định local 1-backbone (`SigLIP2-Base-224`):** `grounder_v4_3bb_rank` + `grounder_v2_grid_m=128` (`direct_high_res=False`, K-Scaled Soft-Overlap DP + Stage-5/6 Rerank). Bản benchmark `Grounder v3 (M=48) + Phase C VLM 3B NF4 (30q)` trước đó được bảo tồn nguyên vẹn tại [`archive/local_unified_benchmark_results_v3_20261128.md`](archive/local_unified_benchmark_results_v3_20261128.md).

## 1. ActivityNet Captions (`200` queries)

| Phương pháp | Video Hit@1 | Video Hit@5 | Recall@20 | MRR@20 | Full-Chain Hit@1 (tIoU>=0.5) | Given-Video Hit@1 | Per-Event tIoU>=0.5 | Latency Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified + Rules Sentence-Aligned + Grounder v4-3bb ChainRank + Lưới 128 + K-Scaled DP (`N=200`) | 79.50% | 97.50% | 99.50% | 0.8701 | **22.00%** (`44/200`) | **28.00%** | **40.28%** | 2502.8 ms |
| Unified + Qwen2.5-1.5B Aligned v2 + Grounder v4-3bb ChainRank + Lưới 128 + K-Scaled DP (`N=200`) | 78.00% | 97.50% | 99.50% | 0.8635 | **20.00%** (`40/200`) | **26.00%** | **39.47%** | 2499.6 ms |
| Ablation (`N=50`): Unified + Rules Sentence-Aligned + Grounder v4-3bb ChainRank + Lưới 128 | 80.00% | 100.00% | 100.00% | 0.8713 | **22.00%** (`11/50`) | **26.00%** | **40.59%** | 3282.4 ms |
| Ablation (`N=50`): Unified + Rules Sentence-Aligned + Zero-Shot Vectorized DP | 72.00% | 92.00% | 98.00% | 0.8009 | 0.00% | 0.00% | 14.64% | 321.0 ms |

## 2. YouCook2 (`20` queries, đa phương thức Visual + OCR + ASR)

| Phương pháp | Video Hit@1 | Video Hit@5 | Recall@20 | MRR@20 | Full-Chain Hit@1 (tIoU>=0.5) | Given-Video Hit@1 | Per-Event tIoU>=0.5 | Latency Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified + Rules Chunking + Grounder v4-3bb ChainRank + Lưới 128 (`YouCook2`) | 80.00% | 100.00% | 100.00% | 0.8850 | - | - | - | 3926.2 ms |
| Unified + Qwen2.5-1.5B Chunking + Grounder v4-3bb ChainRank + Lưới 128 (`YouCook2`) | 80.00% | 100.00% | 100.00% | 0.8850 | - | - | - | 3483.0 ms |
