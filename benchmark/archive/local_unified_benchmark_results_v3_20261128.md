# Kết quả Benchmark Local Unified Pipeline Sau Nâng Cấp (RTX 3060 6GB)

- **Corpus (`Tune`, zero-leakage):** `220` videos đánh giá (`200` ActivityNet + `20` YouCook2 từ `work\activitynet_videocomp_20261124\splits\tune_manifest.json`)
- **Phase A (`Qwen2.5-1.5B-Instruct` FP16 `event-chunk-aligned-v2`, `batch_size=4`):** `None` trên `None` queries `Tune`, gt_exact `None`, mean clauses `None`, peak VRAM `None MiB`

## 1. ActivityNet Captions (`200` queries)

| Phương pháp | Video Hit@1 | Video Hit@5 | Recall@20 | MRR@20 | Full-Chain Hit@1 (tIoU>=0.5) | Given-Video Hit@1 | Per-Event tIoU>=0.5 | Latency Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified + Rules Sentence-Aligned + Grounder v3 + K-Scaled DP + Stage-5/6 Rerank (`N=200`) | 80.00% | 97.50% | 99.50% | 0.8704 | 19.50% | 23.50% | 39.01% | 1859.7 ms |
| Unified + Qwen2.5-1.5B Aligned v2 + Grounder v3 + K-Scaled DP + Stage-5/6 Rerank (`N=200`) | 79.00% | 98.00% | 99.50% | 0.8678 | 19.00% | 23.00% | 38.55% | 1858.7 ms |
| Ablation (`N=50`): Unified + Rules Sentence-Aligned + Grounder v3 + K-Scaled DP | 84.00% | 100.00% | 100.00% | 0.8913 | 14.00% | 18.00% | 38.91% | 1860.3 ms |
| Ablation (`N=50`): Unified + Rules Sentence-Aligned + Zero-Shot Vectorized DP | 72.00% | 92.00% | 98.00% | 0.8009 | 0.00% | 0.00% | 14.64% | 374.9 ms |
| Ablation (`N=30`): Trước Qwen2.5-VL-3B NF4 Reranker | 80.00% | 100.00% | 100.00% | 0.8761 | 16.67% | 20.00% | 35.85% | 1939.3 ms |
| Ablation (`N=30`): Sau Qwen2.5-VL-3B NF4 Reranker | 96.67% | 100.00% | 100.00% | 0.9833 | 20.00% | 20.00% | 49.06% | 2935.1 ms |

## 2. YouCook2 (`20` queries, đa phương thức Visual + OCR + ASR)

| Phương pháp | Video Hit@1 | Video Hit@5 | Recall@20 | MRR@20 | Full-Chain Hit@1 (tIoU>=0.5) | Given-Video Hit@1 | Per-Event tIoU>=0.5 | Latency Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified + Rules Chunking + Grounder v3 (`YouCook2`) | 80.00% | 100.00% | 100.00% | 0.8850 | - | - | - | 2147.4 ms |
| Unified + Qwen2.5-1.5B Chunking + Grounder v3 (`YouCook2`) | 85.00% | 100.00% | 100.00% | 0.9100 | - | - | - | 2323.1 ms |
