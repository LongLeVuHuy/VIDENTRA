# Kết quả Benchmark Local Unified Pipeline Sau Nâng Cấp (RTX 3060 6GB)

- **Corpus (`Tune`, zero-leakage):** `220` videos đánh giá (`200` ActivityNet + `20` YouCook2 từ `work\activitynet_videocomp_20261124\splits\tune_manifest.json`)
- **Phase A (`Qwen2.5-1.5B-Instruct` FP16 `event-chunk-aligned-v2`, `batch_size=4`):** `None` trên `None` queries `Tune`, gt_exact `None`, mean clauses `None`, peak VRAM `None MiB`

## 1. ActivityNet Captions (`200` queries)

| Phương pháp | Video Hit@1 | Video Hit@5 | Recall@20 | MRR@20 | Full-Chain Hit@1 (tIoU>=0.5) | Given-Video Hit@1 | Per-Event tIoU>=0.5 | Latency Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified + Rules Sentence-Aligned + vpg_sota_v3 + M=128 + K-Scaled DP + Stage-5/6 Rerank (`N=200`) | 88.50% | 99.00% | 99.50% | 0.9320 | 28.50% | 31.50% | 56.96% | 310.0 ms |
| Ablation (`N=200`): Trước Qwen2.5-VL-3B NF4 Reranker | 88.50% | 99.00% | 99.50% | 0.9320 | 28.50% | 31.50% | 56.96% | 310.0 ms |
| Ablation (`N=200`): Sau Qwen2.5-VL-3B NF4 Reranker | 91.50% | 99.00% | 99.50% | 0.9482 | 27.50% | 31.50% | 57.65% | 0.0 ms |
