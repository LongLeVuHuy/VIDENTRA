# Benchmark End-to-End VLM-Free Sau Sửa Export & Clip Playback (RTX 3060 6GB)

- **Ngày đo:** 2026-12-05 (trên codebase mới nhất sau sửa `exports.py` + `ui_html.py`)
- **Phần cứng đo thực tế:** `NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)`, `32 GB RAM`
- **Tập đánh giá (`Tune`, Zero Leakage):** `200` multi-event queries (`869` sự kiện chuẩn) của ActivityNet Captions trên `220` video cục bộ (`work/activitynet_videocomp_20261124/splits/tune_manifest.json`). Không chạm tập `Valid-Confirm`, `Test`, `fresh_test`.

## 1. Latency & Tài nguyên (RTX 3060 6GB)

| Phương pháp | Median (ms) | Mean (ms) | p95 (ms) | p99 (ms) | Peak VRAM Allocated (MiB) | Peak VRAM Reserved (MiB) | Peak RAM RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SigLIP2 + Multi-Backbone + LightGBM LambdaRank + Grounder v3 Span2D (Mặc định Serve, VLM tắt) | 437.02 | 441.67 | 491.45 | 556.79 | 1180.59 | 2688.0 | 6374.8 |
| SigLIP2 + Multi-Backbone + LightGBM LambdaRank + Grounder v4 RL (VLM tắt) | 385.99 | 388.15 | 422.68 | 452.90 | 851.02 | 1062.0 | 6347.1 |

## 2. Độ chính xác Truy hồi Video (Video Retrieval Accuracy)

| Phương pháp | Stage-1 Hit@1 | Video Hit@1 (95% CI) | Video Hit@5 | Video Hit@10 | Recall@20 | MRR@20 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SigLIP2 + Multi-Backbone + LightGBM LambdaRank + Grounder v3 Span2D (Mặc định Serve, VLM tắt) | 85.00% | **90.50%** `[86.00%, 94.00%]` | 98.50% | 99.50% | 99.50% | 0.9433 | 0.9563 |
| SigLIP2 + Multi-Backbone + LightGBM LambdaRank + Grounder v4 RL (VLM tắt) | 85.00% | **92.50%** `[88.50%, 95.51%]` | 99.00% | 99.50% | 99.50% | 0.9553 | 0.9654 |

## 3. Độ chính xác Khoanh đoạn Thời gian (Temporal Grounding / tIoU trên 869 events)

| Phương pháp | E2E mIoU | E2E mIoU (Top-1 đúng video) | Given-Video mIoU | Per-Event tIoU>=0.3 (E2E / GV) | Per-Event tIoU>=0.5 (E2E / GV) | Per-Event tIoU>=0.7 (E2E / GV) | Full-Chain Hit@1 tIoU>=0.3 / 0.5 / 0.7 | Given-Video Full-Chain tIoU>=0.5 | K=3 Full-Chain Hit@1 (tIoU>=0.5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SigLIP2 + Multi-Backbone + LightGBM LambdaRank + Grounder v3 Span2D (Mặc định Serve, VLM tắt) | 52.22% | 56.73% | 57.00% | 70.08% / 76.18% | 56.62% / 61.80% | 37.86% / 42.23% | 48.00% / 27.00% / 9.50% | 29.50% | 44.19% |
| SigLIP2 + Multi-Backbone + LightGBM LambdaRank + Grounder v4 RL (VLM tắt) | 52.66% | 56.15% | 56.55% | 72.50% / 77.45% | 56.73% / 60.99% | 36.82% / 40.51% | 50.00% / 29.00% / 10.50% | 32.00% | 48.84% |

- Nguồn JSON đầy đủ: `benchmark/e2e_latency_accuracy_tiou_20261205.json`
- Các lệnh chạy thực tế:
  - `.\.venv\Scripts\python.exe -B scripts\benchmark_local_unified.py --device cuda --grounder-dir work\activitynet_videocomp_20261124\vpg_sota_v3_span2d --multibackbone-features-dir work\activitynet_videocomp_20261124\features\tune --multibackbone-dense128-dir work\activitynet_videocomp_20261124\features\tune_dense128 --lean-vpg-cascade --coarse-to-fine-top-k 5 --span2d-mode gated --span2d-gain-thresh 0.2 --span2d-blend 1.0 --grounder-vpg-rerank-weight 0.35 --grounder-vpg-alpha 0.25 --skip-llm-chunking --rules-only-eval --run-vlm-slice 0`
  - `.\.venv\Scripts\python.exe -B scripts\benchmark_local_unified.py --device cuda --grounder-dir work\activitynet_videocomp_20261124\vpg_sota_v4\rl --multibackbone-features-dir work\activitynet_videocomp_20261124\features\tune --multibackbone-dense128-dir work\activitynet_videocomp_20261124\features\tune_dense128 --lean-vpg-cascade --coarse-to-fine-top-k 5 --span2d-mode off --grounder-vpg-rerank-weight 0.35 --grounder-vpg-alpha 0.25 --skip-llm-chunking --rules-only-eval --run-vlm-slice 0`
