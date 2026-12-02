<div align="center">

# VIDENTRA

**Video Intelligence, Evidence & Temporal Retrieval Architecture**

*Hệ thống truy xuất và định vị chuỗi đa sự kiện trên video dài (**ActivityNet Captions** & **VideoComp**), chống rò rỉ dữ liệu theo `source_group_id`, tối ưu **Local-First cho RTX 3060 6GB VRAM***

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![ActivityNet Captions Hit@1](https://img.shields.io/badge/ActivityNet%20Full--Chain%20Hit%401-24.50%25-brightgreen)](benchmark/activitynet_videocomp_benchmark_results.md)
[![VideoComp All](https://img.shields.io/badge/VideoComp%20All-47.97%25-blue)](benchmark/activitynet_videocomp_benchmark_results.json)
[![Target GPU](https://img.shields.io/badge/Target%20GPU-RTX%203060%206GB%20VRAM-76B900?logo=nvidia&logoColor=white)](src/videntra/ranking/vlm_reranker.py)
[![Protocol](https://img.shields.io/badge/Protocol-40%2F40%2F20%20Zero%20Leakage-informational)](AGENTS.md)

</div>

---

> **Điểm nhấn VIDENTRA (ActivityNet Captions & VideoComp Sealed Test):** Chấm đơn lần trên tập niêm phong tách rạch ròi theo `source_group_id` (`seed = 20261124`), Champion **Exact 2D Semi-Markov DP + Tuned Clause Alignment & Length Penalty** (`PE-Core-bigG-14-448` + `PE-Core-L-14-336` + `SigLIP2-SO400M-384`) đạt **`24.50%` Full-Chain Hit@1 (`49/200`)**, **`26.00%` Full-Chain Hit@5**, **`100.00%` Stage-1 Video Recall@20** trên **ActivityNet Captions** (`+23.50 pp` so với `Whole-Paragraph Global` `1.00%`, `95% CI = [+18.00, +29.50]` pp), đồng thời **3-Axis Compositional Scorer** đạt **`47.97%` `All`** (**`64.64%` `YouCook2-Comp`**, **`85.65%` `Segment Mismatch`**) trên **VideoComp** (`628` cặp).

---

## Mục Lục

1. [Tính Mới & Đóng Góp Kiến Trúc](#1-tính-mới--đóng-góp-kiến-trúc)
2. [Kiến Trúc Pipeline (Offline & Online Workflow)](#2-kiến-trúc-pipeline-offline--online-workflow)
3. [Phân Tải RTX 3060 6GB Local-First & Ngân Sách VRAM](#3-phân-tải-rtx-3060-6gb-local-first--ngân-sách-vram)
4. [Cấu Trúc Dự Án & Quy Tắc Zero Leakage `40/40/20`](#4-cấu-trúc-dự-án--quy-tắc-zero-leakage-404020)
5. [Kết Quả Benchmark Chính Thức](#5-kết-quả-benchmark-chính-thức)
   - [5.1. ActivityNet Captions (`≥2` Events Full-Chain) Sealed Test](#51-activitynet-captions-2-events-full-chain-sealed-test)
   - [5.2. VideoComp (`ActivityNet-Comp` + `YouCook2-Comp`) Sealed Test](#52-videocomp-activitynet-comp--youcook2-comp-sealed-test)
   - [5.3. Benchmark 5 Chiến Lược Trích Xuất Keyframes](#53-benchmark-5-chiến-lược-trích-xuất-keyframes)
6. [Cài Đặt, Vận Hành CLI & Pipeline ActivityNet/VideoComp](#6-cài-đặt-vận-hành-cli--pipeline-activitynetvideocomp)
7. [Tài Liệu Tham Khảo (References & Prior Work)](#7-tài-liệu-tham-khảo-references--prior-work)

---

## 1. Tính Mới & Đóng Góp Kiến Trúc

1. **Hợp đồng thời gian chính xác cho Video VFR (`0-based Presentation-Order PTS Ledger`):**
   - Giải mã trực tiếp bằng `PyAV`, đánh chỉ mục frame 0-based theo đúng thứ tự hiển thị và quy đổi mốc thời gian từ `PTS × time_base` thực, tuyệt đối không dùng phép tính xấp xỉ `frame_idx / FPS` vốn trôi lệch trên video *Variable Frame Rate*.
2. **Trích xuất keyframe thích ứng `hybrid_adaptive` dùng `63-AC pHash` C++ SIMD:**
   - Kết hợp phát hiện chuyển cảnh, lọc chớp sáng/motion blur, chọn đỉnh sắc nét cục bộ (*Composite Sharpness Lookahead*) và giới hạn khoảng cách tối đa: đạt **`100.0%` Cut Recall**, **`1.67%` Redundancy**, **`0` vi phạm max-gap**.
3. **Định vị chuỗi đa sự kiện & kiểm tra thứ tự (`Semi-Markov DP`, `Soft-Overlap DP` & `Grounder v2`):**
   - `decompose_query_event_chain` ([`src/videntra/query/rules.py`](src/videntra/query/rules.py)) tách đa câu ($\ge 2$ đến $\ge 4$ sự kiện), nhận diện liên từ song song (`meanwhile`, `while`, `simultaneously`) và đảo chiều (`after` / `sau khi`).
   - `localize_event_chain_dp` / `localize_soft_overlap_segment_dp` ([`src/videntra/retrieval/alignment.py`](src/videntra/retrieval/alignment.py)) căn chỉnh chính xác biên PTS từng sự kiện với **Directional Order Margin**, kết hợp [`CrossEventSpanNet` & `SpanGrounderLGBM`](src/videntra/localization/span_grounder.py) (nhánh nâng cấp `Grounder v2`).
4. **Chấm điểm cấu trúc hành động 3 trục cho VideoComp (`3-Axis Compositional Scorer`):**
   - Hợp nhất **Semi-Markov Order Margin + Center-of-Mass + Min-Clause + Coverage** để phân biệt các cặp phản chứng *Temporal Reordering*, *Action Replacement* và *Segment Mismatch*.
5. **Stage-2 Margin-Gated VLM Cross-Encoder & Tách mệnh đề thích ứng RTX 3060 6GB:**
   - `AdaptiveQueryDecomposer` tự bật `Qwen2.5-1.5B-Instruct` trên CUDA khi có weights cục bộ và fallback `< 1 ms` về rule parser trên CPU; `Qwen25VLReranker` ([`src/videntra/ranking/vlm_reranker.py`](src/videntra/ranking/vlm_reranker.py)) chạy 4-bit **NF4** (`batch_size=1`) với `ensure_vlm_lm_head_tied`, low-RAM storyboard `2×4`, per-pair provenance cache và thu hồi VRAM `unload()`.

---

## 2. Kiến Trúc Pipeline (Offline & Online Workflow)

```mermaid
flowchart TB
    subgraph OFFLINE["Giai doan Offline — Giai ma, Trich xuat Dac trung & Split Lock (Zero Test Access)"]
        V["ActivityNet / YouCook2 Media (.mp4)"] --> SPLIT["Source-Group 40/40/20 Lock<br/>Zero Overlap by source_group_id"]
        V --> DEC["PyAV Presentation-Order Decoder<br/>0-based index, exact PTS * time_base"]
        DEC --> KF["HybridAdaptiveSampler<br/>hybrid_adaptive + 63-AC pHash"]
        KF --> VL["Visual-Language Backbones<br/>PE-Core-bigG-448, PE-Core-L-336,<br/>SigLIP2-SO400M-384, SigLIP2-Base, VideoPrism"]
        KF --> MM["Bang chung Da phuong thuc<br/>RapidOCR, Faster-Whisper ASR, YOLOv8n"]
        VL --> STORE["Self-Contained Store<br/>data/datasets/&lt;id&gt;/ &amp; data/processed/"]
        MM --> STORE
    end

    subgraph ONLINE["Giai doan Online — Xu ly Chuoi Da Su Kien & Dinh vi PTS (Local-First RTX 3060 6GB)"]
        Q["Multi-Event Query / Paragraph"] --> PARSE["decompose_query_event_chain<br/>+ AdaptiveQueryDecomposer (CUDA/Rule)"]
        PARSE --> S1["Stage-1 Shortlist &amp; Clause Similarity<br/>FAISS/FTS5 + Multi-Backbone Matrix + QB-Norm"]
        S1 --> DP["2D Semi-Markov / Soft-Overlap DP<br/>+ Grounder v2 (CrossEventSpanNet + LGBM)"]
        DP --> ORDER{"VideoComp / Full-Chain"}
        ORDER -- "Full-Chain Grounding" --> OUT["Ranked Videos + Per-Event PTS Spans<br/>&amp; Temporal Order Verification"]
        ORDER -- "Compositional Pair" --> AXIS["3-Axis Compositional Scorer<br/>Order Margin + CoM + Min-Clause + Coverage"]
    end
```

---

## 3. Phân Tải RTX 3060 6GB Local-First & Ngân Sách VRAM

Mặc định dự án chạy **Local-First** trên **CPU + `NVIDIA GeForce RTX 3060 Laptop GPU` (`6.144 MB` VRAM) + `32 GB` RAM**; chỉ dùng Kaggle/Modal khi người dùng yêu cầu hoặc đồng ý cho tác vụ bulk vượt ngân sách 6 GiB/thời gian máy cá nhân.

| Thành phần GPU | Định dạng / Cấu hình | Peak VRAM đo thực tế (Modal Pilot) | Quy tắc chạy Local trên RTX 3060 6GB |
| :--- | :--- | :---: | :--- |
| **Query Decomposer LLM** (`Qwen2.5-1.5B-Instruct`) | `float16` trên CUDA | **`3,796.6 MB`** (`3.71 GB`) | `VIDENTRA_LLM_ENABLED=auto` tự bật khi có CUDA + weights cục bộ; CPU fallback `<1ms` |
| **Stage-2 VLM Reranker** (`Qwen2.5-VL-3B-Instruct`) | `bitsandbytes` 4-bit **NF4** (`batch_size=1`) | **`3,985.81 MiB`** NVML (`NVIDIA A10`, `0` OOM) | Chạy tuần tự **1 model/pha**, gọi `unload()` + `torch.cuda.empty_cache()` khi đổi pha |
| **Stage-1 Retrieval, DP & Grounder LGBM** | FAISS CPU/NumPy + SQLite WAL + LightGBM | `0 MB` GPU (RAM hệ thống) | Tiền tính vectors corpus; online nhân ma trận / Semi-Markov DP / LGBM trên CPU |

---

## 4. Cấu Trúc Dự Án & Quy Tắc Zero Leakage `40/40/20`

Toàn bộ phân vùng tuân thủ [`docs/plans/full_chain_hit1_improvement_plan.md`](docs/plans/full_chain_hit1_improvement_plan.md), [`docs/architecture/repository_layout_guide.md`](docs/architecture/repository_layout_guide.md) và [`AGENTS.md`](AGENTS.md) — tách tuyệt đối theo `source_group_id` (`0` giao cặp split):

```text
VIDENTRA/
├── benchmark/                           # Xem `benchmark/README.md` (báo cáo chính thức, local RTX 3060 & `archive/`)
├── configs/                             # Xem `configs/README.md` (`ingestion/default_ingestion_sampling.json`, `local/asset_roots.example.json`)
├── data/
│   ├── datasets/                        # Gói dataset khép kín quản lý bởi `videntra dataset`
│   ├── processed/                       # Chỉ mục runtime: catalog/, visual_keyframes/, visual_clips/, text_evidence/
│   └── cache/                           # Cache: query_embeddings/, query_plans/, calibration/
│   ├── docs/                            # Xem `docs/README.md` (`architecture/`, `plans/`, `research/`, `schemas/`, `PROGRESS.md`)
│   ├── validation/                      # Nhãn Tune (40%) & Valid-Confirm (40%) — tách rạch ròi khỏi test
│   ├── test_queries/                    # Tập Test (20%) niêm phong — CHỈ chấm benchmark cuối 1 lần
│   ├── src/videntra/
│   │   ├── query/                       # decompose_query_event_chain, AdaptiveQueryDecomposer (llm.py, rules.py)
│   │   ├── sampling/ & timeline/        # HybridAdaptiveSampler (5 strategies), 0-based PTS ledger
│   │   ├── indexing/ & retrieval/       # Augmented 864d, unified_pipeline.py, alignment.py (Semi-Markov/Soft-Overlap DP)
│   │   ├── localization/                # refine.py, span_grounder.py, vpg_transformer.py (CrossModalVPGTransformer)
│   ├── ranking/                         # vlm_reranker.py (3B NF4, low-RAM storyboard), learned_ranker.py, vedje_reranker.py
│   ├── registry/ & evaluation/          # DatasetRegistryManager, MediaResolver, multievent_evaluator.py
│   └── api/ & cli.py                    # FastAPI REST, Web Inspector UI, CLI `videntra`
├── scripts/                             # Xem `scripts/README.md` (benchmark, Grounder training/diagnostics, ingest, cloud workers)
└── tests/                               # Bộ kiểm thử unit/integration (cô lập hoàn toàn khỏi Ground Truth)
```

---

## 5. Kết Quả Benchmark Chính Thức

Chi tiết lưu tại [benchmark/activitynet_videocomp_benchmark_results.md](benchmark/activitynet_videocomp_benchmark_results.md) và [benchmark/activitynet_videocomp_benchmark_results.json](benchmark/activitynet_videocomp_benchmark_results.json) (`seed = 20261124`, `0` lỗi giải mã khi trích `48` frames `PTS` × `3` backbone trên Modal `NVIDIA L40S`): `Tune` (`1.066` videos / `51.168` frames), `Valid-Confirm` (`1.078` videos / `51.744` frames) và `Test` niêm phong (`530` videos / `25.440` frames).

### 5.1. ActivityNet Captions (`≥2` Events Full-Chain) Sealed Test

`200` truy vấn đa sự kiện / `200` video duy nhất (`config_sha256 = 11b95014...`):

| Phương pháp | Full-Chain Hit@1 (`tIoU ≥ 0.5`) | Full-Chain Hit@5 | Given-Video Hit@1 | Video Recall@20 | Per-Event `tIoU ≥ 0.5` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Whole-Paragraph Global (`PE-bigG` + `PE-L` + `SigLIP2-400M`)** | 1.00% (`2/200`) | 1.00% | 1.00% | 100.00% | 14.11% |
| **Viterbi Forward DP (Unified Span Baseline)** | 0.50% (`1/200`) | 0.50% | 0.50% | 100.00% | 13.48% |
| **Independent Clause Contrast (No Order DP)** | 2.50% (`5/200`) | 3.00% | 3.00% | 100.00% | 27.58% |
| **Exact 2D Semi-Markov Segment DP + Order Margin** | 19.50% (`39/200`) | 22.00% | 22.50% | 100.00% | **42.19%** |
| **Exact 2D Semi-Markov DP + Tuned Clause Alignment & Length Penalty** | **24.50%** (`49/200`) | **26.00%** | **26.50%** | **100.00%** | 39.67% |

- **Theo độ dài chuỗi (Champion Sealed Test):** chuỗi `2` sự kiện đạt **65.38%** Full-Chain Hit@1 (`75.00%` Per-Event); chuỗi `3` sự kiện đạt **32.05%** (`47.86%` Per-Event); chuỗi `≥4` sự kiện đạt **7.29%** (`32.28%` Per-Event).
- **Bootstrap 95% CI theo `source_group_id`:** Champion vượt `Whole-Paragraph Global` **+23.50 pp** `[+18.00, +29.50]` (`48` rescued / `1` lost) và vượt `Viterbi Forward DP` **+24.00 pp** `[+18.00, +30.00]` (`49` rescued / `1` lost). Trên `Valid-Confirm` (`400` q) trước khi mở `Test`, Champion đạt **21.50%** (`86/400`, `95% CI = [+17.50, +25.50]` pp).

### 5.2. VideoComp (`ActivityNet-Comp` + `YouCook2-Comp`) Sealed Test

`628` cặp = `350` `ActivityNet-Comp` + `278` `YouCook2-Comp`:

| Phương pháp | Miền dữ liệu | Temporal Reordering | Action Replacement | Segment Mismatch | `All` (Tích 3 loại) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Global Mean Cosine (`PE-bigG` + `PE-L` + `SigLIP2-400M`)** | Tổng hợp (`628` cặp) | 45.62% | 60.77% | 70.43% | 19.53% |
| **Viterbi Forward DP** | Tổng hợp (`628` cặp) | **71.89%** | **78.45%** | 79.13% | 44.63% |
| **3-Axis Compositional Scorer (Semi-Markov Order + CoM + Min-Clause + Coverage)** | **Tổng hợp (`628` cặp)** | **71.89%** | 77.90% | **85.65%** | **47.97%** |
| **3-Axis Compositional Scorer (Semi-Markov Order + CoM + Min-Clause + Coverage)** | `ActivityNet-Comp` (`350` cặp) | 61.86% | 73.00% | 81.06% | 36.61% |
| **3-Axis Compositional Scorer (Semi-Markov Order + CoM + Min-Clause + Coverage)** | `YouCook2-Comp` (`278` cặp) | **83.84%** | **83.95%** | **91.84%** | **64.64%** |

- **Bootstrap 95% CI trên `Test` (`300` source groups):** `3-Axis Compositional Scorer` vượt `Global Mean Cosine` **+19.59 pp** `[+15.02, +24.09]` (`175` rescued / `52` lost). Trên `Valid-Confirm` (`1.630` cặp / `600` groups), cấu hình khóa đạt **54.44%** (`ActivityNet-Comp = 47.43%`, `YouCook2-Comp = 69.37%`, `95% CI = [+18.32, +23.50]` pp).

### 5.3. Benchmark 5 Chiến Lược Trích Xuất Keyframes

Đánh giá đa tầng chất lượng đại diện (**Tier 2 Corpus**) và hiệu quả truy xuất **SigLIP2** (**Tier 3**) trên `work/experiments/keyframe_strategy_benchmark/results.json`:

| Chiến Lược (`Strategy`) | T3 Hit@1 | T3 MRR | T3 Peak Cosine | T2 Rep Score | T2 Cut Recall | T2 Blank Rate | T2 Redundancy | Vi Phạm Max-Gap | Composite Score | Đủ ĐK Mặc Định |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hybrid_adaptive` (Mặc định)** | 66.7% | 0.7932 | 0.1329 | 0.9266 | **100.0%** | 0.83% | **1.67%** | **0** | 0.62874 | **Có** |
| `sharpness_lookahead` | 66.7% | **0.7944** | **0.1334** | **0.9341** | **100.0%** | 0.83% | **1.53%** | **0** | **0.63053** | Có |
| `shot_medoid_submodular` | 66.7% | 0.7913 | 0.1301 | 0.9129 | **100.0%** | 0.91% | **0.00%** | **0** | 0.62509 | Có |
| `hybrid_legacy` | 61.1% | 0.7648 | 0.1334 | 0.9280 | 100.0% | 0.98% | 39.28% | 0 | 0.61622 | Có |
| `uniform_matched` | 77.8% | 0.8372 | 0.1318 | 0.9289 | 32.4% | 0.18% | 35.12% | 0 | 0.58135 | Không |
| `uniform_matched_budget` | 66.7% | 0.7927 | 0.1313 | 0.9313 | 44.0% | 0.02% | 33.17% | 0 | 0.57322 | Không |

### 5.4. Benchmark Local Unified Pipeline (RTX 3060 6GB, Tập `Tune 200` Truy Vấn)

Chi tiết lưu tại [benchmark/local_unified_benchmark_results.md](benchmark/local_unified_benchmark_results.md), [benchmark/vpg_transformer_benchmark_results.md](benchmark/vpg_transformer_benchmark_results.md), [benchmark/vpg_sota_v3_benchmark_results.md](benchmark/vpg_sota_v3_benchmark_results.md), [benchmark/vpg_sota_v3_latency_optimized_results.md](benchmark/vpg_sota_v3_latency_optimized_results.md), [benchmark/vpg_sota_v3_lean_cascade_results.md](benchmark/vpg_sota_v3_lean_cascade_results.md) và [docs/FULL_CHAIN_UPGRADE_REPORT.md](docs/FULL_CHAIN_UPGRADE_REPORT.md) (đánh giá end-to-end trên `220` video cục bộ, tuần tự 1 model/pha cho `Qwen2.5-VL-3B NF4` trên `NVIDIA GeForce RTX 3060 Laptop GPU` 6GB VRAM):

| Phương pháp | Video Hit@1 | MRR@20 | Full-Chain Hit@1 (`tIoU ≥ 0.5`) | `K=3` Hit@1 | `K≥4` Hit@1 | Per-Event `tIoU ≥ 0.5` | Latency Median / p95 (E2E) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unified + Rules + CrossEventSpanNet & LightGBM (1-bb trước nâng cấp)** | 79.50% | 0.8701 | 22.00% (`44/200`) | 39.53% | 7.96% | 40.28% | 2,502.8 ms *(S1)* | 898.0 MiB |
| **Unified + Rules + CrossEventSpanNet & LightGBM (PTS-Uniform Lưới 128 + Strong P05, 1-bb)** | 81.50% | 0.8798 | 23.50% (`47/200`) | 41.86% | 8.85% | 41.89% | 2,153.7 ms *(S1)* | 898.0 MiB |
| **Unified + Rules + CrossEventSpanNet & LightGBM (1-bb) + Solo Qwen2.5-VL-3B NF4 Top-5** | 90.00% | 0.9397 | 26.00% (`52/200`) | 47.67% | 9.73% | 48.68% | 2,450.7 ms *(VLM)* | 3,730.0 MiB |
| **Unified + Rules + CrossModalVPGTransformer + GIRL-RL (3-bb, `2.4K` videos)** | 89.50% | 0.9360 | 25.00% (`50/200`) | 47.67% | 7.96% | 50.29% | 1,490.3 ms *(S1)* | **874.0 MiB** |
| **Unified + Rules + CrossModalVPGTransformer + GIRL-RL (3-bb, `2.4K`) + Solo Qwen2.5-VL-3B NF4 Top-5** | **93.00%** | **0.9575** | 26.00% (`52/200`) | **50.00%** | 7.96% | 52.13% | 3,988.0 ms | 3,770.0 MiB |
| **Unified + Rules + CrossModalVPGTransformer (`9.2K` videos + PR-DETR Prior + CCL, 3-bb)** | 89.50% | 0.9363 | 27.00% (`54/200`) | 46.51% | 12.39% | 56.39% | 2,046.5 ms *(S1)* | 876.0 MiB |
| **Unified + Rules + CrossModalVPGTransformer (`9.2K` + PR-DETR Prior + CCL) + Solo Qwen2.5-VL-3B NF4 Top-5** | **93.00%** | 0.9567 | **28.00%** (`56/200`) | 46.51% | **14.16%** | **58.34%** | 4,657.1 / 5,901.8 ms | 3,772.0 MiB |
| **Unified + Batch VPG (`9.2K`) + Calibrated VLM Margin Gate (`0.20`) — Tối ưu Latency `< 5s`** | **93.50%** | **0.9592** | **28.00%** (`56/200`) | 46.51% | **14.16%** | **58.69%** | **281.9 / 2,795.4 ms** | 3,984.0 MiB |
| **Lean 3-Stage VPG Cascade (3-BB Shortlist + Adaptive 48f/128f VPG, Stage-1+2)** | 88.50% | 0.9320 | **28.50%** (`57/200`) | 46.51% | **15.04%** | 56.96% | **310.0 / 567.3 ms** | 3,053.7 MiB *(alloc)* |
| **Lean 3-Stage VPG Cascade + Adaptive 48f/128f + Weakest-Event VLM Storyboard (`margin_gate=0.32`)** | 91.50% | 0.9482 | 27.50% (`55/200`) | 44.19% | **15.04%** | 57.65% | **381.0 / 2,909.4 ms** | 4,052.0 MiB |

### 5.5. Đối Chứng 3-Backbone Độc Lập (`Tune 400q` & `Valid-Confirm 400q`, `Test` & `fresh_test` Vẫn Niêm Phong)

Đánh giá với câu truy vấn tách chuẩn từ manifest trên tập candidate `400` truy vấn (`Tune` `1.066` videos / `Valid-Confirm` `1.078` videos, `48` frames `PTS × 3 backbones PE-bigG + PE-L + SigLIP2-400M`):

| Phương pháp | Phân vùng | Video Hit@1 | Full-Chain Hit@1 (`tIoU ≥ 0.5`) | Given-Video Hit@1 | `K=3` Hit@1 | `K≥4` Hit@1 | Per-Event `tIoU ≥ 0.5` | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiGRU + LightGBM + K-Scaled Soft-Overlap DP** | `Tune` (`400q`) | — | 28.50% (`114/400`) | 32.75% | 46.52% | 11.96% | 52.43% | — |
| **CrossModalVPGTransformer + GIRL-RL + Multi-Signal DMR-JRG (`2.4K` videos)** | `Tune` (`400q`) | **90.50%** | 30.75% (`123/400`) | 33.75% | **51.34%** | 11.96% | 55.23% | **80.9 MiB** |
| **CrossModalVPGTransformer (`9.2K` videos + PR-DETR Prior + CCL)** | `Tune` (`400q`) | 90.25% | **33.25%** (`133/400`) | **36.75%** | **51.34%** | **16.75%** | **59.25%** | 92.0 MiB |
| **BiGRU + LightGBM + K-Scaled Soft-Overlap DP** | `Valid-Confirm` (`400q`) | — | 24.75% (`99/400`) | 27.00% | 35.50% | 12.89% | 49.06% | — |
| **CrossModalVPGTransformer + GIRL-RL + Multi-Signal DMR-JRG (`2.4K` videos)** | `Valid-Confirm` (`400q`) | 92.25% | 26.25% (`105/400`) | 29.25% | 41.50% | 9.79% | 52.00% | **80.9 MiB** |
| **CrossModalVPGTransformer (`9.2K` videos + PR-DETR Prior + CCL)** | `Valid-Confirm` (`400q`) | **92.50%** | **30.75%** (`123/400`) | **34.00%** | **45.00%** | **15.46%** | **57.34%** | 83.9 MiB |

- **Xác nhận thống kê & Giới hạn hiện tại:** Khi mở rộng tập huấn luyện sạch lên `9.207` video kèm PR-DETR Pairwise Relation Prior và CCL Context Consistency, **CrossModalVPGTransformer (`9.2K`)** đạt mức tăng có ý nghĩa thống kê trên `Valid-Confirm 400q` (`+4.50 pp`, 95% CI `[+1.25%, +7.75%]` so với bản `2.4K`; `+6.00 pp`, 95% CI `[+2.50%, +10.00%]` so với `BiGRU + LightGBM`), đẩy chuỗi `K≥4` từ `9.79% -> 15.46%` (`Tune: 16.75%`) và `K=3` tới `51.34%` (`Tune`). Tuy nhiên, hiệu năng chuỗi dài `K≥4` (4–8 sự kiện nối tiếp) vẫn là rào cản chính để tổng thể toàn tập vượt mốc `50%`. Tập `Test` và `fresh_test` được giữ niêm phong hoàn toàn theo quy tắc Zero Leakage.

---

## 6. Cài Đặt, Vận Hành CLI & Pipeline ActivityNet/VideoComp

### Cài đặt (Python 3.12 + CUDA 12.6 cho RTX 3060 6GB)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Cài PyTorch CUDA 12.6 (RTX 3060 6GB)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 2. Cài toàn bộ dependencies & VIDENTRA
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

### Kiểm tra hệ thống, quản lý Dataset & chạy Web Workstation (VBS/HCMC UI + AIC TRAKE Export)
```powershell
.\.venv\Scripts\python.exe -B -m videntra doctor --strict
.\.venv\Scripts\python.exe -B -m videntra dataset list
.\.venv\Scripts\python.exe -B -m videntra dataset verify
.\.venv\Scripts\python.exe -B -m pytest -q
# Chạy FastAPI + VBS/HCMC Dark Slate Web Workstation (tự phát hiện vpg_sota_v3 + 3-BB 48f/128f + Lean VPG Cascade)
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --host 127.0.0.1 --port 8000
```

### Pipeline ActivityNet Captions & VideoComp (`Grounder v2`)
```powershell
# Phase B (Zero-Leakage 40/40/20 + Semi-Markov DP / 3-Axis Compositional Scorer)
.\.venv\Scripts\python.exe -B scripts/run_activitynet_videocomp_pipeline.py lock-splits
.\.venv\Scripts\python.exe -B scripts/run_activitynet_videocomp_pipeline.py confirm-and-lock
.\.venv\Scripts\python.exe -B scripts/run_activitynet_videocomp_pipeline.py eval-sealed-test

# Grounder v2 (Soft-Overlap Semi-Markov DP + CrossEventSpanNet + SpanGrounderLGBM)
.\.venv\Scripts\python.exe -B scripts/run_activitynet_grounder_upgrade.py tune-and-lock
.\.venv\Scripts\python.exe -B scripts/run_activitynet_grounder_upgrade.py eval-tests
```

---

## 7. Tài Liệu Tham Khảo (References & Prior Work)

- **ActivityNet Captions** — Krishna, R., Hata, K., Ren, F., Fei-Fei, L., Niebles, J. C. *"Dense-Captioning Events in Videos"* (ICCV 2017 / [DenseVid](https://cs.stanford.edu/people/ranjaykrishna/densevid/)).
- **VideoComp** — Google DeepMind. *"VideoComp: Compositional Action & Temporal Order Understanding"* ([google-deepmind/video_comp](https://github.com/google-deepmind/video_comp)).
- **Perception Encoder (`PE-Core`)** — Bolya, D., Huang, P.-Y., Feichtenhofer, C., et al. *"Perception Encoder: The best visual embeddings are not at the output of the network"* (NeurIPS 2025 / [arXiv:2504.13181](https://arxiv.org/abs/2504.13181)).
- **SigLIP 2** — Tschannen, M., Gritsenko, A., Wang, X., et al. *"SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features"* (2025 / [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384)).
- **VideoPrism** — Zhao, L., Sirotenko, M., Gong, B., Liu, T., et al. *"VideoPrism: A Foundational Visual Encoder for Video Understanding"* (ICML 2024 / [arXiv:2402.13217](https://arxiv.org/abs/2402.13217)).
- **Qwen2.5-VL & Qwen2.5** — Alibaba Qwen Team ([Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) · [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)).
- **Multimodal & Retrieval Toolkits:** `Faster-Whisper`, `Silero VAD`, `RapidOCR`, `Ultralytics YOLOv8n`, `FAISS`, `PyAV`, `LightGBM`.

---

### Tài Liệu Dự Án Liên Quan
- [docs/README.md](docs/README.md) — Bản đồ toàn bộ tài liệu thiết kế, hợp đồng dữ liệu và kế hoạch nghiên cứu.
- [docs/plans/full_chain_hit1_improvement_plan.md](docs/plans/full_chain_hit1_improvement_plan.md) — Kế hoạch chẩn đoán Grounder v4 & lộ trình nâng Full-Chain Hit@1 lên mốc 50%.
- [docs/architecture/storage_and_database_schema.md](docs/architecture/storage_and_database_schema.md) — Đặc tả phân vùng lưu trữ `data/` và schema SQLite WAL + FTS5.
- [PROJECT.md](PROJECT.md) — Danh mục kiến trúc module `src/videntra/`, công cụ `scripts/` và lịch sử phát triển.
- [AGENTS.md](AGENTS.md) — Quy tắc Local-First RTX 3060 6GB, Zero Leakage `40/40/20` và tiêu chuẩn mã nguồn.
- [docs/PROGRESS.md](docs/PROGRESS.md) — Nhật ký chi tiết quá trình triển khai, sửa lỗi và số liệu thực nghiệm.
