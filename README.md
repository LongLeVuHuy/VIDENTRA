<div align="center">

# VIDENTRA

**Video Intelligence, Evidence & Temporal Retrieval Architecture**

*Hệ thống truy xuất và định vị chuỗi đa sự kiện trên video dài (**ActivityNet Captions**, **YouCook2** & **VideoComp**), chống rò rỉ dữ liệu theo `source_group_id`, tối ưu **Local-First cho RTX 3060 6GB VRAM** với tốc độ phản hồi dưới `1.5s` và khả năng tìm kiếm Open-Vocabulary trực tuyến.*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Video Hit@1](https://img.shields.io/badge/Video%20Hit%401-94.00%25%20(E2E%20Tune)-brightgreen)](benchmark/vpg_sota_v4_upgrade_results.md)
[![Full-Chain Hit@1](https://img.shields.io/badge/Full--Chain%20Hit%401-30.50%25%20E2E%20%7C%2033.25%25%203--BB-blue)](benchmark/vpg_sota_v4_upgrade_results.json)
[![VideoComp All](https://img.shields.io/badge/VideoComp%20All-47.97%25%20(Sealed)-blueviolet)](benchmark/activitynet_videocomp_benchmark_results.json)
[![Latency RTX 3060](https://img.shields.io/badge/Latency%20RTX%203060-336ms%20med%20%7C%201.34s%20mean-success)](benchmark/vpg_sota_v4_upgrade_results.md)
[![Protocol](https://img.shields.io/badge/Protocol-40%2F40%2F20%20Zero%20Leakage-informational)](AGENTS.md)

</div>

---

> **Điểm nhấn VIDENTRA (Cập nhật Kiến trúc Lean 3-Stage VPG Cascade + Online Open-Vocabulary):**
> - **Hiệu năng End-to-End Local trên RTX 3060 6GB (`Tune 200q`):** Đạt **`94.00%` Video Hit@1 (`188/200`)**, **`0.9632` MRR@20**, **`30.50%` Full-Chain Hit@1 (`tIoU ≥ 0.5` đồng thời cho cả chuỗi)**, **`58.34%` Per-Event `tIoU ≥ 0.5`** (`70.16%` với `K=3`), tốc độ trung vị **`336.4 ms`** (trung bình **`1,339.0 ms`**, **`p95 = 2,866.0 ms`**, **`p99 = 3,885.9 ms`**, peak VRAM **`3,053.7 MiB`** alloc) nhờ **Lean 3-Stage VPG Cascade** + **Temporal Motion Tokens + Multi-Res (`48f <-> 128f`)** + **Coarse-to-Fine Top-5 (`48f -> 128f`)** + **Weakest-Event VLM Storyboard & Boundary Refinement (`Qwen2.5-VL-3B NF4`)**.
> - **Đối chứng 3-Backbone Độc Lập (`Tune 400q` & `Valid-Confirm 400q`):** **CrossModalVPGTransformer (`9.2K` video sạch + PR-DETR Prior + CCL)** đạt **`33.25%`** (`Tune 400q`, `K=3: 51.34%`) và **`30.75%`** (`Valid-Confirm 400q`, vượt `BiGRU+LGBM` **+6.00 pp**, `95% CI = [+2.50%, +10.00%]`). Phiên bản bổ sung **Temporal Motion Tokens + Multi-Res Training** (`vpg_sota_v4`) đẩy chuỗi dài `K ≥ 4` lên **`18.18%`** và `Per-Event tIoU ≥ 0.5` lên **`59.67%`**, đạt **`91.75%` Video Hit@1** khi kết hợp Ensemble.
> - **Sealed Test (Zero Leakage `seed = 20261124`):** Baseline 2D Semi-Markov DP đạt **`24.50%` Full-Chain Hit@1 (`49/200`)** trên ActivityNet Captions (`100.00%` Recall@20) và **3-Axis Compositional Scorer** đạt **`47.97%` `All`** (**`64.64%` `YouCook2-Comp`**, **`71.89%` Temporal Reordering**, **`85.65%` Segment Mismatch**) trên **VideoComp** (`628` cặp). Tập `Test` và `fresh_test` được niêm phong tuyệt đối theo quy tắc Zero Leakage.
> - **Truy vấn Open-Vocabulary Trực Tuyến & Web Workstation Chuẩn VBS/HCMC:** Tích hợp **OnlineMultiBackboneTextEncoder** (`google/siglip2-so400m-patch14-384` `1152-d`, parity **`mean cosine = 0.999999`**) cho phép người dùng gõ bất kỳ câu truy vấn đa sự kiện tự nhiên nào chưa từng có trong từ điển offline, duyệt lưới `N×N`, nhảy nhanh theo chuỗi `E1..EK` và xuất CSV chuẩn **`AIC TRAKE`** / **`VBS CSV`**.

---

## Mục Lục

1. [Tính Mới & Đóng Góp Kiến Trúc](#1-tính-mới--đóng-góp-kiến-trúc)
2. [Kiến Trúc Pipeline (Lean 3-Stage VPG Cascade & Offline Store)](#2-kiến-trúc-pipeline-lean-3-stage-vpg-cascade--offline-store)
3. [Phân Tải RTX 3060 6GB Local-First & Ngân Sách VRAM](#3-phân-tải-rtx-3060-6gb-local-first--ngân-sách-vram)
4. [Cấu Trúc Dự Án & Quy Tắc Zero Leakage `40/40/20`](#4-cấu-trúc-dự-án--quy-tắc-zero-leakage-404020)
5. [Kết Quả Benchmark Chính Thức Của VIDENTRA](#5-kết-quả-benchmark-chính-thức-của-videntra)
6. [So Sánh Với Các Hệ Thống Cuộc Thi (VBS 2024–2025 & AI Challenge HCMC)](#6-so-sánh-với-các-hệ-thống-cuộc-thi-vbs-20242025--ai-challenge-hcmc)
7. [So Sánh Với Các Công Bố Khoa Học & Mã Nguồn Công Khai](#7-so-sánh-với-các-công-bố-khoa-học--mã-nguồn-công-khai)
8. [Cài Đặt, Vận Hành CLI, Web Workstation & Pipeline](#8-cài-đặt-vận-hành-cli-web-workstation--pipeline)
9. [Tài Liệu Tham Khảo (References & Prior Work)](#9-tài-liệu-tham-khảo-references--prior-work)

---

## 1. Tính Mới & Đóng Góp Kiến Trúc

1. **Hợp đồng thời gian chính xác cho Video VFR (`0-based Presentation-Order PTS Ledger`):**
   - Giải mã trực tiếp bằng `PyAV`, đánh chỉ mục frame 0-based theo đúng thứ tự hiển thị và quy đổi mốc thời gian từ `PTS × time_base` thực, loại bỏ sai số trôi lệch `frame_idx / FPS` trên video *Variable Frame Rate*.
2. **Trích xuất keyframe thích ứng `hybrid_adaptive` dùng `63-AC pHash` C++ SIMD:**
   - Kết hợp phát hiện chuyển cảnh, lọc chớp sáng/motion blur, chọn đỉnh sắc nét cục bộ (*Composite Sharpness Lookahead*) và giới hạn khoảng cách tối đa: đạt **`100.0%` Cut Recall**, **`1.67%` Redundancy**, **`0` vi phạm max-gap**.
3. **Lean 3-Stage VPG Cascade & `CrossModalVPGTransformer` (`K × M` Axial Cross-Modal + Motion Tokens + Coarse-to-Fine):**
   - Loại bỏ các lớp blend/heuristic chồng chéo gây nhiễu tín hiệu, thay bằng chuỗi gọn 3 tầng:
     - **Stage 1 (`< 2 ms`):** `_shortlist_3bb_candidates` nhân ma trận cosine chuẩn hóa L2 qua 3 backbone (`PE-Core-bigG-448`, `PE-Core-L-336`, `SigLIP2-SO400M-384`), tự động fallback về `OnlineMultiBackboneTextEncoder` (`SigLIP2-SO400M-384`) cho câu truy vấn mở (*open-vocabulary*).
     - **Stage 2 (`CrossModalVPGTransformer`):** Biểu diễn ma trận tương đồng từng sự kiện × từng frame (`K × M`), **Temporal Motion / Frame-Difference Tokens** (`d_fwd`, `d_bwd`, `d_2`, `accel`), **PR-DETR 6D Pairwise Relation Prior**, **HSCNet Paragraph Discourse FiLM**, **Dual-Pathway Continuous Boundary Head** kèm **PAVA Monotonic Start Projection**, chạy **Coarse-to-Fine 2-pass (`48f -> dense128 Top-5`)** ở mức `< 325 ms` trên RTX 3060 6GB.
     - **Stage 3 (Margin-Gated Weakest-Event VLM Storyboard & Boundary Refinement):** Chỉ kích hoạt `Qwen2.5-VL-3B-Instruct` 4-bit **NF4** ở ca có biên độ margin nhỏ (`~30–35%` truy vấn), dựng storyboard tập trung nhiều tile hơn cho **sự kiện yếu nhất** (`focus_weights`) để vừa tái xếp hạng video (`94.00%` Hit@1), vừa hỗ trợ tinh chỉnh biên `[start_sec, end_sec]` (`refine_event_chain_boundaries`) khi bật `--vlm-refine-weakest`.
4. **Chấm điểm cấu trúc hành động 3 trục cho VideoComp (`3-Axis Compositional Scorer`):**
   - Hợp nhất **Semi-Markov Order Margin + Center-of-Mass + Min-Clause + Coverage** để phân biệt các cặp phản chứng *Temporal Reordering*, *Action Replacement* và *Segment Mismatch*.
5. **Dual-Mode Workstation UI Chuẩn Thi Đấu VBS / AI Challenge HCMC:**
   - Giao diện Dark Slate OLED ([`src/videntra/api/ui_html.py`](src/videntra/api/ui_html.py)) hiển thị trực quan chuỗi phân đoạn màu `E1..EK` trên từng thẻ video, Modal Inspector cho phép nhảy thẳng tới đúng mốc thời gian từng sự kiện, chọn lưới `2×N`–`5×N`, ghim Shortlist và xuất CSV chuẩn **`AIC TRAKE`** / **`VBS CSV`**.

---

## 2. Kiến Trúc Pipeline (Lean 3-Stage VPG Cascade & Offline Store)

```mermaid
flowchart TB
    subgraph OFFLINE["Giai doan Offline — Giai ma, Trich xuat Dac trung & Split Lock (Zero Test Access)"]
        V["ActivityNet / YouCook2 Media (.mp4)"] --> SPLIT["Source-Group 40/40/20 Lock<br/>Zero Overlap by source_group_id"]
        V --> DEC["PyAV Presentation-Order Decoder<br/>0-based index, exact PTS * time_base"]
        DEC --> KF["HybridAdaptiveSampler<br/>hybrid_adaptive + 63-AC pHash"]
        KF --> VL["Visual-Language Backbones<br/>PE-Core-bigG-448, PE-Core-L-336,<br/>SigLIP2-SO400M-384 (48f &amp; dense128)"]
        KF --> MM["Bang chung Da phuong thuc<br/>Faster-Whisper ASR, RapidOCR, YOLOv8n"]
        VL --> STORE["Self-Contained Store<br/>data/datasets/&lt;id&gt;/ &amp; work/features/"]
        MM --> STORE
    end

    subgraph ONLINE["Giai doan Online — Lean 3-Stage VPG Cascade + Open-Vocab (RTX 3060 6GB < 1.5s)"]
        Q["Open-Vocab Multi-Event Query"] --> PARSE["decompose_query_event_chain<br/>+ AdaptiveQueryDecomposer (CUDA/Rule)"]
        PARSE --> ENC{"Clause Text Cache<br/>hay Open-Vocab?"}
        ENC -- "Co san trong Store" --> MB["3-Backbone Embeddings<br/>(PE-bigG + PE-L + Sig400)"]
        ENC -- "Truy van Moi / Unseen" --> OENC["OnlineMultiBackboneTextEncoder<br/>(SigLIP2-SO400M 1152-d CUDA FP16)"]
        MB --> S1["Stage 1: Vectorized Frame-Clause Cosine Shortlist<br/>Top-24 + FAISS 864d Safety Net (~2 ms)"]
        OENC --> S1
        S1 --> VPG1["Stage 2a: Batch CrossModalVPGTransformer 48f<br/>(+ Motion Tokens, PR-DETR Prior, PAVA)"]
        VPG1 --> C2F["Stage 2b: Coarse-to-Fine Top-5 -> dense128"]
        C2F --> GATE{"Margin &lt; Gate?"}
        GATE -- "Margin du lon (~65% ca de)" --> OUT["Tra ket qua &lt; 340 ms<br/>Videos + Spans E1..EK"]
        GATE -- "Margin nho (~35% ca kho)" --> VLM["Stage 3: Qwen2.5-VL-3B NF4 Rerank<br/>Weakest-Event Storyboard + Boundary Refine"]
        VLM --> OUT
    end
```

---

## 3. Phân Tải RTX 3060 6GB Local-First & Ngân Sách VRAM

Hệ thống chạy mặc định **Local-First** trên **CPU + `NVIDIA GeForce RTX 3060 Laptop GPU` (`6.144 MB` VRAM) + `32 GB` RAM**; tuân thủ nguyên tắc chạy tuần tự **1 model/pha** và giải phóng CUDA cache qua `unload()`:

| Thành phần | Định dạng / Cấu hình | Peak VRAM đo thực tế | Vai trò & Quy tắc Local RTX 3060 6GB |
| :--- | :--- | :---: | :--- |
| **Faiss + 3-BB Shortlist + PAVA** | NumPy Float32 / CPU | `0 MB` GPU | Nhân ma trận Frame-Clause cosine & xếp hạng `< 5 ms` |
| **`OnlineMultiBackboneTextEncoder`** (`SigLIP2-SO400M`) | Text tower `float16` CUDA | `~850 MiB` | Mã hóa live mọi truy vấn *open-vocabulary* (`58 ms`, `cos = 0.999999`) |
| **`CrossModalVPGTransformer` (`3 seeds`)** | Tensor `bfloat16/float32` | **`181.5–336.5 MiB`** | Định vị toàn chuỗi `K × M` + Coarse-to-Fine `48f->128f` (`81–323 ms`) |
| **Query Decomposer LLM** (`Qwen2.5-1.5B-Instruct`) | `float16` trên CUDA | `3,796.6 MB` *(Phase A)* | `VIDENTRA_LLM_ENABLED=auto` tự bật khi cần tách câu phức; CPU rules `< 1 ms` |
| **Stage-2 VLM Reranker** (`Qwen2.5-VL-3B-Instruct`) | `bitsandbytes` **4-bit NF4** (`bs=1`) | **`3,053.7 MiB`** *(alloc)* / `4,210 MiB` *(res)* | Chạy solo theo margin gate (`~30–35%` ca khó) + storyboard 2×4 & `unload()` |

---

## 4. Cấu Trúc Dự Án & Quy Tắc Zero Leakage `40/40/20`

Toàn bộ phân vùng tuân thủ [`docs/plans/full_chain_hit1_improvement_plan.md`](docs/plans/full_chain_hit1_improvement_plan.md), [`docs/architecture/repository_layout_guide.md`](docs/architecture/repository_layout_guide.md) và [`AGENTS.md`](AGENTS.md) — tách tuyệt đối theo `source_group_id` (`0` giao cặp split):

```text
VIDENTRA/
├── benchmark/                           # Báo cáo chính thức, Local RTX 3060 (`vpg_sota_v4_upgrade_results.*`) & `archive/`
├── configs/                             # Cấu hình Sampling & Asset Roots
├── data/
│   ├── datasets/                        # Gói dataset khép kín quản lý bởi `videntra dataset`
│   ├── processed/                       # Chỉ mục runtime: catalog/, visual_keyframes/, visual_clips/, text_evidence/
│   └── cache/                           # Cache runtime: query_embeddings/, query_plans/, calibration/
├── docs/                                # Kiến trúc, PROGRESS.md, FULL_CHAIN_UPGRADE_REPORT.md & nghiên cứu SOTA (`docs/research/`)
├── src/videntra/
│   ├── encoders/                        # siglip2.py (768d) & multibackbone_text.py (Online SigLIP2-SO400M 1152d)
│   ├── query/                           # decompose_query_event_chain, AdaptiveQueryDecomposer (llm.py, rules.py)
│   ├── sampling/ & timeline/            # HybridAdaptiveSampler (5 strategies), 0-based PTS ledger
│   ├── indexing/ & retrieval/           # Augmented 864d, unified_pipeline.py (Lean VPG Cascade), alignment.py (Semi-Markov/Soft DP)
│   ├── localization/                    # refine.py, span_grounder.py, vpg_transformer.py (CrossModalVPGTransformer + Motion/C2F)
│   ├── ranking/                         # vlm_reranker.py (3B NF4 + Weakest-Event Refinement), learned_ranker.py
│   ├── registry/ & evaluation/          # DatasetRegistryManager, MediaResolver, multievent_evaluator.py
│   └── api/ & cli.py                    # FastAPI REST (`/v1/search`, `/v1/exports` AIC TRAKE), Web Workstation UI & `videntra` CLI
├── scripts/                             # Train VPG (`train_vpg_transformer.py`), Benchmark E2E (`benchmark_local_unified.py`), Modal worker
└── tests/                               # Bộ kiểm thử unit/integration cô lập khỏi Ground Truth
```

---

## 5. Kết Quả Benchmark Chính Thức Của VIDENTRA

### 5.1. Benchmark End-to-End Local Unified Pipeline (`Tune 200q`, RTX 3060 6GB)

Đánh giá thực tế end-to-end trên **`220` video cục bộ** (`200` truy vấn ActivityNet Captions + `20` YouCook2 từ `tune_manifest.json`), chạy tuần tự trên **NVIDIA GeForce RTX 3060 Laptop GPU (6GB VRAM)** ([`benchmark/vpg_sota_v4_upgrade_results.md`](benchmark/vpg_sota_v4_upgrade_results.md), [`vpg_sota_v3_lean_cascade_results.md`](benchmark/vpg_sota_v3_lean_cascade_results.md)):

| Phương pháp | Video Hit@1 | MRR@20 | Full-Chain Hit@1 (`tIoU ≥ 0.5`) | `K=3` Hit@1 | `K≥4` Hit@1 | Per-Event `tIoU ≥ 0.5` | Latency Median / Mean (E2E) | Latency `p95 / p99` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pipeline Đầy Đủ Trước Nâng Cấp (`CrossEventSpanNet` & LightGBM 1-bb)** | 79.50% | 0.8701 | 22.00% (`44/200`) | 39.53% | 7.96% | 40.28% | 2,502.8 ms *(S1)* | — |
| **Cơ Chế PTS-Uniform Lưới 128 (`CrossEventSpanNet` & LightGBM 1-bb)** | 81.50% | 0.8798 | 23.50% (`47/200`) | 41.86% | 8.85% | 41.89% | 2,153.7 ms *(S1)* | — |
| **Gắn Solo `Qwen2.5-VL-3B NF4` Top-5 Lên Baseline 1-bb** | 90.00% | 0.9397 | 26.00% (`52/200`) | 47.67% | 9.73% | 48.68% | 2,450.7 ms *(VLM)* | — |
| **`CrossModalVPGTransformer` (`2.4K`) + Solo VLM Top-5** | 93.00% | 0.9575 | 26.00% (`52/200`) | **50.00%** | 7.96% | 52.13% | 3,988.0 ms | — |
| **`CrossModalVPGTransformer` (`9.2K` + PR-DETR + CCL) + Solo VLM Top-5 (Chưa Batch)** | 93.00% | 0.9567 | 28.00% (`56/200`) | 46.51% | 14.16% | 58.34% | 4,657.1 ms *(med)* | 5,901.8 / 6,810.7 ms |
| **Batch VPG (`9.2K`) + Calibrated VLM Margin Gate (`0.20`)** | 93.50% | 0.9592 | 28.00% (`56/200`) | 46.51% | 14.16% | **58.69%** | **281.9** / 1,108.8 ms | **2,795.4 / 3,179.8 ms** |
| **Lean 3-Stage VPG Cascade (`9.2K`, Stage-1+2 Chỉ 48f/128f Thích Ứng)** | 88.50% | 0.9320 | 28.50% (`57/200`) | 46.51% | 15.04% | 56.96% | 310.0 ms | 567.3 ms *(S1+2)* |
| **Lean 3-Stage VPG Cascade (`vpg_sota_v4` Motion + RL) + Coarse-to-Fine Top-5 (Không VLM)** | 88.50% | 0.9320 | 29.50% (`59/200`) | 47.67% | **15.93%** | 55.24% | 323.2 / 325.8 ms | **347.1 / 371.3 ms** |
| **Lean 3-Stage VPG Cascade (`vpg_sota_v4` + C2F Top-5) + Weakest-Event VLM Storyboard & Boundary Refine** | **94.00%** | **0.9632** | **30.50%** (`61/200`) | **50.00%** | **15.93%** | 58.34% | 336.4 / 1,339.0 ms | 2,866.0 / 3,885.9 ms |

- **Độ tin cậy E2E `< 5s`:** Toàn bộ hệ thống nâng cấp mới đều duy trì **`p99 = 3,885.9 ms` (`< 3.9s`)**, trong khi nâng **`Video Hit@1 = 94.00%` (`MRR@20 = 0.9632`)** và **`Full-Chain Hit@1 = 30.50%`** (`+2.50 pp` đến `+3.00 pp` so với mốc E2E trước đó) ở mức VRAM đỉnh **`3,053.7 MiB` alloc** trên RTX 3060 6GB.

### 5.2. Đối Chứng 3-Backbone Độc Lập (`Tune 400q` & `Valid-Confirm 400q`, `Test` & `fresh_test` Niêm Phong)

Đánh giá với câu truy vấn tách chuẩn từ manifest trên tập candidate **`1.066` videos (`Tune`)** / **`1.078` videos (`Valid-Confirm`)**, `48` / `128` frames `PTS × 3 backbones`:

| Phương pháp | Phân vùng | Video Hit@1 | Full-Chain Hit@1 (`tIoU ≥ 0.5`) | Given-Video Hit@1 | `K=3` Hit@1 | `K≥4` Hit@1 | Per-Event `tIoU ≥ 0.5` | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiGRU + LightGBM + K-Scaled Soft-Overlap DP** | `Tune` (`400q`) | — | 28.50% (`114/400`) | 32.75% | 46.52% | 11.96% | 52.43% | — |
| **CrossModalVPGTransformer (`2.4K` + GIRL-RL)** | `Tune` (`400q`) | 90.50% | 30.75% (`123/400`) | 33.75% | **51.34%** | 11.96% | 55.23% | **80.9 MiB** |
| **CrossModalVPGTransformer (`9.2K` + PR-DETR Prior + CCL, 48f)** | `Tune` (`400q`) | 90.25% | **33.25%** (`133/400`) | **36.75%** | **51.34%** | 16.75% | 59.25% | 92.0 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion Tokens + Multi-Res 48f)** | `Tune` (`400q`) | 91.50% | 33.00% (`132/400`) | 36.50% | 49.73% | 17.70% | 59.49% | 181.5 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion + Multi-Res + RL, 48f)** | `Tune` (`400q`) | 90.75% | 33.00% (`132/400`) | 36.50% | 49.20% | **18.18%** | 59.12% | 181.5 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion + Multi-Res + Coarse-to-Fine Top-5)** | `Tune` (`400q`) | 91.00% | 32.75% (`131/400`) | 36.00% | 49.20% | 17.70% | **59.67%** | 235.8 MiB |
| **Ensemble `vpg_sota_v3` + `vpg_sota_v4` + Coarse-to-Fine Top-5** | `Tune` (`400q`) | **91.75%** | 32.75% (`131/400`) | 36.25% | 49.73% | 17.22% | 59.61% | 281.8 MiB |
| **BiGRU + LightGBM + K-Scaled Soft-Overlap DP** | `Valid-Confirm` (`400q`) | — | 24.75% (`99/400`) | 27.00% | 35.50% | 12.89% | 49.06% | — |
| **CrossModalVPGTransformer (`2.4K` + GIRL-RL)** | `Valid-Confirm` (`400q`) | 92.25% | 26.25% (`105/400`) | 29.25% | 41.50% | 9.79% | 52.00% | **80.9 MiB** |
| **CrossModalVPGTransformer (`9.2K` + PR-DETR Prior + CCL, 48f)** | `Valid-Confirm` (`400q`) | **92.50%** | **30.75%** (`123/400`) | **34.00%** | **45.00%** | **15.46%** | **57.34%** | 83.9 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion + Multi-Res + RL, 48f)** | `Valid-Confirm` (`400q`) | 92.25% | 30.50% (`122/400`) | 33.50% | **45.00%** | 14.95% | 55.76% | 173.0 MiB |

### 5.3. ActivityNet Captions & VideoComp — Sealed Test (`Zero Leakage`, `seed = 20261124`)

Chi tiết lưu tại [benchmark/activitynet_videocomp_benchmark_results.md](benchmark/activitynet_videocomp_benchmark_results.md) và [`.json`](benchmark/activitynet_videocomp_benchmark_results.json):

#### A. ActivityNet Captions (`200` truy vấn đa sự kiện / `200` video niêm phong)

| Phương pháp | Full-Chain Hit@1 (`tIoU ≥ 0.5`) | Full-Chain Hit@5 | Given-Video Hit@1 | Video Recall@20 | Per-Event `tIoU ≥ 0.5` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Whole-Paragraph Global (`PE-bigG` + `PE-L` + `SigLIP2-400M`)** | 1.00% (`2/200`) | 1.00% | 1.00% | 100.00% | 14.11% |
| **Viterbi Forward DP (Baseline Cố Định Lưới)** | 0.50% (`1/200`) | 0.50% | 0.50% | 100.00% | 13.48% |
| **Independent Clause Contrast (Không DP Thứ Tự)** | 2.50% (`5/200`) | 3.00% | 3.00% | 100.00% | 27.58% |
| **Exact 2D Semi-Markov Segment DP + Order Margin** | 19.50% (`39/200`) | 22.00% | 22.50% | 100.00% | **42.19%** |
| **Exact 2D Semi-Markov DP + Tuned Clause Alignment & Length Penalty** | **24.50%** (`49/200`) | **26.00%** | **26.50%** | **100.00%** | 39.67% |

*(Theo độ dài chuỗi trên Sealed Test: `K=2` đạt `65.38%`, `K=3` đạt `32.05%`, `K≥4` đạt `7.29%`; bootstrap 95% CI vượt Global `+23.50 pp` `[+18.00, +29.50]`.)*

#### B. VideoComp (`628` cặp đối kháng = `350` ActivityNet-Comp + `278` YouCook2-Comp)

| Phương pháp | Miền dữ liệu | Temporal Reordering | Action Replacement | Segment Mismatch | `All` (Tích 3 loại) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Global Mean Cosine (`PE-bigG` + `PE-L` + `SigLIP2-400M`)** | Tổng hợp (`628` cặp) | 45.62% | 60.77% | 70.43% | 19.53% |
| **Viterbi Forward DP** | Tổng hợp (`628` cặp) | **71.89%** | **78.45%** | 79.13% | 44.63% |
| **3-Axis Compositional Scorer (Semi-Markov Order + CoM + Min-Clause + Coverage)** | **Tổng hợp (`628` cặp)** | **71.89%** | 77.90% | **85.65%** | **47.97%** |
| **3-Axis Compositional Scorer (Semi-Markov Order + CoM + Min-Clause + Coverage)** | `ActivityNet-Comp` (`350` cặp) | 61.86% | 73.00% | 81.06% | 36.61% |
| **3-Axis Compositional Scorer (Semi-Markov Order + CoM + Min-Clause + Coverage)** | `YouCook2-Comp` (`278` cặp) | **83.84%** | **83.95%** | **91.84%** | **64.64%** |

*(Bootstrap 95% CI vượt Global `+19.59 pp` `[+15.02, +24.09]` trên `300` source groups.)*

### 5.4. Benchmark 5 Chiến Lược Trích Xuất Keyframes (`Tier 2` & `Tier 3`)

| Phương pháp | T3 Hit@1 | T3 MRR | T3 Peak Cosine | T2 Rep Score | T2 Cut Recall | T2 Blank Rate | T2 Redundancy | Vi Phạm Max-Gap | Composite Score | Đủ ĐK Mặc Định |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phân mảnh Thích ứng Lai (`hybrid_adaptive` — Mặc định)** | 66.7% | 0.7932 | 0.1329 | 0.9266 | **100.0%** | 0.83% | **1.67%** | **0** | 0.62874 | **Có** |
| **Nhìn Trước Độ Sắc Nét (`sharpness_lookahead`)** | 66.7% | **0.7944** | **0.1334** | **0.9341** | **100.0%** | 0.83% | **1.53%** | **0** | **0.63053** | Có |
| **Đại Diện Cận Đỉnh Submodular (`shot_medoid_submodular`)** | 66.7% | 0.7913 | 0.1301 | 0.9129 | **100.0%** | 0.91% | **0.00%** | **0** | 0.62509 | Có |
| **Thích ứng Lai Phiên bản Cũ (`hybrid_legacy`)** | 61.1% | 0.7648 | 0.1334 | 0.9280 | 100.0% | 0.98% | 39.28% | 0 | 0.61622 | Có |
| **Lấy Mẫu Đều Theo Tỷ Lệ (`uniform_matched`)** | 77.8% | 0.8372 | 0.1318 | 0.9289 | 32.4% | 0.18% | 35.12% | 0 | 0.58135 | Không |
| **Lấy Mẫu Đều Cố Định Ngân Sách (`uniform_matched_budget`)** | 66.7% | 0.7927 | 0.1313 | 0.9313 | 44.0% | 0.02% | 33.17% | 0 | 0.57322 | Không |

---

## 6. So Sánh Với Các Hệ Thống Cuộc Thi (VBS 2024–2025 & AI Challenge HCMC)

Để định vị rõ hướng đi riêng của **VIDENTRA** so với các hệ thống đoạt giải hàng đầu tại **Video Browser Showdown (VBS 2024–2025)** và **AI Challenge HCMC (AIC)**, bảng dưới đây đối chiếu kiến trúc, thế mạnh và giới hạn của từng nhóm:

| Phương pháp / Hệ thống Cuộc thi | Thành tích & Nguồn công khai | Kiến trúc Cốt lõi | Thế mạnh Nổi bật | Hạn chế & Điểm khác biệt của VIDENTRA |
| :--- | :--- | :--- | :--- | :--- |
| **NII-UIT** *(UIT HCMC & NII Japan)* | **Vô địch VBS 2025**, nhóm top **AI Challenge HCMC** | LLM viết lại / mở rộng truy vấn + CLIP / OpenCLIP / BLIP-2 + Co-DETR object detection + Milvus Vector DB + UI lọc thời gian | Truy hồi frame đơn/cặp *Ad-hoc KIS* cực nhanh dưới sự điều khiển của chuyên gia con người; lọc đối tượng/OCR tốt | Tối ưu cho người điều khiển tay lọc sự kiện đơn; **chưa tự động định vị chặt chuỗi dài `K ≥ 4` sự kiện (`PTS`)** hay kiểm chứng thứ tự phản chứng |
| **VISIONE 5.0** *([`aimh-lab/visione`](https://github.com/aimh-lab/visione), ISTI-CNR)* | **Vô địch VBS 2024** | Hai nhánh Text-Image (CLIP/OpenCLIP) + chỉ mục đảo ngược Apache Lucene cho object/color/spatial + UI phân trang | Tìm kiếm tổ hợp từ khóa, màu sắc, vị trí vật thể 2D và duyệt hàng trăm kết quả mượt mà | Dựa nặng vào kỹ năng đặt truy vấn thủ công nhiều vòng; không có bộ giải đầu-cuối biên `tIoU` cho cả đoạn văn bản |
| **Vibro** *(HTW Berlin)* & **PraK Tool** *(Charles Univ.)* | **VBS 2024 Best Textual KIS (`Vibro`)** & **Best Visual KIS (`PraK Tool`)** | Truy vấn hình ảnh/văn bản kết hợp bản đồ lưới (*SOM / grid*) và lọc độ tương đồng lân cận | Xếp hạng trực quan để mắt người "quét" phát hiện khung hình đích trong vài giây | Thiết kế cho tác vụ *Interactive Known-Item Search*, không đánh giá *Full-Chain Autonomous Grounding* |
| **vitrivr** *(Univ. of Basel)* & **SOMHunter** *(SIRET)* | Các hệ thống chuẩn học thuật lâu đời tại **VBS** | Kiến trúc phân tán đa đặc trưng + Bayesian relevance feedback (*SOMHunter*) | Cơ chế phản hồi tương tác vòng lặp rất mạnh trên kho hàng nghìn giờ video | Tối ưu cho phiên tìm kiếm nhiều bước có người bấm phản hồi, độ chính xác vòng đơn (*single-shot*) không đánh trên chuỗi `K ≥ 4` |
| **Hệ thống HCMC Phổ biến (Hạng trung/thấp)** | Cộng đồng **AI Challenge HCMC** | Bi-encoder đơn (`CLIP-ViT-B` / `SigLIP`), ghép heuristic ASR/OCR rời rạc + FAISS thô | Cài đặt đơn giản, tốc độ phản hồi `< 500 ms` | Bị mờ tín hiệu khi ghép quá nhiều bộ lọc tay; không giải quyết thứ tự hành động (*after/before*), rơi mạnh khi câu dài `> 64 tokens` |
| **VIDENTRA** *(Dự án này)* | **`94.00%` Video Hit@1**, **`30.50%` E2E Full-Chain**, **`1.34s` mean** trên RTX 3060 6GB | **Lean 3-Stage VPG Cascade** (3-BB Shortlist + `CrossModalVPGTransformer` `K×M` Motion/C2F + Margin-Gated `Qwen2.5-VL-3B NF4` Boundary Refine) + **Online Open-Vocab `SigLIP2-400M`** + Dark OLED Web UI xuất `AIC TRAKE` / `VBS CSV` | Tự động khoanh biên `E1..EK` cho chuỗi dài `K ≥ 4`, kiểm chứng thứ tự nhân quả (**VideoComp `71.89%` Temporal Reordering**), giữ nguyên tốc độ UI phím tắt & export `AIC TRAKE` chuẩn thi đấu | Kho index multi-backbone 3 nhánh hiện khóa gọn cho bài toán nghiên cứu `40/40/20`; truy vấn *unseen* live tự động fallback qua `SigLIP2-SO400M` (`~58 ms`), chưa nối trực tiếp online encoder cho `PE-Core-bigG` vì giới hạn 6GB VRAM |

---

## 7. So Sánh Với Các Công Bố Khoa Học & Mã Nguồn Công Khai

> [!IMPORTANT]
> **Khác biệt giao thức đo (*Protocol Scope*) — Tránh so sánh khập khiễng:**
> 1. Các bài báo học thuật trên **ActivityNet Captions** dưới đây hầu hết đo ở thiết lập **Oracle Ground-Truth Video** (*đã biết trước video đúng*, chỉ khoanh biên **từng câu đơn lẻ** `R@0.5` hoặc trên từng đoạn video cho sẵn). Ngược lại, **VIDENTRA** thực hiện **End-to-End Corpus Retrieval + Full-Chain Multi-Event Grounding**: hệ thống phải tự tìm ra đúng video trong kho (`220`–`1.078` video) **và** dự đoán **toàn bộ `K` đoạn `[start, end]` đồng thời đạt `tIoU ≥ 0.5`** (`Full-Chain Hit@1`, khắt khe hơn gấp nhiều lần vì $p_{\text{chain}} \approx \prod_{k=1}^K p_k$). Chỉ số **Per-Event `tIoU ≥ 0.5`** của VIDENTRA (`58.34%`–`59.67%`) là thước đo gần nhất với `R@0.5` trên từng sự kiện (dù vẫn chịu thêm độ khó tìm nhầm video!).
> 2. Trên **VideoComp** ([`arXiv:2504.03970`](https://arxiv.org/abs/2504.03970)), bảng gốc báo **Binary Accuracy (%)** trung bình theo từng cặp loại, còn VIDENTRA báo thêm tích chặt cả 3 loại (**`All`**) trên tập niêm phong hoàn toàn *Zero-Shot* theo trọng số compositional không fine-tune trên VideoComp.

### 7.1. Trên Tập Dữ Liệu ActivityNet Captions

| Phương pháp / Công bố | Mã nguồn công khai | Thiết lập Đánh giá | Metric Gốc Công bố (`R@0.5` / `mIoU`) | Chỉ số VIDENTRA Tương ứng (Có Cả Truy Hồi Kho Video!) |
| :--- | :--- | :--- | :---: | :--- |
| **VTimeLLM** *(CVPR 2024)* | [`huangb23/VTimeLLM`](https://github.com/huangb23/VTimeLLM) | Oracle Video · Single-Event *Zero-Shot* | `R@0.3 = 44.0%`, **`R@0.5 = 27.8%`**, `R@0.7 = 14.3%` | **VIDENTRA Per-Event `tIoU≥0.5`: `58.34%` (E2E) / `59.67%` (`Tune 400q`)** |
| **HawkEye** *(2024)* | Công bố MLLM | Oracle Video · Single-Event | **`R@0.5 = 29.3%`** | —nt— (`+29.0`–`30.4 pp` ở mức từng sự kiện) |
| **TRACE** *(ICLR 2025)* | Công bố Causal Event LLM | Oracle Video · Single-Event *Zero-Shot* | **`R@0.5 = 37.7%`** | —nt— |
| **TimeChat** *(CVPR 2024)* | [`RenShuhuai-Andy/TimeChat`](https://github.com/RenShuhuai-Andy/TimeChat) | Oracle Video · Single-Event | `R@0.7 = 10.7%` | **VIDENTRA Full-Chain Hit@1 (Cả chuỗi K=2..8 + Tìm Video): `33.25%` (`Tune`) / `30.50%` (E2E)** |
| **SSRN** | Công bố Temporal Grounding | Oracle Video · Single-Event *Supervised* | **`R@0.5 = 54.5%`** | **VIDENTRA Per-Event `tIoU≥0.5`: `59.67%` (`Tune 400q`)** |
| **Time-R1** *(2025)* | [`xiaomi-research/time-r1`](https://github.com/xiaomi-research/time-r1) | Oracle Video · Single-Event (*Zero-Shot RL / Fine-Tuned RL*) | Zero-Shot RL `R@0.5 = 39.0%`; Fine-Tuned RL `R@0.3 = 73.3%`, **`R@0.5 = 55.6%`**, `R@0.7 = 34.0%` | **VIDENTRA Per-Event `tIoU≥0.5`: `59.67%`** (*đã gồm lỗi tìm video*; **RTX 3060 6GB** thay vì MLLM 7B) |
| **DepNet** *(AAAI 2021)* | [`75995038/DepNet`](https://github.com/75995038/DepNet) | Oracle Video · Paragraph Grounding (*VPG*) | **`R@0.5 = 55.91%`** | **VIDENTRA Per-Event `tIoU≥0.5`: `59.67%` (`Tune 400q`)**, `57.34%` (`Valid-Confirm`) |
| **PRVG** *(CVIU 2024)* | [`MCG-NJU/PRVG`](https://github.com/MCG-NJU/PRVG) | Oracle Video · Paragraph Grounding (*VPG*) | **`R@0.5 = 61.15%`**, `mIoU = 55.62%` | **VIDENTRA `K=3` Per-Event: `70.16%` (E2E `Tune 200q`)**, toàn tập `59.67%` (`Tune 400q`) |
| **SVPTR** *(CVPR 2022)* | Công bố Transformer VPG | Oracle Video · Paragraph Grounding (*VPG*) | **`R@0.5 = 61.70%`**, `mIoU = 55.91%` | —nt— |
| **HSCNet** *(CVPR 2023)* | Công bố Hierarchical VPG | Oracle Video · Paragraph Grounding (*VPG*) | **`R@0.5 = 66.57%`**, `mIoU = 59.71%` | **VIDENTRA** tích hợp tư tưởng HSCNet Paragraph Discourse + Motion Tokens + C2F chạy **End-to-End Retrieval + VLM 3B** trong `~1.34s` trên **6GB VRAM** |

### 7.2. Trên Tập Dữ Liệu VideoComp (`arXiv:2504.03970`, CVPR 2025)

| Phương pháp / Công bố | Nguồn | Thiết lập Huấn luyện | Binary Accuracy `ActivityNet-Comp` | Binary Accuracy `YouCook2-Comp` | Nhận xét đối chiếu |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **VidCLIP-base Zero-Shot** | [`google-deepmind/video_comp`](https://github.com/google-deepmind/video_comp) *(Table 2)* | Không fine-tune VideoComp | ~50.5% – 54.2% | ~62.8% – 63.9% | Mô hình nền khó phân biệt đảo thứ tự hành động (*gần mức ngẫu nhiên 50% trên AN-Comp*) |
| **VidCLIP-base Finetuned / `CompLoss`** | [`arXiv:2504.03970`](https://arxiv.org/abs/2504.03970) | Fine-tune / Compositional Loss trên VideoComp | 67.4% – 68.8% | 63.9% – 68.5% | Học tương phản cặp đối kháng chuyên biệt |
| **VidCLIP-base `CompPretrain + CompLoss`** | [`arXiv:2504.03970`](https://arxiv.org/abs/2504.03970) | Tiền huấn luyện + Fine-tune Compositional | **70.3%** | **69.5%** | Mốc tham chiếu SOTA fine-tuned cho cặp nhị phân |
| **VIDENTRA 3-Axis Compositional Scorer** *(Sealed Test)* | Dự án này *(Table 5.3B)* | **Zero-Shot** (chỉ dùng Semi-Markov Order DP + CoM + Coverage trên feature đóng băng) | **`61.86%` Order / `73.00%` Replace / `81.06%` Mismatch** (`All = 36.61%`) | **`83.84%` Order / `83.95%` Replace / `91.84%` Mismatch** (`All = 64.64%`) | Dù **không fine-tune trên VideoComp**, trung bình 3 trục trên `YouCook2-Comp` đạt **`86.54%`** (`Order = 83.84%`) và vượt hoàn toàn `Global Mean Cosine` (`45.62% -> 71.89%` Temporal Reordering tổng hợp) |

---

## 8. Cài Đặt, Vận Hành CLI, Web Workstation & Pipeline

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

### Khởi chạy Web Workstation (Live Open-Vocabulary + Lean VPG Cascade)
```powershell
.\.venv\Scripts\python.exe -B -m videntra doctor --strict
.\.venv\Scripts\python.exe -B -m videntra dataset verify
.\.venv\Scripts\python.exe -B -m pytest -q

# Mặc định tự nạp Champion vpg_sota_v3 + Coarse-to-Fine Top-5 + Online SigLIP2-SO400M Open-Vocab:
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --host 127.0.0.1 --port 8000

# Tùy chọn chạy với vpg_sota_v4 RL (mạnh cho chuỗi dài K>=4) & VLM Weakest-Event Boundary Refinement:
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --grounder-dir work/activitynet_videocomp_20261124/vpg_sota_v4/rl --coarse-to-fine-top-k 5 --vlm-refine-weakest --host 127.0.0.1 --port 8000
```

### Huấn luyện & Chạy Benchmark Local RTX 3060 6GB
```powershell
# Huấn luyện CrossModalVPGTransformer (+Motion Tokens + Multi-Res 48f<->128f + PR-DETR + CCL + RL)
.\.venv\Scripts\python.exe -B scripts/train_vpg_transformer.py --train-splits train_clean,train_clean_ext --cpu-buckets --out-dir work/activitynet_videocomp_20261124/vpg_sota_v4 --epochs 20 --batch-size 24 --bk-cap 160 --neg-every 6 --seeds 42,102,202 --use-relation-prior --use-motion-tokens --multi-res-128 --use-ccl --rl-posttrain --rl-epochs 5 --eval-split tune --top-k-rerank 8 --alpha-list 0.0,0.25,0.5 --beta-list 0.0,0.5,1.0

# Benchmark End-to-End Local trên Tune 200q (RTX 3060 6GB)
.\.venv\Scripts\python.exe -B scripts/benchmark_local_unified.py --skip-llm-chunking --rules-only-eval --grounder-dir work/activitynet_videocomp_20261124/vpg_sota_v4/rl --multibackbone-features-dir work/activitynet_videocomp_20261124/features/tune --multibackbone-dense128-dir work/activitynet_videocomp_20261124/features/tune_dense128 --lean-vpg-cascade --coarse-to-fine-top-k 5 --grounder-vpg-alpha 0.25 --grounder-vpg-rerank-weight 0.35 --run-vlm-slice 200 --vlm-margin-gate 0.32 --vlm-batch-size 1 --vlm-refine-weakest --out-json benchmark/vpg_sota_v4_upgrade_results.json --out-md benchmark/vpg_sota_v4_upgrade_results.md

# Pipeline Sealed Test ActivityNet Captions & VideoComp (Chấm đơn lần)
.\.venv\Scripts\python.exe -B scripts/run_activitynet_videocomp_pipeline.py eval-sealed-test
```

---

## 9. Tài Liệu Tham Khảo (References & Prior Work)

- **ActivityNet Captions** — Krishna, R., Hata, K., Ren, F., Fei-Fei, L., Niebles, J. C. *"Dense-Captioning Events in Videos"* (ICCV 2017 / [DenseVid](https://cs.stanford.edu/people/ranjaykrishna/densevid/)).
- **VideoComp** — Google DeepMind. *"VideoComp: Compositional Action & Temporal Order Understanding"* (CVPR 2025 / [arXiv:2504.03970](https://arxiv.org/abs/2504.03970) · [google-deepmind/video_comp](https://github.com/google-deepmind/video_comp)).
- **Video Browser Showdown (VBS) Systems** — **NII-UIT** (VBS 2025 Overall Winner); **VISIONE 5.0** ([`aimh-lab/visione`](https://github.com/aimh-lab/visione), VBS 2024 Winner); **Vibro**, **PraK Tool**, **diveXplore**, **VEAGLE**, **vitrivr**, **SOMHunter**.
- **Video Paragraph & Temporal Grounding Papers** — `DepNet` ([75995038/DepNet](https://github.com/75995038/DepNet), AAAI 2021), `SVPTR` (CVPR 2022), `HSCNet` (CVPR 2023), `PRVG` ([MCG-NJU/PRVG](https://github.com/MCG-NJU/PRVG), CVIU 2024), `VTimeLLM` ([huangb23/VTimeLLM](https://github.com/huangb23/VTimeLLM), CVPR 2024), `TimeChat` ([RenShuhuai-Andy/TimeChat](https://github.com/RenShuhuai-Andy/TimeChat), CVPR 2024), `TRACE` (ICLR 2025), `Time-R1` ([xiaomi-research/time-r1](https://github.com/xiaomi-research/time-r1)), `PR-DETR` (Pattern Recognition 2026), `CCL` (ICME 2025), `GIRL-DETR`, `TimeLens2`, `ABRR`.
- **Perception Encoder (`PE-Core`)** — Bolya, D., et al. *"Perception Encoder: The best visual embeddings are not at the output of the network"* (NeurIPS 2025 / [arXiv:2504.13181](https://arxiv.org/abs/2504.13181)).
- **SigLIP 2** — Tschannen, M., et al. *"SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features"* (2025 / [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384)).
- **VideoPrism** — Zhao, L., et al. *"VideoPrism: A Foundational Visual Encoder for Video Understanding"* (ICML 2024 / [arXiv:2402.13217](https://arxiv.org/abs/2402.13217)).
- **Qwen2.5-VL & Qwen2.5** — Alibaba Qwen Team ([Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) · [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)).
