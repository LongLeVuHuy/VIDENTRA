<div align="center">

# VIDENTRA

**Video Intelligence, Evidence & Temporal Retrieval Architecture**

*Hệ thống truy xuất và định vị chuỗi đa sự kiện trên video dài (**ActivityNet Captions**, **YouCook2** & **VideoComp**), chống rò rỉ dữ liệu theo `source_group_id`, tối ưu **Local-First cho RTX 3060 6GB VRAM** với tốc độ phản hồi dưới `1.5s` và khả năng tìm kiếm Open-Vocabulary trực tuyến.*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Video Hit@1](https://img.shields.io/badge/Video%20Hit%401-94.00%25%20(E2E%20Tune)-brightgreen)](benchmark/vpg_sota_v4_upgrade_results.md)
[![Full-Chain Hit@1](https://img.shields.io/badge/Full--Chain%20Hit%401-30.50%25%20E2E%20%7C%2034.00%25%203--BB-blue)](benchmark/vpg_chain_upgrade_ablation_20261203.md)
[![VideoComp All](https://img.shields.io/badge/VideoComp%20All-47.97%25%20(Sealed)-blueviolet)](benchmark/activitynet_videocomp_benchmark_results.json)
[![Latency RTX 3060](https://img.shields.io/badge/Latency%20RTX%203060-336ms%20med%20%7C%201.34s%20mean-success)](benchmark/vpg_sota_v4_upgrade_results.md)
[![Protocol](https://img.shields.io/badge/Protocol-40%2F40%2F20%20Zero%20Leakage-informational)](AGENTS.md)

</div>

---

> **Điểm nhấn VIDENTRA (Cập nhật Kiến trúc Lean 3-Stage VPG Cascade + Online Open-Vocabulary):**
> - **Hiệu năng End-to-End Local trên RTX 3060 6GB (`Tune 200q`):** Đạt **`94.00%` Video Hit@1 (`188/200`)**, **`0.9632` MRR@20**, **`30.50%` Full-Chain Hit@1 (`tIoU ≥ 0.5` đồng thời cho cả chuỗi)**, **`58.34%` Per-Event `tIoU ≥ 0.5`** (`70.16%` với `K=3`), tốc độ trung vị **`336.4 ms`** (trung bình **`1,339.0 ms`**, **`p95 = 2,866.0 ms`**, **`p99 = 3,885.9 ms`**, peak VRAM **`3,053.7 MiB`** alloc) với cấu hình **Lean 3-Stage VPG Cascade** + **Temporal Motion Tokens + Multi-Res (`48f <-> 128f`)** + **Coarse-to-Fine Top-5 (`48f -> 128f`)** + **Weakest-Event VLM Storyboard & Boundary Refinement (`Qwen2.5-VL-3B NF4`)**.
> - **Đối chứng 3-Backbone Độc Lập (`Tune 400q` & `Valid-Confirm 400q`):** **CrossModalVPGTransformer (`9.2K` + PR-DETR + CCL + Frozen-Grid 2D-IoU-Gated `g=0.20`, `48f`)** nâng Champion 3-BB lên **`34.00%` (`136/400`, `+3/-0`)** trên `Tune 400q` (`GV = 37.75%`) và **`31.00%` (`124/400`, `+1/-0`)** trên `Valid-Confirm 400q` (`VH@1 = 92.75%`, `K≥4: 31/194`, `p99 = 133.7 ms`, `286.7 MiB` VRAM). Kết hợp **Temporal Motion Tokens + Seed-Consensus `48f+128f`** đẩy chuỗi dài `K ≥ 4` trên `Tune 400q` lên **`20.10%` (`42/209`)** và `GV` lên **`151/400`**.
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

Hệ thống chạy mặc định **Local-First** trên **CPU + `NVIDIA GeForce RTX 3060 Laptop GPU` (`6.144 MB` VRAM) + `32 GB` RAM**. Ở chế độ **Co-Resident Serving (`videntra serve --backend unified`, mặc định `--preload-all`)**, hệ thống khởi tạo tức thì cổng HTTP cùng màn hình chờ `#startupOverlay` và nạp song song **`SigLIP2-SO400M` text (`float16` CUDA)** + **`CrossModalVPGTransformer` (`48f` & `128f` stores)** + **Query Chunking LLM (`4-bit NF4`)** + **VLM Reranker (`4-bit NF4`)** vào GPU (`4,827 / 6,144 MiB` VRAM), giữ tháp `SigLIP2-base` trên CPU (`32 GB` RAM) và phát kết quả lũy tiến qua SSE (`/v1/search/stream`) dưới `3.5s` E2E; các pipeline benchmark/offline vẫn giữ nguyên cơ chế tuần tự `1 model/pha` + `unload()`:

| Thành phần | Định dạng / Cấu hình | Peak VRAM đo thực tế | Vai trò & Quy tắc Local RTX 3060 6GB |
| :--- | :--- | :---: | :--- |
| **Faiss + 3-BB Shortlist + PAVA** | NumPy Float32 / CPU | `0 MB` GPU | Nhân ma trận Frame-Clause cosine & xếp hạng `< 50 ms` |
| **`OnlineMultiBackboneTextEncoder`** (`SigLIP2-SO400M`) | Text tower `float16` CUDA | `~850 MiB` *(độc lập)* | Mã hóa live mọi truy vấn *open-vocabulary* (`~58–223 ms` CUDA, cache RAM) |
| **`CrossModalVPGTransformer` (`3 seeds`)** | Tensor `bfloat16/float32` CUDA | **`181.5–336.5 MiB`** | Định vị toàn chuỗi `K × M` + Coarse-to-Fine `48f->128f` (`~239–721 ms` E2E sau preload `dense128`) |
| **Query Decomposer LLM** (`Qwen2.5-1.5B-Instruct`) | `bitsandbytes` **4-bit NF4** (`event-chunk-aligned-v2`, `sdpa`) | **`1,145.9 MiB`** *(cộng dồn NF4)* / `3,796.6 MB` *(FP16)* | Tự nạp sẵn cùng VLM ở `videntra serve`; bật `fast_sentence_bypass` (`< 5 ms`) cho câu có dấu chấm, LLM NF4 tách câu dài liền mạch |
| **Stage-2 VLM Reranker** (`Qwen2.5-VL-3B-Instruct`) | `bitsandbytes` **4-bit NF4** (`top_k=3`, `gate=0.32`, `max_pixels=256*28^2`, `sdpa`) | **`4,827 MiB`** *(tổng cộng dồn đầy đủ cả LLM + VLM + Sig400 + VPG trên `6,144 MiB`)* | Nạp sẵn qua `--preload-all` (`57.2s` boot); dựng storyboard đa luồng CPU + suy luận `~1.24–1.47s`, phát SSE tức thì trước khi rerank |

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
| **Lean 3-Stage VPG Cascade v3 + VLM** | 91.50% | 0.9482 | 27.50% (`55/200`) | 44.19% | 15.04% | 57.65% | 381.0 / 1,239.5 ms | 2,909.4 / 3,138.4 ms |
| **Lean 3-Stage VPG Cascade (`vpg_sota_v4` Motion + RL) + Coarse-to-Fine Top-5 (Không VLM)** | 88.50% | 0.9320 | 29.50% (`59/200`) | 47.67% | **15.93%** | 55.24% | 323.2 / 325.8 ms | **347.1 / 371.3 ms** |
| **Lean 3-Stage VPG Cascade (`vpg_sota_v4` + C2F Top-5) + Weakest-Event VLM Storyboard & Boundary Refine** | **94.00%** | **0.9632** | **30.50%** (`61/200`) | **50.00%** | **15.93%** | 58.34% | 336.4 / 1,339.0 ms | 2,866.0 / 3,885.9 ms |
| **Lean 3-Stage VPG Cascade (`Motion + RL + C2F Top-5`) + VLM Rerank (Tắt Refine Biên)** | **94.00%** | **0.9632** | **30.50%** (`61/200`) | **50.00%** | **15.93%** | **58.46%** | **336.2** / **1,204.8 ms** | **2,703.9 / 2,788.3 ms** |

Chạy lại trên cùng 200 truy vấn Tune cho kết quả v3 đúng 55 chuỗi và v4 đúng 61 chuỗi. V4 sửa được 10 ca và mất 4 ca. Chênh lệch +3,0 điểm phần trăm có khoảng tin cậy 95% [−0,5, +6,5] theo paired bootstrap trên 200 source groups. Chẩn đoán 127 ca đúng video/trượt chuỗi (`49` trượt 1 sự kiện, `78` trượt nhiều sự kiện, `0` sai thứ tự đơn thuần) cho thấy nguyên nhân chính là kéo dài sự kiện ngắn (`too_long = 85.7%`, `dur_ratio = 2.71×`), trong khi bước VLM chỉnh biên chỉ kích hoạt `4/200` ca (`0` ca đổi trượt→đạt) vì bỏ qua `186/200` ca do điểm `match` bão hòa gần `1.0`. Tắt bước chỉnh biên (hàng cuối bảng) giữ nguyên `61/200`, nhích `Per-Event` lên `58.46%` và cắt `p99` xuống **`2,788.3 ms`**. [Receipt chạy lại](benchmark/vpg_upgrade_audit_20261202.json) · [Receipt chẩn đoán & ablation](benchmark/vpg_overlength_debias_ablation_20261202.md)

### 5.2. Đối Chứng 3-Backbone Độc Lập (`Tune 400q` & `Valid-Confirm 400q`, `Test` & `fresh_test` Niêm Phong)

Đánh giá với `400` câu truy vấn tách chuẩn từ manifest trên **`400` video ActivityNet xếp hạng Stage 1** (trong kho feature store `1.066` items ở `Tune` / `1.078` items ở `Valid-Confirm`, cả hai đều có `400/400` video gallery đủ đặc trưng `full::<id>`), `48` / `128` frames `PTS × 3 backbones`:

| Phương pháp | Phân vùng | Video Hit@1 | Full-Chain Hit@1 (`tIoU ≥ 0.5`) | Given-Video Hit@1 | `K=3` Hit@1 | `K≥4` Hit@1 | Per-Event `tIoU ≥ 0.5` | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BiGRU + LightGBM + K-Scaled Soft-Overlap DP** | `Tune` (`400q`) | — | 28.50% (`114/400`) | 32.75% | 46.52% | 11.96% | 52.43% | — |
| **CrossModalVPGTransformer (`2.4K` + GIRL-RL)** | `Tune` (`400q`) | 90.50% | 30.75% (`123/400`) | 33.75% | **51.34%** | 11.96% | 55.23% | **80.9 MiB** |
| **CrossModalVPGTransformer (`9.2K` + PR-DETR Prior + CCL, 48f)** | `Tune` (`400q`) | 90.25% | 33.25% (`133/400`) | 36.75% | 51.34% | 16.75% | 59.25% | 92.0 MiB |
| **CrossModalVPGTransformer (`9.2K` + PR-DETR + Frozen-Grid 2D-IoU-Gated `g=0.20`, 48f)** | `Tune` (`400q`) | 90.00% | **34.00%** (`136/400`) | **37.75%** | **52.41%** | 17.22% | 59.25% | 286.9 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion Tokens + Multi-Res 48f)** | `Tune` (`400q`) | 91.50% | 33.00% (`132/400`) | 36.50% | 49.73% | 17.70% | 59.49% | 181.5 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion + Multi-Res + RL, 48f)** | `Tune` (`400q`) | 90.75% | 33.00% (`132/400`) | 36.50% | 49.20% | 18.18% | 59.12% | 181.5 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion + Multi-Res + Coarse-to-Fine Top-5)** | `Tune` (`400q`) | 91.00% | 32.75% (`131/400`) | 36.00% | 49.20% | 17.70% | **59.67%** | 235.8 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion + RL + Seed-Consensus `48f+128f`)** | `Tune` (`400q`) | 90.75% | 33.75% (`135/400`) | **37.75%** | 48.66% | **20.10%** | 59.06% | 235.8 MiB |
| **Ensemble `vpg_sota_v3` + `vpg_sota_v4` + Coarse-to-Fine Top-5** | `Tune` (`400q`) | **91.75%** | 32.75% (`131/400`) | 36.25% | 49.73% | 17.22% | 59.61% | 281.8 MiB |
| **BiGRU + LightGBM + K-Scaled Soft-Overlap DP** | `Valid-Confirm` (`400q`) | — | 24.75% (`99/400`) | 27.00% | 35.50% | 12.89% | 49.06% | — |
| **CrossModalVPGTransformer (`2.4K` + GIRL-RL)** | `Valid-Confirm` (`400q`) | 92.25% | 26.25% (`105/400`) | 29.25% | 41.50% | 9.79% | 52.00% | **80.9 MiB** |
| **CrossModalVPGTransformer (`9.2K` + PR-DETR Prior + CCL, 48f)** | `Valid-Confirm` (`400q`) | 92.50% | 30.75% (`123/400`) | 34.00% | **45.00%** | 15.46% | 57.34% | 83.9–210.0 MiB |
| **CrossModalVPGTransformer (`9.2K` + PR-DETR + Frozen-Grid 2D-IoU-Gated `g=0.20`, 48f)** | `Valid-Confirm` (`400q`) | **92.75%** | **31.00%** (`124/400`) | **34.25%** | **45.00%** | **15.98%** | **57.70%** | 286.7 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion + Multi-Res + RL, 48f)** | `Valid-Confirm` (`400q`) | 92.25% | 30.50% (`122/400`) | 33.50% | **45.00%** | 14.95% | 55.76% | 172.7–224.0 MiB |
| **CrossModalVPGTransformer (`9.2K` + Motion + Multi-Res + RL + Coarse-to-Fine Top-5)** | `Valid-Confirm` (`400q`) | 92.25% | 30.25% (`121/400`) | 33.50% | 44.00% | 15.46% | 56.82% | 235.8–352.0 MiB |
| **DMR-JRG (`X7J92/DMR-JRG`, C3D + GloVe huấn luyện sạch `9.2K` videos)** | `Valid-Confirm` (`400q`) | 0.50% | 0.00% (`0/400`) | 0.00% | 0.00% | 0.00% | 0.00% | 513.7–622.0 MiB |

*(Ghi chú Zero Leakage: Mở `Valid-Confirm 400q` đúng 1 lần cho ứng viên thắng `H2` (`Frozen-Grid 2D-IoU-Gated g=0.20`, `+3/-0` trên `Tune 400q` -> `+1/-0` trên `Valid-Confirm 400q`), nâng Champion 3-Backbone `48f` lên **`124/400` (`31,00%`)** với `0` ca vỡ mới; `Test` & `fresh_test` giữ niêm phong tuyệt đối. Xem [Báo cáo ablation 03/12/2026](benchmark/vpg_chain_upgrade_ablation_20261203.md), [Receipt chẩn đoán 02/12/2026](benchmark/vpg_overlength_debias_ablation_20261202.md) và [Đối chứng sạch DMR-JRG](benchmark/dmr_jrg_vs_videntra_comparison_20261202.md).)*

#### Sửa regression Event Routing, SSE Concurrency & Thử nghiệm Tune (`03/12/2026`)

| Phương pháp | Tập | Video Hit@1 | Full-Chain@1 | Grounded Video@1 | Per-Event IoU>=0.5 | K>=4 | VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Canonical Clauses + 3-Backbone Store (sau sửa routing)** | `Tune` (`200q`) | 86.00% | 28.00% (`56/200`) | 32.50% | 55.70% | 16.81% | 3988.8 MiB |
| **Canonical Clauses + SigLIP2 Online (sau sửa routing)** | `Tune` (`200q`) | 86.50% | 27.50% (`55/200`) | 33.50% | 53.85% | 15.93% | 3958.7 MiB |
| **Live QueryParser + SigLIP2 Online (sau sửa routing)** | `Tune` (`200q`) | 87.00% | 26.00% (`52/200`) | 31.50% | 52.36% | 17.70% | 3958.7 MiB |
| **Live Parser + Directed Relation Chain Scorer (`lambda_rel=0.05`)** | `Tune` (`200q`) | — | 25.00% (`50/200`, `-2`) | — | 51.09% | 15.93% (`18/113`) | 3595.6 MiB |
| **Champion Grounder 128-frame (tắt tinh chỉnh đơn sự kiện)** | `Tune` (`400q`) | 90.00% | **34.00%** (`136/400`) | **37.75%** | — | 17.22% | 286.9 MiB |
| **Champion Grounder 128-frame + Clause-Frame Boundary Refine** | `Tune` (`400q`) | 90.00% | 33.75% (`135/400`, `-1`) | 37.50% | — | 17.22% | 286.9 MiB |
| **Champion Grounder 128-frame + Anchor-Frame Boundary Refine** | `Tune` (`400q`) | 90.00% | 34.00% (`136/400`, `net=0`) | 37.75% | — | 17.22% | 286.9 MiB |

- **Kết luận Promotion Gate:** Không có biến thể mới nào vượt Champion `vpg_sota_v3_span2d` (`net > 0` không đạt), nên giữ nguyên Champion, **không** mở `Valid-Confirm` và tiếp tục niêm phong `Test` / `fresh_test`. Xem chi tiết cả 4 bản vá regression, benchmark SSE hàng đợi (`c=1/2/4`, hủy TCP thực và chặn quá tải `429`), kiểm toán 18 bộ EN/VI và số liệu đầy đủ tại [Báo cáo 03/12/2026](benchmark/event_routing_grounding_20261203.md).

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

NII-UIT thắng chung cuộc VBS 2025. VBS chấm kết quả của người dùng và công cụ trong một phiên thi có giới hạn thời gian. VIDENTRA đo một lần truy vấn tự động trên corpus local. Khả năng duyệt timeline và xuất `AIC TRAKE` giúp mô tả quy trình sử dụng VIDENTRA. Để xếp hạng với NII-UIT, VISIONE hoặc các đội HCMC, cần kết quả trên cùng bộ đề và quy tắc thi. [Kết quả chính thức VBS](https://videobrowsershowdown.org/hall-of-fame/) · [Mô tả kỳ thi 2025 của ban tổ chức](https://itec.aau.at/itec-organized-the-14th-international-video-retrieval-competition-and-scored-well/)

---

## 7. So Sánh Với Các Công Bố Khoa Học & Mã Nguồn Công Khai

### 7.1. Trên Tập Dữ Liệu ActivityNet Captions

Một truy vấn VIDENTRA được 1 điểm **Full-Chain Hit@1** khi video đứng đầu đúng, mỗi mệnh đề có span tương ứng đạt `tIoU ≥ 0.5`, và các cặp sự kiện có ràng buộc thời gian giữ đúng thứ tự. Sai một mệnh đề làm cả truy vấn được 0 điểm. **Per-Event** đếm từng mệnh đề đúng trên tổng số sự kiện, tính cả các truy vấn tìm nhầm video. Không thể suy ra tỉ lệ đúng cả chuỗi bằng cách nhân các tỉ lệ biên vì các lỗi trong cùng video có thể phụ thuộc nhau. [Evaluator](src/videntra/evaluation/multievent_evaluator.py)

| Phương pháp | Đầu vào và tập chấm | Đơn vị tính điểm |
| --- | --- | --- |
| VIDENTRA, v4 E2E | Đoạn văn, 200 truy vấn Tune, 220 video ứng viên | 61/200 truy vấn đúng cả chuỗi ở top-1. [Receipt](benchmark/vpg_sota_v4_upgrade_results.json) |
| HSCNet | Đoạn văn và video đã cho, ActivityNet Captions theo split của tác giả | HSCNet cùng lúc dùng ngữ cảnh nhiều câu. Bài báo chấm recall của từng câu, đạt 66.57% ở ngưỡng IoU 0.5. [HSCNet, Bảng 1](https://openaccess.thecvf.com/content/CVPR2023/papers/Tan_Hierarchical_Semantic_Correspondence_Networks_for_Video_Paragraph_Grounding_CVPR_2023_paper.pdf) |
| DMR-JRG | Tìm video bằng đoạn văn và định vị các sự kiện. Tác giả dùng ActivityNet Captions val2 để kiểm tra | Chấm từng câu ở top-10 và top-100 video. Đây là đối chứng gần về tác vụ. Để so độ chính xác toàn chuỗi, cần chấm dự đoán hai hệ trên cùng truy vấn, corpus và evaluator. [DMR-JRG, mục IV-A](https://arxiv.org/html/2411.17481v1) |

### 7.2. Trên Tập Dữ Liệu VideoComp

VideoComp cho một video cùng một mô tả đúng và một mô tả bị sửa. Chỉ số `Order`, `Replace`, `Mismatch` lần lượt đo khả năng phân biệt đảo thứ tự, thay hành động và ghép sai đoạn. Cột `All` yêu cầu chọn đúng cả ba loại. Bảng 2 của bài gốc đã báo đủ bốn chỉ số. Phân vùng niêm phong của VIDENTRA là phân vùng riêng, nên các hàng dưới đây chỉ mô tả kết quả theo từng giao thức. [VideoComp, Bảng 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Kim_VideoComp_Advancing_Fine-Grained_Compositional_and_Temporal_Alignment_in_Video-Text_Models_CVPR_2025_paper.pdf) · [Receipt VIDENTRA](benchmark/activitynet_videocomp_benchmark_results.md)

| Phương pháp | Phân vùng | Order | Replace | Mismatch | All |
| --- | --- | ---: | ---: | ---: | ---: |
| VidCLIP-base zero-shot | ActivityNet-Comp, bài gốc | 52.0% | 62.1% | 58.4% | 18.9% |
| VidCLIP CompPretrain + CompLoss | ActivityNet-Comp, bài gốc | 68.2% | 75.4% | 68.0% | 35.0% |
| VIDENTRA 3-Axis | ActivityNet-Comp, Test nội bộ | 61.86% | 73.00% | 81.06% | 36.61% |
| VidCLIP-base zero-shot | YouCook2-Comp, bài gốc | 50.5% | 62.8% | 67.4% | 21.4% |
| VidCLIP CompPretrain + CompLoss | YouCook2-Comp, bài gốc | 58.2% | 70.3% | 69.5% | 28.4% |
| VIDENTRA 3-Axis | YouCook2-Comp, Test nội bộ | 83.84% | 83.95% | 91.84% | 64.64% |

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

# Mặc định tự nạp nền (co-resident) Query Chunking LLM (Qwen2.5-1.5B NF4) + VLM Reranker (Qwen2.5-VL-3B NF4) + vpg_sota_v3_span2d (48f/128f) + Sig400 CUDA, kèm màn hình chờ, SSE streaming và hàng đợi hữu hạn dùng chung (1 lượt GPU/lần, trả 429 khi đầy):
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --host 127.0.0.1 --port 8000

# Tùy chọn khởi động nhanh không nạp sẵn VLM/LLM nền (chế độ tối giản CPU rules):
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --no-preload-all --rules-only --no-vlm-rerank --host 127.0.0.1 --port 8000

# Tùy chọn chạy với vpg_sota_v4 RL (mạnh cho chuỗi dài K>=4) + Seed-Consensus Multi-Scale Fusion 48f+128f:
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --grounder-dir work/activitynet_videocomp_20261124/vpg_sota_v4/rl --coarse-to-fine-top-k 5 --c2f-multiscale-fusion --llm-quant auto --host 127.0.0.1 --port 8000
```

### Huấn luyện & Chạy Benchmark Local RTX 3060 6GB
```powershell
# Huấn luyện CrossModalVPGTransformer (+Motion Tokens + Multi-Res 48f<->128f + PR-DETR + CCL + RL)
.\.venv\Scripts\python.exe -B scripts/train_vpg_transformer.py --train-splits train_clean,train_clean_ext --cpu-buckets --out-dir work/activitynet_videocomp_20261124/vpg_sota_v4 --epochs 20 --batch-size 24 --bk-cap 160 --neg-every 6 --seeds 42,102,202 --use-relation-prior --use-motion-tokens --multi-res-128 --use-ccl --rl-posttrain --rl-epochs 5 --eval-split tune --top-k-rerank 8 --alpha-list 0.0,0.25,0.5 --beta-list 0.0,0.5,1.0

# Huấn luyện riêng Frozen-Grid span2d_head từ Champion vpg_sota_v3 (chỉ tốn ~450 MiB VRAM)
.\.venv\Scripts\python.exe -B scripts/train_vpg_transformer.py --init-from-dir work/activitynet_videocomp_20261124/vpg_sota_v3 --out-dir work/activitynet_videocomp_20261124/vpg_sota_v3_span2d --train-span2d-only --epochs 10 --lr 1e-3 --cpu-buckets --eval-split tune

# Benchmark End-to-End Local trên Tune 200q (Cấu hình E2E RTX 3060 6GB chốt: 61/200, p99=2.79s)
.\.venv\Scripts\python.exe -B scripts/benchmark_local_unified.py --skip-llm-chunking --rules-only-eval --grounder-dir work/activitynet_videocomp_20261124/vpg_sota_v4/rl --multibackbone-features-dir work/activitynet_videocomp_20261124/features/tune --multibackbone-dense128-dir work/activitynet_videocomp_20261124/features/tune_dense128 --lean-vpg-cascade --coarse-to-fine-top-k 5 --grounder-vpg-alpha 0.25 --grounder-vpg-rerank-weight 0.35 --run-vlm-slice 200 --vlm-margin-gate 0.32 --vlm-batch-size 1 --out-json benchmark/vpg_sota_v4_upgrade_results.json --out-md benchmark/vpg_sota_v4_upgrade_results.md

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
