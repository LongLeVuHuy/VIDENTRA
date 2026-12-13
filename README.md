<div align="center">

# VIDENTRA

**Video Intelligence, Evidence & Temporal Retrieval Architecture**

*Hệ thống truy xuất và định vị chuỗi đa sự kiện trên video dài (**ActivityNet Captions**, **YouCook2** & **VideoComp**), chống rò rỉ dữ liệu theo `source_group_id`, tối ưu **Local-First cho GPU cục bộ ngân sách VRAM thấp** với tốc độ phản hồi dưới `1.5s` và khả năng tìm kiếm Open-Vocabulary trực tuyến.*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Video Hit@1](https://img.shields.io/badge/Video%20Hit%401-92.50%25%20VLM--Free%20%7C%2094.00%25%20VLM-brightgreen)](benchmark/vlm_free_reranking_and_translation_20261205.md)
[![Full-Chain Hit@1](https://img.shields.io/badge/Full--Chain%20Hit%401-29.00%25%20E2E%20%7C%2034.25%25%203--BB-blue)](benchmark/vlm_free_reranking_and_translation_20261205.md)
[![VideoComp All](https://img.shields.io/badge/VideoComp%20All-47.97%25%20(Sealed)-blueviolet)](benchmark/activitynet_videocomp_benchmark_results.json)
[![Latency Local GPU](https://img.shields.io/badge/Latency%20Local%20GPU-359ms%20med%20%7C%20437ms%20p99-success)](benchmark/vlm_free_reranking_and_translation_20261205.md)
[![Protocol](https://img.shields.io/badge/Protocol-40%2F40%2F20%20Zero%20Leakage-informational)](AGENTS.md)

</div>

[Kiểm toán cục bộ 13/12/2026 · Tune 200 câu](docs/audit/system_review_20261213.md) · [Kết quả và CI](benchmark/system_audit_20261213.json) · [Ca thử API](benchmark/system_smoke_20261213.json)

---

> **Điểm nhấn VIDENTRA (Kiến trúc Production Chốt — `Grounder v4 RL` + `LightGBM LambdaRank` + `Shared Qwen2.5-1.5B NF4 VI→EN`, VLM tắt mặc định):**
> - **VLM-Free Champion Mặc Định (`SigLIP2 + Multi-Backbone + LightGBM LambdaRank + Grounder vpg_sota_v4/rl`, `span2d=off`, VLM tắt):** Đạt **`92.50%` Video Hit@1 (`185/200`)**, **`99.00%` Hit@5**, **`0.9553` MRR@20**, **`0.9654` nDCG@10**, **`52.66%` E2E mIoU**, **`29.00%` Full-Chain Hit@1** (`56.73%` Per-Event `tIoU ≥ 0.5`) trên E2E `Tune 200q` cục bộ với độ trễ **trung vị `385.99 ms` (`p95 = 422.68 ms`, `p99 = 452.90 ms`)** và chỉ **`851.02 MiB` VRAM** (vượt cả tốc độ lẫn độ chính xác so với `v3_span2d`: `90.50%` Hit@1, `437.02 ms`).
> - **Đánh Giá Toàn Bộ Ground Truth (Read-Only, `1,199` queries / `4,877` events, kiểm chứng `SHA-256` 100%):** Trên **`Valid-Confirm 400q` Độc lập** đạt **`91.75%` R@1** (`99.50%` R@5, `55.37%` GV mIoU, `60.16%` GV R1@0.5); trên **`Test 399q` Niêm phong** đạt **`92.23%` R@1** (`65.45%` GV R1@0.5, `43.57%` GV R1@0.7, **`59.24%` GV mIoU**); khi gộp **toàn bộ 3 tập `1,199q`** đạt **`84.65%` R@1 / `97.16%` R@5 / `MedR = 1.0`** trên kho `1,000` GT videos (`220.1 ms`) và **`79.65%` R@1 / `96.16%` R@5** trên kho mở rộng `2,674` videos (`63.38%` GV R1@0.5, `57.62%` mIoU).
> - **Dịch Thuật `VI→EN`, Single-Pass API (`0.44 ms` pre-context), Phản Hồi Tức Thì (`~4 ms`), Clip-Only Playback & Export Đáp Án Chuẩn:** Tự động khôi phục dấu tiếng Việt không dấu bằng `hao0256/vit5-vietnamese-diacritics` (`MIT`, `0 MiB` VRAM trên CPU, nhận diện bigram chống nhầm tiếng Anh) và dịch Việt→Anh bằng **`Qwen2.5-1.5B-Instruct NF4` dùng chung với LLM Chunker** (`Apache-2.0`, `94.44%` trên `VI 18q`, **`0 MiB` VRAM cộng thêm**; dự phòng `Helsinki-NLP/opus-mt-vi-en` FP16 khi `--rules-only`/CPU), tinh chỉnh biên `K=1` (`refine_single_event_vpg_span`) kết hợp phủ **`220/220` (`100%`) `dense128`** cục bộ, **Rocchio/Bayesian Feedback (`~4 ms` E2E)** + **MMR Diversity** + khử trùng `video_id` (`diverse_video`), giao diện **nền trắng tối giản 4 cột**, phát chỉ đoạn clip H.264 (`/v1/media/{video_id}/clip`), chọn keyframe đỉnh điểm cao nhất và xuất CSV đúng chuẩn 2 cột **`video_id,frame_index`** (khử trùng 100 dòng, bảo toàn ID bắt đầu bằng `-`).

---

## Mục Lục

1. [Tính Mới & Đóng Góp Kiến Trúc](#1-tính-mới--đóng-góp-kiến-trúc)
2. [Kiến Trúc Pipeline (Lean 3-Stage VPG Cascade & Offline Store)](#2-kiến-trúc-pipeline-lean-3-stage-vpg-cascade--offline-store)
3. [Phân Tải Local-First & Ngân Sách VRAM](#3-phân-tải-local-first--ngân-sách-vram)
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
     - **Stage 1 (`< 2 ms` + N>5000 2-Level Prefilter):** `_shortlist_3bb_candidates` nhân ma trận cosine chuẩn hóa L2 qua 3 backbone (`PE-Core-bigG-448`, `PE-Core-L-336`, `SigLIP2-SO400M-384`) kèm Stage-1 2-level centroid pre-filter khi kho vượt `5,000` video (`Top-600`), tự động fallback về `OnlineMultiBackboneTextEncoder` (`siglip2_so400m_text_only` tách riêng tháp văn bản, nạp lạnh + encode `4.06s` nhanh gấp `2.91×`) cho câu truy vấn mở (*open-vocabulary*).
     - **Stage 2 (`CrossModalVPGTransformer` + Lexical Evidence):** Biểu diễn ma trận tương đồng từng sự kiện × từng frame (`K × M`), hỗ trợ đầy đủ cả truy vấn 1 sự kiện (`K >= 1`), **Temporal Motion / Frame-Difference Tokens** (`d_fwd`, `d_bwd`, `d_2`, `accel`), **PR-DETR 6D Pairwise Relation Prior**, **HSCNet Paragraph Discourse FiLM**, **Dual-Pathway Continuous Boundary Head** kèm **PAVA Monotonic Start Projection**, kết hợp tín hiệu `fts_ocr` / `fts_asr` / `E5` (lọc `IDF >= 1.50` + cổng Visual Consensus) và `OfflineVideoNarrations` (`2×2` `faithfulness >= 0.14`), chạy **Coarse-to-Fine 2-pass (`48f -> dense128 Top-5`)** ở mức `< 400 ms` trên GPU cục bộ (phủ `220/220` kho `dense128` cục bộ, kèm `refine_single_event_vpg_span` cho `K=1` và telemetry `coarse_to_fine_applied`).
     - **Stage 3 (Margin-Gated Weakest-Event VLM Storyboard & Boundary Refinement):** Chỉ kích hoạt `Qwen2.5-VL-3B-Instruct` 4-bit **NF4** ở ca có biên độ margin nhỏ (`~30–35%` truy vấn), dựng storyboard tập trung nhiều tile hơn cho **sự kiện yếu nhất** (`focus_weights`) để vừa tái xếp hạng video (`94.00%` Hit@1), vừa hỗ trợ tinh chỉnh biên `[start_sec, end_sec]` (`refine_event_chain_boundaries`) khi bật `--vlm-refine-weakest`.
4. **Chấm điểm cấu trúc hành động 3 trục cho VideoComp (`3-Axis Compositional Scorer`):**
   - Hợp nhất **Semi-Markov Order Margin + Center-of-Mass + Min-Clause + Coverage** để phân biệt các cặp phản chứng *Temporal Reordering*, *Action Replacement* và *Segment Mismatch*.
5. **Web Workstation Nền Trắng Tối Giản Chuẩn Thi Đấu VBS / AI Challenge HCMC (`Clip-Only + Peak Keyframe + Top-100`):**
   - Giao diện nền trắng sạch `#FFFFFF` / `#F8FAFC` ([`src/videntra/api/ui_html.py`](src/videntra/api/ui_html.py)) gom toàn bộ thao tác thi đấu vào 1 thanh lệnh sticky (`Tìm kiếm`, `Top: 100`, nút chính xanh lá **`Export Đáp Án (video_id, frame_index)`**) và thu gọn cấu hình phụ vào drawer `Tuỳ chọn`.
   - Hiển thị lưới keyframe `4` cột mặc định kèm thanh timeline `E1..EK`, phát mượt **chỉ đoạn video yêu cầu** chuẩn H.264 (`/v1/media/{video_id}/clip`, HTTP `206` Range), chọn **keyframe điểm cao nhất** làm đại diện xuất, và xuất file CSV đúng 2 cột `video_id,frame_index` tối đa 100 video duy nhất (bảo toàn YouTube ID bắt đầu bằng `-`).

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

    subgraph ONLINE["Giai doan Online — VLM-Free Champion v4 RL + LightGBM LambdaRank 1-BB + Open-Vocab (Local GPU ~373-394 ms)"]
        Q["Open-Vocab Multi-Event Query (VI/EN)"] --> TR["ViT5 Diacritics CPU + Shared Qwen2.5-1.5B NF4 / Opus-MT VI->EN<br/>Bypass 0 ms cho tieng Anh"]
        TR --> PARSE["Single-Pass API + AdaptiveQueryDecomposer<br/>+ Spatial/Order/Coverage Guard"]
        PARSE --> ENC{"Clause Text Cache<br/>hay Open-Vocab?"}
        ENC -- "Co san trong Store" --> MB["3-Backbone Embeddings<br/>(PE-bigG + PE-L + Sig400)"]
        ENC -- "Truy van Moi / Unseen" --> OENC["OnlineMultiBackboneTextEncoder<br/>(siglip2_so400m_text_only FP16)"]
        MB --> S1["Stage 1: Vectorized Shortlist + Centroid Prefilter<br/>Top-24 + FAISS 864d Safety Net (~2 ms)"]
        OENC --> S1
        S1 --> VPG1["Stage 2: Lean VPG Cascade (K>=1) + Lexical FTS5/E5<br/>48f + C2F dense128 (220/220) Top-5 + K=1 Span Refine"]
        VPG1 --> LGBM["Stage 3 (0 ms GPU): LightGBM LambdaRank (1-BB / 3-BB)<br/>Hubness CSLS/DIS + Temporal DP + Sinkhorn OT"]
        LGBM --> OUT["Tra ket qua ~373 ms (diverse_video dedup)<br/>Top-100 Videos + Clip-Only H.264 + CSV video_id,frame_index"]
    end
```

---

## 3. Phân Tải Local-First & Ngân Sách VRAM

Hệ thống chạy mặc định **Local-First** trên **CPU + GPU cục bộ ngân sách VRAM thấp**. Ở chế độ **Co-Resident Serving (`videntra serve --backend unified`, mặc định `--preload-all`)**, hệ thống khởi tạo tức thì cổng HTTP cùng màn hình chờ `#startupOverlay` và nạp song song **`SigLIP2-SO400M` text (`float16` CUDA)** + **`CrossModalVPGTransformer` (`48f` & `128f` stores)** + **Query Chunking LLM (`4-bit NF4`, dùng chung luôn cho dịch `VI→EN`)** + tùy chọn **VLM Reranker (`4-bit NF4`)** vào GPU (`3,313–3,505 MiB` VRAM ở cấu hình mặc định không VLM, hoặc `~4,827 MiB` khi bật thêm VLM Reranker), giữ tháp `SigLIP2-base` trên CPU và phát kết quả lũy tiến qua SSE (`/v1/search/stream`); các pipeline benchmark/offline vẫn giữ nguyên cơ chế tuần tự `1 model/pha` + `unload()`:

| Thành phần | Định dạng / Cấu hình | Peak VRAM đo thực tế | Vai trò & Quy tắc Local-First |
| :--- | :--- | :---: | :--- |
| **Faiss + 3-BB Shortlist + PAVA** | NumPy Float32 / CPU | `0 MB` GPU | Nhân ma trận Frame-Clause cosine & xếp hạng `< 50 ms` |
| **`OnlineMultiBackboneTextEncoder`** (`siglip2_so400m_text_only`) | Text tower `float16` CUDA | `~850 MiB` *(độc lập)* | Checkpoint text-only `2,732.8 MB` (`0` warning, `cos=1.000000`), nạp lạnh + encode `4,055.8 ms` *(trước: `11,810.4 ms`)* |
| **`CrossModalVPGTransformer` (`3 seeds`)** | Tensor `bfloat16/float32` CUDA | **`181.5–336.5 MiB`** | Định vị toàn chuỗi `K >= 1` + Coarse-to-Fine `48f->128f` (`220/220` phủ `100%`, `refine_single_event_vpg_span` cho `K=1`, `~373–394 ms` median) |
| **Query Decomposer LLM** (`Qwen2.5-1.5B-Instruct`) | `bitsandbytes` **4-bit NF4** (`event-chunk-aligned-v2`, `sdpa`) | **`1,145.9 MiB`** *(cộng dồn NF4)* / `3,796.6 MB` *(FP16)* | Tự nạp sẵn ở `videntra serve`; Single-Clause Guard (`<= 22` từ), Spatial-Preposition Guard (`"under"`), đồng bộ `"after"`/`"while"`, Content-Token Coverage Guard (`>= 0.82`) |
| **LightGBM LambdaRank (`1-BB` & `3-BB`) + Hubness** | CPU NumPy / LightGBM | **`0 MiB` GPU** | Tách riêng `lgbm_lambdarank_1bb.txt` cho truy vấn open-vocab `1-BB` (`90.50%` trên `Tune 200q`), tái xếp hạng `< 1 ms` |
| **Dịch thuật Truy vấn `VI→EN` & Khôi phục dấu** (`ViT5` + Shared `Qwen2.5-1.5B NF4` / `Opus-MT` fallback) | CPU (`ViT5`) + Dùng chung `Qwen2.5-1.5B NF4` (`Opus-MT` dự phòng `--rules-only`) | **`0 MiB` thêm** *(dùng chung LLM; `151.49 MiB` nếu dùng `Opus-MT` độc lập)* | Tự động khôi phục dấu tiếng Việt không dấu trên CPU theo bigram (`0` false positive tiếng Anh), dịch ngữ cảnh tự nhiên và bỏ qua `0 ms` cho câu tiếng Anh |
| **Stage-2 VLM Reranker (Tùy chọn `--vlm-rerank`)** (`Qwen2.5-VL-3B-Instruct`) | `bitsandbytes` **4-bit NF4** (`top_k=3`, `gate=0.32`, `sdpa`) | **`~3.5 GiB` bổ sung** | Tắt mặc định (`vlm_enabled=False`); tổng VRAM preload mặc định khi không VLM (gồm LLM 1.5B + shared VI→EN + Sig400 + VPG `48f/128f`) chỉ **`3,313–3,505 MiB`** (`851 MiB` khi `--rules-only`) |

---

## 4. Cấu Trúc Dự Án & Quy Tắc Zero Leakage `40/40/20`

Toàn bộ phân vùng tuân thủ [`docs/plans/full_chain_hit1_improvement_plan.md`](docs/plans/full_chain_hit1_improvement_plan.md), [`docs/architecture/repository_layout_guide.md`](docs/architecture/repository_layout_guide.md) và [`AGENTS.md`](AGENTS.md) — tách tuyệt đối theo `source_group_id` (`0` giao cặp split):

```text
VIDENTRA/
├── benchmark/                           # Báo cáo chính thức, Local GPU (`vpg_sota_v4_upgrade_results.*`) & `archive/`
├── configs/                             # Cấu hình Sampling & Asset Roots
├── data/
│   ├── datasets/                        # Gói dataset khép kín quản lý bởi `videntra dataset`
│   ├── processed/                       # Chỉ mục runtime: catalog/, visual_keyframes/, visual_clips/, text_evidence/
│   └── cache/                           # Cache runtime: query_embeddings/, query_plans/, calibration/
├── docs/                                # Kiến trúc, PROGRESS.md, FULL_CHAIN_UPGRADE_REPORT.md & nghiên cứu SOTA (`docs/research/`)
├── src/videntra/
│   ├── encoders/                        # siglip2.py (768d) & multibackbone_text.py (Online SigLIP2-SO400M 1152d)
│   ├── query/                           # decompose_query_event_chain, translator.py (ViT5 + Shared Qwen2.5-1.5B / Opus-MT VI->EN), AdaptiveQueryDecomposer
│   ├── sampling/ & timeline/            # HybridAdaptiveSampler (5 strategies), 0-based PTS ledger
│   ├── indexing/ & retrieval/           # Augmented 864d, unified_pipeline.py (V4-RL Cascade + Peak Keyframe), alignment.py
│   ├── localization/                    # refine.py, span_grounder.py, vpg_transformer.py (CrossModalVPGTransformer v4/rl + C2F)
│   ├── ranking/                         # fast_reranker.py (LightGBM LambdaRank/Hubness/OT), relevance_feedback.py (Rocchio/MMR), vlm_reranker.py
│   ├── registry/ & evaluation/          # DatasetRegistryManager, MediaResolver, multievent_evaluator.py
│   └── api/ & cli.py                    # FastAPI REST (`/v1/search`, `/v1/media/.../clip`, `/v1/exports`), White UI & `videntra` CLI
├── scripts/                             # Train VPG/LGBM, Benchmark E2E, `backfill_local_dense128.py`, `eval_full_groundtruth_comparison.py`, Modal worker
└── tests/                               # Bộ kiểm thử unit/integration cô lập khỏi Ground Truth
```

---

## 5. Kết Quả Benchmark Chính Thức Của VIDENTRA

### 5.1. Benchmark End-to-End Local Unified Pipeline (`Tune 200q`)

Đánh giá thực tế end-to-end trên **`220` video cục bộ** (`200` truy vấn ActivityNet Captions + `20` YouCook2 từ `tune_manifest.json`), chạy tuần tự trên **GPU cục bộ** ([`benchmark/vpg_sota_v4_upgrade_results.md`](benchmark/vpg_sota_v4_upgrade_results.md), [`vpg_sota_v3_lean_cascade_results.md`](benchmark/vpg_sota_v3_lean_cascade_results.md)):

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

- **Kết luận Promotion Gate:** Không có biến thể biên nào vượt Champion `vpg_sota_v3_span2d`. Xem chi tiết 4 bản vá regression, hàng đợi SSE và kiểm toán tại [Báo cáo 03/12/2026](benchmark/event_routing_grounding_20261203.md).

### 5.3. Benchmark VLM-Free Reranking, Phản Hồi Tương Tác & Dịch Thuật `VI→EN` (`05/12/2026`)

Loại bỏ bước VLM trực tuyến giúp giữ độ trễ ổn định dưới `440 ms` ở `p99` trên GPU cục bộ trong khi vẫn đẩy video đúng lên Top-1 nhờ khử hubness không đối xứng, tối ưu thứ tự/vận chuyển tối ưu và học xếp hạng theo danh sách (`train_clean` Zero Leakage). Chi tiết đầy đủ tại [Báo cáo 05/12/2026](benchmark/vlm_free_reranking_and_translation_20261205.md):

| Phương pháp | Phân vùng | Video Hit@1 | Hit@5 | MRR@20 | Full-Chain@1 | Độ trễ Median / `p99` | Ghi chú & CI 95% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline không VLM (3-Backbone thô + VPG z-score)** | `Tune` (`200q` pool) | 89.00% | 98.50% | 0.9360 | 28.00% | 181.3 / — ms | Điểm chuẩn so sánh cùng pool 24 |
| **Khử Hubness (CSLS/DIS) + Cross-Modal Pooling (`X-Pool` & `Spaced-Top2`)** | `Tune` (`200q` pool) | 89.00% | 99.00% | 0.9371 | 28.00% | 181.2 / — ms | `Hit@10 = 100.0%` |
| **Quy hoạch động Thứ tự Thời gian + Vận chuyển Tối ưu (`Sinkhorn Partial OT`)** | `Tune` (`200q` pool) | 91.00% | 99.00% | 0.9470 | 28.50% | 181.4 / — ms | `+2.00%` so với baseline |
| **Tổng hợp Không Huấn Luyện (Hubness + Quy hoạch động + Sinkhorn OT + Độ tự tin VPG)** | `Tune` (`200q` pool) | 90.50% | 99.00% | 0.9458 | 28.00% | 181.4 / — ms | Dự phòng tự động cho truy vấn 1-backbone |
| **Tổng hợp Không Huấn Luyện + Mô tả VLM Ngoại tuyến (`0 ms` VLM trực tuyến)** | `Tune` (`200q` pool) | 92.00% | **99.50%** | 0.9513 | **29.50%** | 181.3 / — ms | Chỉ mục FTS5 + dense trên 220 video |
| **LightGBM LambdaRank 31 đặc trưng (Không VLM — Champion)** | `Tune` (`200q` pool) | **93.00%** | 99.00% | **0.9580** | 29.00% | 181.8 / — ms | `+4.00%`, CI `[+1.00%, +7.50%]` |
| **Pipeline Production Hoàn Chỉnh: Baseline không VLM** | `Tune` (`200q` E2E) | 88.00% | 99.00% | 0.9286 | 28.50% | 1,126.0 / 2,234.9 ms | Trước khi tích hợp xếp hạng mới |
| **Pipeline Production Hoàn Chỉnh: LightGBM LambdaRank (Không VLM — Champion)** | `Tune` (`200q` E2E) | **92.50%** | **99.00%** | **0.9553** | **29.00%** | **359.0 / 437.3 ms** | **`+4.50%`**, VRAM **`851.0 MiB`** |
| **Baseline không VLM (Kho 3-Backbone độc lập)** | `Tune` (`400q`) | 78.25% | 97.25% | 0.8666 | 30.75% | — | Kho 400 video khó |
| **Tổng hợp Không Huấn Luyện (Kho 3-Backbone độc lập)** | `Tune` (`400q`) | 80.25% | 98.00% | 0.8845 | 31.25% | — | `+2.00%` không cần huấn luyện |
| **LightGBM LambdaRank 31 đặc trưng (Kho 3-Backbone — Champion)** | `Tune` (`400q`) | **86.25%** | **98.50%** | **0.9149** | **34.25%** | — | **`+8.00%`**, CI `[+5.00%, +11.00%]` |
| **Baseline không VLM (Single-Shot Chống Rò Rỉ)** | `Valid-Confirm` (`400q`) | 81.25% | 98.00% | 0.8824 | **30.50%** | — | Mở duy nhất 1 lần |
| **LightGBM LambdaRank 31 đặc trưng (Single-Shot Champion)** | `Valid-Confirm` (`400q`) | **85.50%** | **99.00%** | **0.9129** | 30.25% | — | **`+4.25%`**, CI `[+1.50%, +7.00%]` |
| **Dịch Truy vấn Tiếng Việt `Helsinki-NLP Opus-MT VI→EN` (CUDA FP16 — Dự phòng `--rules-only`)** | `Tune VI` (`18q`) | **88.89%** | 88.89% | **0.8974** | 5.56% | 461.2 ms *(cache `0 ms`)* | **`16/18`** khớp EN, `151.5 MiB` VRAM (`Apache-2.0`) |
| **Dịch Truy vấn Tiếng Việt `Qwen2.5-1.5B-Instruct NF4` (Mặc định dùng chung LLM Chunker)** | `Tune VI` (`18q`) | **94.44%** | **100.00%** | **0.9556** | 5.56% | 2,990.9 ms *(độc lập)* | `17/18` khớp EN, `0 MiB` thêm khi share LLM (`1,201.6 MiB` độc lập, `Apache-2.0`) |
| **Dịch Truy vấn Tiếng Việt `VinAI Translate v2` (Tùy chọn)** | `Tune VI` (`18q`) | 83.33% | 94.44% | 0.8968 | 5.56% | 817.4 ms | `834.3 MiB` VRAM (`AGPL-3.0`) |
| **Phản Hồi Tương Tác Rocchio/Bayesian (`+ Giống` / `− Loại`) & MMR** | `Tune` (`19` ca Hạng 2–5) | **100.0%** *(pos+neg)* / **73.7%** *(chỉ loại)* | — | — | — | **1.03–1.4 ms** | Tái xếp hạng tức thì trên CPU |

#### B. Đo Lại E2E Sau Sửa Export/Clip Playback & Đánh Giá Toàn Bộ 1,199 Queries Ground Truth (Read-Only, `05/12/2026`)

Đo trực tiếp trên **GPU cục bộ** với kiểm chứng `SHA-256` cả 5 split manifests trước và sau giữ nguyên 100% ([`e2e_latency_accuracy_tiou_20261205.md`](benchmark/e2e_latency_accuracy_tiou_20261205.md) · [`full_groundtruth_and_sota_comparison_20261205.md`](benchmark/full_groundtruth_and_sota_comparison_20261205.md)):

| Phương pháp | Phân vùng / Kho | Video R@1 | Video R@5 | MedR | E2E mIoU | Given-Video mIoU | GV R1@0.5 | GV R1@0.7 | Full-Chain Hit@1 | Latency Median (`p95`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SigLIP2 + 3-BB + LightGBM LambdaRank + Grounder v3 Span2D** | `Tune` (`200q` E2E, `220` videos) | 90.50% | 98.50% | 1.0 | 52.22% | **57.00%** | 61.80% | 42.23% | 27.00% | 437.02 (`491.45`) ms |
| **SigLIP2 + 3-BB + LightGBM LambdaRank + Grounder v4 RL (Mặc định Serve)** | `Tune` (`200q` E2E, `220` videos) | **92.50%** | **99.00%** | 1.0 | **52.66%** | 56.55% | 60.99% | 40.51% | **29.00%** | **385.99** (`422.68`) ms |
| **VIDENTRA Champion (`v4/rl` + LightGBM LambdaRank)** | `Tune` (`400q` / `1,066` gal) | 89.50% / 87.00% | 99.50% / 98.75% | 1.0 | 53.10% / 51.38% | 58.43% | 64.78% | 42.94% | 32.50% / 33.00% | 164.00 / 222.74 ms |
| **VIDENTRA Champion (`v4/rl` + LightGBM LambdaRank)** | `Valid-Confirm Độc lập` (`400q` / `1,078` gal) | **91.75%** / 88.25% | **99.50%** / 98.75% | 1.0 | 51.39% / 49.38% | 55.37% | 60.16% | 39.01% | 31.25% / 30.50% | 168.75 / 222.43 ms |
| **VIDENTRA Champion (`v4/rl` + LightGBM LambdaRank)** | `Test Niêm phong` (`399q` / `530` gal) | **92.23%** / 86.22% | **99.50%** / 99.25% | 1.0 | **55.70%** / 52.44% | **59.24%** | **65.45%** | **43.57%** | **35.59%** / 33.58% | 154.12 / 181.21 ms |
| **VIDENTRA Champion — Toàn Bộ 3 Tập Gộp (`1,199q` / `4,877` events)** | Kho `1,000` GT / `2,674` videos | **84.65%** / **79.65%** | **97.16%** / **96.16%** | **1.0** | 49.93% / 47.10% | **57.62%** | **63.38%** | **41.77%** | 29.77% / 28.52% | 220.10 / 374.18 ms |

#### C. Khắc Phục Toàn Diện 9 Vấn Đề P0–P2, Open-Vocab `1-BB` & Kiểm Chứng 18 Truy Vấn Mới (`05/12/2026`)

| Phương pháp | Tập kiểm thử | Video Hit@1 | Video Hit@5 | Recall@20 | MRR@20 | Grounded Video Hit@1 | Full-Chain@1 (IoU>=0.5) | Per-Event tIoU>=0.5 | Độ trễ / Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Kiểm chứng Không Hồi Quy (`vpg_sota_v4/rl`)** | `Tune 200q` (3-BB) | 89.50% | 99.00% | 99.50% | 0.9353 | **32.00%** | **28.50%** | 55.01% | **373.4 ms** median |
| **Mô hình VPG thêm W1 Temporal IoU Reward (`vpg_sota_v4_w1`)** | `Tune 200q` (3-BB) | **90.50%** | 99.00% | 99.50% | — | — | 28.00% | **55.81%** | Giữ `vpg_sota_v4/rl` làm mặc định |
| **Bộ tái xếp hạng LightGBM `1-BB` (`lgbm_lambdarank_1bb.txt`)** | `Tune 200q` (Open-Vocab `Sig400`) | **90.50%** | — | — | — | — | — | — | Mặc định mới cho luồng open-vocab `1-BB` |
| **Bộ tái xếp hạng LightGBM `1-BB` + `CrossSpaceTextProjector`** | `Tune 200q` (Open-Vocab `Sig400`) | 88.50% | — | — | — | — | — | — | Giữ `enable_projector=False` (opt-in) |
| **Hệ thống Hoàn Chỉnh Sau Sửa 9 Lỗi (Local GPU)** | **18 Truy Vấn Mới (VI/EN/Không dấu/OCR)** | **83.33%** (`15/18`) | **94.44%** (`17/18`) | **100.0%** (`18/18`) | **0.8812** | — | — | Mean tIoU **0.372** (`n=39`) | `1,678.3 ms` median · Unique Top-5: `18/18` · Peak VRAM `3,323.8 MiB` |

> **Các cải tiến cốt lõi đã xác minh qua unit/integration tests & `videntra doctor --strict`:**
> - **Sửa lỗi Runtime & Cascade:** Vá lỗi `AxisError` khi preload tại `videntra serve`, khử trùng tuyệt đối `video_id` ở chế độ `diverse_video`, bật Lean VPG Cascade cho cả truy vấn đơn sự kiện (`K >= 1`), và bổ sung Stage-1 centroid pre-filter cho kho `N > 5,000` video.
> - **Hợp nhất Bằng Chứng & Chất Lượng Dữ Liệu:** Gắn `fts_ocr`/`fts_asr`/`E5` vào Lean VPG Cascade với ngưỡng `IDF >= 1.50` + cổng Visual Consensus; chuẩn hóa `normalize_ocr_text_for_index` (`5,655` dòng); tái tạo `220/220` `OfflineVideoNarrations` dạng lưới `2×2` kèm cổng `faithfulness >= 0.14`; vá lỗi ASR lệch script bằng `FasterWhisperTranscriber`.
> - **Ngôn ngữ & Query Parsing:** Tự động khôi phục dấu tiếng Việt không dấu (`vit5-vietnamese-diacritics` CPU) + chống lặp từ `Opus-MT`; thêm Coverage Guard (`>= 0.82`), luật `"A after B1 and B2"` và sửa regex để không nhận nhầm `"inside"`.
> - **Tốc Độ Nạp & Bộ Kiểm Thử:** Tách `models/siglip2_so400m_text_only` giảm dung lượng `4,366.5 -> 2,732.8 MB` và thời gian cold load+encode từ `11.81s` xuống **`4.06s`** (`0` cảnh báo).

#### D. Kiểm Định E2E 20 Truy Vấn Mới & Khắc Phục 7 Điểm Nghẽn Production (`06/12/2026`)

Đo trực tiếp qua HTTP API trên máy chủ `videntra serve --backend unified --preload-all` với `20` truy vấn mới hoàn toàn chưa từng xuất hiện (`0` hit trong `tune/text_vocab.json`, gồm EN, VI có dấu, VI không dấu, đơn/đa sự kiện, `"after"`/`"while"` và giới từ không gian):

| Phương pháp | Tập kiểm thử | Video Hit@1 | Video Hit@3 / Hit@5 | MRR@20 | E2E Moment mIoU | Given-Found mIoU | Per-Event mIoU (`tIoU ≥ 0.5`) | Full-Chain@1 | Độ trễ / Ghi chú E2E |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Hệ thống Trước Sửa 7 Điểm Nghẽn (Baseline 20 Truy Vấn Mới)** | `20` Truy Vấn Mới (`Unseen`) | 80.0% (`16/20`) | 95.0% (`19/20`) | 0.8750 | 42.25% | 56.01% | 35.92% (`34.09%` ≥0.5) | 15.0% (`3/20`) | `2,289.9 ms` med · `pre_ctx 1,397.6 ms` · `dur_ratio_short 22.78×` · Peak `3,635 MiB` |
| **Hệ thống Sau Sửa 7 Điểm Nghẽn (Single-Pass + Shared Qwen VI→EN + K=1 Refine + 100% dense128)** | `20` Truy Vấn Mới (`Unseen`) | **80.0%** (`16/20`) | **100.0%** (`20/20`) | **0.8917** | **51.62%** (`+9.37 pp`) | **69.04%** (`+13.03 pp`) | **42.95%** (**`43.18%`** ≥0.5) | **20.0%** (`4/20`) | **`1,866.0 ms`** med · `pre_ctx 0.44 ms` · `dur_ratio_short 1.84×` · Peak **`3,505 MiB`** |
| **Kiểm Chứng Không Hồi Quy (`vpg_sota_v4/rl` + 100% `dense128`)** | `Tune 200q` (3-BB) | **90.00%** (`+0.50 pp`) | **99.00%** (`Hit@5`) | **0.9390** | — | — | 55.35% (`≥0.5`) | 28.50% (`32.00%` GV@1) | **`394.0 ms`** med · `Recall@20 = 99.50%` |

> **7 cải tiến Production vừa xác minh qua `788 passed` tests (`0 failed`) & `videntra doctor --strict`:**
> - **Single-Pass `/v1/search` & Telemetry C2F:** Khử gọi dịch/LLM trùng ở tầng API (`pre_context_overhead`: `1,397.6 ms -> 0.44 ms`) và trả về đầy đủ `coarse_to_fine_applied` + `adaptive_density_mode="c2f_48f_to_128f"`.
> - **Tách Mệnh Đề & Đồng Bộ Thứ Tự:** Bảo vệ mệnh đề giới từ không gian (`"under"`), nâng Single-Clause Over-Splitting Guard lên `<= 22` từ và đồng bộ thứ tự `"after"` / quan hệ `"while"` giữa chunker và LLM.
> - **Dịch `VI→EN` Chia Sẻ LLM & Tiếng Việt Không Dấu:** Nhận diện tiếng Việt không dấu theo bigram (`0` false positive trên tiếng Anh) và dùng chung `Qwen2.5-1.5B NF4` (`0 MiB` VRAM thêm, tiết kiệm `151.5 MiB`; fallback `Opus-MT` khi `--rules-only`).
> - **Tinh Chỉnh Biên `K=1` & Phủ `100%` `dense128`:** Bổ sung `refine_single_event_vpg_span` (kéo `dur_ratio_short` từ `22.78×` xuống **`1.84×`**) và backfill `23` video còn thiếu (`scripts/backfill_local_dense128.py`) nâng phủ `dense128` lên **`220/220` (`100%`)**.
> - **E2E Feedback & Export:** Rocchio Feedback cứu **`3/3`** ca về Rank `#1` trong **`~4 ms`**; `/v1/exports` (`aic_kis`) xuất **`20/20`** video duy nhất bảo toàn ID bắt đầu bằng `-` trong **`4.35 ms`**.

### 5.4. ActivityNet Captions & VideoComp — Sealed Test (`Zero Leakage`, `seed = 20261124`)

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

### 5.5. Benchmark 5 Chiến Lược Trích Xuất Keyframes (`Tier 2` & `Tier 3`)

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

Một truy vấn VIDENTRA được 1 điểm **Full-Chain Hit@1** khi video đứng đầu đúng, mỗi mệnh đề có span tương ứng đạt `tIoU ≥ 0.5`, và các cặp sự kiện có ràng buộc thời gian giữ đúng thứ tự. Các bài báo VPG chuẩn chấm theo **Given-Video** từng câu trên `val_2`, còn các mô hình Retrieval chấm trên `val_1` (~4,917 video). Báo cáo đầy đủ kèm giải thích khác biệt kích thước kho và backbone nằm tại [`benchmark/full_groundtruth_and_sota_comparison_20261205.md`](benchmark/full_groundtruth_and_sota_comparison_20261205.md):

#### A. Video Paragraph Grounding (ActivityNet Captions — Given-Video)

| Phương pháp | Tập chấm & Điều kiện | Đặc trưng hình ảnh | R1@0.3 | R1@0.5 | R1@0.7 | mIoU |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **3D-TPN** *(Baseline)* | `val_2` (Fully-Supervised) | C3D | 67.56% | 51.49% | 30.92% | — |
| **DepNet** *(AAAI 2021)* | `val_2` (Fully-Supervised) | C3D | 72.81% | 55.91% | 33.46% | — |
| **PRVG** *(CVPR 2022)* | `val_2` (Fully-Supervised) | C3D | 78.27% | 61.15% | 37.83% | 55.62% |
| **SVPTR** *(CVPR 2023)* | `val_2` (Fully-Supervised) | C3D | 78.07% | 61.70% | 38.36% | 55.91% |
| **HSCNet** *(CVPR 2023/2024)* | `val_2` (Fully-Supervised) | C3D + I3D | 81.89% | 66.57% | 44.03% | 59.71% |
| **DMR-JRG** *(tái hiện sạch `9.207` videos)* | `Valid-Confirm` (`400q`) | C3D + GloVe | — | 12.46% | — | — |
| **VIDENTRA Champion (`Valid-Confirm 400q`)** | `400q` / `1,702` events | SigLIP2 + PE-bigG + PE-L | 75.91% | 60.16% | 39.01% | 55.37% |
| **VIDENTRA Champion (`Test 399q`)** | `399q` / `1,531` events | SigLIP2 + PE-bigG + PE-L | **80.99%** | **65.45%** | **43.57%** | **59.24%** |
| **VIDENTRA Champion (`Full 1,199q` gộp)** | `1,199q` / `4,877` events | SigLIP2 + PE-bigG + PE-L | 78.90% | 63.38% | 41.77% | 57.62% |

#### B. Paragraph-to-Video Retrieval (ActivityNet Captions)

| Phương pháp | Kiến trúc / Quy mô | Gallery | R@1 | R@5 | R@10 | MedR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **CLIP4Clip** *(mean / seqTransf, Fine-tuned)* | CLIP ViT-B/32 | `val_1` (~4,917 videos) | 40.5% – 43.1% | 70.5% – 73.4% | 81.2% | 2.0 |
| **UMT-L** *(Zero-shot 25M / Fine-tuned)* | ViT-L/16 | `val_1` (~4,917 videos) | 41.9% / 66.8% | — | — | — |
| **InternVideo2-1B** *(Zero-shot)* | 1.0B Video Encoder | `val_1` (~4,917 videos) | 60.4% | 83.9% | 90.8% | — |
| **InternVideo2-6B** *(Zero-shot)* | 6.0B Video Encoder | `val_1` (~4,917 videos) | 63.2% | 85.6% | 92.5% | — |
| **DMR-JRG** *(tái hiện sạch `9.207` videos)* | C3D + GloVe | `Valid-Confirm` (400 videos) | 0.50% | 2.00% | — | — |
| **VIDENTRA Champion (`Valid-Confirm 400q`)** | SigLIP2+PE-bigG+PE-L + LGBM LambdaRank | 400 videos | **91.75%** | **99.50%** | **99.50%** | **1.0** |
| **VIDENTRA Champion (`Test 399q`)** | SigLIP2+PE-bigG+PE-L + LGBM LambdaRank | 200 videos | **92.23%** | **99.50%** | **99.75%** | **1.0** |
| **VIDENTRA Champion (`Full 1,199q` / 1,000 GT)** | SigLIP2+PE-bigG+PE-L + LGBM LambdaRank | 1,000 videos | **84.65%** | **97.16%** | **98.50%** | **1.0** |
| **VIDENTRA Champion (`Full 1,199q` / 2,674)** | SigLIP2+PE-bigG+PE-L + LGBM LambdaRank | 2,674 videos | **79.65%** | **96.16%** | **97.83%** | **1.0** |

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

### Cài đặt (Python 3.12 + CUDA 12.6)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Cài PyTorch CUDA 12.6 (GPU CUDA cục bộ)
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

# Mặc định chạy chế độ VLM-free tốc độ cao & chính xác nhất: LightGBM LambdaRank + Shared Qwen2.5-1.5B NF4 (vừa Query Chunking vừa dịch VI→EN, ViT5 CPU cho tiếng Việt không dấu) + Grounder vpg_sota_v4/rl (48f/128f, span2d=off) + Sig400 CUDA (không nạp VLM 3B):
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --host 127.0.0.1 --port 8000

# Tùy chọn chuyển chế độ Fast Reranker (`training_free` / `off`) hoặc mô hình dịch (`qwen_llm` mặc định khi bật LLM / `opus_mt` / `vinai_v2` / `off`):
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --fast-reranker training_free --translator opus_mt --host 127.0.0.1 --port 8000

# Tùy chọn bật lại VLM Reranker 3B NF4 (tốn ~3.5 GiB VRAM thêm) hoặc chạy tối giản CPU rules (tự động fallback dịch sang Opus-MT):
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --vlm-rerank --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --no-preload-all --rules-only --host 127.0.0.1 --port 8000

# Tùy chọn chạy với Grounder v3 Span2D (`gated`) hoặc Seed-Consensus Multi-Scale Fusion 48f+128f:
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --grounder-dir work/activitynet_videocomp_20261124/vpg_sota_v3_span2d --span2d-mode gated --coarse-to-fine-top-k 5 --host 127.0.0.1 --port 8000
```

### Huấn luyện & Chạy Benchmark Local
```powershell
# Huấn luyện CrossModalVPGTransformer (+Motion Tokens + Multi-Res 48f<->128f + PR-DETR + CCL + RL)
.\.venv\Scripts\python.exe -B scripts/train_vpg_transformer.py --train-splits train_clean,train_clean_ext --cpu-buckets --out-dir work/activitynet_videocomp_20261124/vpg_sota_v4 --epochs 20 --batch-size 24 --bk-cap 160 --neg-every 6 --seeds 42,102,202 --use-relation-prior --use-motion-tokens --multi-res-128 --use-ccl --rl-posttrain --rl-epochs 5 --eval-split tune --top-k-rerank 8 --alpha-list 0.0,0.25,0.5 --beta-list 0.0,0.5,1.0

# Huấn luyện riêng Frozen-Grid span2d_head từ Champion vpg_sota_v3 (chỉ tốn ~450 MiB VRAM)
.\.venv\Scripts\python.exe -B scripts/train_vpg_transformer.py --init-from-dir work/activitynet_videocomp_20261124/vpg_sota_v3 --out-dir work/activitynet_videocomp_20261124/vpg_sota_v3_span2d --train-span2d-only --epochs 10 --lr 1e-3 --cpu-buckets --eval-split tune

# Huấn luyện LightGBM LambdaRank 1-BB cho truy vấn Open-Vocab (trên train_clean)
.\.venv\Scripts\python.exe -B scripts/train_fast_rerankers.py --backbones sig400

# Tái tạo mô tả VLM ngoại tuyến 2x2 kèm kiểm tra faithfulness, lọc ASR lệch script & backfill dense128 cục bộ đạt phủ 100% (220/220 video, Zero-Leakage Guard)
.\.venv\Scripts\python.exe -B scripts/build_offline_vlm_narrations.py --overwrite
.\.venv\Scripts\python.exe -B scripts/backfill_local_asr.py
.\.venv\Scripts\python.exe -B scripts/backfill_local_dense128.py

# Benchmark End-to-End Local trên Tune 200q (Cấu hình E2E chốt: 61/200, p99=2.79s)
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
