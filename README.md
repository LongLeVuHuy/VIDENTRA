<div align="center">

# VIDENTRA

**Video Intelligence, Evidence & Temporal Retrieval Architecture**

*A local-first multimodal video retrieval and temporal grounding engine designed to retrieve relevant videos and precisely localize multiple events from natural language queries.*

[English](README.md) | [Tiếng Việt](README.vi.md)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://github.com/LongLeVuHuy/VIDENTRA/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Tune 200q Baseline](https://img.shields.io/badge/Tune%20200q%20(VLM--Free)-90.00%25%20VH%401%20%7C%2028.50%25%20FC%401-brightgreen)](benchmark/baseline_freeze_20261206.json)
[![Latency Cached](https://img.shields.io/badge/Cached%20GPU%20Latency-400ms%20med%20%7C%20474ms%20p99-blue)](benchmark/baseline_freeze_20261206.json)
[![Protocol](https://img.shields.io/badge/Protocol-40%2F40%2F20%20Zero%20Leakage-informational)](AGENTS.md)

</div>

[Kiểm toán cục bộ 13/12/2026 · Tune 200 câu](docs/audit/system_review_20261213.md) · [Kết quả và CI](benchmark/system_audit_20261213.json) · [Ca thử API](benchmark/system_smoke_20261213.json)

---

## 1. Introduction

**VIDENTRA** is a local-first multimodal video retrieval and temporal grounding engine designed to retrieve relevant videos and precisely localize multiple events from natural language queries on consumer GPUs (6–8 GB VRAM, 32 GB RAM).

Instead of treating a multi-sentence video query as a single flat bag of visual concepts, VIDENTRA decomposes natural language queries (English or Vietnamese) into temporally ordered event clauses, retrieves candidates across multi-backbone visual embeddings and OCR/ASR lexical evidence, and jointly localizes event chains (`E1..EK`) using `CrossModalVPGTransformer` and `LightGBM LambdaRank` without requiring an online VLM by default.

---

## 2. Demo & Screenshots

All screenshots below were captured directly from the live VIDENTRA Web Workstation (`videntra serve --backend unified`) running on a local `RTX 3060 6GB` (`220` indexed videos, `36,643` keyframes):

| Initial Minimalist Workstation | Multi-Event Search (`E1..E3` Timeline & Telemetry) | H.264 Clip-Only Playback Modal |
| :---: | :---: | :---: |
| ![Workstation Home](docs/assets/workstation_home.png) | ![Multi-Event Search](docs/assets/workstation_multievent_search.png) | ![Clip Playback Modal](docs/assets/workstation_clip_modal.png) |

---

## 3. Key Capabilities

- **Multi-Event Video Retrieval & End-to-End Temporal Grounding:** Jointly ranks videos and localizes every event span `[start_sec, end_sec]` for single- (`K=1`) and multi-event (`K >= 2`) queries.
- **Event-Chain Alignment & Compositional Scoring:** Enforces temporal ordering via PAVA monotonic projection, Semi-Markov DP, Sinkhorn Partial OT, and 3-axis VideoComp scoring (`Order`, `Replace`, `Mismatch`).
- **Bilingual EN/VI Queries & Vietnamese Offline Ingestion:** Supports English and Vietnamese (diacritic-restored via CPU `ViT5` + `Qwen2.5-1.5B NF4` / `Opus-MT`) online queries, plus offline `PhoWhisper-small` (Vietnamese ASR) and `VietOCR` (Vietnamese frame OCR) routing for Vietnamese video corpora.
- **Local 6–8 GB VRAM Deployment (VLM-Free Default):** Default serving uses `vpg_sota_v4/rl` + `LightGBM LambdaRank` (`~1.05 GiB` peak sequential eval / `~3.3–3.5 GiB` co-resident `serve` preload). Optional `Qwen2.5-VL-3B NF4` margin-gated reranking is disabled by default (`--vlm-rerank`).
- **Adaptive Keyframe Extraction & Exact PTS Timeline:** `PyAV` 0-based presentation-order decoding (`PTS * time_base`, no VFR `frame / FPS` drift) paired with `63-AC pHash` `hybrid_adaptive` sampling (`100%` cut recall, `1.67%` redundancy).
- **Interactive Relevance Feedback & Competition Export:** `< 2 ms` CPU Rocchio/Bayesian feedback + MMR diversity, H.264 range-streaming clip playback (`/v1/media/{video_id}/clip`), and strict `video_id,frame_index` (`aic_kis`) / `aic_trake` exports.

---

## 4. Performance Highlights

> **Measurement Transparency:** Cached/rules-only feature-store benchmarks (`~400 ms` med) exclude live LLM query decomposition and unseen text encoding; live unseen HTTP API queries measured `~1.86 s` total (`~1.37 s` LLM parse + `~0.46 s` retrieval/grounding/rerank). Full receipts live in [`benchmark/`](benchmark/README.md).

### 4.1. Frozen Phase 0 Baseline vs. Historical Verified Receipts (RTX 3060 6GB, Local GPU)

| Phương pháp | Benchmark Category | Split & Gallery | Video R@1 | Video R@5 | Full-Chain Hit@1 (`tIoU>=0.5`) | PE `tIoU>=0.5` | Latency P50 / P95 / P99 | Peak VRAM (Alloc) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **VPG 3-Backbone Huấn luyện Ràng buộc Tách rời + Focal Kết hợp Tái định vị Đa giả thuyết Sinkhorn OT (`2026-12-14`, Ứng viên Champion)** | Newly Measured (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | **91.50%** | **99.00%** | **29.50%** (`Strict 12.50%`, `K>=6: 6.06%`) | **58.11%** | 477.8 / 584.9 / 1,121.3 ms | **527.4 MiB** |
| **VPG 3-Backbone Huấn luyện Ràng buộc Tách rời + Focal (`2026-12-14`, Chưa qua RL/OT)** | Newly Measured (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | **91.50%** | 98.50% | 27.50% (`Strict 11.00%`) | 57.42% | 349.8 / 385.2 / 443.8 ms | **527.9 MiB** |
| **VPG 3-Backbone + DP Đa Ứng viên Có Hướng Phi Huấn Luyện (`2026-12-14`)** | Newly Measured (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | **91.50%** | **99.00%** | **29.50%** (`Strict 8.00%`) | 57.08% | 441.1 / — / — ms | **517.8 MiB** |
| **Lean 3-Backbone VPG Cascade (`vpg_sota_v4/rl` + LightGBM, Hoãn 768d Mặc định, `2026-12-14` Baseline Khóa)** | Verified Baseline (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | 91.00%–92.00% | **99.00%** | **29.00%** (`58/200`, `Strict 8.00%`) | 55.70%–56.39% | **346.2–347.3 / 384.3 / 903.2 ms** | **518.5–527.4 MiB** |
| **Lean 3-Backbone VPG Cascade Mã hóa 768d Chủ động Toàn phần (`2026-12-14`, Đối chứng A/B)** | Newly Measured (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | 91.00% | 99.00% | 29.00% (`Strict 8.00%`) | 56.16% | 601.3 / 807.9 / 1,057.0 ms | **501.2 MiB** |
| **VPG 3-Backbone Tái định vị Mới Mã hóa Trực tuyến (`2026-12-14`, Live Encode)** | Newly Measured (`Tune` Live Encode) | `Tune 200q` / `220` vids *(online Sig400)* | 90.50% | 99.00% | 26.00% (`Strict 12.00%`) | 50.75% | 1,205.0 / 2,243.9 / 3,210.8 ms | **510.7 MiB** |
| **Lean 3-Backbone VPG Cascade Independent Audit (`2026-12-13`)** | Reproduced Audit | `Tune 200q` / `220` vids *(auto / online)* | 91.50% / 90.50% | 99.00% | 29.00% / 27.50% | 56.50% / 51.21% | 720.5 / 1,056.4 / 1,873.6 ms | 510.8 MiB |
| **Optional VLM Accuracy Mode (`v4/rl` + C2F5 + `Qwen2.5-VL-3B`, `2026-12-02`)** | Historical (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | **94.00%** | — | **30.50%** (`61/200`) | **58.46%** | 336.2 / 2,703.9 / 2,788.3 ms | 3,053.7 MiB |
| **Independent 3-Backbone Store Single-Shot Validation (`2026-12-05`)** | Historical (`Valid-Confirm`) | `Valid-Confirm 400q` / `400` (`1,078` full) | 91.75% / 88.25% | 99.50% | 31.25% / 30.50% | 55.93% | 168.8 / — / 220.7 ms | 379.8 MiB |
| **Merged 3-Split Historical Evaluation (`1,199q / 4,877` events, `2026-12-05`)**\* | Historical (Mixed Read-Only) | `1,000` GT / `2,674` gallery | 84.65% / 79.65% | 97.16% | 29.77% / 28.52% | 54.69% | 220.1 / — / 288.2 ms | 379.8 MiB |
| **Open-Vocab & Vietnamese Live API Functional QA (`128q / 16` categories, `2026-12-13`)** | Functional QA (Not Accuracy) | Unannotated `128q` / `220` vids *(Opus-MT + online)* | — | — | Contract `100%`, No-Ans Abstain `75%` | Literal `99.22%` | **384.7 / 845.6 / 1,825.1 ms** | 1,925.1 MiB |

*\*Note: Merged `1,199q` includes `test_manifest.json` (`399q`), which was evaluated read-only on 2026-11-25 and 2026-12-05 (`Blocker B-03`); `fresh_test_manifest.json` (`200` `val_1` videos) remains untouched for final sealed validation.*

### 4.2. Latency & Memory Breakdown (Cached vs. Live Unseen)

- **Cached Feature-Store Evaluation (`Tune 200q`, `--rules-only-eval`):** Total median `400.24 ms` (`p95 = 442.03 ms`, `p99 = 474.49 ms`), peak VRAM `1,048.81 MiB` allocated (`1,278.0 MiB` reserved).
- **Live Unseen Open-Vocab Web Serving (`videntra serve --preload-all`):** Cold `SigLIP2-SO400M` text-only load+encode takes `4.06 s` at startup; steady-state HTTP `/v1/search/stream` measured `1,858.2 ms` (`Parse 1,374.9 ms` via `Qwen2.5-1.5B NF4` + `Encode 10.2 ms` + `Shortlist 53.6 ms` + `VPG 397.5 ms`), co-resident VRAM `~3.3–3.5 GiB` (`+~3.5 GiB` only if `--vlm-rerank` is enabled).

---

## 5. System Architecture

Verified directly against [`src/videntra/cli/`](src/videntra/cli/__init__.py) and [`src/videntra/retrieval/unified_pipeline.py`](src/videntra/retrieval/unified_pipeline.py):

```mermaid
flowchart TB
    subgraph OFFLINE["Offline Ingestion & Feature Store (Zero Test Leakage)"]
        V["Raw Video (.mp4/.mkv)"] --> DEC["PyAV Presentation-Order Decoder<br/>0-based index, exact PTS * time_base"]
        DEC --> KF["HybridAdaptiveSampler<br/>hybrid_adaptive + 63-AC pHash"]
        KF --> VL["Visual Encoders<br/>SigLIP2-base 768d/864d + 3-BB (PE-bigG, PE-L, Sig400)"]
        KF --> EV["Evidence Extractors<br/>Faster-Whisper / PhoWhisper ASR + RapidOCR / VietOCR + YOLOv8n"]
        VL --> STORE["Self-Contained Store<br/>data/datasets/&lt;id&gt;/, data/processed/, work/features/"]
        EV --> STORE
    end

    subgraph ONLINE["Online Serving Pipeline (videntra serve --backend unified)"]
        Q["User Query (EN / VI / Unaccented VI)"] --> TR["ViT5 Diacritics CPU + Shared Qwen2.5-1.5B NF4 / Opus-MT VI->EN<br/>(0 ms bypass for English)"]
        TR --> PARSE["AdaptiveQueryDecomposer + SigLIP2-base & Online Sig400 Text Encoding"]
        PARSE --> S1["Stage 1 — Candidate Retrieval<br/>3-BB Cosine / Online Sig400 + Centroid Prefilter (N>5000) + FAISS 864d + Lexical FTS5/E5"]
        S1 --> S2["Stage 2 — Temporal Grounding<br/>CrossModalVPGTransformer (v4/rl) 48f -> C2F Top-5 dense128 -> K=1 Span Refine"]
        S2 --> S3["Stage 3 — Lightweight Reranking (0 ms GPU)<br/>LightGBM LambdaRank (31 pool features: CSLS/DIS, DP, Sinkhorn OT, Offline Narrations) + MMR + Lex Bonus"]
        S3 --> S4{"Optional Stage 4<br/>--vlm-rerank?"}
        S4 -- "Off (Default)" --> OUT["Top-K Videos & Event Chains E1..EK<br/>H.264 Clip Streaming + CSV video_id,frame_index"]
        S4 -- "On (Margin-Gated)" --> VLM["Qwen2.5-VL-3B NF4 Weakest-Event Storyboard"] --> OUT
    end
```

---

## 6. Quick Start

### Environment & Installation (Python 3.12 + CUDA 12.6)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Install PyTorch CUDA 12.6 (or CPU wheel for CPU-only environments)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 2. Install pinned dependencies and VIDENTRA in editable mode
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

### Preflight Verification & Tests

For a clean clone without model weights or a local corpus, follow the [CI setup and pinned TVR evaluator instructions](CONTRIBUTING.md#2-development--test-driven-workflow). The strict checks below require local assets.

```powershell
.\.venv\Scripts\python.exe -B -m videntra doctor --strict
.\.venv\Scripts\python.exe -B -m videntra dataset verify
.\.venv\Scripts\python.exe -B -m pytest -q
```

### Launch Web Workstation & Run Benchmarks

```powershell
# Default VLM-free production server (vpg_sota_v4/rl + LightGBM LambdaRank + Shared Qwen VI->EN)
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --host 127.0.0.1 --port 8000

# Minimal CPU / rules-only serving (falls back to Opus-MT VI->EN)
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --no-preload-all --rules-only --host 127.0.0.1 --port 8000

# Optional Accuracy Mode with Qwen2.5-VL-3B NF4 reranking
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --vlm-rerank --host 127.0.0.1 --port 8000

# Reproducible Phase 0 local GPU baseline benchmark (Tune 200q)
.\.venv\Scripts\python.exe -B scripts/benchmark_local_unified.py --skip-llm-chunking --rules-only-eval --grounder-dir work/activitynet_videocomp_20261124/vpg_sota_v4/rl --multibackbone-features-dir work/activitynet_videocomp_20261124/features/tune --multibackbone-dense128-dir work/activitynet_videocomp_20261124/features/tune_dense128 --lean-vpg-cascade --coarse-to-fine-top-k 5 --span2d-mode off --grounder-vpg-alpha 0.25 --grounder-vpg-rerank-weight 0.35 --run-vlm-slice 0 --out-json work/experiments/phase0_baseline_20261206/tune200_v4rl_baseline.json
```

---

## 7. Supported Models & Datasets

| Component | Model / Artifact | Role & Hardware | Provenance / License |
| :--- | :--- | :--- | :--- |
| **Keyframe & Open-Vocab Encoders** | `google/siglip2-base-patch16-224`, `google/siglip2-so400m-patch14-384` (`text_only` extracted) | 768d/864d FAISS + 1152d live open-vocab text encoding | Apache-2.0 (`MODEL_WEIGHTS_RECEIPT.json`) |
| **Offline 3-BB Feature Store** | `PE-Core-bigG-14-448`, `PE-Core-L-14-336`, `SigLIP2-SO400M-384` | `48f` & `128f` PTS-aligned video embeddings | [`MODEL_WEIGHTS_RECEIPT.json`](models/MODEL_WEIGHTS_RECEIPT.json) |
| **Temporal Grounder & Reranker** | `CrossModalVPGTransformer` (`vpg_sota_v4/rl`, 3 seeds) + `LightGBM LambdaRank` (31 features) | Multi-event span prediction + 0 ms GPU listwise rerank | Trained strictly on `train_clean` / `train_clean_ext` |
| **Query Decomposer & VI→EN** | `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4), `hao0256/vit5-vietnamese-diacritics`, `Helsinki-NLP/opus-mt-vi-en` | Clause splitting + shared VI→EN (`Opus-MT` fallback) | Apache-2.0 (`Qwen`, `Opus-MT`), MIT (`ViT5`) |
| **Optional VLM / Alt. VI→EN** | `Qwen/Qwen2.5-VL-3B-Instruct` (NF4), `vinai/vinai-translate-vi2en-v2` *(opt-in)* | Optional `--vlm-rerank` storyboard / alt VI translator | Apache-2.0 (`Qwen2.5-VL`), AGPL-3.0 (`VinAI v2`) |
| **Evidence & Vietnamese Media** | `Faster-Whisper-small`, `vinai/PhoWhisper-small`, `RapidOCR PP-OCRv4`, `VietOCR`, `YOLOv8n`, `multilingual-e5-small` | EN/VI offline ASR, OCR (`PhoWhisper`/`VietOCR` for VI media), 864d bbox | [`MODEL_WEIGHTS_RECEIPT.json`](models/MODEL_WEIGHTS_RECEIPT.json) |
| **Datasets** | **ActivityNet Captions**, **YouCook2**, **VideoComp** | Disjoint `40/40/20` splits by `source_group_id` (`seed=20261124`) | Local media excluded from Git |

---

On CPU, query decomposition defaults to rules. Explicitly enabling a local Transformers LLM keeps its weights in FP32. Allow extra RAM and expect rule fallback if the model cannot finish within the default 5 seconds (`VIDENTRA_LLM_DEADLINE_MS`). See the [CPU query diagnostic](benchmark/query_decomposer_cpu.md).

## 8. Evaluation Protocol, Related Systems & Roadmap

- **Evaluation Protocol & Reproducibility:** Enforces strict `source_group_id` isolation across `train_clean` (`2,400`), `Tune` (`40%`), `Valid-Confirm` (`40%`), `Test` (`20%`), and untouched `fresh_test` (`200` `val_1` videos). All manifest/checkpoint SHA-256 hashes are frozen in [`benchmark/baseline_freeze_20261206.json`](benchmark/baseline_freeze_20261206.json).
- **Comparison with Related Systems:** Cross-paper comparisons are strictly classified into **Tier A** (same dataset, split, gallery, and metric), **Tier B** (partially comparable), and **Tier C** (related work). See [`docs/research/vpg_sota_full_chain_methods.md`](docs/research/vpg_sota_full_chain_methods.md) for the full literature matrix (`CLIP4Clip`, `X-CLIP`, `UMT`, `InternVideo2`, `VideoPrism`, `DepNet`, `PRVG`, `SVPTR`, `HSCNet`, `PR-DETR`, `TimeChat`, `VTimeLLM`, `TRACE`, `Time-R1`, `DMR-JRG`, `MeVTR`, `VideoComp`, and VBS systems `VISIONE`, `NII-UIT`, `vitrivr`, `SOMHunter`, `Vibro`).
- **Known Limitations & Active Upgrade Roadmap ([`docs/plans/master_upgrade_plan.md`](docs/plans/master_upgrade_plan.md)):**
  1. `Full-Chain Hit@1` on long chains (`K >= 4`) remains `13.27%` (`Tune 200q`) due to over-length span hedging and multi-event boundary drift.
  2. Live unseen-query HTTP latency is `~1.86 s` (dominated by LLM parsing `~1.37 s`), exceeding the `< 1.5 s` target for live queries.
  3. CLI `videntra search --backend unified` lags behind `videntra serve` defaults (scheduled for alignment in Phase 8).
  4. Standard `~4,917`-video official ActivityNet `val_1`/`val_2` gallery benchmark and `N > 5,000` scalability stress tests are scheduled in Phases 5 and 9.

---

## 9. Citation, License & Acknowledgments

- **Citation:** See [`CITATION.cff`](CITATION.cff) and [`docs/research/vpg_references.bib`](docs/research/vpg_references.bib).
- **Contributing:** See [`CONTRIBUTING.md`](CONTRIBUTING.md).
- **License:** Repository license file is pending explicit selection by the project owner. Core dependencies and default runtime models use permissive licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`), while optional `vinai/vinai-translate-vi2en-v2` carries `AGPL-3.0` and `ultralytics` carries `AGPL-3.0` (extraction extra only).
- **Documentation Index:** [`README.vi.md`](README.vi.md) · [`PROJECT.md`](PROJECT.md) · [`AGENTS.md`](AGENTS.md) · [`docs/README.md`](docs/README.md) · [`docs/PROGRESS.md`](docs/PROGRESS.md)
