<div align="center">

# VIDENTRA

**Video Intelligence, Evidence & Temporal Retrieval Architecture**

*Hệ thống truy xuất và định vị chuỗi đa sự kiện trên video dài (**ActivityNet Captions**, **YouCook2** & **VideoComp**), chống rò rỉ dữ liệu theo `source_group_id`, tối ưu **Local-First cho GPU phổ thông (6–8 GB VRAM)** kèm khả năng tìm kiếm Open-Vocabulary song ngữ Việt–Anh.*

[English](README.md) | [Tiếng Việt](README.vi.md)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://github.com/LongLeVuHuy/VIDENTRA/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Tune 200q Baseline](https://img.shields.io/badge/Tune%20200q%20(VLM--Free)-90.00%25%20VH%401%20%7C%2028.50%25%20FC%401-brightgreen)](benchmark/baseline_freeze_20261206.json)
[![Latency Cached](https://img.shields.io/badge/Cached%20GPU%20Latency-400ms%20med%20%7C%20474ms%20p99-blue)](benchmark/baseline_freeze_20261206.json)
[![Protocol](https://img.shields.io/badge/Protocol-40%2F40%2F20%20Zero%20Leakage-informational)](AGENTS.md)

</div>

---

> **Kiến trúc Production Thực tế (`videntra serve --backend unified` — VLM tắt mặc định):**
> - **Stage 1 Retrieval + Stage 2 Temporal Grounding (`vpg_sota_v4/rl`, `span2d=off`, `C2F Top-5`) + Stage 3 Lightweight Reranking (`LightGBM LambdaRank` 1-BB/3-BB) + Stage 4 Tùy chọn (`--vlm-rerank`):** Đạt **`90.00%` Video Hit@1**, **`99.00%` Hit@5**, **`28.50%` Full-Chain Hit@1 (`57/200`)**, **`55.35%` Per-Event `tIoU ≥ 0.5`** trên baseline đóng băng Phase 0 (`Tune 200q` `--rules-only-eval`, `400.24 ms` med / `474.49 ms` p99, `1,048.81 MiB` VRAM alloc) và **`92.50%` Hit@1 / `29.00%` FC@1** trên receipt ngày `05/12/2026`.
> - **Phân biệt rõ độ trễ Cached vs. Live Unseen:** Truy vấn cached/rules-only trên feature store đạt **`~400 ms`** trung vị; truy vấn live unseen qua HTTP API (`videntra serve` với LLM Chunker `Qwen2.5-1.5B NF4` đang nạp sẵn) đo thực tế **`1,858.2 ms`** (`Parse 1,374.9 ms`, `Encode 10.2 ms`, `Shortlist 53.6 ms`, `VPG/Ground 397.5 ms`), footprint co-resident **`~3.3–3.5 GiB` VRAM**.
> - **Hỗ trợ Song ngữ Việt–Anh Toàn diện:** Truy vấn tiếng Việt có/không dấu dùng `ViT5` (CPU) + `Shared Qwen2.5-1.5B NF4` (`Opus-MT` fallback); video tiếng Việt ngoại tuyến vẫn giữ đầy đủ `PhoWhisper-small` (ASR) và `VietOCR` (OCR).

---

## 1. Giao Diện Thực Tế Web Workstation (`videntra serve`)

Ảnh chụp trực tiếp từ giao diện nền trắng tối giản chuẩn thi đấu VBS/AIC chạy trên GPU cục bộ (`RTX 3060 6GB`, `220` video, `36,643` keyframes):

| Trang chủ Tối giản | Tìm kiếm Đa sự kiện (`E1..E3` & Telemetry) | Modal Phát Clip H.264 |
| :---: | :---: | :---: |
| ![Workstation Home](docs/assets/workstation_home.png) | ![Multi-Event Search](docs/assets/workstation_multievent_search.png) | ![Clip Playback Modal](docs/assets/workstation_clip_modal.png) |

---

## 2. Sơ Đồ Kiến Trúc Đồng Bộ Code Thực Tế

```mermaid
flowchart TB
    subgraph OFFLINE["Giai đoạn Offline — Giải mã, Trích xuất Đặc trưng & Split Lock"]
        V["Video (.mp4 / .mkv)"] --> DEC["PyAV Presentation-Order Decoder<br/>0-based index, exact PTS * time_base"]
        DEC --> KF["HybridAdaptiveSampler<br/>hybrid_adaptive + 63-AC pHash"]
        KF --> VL["Visual Encoders<br/>SigLIP2-base 768d/864d + 3-BB (PE-bigG, PE-L, Sig400)"]
        KF --> EV["Bằng chứng Đa phương thức<br/>Faster-Whisper / PhoWhisper (VI) + RapidOCR / VietOCR (VI) + YOLOv8n"]
        VL --> STORE["Kho lưu trữ tách biệt<br/>data/datasets/&lt;id&gt;/, data/processed/, work/features/"]
        EV --> STORE
    end

    subgraph ONLINE["Giai đoạn Online — videntra serve --backend unified (VLM-Free mặc định)"]
        Q["Truy vấn (EN / VI / VI không dấu)"] --> TR["ViT5 CPU + Shared Qwen2.5-1.5B NF4 / Opus-MT VI->EN<br/>(Bỏ qua 0 ms với tiếng Anh)"]
        TR --> PARSE["AdaptiveQueryDecomposer + SigLIP2-base & Online Sig400 Text Encoder"]
        PARSE --> S1["Stage 1 — Candidate Retrieval<br/>3-BB Cosine / Online Sig400 + Centroid Prefilter (N>5000) + FAISS 864d + Lexical FTS5/E5"]
        S1 --> S2["Stage 2 — Temporal Grounding<br/>CrossModalVPGTransformer (v4/rl) 48f -> C2F Top-5 dense128 -> K=1 Span Refine"]
        S2 --> S3["Stage 3 — Lightweight Reranking (0 ms GPU)<br/>LightGBM LambdaRank (31 đặc trưng: CSLS/DIS, DP, Sinkhorn OT, Offline Narrations) + MMR + Lex Bonus"]
        S3 --> S4{"Stage 4 Tùy chọn<br/>--vlm-rerank?"}
        S4 -- "Tắt (Mặc định)" --> OUT["Top-K Video & Chuỗi E1..EK<br/>Clip-Only H.264 + CSV video_id,frame_index"]
        S4 -- "Bật (Margin-Gated)" --> VLM["Qwen2.5-VL-3B NF4 Weakest-Event Storyboard"] --> OUT
    end
```

---

## 3. Tóm Tắt Kết Quả Benchmark & Đối Chiếu Trung Thực

Toàn bộ lịch sử thí nghiệm chi tiết nằm tại [`benchmark/README.md`](benchmark/README.md) và [`docs/PROGRESS.md`](docs/PROGRESS.md):

| Phương pháp | Phân loại | Tập & Kho | Video R@1 | Full-Chain Hit@1 (`tIoU≥0.5`) | PE `tIoU≥0.5` | Độ trễ P50 / P95 / P99 | Peak VRAM (Alloc) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **VPG 3-Backbone Ràng buộc Tách rời + Focal Kết hợp Tái định vị Đa giả thuyết Sinkhorn OT (`2026-12-14`, Ứng viên Champion)** | Đo mới (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | **91.50%** | **29.50%** (`Strict 12.50%`, `K≥6: 6.06%`) | **58.11%** | 477.8 / 584.9 / 1,121.3 ms | **527.4 MiB** |
| **VPG 3-Backbone Ràng buộc Tách rời + Focal (`2026-12-14`)** | Đo mới (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | **91.50%** | 27.50% (`Strict 11.00%`) | 57.42% | 349.8 / 385.2 / 443.8 ms | **527.9 MiB** |
| **VPG 3-Backbone + DP Đa Ứng viên Có Hướng Phi Huấn Luyện (`2026-12-14`)** | Đo mới (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | **91.50%** | **29.50%** (`Strict 8.00%`) | 57.08% | 441.1 / — / — ms | **517.8 MiB** |
| **Chuỗi VPG 3-Backbone + LightGBM + Hoãn 768d (`2026-12-14`, Baseline Đông cứng)** | Chuẩn khóa (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | 91.00%–92.00% | **29.00%** (`58/200`, `Strict 8.00%`) | 55.70%–56.39% | **346.2–347.3 / 384.3 / 903.2 ms** | **518.5–527.4 MiB** |
| **Chuỗi VPG 3-Backbone Mã hóa 768d Chủ động (`2026-12-14`, Đối chứng A/B)** | Đo mới (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | 91.00% | 29.00% (`Strict 8.00%`) | 56.16% | 601.3 / 807.9 / 1,057.0 ms | **501.2 MiB** |
| **VPG 3-Backbone Tái định vị Mới Mã hóa Trực tuyến (`2026-12-14`, Live)** | Đo mới (`Tune` Live) | `Tune 200q` / `220` vids *(online Sig400)* | 90.50% | 26.00% (`Strict 12.00%`) | 50.75% | 1,205.0 / 2,243.9 / 3,210.8 ms | **510.7 MiB** |
| **Kiểm toán Độc lập VPG 3-Backbone (`2026-12-13`, Tái lập)** | Tái lập Audit | `Tune 200q` / `220` vids *(auto / online)* | 91.50% / 90.50% | 29.00% / 27.50% | 56.50% / 51.21% | 720.5 / 1,056.4 / 1,873.6 ms | 510.8 MiB |
| **Accuracy Mode (`v4/rl` + C2F5 + `Qwen2.5-VL-3B NF4`, `02/12`)** | Lịch sử (`Tune`) | `Tune 200q` / `220` vids *(cached 3-BB)* | **94.00%** | **30.50%** (`61/200`) | **58.46%** | 336.2 / 2,703.9 / 2,788.3 ms | 3,053.7 MiB |
| **Valid-Confirm Độc lập (`05/12`, Single-Shot)** | Lịch sử (`Valid-Confirm`) | `400q` / `400` (`1,078` full) | 91.75% / 88.25% | 31.25% / 30.50% | 55.93% | 168.8 / — / 220.7 ms | 379.8 MiB |
| **Gộp 3 Tập (`1,199q / 4,877` events, `05/12`)**\* | Lịch sử | `1,000` GT / `2,674` videos | 84.65% / 79.65% | 29.77% / 28.52% | 54.69% | 220.1 / — / 288.2 ms | 379.8 MiB |
| **QA Sống Open-Vocab & Tiếng Việt (`128q / 16` nhóm, `2026-12-13`)** | Functional QA | `128q` tự sinh / `220` vids *(Opus-MT + online)* | — | Contract `100%`, Abstain `75%` | Literal `99.22%` | **384.7 / 845.6 / 1,825.1 ms** | 1,925.1 MiB |

*\*Lưu ý Zero Leakage: Tập `test_manifest.json` (`399q`) đã từng được chạy read-only ngày `25/11` và `05/12` (`Blocker B-03`); tập `fresh_test_manifest.json` (`200` video `val_1`) vẫn nguyên vẹn để phục vụ kiểm định cuối ở Phase 13.*

---

## 4. Khởi Chạy Nhanh & Tài Liệu Liên Quan

Trên CPU, hệ thống mặc định tách truy vấn bằng luật. Khi bật LLM Transformers cục bộ, model dùng FP32 và cần thêm RAM. Hệ thống quay về luật nếu không nhận được kế hoạch hợp lệ trong thời hạn mặc định 5 giây (`VIDENTRA_LLM_DEADLINE_MS`). Xem [kiểm tra Query Decomposer trên CPU](benchmark/query_decomposer_cpu.md).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

.\.venv\Scripts\python.exe -B -m videntra doctor --strict
.\.venv\Scripts\python.exe -B -m videntra dataset verify
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -B -m videntra serve --backend unified --host 127.0.0.1 --port 8000
```

- **Kế hoạch nâng cấp tổng thể (SSOT):** [`docs/plans/master_upgrade_plan.md`](docs/plans/master_upgrade_plan.md)
- **Kiểm toán Phase 0 & Đóng băng Baseline:** [`docs/audit/phase0_repository_audit_and_baseline_freeze.md`](docs/audit/phase0_repository_audit_and_baseline_freeze.md) · [`benchmark/baseline_freeze_20261206.json`](benchmark/baseline_freeze_20261206.json)
- **Chi tiết kỹ thuật & module:** [`PROJECT.md`](PROJECT.md) · [`AGENTS.md`](AGENTS.md) · [`docs/README.md`](docs/README.md) · [`scripts/README.md`](scripts/README.md)
- **Trích dẫn & Đóng góp:** [`CITATION.cff`](CITATION.cff) · [`CONTRIBUTING.md`](CONTRIBUTING.md)
