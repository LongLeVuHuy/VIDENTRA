# Báo Cáo Kiểm Toán Kho Mã Nguồn & Đóng Băng Baseline (Phase 0)

- **Ngày thực hiện:** `2026-12-06`
- **Baseline ID:** `videntra_phase0_baseline_20261206` ([`benchmark/baseline_freeze_20261206.json`](../../benchmark/baseline_freeze_20261206.json))
- **Git HEAD gốc:** `567c77ec70e232766a0c0f4ce5ad964466ce50ab` (nhánh `main...origin/main`, working tree sạch trước Phase 0)
- **Phần cứng & Môi trường xác minh thực tế:**
  - OS: `Windows-11-10.0.26300-SP0`
  - CPU: `AMD Ryzen 9 5900HX with Radeon Graphics` (`8` cores / `16` logical processors)
  - RAM: `31.42 GB`
  - GPU: `NVIDIA GeForce RTX 3060 Laptop GPU` (`6,144 MiB` / `6,143.5 MiB` VRAM)
  - Disk trống: `C:` `200.91 GB` (`154.24 GB` đã dùng) · `D:` `340.82 GB` (`257.79 GB` đã dùng)
  - Python: `3.12.10` (`.venv`) · PyTorch: `2.14.1+cu126` · CUDA: `12.6` (`cuda_available=True`)

---

## 1. Kiểm Toán Toàn Bộ Cấu Trúc Repository (17 Nhóm Thành Phần)

| Thư mục / Tệp | Hiện trạng thực tế đã kiểm tra | Ghi chú & Phát hiện chính |
| :--- | :--- | :--- |
| `src/videntra/` | 19 sub-packages (`~80` file `.py`), tổng `unified_pipeline.py` dài `8,366` dòng (`426 KB`) | Pipeline production thực tế nằm trong `cli.py` + `unified_pipeline.py`; tồn tại `6` module `zero_src_caller` vẫn có unit tests bảo vệ |
| `scripts/` | Sau dọn dẹp còn `48` file `.py` + `scripts/README.md` | Đã xóa `13` script v3/v4/v5/ablation/diagnose/videoprism cũ không còn tham chiếu; vẫn còn các script replay MSR/VideoPrism gắn với `tests/` |
| `tests/` | `74` file test, **`788 passed, 4 warnings`** (đo trước & sau dọn dẹp) | Cô lập Ground Truth tốt qua mocks/fixtures; 3 test (`conftest.py`, `test_contracts.py`, `test_graph_validation.py`) đọc `docs/schemas/` |
| `benchmark/` | `14` báo cáo `.md`/`.json` hiện hành + `archive/` + `baseline_freeze_20261206.json` | Đủ receipt cho `Tune`, `Valid-Confirm`, `Test`, `VideoComp`, `DMR-JRG`; **thiếu receipt JSON cho 20 unseen queries (`06/12`) & 18 queries (`05/12`)** |
| `docs/` | `architecture/` (4 file), `plans/` (2 file giữ lại + `master_upgrade_plan.md`), `research/` (2 file), `schemas/` (8 file), `audit/`, `PROGRESS.md`, `FULL_CHAIN_UPGRADE_REPORT.md` | Đã xóa `2` plan ad-hoc đã hoàn tất (`03/12`); `docs/schemas/*.schema.json` (5 file) trùng khớp byte-for-byte với `src/videntra/contracts/schemas/` |
| `configs/` | `ingestion/default_ingestion_sampling.json`, `local/asset_roots.{json,example.json}`, `README.md` | Khớp cấu trúc; không có path cá nhân hardcoded |
| `models/` | `36.54 GB` tổng trên đĩa (`hf_cache` `16.17 GB`, `llm` `10.13 GB`, `translation` `3.37 GB`, `siglip2_so400m_text_only` `2.73 GB`, `siglip2` `1.47 GB`, `asr` `1.39 GB`, `text` `1.12 GB`, `ocr` `160 MB`, `detection` `6.2 MB`, `ranking/videntra_ltr.json` `0.66 MB`) | Trọng số chính được ghi nhận trong [`models/MODEL_WEIGHTS_RECEIPT.json`](../../models/MODEL_WEIGHTS_RECEIPT.json); có ~`3.17 GB` trọng số tùy chọn không dùng mặc định (`vinai-translate-vi2en-v2` AGPL-3.0 `2,100.18 MB`, `phowhisper_small` `925.74 MB`, `vietocr` `144.78 MB`) |
| `data/` | `158.64 GB` tổng (`datasets/activitynet/media` `14,926` entries, `keyframes` `200`; `datasets/youcook2/media` `1,590` entries, `keyframes` `20`; `processed/` `290.3 MB`; `cache/` `3.2 MB`) | `data/processed/visual_clips/` trống (không còn dùng VideoPrism clip index); **`data/datasets.json` không tồn tại** khiến `videntra dataset verify` lỗi exit 2 (`Blocker B-01`); đã xóa file stray `videntra.sqlite` `0` byte |
| `work/` | `work/activitynet_videocomp_20261124/` (`~5.96 GB`, gồm `features/` `4.93 GB`, `splits/`, `fast_rerankers/`, `vpg_*`) + `work/experiments/` (`~159 MB`) | Đã xóa `audit_vpg_6488327f59/`, `train_clean_ext_pilot/`, telemetry cũ; còn `17` thư mục checkpoint Grounder/VPG cũ (`628.05 MB`) chờ phê duyệt xóa |
| `validation/` & `test_queries/` | Chỉ chứa `.gitkeep` | Manifest thực tế nằm ở `work/activitynet_videocomp_20261124/splits/*manifest*.json`; tài liệu `PROJECT.md` vẫn nhắc đường dẫn cũ |
| `.github/workflows/` | `ci.yml` (Python 3.12, `ffmpeg`, CPU PyTorch, `videntra doctor`, `pytest -q`) | CI chạy trên CPU; không chạy GPU benchmark |
| `pyproject.toml` & `requirements.txt` | Python `>=3.12,<3.13`, `requirements.txt` pin phiên bản; comment dòng 9 nhắc "Dark Slate Web Workstation" (lỗi thời) | Có `PyYAML`, `tqdm`, `sacremoses`, `einops`, `gdown` không được import trực tiếp trong `src/` (một số là transitive hoặc unused) |
| `AGENTS.md`, `PROJECT.md`, `README.md` | Quy chuẩn rõ ở `AGENTS.md`; `README.md` (`430` dòng tiếng Việt) & `PROJECT.md` (`101` dòng) còn nhiều mâu thuẫn với runtime thực tế | Xem Mục 2 bên dưới |

---

## 2. Xác Định Production Pipeline Thực Tế & Các Mâu Thuẫn Code ↔ Tài Liệu

### 2.1. Luồng Production Thực Tế (`videntra serve --backend unified`)
Kiểm chứng trực tiếp tại [`src/videntra/cli.py`](../../src/videntra/cli.py#L387-L578) và [`src/videntra/retrieval/unified_pipeline.py`](../../src/videntra/retrieval/unified_pipeline.py#L3121-L3760):

1. **Runtime Defaults Resolved trên RTX 3060 6GB (`_resolve_unified_serve_runtime` & `_build_unified_serve_pipeline`):**
   - Grounder mặc định: `work/activitynet_videocomp_20261124/vpg_sota_v4/rl` (`span2d_mode="off"`, `lean_vpg_cascade=True`, `coarse_to_fine_top_k=5`, `grounder_vpg_alpha=0.25`, `grounder_vpg_rerank_weight=0.35`, `grounder_calibrate_overlength=False`).
   - Multi-Backbone stores: `features/tune` (`48f`) + `features/tune_dense128` (`128f`, phủ `220/220` video cục bộ).
   - LLM Query Chunker: `Qwen2.5-1.5B-Instruct` 4-bit NF4 (`prompt_version="event-chunk-aligned-v2"`, `fast_sentence_bypass=True`, `deadline_ms=4500`).
   - VI→EN Translator: **`qwen_llm`** (dùng chung backend `Qwen2.5-1.5B` NF4 + `hao0256/vit5-vietnamese-diacritics` CPU); fallback sang `opus_mt` khi `--rules-only`.
   - Online Open-Vocab Text Encoder: `models/siglip2_so400m_text_only` (`float16` CUDA).
   - Fast Reranker: `lgbm_lambdarank` (tự chọn `lgbm_lambdarank.txt` 3-BB hoặc `lgbm_lambdarank_1bb.txt` 1-BB, fallback `training_free`).
   - VLM Reranker: **TẮT mặc định** (`enable_vlm=False`), chỉ bật khi truyền `--vlm-rerank`.

2. **Thứ tự thực thi Online trong `UnifiedMultimodalSearchPipeline.search()` & `_run_lean_vpg_cascade()`:**
   - **Bước 1 — Dịch `VI→EN` (`translator.translate_query`):** Bỏ qua `0 ms` cho tiếng Anh; tiếng Việt (có/không dấu) đi qua `ViT5` + `Shared Qwen2.5-1.5B NF4`.
   - **Bước 2 — Phân rã truy vấn & Mã hóa văn bản:** `AdaptiveQueryDecomposer.decompose()` + `SigLIP2-base` encode `768d`/`864d` (chạy cả khi đã có 3-BB store, là ứng viên tối ưu Phase 9) + `OnlineMultiBackboneTextEncoder` (`SigLIP2-SO400M` `1152d`) nếu câu truy vấn không có trong `text_vocab`.
   - **Bước 3 — Stage 1 Candidate Retrieval:** `_shortlist_3bb_candidates` (kèm 2-level centroid prefilter nếu `N > 5,000`) + FAISS `864d` safety net + tiêm tối đa `6` ứng viên lexical `fts_ocr`/`fts_asr`/`E5` (`IDF >= 1.50`).
   - **Bước 4 — Stage 2 Temporal Grounding:** Batch `CrossModalVPGTransformer` trên lưới `48f` → `Coarse-to-Fine Top-5` trên `dense128` → tinh chỉnh đơn sự kiện `refine_single_event_vpg_span()` cho `K=1` → chọn keyframe đỉnh `_select_best_scoring_keyframe()`.
   - **Bước 5 — Stage 3 Lightweight Reranking (`0 ms` GPU):** Trích `31` đặc trưng pool (`extract_runtime_pool_features`: CSLS/DIS hubness, Temporal DP, Sinkhorn OT, Offline VLM Narrations) → `LightGBM LambdaRank` (3-BB / 1-BB) + MMR diversity + lexical OCR/ASR bonus (`<= 0.24` có Visual Consensus Guardrail) + mở rộng Top-25..Top-K cho chế độ Top-100 AI Challenge.
   - **Bước 6 — Stage 4 (Tùy chọn, OFF mặc định):** Margin-Gated VLM Reranking (`Qwen2.5-VL-3B NF4`, `--vlm-rerank`).

### 2.2. Các Điểm Mâu Thuẫn, Technical Debt & Rủi Ro Cần Giải Quyết
1. **CLI Drift (`videntra search` vs `videntra serve`):** `handle_search()` trong [`src/videntra/cli.py`](../../src/videntra/cli.py#L337-L346) khởi tạo `UnifiedMultimodalSearchPipeline(...)` mà **không** truyền `grounder_v2_dir`, `multibackbone_features_dir`, `lean_vpg_cascade=True`, `online_mb_text_encoder` hay `translator`. Vì vậy `videntra search` đang chạy nhánh legacy 7-stage thay vì Lean VPG Cascade!
2. **Mâu thuẫn Stage 3 trong `README.md`:** Mục 1.3 gọi VLM là "Stage 3", trong khi sơ đồ Mermaid Mục 2 gọi `LightGBM LambdaRank` là "Stage 3" và bỏ sót nhánh VLM tùy chọn.
3. **Tuyên bố tốc độ & Badge không nhất quán:** `README.md` dòng 7 quảng bá phản hồi dưới `1.5s`, và badge hiển thị `359ms med | 437ms p99` (từ run cũ), trong khi live unseen HTTP median ghi nhận `1,866.0 ms` (`06/12`) và fresh `Tune 200q` đo được `400.24 ms` (`p99 = 474.49 ms`).
4. **Thông tin lỗi thời trong `PROJECT.md` & `requirements.txt`:** `PROJECT.md` vẫn ghi `opus-mt-vi-en` là bộ dịch mặc định, mô tả luồng Stage 2 VideoPrism (`data/processed/visual_clips/` hiện trống) + 32d LTR làm pipeline chính, và tham chiếu `validation/` / `test_queries/` đang trống; `requirements.txt` còn ghi "Dark Slate Web Workstation" (hiện là White Minimalist VBS UI).
5. **Monolith `unified_pipeline.py` (`8,366` dòng):** Trộn lẫn Lean VPG Cascade hiện hành với các nhánh legacy (`VideoPrism`, `CLIPBranch`, `32d LTR`).
6. **Hardcoded paths:** Đã quét toàn bộ `src/`, `scripts/`, `configs/` — **0** đường dẫn cá nhân hardcoded trong code (chỉ có đường dẫn máy cục bộ nằm trong artifact lịch sử `work/activitynet_videocomp_20261124/splits/split_lock_receipt.json`).

---

## 3. Dọn Dẹp Đã Thực Hiện & Đề Xuất Xóa Bổ Sung Cần Phê Duyệt

### 3.1. Đã Xóa An Toàn Trong Phase 0 (0 ảnh hưởng tới Production & Tests)
- **Tệp tạm / stray trong `data/` & `work/`:** `data/processed/catalog/videntra.sqlite` (`0 B`), `work/audit_vpg_6488327f59/` (`11` log/artifact tạm), `work/offline_m2_telemetry.json`, `work/offline_pilot_30_telemetry.json`, `work/activitynet_videocomp_20261124/features/train_clean_ext_pilot/` (`7.5 MB`), `work/activitynet_videocomp_20261124/champion_v2_lock_receipt_prev.json`.
- **13 scripts cũ không còn tham chiếu trong `src/` hoặc `tests/`:** `train_grounder_v3_local.py`, `train_grounder_v4_rank.py`, `train_grounder_v5.py`, `run_v4_tune_ablations.py`, `run_v5_tune_ablations.py`, `run_v5_focused_sweep.py`, `diagnose_full_chain_upgrade.py`, `diagnose_vpg_v4_errors.py`, `ablate_h2_span2d_decoding.py`, `ablate_vpg_consensus_decoding.py`, `eval_experiment1_relation_chain.py`, `eval_experiment2_rephrased_consistency.py`, `build_videoprism_corpus_index.py` (đồng thời cập nhật [`scripts/README.md`](../../scripts/README.md)).
- **2 tài liệu kế hoạch đã hoàn tất:** `docs/plans/antigravity_event_routing_and_grounding.md`, `docs/plans/antigravity_videntra_review_followup.md`.

### 3.2. Tài Sản Đề Xuất Xóa Bổ Sung (Chờ Phê Duyệt Người Dùng — Destructive / Legacy Weights)

| Nhóm tài sản | Đường dẫn cụ thể | Dung lượng | Lý do & Rủi ro nếu xóa |
| :--- | :--- | :---: | :--- |
| **17 checkpoint Grounder/VPG cũ (`work/`)** | `grounder_v2*`, `grounder_v3`, `grounder_v4_*`, `grounder_v5_*`, `vpg_transformer_v1`, `vpg_axial_v1/v2`, `vpg_sota_v3`, `vpg_sota_v4_span2d`, `vpg_sota_v4_w1`, `vpg_v3_debiased_*`, `vpg_v4_debiased` | **`628.05 MB`** | Đã bị thay thế bởi `vpg_sota_v4/rl` và `vpg_sota_v3_span2d`; nếu xóa sẽ không tái chạy được ablation cũ mà không retrain (`src/` có fallback tên trong `cli.py`/`unified_pipeline.py` nên cần giữ hoặc sửa fallback nếu xóa). |
| **3 model weights tùy chọn không mặc định (`models/`)** | `models/translation/vinai-translate-vi2en-v2` (`2,100.18 MB`, `AGPL-3.0`), `models/asr/phowhisper_small` (`925.74 MB`), `models/ocr/vietocr` (`144.78 MB`) | **`3,170.70 MB`** | Không dùng trong pipeline mặc định (`qwen_llm`/`opus_mt`, `faster-whisper-small`, `RapidOCR`); xóa tiết kiệm `~3.10 GB` và loại bỏ weight `AGPL-3.0`, nhưng mất khả năng chạy cờ tùy chọn `--translator vinai_v2` / `PhoWhisper` / `VietOCR` nếu không tải lại. |
| **Legacy MSR / VideoPrism replay & `zero_src_caller` modules** | `capture_msr_candidate_pools.py`, `compare_msr_runs.py`, `run_clip_vp_replay.py`, `kaggle_videoprism_worker.py`, `prepare_clip_vp_kaggle_bundle.py`, `corpus_gate.py`, `compaction.py`, `cross_modal_adapter.py`, `vl_reranker_cache.py`, `relation_chain_scorer.py`, `budgets.py`, `docs/schemas/*.schema.json` trùng lặp | `~0.25 MB` | Đang được import bởi các unit test trong `tests/`; cần quyết định cùng người dùng trước khi gỡ bỏ kèm test liên quan. |

---

## 4. Đối Chiếu Baseline Đóng Băng (`2026-12-06`) vs Các Số Liệu Lịch Sử

Chạy lại thực tế trên GPU cục bộ (`RTX 3060 6GB`) với cấu hình VLM-free mặc định (`vpg_sota_v4/rl`, `span2d=off`, `lean_vpg_cascade`, `coarse_to_fine_top_k=5`, `--rules-only-eval`, `Tune 200q` / `220` videos):

| Chỉ số | Fresh Phase 0 (`2026-12-06`, `tune200_v4rl_baseline.json`) | Lịch sử `05/12/2026` (`e2e_latency_accuracy_tiou_20261205.json`) | Lịch sử `06/12/2026` (`PROGRESS.md`) | Ghi chú kiểm chứng |
| :--- | :---: | :---: | :---: | :--- |
| **Video Hit@1** | **`90.00%`** (`[85.50%, 94.00%]`) | `92.50%` | `90.00%` (non-regression) | Khớp 100% với mốc non-regression `06/12` |
| **Video Hit@5 / Recall@20** | **`99.00%` / `99.50%`** | `99.00%` / `99.50%` | `99.00%` / `99.50%` | Ổn định |
| **MRR@20 / nDCG@10** | **`0.9394` / `0.9534`** | `0.9553` / `0.9654` | `0.9390` / — | Chênh lệch phản ánh trạng thái HEAD `567c77e` (`--rules-only-eval`) |
| **Full-Chain Hit@1 (`tIoU≥0.5`)** | **`28.50%` (`57/200`)** | `29.00%` (`58/200`) | `28.50%` | `K=3`: `48.84%` (`86q`); `K≥4`: `13.27%` (`113q`); `K=2`: `0.00%` (`1q`) |
| **Given-Video Full-Chain@1** | **`32.00%`** | `32.00%` | `32.00%` | Nhất quán tuyệt đối |
| **Per-Event `tIoU ≥ 0.5`** | **`55.35%`** | `56.73%` | `55.35%` | Nhất quán với `06/12` |
| **E2E mIoU** | `N/A` *(chưa có trong `benchmark_local_unified.py`)* | `52.66%` | `51.62%` *(20q unseen prose)* | Cần bổ sung xuất `mean_tiou` vào evaluator chuẩn ở Phase 3 |
| **Latency Median / `p95` / `p99`** | **`400.24 / 442.03 / 474.49 ms`** | `385.99 / 422.68 / 452.90 ms` | `394.0 ms` (Tune) / `1,866.0 ms` (Live unseen) | Cached/Rules-only local GPU `< 480 ms` p99 |
| **Peak VRAM (Alloc / Res)** | **`1,048.81 / 1,278.0 MiB`** | `851.02 / 1,062.0 MiB` | `3,505 MiB` (Live `serve` preload) | Tách rõ serving preload vs sequential eval |

---

## 5. Blockers Hiện Tại & Quyết Định Go/No-Go

- **Blocker `B-01` (Trung bình):** `videntra dataset verify` thoát mã `2` (`No datasets registered`) do thiếu `data/datasets.json`, dù `data/datasets/activitynet` (`14,926` media) và `data/datasets/youcook2` (`1,590` media) đã có sẵn trên đĩa. Hướng xử lý ở Phase 4: kiểm toán & đồng bộ registry mà không đụng media thô.
- **Blocker `B-02` (Quan trọng — Minh bạch bằng chứng):** 4 chỉ số live unseen-query `06/12/2026` (`80.00%` VH@1, `20.00%` FC@1, `1,866 ms`, `3,505 MiB`) chỉ tồn tại dạng văn bản trong `PROGRESS.md`/`README.md`, **không có script hay JSON receipt** lưu trong repo. Cần tạo bộ đánh giá unseen-query chuẩn và có receipt ở Phase 5/9.
- **Blocker `B-03` (Nghiêm trọng — Zero Leakage):** `test_manifest.json` (`399q`) đã được chạy đọc read-only hai lần (`25/11` và `05/12`). Vì vậy trong Master Plan, tập này không còn được coi là tập kiểm thử chưa từng tiếp xúc tuyệt đối; Phase 4 sẽ kiểm toán toàn diện và thiết lập cấu trúc đối chứng sạch (`fresh_test_manifest.json` `200` video `val_1` chưa từng chạm + official ActivityNet `val_1`/`val_2`).
- **Quyết định Phase 0:** **GO** sang **Phase 1 — Refactor README & Đồng bộ Tài liệu**.
