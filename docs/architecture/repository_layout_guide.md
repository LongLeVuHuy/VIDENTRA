# Cấu Trúc Repository & Chính Sách Mã Nguồn (`repository_layout_guide`)

Repository chính thức của **VIDENTRA** nằm trên nhánh `main`, tổ chức theo kiến trúc tự mô tả (`self-documenting`), tách biệt hoàn toàn mã nguồn thực thi, tập validation/test và dữ liệu media lớn ngoài Git.

## 1. Cấu Trúc Thư Mục Hiện Hành

```text
VIDENTRA/
├── pyproject.toml                   # Package metadata, entrypoint CLI `videntra`, pytest settings
├── requirements.txt                 # Thư viện Python khóa tương thích CPU & CUDA 12.6
├── .env.example                     # Mẫu biến môi trường VIDENTRA_* (Device, DB, FAISS, LLM, VLM)
├── AGENTS.md                        # Quy tắc Zero Leakage 3 phân vùng, Timeline VFR & Clean Naming
├── README.md                        # Kiến trúc tổng quan, sơ đồ Offline/Online, công thức & benchmark
├── PROJECT.md                       # Danh mục chi tiết các package, scripts và milestones đã hoàn thành
├── .github/workflows/ci.yml         # CI tự động chạy `videntra doctor` + `pytest -q` trên Python 3.12
│
├── src/videntra/
│   ├── __main__.py & cli.py         # CLI `videntra` (`doctor`, `dataset`, `serve`, `search`, ...)
│   ├── config/                      # SSOT paths.py, device.py (VIDENTRA_* auto-detect), ingestion.py (`hybrid_adaptive`)
│   ├── contracts/                   # Typed schemas & JSON validators (`dataset`, `media_asset`, `frame_record`, ...)
│   ├── registry/                    # DatasetRegistryManager (`data/datasets/<id>/`), MediaResolver (GT isolation)
│   ├── ingestion/                   # PyAV probe, presentation-order decode, IngestionJobManager atomic resume
│   ├── timeline/                    # 0-based presentation-order PTS ledger & time_base mapping
│   ├── sampling/                    # HybridAdaptiveSampler (`hybrid_adaptive` + 63-AC pHash), OCR probes, compare
│   ├── encoders/                    # SigLIP2, `siglip2_so400m_text_only` (`extract_sig400_text_only`) & `CrossSpaceTextProjector`
│   ├── ocr/                         # Text detection, GeneralOCR / VietOCR routing & tracking
│   ├── asr/                         # Silero VAD, Faster-Whisper (`FasterWhisperTranscriber`) / PhoWhisper, script-drift guard & timeline alignment
│   ├── evidence/                    # Chuẩn hóa NFC / `normalize_ocr_text_for_index` / unaccented text & evidence store
│   ├── indexing/                    # Augmented 864d vectors (SigLIP2+YOLO NMS), FAISS, FTS5, snapshots
│   ├── query/                       # QueryComplexityGate, RuleBasedParser (<1ms), Qwen2.5-1.5B (+ Coverage Guard), translator.py (`ViT5` CPU + `Opus-MT VI->EN`)
│   ├── retrieval/                   # unified_pipeline.py (SSOT V4-RL Cascade K>=1 + Lexical FTS5/E5 + Prefilter + Peak Keyframe), videoprism_branch.py, alignment.py
│   ├── relations/                   # SpatialActionVerifier (2D bbox + DP) & three-valued relation matching
│   ├── localization/                # Temporal proposal, boundary contrast refinement, Soft-NMS, span_grounder.py, vpg_transformer.py (`vpg_sota_v4/rl` + W1 RL + peak calibration)
│   ├── ranking/                     # fast_reranker.py (`LightGBM LambdaRank 1-BB/3-BB` + Narration Faithfulness + Hubness + Sinkhorn OT), relevance_feedback.py (Rocchio/MMR), vlm_reranker.py (tùy chọn), learned_ranker.py
│   ├── runtime/                     # AdmissionController & DeadlineBudget (bảo toàn 6GB VRAM)
│   ├── storage/                     # SQLite WAL + FTS5 OfflineMetadataStore (`database.py`)
│   ├── api/                         # FastAPI (`search`, `media` Range 206 + H.264 clip-only, `frames`, `exports` strict `video_id,frame_index`, White Minimalist VBS UI)
│   └── evaluation/                  # Evaluator độc lập (`multievent_evaluator.py`), provenance SHA-256, OOF GroupKFold, split lock (cô lập khỏi runtime)
│
├── scripts/                         # Xem `scripts/README.md` (benchmark, chẩn đoán/huấn luyện Grounder, ingest, cloud workers, kiểm toán)
├── tests/                           # Bộ kiểm thử unit & integration phân theo đúng module `tests/<module>/`
├── configs/                         # Xem `configs/README.md`
│   ├── ingestion/                   # `default_ingestion_sampling.json` (cấu hình lấy mẫu `hybrid_adaptive`)
│   └── local/asset_roots.example.json
├── models/
│   ├── ranking/videntra_ltr.json    # Trọng số 32d Monotonic LightGBM (phiên bản nhỏ tracked trong Git)
│   └── {asr,detection,llm,ocr,siglip2,siglip2_so400m_text_only,translation}/  # Weights nặng ngoài Git (`.gitignore`)
├── benchmark/                       # Xem `benchmark/README.md` (`activitynet_videocomp_benchmark_results.*`, `local_unified_benchmark_results.*`)
│   └── archive/                     # Lưu trữ mốc lịch sử để đối chiếu hồi quy (không xóa)
├── data/                            # Dữ liệu runtime (media/FAISS/DB ngoài Git)
│   ├── datasets/<id>/               # Tập khép kín theo `dataset_id`
│   ├── processed/                   # `catalog/`, `visual_keyframes/`, `visual_clips/`, `text_evidence/`
│   └── cache/                       # `query_embeddings/`, `query_plans/`, `calibration/`
├── validation/                      # Nhãn validation (`Tune` 40% & `Valid-Confirm` 40%) — tách khỏi test
├── test_queries/                    # Nhãn test niêm phong (`Test` 20%) — chỉ chấm benchmark cuối 1 lần
├── work/                            # Artifact thực nghiệm ActivityNet Captions, VideoComp & benchmark keyframe (ngoài Git phần nặng)
└── docs/                            # Xem `docs/README.md` để biết thứ tự đọc & mức độ quan trọng
    ├── README.md                    # Bản đồ toàn bộ tài liệu & hướng dẫn đọc cho người mới
    ├── PROGRESS.md                  # Nhật ký tiến độ & các kết quả benchmark đã chạy
    ├── architecture/                # `repository_layout_guide.md`, `storage_and_database_schema.md`, `data_contracts_and_timestamps.md`, `pipeline_architecture.md`
    ├── plans/                       # `full_chain_hit1_improvement_plan.md`, `implementation_roadmap.md`
    └── schemas/                     # JSON Schema contracts & fixtures mẫu
```

## 2. Chính Sách Tổ Chức & Đặt Tên

1. **Tên chuẩn sạch, không gắn hậu tố phiên bản dư thừa:** Các phương pháp và file đã chốt sử dụng tên chuẩn trực tiếp (`hybrid_adaptive`, `videntra_ltr.json`, `rebuild_corpus_hybrid_adaptive.py`, `run_activitynet_videocomp_pipeline.py`, `run_activitynet_grounder_upgrade.py`, `test_ranking_upgrades.py`). Chỉ giữ alias tương thích ngược trong `config/` để không làm gãy snapshot cũ.
2. **Đường dẫn runtime qua `VIDENTRA_*` & `paths.py`:** Không hardcode đường dẫn cá nhân hay đường dẫn legacy; mọi artifact runtime đi qua `src/videntra/config/paths.py` và biến môi trường `.env`.
3. **Cách ly tuyệt đối Ground Truth & Heavy Binaries:**
   - Module `src/videntra/retrieval/`, `sampling/`, `ranking/` không bao giờ đọc thư mục `validation/` hay `test_queries/` hoặc nhận GT timestamp.
   - `raw media`, `.db`, `.faiss`, `.npy`, `.pt`, `.venv`, `.env`, `work/` nặng không đưa vào Git.
4. **Kiểm thử theo module:** Mọi thay đổi mã nguồn phải giữ mã gọn, không lặp logic, xóa sạch file/thư mục tạm phát sinh sau khi chạy, và kiểm chứng bằng `python -m videntra doctor --strict`, `python -m videntra dataset verify`, `pytest -q`.
