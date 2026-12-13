# Phase 0 Reproduction & Execution-Path Parity Audit (2026-12-13)

## 1. Kiểm Chứng Tái Lập Môi Trường & Baseline Đóng Băng

| Kiểm tra | Lệnh thực thi | Kết quả xác minh |
|---|---|---|
| **Environment Doctor** | `.venv/Scripts/python.exe -B -m videntra doctor --strict` | `exit 0`, `ready_for_serving = true`, `missing_required = []`, `NVIDIA GeForce RTX 3060 Laptop GPU` (`6143.5 MiB`), `CUDA 12.6`, `Python 3.12.10` |
| **Dataset Verify** | `.venv/Scripts/python.exe -B -m videntra dataset verify` | `exit 0`, `ok = true` (`activitynet`: 200 videos, `youcook2`: 20 videos, 0 missing media/keyframes) |
| **Pip Check** | `.venv/Scripts/python.exe -m pip check` | `exit 1` (10 cảnh báo metadata đã biết: `faster-whisper`/`rapidocr-onnxruntime` đòi `onnxruntime` trong khi máy dùng `onnxruntime-gpu`; 8 cảnh báo version pin của `vietocr`) |
| **Audit Tests (`--runxfail`)** | `.venv/Scripts/python.exe -B -m pytest -q tests/test_system_audit.py --runxfail` | `21 passed, 7 failed` (khớp 100% với `docs/audit/system_review_20261213.md`) |
| **Re-score Frozen Tune 200q** | `.venv/Scripts/python.exe -B benchmark/audit_tune.py score work/experiments/audit_20261213` | `EXACT_MATCH` trên toàn bộ trường & SHA-256 so với `benchmark/system_audit_20261213.json` |

### Baseline Cố Định (`Tune 200q`, 869 events, 220 videos, Seed `20261213`)

| Phương pháp (Cấu hình đo) | Video Hit@1 / Hit@5 | Full-Chain Hit@1 | Strict Full-Chain Hit@1 | Per-Event `tIoU>=0.5` | E2E mIoU | `K>=6` (`33q`) | Latency P50 / P95 / P99 (ms) | Peak VRAM alloc / res (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tự chọn embedding (`auto`, 198 store 3-BB + 2 online `sig400`)** | 91.50% / 99.00% | 29.00% (58/200) | 8.00% (16/200) | 56.50% | 0.5235 | 0/33 (0.00%) | 720.47 / 1056.36 / 1873.55 | 527.38 / 724.00 |
| **Buộc `SigLIP2-SO400M` online (`online`, 200 online `sig400`)** | 90.50% / 98.00% | 27.50% (55/200) | 7.50% (15/200) | 51.21% | 0.4865 | 0/33 (0.00%) | 1589.62 / 2974.22 / 3958.12 | 510.80 / 540.00 |

---

## 2. Chẩn Đoán Sai Lệch Giữa 7 Đường Thực Thi

| Đường thực thi | Vị trí mã nguồn | Cấu hình thực tế & Điểm khác biệt |
|---|---|---|
| **1. CLI `videntra search`** | `src/videntra/cli.py::handle_search` | **Drift nghiêm trọng:** Không gọi `_build_unified_serve_pipeline`, không truyền `grounder_v2_dir`, `multibackbone_features_dir`, `lean_vpg_cascade=True`, `online_mb_text_encoder`, `translator`, hoặc `fast_reranker_mode`. Rơi về nhánh legacy 7-stage thay vì Lean VPG Cascade! |
| **2. Web `videntra serve`** | `src/videntra/cli.py::_build_unified_serve_pipeline` | Bật đầy đủ Lean VPG Cascade (`vpg_sota_v4/rl`, `span2d=off`, C2F top-5 `128f`, `lgbm_lambdarank`, `OnlineMultiBackboneTextEncoder` `sig400`, `Shared Qwen2.5-1.5B` + `ViT5` hoặc fallback `--rules-only`). |
| **3. API `POST /v1/search`** | `src/videntra/api/search.py::execute_search` | Chờ `SearchInferenceQueue` (FIFO 1 slot GPU), gọi `pipeline.search_with_metadata(...)`, kiểm tra `SearchRequest` chỉ `min_length=1` nên whitespace-only `"   "` lọt qua và gây HTTP 500 khi `verify_relations=True`. |
| **4. API `POST /v1/search/stream`** | `src/videntra/api/search.py::execute_search_stream` | Cùng `SearchRequest`, phát SSE `partial` sau `stage1_vpg` và `final` sau rerank qua thread worker; cùng lỗ hổng whitespace validation. |
| **5. Cached Benchmark (`auto`)** | `benchmark/audit_tune.py` (`disable_mb_text_store_lookup=False`) | Tra `text_vocab.json` trong `features/tune` → **198/200 câu** dùng vector 3-backbone lưu sẵn (`pe_bigg + pe_l + sig400`) + `lgbm_lambdarank.txt` (3-BB); chỉ 2/200 câu fallback sang `sig400` online. |
| **6. Open-Vocabulary Online Benchmark** | `benchmark/audit_tune.py` (`disable_mb_text_store_lookup=True`) | Bỏ qua `text_vocab.json` → **200/200 câu** mã hóa trực tiếp qua `OnlineMultiBackboneTextEncoder` (`sig400` 1-BB, CPU trong audit này) và `fast_reranker` tự chuyển sang `lgbm_lambdarank_1bb.txt`. Đây mới là chế độ phản ánh khả năng tổng quát hóa trên truy vấn chưa từng thấy. |
| **7. Given-Video Evaluation** | `scripts/benchmark_local_unified.py` (dòng 366–385) | Nếu `gt_vid` đã nằm trong top-20 shortlist (`rep_by_vid`) thì tái sử dụng prediction E2E (được C2F top-5 hoặc shortlist 24 video ưu tiên); chỉ gọi `filters={"video_ids": [gt_vid]}` khi `gt_vid` bị lọt khỏi top-20. Hai nhánh này khác nhau về candidate pool trong Stage 3 reranking/normalization nên cần tách bạch khi làm GV độc lập. |

### Ảnh hưởng của Text Embedding Store Lookup lên Khả Năng Tổng Quát Hóa
- Trong `src/videntra/retrieval/unified_pipeline.py` (dòng 2386, 3544–3555), tra `text_vocab.json` giúp tránh chi phí encode text và mở khóa 2 backbone offline bổ sung (`PE-Core-bigG-448`, `PE-Core-L-336`) vốn không chạy online trong 6 GB VRAM.
- Tuy nhiên, kết quả `auto` (`91.50%` VH@1, `56.50%` PE@0.5) phản ánh **hiệu năng upper-bound trên tập câu đã có 3-BB text embedding sẵn**, không tách riêng khả năng open-vocabulary thực tế (`online` `sig400`-only: `90.50%` VH@1, `51.21%` PE@0.5, chênh lệch chủ yếu ở định vị từng sự kiện `-5.29 pp` vì `vpg_sota_v4/rl` mất tín hiệu `pe_bigg` + `pe_l`).
- Mọi cải tiến ở Phase 4–10 phải đo và báo cáo **cả hai đường** (`auto` và `forced online`) để đảm bảo cải thiện tổng quát hóa cho truy vấn unseen.
