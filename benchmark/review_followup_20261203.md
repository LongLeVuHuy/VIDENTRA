# Báo Cáo Kiểm Chứng & Nâng Cấp Truy Vấn Live VIDENTRA (03/12/2026)

- **Ngày thực hiện:** `2026-12-03`
- **Phần cứng:** `NVIDIA GeForce RTX 3060 Laptop GPU (6.144 MiB VRAM)`, `32 GB RAM` (chạy cục bộ 100%, tuần tự 1 model/pha khi benchmark, co-resident NF4 khi đo serving SSE).
- **Zero Leakage:** Tuyệt đối chỉ tinh chỉnh/ablation trên `Tune`; giữ `Valid-Confirm` đóng (0 lần mở thêm), giữ `test_manifest.json` và `fresh_test_manifest.json` niêm phong.
- **Receipts gốc:**
  - Tổng hợp nhẹ: [`benchmark/review_followup_20261203.json`](review_followup_20261203.json)
  - Khoảng cách benchmark vs live query (sau fix): `work/experiments/live_query_gap_20261203/live_query_gap_after_fix.json` (và baseline trước fix `live_query_gap_receipt.json`)
  - Ablation tinh chỉnh biên đơn sự kiện (`Tune 400q`): `work/experiments/boundary_refine_20261203/tune_ablation.json`
  - Đo tải đồng thời SSE `1/2/4`: `work/experiments/sse_concurrency_20261203/baseline_sse_concurrency.json` & `queued_sse_concurrency.json`

---

## 1. Sửa Mẫu Số Gallery & 4 Test Lỗi

- **Kiểm đếm từ manifest & feature store (`scripts/run_activitynet_videocomp_pipeline.py`):**
  - `Tune`: `1.066` `video_item_ids` trong store, `400` `gallery_video_ids` ActivityNet, `400` ID gallery có đặc trưng `full::<id>`.
  - `Valid-Confirm`: `1.078` `video_item_ids` trong store, `400` `gallery_video_ids` ActivityNet, `400` ID gallery có đặc trưng `full::<id>`.
  - Đã cập nhật phân biệt rõ số câu, số video xếp hạng Stage 1 (`400`) và số item trong feature store (`1.066` / `1.078`) tại [`README.md`](../README.md) §5.2 và [`benchmark/vpg_chain_upgrade_ablation_20261203.md`](vpg_chain_upgrade_ablation_20261203.md) §5.
- **Sửa 4 test lỗi (môi trường Windows cục bộ không có `ffmpeg`/`ffprobe` trên PATH):**
  1. [`tests/evaluation/test_split_lock.py`](../tests/evaluation/test_split_lock.py): cập nhật import `resolve_canonical_source_group` và `assign_connected_source_groups` từ `videntra.evaluation.provenance`.
  2. [`tests/retrieval/test_bugfixes_phase7.py`](../tests/retrieval/test_bugfixes_phase7.py): gán `mock_pipeline.query_decomposer = None` và `mock_pipeline.video_durations = {}` để trả `parser_status` (`str`) và `query_graph` (`dict`) hợp lệ.
  3. [`tests/sampling/test_keyframe_upgrades.py`](../tests/sampling/test_keyframe_upgrades.py): giữ nguyên nhánh `ffmpeg -output_ts_offset 5` khi có binary trên PATH (CI Linux) và bổ sung fallback PyAV (`av 19.0.2`, `mpeg4` PTS offset `5000`) khi thiếu `ffmpeg`.
  4. [`tests/timeline/test_extended_fixtures.py`](../tests/timeline/test_extended_fixtures.py): truyền `shared_origin` từ PTS đầu của video stream (thay cho `Fraction(0, 1)` khi PyAV dịch PTS dương để tránh âm) và kiểm tra cả JSONL round-trip `AudioMap.to_jsonl`/`from_jsonl` bên cạnh `tests/timeline/test_maps.py` (`+350.000 µs`).
- **Kết quả kiểm thử:** Nhóm 5 tệp sửa đạt **`9 passed in 11.59s`**; toàn bộ suite sau hoàn tất đạt **`719 passed, 3 warnings in 89.68s`** (so với mốc cũ `708 passed, 4 failed`).

---

## 2. Đo Khoảng Cách Benchmark vs Truy Vấn Live (`Tune 200q` & `18` Cặp EN/VI)

- **Parity Sig400 (`n=50` mệnh đề Tune):** `cuda cos min=0.999999, med=0.999999, mean=0.999999 (L2 max=0.001765)`; `cpu cos min=0.999996, med=0.999999, mean=0.999999 (L2 max=0.002895)`.
- **Sửa lỗi đường live phát hiện trong đối chứng:**
  1. `split_fallback_event_clauses` trong [`src/videntra/query/llm.py`](../src/videntra/query/llm.py): khi `LLM` quá hạn/lỗi rơi về `fallback`, bộ rule cũ thường chỉ giữ 1 động từ đơn lẻ (ví dụ `('eats',)`). Bộ tách đa sự kiện EN/VI mới đảm bảo `exactK = 199/200` trên `Tune 200q` và giữ hợp đồng `validate("query_graph", ...)`.
  2. `soft_deadline_ms` trong `LocalSmallLLMBackend.generate()`: tạo khoảng đệm `150 ms` cho `DeadlineStoppingCriteria` trước `future.result(timeout=...)` để tránh thread GPU giữ khóa `_infer_lock` sang các truy vấn kế tiếp.

| Điều kiện (`vpg_sota_v3_span2d` gated, không VLM) | Mẫu | `VH@1` | `FC@1` (`tIoU≥0.5`) | `GV FC@1` | `PE` | `K=3` | `K≥4` | `exactK` | `p50 / p95` (ms) | VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A.** Mệnh đề chuẩn + 3-BB store | `200q` | 172/200 (`86,00%`) | 55/200 (`27,50%`) | `32,00%` | `55,58%` | 37/86 | 18/113 | 200/200 | `608,0 / 1.004,4` | `3.988,0` |
| **B.** Mệnh đề chuẩn + `Sig400` online | `200q` | 177/200 (`88,50%`) | 55/200 (`27,50%`) | `31,50%` | `52,59%` | 37/86 | 18/113 | 200/200 | `555,6 / 907,7` | `3.958,7` |
| **C.** Câu thô + parser live + `Sig400` online | `200q` | 174/200 (`87,00%`) | 52/200 (`26,00%`) | `31,50%` | `52,70%` | 32/86 | 20/113 | 199/200 | `766,7 / 5.119,5` | `3.958,7` |
| *Đối chứng con `sub18` (A / B / C)* | `18q` | `14 / — / 15` | `4 / 5 / 4` | — | — | — | — | — | — | — |
| **EN.** Diễn đạt lại tiếng Anh tự nhiên | `18q` | 16/18 (`88,89%`) | 0/18 (`0,00%`) | `0,00%` | `24,21%` | 0/6 | 0/12 | 7/18 | `3.795,2 / 4.777,4` | `2.905,4` |
| **VI.** Diễn đạt lại tiếng Việt tự nhiên | `18q` | 12/18 (`66,67%`) | 1/18 (`5,56%`) | `11,11%` | `15,79%` | 0/6 | 1/12 | 8/18 | `4.332,6 / 5.014,2` | `2.905,4` |

- **Paired Bootstrap CI 95% theo `source_group_id`:** `A→B FC@1 = +0,00 pp [-4,50, +4,50]` (`+10/-10`); `B→C FC@1 = -1,50 pp [-5,50, +3,00]` (`+8/-11`); `C→EN = -22,22 pp [-44,44, -5,56]` (`+0/-4`); `C→VI = -16,67 pp [-33,33, 0,00]` (`+0/-3`).
- **Kết luận chẩn đoán:** Với mệnh đề tiếng Anh tách chuẩn, `Sig400` online đạt `FC@1` tương đương 3-BB store (`55/200`), chỉ giảm nhẹ `PE` (`-2,99 pp`). Khoảng cách trải nghiệm thực tập trung chủ yếu ở **tách sai số sự kiện `K` trên câu run-on (`exactK = 7/18` EN, `8/18` VI)** và **khoảng cách ngữ nghĩa tiếng Việt ở `Sig400`/VPG** (`VH@1` giảm còn `66,67%`, `PE = 15,79%`).

---

## 3. Thử Tinh Chỉnh Biên Đúng Một Sự Kiện Thiếu Đồng Thuận (`Tune 400q`)

- **Thiết kế & TDD (`tests/localization/test_vpg_transformer.py`: `35 passed`):** Thêm `refine_single_disagreement_event_with_dense_pts` trong [`src/videntra/localization/vpg_transformer.py`](../src/videntra/localization/vpg_transformer.py), chỉ sửa tối đa 1 sự kiện có `seed_consensus` thấp nhất bằng cực đại tương đồng 3-BB trên PTS `tune_dense128`, bảo toàn nguyên vẹn thứ tự và mọi sự kiện còn lại.
- **Baseline đóng băng `vpg_sota_v3_span2d` (`gated g=0.20, b=1.0`) trên `Tune 400q` (`397` video `tune_dense128`):**
  `VH@1 = 360/400`, `E2E FC@1 = 136/400 (34,00%)`, `GV FC@1 = 151/400`, `K≥4 = 36/209`, sự kiện `< 10s = 156/473 (32,98%)`, `1-miss = 91`, `fwd_p95 = 127,24 ms`, `decode_p95 = 6,50 ms`, `VRAM = 286,92 / 396,0 MiB`.
- **Sweep 27 cấu hình (`consensus_thresh ∈ {0.55, 0.65, 0.75}`, `blend_alpha ∈ {0.35, 0.50, 0.75}`, `score_quantile ∈ {0.55, 0.65, 0.75}`):**
  - Độ phủ cửa sổ dense128 tốt (`window_pts_count`: `min=7`, trung vị `39–42`, `max=128`, `0` ca thiếu coverage), tỷ lệ đúng sự kiện `< 10s` nhích nhẹ lên `160–169/473`.
  - Tuy nhiên **cả 27 cấu hình đều có `net Full-Chain ≤ -1`** (`135/400` ở `ct=0.55, ba=0.35` với `net=-1, CI=[-0,75, 0,00]` xuống tới `104/400` ở `ct=0.75, ba=0.75` với `net=-32, CI=[-11,25, -5,00]`), `best_gate_candidate = False`.
- **Quyết định:** **Giữ cổng `Valid-Confirm` đóng và giữ nguyên Champion `vpg_sota_v3_span2d` (`gated g=0.20, b=1.0`)**.

---

## 4. Đo Tải Đồng Thời SSE (`1 / 2 / 4`) & Hàng Đợi Hữu Hạn Dùng Chung

- **Hạ tầng triển khai (`src/videntra/api/search.py` & `unified_pipeline.py`):**
  - Tách timing `queue_wait_ms`, `lock_wait_ms`, `inference_ms`, `ttfr_ms`, `elapsed_ms`, `first_event_type`.
  - Thêm `SearchInferenceQueue(max_concurrency=1, max_pending=8)` dùng chung cho cả `POST /v1/search` và `POST /v1/search/stream`: trả **`HTTP 429`** (`Retry-After: 1`) trước SSE headers khi đầy, hủy job khi client ngắt trước lượt, giải phóng slot an toàn trong `try/finally`. Kiểm thử barrier [`tests/api/test_sse_queue.py`](../tests/api/test_sse_queue.py) + API/phase7 đạt **`70 passed in 21.10s`**.

| Chế độ & Tải | Cold Start (TTFR / E2E) | `ok` | `fallback` LLM | `first_event` | `queue_wait p50/p95` (ms) | `infer p50/p95` (ms) | `TTFR p50/p95` (ms) | `E2E p50/p95` (ms) | Peak VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline `c=1`** | `5.671,5 / 5.675,6 ms` | 8/8 | `0` | `8 partial` | `0,0 / 0,0` | `555,3 / 1.777,1` | `1.935,4 / 2.937,2` | `2.101,4 / 3.536,6` | `4.968,4` |
| **Baseline `c=2`** | — | 8/8 | **`7`** | `7 partial, 1 final` | `0,0 / 2.035,1` | `733,1 / 3.029,0` | `1.775,3 / 6.547,9` | `2.703,5 / 6.567,2` | `4.978,8` |
| **Baseline `c=4`** | — | 8/8 | **`9`** | `7 partial, 1 final` | `859,5 / 1.045,7` | `615,1 / 2.232,4` | `1.869,9 / 5.736,0` | `1.918,9 / 5.738,1` | `4.977,2` |
| **Queued `c=1`** | `5.697,1 / 5.700,5 ms` | 8/8 | **`0`** | `8 partial` | `0,7 / 0,8` | `574,4 / 1.624,1` | `2.071,9 / 3.169,6` | `2.360,4 / 3.550,6` | **`4.968,4`** |
| **Queued `c=2`** | — | 8/8 | **`0`** | `8 partial` | `1.472,2 / 2.632,2` | `332,1 / 485,2` | `2.618,6 / 4.433,3` | `2.639,7 / 4.626,2` | **`4.968,4`** |
| **Queued `c=4`** | — | 8/8 | **`0`** | `8 partial` | `3.580,5 / 5.504,6` | `318,6 / 501,7` | `5.601,2 / 6.928,5` | `5.613,9 / 7.110,1` | **`4.968,4`** |

- **Kiểm tra quá tải & hủy (`--test-overload-cancel`):**
  - `cancel_check`: client ngắt sau `455,6 ms` (`ReadTimeout`), request song song hoàn tất `ok`.
  - `burst_12` (`max_pending=8`, `max_concurrency=1`): **`9` thành công, `3` bị từ chối `HTTP 429`, `0` lỗi khác**.
- **Kết luận:** `SearchInferenceQueue` loại bỏ hoàn toàn xung đột khóa `LLM._infer_lock` ở tải `c=2/4` (`fallback` giảm từ `7/9` về `0`), giữ đỉnh VRAM cố định `4.968,4 MiB` (`< 5 GiB`) và bảo vệ server bằng mã `429`.
