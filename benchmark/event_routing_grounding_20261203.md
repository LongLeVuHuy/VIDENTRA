# Báo cáo Sửa 4 Regression, Phép đo lại A/B/C & 3 Thử nghiệm Trên Tune (03/12/2026)

- **Thư mục receipt chi tiết (`work/`):** [`work/experiments/antigravity_review_14bd7479276f42c89fd3ae0726df9eca`](../work/experiments/antigravity_review_14bd7479276f42c89fd3ae0726df9eca)
- **Phần cứng đích:** `NVIDIA GeForce RTX 3060 Laptop GPU` (`6.144 MiB` VRAM), `32 GB RAM`, Windows Local-First.
- **Champion cố định:** `vpg_sota_v3_span2d` (`CrossModalVPGTransformer` `9.2K` + PR-DETR + Frozen-Grid 2D-IoU-Gated `g=0.20`). **Không mở `Valid-Confirm`**, giữ **`Test` và `fresh_test` niêm phong tuyệt đối**.

---

## 1. Sửa 4 Regression từ Review Độc Lập & Kết Quả Kiểm Chứng

| Hạng mục | Trước khi sửa (`8a6902f`) | Sau khi sửa | Bằng chứng & Receipt |
| :--- | :--- | :--- | :--- |
| **1. Event chain parser→grounder (`unified_pipeline.py`)** | `search()` bỏ qua `canonical_clauses`/`fallback`, tự tách lại bằng rule (20/200 lệch text; 1/200 rơi sang Sig400 online ở điều kiện A); gán cứng `relation_to_prev="before"`. | `_extract_event_chain_from_plan()` dùng thống nhất một danh sách event (`llm_compact`, `fast_sentence_split`, `canonical_clauses`, `fallback`) với `clause_id` chuẩn `e0..eK-1`, truyền đúng `temporal_edges`, ghi thật `event_clauses`, `embedding_source`, `active_mb_backbones`, `fallback_reason`. | [`test_unified_pipeline.py`](../tests/retrieval/test_unified_pipeline.py) (`18 passed`); Điều kiện A: `200/200` `pe_bigg+pe_l+sig400(store)`, `0` fallback; `B_vs_A` **`mean Jaccard = 1.0`** (`0` lệch text/relation). |
| **2. Ngữ nghĩa liên từ & PAVA (`rules.py`, `llm.py`, `vpg_transformer.py`)** | Fallback đánh mất `simultaneous` (`while`/`meanwhile`/`trong khi`), `after` bị đảo hoặc gán cứng `before`; `RELATION_TO_ID` gán mặc định `"unknown" -> 1 (before)`; `enforce_monotonic_start_order` làm phẳng `simultaneous` & đảo ngược `after`. | `split_event_clauses_with_relations` + `_build_plan_from_rule_graph` + `expand_compact_wire_to_query_graph` giữ nguyên `simultaneous`, `before`, `after`, `unknown`, phủ định, OCR, `source_span` & cạnh không liền kề; `RELATION_TO_ID["unknown"] = -1` + zero mask checkpoint-compatible; `enforce_monotonic_start_order(..., relations_to_prev=...)` bảo toàn đồng thời & đảo chiều. | `tests/query/ + test_vpg_transformer.py + test_multievent_chain.py + test_unified_pipeline.py`: **`118 passed`**. |
| **3. Hủy SSE client ngắt kết nối thật (`api/search.py`)** | `_sse_gen()` sync chặn trong `event_queue.get()`, client đóng socket trước event đầu vẫn giữ `pending=1` và chạy cả B. | `_sse_gen()` `async def` poll `event_queue.get_nowait()` + `await request.is_disconnected()` mỗi 20 ms; `SearchInferenceQueue` theo dõi `cancelled_while_waiting_count` & an toàn race cancel-vs-grant. | [`test_sse_queue.py`](../tests/api/test_sse_queue.py) (Uvicorn TCP socket thật: `pending 1->0` khi A đang bị chặn, pipeline chỉ chạy `[query_A, query_C]`). |
| **4. Bảo toàn receipt & provenance (`receipts.py`, `benchmark_*.py`)** | Default ghi đè `baseline_sse_concurrency.json`, thiếu provenance. | [`receipts.py`](../src/videntra/evaluation/receipts.py): path mặc định duy nhất theo timestamp+UUID, kiểm từ chối file tồn tại **trước** nạp model, ghi JSON chế độ `"x"`, lưu git commit/dirty/workload/queue/cache. | [`test_benchmark_receipts.py`](../tests/scripts/test_benchmark_receipts.py) (`4 passed`); [`sse_queued.json`](../work/experiments/antigravity_review_14bd7479276f42c89fd3ae0726df9eca/sse_queued.json). |

### Đo lại SSE Concurrency & Overload/Cancel (`sse_queued.json`, `max_pending=8`, `n=8` câu/mức tải)

- **Cancel thật qua TCP socket trước event đầu (`pending_before_close=1`):** `pending_after_close = 0` trong lúc A còn đang giữ slot (`active_during_cancel = 1`), `cancelled_before_inference_delta = 1`, A hoàn tất `ok`.
- **Overload Burst (`12` request đồng thời):** `9/12` thành công (`1 active + 8 pending`), `3/12` bị từ chối `HTTP 429`, `0` lỗi khác. *(Ghi chú giới hạn: receipt baseline `61dda64` trước đó đã bị ghi đè ở lượt trước nên bảng này báo cáo trung thực số đo hàng đợi hiện tại kèm kích thước mẫu `n=8`).*
- **`c=1` (`n=8`):** `ok=8/8`, `queue_wait p50/p95 = 0.78 / 1.01 ms`, `infer p50/p95 = 546.85 / 1,661.11 ms`, `TTFR p50/p95 = 2,101.66 / 3,235.98 ms`, `E2E p50/p95 = 2,294.44 / 3,663.96 ms`, VRAM `4,968.4 MiB`.
- **`c=2` (`n=8`):** `ok=8/8`, `queue_wait p50/p95 = 1,587.54 / 2,849.39 ms`, `TTFR p50/p95 = 2,778.15 / 4,692.59 ms`, `E2E p50/p95 = 2,805.86 / 4,905.12 ms`, VRAM `4,968.4 MiB`.
- **`c=4` (`n=8`):** `ok=8/8`, `queue_wait p50/p95 = 4,309.96 / 8,246.59 ms`, `TTFR p50/p95 = 6,297.36 / 10,033.55 ms`, `E2E p50/p95 = 6,433.75 / 10,077.62 ms`, VRAM `4,968.4 MiB`.

---

## 2. Phase 2 — Đo lại A / B / C + EN / VI trên Tune `200q` (`live_gap.json`)

| Phương pháp / Điều kiện | Số câu | Video Hit@1 | Full-Chain Hit@1 | `K≥4` Hit@1 (`n=113`) | Per-Event `tIoU≥0.5` | Store vs Online (`fallback`) | `p50 / p95` (ms) | Peak VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Điều kiện A (`canonical_clauses` + 3-BB Kho offline)** | `200` | 86.00% (`172/200`) | **28.00%** (`56/200`) | 16.81% (`19/113`) | **55.70%** | `200/200` `pe_bigg+pe_l+sig400(store)` (`0` fb) | 608.2 / 922.1 | 3,988.8 |
| **Điều kiện B (`canonical_clauses` + `SigLIP2-SO400M` Online)** | `200` | 86.50% (`173/200`) | 27.50% (`55/200`) | 15.93% (`18/113`) | 53.85% | `200/200` `sig400(online)` (`0` fb) | 506.2 / 807.8 | 3,958.7 |
| **Điều kiện C (Parser Serving Live + `SigLIP2-SO400M` Online)** | `200` | **87.00%** (`174/200`) | 26.00% (`52/200`) | **17.70%** (`20/113`) | 52.36% | `200/200` `sig400(online)` (`exactK=199/200`) | 712.9 / 5,043.2\* | 3,958.7 |
| **EN Paraphrases (18 câu qua Parser Live + `Sig400` Online)** | `18` | 88.89% (`16/18`) | 0.00% (`0/18`) | 0.00% (`0/12`) | 21.05% | `18/18` `sig400(online)` (`exactK=7/18`) | 3,705.2 / 4,739.5\* | 2,904.5 |
| **VI Paraphrases (18 câu qua Parser Live + `Sig400` Online)** | `18` | 72.22% (`13/18`) | 5.56% (`1/18`) | 8.33% (`1/12`) | 22.11% | `18/18` `sig400(online)` (`exactK=9/18`) | 4,027.0 / 5,100.3\* | 3,116.3 |

*\*Độ trễ điều kiện C/EN/VI ghép tuần tự 2 pha trên GPU 6 GB (`Phase 0 parse Qwen2.5-1.5B NF4` peak `1,179.0 MiB` + `Phase 1 VPG search`). Chẩn đoán nội dung `C_vs_A`: dù `199/200` cùng `K`, `92` câu khác chữ chính xác và `27` câu có token Jaccard `< 0.70` (`mean Jaccard = 0.9019`). Paired bootstrap 95%: `A->B = -0.50 pp [-5.0, +4.0]`; `B->C = -1.50 pp`; `A->C = -2.00 pp [-7.0, +3.5]`.*

---

## 3. Phase 3 — Ba Thử Nghiệm Trên Tune (Giữ Cố Định Champion `vpg_sota_v3_span2d`)

### Thử nghiệm 1 — Chấm điểm chuỗi theo cạnh quan hệ có hướng QueryGraph (`CoMET-Agent` inspired, Tune 200q path C)
- **Cơ chế (`relation_chain_scorer.py`):** Giữ nguyên shortlist & Champion `vpg_sota_v3_span2d`, trích xuất top-6 span ứng viên/sự kiện từ bản đồ chất lượng 2D IoU (candidate 0 là span Champion gốc) và tìm chuỗi tối ưu bằng beam search cộng hưởng tương thích cạnh có hướng (`before`, `after`, `simultaneous`; bỏ qua cạnh `unknown` và sự kiện thiếu bằng chứng).
- **Kết quả (`exp1_relation_chain.json`):**
  - **Tắt (`lambda_rel=0.0`):** `52/200 (26.00%)` FC@1, `K>=4: 20/113 (17.70%)`, `PE@0.5: 52.36%`.
  - **Bật tốt nhất (`lambda_rel=0.05`):** **`50/200 (25.00%)`** FC@1 (**`net = -2`**, `+5/-7`, 95% CI `[-4.5, +2.5] pp`), `K>=4: 18/113 (15.93%)`, `PE@0.5: 51.09%`, đổi `153/200` truy vấn (`p95 scoring = 24.2 ms`, peak VRAM `3,595.6 MiB`).
  - Trên `EN/VI 18 câu`: PE@0.5 nhích `+2.11 pp` (`21.05% -> 23.16%` EN, `22.11% -> 24.21%` VI) và cứu `1` chuỗi EN (`0 -> 1`).
  - **Nhận xét:** Chọn đỉnh rời rạc từ bản đồ 2D đánh mất độ mượt hồi quy liên tục có cổng `gain_thresh=0.20` của Champion; không đạt cổng nâng cấp (`net < 0`).

### Thử nghiệm 2 — Nhất quán & Đúng đắn đa ngữ Original / EN / VI trên 18 triples đã audit (`exp2_rephrased_consistency.json`)
- Audit xong trước khi xem predictions (`exp2_triples_audit_locked.json`, hiệu chỉnh 3 câu VI `-vKXPND_mD8`, `19fGZFUE7yE`, `-yOwB5rvMAo`).

| Cặp so sánh | Variant Exp 1 | Same-Video Top-1 | Different Video | Comparable Event Pairs | Extra/Missing Events | Mean Span tIoU (Same-Vid) | Parser Relation Accuracy | Both FC Hit vs GT | Consistent but Jointly Wrong |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EN vs Original C** | Tắt (`off`) | 17/18 (94.44%) | 1 | 58 | 32 | 0.6030 | 44.16% (`34/77`) | 0/18 | **13/17** |
| **EN vs Original C** | Bật (`on`) | 17/18 (94.44%) | 1 | 58 | 32 | **0.6183** | 44.16% (`34/77`) | 1/18 | **12/17** |
| **VI vs Original C** | Tắt (`off`) | 14/18 (77.78%) | 4 | 53 | 21 | 0.5807 | 42.86% (`33/77`) | 1/18 | **11/14** |
| **VI vs Original C** | Bật (`on`) | 14/18 (77.78%) | 4 | 53 | 21 | 0.5514 | 42.86% (`33/77`) | 1/18 | **10/14** |

### Thử nghiệm 3 — Tinh chỉnh biên bằng tương đồng frame–frame quanh frame neo (`CVPRW 2026 GRAIL-V`, Tune `400q` + `dense128`)

| Phương pháp (Cùng queries, anchors, cửa sổ `±4.0s`, blending, ranking) | E2E FC@1 (`400q`) | Net vs Off (CI 95%) | `GV-FC@1` | `K>=4` (`n=209`) | Sự kiện `<10s` (`473`) | Cửa sổ & Áp dụng | `decode p95` / VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Champion `vpg_sota_v3_span2d` (Tắt tinh chỉnh)** | **136/400 (34.00%)** | Baseline (`0`) | **151/400 (37.75%)** | **36/209 (17.22%)** | 156/473 (32.98%) | `0` applied | `6.48 ms` / `286.9 MiB` |
| **Nhánh Clause–Frame Cosine (`ct=0.55, ba=0.35, sq=0.55`)** | 135/400 (33.75%) | `-1` (`+0/-1`, `[-0.75, 0.0]`) | 150/400 (37.50%) | **36/209 (17.22%)** | **160/473 (33.83%)** | `61` applied (`med=39 pts`) | `7.29 ms` / `286.9 MiB` |
| **Nhánh Anchor-Frame–Frame Cosine (`ct=0.55, ba=0.35, sq=0.65`)** | **136/400 (34.00%)** | **`0`** (`+1/-1`, `[-0.75, +0.75]`) | **151/400 (37.75%)** | **36/209 (17.22%)** | **160/473 (33.83%)** | `61` applied (`med=39 pts`) | `8.19 ms` / `286.9 MiB` |

- **Kết luận Promotion Gate:** Cả Experiment 1 (`net=-2`) lẫn Experiment 3 (`net=0` anchor-frame, `net=-1` clause-frame) đều chưa vượt được ngưỡng `net > 0` trên Tune. Do đó **giữ nguyên Champion `vpg_sota_v3_span2d`**, **không mở `Valid-Confirm`**, giữ nguyên **`Test` và `fresh_test` niêm phong**.
