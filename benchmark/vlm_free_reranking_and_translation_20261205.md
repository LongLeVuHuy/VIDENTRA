# Báo cáo Benchmark VLM-Free Reranking, Interactive Feedback & Dịch Thuật VI→EN (`05/12/2026`)

## 1. Động lực & Cấu hình Thử nghiệm (Zero Leakage & Local RTX 3060 6GB)

- **Vấn đề của Online VLM Rerank:** Ở kiến trúc trước, `Qwen2.5-VL-3B-Instruct 4-bit NF4` giúp đẩy `Video Hit@1` từ ~88.5% lên 94.0%, nhưng gây độ trễ **`p99 = 2,788.3–3,885.9 ms`**, tiêu tốn **`~3.5 GiB` VRAM** cộng dồn (tổng ~`4.83 GiB / 6 GiB`), tăng thời gian boot lên **`~57s`** và khóa đồng thời **`concurrency = 1`**.
- **Giải pháp mới (VLM-Free + Human-in-the-Loop + VI→EN):** Loại bỏ hoàn toàn VLM khỏi đường truy vấn trực tuyến, dồn năng lực vào các thuật toán và mô hình xếp hạng siêu nhẹ (`< 1 ms` CPU rerank) để đưa video đúng lên Top-1/Top-5 nhanh gấp **~7–8×**, đồng thời tích hợp **Dịch thuật `VI→EN`** và **Phản hồi Tương tác Tức thì (`+ Giống` / `− Loại`, `< 2 ms`)**.
- **Chống rò rỉ dữ liệu tuyệt đối (`40/40/20` theo `source_group_id`):**
  - Query Bank (`2,400` truy vấn + `8,858` mệnh đề, `query_bank_train_clean.npz`) và các mô hình xếp hạng (`lgbm_lambdarank.txt`, `cross_video_set_reranker.pt`) chỉ học trên **`train_clean` (`2,400` video, `0` giao cặp `source_group_id` với mọi tập đánh giá)**.
  - Toàn bộ thử nghiệm thành phần & tổ hợp chỉ chạy trên **`Tune 200q`** (`220` video cục bộ) và **`Tune 400q`** (`400` video 3-Backbone).
  - Tập **`Valid-Confirm 400q`** chỉ mở **duy nhất 1 lần (single-shot)** cho Champion đã khóa trên `Tune`. Hai tập **`Test`** và **`fresh_test`** giữ niêm phong tuyệt đối.
- **Phần cứng kiểm chứng:** `NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)`, `32 GB RAM`. Dữ liệu gốc hợp nhất từ [vlm_free_reranking_and_translation_20261205.json](vlm_free_reranking_and_translation_20261205.json).

---

## 2. Bảng 1 — So sánh Toàn bộ Phương pháp VLM-Free & Tổ hợp trên `Tune 200q` (`220` Video Cục bộ)

| Nhóm / Biến thể | Video Hit@1 | Hit@5 | MRR@20 | Full-Chain@1 | Delta VH@1 vs Baseline (95% CI) | Latency Median (Pool E2E) | Peak VRAM Alloc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline không VLM (3-BB thô + VPG z-score)** | 89.00% (`178/200`) | 98.50% | 0.9360 | 28.00% | — | 181.3 ms | 379.8 MiB |
| **M1 — Hubness Suppression (CSLS/DIS + X-Pool + Spaced-Top2)** | 89.00% | 99.00% | 0.9371 | 28.00% | +0.00% `[-1.50%, +1.50%]` | 181.2 ms | 379.8 MiB |
| **M2 — Monotonic Temporal DP + Sinkhorn Partial OT** | 91.00% | 99.00% | 0.9470 | 28.50% | +2.00% `[+0.00%, +4.50%]` | 181.4 ms | 379.8 MiB |
| **M3 — VPG Sharpness (ABRR) + Seed Consensus + k-Reciprocal** | 88.00% | 98.50% | 0.9311 | 27.50% | -1.00% `[-3.00%, +1.00%]` | 181.6 ms | 379.8 MiB |
| **M4 đơn lẻ — Offline VLM Dense Narration (0 ms VLM online)** | 65.50% | 95.00% | 0.7840 | 19.50% | -23.50% `[-30.00%, -16.50%]` | 181.3 ms | 379.8 MiB |
| **Tổ hợp Training-Free (`M1 + M2`)** | 90.50% | 99.00% | 0.9448 | 28.00% | +1.50% `[-0.50%, +4.00%]` | 181.3 ms | 379.8 MiB |
| **Tổ hợp Training-Free (`M1 + M2 + M3`)** | 90.50% | 99.00% | 0.9458 | 28.00% | +1.50% `[+0.00%, +3.50%]` | 181.4 ms | 379.8 MiB |
| **Tổ hợp Training-Free + M4 (`M1 + M2 + M3 + Offline Narration`)** | 92.00% | **99.50%** | 0.9513 | **29.50%** | +3.00% `[-0.01%, +6.50%]` | 181.3 ms | 379.8 MiB |
| **M5a — LightGBM LambdaRank 31 đặc trưng (CHAMPION)** | **93.00%** (`186/200`) | 99.00% | **0.9580** | 29.00% | **+4.00%** `[+1.00%, +7.50%]` *(sig)* | 181.8 ms | 379.8 MiB |
| **M5a + M4 (`LightGBM LambdaRank + Offline Narration`)** | 92.50% | **99.50%** | 0.9565 | 29.00% | +3.50% `[+0.50%, +7.00%]` *(sig)* | 181.6 ms | 379.8 MiB |
| **Tổ hợp `M1+M2+M3 + M5a (LightGBM LambdaRank)`** | 92.50% | 99.00% | 0.9563 | 28.50% | +3.50% `[+0.50%, +7.00%]` *(sig)* | 181.7 ms | 379.8 MiB |
| **M5b — Cross-Video Set Transformer** | 85.00% | 98.00% | 0.9118 | 27.00% | -4.00% `[-7.50%, -1.50%]` | 182.3 ms | 379.8 MiB |
| **Tổ hợp `M1+M2+M3 + M5b`** | 88.50% | 98.50% | 0.9329 | 28.00% | -0.50% `[-2.50%, +1.00%]` | 182.5 ms | 379.8 MiB |
| **Tổ hợp `M1+M2+M3 + M5a + M5b`** | 89.00% | 99.00% | 0.9377 | 28.00% | +0.00% `[-2.00%, +2.00%]` | 183.8 ms | 379.8 MiB |
| **Tổ hợp `M1+M2+M3 + M5a + M5b + M4`** | 92.00% | **99.50%** | 0.9531 | 29.00% | +3.00% `[+0.50%, +6.00%]` *(sig)* | 183.7 ms | 379.8 MiB |

### Kiểm chứng Production E2E (`UnifiedMultimodalSearchPipeline` thật qua `scripts/benchmark_local_unified.py`, `Tune 200q`):

| Cấu hình Production Pipeline (`RTX 3060 6GB`) | Video Hit@1 | Hit@5 | MRR@20 | nDCG@10 | Full-Chain@1 | Per-Event tIoU≥0.5 | E2E Median / Mean / p99 | Peak VRAM Alloc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Production (Không VLM, trước nâng cấp)** | 88.00% | 99.00% | 0.9286 | — | 28.50% | 54.55% | 1,126.0 / 1,207.9 / 2,234.9 ms | — |
| **Champion Production (`LightGBM LambdaRank`, Không VLM)** | **92.50%** (`185/200`) | **99.00%** | **0.9553** | **0.9654** | **29.00%** (`58/200`) | **56.73%** | **358.95 / 364.30 / 437.26 ms** | **851.02 MiB** |

*(Ghi chú Offline VLM Narration `M4`: tối ưu hóa batched `batch_size=4, 6 frames 2×3, max_new_tokens=48` đạt tốc độ **`1,070.0 ms/video`**, `peak VRAM = 2,434.27 MiB`, hoàn thành đủ 220/220 video trong ~3.7 phút và tốn `0 ms` VLM lúc truy vấn online.)*

---

## 3. Bảng 2 — Đối chứng 3-Backbone Độc Lập (`Tune 400q` & Single-Shot `Valid-Confirm 400q`)

| Tập & Phương pháp | Video Hit@1 | Hit@5 | MRR@20 | Full-Chain@1 | Delta VH@1 vs Baseline (95% CI) | Sig? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Tune 400q` — Baseline không VLM** | 78.25% | 97.25% | 0.8666 | 30.75% | — | — |
| **`Tune 400q` — M1 (Hubness CSLS/DIS + X-Pool)** | 78.75% | 97.50% | 0.8715 | 31.25% | +0.50% `[-2.00%, +3.00%]` | No |
| **`Tune 400q` — M2 (Temporal DP + Sinkhorn OT)** | 79.25% | 98.25% | 0.8786 | 30.50% | +1.00% `[-2.00%, +4.00%]` | No |
| **`Tune 400q` — M3 (VPG Conf + k-Reciprocal)** | 77.25% | 97.50% | 0.8618 | 31.25% | -1.00% `[-3.50%, +1.50%]` | No |
| **`Tune 400q` — Training-Free (`M1 + M2`)** | 79.50% | 98.00% | 0.8799 | 31.50% | +1.25% `[-1.51%, +4.00%]` | No |
| **`Tune 400q` — Training-Free (`M1 + M2 + M3`)** | 80.25% | 98.00% | 0.8845 | 31.25% | +2.00% `[-0.75%, +4.75%]` | No |
| **`Tune 400q` — M5a LightGBM LambdaRank (CHAMPION)** | **86.25%** | 98.50% | **0.9149** | **34.25%** | **+8.00%** `[+5.00%, +11.00%]` | **Yes** |
| **`Tune 400q` — `M1+M2+M3 + M5a`** | 85.00% | **98.75%** | 0.9098 | 33.50% | +6.75% `[+4.00%, +9.51%]` | Yes |
| **`Tune 400q` — M5b Set Transformer** | 70.00% | 97.25% | 0.8169 | 28.25% | -8.25% `[-12.25%, -4.50%]` | No |
| **`Tune 400q` — `M1+M2+M3 + M5a + M5b`** | 83.25% | 98.50% | 0.8977 | 33.25% | +5.00% `[+2.00%, +8.00%]` | Yes |
| **`Valid-Confirm 400q` (Single-Shot) — Baseline không VLM** | 81.25% | 98.00% | 0.8824 | **30.50%** | — | — |
| **`Valid-Confirm 400q` (Single-Shot) — M5a LightGBM LambdaRank** | **85.50%** | **99.00%** | **0.9129** | 30.25% | **+4.25%** `[+1.50%, +7.00%]` | **Yes** |

**Top Đặc trưng Đóng góp Gain của LightGBM LambdaRank:** `dis_z` (14,892.8), `vpg_span_align_z` (9,098.4), `csls_z` (6,181.8), `gap_to_top1` (1,335.1), `base_3bb_z` (1,111.7), `clause_min_match` (530.6), `sinkhorn_ot_score` (517.8), `k_reciprocal_score` (457.7). Điều này chứng minh khử hubness không đối xứng (`DIS` + `CSLS`) kết hợp nhất quán chuỗi sự kiện VPG và tối ưu thứ tự/vận chuyển (`Temporal DP`, `Sinkhorn OT`) giải quyết tận gốc bài toán video trung tâm đánh cắp Top-1 mà không cần VLM.

---

## 4. Bảng 3 — Phản hồi Tương tác Tức thì (`Rocchio/Bayesian RF`) & Đa dạng hóa (`MMR`, `Tune 200q`)

| Cơ chế | Tập đánh giá | Tỷ lệ Cứu lên Top-1 | Latency Median / p99 | Tác động Phụ trợ |
| :--- | :---: | :---: | :---: | :--- |
| **Negative-Only Feedback (loại #1 sai)** | Nhóm rớt Top-1 ở Hạng 2–5 (`n=19`) | **73.68%** (`14/19`) | **1.03 ms / 1.12 ms** *(HTTP UI thực tế: 1.4 ms)* | 0 re-encode GPU, chạy 100% trên CPU |
| **Positive + Negative Feedback (`+ Giống`, `− Loại`)** | Nhóm rớt Top-1 ở Hạng 2–5 (`n=19`) | **100.00%** (`19/19`) | **1.03 ms / 1.12 ms** | Đẩy tức thì video mục tiêu lên hạng #1 |
| **MMR Diversity (`lambda=0.85`, Top-10)** | Toàn bộ `200` truy vấn `Tune` | Giữ Top-1: **100.0%** | `< 0.5 ms` CPU | Độ đa dạng Top-10 tăng `0.3148 → 0.3188` |

---

## 5. Bảng 4 — Benchmark Dịch thuật Truy vấn Tiếng Việt → Tiếng Anh (`VI 18q`)

| Cấu hình Dịch thuật | Video Hit@1 | Hit@5 | MRR@20 | Khớp Top-1 bản EN | Độ trễ Dịch Median (p95) | Peak VRAM Dịch | Giấy phép (License) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tham chiếu Tiếng Anh gốc (`en_ref`)** | 94.44% (`17/18`) | 100.00% | 0.9722 | — | 0.0 ms | 0.0 MiB | N/A |
| **Không dịch (Tiếng Việt thô qua SigLIP2)** | 83.33% (`15/18`) | 94.44% | 0.8802 | `15/18` | 0.0 ms | 0.0 MiB | N/A |
| **`Helsinki-NLP/opus-mt-vi-en` (CPU)** | **88.89%** (`16/18`) | 88.89% | **0.8974** | **16/18** | 591.91 ms (917.64 ms) | **0.0 MiB** | **Apache-2.0** |
| **`Helsinki-NLP/opus-mt-vi-en` (CUDA FP16 — CHAMPION)** | **88.89%** (`16/18`) | 88.89% | **0.8974** | **16/18** | **461.17 ms** *(cache `0.0 ms`)* | **151.49 MiB** | **Apache-2.0** |
| **`vinai/vinai-translate-vi2en-v2` (CUDA FP16)** | 83.33% (`15/18`) | 94.44% | 0.8968 | 15/18 | 817.37 ms (1,268.97 ms) | 834.27 MiB | `AGPL-3.0` |
| **`Qwen2.5-1.5B-Instruct` 4-bit NF4 (CUDA)** | **94.44%** (`17/18`) | **100.00%** | **0.9556** | **16/18** | 2,990.91 ms (4,077.53 ms) | 1,201.59 MiB | Apache-2.0 |

*(Kiểm chứng Web Workstation thực tế via `/browser` với `videntra serve --backend unified`: hiển thị `VLM: Off (Low-Latency)`, `FastRerank(lgbm_lambdarank)`, `Translator: opus_mt Ready`, tổng VRAM cả hệ thống co-resident LLM 1.5B NF4 + Opus-MT + Sig400 + VPG chỉ **`3,072–3,211 MiB / 6,144 MiB`**, banner dịch `"A man plays guitar and stands up and waves."`, thao tác `+ Giống` / `− Loại` tái xếp hạng trong **`1.4 ms`** với `0` lỗi JS.)*

---

## 6. Kết luận Chốt Kiến trúc Production

1. **Reranking mặc định:** **`LightGBM LambdaRank` (31 đặc trưng, `fast_reranker_mode="lgbm_lambdarank"`)** + tự động fallback **`Training-Free (Hubness CSLS/DIS + Temporal DP + Sinkhorn OT + Độ tự tin VPG)`** cho truy vấn *open-vocabulary* 1-backbone (`sig400` online). Bỏ bật VLM rerank theo mặc định (`enable_vlm=False`, chỉ bật thủ công khi người dùng truyền `--vlm-rerank`).
2. **Dịch thuật mặc định:** **`Helsinki-NLP/opus-mt-vi-en` (`Apache-2.0`, `151.49 MiB` VRAM, bypass `0 ms` cho tiếng Anh, LRU cache 512 câu)**; giữ sẵn tùy chọn `--translator qwen_llm` (tối đa `94.44%`) và `--translator vinai_v2` (`AGPL-3.0`).
3. **Interactive Workstation Loop:** Đa sự kiện dạng thanh mốc thời gian `E1..EK` + lọc đa dạng `MMR` + phản hồi `+ Giống` / `− Loại` `< 2 ms` giúp người dùng chốt video mục tiêu ngay trên màn hình kết quả mà không bao giờ chịu tắc nghẽn `p99 > 3s` của VLM.
