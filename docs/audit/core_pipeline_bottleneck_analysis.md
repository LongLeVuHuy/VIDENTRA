# Phân Tích Điểm Nghẽn Toàn Chuỗi Dựa Trên Lỗi Thực Tế (`Tune 200q` & `OV320`)

- **Ngày thực hiện:** `2026-12-21` · **Seed:** `20261213` · **Thiết bị:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0 MiB` VRAM)
- **Git HEAD:** `ccd92c0b3a1ba5bf39e0d958cba0fcee87157dbd`
- **Script tái lập:** [`scripts/diagnose_core_bottlenecks.py`](../../scripts/diagnose_core_bottlenecks.py) · **Unit tests:** [`tests/evaluation/test_core_bottleneck_diagnostics.py`](../../tests/evaluation/test_core_bottleneck_diagnostics.py) (`14 passed in 2.86s`)
- **Artifact JSON đầy đủ:** [`work/experiments/core_bottleneck_20261221/core_bottleneck_report.json`](../../work/experiments/core_bottleneck_20261221/core_bottleneck_report.json)
- **Nguồn dữ liệu đóng băng (chỉ tập được phép):**
  - `Tune 200q` ActivityNet Captions (`200` queries, `869` events, `220` gallery videos): `work/activitynet_videocomp_20261124/splits/tune_manifest.json`
  - `R0_e2e` (`vpg_sota_v4/rl`): `work/experiments/codex_review_48317ec/R0_e2e/preds.json` (`sha256: 69f83573...e5e12c8`)
  - `V5_plus_G_e2e` (`vpg_v5_strict_focal + Sinkhorn OT`): `work/experiments/phase6_vpg_v5_20261214/e2e_tune200q/V5_plus_G_e2e/preds.json` (`sha256: d2d0bf22...7bd9b5`)
  - Capture tín hiệu xác minh đầy đủ (`1000/1000` records, `198/200` video vàng được capture): `work/experiments/audit_verify_20261214/protocol_a_recapture/tune200_vpg4_capture.pt`
  - Parsing đa ngôn ngữ (không có GT retrieval): [`tests/fixtures/open_vocab_robustness_320.json`](../../tests/fixtures/open_vocab_robustness_320.json) (`320q`: `128 dev + 192 independent`, `175 EN + 145 VI`) + `audit_verify_20261214/multilingual_v2/multilingual_robustness.json`
  - Hiệu chuẩn bằng chứng: `audit_verify_20261214/api_reliability_v2/evidence_reliability.json`
  - OCR/ASR metadata: `data/processed/catalog/corpus_metadata.db`
- **Zero Leakage:** Tuyệt đối **không** mở, đọc nhãn hay đánh giá trên `Valid-Confirm`, `Test`, `fresh_test`, `tvr_val`, hoặc `val_2`. Không đưa gold video IDs/timestamps ngược vào inference.

---

## 1. Tóm Tắt Hiệu Năng & Ma Trận Phân Rã Loại Trừ Lẫn Nhau (`N = 200`, `869` events)

| Mô hình (E2E trên `Tune 200q`) | R@1 (`VH@1`) | R@5 | R@20 | FC@1 (Mono) | Strict FC@1 | PE@0.5 (E2E / VH@1) | mIoU (E2E) | Cond. `FC@1 \| VH@1` | Cond. `Strict \| VH@1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`R0_e2e` (`vpg_sota_v4/rl`)** | `91.00%` (`182`) | `99.00%` (`198`) | `100.00%` (`200`) | **`29.00%` (`58`)** | **`8.00%` (`16`)** | `55.70%` / `60.35%` | `51.77%` | `31.87%` | `8.79%` |
| **`V5_plus_G_e2e` (`VPG v5 + Sinkhorn OT`)** | `91.50%` (`183`) | `99.00%` (`198`) | `100.00%` (`200`) | **`29.50%` (`59`)** | **`12.50%` (`25`)** | `58.11%` / `62.66%` | `52.79%` | `32.24%` | `13.66%` |

### Phân rã 100% loại trừ lẫn nhau (`sum = 200q`)

| Bucket | `R0_e2e` | `V5_plus_G_e2e` | Ý nghĩa chính |
|---|---:|---:|---|
| `video_at_20_miss` | `0` (`0.0%`) | `0` (`0.0%`) | Candidate recall ceiling ở gallery `220` video đã đạt `100%` |
| `video_at_1_miss_in_top20` | `18` (`9.0%`) | `17` (`8.5%`) | Sai Top-1 nhưng video đúng **có mặt** trong Top-20 (`16/18` ở Top-5) |
| `correct_vid_1ev_near_miss` (`0.3 <= tIoU < 0.5`) | **`32` (`16.0%`)** | **`32` (`16.0%`)** | Trượt đúng 1 sự kiện sát ngưỡng — dư địa trực tiếp lớn |
| `correct_vid_1ev_region_miss` (`tIoU < 0.3`) | `14` (`7.0%`) | `19` (`9.5%`) | Trượt đúng 1 sự kiện nhưng lệch vùng xa |
| `correct_vid_ge2ev_miss` (`>=2` events miss) | **`78` (`39.0%`)** | **`73` (`36.5%`)** | Điểm nghẽn thống trị tuyệt đối (tập trung ở `K>=4` và `K>=6`) |
| `all_ev_ok_mono_order_fail` | `0` (`0.0%`) | `0` (`0.0%`) | Không có ca đủ `tIoU>=0.5` mà sai thứ tự monotonic |
| `fc_hit_mono_only` (Mono PASS, Strict FAIL) | **`42` (`21.0%`)** | **`34` (`17.0%`)** | Chênh lệch hoàn toàn do chồng lấn nhẹ giữa các cặp disjoint |
| `strict_fc_hit` | `16` (`8.0%`) | `25` (`12.5%`) | Đạt cả `tIoU>=0.5` lẫn strict non-overlap |

> **Phát hiện kiểm toán quan trọng (đính chính `root_cause_analysis_20261213.md`):**
> Trong `scripts/analyze_full_chain_root_causes.py` (dòng 387 & 487), biến `center_feasible_all` chỉ đặt `False` khi span bị `missing`, **chưa từng kiểm tra** xem giữ nguyên độ dài dự đoán `p_dur` khi dịch tâm có đạt `tIoU >= 0.5` hay không. Do đó con số `"Center re-localization ceiling = 182/200 (91.0%)"` trước đây thực chất là **joint oracle (tự do cả tâm lẫn độ dài)** trên các video `VH@1`!
> Tính toán đúng trên `R0_e2e` cho thấy:
> - **Fixed-center, duration-only oracle** (giữ tâm, co giãn độ dài): **`83/200` (`41.5%`, `+12.50pp`)** (`V5+G`: `85/200`, `+13.00pp`).
> - **Fixed-duration, center-reloc-only oracle** (giữ độ dài, dịch tâm): **`67/200` (`33.5%`, `+4.50pp`)** (`V5+G`: `75/200`, `+8.00pp`).
> - **Joint center + duration oracle** (trần `VH@1`): **`182/200` (`91.0%`, `+62.00pp`)** (`V5+G`: `183/200`, `+62.00pp`).
> → **Hệ quả thiết kế:** Không thể chỉ tối ưu độ dài hoặc chỉ dịch tâm tách rời; vì `238/318` sự kiện trượt vừa dài `>2× GT` vừa lệch tâm (`194/318` tâm ngoài GT), giải pháp **bắt buộc phải đồng tối ưu hóa tâm VÀ biên/độ dài**!

---

## 2. Bảng Xếp Hạng Điểm Nghẽn (`Ranked Bottleneck Table`, neo trên `R0_e2e`)

| Hạng | Failure Mode | Tỷ trọng lỗi (mẫu số ghi rõ) | Dư địa `FC@1` (upper bound) | Dư địa `Strict FC@1` (upper bound) | Nguyên nhân gốc chính | Track đích | Ví dụ `query_id` cụ thể |
|---:|---|---|---|---|---|---|---|
| **1** | **Center displacement & multi-event localization (`>=2` ev miss / region miss `<0.3`)** | **`64.8%`** (`92/142` ca fail Mono: `78` `>=2ev` + `14` `1ev<0.3`); `194/318` ev tâm ngoài GT | **`+62.00pp`** (joint center+dur oracle) / **`+37.00pp`** (weak-2 oracle) / `+4.50pp` (fixed-dur shift only) | Lên tới **`+60–83pp`** (đi cùng localization) | VPG 3-seed bị temporal position bias (`middle=51.3%` vs `first=75.3%`) và kéo tâm lệch vùng dù `194/318` sự kiện trượt vẫn có đỉnh top-5 visual trong GT | **Track C / Track D** | `anet_cap_train_-L-LiCO1v-s`, `anet_cap_train_-XCESzrIWXA`, `anet_cap_train_-rKS00dzFxQ` |
| **2** | **Over-length & boundary displacement (`1ev` near miss `[0.3,0.5)` & `>2× GT`)** | **`22.5%`** (`32/142` ca fail Mono); `238/318` ev dài `>2× GT`; `312/318` ev lệch biên `>25%` | **`+16.00pp`** (trực tiếp `1ev` near miss) / **`+12.50pp`** (dur-only oracle) | **`+16.00pp`** (và đồng thời giảm overlap) | Dự đoán hedge quá rộng cho sự kiện ngắn (`<5s`: `79.4%` dài `>2× GT`, hit `19.9%`; `<10%` dur: hit `33.1%`) | **Track C / Track D** | `anet_cap_train_-4VuHlphgL4`, `anet_cap_train_1JEQbXJC85w`, `anet_cap_train_1Y1pKGFm-pQ` |
| **3** | **Temporal ordering — Strict non-overlap gap (Mono PASS → Strict FAIL)** | **`22.8%`** (`42/184` ca fail Strict); `448` cặp disjoint chồng lấn nhẹ (median `3.197s`, `p90=8.366s`) | `+0.00pp` (đã hit Mono) | **`+21.00pp`** (`R0`) / **`+17.00pp`** (`V5+G`) | Biên sự kiện kế cận bị trùm nhau nhẹ (`15.6%` median overlap fraction trên `R0`); `V5+G` kéo xuống `1.245s` (`9.2%`) nhưng làm tăng lỗi tách cặp đồng thời | **Track C** | `anet_cap_train_1SouLWwpbvU`, `anet_cap_train_1bcm3LHTI_w`, `anet_cap_train_34NXXCSWyzE` |
| **4** | **Visual representation weakness & distractor dominance** | **`22.0%`** (`70/318` missed ev có `SNR_z<0.25` & `max_in<max_out`); `64/318` strong distractor (`margin<-0.02`) | Điều kiện tiên quyết để mở khóa vùng `tIoU=0` cho C/B | Mở khóa strict trên vùng cảnh lặp/tương đồng cao | Curve hợp nhất `pe_bigg + pe_l + sig400` cho điểm cao hơn ở đoạn distractor lặp cảnh. Từng backbone (`846–854` ev): `pe_bigg` tốt nhất (`SNR_z=0.923`, `top1=53.2%`, `weak=19.3%`), `pe_l` (`0.883`, `52.8%`, `20.7%`), `sig400` yếu nhất (`0.768`, `50.9%`, `22.8%`) | **Track D** | `anet_cap_train_-4VuHlphgL4` (`e0`, `SNR=-0.47`), `anet_cap_train_-XCESzrIWXA` (`e1`, `margin=-0.078`), `anet_cap_train_-vKXPND_mD8` (`e2`) |
| **5** | **Candidate retrieval & reranking demotion (`R@1` miss, gold trong Top-20)** | **`12.7%`** (`18/142` ca fail Mono; `16/18` ở Top-5, `0/18` ngoài Top-20). **Pure rerank win = `7/18`** (`R0`) / `8/17` (`V5+G`) | **`+3.50pp`** (pure rerank) / **`+2.87pp`** (cond `R@1=100%`) / `+9.00pp` (oracle) | **`+1.00pp`** (`R0`) / `+1.50pp` (`V5+G`) (pure rerank) | Video vàng xếp hạng 2 (`11/18` ca) sau distractor; **tuy nhiên `11/18` ca ngay cả khi chọn đúng video vàng thì chuỗi base vẫn trượt grounding** (chỉ `7q` thắng sẵn FC@1, `2q` thắng Strict) | **Track D / Track B** | Pure loss: `anet_cap_train_0PyY_iHBZHk` (rk 2, mIoU `0.831`), `anet_cap_train_6dNh6AxVLx8` (rk 5, `0.839`), `anet_cap_train_9peoWGfb9jc` (rk 2, `0.881`) |
| **6** | **Cross-event consistency (identity confusion, adjacent merge, dup spans, concurrent split)** | **`21.1%`** (`24` adj-merge q + `6` dup-span q / `142` fail); `43` ev identity confusion; `40/209` (`R0`) & **`72/209` (`V5+G`)** cặp concurrent bị tách rời | Nằm lồng trong multi-event miss (`K>=4`, `K>=6`, repeated `FC@1=8.3%`) | Giảm false overlap & merge ở sự kiện kế cận | Thiếu mô hình hóa đồng nhất thực thể/trạng thái giữa các sự kiện; thiếu hard negatives hoán đổi thứ tự/chủ thể. Đáng chú ý: `V5+G` làm tăng `concurrent_separated` từ `40→72` cặp (`CE-2` xác nhận thực nghiệm!) | **Track B / Track C** | Conc split: `anet_cap_train_-L-LiCO1v-s`, `anet_cap_train_1stYB5_yR5k`; Dup collapse: `anet_cap_train_-rKS00dzFxQ`, `anet_cap_train_-vKXPND_mD8` |
| **7** | **Entity & coreference resolution (pronouns / multi-actor drift)** | **`81.0%`** exposure (`162/200q` có đại từ ở mệnh đề `k>0`; `113/200q` multi-actor; `83/200q` entity drift) | Gián tiếp qua giải nghĩa mệnh đề `k>0` (không có oracle trực tiếp tách khỏi VPG) | Giảm identity confusion trên video nhiều người | Mã hóa từng mệnh đề độc lập sau split làm mất tham chiếu đại từ (`he/she/they/it`). Lưu ý confound: nhóm `has_later_pronoun` vẫn có `FC@1=32.7%` > `no_later_pronoun=13.2%` do câu tự sự 1 nhân vật liền mạch dễ hơn câu nhiều đối tượng rời | **Track A / Track B** | `83` ca entity drift trong JSON report |
| **8** | **Query parsing, decomposition & VI translation loss** | **`0.0%`** `k_mismatch` trên `Tune 200q` EN (`0/200`), nhưng `91/200q` (`149` cặp) `rel_simul_miss` ngầm. **VI flat-trans `OV320`:** `84.4%` dev / `83.9%` ind → **`BE-struct`: `99.2%` / `99.0%`** | `+0.00pp` trực tiếp trên `Tune 200q` EN (annotation-style `. `); **rất lớn** trên tiếng Việt / câu phức tự nhiên | Quan trọng cho câu đảo ngược (`after/before`, `19q` trên Tune) & đồng thời (`while`) | `Tune 200q` dùng nhiều câu ngắn ngăn cách `. ` nên rule splitter đạt `100%` K-match; lỗi nằm ở quan hệ đồng thời ngầm & dịch phẳng VI→EN (Opus-MT gộp mệnh đề `"rồi"`/`"sau đó"` thành `"and"`) | **Track A** | VI flat fail: `OV009`, `OV010`, `OV067` (từ `multilingual_v2`) |
| **9** | **Evidence insufficiency / OCR / ASR / Temporal resolution `<2Δt`** | **`4.8%`** (`42/869` ev `<2Δt` ở `128f`, giảm `3.2×` từ `134/869` ở `48f`). `OCR`: `170/200` gold vids; **`ASR`: `0/200` gold vids (`20/220` gallery)** | Rất nhỏ trên `Tune 200q` (visual-heavy, không có ASR trên video vàng) | Giúp sự kiện cực ngắn `<3s` qua adaptive dense sampling | Độ phân giải `128f` đã xử lý phần lớn; ActivityNet `Tune 200q` không có ASR gold. **Cảnh báo Phase 8:** `period_count_auroc = 1.0`, `word_count_auroc = 0.9987` giữa `OV320` `no_answer` và `Tune` answerable → chưa sạch confound bề mặt! | **Track D** | — |

---

## 3. Phân Tích Định Lượng Theo Đầy Đủ 8 Trục Phân Tầng (`R0_e2e` vs `V5_plus_G_e2e`)

### 3.1 Độ dài chuỗi sự kiện `K` (bước rơi thẳng đứng)

| `Exact K` | `N` | `R0 VH@1` | `R0 FC@1` | `R0 Strict` | `R0 PE@0.5` | `V5+G FC@1` | `V5+G Strict` | `V5+G PE@0.5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `K=2` | `1` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| `K=3` | `86` | `90.7%` | **`48.8%` (`42`)** | `17.4%` (`15`) | `68.6%` | `47.7%` (`41`) | **`27.9%` (`24`)** | `68.2%` |
| `K=4` | `57` | `86.0%` | `19.3%` (`11`) | `1.8%` (`1`) | `48.7%` | `17.5%` (`10`) | `1.8%` (`1`) | `50.4%` |
| `K=5` | `23` | `95.7%` | `21.7%` (`5`) | `0.0%` (`0`) | `63.5%` | `26.1%` (`6`) | `0.0%` (`0`) | `66.1%` |
| `K>=6` | `33` | `97.0%` | **`0.0%` (`0`)** | **`0.0%` (`0`)** | `46.2%` | **`6.1%` (`2`)** | **`0.0%` (`0`)** | `51.9%` |

### 3.2 Độ dài truy vấn (tokens), Số thực thể, Quan hệ thời gian & Đại từ (`R0_e2e`)

| Trục phân tầng | Nhóm | `N` | Mean `K` | `VH@1` | `FC@1` (Mono) | `Strict FC@1` | `PE@0.5` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Query Tokens** | `<30` | `21` | — | `90.5%` | `28.6%` | `9.5%` | `47.0%` |
| | `30–49` | `69` | — | `89.9%` | **`34.8%`** | `11.6%` | `59.2%` |
| | `50–69` | `71` | — | `91.6%` | `28.2%` | `8.5%` | `56.9%` |
| | `>=70` | `39` | — | `92.3%` | **`20.5%`** | **`0.0%`** | `53.2%` |
| **Entity Count** | `0–1` / `2` / `3` / `>=4` | `91`/`74`/`24`/`11` | — | `92.3`/`87.8`/`91.7`/`100.0%` | `25.3`/`35.1`/`25.0`/`27.3%` | `6.6`/`9.5`/`8.3`/`9.1%` | `54.4`/`55.7`/`56.0`/`62.9%` |
| **Temporal Rel.** | `sequential_implicit` | `56` | — | `92.9%` | `26.8%` | `3.6%` | `55.6%` |
| | `before_after` | `68` | — | `89.7%` | `22.1%` | `5.9%` | `57.7%` |
| | `while_simultaneous` | `64` | — | `90.6%` | **`42.2%`** | `15.6%` | `61.2%` |
| | **`repeated`** | **`12`** | — | `91.7%` | **`8.3%` (`1`)** | **`0.0%` (`0`)** | **`38.5%`** |
| **GT Concurrency** | `has_concurrent_gt` | `91` | — | `87.9%` | `29.7%` | `15.4%` | `55.3%` |
| | `strictly_disjoint_gt` | `109` | — | `93.6%` | `28.4%` | **`1.8%` (`2`)** | `56.0%` |
| **Pronoun Coref** | `has_later_pronoun` | `162` | `4.39` | `90.7%` | `32.7%` | `9.3%` | `56.8%` |
| | `no_later_pronoun` | `38` | `4.16` | `92.1%` | `13.2%` | `2.6%` | `50.6%` |

### 3.3 Thời lượng sự kiện, Thời lượng tương đối & Vị trí (`VH@1` events, `R0` vs `V5+G`)

| Trục | Nhóm | `N` (`R0`) | `R0` Hit | `R0 >2× GT` | `R0` Center Out | `R0` Weak Vis | `V5+G` Hit | `V5+G >2× GT` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Event Dur** | **`<5s`** | `131` | **`19.9%`** | **`79.4%`** | **`59.5%`** | `19.1%` | `29.8%` | `67.9%` |
| | `5–15s` | `229` | `53.7%` | `41.1%` | `31.0%` | `17.0%` | `57.0%` | `30.9%` |
| | `15–30s` | `178` | `70.8%` | `18.5%` | `17.4%` | `18.0%` | `72.6%` | `14.5%` |
| | `>=30s` | `258` | **`81.0%`** | `2.7%` | `5.4%` | `18.2%` | `78.9%` | `2.3%` |
| **Rel. Dur** | **`<0.10`** | `293` | **`33.1%`** | **`63.5%`** | **`48.5%`** | `15.0%` | `41.2%` | `50.7%` |
| | `0.10–0.25` | `225` | `70.2%` | `22.2%` | `18.7%` | `19.1%` | `69.9%` | `18.1%` |
| | `0.25–0.45` | `164` | `82.9%` | `1.2%` | `5.5%` | `26.2%` | `81.3%` | `1.2%` |
| | `>=0.45` | `114` | `81.6%` | `0.0%` | `0.9%` | `11.4%` | `79.8%` | `0.0%` |
| **Position** | `first` | `182` | **`75.3%`** | `19.2%` | `18.1%` | `20.3%` | `76.5%` | `15.3%` |
| | **`middle`** | `433` | **`51.3%`** | **`37.2%`** | **`29.1%`** | **`14.8%`** | `55.2%` | `29.9%` |
| | `last` | `181` | `69.1%` | `23.2%` | `19.3%` | `23.2%` | `68.7%` | `18.7%` |

> **Phát hiện bất ngờ #1 (`middle` events):** Tỷ lệ `weak_vis` ở sự kiện `middle` thực ra **THẤP HƠN** `first`/`last` (`14.8%` vs `20.3%`/`23.2%`)! Điều đó chứng minh sự sụp đổ của sự kiện `middle` (`51.3%` vs `75.3%`) **không phải do tín hiệu hình ảnh kém**, mà chủ yếu do **temporal position bias và over-length hedging của VPG**!

### 3.4 Độ mơ hồ trực quan (Visual Ambiguity Tertiles — tính KHÔNG dùng GT), OCR/ASR & Đa ngôn ngữ

| Trục | Nhóm | `N` | Mean `K` | `R0 VH@1` | `R0 FC@1` | `R0 Strict` | `R0 PE@0.5` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Visual Ambiguity** | `high_ambiguity_low_gap` | `66` | **`3.73`** | `93.9%` | **`39.4%`** | `15.2%` | `63.8%` |
| (`peak1-peak2` z-gap) | `medium_ambiguity` | `66` | `4.53` | `92.4%` | `31.8%` | `6.1%` | `54.5%` |
| | **`low_ambiguity_high_gap`** | `66` | **`4.77`** | `89.4%` | **`16.7%`** | **`3.0%`** | **`52.1%`** |
| **OCR/ASR DB** | `ocr_only` / `neither` | `170` / `30` | — | `90.6%` / `93.3%` | `30.0%` / `23.3%` | `8.2%` / `6.7%` | `56.4%` / `50.9%` |
| **OCR/ASR Query Cue** | `visual_only` | `110` | — | `90.0%` | `30.9%` | `6.4%` | `52.7%` |
| | `ocr_cue` | `29` | — | **`79.3%`** | `27.6%` | `3.5%` | `54.0%` |
| | `asr_cue` / `ocr+asr` | `48` / `13` | — | `97.9%` / `100%` | `27.1%` / `23.1%` | `14.6%` / `7.7%` | `57.4%` / `75.0%` |

> **Phát hiện bất ngờ #2 (Visual Ambiguity Confound):** Nhóm có khoảng cách đỉnh 1 − đỉnh 2 **lớn nhất** (`low_ambiguity_high_gap`) lại có `FC@1` **thấp nhất** (`16.7%` vs `39.4%`). Nguyên nhân kép: (1) bị confound bởi độ dài chuỗi (`mean_k = 4.77` vs `3.73`); (2) ngay cả `PE@0.5` cũng thấp hơn (`52.1%` vs `63.8%`), cho thấy đỉnh đơn quá sắc ở chuỗi dài thường là **over-confident distractor peak**.

- **Đa ngôn ngữ (`OV320`, `175 EN + 145 VI`):**
  - Chạy trực tiếp rule parser [`decompose_query_event_chain`](../../src/videntra/query/rules.py): **`EN 175/175 (100%)`**, **`VI 145/145 (100%)`**, nhất quán metamorphic **`14/14 (100%)`**.
  - Chạy qua dịch Opus-MT + ViT5 (`multilingual_v2`): dịch phẳng (`pipeline_a_flat`) làm tụt độ chính xác đếm `K` xuống **`84.4%` (`108/128`, dev)** và **`83.9%` (`161/192`, ind)**, metamorphic **`16.7%`/`50.0%`**, relation **`77.8%`/`78.6%`** (ví dụ `OV009`, `OV010`, `OV067`). Tách Việt + bảo vệ literal + tái lắp ghép (`pipeline_be_struct`) khôi phục lên **`99.2%` / `99.0%`**, relation **`100%`**.
  - **Giới hạn benchmark:** `Tune 200q` là **100% tiếng Anh (`200/200`)** dạng annotation-style nên **chưa đo được** tác động của lỗi dịch VI lên `FC@1` end-to-end.

---

## 4. Tương Tác `V5+G` (Strict Focal + Sinkhorn OT) Với Cặp Sự Kiện Đồng Thời

So sánh trực tiếp trên cùng `Tune 200q`:
- **Điểm mạnh:** Giảm `over_gt2x` (`238 → 192` ev), giảm `fc_hit_mono_only` (`42 → 34` q), giảm `disjoint_strict_only_overlap_pairs` (`448 → 328`), giảm `median overlap` (`3.197s → 1.245s`), tăng **`Strict FC@1` từ `8.0% → 12.5%` (`+4.5pp`)** và **`K>=6 FC@1` từ `0.0% → 6.1%` (`2/33`)**.
- **Tác dụng phụ nghiêm trọng (xác nhận `CE-2` của `@scientist-reviewer`):** Tăng gần gấp đôi `concurrent_separated_pairs` (**`40/209 → 72/209`**, `+32` cặp đồng thời bị tách rời sai!) và tăng `under_lt05x` (`24 → 46` ev). Đồng thời, `PE@0.5` tăng (`55.7% → 58.1%`) nhưng `FC@1` hầu như đứng yên (`+0.5pp`), vì cải thiện nằm ở biên ngắn của chuỗi đã đạt hoặc gần đạt trong khi các sự kiện sai tâm vẫn chưa được giải cứu.

---

## 5. Khuyến Nghị Phân Bổ Tài Nguyên Theo Bằng Chứng (Track A / B / C / D)

| Track | Tỷ trọng đề xuất | Mục tiêu cụ thể (neo đúng số liệu) | Tiêu chí Kill / Chấp nhận |
|---|---:|---|---|
| **Track C (Graph / Joint Multi-Hypothesis Temporal Grounding)** | **`40%`** | Tấn công **Hạng 1, 2, 3** (`+62pp` joint oracle, `+16pp` 1ev near miss, `+17–21pp` Strict gap, `K>=4/6`). **Bắt buộc:** đồng tối ưu hóa **tâm + biên/độ dài** (không làm riêng lẻ!), bảo toàn **cặp đồng thời** (khắc phục lỗi `40→72` của `V5+G`), và sửa `position bias` ở sự kiện `middle`/`<5s`. | Tăng có ý nghĩa thống kê (`CI95_low > 0` sau Holm-Bonferroni) trên `FC@1` **và** `Strict FC@1` mà **không** làm tăng `concurrent_separated_pairs`. |
| **Track D (Non-Graph Visual/Alignment & Representation / Reranking)** | **`35%`** | Tấn công **Hạng 4 & 5** (`70/318` missed ev weak visual SNR, `repeated` `FC@1=8.3%`, `sig400` yếu hơn `pe_bigg`, `7–8` ca pure rerank win ở Top-5) + tạo **challenger không dùng graph** đua trực tiếp với Track C (VD: late-interaction MaxSim / Drop-DTW / query-conditioned boundary regression / adaptive dense sampling cho `<5s`). | Cải thiện `top1_peak_in_gt` / `mean_max_margin` trên sự kiện yếu, `R@1` (`91.0% → >=95%`), và giảm `weak_visual_repr` ở `Tune` + kiểm chứng trên gallery lớn (`VPRG Dev N=4885`). |
| **Track B (Cross-Event Reasoning & Compositional Hard Negatives)** | **`15%`** | Tấn công **Hạng 6** (`43` ev identity confusion, `24` adj-merge q, `6` dup-span q, `repeated` `8.3%`, `11/18` ca `R@1` miss mà chuỗi gold cũng trượt) bằng hard negatives (`order-swap`, `actor-swap`, `repeated-action`) chỉ trên `train_clean` và ràng buộc nhất quán thực thể mềm (`unknown -> 0`). | Giảm `event_identity_confusion`, `duplicate_span_pairs` và cải thiện `VideoComp` / `repeated` subset. |
| **Track A (Query Relation Graph `Gq` & Multilingual)** | **`10%`** | Trên `Tune 200q` EN, `k_mismatch = 0%`, nên **không** kỳ vọng `Track A` tự tăng mạnh `FC@1` trên ActivityNet Captions! Tập trung Track A vào: (1) phát hiện **quan hệ đồng thời ngầm** (`149` cặp `rel_simul_miss`), (2) đánh dấu **câu đảo ngược** (`19q`) và **lặp hành động** (`12q`), (3) giữ vững `BE-struct` cho tiếng Việt (`99%+` vs `84%` dịch phẳng) và **liên kết đại từ** (`162/200q` `k>0`) khi có bộ kiểm thử tự nhiên hơn. | Kiểm chứng bằng `OV320` + benchmark câu đơn tự nhiên / VI-EN; kiểm soát chi phí latency và rủi ro lan truyền lỗi parser (`V-08`). |

---

## 6. Giới Hạn & Ghi Chú Tái Lập
- `Tune 200q` là tập tuning duy nhất có đầy đủ `R0`/`V5+G` predictions + capture `1000/1000` tín hiệu; mọi số liệu `headroom` đều là **cận trên oracle trong evaluator**, không phải dự báo gain chắc chắn.
- Gallery `Tune` chỉ có `220` video (`R@20 = 100%`), nhỏ hơn nhiều so với bài toán thực tế (`VPRG Dev N=4885` — tham chiếu cảnh báo `V-03` của `@scientist-reviewer`).
- `2/200` video vàng không có trong Top-5 capture (`gold_not_captured_queries = 2`), do đó thống kê `visual_representation` phủ `198/200` video (`854/869` events).
- Mọi thay đổi ứng viên sau giai đoạn này phải được khóa và xác nhận lại trên `Valid-Confirm` trước khi promotion vào `src/`.
