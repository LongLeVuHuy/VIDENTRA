# Nâng Cấp Full-Chain Hit@1 Cho VIDENTRA Sau Dọn DMR-JRG (03/12/2026)

- **Ngày thực hiện:** `2026-12-03`
- **Phần cứng:** `NVIDIA GeForce RTX 3060 Laptop GPU (6.144 MiB VRAM)`, `32 GB RAM` (chạy tuần tự `1 model/pha`, cục bộ 100%, không dùng cloud).
- **Chính sách Zero Leakage:** Khám phá, chẩn đoán lỗi và sweep tham số chỉ thực hiện trên phân vùng `Tune`; mở `Valid-Confirm 400q` **duy nhất 1 lần** cho ứng viên thắng vượt cổng `Tune` (`vpg_sota_v3_span2d`, chế độ `gated, gain_thresh=0.20, blend=1.0`); `test_manifest.json` và `fresh_test_manifest.json` giữ nguyên niêm phong tuyệt đối.
- **Receipt JSON gốc:** [`benchmark/vpg_chain_upgrade_ablation_20261203.json`](vpg_chain_upgrade_ablation_20261203.json)

---

## 1. Dọn Tài Sản DMR-JRG & Kiểm Tra Smoke VIDENTRA

- **Dung lượng trống ổ `D:` (`shutil.disk_usage("D:\\")`):**
  - Trước khi dọn: `338.818.945.024` bytes (`315,550 GiB` / `338,819 GB`)
  - Sau khi dọn: `373.171.240.960` bytes (`347,543 GiB` / `373,171 GB`)
  - **Thực thu hồi:** **`34.352.295.936` bytes = `31,9931 GiB` (`34,3523 GB` thập phân)** (`0` hardlinks, `0` symlinks; tổng kích thước các mục đã xóa là `34.351.855.536` bytes).
- **Các mục lớn & tệp riêng của DMR-JRG đã xóa:**
  - `data/processed/DMR-JRG embedding` (`34.106.697.468` bytes, `131` tệp — gồm `sub_activitynet_v1-3.c3d.hdf5`, GloVe, vocab)
  - `COMPARISON` (`213.950.153` bytes, `118` tệp)
  - `work/experiments/dmr_jrg_comparison_20261202` (`31.107.977` bytes, `12` tệp)
  - `src/videntra/evaluation/dmr_jrg_adapter.py`, `tests/evaluation/test_dmr_jrg_adapter.py`, `scripts/dmr_jrg_runner.py`, `scripts/download_activitynet_c3d_box.py`, `scripts/audit_dmr_jrg_comparison_data.py`, `scripts/evaluate_dmr_jrg_vs_videntra.py`, `scripts/export_videntra_comparison_preds.py` (đã tách inline `BACKBONE_DIMS_3BB` và `_stats_ms` vào `scripts/ablate_vpg_consensus_decoding.py` để giữ chạy độc lập).
- **Tài sản VIDENTRA bảo toàn & kiểm tra Smoke:**
  - Bảo toàn nguyên vẹn 4 split manifests (`tune_manifest.json`, `valid_confirm_manifest.json`, `test_manifest.json`, `fresh_test_manifest.json`), `v4_e2e_preds.json`, báo cáo [`dmr_jrg_vs_videntra_comparison_20261202.md`](dmr_jrg_vs_videntra_comparison_20261202.md), `data/processed/catalog/corpus_metadata.db`, FAISS indexes (`siglip2_keyframes_768d.faiss`, `e5_ocr_asr_384d.faiss`), `1.066` video Tune `48f` và `397` video `tune_dense128`.
  - Smoke test CUDA `vpg_sota_v3` (`vm=0.9983`) và `vpg_sota_v4/rl` (`vm=0.9996`) trên `anet_cap_train_-4VuHlphgL4` cùng `pytest -q tests/localization/test_vpg_transformer.py tests/evaluation/test_multievent_evaluator.py`: **`33 passed in 9.24s`**.

---

## 2. Chẩn Đoán Baseline Đóng Băng (`Tune 200q E2E` & `Tune 400q`)

Chạy phân tích trên dự đoán đóng băng `v4_e2e_preds.json` (`188/200` đúng video, `61/200` đúng cả chuỗi, `127` ca đúng video nhưng trượt chuỗi) qua [`scripts/diagnose_chain_buckets.py`](../scripts/diagnose_chain_buckets.py):

| Nhóm độ dài | `n` | Video Hit@1 | Full-Chain Hit@1 | Right-Video Wrong-Chain | `1-miss` | `multi-miss` | `order-only` | Per-Event `tIoU ≥ 0.5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ALL`** | 200 | 188 (`94,00%`) | 61 (`30,50%`) | 127 | 49 | 78 | 0 | 507/869 (`58,34%`) |
| `K=2` | 1 | 0 (`0,00%`) | 0 (`0,00%`) | 0 | 0 | 0 | 0 | 0/2 (`0,00%`) |
| **`K=3`** | 86 | 79 (`91,86%`) | 43 (`50,00%`) | 36 | 22 | 14 | 0 | 181/258 (`70,16%`) |
| **`K=4`** | 57 | 54 (`94,74%`) | 13 (`22,81%`) | 41 | 13 | 28 | 0 | 126/228 (`55,26%`) |
| **`K≥5`** | 56 | 55 (`98,21%`) | 5 (`8,93%`) | 50 | 14 | 36 | 0 | 200/381 (`52,49%`) |
| **`K≥4` (gộp)** | 113 | 109 (`96,46%`) | 18 (`15,93%`) | 91 | 27 | 64 | 0 | 326/609 (`53,53%`) |

- **Giải phẫu `49` ca trượt đúng 1 sự kiện (`1-miss`):**
  - **`42/49` (`85,7%`) kéo dài quá mức (`> 1,25×` độ dài GT)** (`K=3: 20/22`, `K=4: 10/13`, `K≥5: 12/14`, `K≥4: 22/27`); **`24/49`** rơi vào sự kiện ngắn `< 10s` bị kéo rộng; chỉ **`3/49`** quá ngắn (`< 0,80×`).
  - Lệch biên phân bố đều hai đầu: **`28/49` sớm đầu (`< -2s`)**, **`29/49` trễ cuối (`> +2s`)**, **`13/49` rộng cả hai đầu**, **`8/49` sát ngưỡng (`tIoU ≥ 0,45`)** (`15/49 ≥ 0,40`; `26/49 ≥ 0,35`).
- **Audit cổng VLM tinh chỉnh biên & Tín hiệu phát hiện lỗi (`AUROC`):**
  - `all_events_confident = 186/200` (gồm `116` chuỗi trượt trên video đúng; `286/750 = 38,13%` sự kiện sai đều có `score = sigmoid(clause_match_logits) ≥ 0,85`), `no_refined_span = 10/200`, `applied = 4/200` (**`0` ca đổi từ trượt sang đạt**, `0` mất).
  - Đo `Error-Detection AUROC` trên `vpg_sota_v4/rl`: bất đồng giữa các seed (`1 - mean pairwise tIoU`) đạt **`0,7273`** so với `-clause_match` (`0,6238`), `-boundary_precision` (`0,6119`), và `-2D_p05` chưa train (`0,5427`).
- **Probe độ phân giải `48f` vs `128f` trên `Tune 400q` Given-Video:**
  - `v3_48f`: `147/400 (36,75%)` | `K3=106/187`, `K4=30/114`, `K5+=8/95`, `K4+=38/209`, `PE=0,6472`.
  - `v4_48f`: `147/400 (36,75%)` | `K3=103/187`, `K4=34/114`, `K5+=7/95`, `K4+=41/209`.
  - `v4_128f`: `148/400 (37,00%)` | `K3=102/187`, `K4=33/114`, `K5+=10/95` (`+3` ở `K≥5`!), `K4+=43/209`.
  - `avg(v4_48f, v4_128f)`: `149/400 (37,25%)` (`K4+=43/209 = 20,57%`).

---

## 3. Nghiên Cứu Tài Liệu Gốc & Chọn 2 Giả Thuyết

| Nguồn gốc (Paper / Repo) | Cơ chế chính | Đã có trong VIDENTRA vs Khoảng trống | Chi phí RTX 3060 & Rủi ro |
| :--- | :--- | :--- | :--- |
| **SnAG** (Mu et al., CVPR 2024, `fmu2/snag_release`) | Kết hợp nhiều tỷ lệ thời gian theo đặc trưng thô–tinh thay vì thay thế cứng bằng 1 thang đơn lẻ | VIDENTRA đã có features `48f` & `dense128`, nhưng `C2F` đang *thay thế cứng* dự đoán `48f` bằng `128f`, làm tụt `K=3` | Chi phí fusion CPU `< 5 ms`, `0 MiB` VRAM thêm; rủi ro nếu `128f` nhiễu trên video dài |
| **SlowFocus** (NeurIPS 2024) | Phóng đại độ phân giải theo ngữ cảnh sự kiện đồng thời giữ bối cảnh toàn cục thô | Tương tự trên: cần cơ chế trộn tin cậy giữa nhánh toàn cục `48f` và nhánh chi tiết `128f` | Tăng nhẹ latency khi gọi thêm `dense128` (`~166–185 ms` cho Top-5) |
| **2D-TAN** (Zhang et al., AAAI 2020) | Mô hình hóa bản đồ 2 chiều `(start, end)` cho mọi ứng viên đoạn thời gian, chấm điểm `tIoU` trực tiếp cho từng ô | `CrossModalVPGTransformer` đã khai báo `predict_2d_span_maps` (`span2d_head`) nhưng checkpoint hiện tại chưa train (`2D_tiou = 0/200`) | Train riêng `span2d_head` đóng băng xương 1D chỉ tốn **`450,3 MiB` VRAM**; thêm **`+1,7–2,4 ms`** inference |
| **BAM-DETR** (Lee et al., ECCV 2024, `Pilhyeon/BAM-DETR`) | Phân biệt hai dạng phân phối biên: kỳ vọng hồi quy bị kéo rộng khi biên hai đỉnh/phẳng (*over-length hedging*) | Nhánh hồi quy 1D của VIDENTRA mắc đúng lỗi này trên `42/49` ca `1-miss` ngắn | Thay toàn bộ bằng argmax/DP trên toàn lưới dễ tạo churn; cần **gating theo chênh lệch chất lượng 2D** |
| **CG-DETR / PR-DETR** (`wjun0830/CGDETR`, Pattern Recognition 2026) | Tương tác giữa các mệnh đề và ràng buộc thứ tự tương đối | VIDENTRA đã tích hợp Axial `K × M` + PR-DETR 6D prior (`0/127` ca trượt do riêng thứ tự) | Không cần lặp lại prior tương đối |

Từ phân tích trên, chọn **2 giả thuyết trực giao**, kiểm thử chặt theo TDD:
- **Giả thuyết 1 (`H1` — Seed-Consensus Multi-Scale Fusion):** Trộn liên tục span `48f` và `dense128` có trọng số theo độ đồng thuận giữa các seed (`compute_seed_consensus_scores`, `AUROC = 0,7273`) qua `fuse_multiscale_event_chains`.
- **Giả thuyết 2 (`H2` — Frozen-Grid IoU-Aware `span2d_head` + 2D-IoU-Gated Mode Decoding):** Giữ nguyên trọng số xương `1D` của checkpoint đã huấn luyện, chỉ huấn luyện nhẹ đầu `span2d_*` (`--train-span2d-only`, 10 epochs, `train_clean` 2.100/300), và kiểm định `refine_spans_with_2d_iou_map`: chỉ dịch chuyển span của sự kiện `k` sang ô `(a, b)` có chất lượng `q = 0,5·tIoU_2d + 0,5·P(tIoU≥0,5)` vượt chính ô của hồi quy 1D một ngưỡng `gain_thresh` (đối chứng với Soft-Overlap DP toàn cục `span2d_mode="dp"`).

---

## 4. Kết Quả Ablation Trên `Tune` (`400q` & `200q E2E`)

### 4.1. Giả thuyết 1 (`H1`): Seed-Consensus Multi-Scale Fusion (`Tune 400q`)

| Mô hình & Cấu hình | E2E `FC@1` | `GV FC@1` | `VH@1` | `K=3` | `K=4` | `K≥5` | `K≥4` | `PE` | `net` vs own `48f` (`+cứu/-hỏng`) | CI 95% | Lat `med / p99` (ms) | VRAM alloc/res (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vpg_sota_v3` (`48f` baseline)** | `133/400` (`33,25%`) | `147/400` | `361` | 96 | 28 | 7 | 35 | `59,25%` | — | — | `91,15 / 117,60` | `233,21 / 412,0` |
| `vpg_sota_v3 + c2f_replace` | `130/400` (`32,50%`) | `143/400` | `363` | 92 | 30 | 6 | 36 | `58,82%` | `-3` (`+4/-7`) | `[-2,26%, +0,75%]` | `184,52 / 229,30` | `233,21 / 412,0` |
| `vpg_sota_v3 + H1 (t=4.0, bf=0.5, b4=0.15)` | `131/400` (`32,75%`) | `145/400` | `362` | 94 | 29 | 6 | 35 | `58,52%` | `-2` (`+3/-5`) | `[-1,75%, +1,00%]` | `+4,66 ms` CPU | `233,21 / 412,0` |
| **`vpg_sota_v4_rl` (`48f` baseline)** | `132/400` (`33,00%`) | `147/400` | `364` | 92 | 31 | 7 | 38 | `59,12%` | — | — | `81,73 / 110,85` | `235,81 / 432,0` |
| `vpg_sota_v4_rl + c2f_replace` | `132/400` (`33,00%`) | `148/400` | `363` | 91 | 30 | 9 | 39 | `59,06%` | `0` (`+6/-6`) | `[-1,75%, +1,75%]` | `165,74 / 217,22` | `235,81 / 432,0` |
| `vpg_sota_v4_rl + H1 (t=4.0, bf=0.5, b4=0.0)` | `133/400` (`33,25%`) | `149/400` | `363` | 91 | 31 | 9 | 40 | `59,00%` | `+1` (`+3/-2`) | `[-0,75%, +1,25%]` | `+4,93 ms` CPU | `235,81 / 432,0` |
| **`vpg_sota_v4_rl + H1 (t=4.0, bf=0.5, b4=0.15)`** | **`135/400`** (`33,75%`) | **`151/400`** | `363` | 91 | **33** | **9** | **42** | `59,06%` | **`+3` (`+5/-2`)** | `[-0,50%, +2,00%]` | `165,74 + 4,85` / `217,22 + 7,06` | `235,81 / 432,0` |

*(Ghi chú `H1`: Trên `Tune 400q`, `vpg_sota_v4_rl + H1` thắng `c2f_replace` `+3` ca (`+4/-1`) và đẩy `K≥4` lên `42/209` (`+7` so với `v3_48f`). Tuy nhiên khi thử E2E trên `Tune 200q` với VLM `margin_gate=0.32`, `H1` đạt `61/200 (30,50%)` sau VLM — `net = 0` (`+1 rescued: anet_cap_train_6dNh6AxVLx8`, `-1 lost: anet_cap_train_KzK4sf7RmRM`), `K=3: 44/86`, `K≥4: 17/113`, `VH@1 = 93,00%`, `e2e p99 = 4.023,75 ms`, `VRAM = 3.053,7 MiB`.)*

### 4.2. Giả thuyết 2 (`H2`): Frozen-Grid `span2d_head` + 2D-IoU-Gated Mode Decoding (`Tune 400q`)

- **Chi phí train offline bổ sung (`train_clean`, 2.100/300, 10 epochs, 3 seeds):** `peak_vram_allocated_mib = 450,14 MiB` (`v3_span2d`) và `450,34 MiB` (`v4_span2d`); giữ 100% nguyên bản nhánh 1D (`v3`: `133/400`, `v4`: `132/400`).

| Mô hình & Cấu hình | E2E `FC@1` | `GV FC@1` | `VH@1` | `K=3` | `K=4` | `K≥5` | `K≥4` | `PE` | `net` vs own `off` (`+cứu/-hỏng`) | CI 95% | Lat GPU `med / p99` (ms) + decode | VRAM alloc/res (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3_span2d` (`span2d_mode="off"`)** | `133/400` (`33,25%`) | `147/400` | `361` | 96 | 28 | 7 | 35 | `59,25%` | — | — | `97,13 / 118,78` | `286,92 / 396,0` |
| `v3_span2d` (`mode="dp"`) | `134/400` (`33,50%`) | `150/400` | `367` | 97 | 27 | 8 | 35 | `58,33%` | `+1` (`+17/-16`) | `[-2,50%, +3,25%]` | `+8,97 ms` | `286,92 / 396,0` |
| `v3_span2d` (`gated, g=0.05, b=0.5`) | `136/400` (`34,00%`) | `150/400` | `363` | 96 | **31** | 7 | **38** | `59,85%` | `+3` (`+6/-3`) | `[-0,50%, +2,25%]` | `+5,06 ms` | `286,92 / 396,0` |
| `v3_span2d` (`gated, g=0.05, b=1.0`) | `136/400` (`34,00%`) | **`152/400`** | `362` | 96 | 30 | **8** | **38** | **`59,98%`** | `+3` (`+7/-4`) | `[-0,75%, +2,50%]` | `+5,10 ms` | `286,92 / 396,0` |
| `v3_span2d` (`gated, g=0.15, b=1.0`) | `136/400` (`34,00%`) | `151/400` | `361` | 97 | 30 | 7 | 37 | `59,49%` | `+3` (`+4/-1`) | `[-0,25%, +2,00%]` | `+5,25 ms` | `286,92 / 396,0` |
| **`v3_span2d` (`gated, g=0.20, b=1.0`)** | **`136/400`** (`34,00%`) | **`151/400`** | `360` | **98** | 29 | 7 | 36 | `59,25%` | **`+3` (`+3/-0`)** | **`[0,00%, +1,75%]`** | **`98,87 / 133,21`** (`+5,11 ms`) | **`286,92 / 396,0`** |
| **`v4_span2d` (`span2d_mode="off"`)** | `132/400` (`33,00%`) | `147/400` | `364` | 92 | 31 | 7 | 38 | `59,12%` | — | — | `85,04 / 112,09` | `286,34 / 396,0` |
| `v4_span2d` (`mode="dp"`) | `130/400` (`32,50%`) | `144/400` | `367` | 101 | 19 | 8 | 27 | `57,91%` | `-2` (`+20/-22`) | `[-3,75%, +2,51%]` | `+8,86 ms` | `286,34 / 396,0` |
| `v4_span2d` (`gated, g=0.10, b=1.0`) | `134/400` (`33,50%`) | `149/400` | `362` | 93 | **32** | 7 | **39** | `59,37%` | `+2` (`+3/-1`) | `[-0,50%, +1,50%]` | `87,43 / 120,57` (`+5,27 ms`) | `286,34 / 396,0` |
| `v4_span2d` (`gated, g=0.20, b=1.0`) | `133/400` (`33,25%`) | `148/400` | `364` | 93 | 31 | 7 | 38 | `59,37%` | `+1` (`+1/-0`) | `[0,00%, +0,75%]` | `+5,15 ms` | `286,34 / 396,0` |

- **Giải thích cơ chế & Phân tích ca vỡ mới:** Soft-Overlap DP toàn cục (`mode="dp"`) làm vỡ hàng loạt ca đúng sẵn (`16` ca ở `v3`, `22` ca ở `v4`, đặc biệt `K≥4` ở `v4` rớt `38 -> 27`) do ép chọn lưới 2D cho cả những sự kiện hồi quy 1D đã định vị đúng. Ngược lại, **2D-IoU-Gated (`g=0.20, b=1.0`)** trên `vpg_sota_v3_span2d` chỉ can thiệp khi đỉnh 2D vượt chất lượng ô của hồi quy 1D hơn `0,20`, cứu **`3` ca** (`anet_cap_train_UsexiHSzIQI`, `anet_cap_train_bDTQVC0ASbE`, `anet_cap_train_iPU4muYW14Y`) với **`0` ca vỡ mới**, tăng đều cả `K=3` (`96->98`), `K=4` (`28->29`) và `Given-Video` (`147->151/400`), chi phí forward GPU cộng thêm chỉ **`+1,74 ms` trung vị** (`97,13 -> 98,87 ms`, `p99 = 133,21 ms`).
- **Kiểm tra E2E `Tune 200q` (`h2_tune200_e2e.json`, so với `v3_observed` chuẩn cùng lệnh):**
  - Pre-VLM: `VH@1 = 88,5%`, `FC@1` tăng `57/200 -> 58/200` (`29,00%`, `K≥4: 17 -> 18/113`).
  - Post-VLM (`margin_gate=0.32`): `VH@1 = 91,5%`, `FC@1` tăng `55/200 -> 56/200` (`28,00%`, `K≥4: 17 -> 18/113`, `PE: 57,65% -> 58,34%`), `e2e p99 = 3.512,56 ms`.

---

## 5. Kiểm Chứng Đơn Lần Trên `Valid-Confirm 400q` & Quyết Định Champion

Chỉ mở `Valid-Confirm 400q` **duy nhất 1 lần** cho ứng viên thắng vượt cổng `Tune` có `0` ca vỡ mới là **`vpg_sota_v3_span2d` (`span2d_mode="gated", gain_thresh=0.20, blend=1.0`)** ([`valid_confirm_check.json`](../work/experiments/vpg_chain_upgrade_20261203/valid_confirm_check.json)):

| Phương pháp (`Valid-Confirm`: `400` câu, `400` video xếp hạng Stage 1 / `1.078` item trong feature store) | `VH@1` | E2E `FC@1` | `GV FC@1` | `K=3` | `K=4` | `K≥5` | `K≥4` | `PE` | `net` (`+cứu/-hỏng`) | CI 95% | Lat GPU `med / p99` | VRAM alloc/res |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vpg_sota_v3` Champion cũ (`1D-off`, `48f`)** | `370/400` (`92,50%`) | `123/400` (`30,75%`) | `136/400` (`34,00%`) | 90/200 | 25/91 | 5/103 | 30/194 | `57,34%` | — | — | `94,89 / 126,64 ms` | — |
| **`vpg_sota_v3_span2d` (`gated, g=0.20, b=1.0`)** | **`371/400`** (`92,75%`) | **`124/400`** (`31,00%`) | **`137/400`** (`34,25%`) | **90/200** | **26/91** | **5/103** | **31/194** | **`57,70%`** | **`+1` (`+1/-0`)** | `[0,00%, +0,75%]` | `96,31 / 133,71 ms` (`+5,09 ms` CPU) | `286,67 / 382,0 MiB` |

- **Ca được cứu trên `Valid-Confirm 400q`:** `anet_cap_train_DVZCBD8-y2I` (`K=4`), **`0` ca vỡ mới**.
- **Quyết định Champion:**
  1. **Thăng hạng `vpg_sota_v3_span2d` (`span2d_mode="gated", gain_thresh=0.20, blend=1.0`) làm Champion mới cho đường 3-Backbone `48f`:** cải thiện đơn điệu trên cả `Tune 400q` (`133 -> 136/400`, `+3/-0`) và `Valid-Confirm 400q` (`123 -> 124/400`, `+1/-0`), tăng `K=4` và `Given-Video` trên cả hai tập, thêm `< 2 ms` trung vị (`p99 = 133,71 ms`) và `286,7 MiB` VRAM, giữ nguyên 100% tương thích ngược (`span2d_mode="off"` mặc định trong Python API). Lưu ý minh bạch: cỡ hiệu ứng trên `Valid-Confirm` là nhỏ (`+0,25 pp`, `CI 95% [0,00%, +0,75%]`).
  2. **Đường E2E Local `Tune 200q` giữ nguyên kỷ lục `61/200 (30,50%, VH@1=94,00%, p99=2.788,3 ms)`** với `vpg_sota_v4/rl + Coarse-to-Fine Top-5 + VLM margin_gate=0.32` (tắt `--vlm-refine-weakest`).
  3. **Niêm phong tuyệt đối** `test_manifest.json` và `fresh_test_manifest.json`.
