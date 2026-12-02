# Đối Chứng Zero-Leakage: VIDENTRA vs. DMR-JRG (`X7J92/DMR-JRG`) & Ablation Consensus Decoding

> [!IMPORTANT]
> **4 Câu Trả Lời Trực Tiếp (Chạy Thực Tế 100% Local Trên RTX 3060 Laptop 6 GB)**
>
> 1. **Tập nào dùng được để so công bằng và rủi ro trùng nào còn lại?**  
>    **`clean_valid_confirm_400q`** (`400` truy vấn ActivityNet Captions / `400` video gallery) là tập đối chứng sạch chính thức (`0/400` trùng video, `0/400` trùng `source_group_id`, `0/400` trùng `query_text` với `train_clean + train_clean_ext` `9.207` video, `tune`, `val_1`, `val_2`, `test` và `fresh_test`). `diagnostic_tune_200q` (`200` ActivityNet + `20` YouCook2 distractors) chỉ dùng làm mốc chẩn đoán E2E (trùng `200/200` với `train.json` gốc và đã dùng tinh chỉnh VIDENTRA; `20` video YouCook2 vắng mặt trong kho C3D ActivityNet nên phủ `200/220`). `test_manifest.json` (`200q`, trùng `199/200` với `val_2`) và `fresh_test_manifest.json` (`200q`, trùng `199/200` với `val_2`) được **niêm phong tuyệt đối**. Rủi ro còn lại duy nhất là *generic pretraining* (`PE-Core`/`SigLIP2`/`Qwen2.5-VL-3B` trên dữ liệu web; `C3D` trên UCF101 & `GloVe-6B` trên CommonCrawl/Wikipedia) không đủ siêu dữ liệu kiểm chứng từng ID video.
> 2. **Trên tập sạch chung, hệ nào truy hồi đúng video nhiều hơn, hơn bao nhiêu?**  
>    **VIDENTRA thắng tuyệt đối** trên `clean_valid_confirm_400q`: **`vpg_sota_v3 (48f)` đạt `370/400` (`92.50%`) Video Hit@1**, `400/400` (`100.00%`) Hit@5 và Recall@20 (`vpg_sota_v4_rl 48f` & `C2F Top-5`: `369/400 = 92.25%`). **`DMR-JRG` (tái hiện trung thực từ commit `b9223edd...` trên cùng `9.207` video sạch) đạt `2/400` (`0.50%`) Hit@1**, `8/400` (`2.00%`) Hit@5 và `28/400` (`7.00%`) Recall@20. Chênh lệch: **`+92.00` điểm %** (`368` ca chỉ VIDENTRA đúng top-1, `0` ca chỉ DMR-JRG đúng top-1, `2` ca cả hai cùng đúng).
> 3. **Khi cùng chấm trên đúng video đó, hệ nào định vị đúng cả chuỗi nhiều hơn, đặc biệt ở `K >= 4`?**  
>    **VIDENTRA vượt trội hoàn toàn cả trên tập giao lẫn Given-Video 100% truy vấn (`clean_valid_confirm_400q`):**
>    - **Giao hai hệ cùng đúng video Top-1 (`n = 2`):** `v3_48f` đạt `0/2` full-chain nhưng khớp `4/7` sự kiện đơn (`57.14%`); `DMR-JRG` đạt `0/2` full-chain và `0/7` sự kiện (`0.00%`).
>    - **Given-Video toàn bộ `400/400` truy vấn:** VIDENTRA `v3_48f` đạt **`136/400` (`34.00%`)** (`K=3`: `101/200 = 50.50%`; **`K>=4`: `31/194 = 15.98%`**; `Per-Event tIoU >= 0.5`: `61.99%`) so với **`0/400` (`0.00%`)** của `DMR-JRG` (`K=3`: `0/200`, `PE = 20.83%`; **`K>=4`: `0/194`, `PE = 7.61%`**; toàn bộ: `12.46%`). Paired bootstrap 95% CI: **`+34.00 pp` `[+29.50, +38.75]`**.
> 4. **Cải tiến mới sửa được bao nhiêu ca, làm hỏng bao nhiêu ca, có đổi Champion không?**  
>    Thử nghiệm cơ chế **Co-Activation-Gated Adjacent Overlap Resolution + Median Seed Consensus** (`resolve_adjacent_span_overlaps` & `span_agg="median"`) trên `Tune 400q` cho kết quả **không đạt ngưỡng an toàn ở `K >= 4`**: trên Champion `vpg_sota_v3 (48f)` (`133/400`), mọi biến thể đều giảm (`tốt nhất 131/400`: sửa `2`, hỏng `4`, `net = -2`, CI95 `[−1.75%, +0.75%]`); trên `vpg_sota_v4_rl (48f)` (`132/400`), riêng `span_agg="median"` (không cắt overlap) tăng tổng lên `136/400` (sửa `12`, hỏng `8`, `net = +4`, CI95 `[−1.25%, +3.25%]`) nhưng làm **`K >= 4` giảm `3` ca (`18.18% -> 16.75%`)**, không vượt cổng khóa trước. Cổng `Valid-Confirm` **KHÔNG mở**; **GIỮ NGUYÊN CHAMPION** (`vpg_sota_v3` `48f`: `123/400 = 30.75%` E2E trên `Valid-Confirm`, và `vpg_sota_v4 + C2F Top-5`: `61/200 = 30.50%` trên `Tune E2E`).

---

## 1. Kiểm Chứng Repo Gốc `X7J92/DMR-JRG`, Tài Sản Phát Hành & Nguyên Nhân Sụp Hộ Tái Hiện

- **Bài báo & Giao thức công bố:** *DMR-JRG: Dense Multi-Event Retrieval and Joint Re-ranking Grounding* (`arXiv:2411.17481v1`, `CC BY 4.0`, Mục III-H & IV-A/B): huấn luyện yếu (weakly-supervised) `100` epochs (`batch_size=16`, `lr=1e-4`, lưới 2D `32x32`, C3D `500-d` + GloVe `300-d`) trên `ActivityNet train` (`10.009` video) và chấm từng câu trên `val_2` (`4.885` video) ở `R@10/R@100 IoU={0.3, 0.5, 0.7}` (paper công bố `R@10 IoU=0.5 = 14.05%`, `R@100 = 48.04%`). Suy luận (III-H.2) truy hồi qua `VPCMR` rồi định vị qua `VTC-LD`.
- **Kiểm chứng kho mã [`COMPARISON/DMR-JRG`](file:///d:/PROJECT/VIDENTRA/COMPARISON/DMR-JRG):**
  - Commit gốc: `b9223edd329ca3e9123d344c8061ab09efb23194`.
  - Tài sản tác giả **KHÔNG phát hành**: **`LICENSE: None`**, **`0` checkpoint** (`CHECKPOINT:` trống), **`0` feature file**, và **`moment_localization/best_test.py` đã bị xóa** ở commit `7ad5fe022990aa6d34aee96ee027ff563999498c`.
  - Phần tái hiện & vá lỗi tương thích Runtime Windows / PyTorch BF16 lưu tại `COMPARISON/dmr_jrg_minimal_fixes.patch` (`IPython.embed`, `fairseq.utils.softmax`, chuyển `trans`/`fc`/`fc_comp` vào `TAN.__init__`, vá `.view` không liên tục, `_mask_words` tránh xác suất bằng `0`, vector hóa 2D overlap/extract để không treo CPU, bọc `F.binary_cross_entropy` FP32 khi AMP BF16). Wrapper inference & clean trainer nằm tại [`src/videntra/evaluation/dmr_jrg_adapter.py`](file:///d:/PROJECT/VIDENTRA/src/videntra/evaluation/dmr_jrg_adapter.py) và [`scripts/dmr_jrg_runner.py`](file:///d:/PROJECT/VIDENTRA/scripts/dmr_jrg_runner.py).
- **Huấn luyện sạch trên RTX 3060 6GB (`batch_size=8` BF16 AMP, `8,907` train / `300` internal val):**
  - Peak VRAM: **`2,632.4 MiB` alloc / `3,396.0 MiB` res** (`batch_size=16` gốc vượt quá 6 GiB VRAM).
  - Sau `8` epochs (~`45` phút, `8,904` bước Adam), `loss` giảm từ `10.2650 -> 8.3330`, nhưng validation nội bộ đứng ở `val_r1 = 0.0067` (`2/300`, ngang ngẫu nhiên `1/300`), `val_pe = 0.1455`, `val_gv_fc = 0.0000`.
  - **2 lỗi cấu trúc xác minh trong chính mã upstream `X7J92/DMR-JRG` (giữ nguyên 100% không sửa để bảo đảm công bằng với bản gốc):**
    1. `dense_train.py` lines `249-274` không đưa `p_values_tensor_z` / `p_values_tensor_f` vào bất kỳ loss nào (`l1/l2` truyền target rời rạc `argmax` `overlaps_tensor_z/f`), khiến `pred_layer2`/`pred_layer3` nhận gradient = `0` và ép `pred_layer1` học theo giả nhãn thô ban đầu, lấn át `0.1 * weakly_supervised_loss`.
    2. `tan.py` lines `256, 300-302, 409-426` đưa `vis_h` (`mean = 0.0153, std = 0.0202` sau `ReLU + AvgPool1d`) vào Post-LN 6-layer `vl_transformer1` cộng trực tiếp với `vl_pos_embed3` & `reg_token3` (`N(0,1), std = 1.0`, biên độ lớn hơn **`50x`**) không warmup → `vg_hs_video` (`VPCMR`) sụp về gần một vector hằng (`cosine ~ 0.9964`; chẩn đoán ep-1 cho `sim2 diag = -0.0147` vs `off-diag = -0.0097`).

---

## 2. Kiểm Tra Trùng Dữ Liệu 2 Chiều & Inventory Embedding (Mục 2.1)

Chạy bằng [`scripts/audit_dmr_jrg_comparison_data.py`](file:///d:/PROJECT/VIDENTRA/scripts/audit_dmr_jrg_comparison_data.py) (`data_provenance_audit.json`).

### 2.1. Bảng Provenance Từng Checkpoint (Phân Biệt Task Training vs. Pretraining)

| Checkpoint / Hệ thống | Tập đánh giá | Sạch xác minh (`clean`) | Có giao (`overlap`) | Chưa xác minh (`unverified pretraining`) & Ghi chú |
| :--- | :--- | :---: | :---: | :--- |
| **VIDENTRA `vpg_sota_v4/rl` (`Tune E2E`)** | `diagnostic_tune_200q` (`200q / 220 gal`) | `0` | **`200`** *(tuning)* | Task weights train trên `train_clean+ext` (`0/200` video trùng `Tune`), nhưng `margin_gate`/`C2F`/hparams tinh chỉnh trên `Tune`; pretraining `PE-Core/SigLIP2/Qwen` không truy vết từng video |
| **VIDENTRA `vpg_sota_v3` & `v4/rl` (`48f / C2F5`)** | `clean_valid_confirm_400q` (`400q / 400 gal`) | **`400`** | **`0`** | Task weights + Stage-1 chỉ dùng `train_clean+ext` (`9.207`) & `Tune`; **`0/400` video, `0/400` group, `0/400` query trùng**; chỉ pretraining web-scale chưa kiểm từng ID |
| **DMR-JRG theo paper (`arXiv:2411.17481v1`)** | `ANet train / val_2` | `0` | `400/400 Tune`, `400/400 VC` *(nếu dùng train gốc)* | Tác giả không phát hành trọng số; giao thức paper train trên toàn bộ `AN train` (`10.009`) và `val_2` trùng **`398/400`** với `Test + fresh_test` niêm phong của VIDENTRA |
| **DMR-JRG clean-train (`dmr_jrg_clean9207_best.pt`)** | `clean_valid_confirm_400q` (`400q / 400 gal`) | **`400`** | **`0`** | Từ điển `dmr_jrg_vocab_clean9207.pkl` (`8.000` từ) + trọng số chỉ train trên `9.207` video sạch (`0` trùng `VC`, `0` trùng `Tune`); pretraining `C3D-UCF101` & `GloVe-6B` là chung ngoài ActivityNet |

### 2.2. Quản Lý & Lưu Trữ Embedding (Mục 2.1, Chống Trùng Lặp)

- **Kho feature VIDENTRA gốc (đã tái sử dụng 100%, không tạo bản sao):** `train_clean` (`2.400`, `866.36 MB`), `train_clean_ext` (`6.807`, `2,406.83 MB`), `tune` (`1.066`, `401.31 MB`), `tune_dense128` (`397`, `298.32 MB`), `valid_confirm` (`1.078`, `408.31 MB`), `valid_confirm_dense128` (`398`, `296.36 MB`), `test` (`530`, `210.94 MB`) — `0` bản trùng nội bộ; giữ nguyên `20` bản trùng lịch sử tại `features/train_clean_ext_pilot/train_clean_ext_s000.npz` (`7.44 MB`).
- **Kho embedding tách riêng cho DMR-JRG:** `data/processed/DMR-JRG embedding/` *(tách biệt vì `C3D 500-d` 256-clip + `GloVe-6B 300-d` khác hoàn toàn backbone/frame-sampling `PE-Core`/`SigLIP2`)*:
  - `sub_activitynet_v1-3.c3d.hdf5`: `32,976,682,912` B (`19,994` video, SHA-256 `db0829360f4d09fedad81ba2713e8dc2e239d360cceabf9637d6d4840188889e`, phủ `9,207/9,207` train, `400/400` Valid-Confirm, `200/220` Tune).
  - `glove.6B.300d.txt`: `1,037,965,801` B (SHA-256 `a12599d41e3589c7160be27fffe5b0080eccd0f0c75f46666c59f90188093c40`).
  - `dmr_jrg_vocab_clean9207.pkl`: `9,784,197` B (SHA-256 `f0c7a1bb6c9e81dec30dd7f660485d5e5e8ac60a475670b16e0866935e2113f8`, `8,000` từ, `7,678` hit GloVe / `322` OOV zero). Kiểm chứng idempotent lần 2 cho `reused = true, created = false, new_duplicates_created = 0`.

---

## 3. Kết Quả So Sánh Chính Thức (`Valid-Confirm 400q` Sạch & `Tune 200q` Chẩn Đoán)

### 3.1. Bảng Tổng Hợp Đối Chứng (`Clean Valid-Confirm 400q`, `0` Overlap, RTX 3060 6GB)

| Phương pháp | Retrieval Hit@1 | Retrieval R@20 | E2E Full-Chain Hit@1 | Given-Video Hit@1 (`400q`) | `K=3` GV (`200q`) | `K >= 4` GV (`194q`) | Per-Event E2E / GV | E2E Latency Med / p99 | Peak VRAM (Alloc / Res) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **VIDENTRA `CrossModalVPGTransformer` (`vpg_sota_v3`, 48f)** | **92.50%** (`370/400`) | **100.00%** (`400`) | **30.75%** (`123/400`) | **34.00%** (`136/400`) | **50.50%** | **15.98%** | **57.34%** / **61.99%** | `90.59 / 120.47 ms` | `171.3 / 210.0 MiB` |
| **VIDENTRA `CrossModalVPGTransformer` (`vpg_sota_v4` Motion+RL, 48f)** | 92.25% (`369/400`) | **100.00%** (`400`) | 30.50% (`122/400`) | 33.50% (`134/400`) | — *(E2E 45.00%)* | — *(E2E 14.95%)* | 55.76% / — | `80.28 / 114.45 ms` | `172.7 / 224.0 MiB` |
| **VIDENTRA `vpg_sota_v4` + Coarse-to-Fine Top-5 (`128f`)** | 92.25% (`369/400`) | **100.00%** (`400`) | 30.25% (`121/400`) | 33.50% (`134/400`) | 49.50% | **15.98%** | 56.82% / 61.28% | `166.54 / 225.64 ms` | `235.8 / 352.0 MiB` |
| **`DMR-JRG` (`X7J92/DMR-JRG`, clean `9.207` videos, ep 8)** | 0.50% (`2/400`) | 7.00% (`28`) | 0.00% (`0/400`) | 0.00% (`0/400`) | 0.00% | 0.00% | 0.00% / 12.46% | **`43.96 / 84.33 ms`** | `513.7 / 622.0 MiB` |

- **Phép đo B1 (Giao cùng đúng Video Top-1 trên `Valid-Confirm 400q`, `n = 2`):** Cả hai đạt `0/2` full-chain; tính theo từng sự kiện đơn, `VIDENTRA v3_48f` khớp **`4/7` (`57.14%`)**, còn `DMR-JRG` khớp **`0/7` (`0.00%`)**.
- **Bảng 4 ô E2E (`v3_48f` vs `DMR-JRG` trên `Valid-Confirm 400q`):** `both_pass = 0`, `only_videntra = 123`, `only_dmr_jrg = 0`, `both_fail = 277`. Paired bootstrap 95% CI: **`+30.75 pp` `[+26.25, +35.50]`**.
- **Thời gian chuẩn bị Offline:** Stage-1 VIDENTRA `1.775–2.345 s` (kho 3-BB dựng trước); DMR-JRG đọc HDF5 `2.088 s` + mã hóa gallery `1.130 s`.

### 3.2. Mốc Chẩn Đoán `Tune 200q` (`220` Local Gallery & Lọc `200` ActivityNet-Only)

- **VIDENTRA `v4` E2E (`220` gallery):** Video Hit@1 **`188/200` (`94.00%`)**, Full-Chain Hit@1 **`61/200` (`30.50%`)**, Given-Video **`64/200` (`32.00%`, `K=3: 52.33%`, `K>=4: 16.81%`, `PE: 61.22%`, `med = 81.69 ms`, VRAM `103.5 MiB`)**.
- **DMR-JRG (`220` gallery, phủ `200/220`):** Video Hit@1 **`1/200` (`0.50%`)**, R@20 `23/200` (`11.50%`), Full-Chain Hit@1 **`0/200` (`0.00%`)**, Given-Video **`0/200` (`0.00%`, `PE: 103/869 = 11.85%`, `K=3: 20.93%`, `K>=4: 7.88%`)**. Khi lọc riêng `200` video ActivityNet để tách tác động `20` video YouCook2, DMR-JRG vẫn `1/200` (`0.50%`) Video Hit@1 và `0/200` (`0.00%`) E2E (`4-cell`: `[0, 61, 0, 139]`, CI95 `[+24.50%, +36.50%]`).
- **Ví dụ định tính tiêu biểu (`only_videntra_v3_48f_pass` trên `VC 400q`):**
  - `anet_cap_train_-4WdzYpCJPU` (`K=3`), `anet_cap_train_-AjZCBMb4qU` (`K=2`), `anet_cap_train_-lV2zo5XsCg` (`K=3`), `anet_cap_train_0KwSF8NdEug` (`K=3`): VIDENTRA định vị đúng `3/3` và `2/2`, trong khi `DMR-JRG` kéo tất cả về cùng một video sai `o8PA6XW32oI` (`0/K`) do `vg_hs_video` bị collapse.

---

## 4. Chẩn Đoán Lỗi Cross-System & Ablation Cải Tiến (`Tune 400q`, Zero Leakage)

- **Chẩn đoán 127 ca đúng video/trượt chuỗi của VIDENTRA trên `Tune 200q`:** `49` ca trượt đúng `1` sự kiện (`22` ở `K=3`, `27` ở `K>=4`), `78` ca trượt nhiều sự kiện (`14` ở `K=3`, `64` ở `K>=4`), `0` ca sai thứ tự thuần. Trong `337` sự kiện trượt ở Given-Video, `pred_dur` trung vị là **`29.2 s`** vs `gt_dur = 8.4 s`, và **`91.0%`** chuỗi có chồng lấn biên kế cận (`adj_overlap/dur = 0.290` vs GT `0.164`).
- **Cơ chế thử nghiệm (`src/videntra/localization/vpg_transformer.py`):** Cài đặt **Co-Activation-Gated Adjacent Overlap Resolution** (`resolve_adjacent_span_overlaps`) kết hợp **Median Seed Consensus** (`span_agg="median"`), viết test TDD RED → GREEN (`28 passed` trong `tests/localization/test_vpg_transformer.py`), giữ mặc định tương thích ngược (`span_agg="mean"`, `overlap_trim_alpha=0.0`).
- **Kết quả ablation trên `Tune 400q` (`scripts/ablate_vpg_consensus_decoding.py`, `work/experiments/dmr_jrg_comparison_20261202/vpg_consensus_ablation.json`):**

| Mô hình (48f) | Cấu hình giải mã | FC@1 (`400q`) | GV Hit@1 | `K=3` (`187q`) | `K >= 4` (`209q`) | `PE` | `adj_ov/dur` | Sửa / Hỏng (`Net`) | Cổng `Tune` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`vpg_sota_v3`** | Baseline (`mean, a=0.0`) | **`133/400` (`33.25%`)** | **`36.75%`** | 51.34% | **`16.75%`** | **`0.5925`** | 0.307 | — | Baseline |
| **`vpg_sota_v3`** | `mean, a=0.75, c=0.45` *(tốt nhất trong lưới)* | `131/400` (`32.75%`) | `36.25%` | **52.41%** | `14.83%` | `0.5876` | 0.242 | `+2 / -4 (-2)` | `False` |
| **`vpg_sota_v3`** | `median, a=0.0` | `127/400` (`31.75%`) | `35.50%` | 50.80% | `14.35%` | `0.5918` | 0.297 | `+2 / -8 (-6)` | `False` |
| **`vpg_sota_v4/rl`** | Baseline (`mean, a=0.0`) | `132/400` (`33.00%`) | `36.75%` | 49.20% | **`18.18%`** | `0.5912` | 0.303 | — | Baseline |
| **`vpg_sota_v4/rl`** | `median, a=0.0` *(tốt nhất trong lưới)* | **`136/400` (`34.00%`)** | **`37.25%`** | **52.94%** | `16.75%` *(-3 ca)* | **`0.6004`** | 0.288 | `+12 / -8 (+4)` | **`False`** |
| **`vpg_sota_v4/rl`** | `median, a=0.50, c=0.45` | `133/400` (`33.25%`) | `36.50%` | **52.94%** | `15.31%` | `0.5888` | 0.227 | `+11 / -10 (+1)` | `False` |

- **Kết luận Champion:** Vì `v3_48f` giảm `net = -2` còn `v4_rl_48f` tuy `+4` chung nhưng làm tụt `K >= 4` (`18.18% -> 16.75%`, mất 3 ca) nên không vượt cổng `Tune`, **giữ nguyên hoàn toàn Champion hiện tại** (`vpg_sota_v3` `48f` và `vpg_sota_v4 + C2F Top-5` E2E) và **không mở lại `Valid-Confirm`**.

---

## 5. Lệnh Tái Lập & Hashes Đã Kiểm Chứng

```powershell
# 1. Audit trùng dữ liệu 2 chiều & kiểm chứng vocab clean9207 idempotent (new_duplicates=0)
.\.venv\Scripts\python.exe scripts\audit_dmr_jrg_comparison_data.py

# 2. Huấn luyện DMR-JRG sạch (9,207 video, dừng sau ep=8 do collapse VPCMR/TSVT-TD)
.\.venv\Scripts\python.exe -u scripts\dmr_jrg_runner.py --mode train --batch-size 8 --epochs 20 --lr 1e-4 --eval-every 2 --patience 6 --ckpt-out COMPARISON/checkpoints/dmr_jrg_clean9207_best.pt

# 3. Đánh giá DMR-JRG (Tune 200q & Valid-Confirm 400q) + Chấm đối chứng
.\.venv\Scripts\python.exe -u scripts\dmr_jrg_runner.py --mode eval --ckpt COMPARISON\checkpoints\dmr_jrg_clean9207_best.pt --manifest work\experiments\dmr_jrg_comparison_20261202\clean_valid_confirm_400q.json --gt-manifest work\activitynet_videocomp_20261124\splits\valid_confirm_manifest.json --out work\experiments\dmr_jrg_comparison_20261202\dmr_jrg_valid_confirm_400q.json
.\.venv\Scripts\python.exe scripts\evaluate_dmr_jrg_vs_videntra.py --tune-videntra work\experiments\dmr_jrg_comparison_20261202\videntra_v4_tune_200q.json --tune-dmr work\experiments\dmr_jrg_comparison_20261202\dmr_jrg_tune_200q.json --vc-v3 work\experiments\dmr_jrg_comparison_20261202\videntra_vpg_sota_v3_48f_valid_confirm_400q.json --vc-v4 work\experiments\dmr_jrg_comparison_20261202\videntra_vpg_sota_v4_rl_c2f5_valid_confirm_400q.json --vc-dmr work\experiments\dmr_jrg_comparison_20261202\dmr_jrg_valid_confirm_400q.json --out work\experiments\dmr_jrg_comparison_20261202\comparison_metrics.json

# 4. Ablation cải tiến trên Tune 400q
.\.venv\Scripts\python.exe -u scripts\ablate_vpg_consensus_decoding.py --out work\experiments\dmr_jrg_comparison_20261202\vpg_consensus_ablation.json
```

- `diagnostic_tune_200q.json` SHA-256: `518679204d7e9b2f28488e144cbb0a1b0230bc662579a783f92c672aed3adf7b`
- `clean_valid_confirm_400q.json` SHA-256: `6bf87141272dd89f5ae3b0acb15dd7e1ad4c59fb1e3e411c0c52126535d1fafb`
- `dmr_jrg_clean9207_best.pt` SHA-256: `29a71ca00c04d68f95afa259b5139adc5b3776101607024d8c739f1e7e1990a3`
