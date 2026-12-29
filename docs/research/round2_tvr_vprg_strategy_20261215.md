# Chiến lược Nghiên cứu Vòng 2 — Kiểm toán Đối thủ 2025–2026, Phân rã Lỗi `tvr_dev`, 3 Giả thuyết Track 2 & Quản trị Niêm phong Track 1 (`val_2`)

- **Ngày thực hiện:** `2026-12-15`
- **Vai trò:** `research-lead` (Gemini 4 Neon High — nghiên cứu khoa học, phân tích lỗi định lượng, thiết kế kiến trúc & thực nghiệm, kiểm toán giao thức; không sửa mã nguồn production, không chạy GPU)
- **Skills sử dụng:** `multimodal-retrieval` (global), `scientific-critical-thinking` (global)
- **Kỷ luật Zero-Leakage đã tuân thủ tuyệt đối:**
  - Tuyệt đối **không đọc nhãn / không đánh giá** trên `tvr_val_release.jsonl`, `val_2.json`, `valid_confirm_manifest.json`, `test_manifest.json`, `fresh_test_manifest.json`.
  - Mọi phân tích định lượng Track 2 thực hiện duy nhất trên `work/external_benchmarks/tvr_dev/tvr_dev.jsonl` (`10.920` câu / `2.184` video), `vr_stage1_v2`, `vcmr_stage2/tvr_dev_preds_top100.json`, và kiểm toán độc lập `train_select100_top2000` + `tvqa_preprocessed_subtitles.jsonl` trên tập ID của `tvr_dev`.

---

## Tóm tắt Điều hành (4 Phát hiện Quyết định Vòng 2)

1. **Kiểm toán Đối thủ 2025–2026 (Không có đối thủ mới vượt mốc trong cùng điều kiện):**
   - **Track 2 (TVR VCMR, Matched Features `RN152+SF + RoBERTa`, full modality, `10.895` queries):** Chưa có công trình 2025–2026 nào công bố vượt **DeMUL** (*IEEE TCSVT 2026*, `VCMR @0.5 = 21.37/34.11/39.31/47.43`, `@0.7 = 11.92/25.27/31.34/39.79`, tái hiện `11.93/25.28/31.34/39.79`) trong **cùng điều kiện Matched Features**. Hai công trình 2026 vượt mốc `11.92%` là **GenSpan** (`12.12%`, dùng CLIP + LLaMA-3.1 + CogVideoX) và **DiTraR** (`12.76%` ensemble / `13.55%` + Qwen3.5-27B, dùng CLIP + BGE-base + RN152+SF) đều thuộc nhóm **Open Features / Extra Foundation Models** (tách bảng rõ).
   - **Track 1 (ActivityNet Captions VPRG `val_2`, `4.885` paragraphs / `17.031` sentences):** **DMR-JRG** (*IEEE TMM 2025*, `16.19/55.54`, `14.05/48.04`, `8.65/29.22`) vẫn là mốc công khai duy nhất có bảng số đầy đủ trên đúng giao thức VPRG `val_2` (các công trình kế tiếp như **DIIR** *IEEE TIP 2025* và **DCIML** *IEEE TMM 2026* bị paywall, không có repo/bảng mở; các paper 2025–2026 trên arXiv như **AMDNet**, **EventFormer**, **GenSpan**, **RELAY** đều chạy PRVR hoặc VCMR đơn câu).
2. **Phát hiện Kiểm toán Nghiêm trọng — `train_select100_top2000` BỊ RÒ RỈ TRAIN→DEV (`R@10 = 98.53%`):**
   - Kiểm toán trực tiếp trên `10.920` câu `tvr_dev` chứng minh `train_select100_top2000` được tạo bởi `first_stage_trained_model` của CONQUER (huấn luyện **195 epochs trên toàn bộ `tvr_train` bao gồm cả `tvr_dev`**!) và lọc bỏ `391` câu `train` có GT rank `> 100` (gây thiếu đúng **`45` câu trong `tvr_dev`**).
   - Khi lọc trên `2.184` video `tvr_dev`, `train_select100_top2000` đạt **`R@1 = 61.87%`, `R@10 = 98.53%`** (so với HERO chưa từng thấy `tvr_val` chỉ đạt `R@1 = 29.01%, R@10 = 63.07%`).
   - **CẤM TUYỆT ĐỐI** dùng `train_select100_top2000` làm shortlist đánh giá hay tinh chỉnh trọng số `HERO-Fusion` trên `tvr_dev`!
3. **Phân rã Lỗi `tvr_dev` — 2 Nút thắt Cốt lõi & Đột phá BM25 Phụ đề Gốc:**
   - **Localization của Stage-2 đã rất mạnh:** Khi xếp đúng video ở top-1, ngay cả bản nhỏ `Stage-2 v1 (6 epochs)` đạt `Cond IoU>=0.5 = 51.69%`, **`Cond IoU>=0.7 = 31.16%`** (cao hơn SVMR `26.85%` của DeMUL!).
   - **Nút thắt #1 (Stage-1 VR tụt còn `12.40%` R@1 vs HERO `29.01%` / SQuiDNet `31.61%`):** 5 nguyên nhân gốc đã xác minh từ code: (i) bag-of-words ColBERT tách rời clip thay vì Multi-Scale Contiguous Clip MaxSim, (ii) **không có cross-attention nội-video `V↔S`** nên luồng visual mù hoàn toàn với tên nhân vật TV (*Rachel, Sheldon, House*), (iii) lỗi mask `s_mask=True` cho clip rỗng + ép `l_s` trên `74.1%` câu thuần ảnh `v` phá hủy VR nhóm `t` xuống còn **`8.76%`**, (iv) bỏ phí hoàn toàn nhãn `[st, ed]` (không có FrameCL), và (v) bỏ qua **BM25 từ vựng trên phụ đề gốc `tvqa_preprocessed_subtitles.jsonl`**.
   - **Thực nghiệm chẩn đoán tức thời trên `tvr_dev` (CPU, 16 giây, 0 training, 0 model ngoài):** Pure Lexical BM25 trên phụ đề chính thức TVR đạt **`R@1 = 13.11%`** (riêng `t = 20.00%`, `vt = 20.59%`, `v = 10.57%` nhờ tên nhân vật!) — vượt cả neural `vr_stage1_v2` (`12.05%`)! Khi ghép thô `RRF(vr_v2_fused + 0.8*BM25)`, Own VR lập tức nhảy từ `13.74% / 45.77%` lên **`18.99% / 54.94% / 88.17%` (`+5.25 pp R@1`, `+9.17 pp R@10`)** trước cả khi sửa mạng Stage-1!
   - **Nút thắt #2 (Rò rỉ `-21.28 pp` Video Recall trong Top-100 & Lệch Z-Score/Pre-NMS):** Stage-1 đưa GT vào Top-50 ở `72.03%` câu, nhưng trong Top-100 moment của Stage-2 v1 chỉ còn `50.75%` video GT xuất hiện (`Unique videos trong Top-10 = 2.93`, `Top-100 = 11.91`) vì `vr_z` cộng hằng số quá lớn + cắt `top-600` toàn cục trước NMS làm video top-10 nuốt sạch slot. Ngoài ra, `C1_IN_VR50_HAS_07_IN_TOP100 = 21.85%` câu đã có đúng span `IoU >= 0.7` trong Top-100 nhưng bị xếp dưới rank 1; nhóm moment ngắn `< 3s` (`23.7%` queries) tụt `Cond0.7 = 16.46%` do offset chỉ supervise tại đúng 1 điểm `(i_s, i_e)` và Stage-2 dùng `n_neg = 4` + lỗi `use_sub_loss = ... or gt_sub_any`.
4. **Quản trị Xung đột Niêm phong Track 1 (`val_2` chồng `199` video `test` + `199` video `fresh_test`):**
   - Phát triển, sửa lỗi kiểm toán và chạy **H3-T1** (boundary tightening) hoàn toàn trên `VPRG Dev (N=4.885, 0 overlap val_2)` và ưu tiên hoàn tất **Track 2 TVR trước** (0 xung đột niêm phong).
   - Trước khi chạy lượt đánh giá cuối duy nhất trên `val_2`, bắt buộc ghi rõ **mâu thuẫn giữa `swarm_resume_20261215.md` §2 và §6**, áp dụng **Quy trình Niêm phong 5 điểm** (tuyệt đối không mở `test`/`fresh_test`, trích xuất feature riêng từ raw media, chấm tổng hợp 1 lần duy nhất không phân tích lỗi), và **không tự ý kích hoạt `shutdown.exe` khi chưa có xác nhận quyền tiêu thụ 398 video chồng lấn từ chủ dự án**.

---

## 1. Bảng Đối chứng Tài liệu & Đối thủ Cập nhật (2020–2026)

> **Quy tắc khoa học:** Tách tuyệt đối (i) **Matched Features** vs **Open Features / Extra Models**, (ii) **Published** vs **Reproduced**, (iii) **Own Exhaustive VR** vs **HERO Shortlist**, và (iv) **VPRG (Paragraph)** vs **VCMR/VSRG (Single-Sentence)** vs **PRVR (VR-only)**.

### 1.1. Track 2 — TVR Validation (`10.895` queries, `2.179` videos, Full Modality Video+Subtitles)

#### Bảng 1A: Nhóm Matched Features (`RN152+I3D` hoặc `RN152+SF` + `RoBERTa`, Fully-Supervised) — *Mục tiêu đối đầu trực tiếp*
| Phương pháp | Năm, Venue & Nguồn xác minh | Pool ứng viên | Visual + Text Features | NMS | VCMR @0.5 (R@1/5/10/100) | **VCMR @0.7 (R@1/5/10/100)** | VR R@1 / R@10 | Trạng thái |
| :--- | :--- | :--- | :--- | :-: | :---: | :---: | :---: | :---: |
| **XML** | ECCV 2020 ([jayleicn/TVRetrieval](https://github.com/jayleicn/TVRetrieval)) | Own top-100 | RN152+I3D + RoBERTa | None | `6.17 / – / 21.66 / –` | `2.91 / – / 10.12 / 25.10` | `18.52 / –` | Published |
| **ReLoCLNet** | SIGIR 2021 ([arXiv:2105.06247](https://arxiv.org/abs/2105.06247)) | Own top-100 | RN152+I3D + RoBERTa | 0.5 | `8.03 / – / 27.95 / –` | `4.15 / – / 14.41 / 32.94` | `22.63 / –` | Published |
| **HERO** | EMNLP 2020 ([arXiv:2005.00200](https://arxiv.org/abs/2005.00200)) | 1-Stage (HowTo100M+TV) | RN152+SF + RoBERTa | – | `10.70† / – / 26.71† / –` | `6.95† / – / 16.26 / 24.55` | `30.70 / –` | Published |
| **CONQUER** | ACM MM 2021 ([houzhijian/CONQUER](https://github.com/houzhijian/CONQUER)) | **HERO top-10** | RN152+SF + RoBERTa | 0.7 | `13.57 / – / 32.12† / –` | `7.76 / – / 22.49 / 35.17` | `30.33 / –` | Published |
| **SQuiDNet** | ECCV 2022 ([arXiv:2210.08714](https://arxiv.org/abs/2210.08714)) | **Own top-10** | RN152+SF + RoBERTa | 0.5/0.7 | `15.05‡ / – / 33.20‡ / –` | `8.52 / – / 28.41‡ / –` | **`31.61 / –`** | Published |
| **CKCN** | IEEE TMM 2023 | **HERO top-10** | RN152+SF + RoBERTa | – | `13.69 / – / 33.98‡ / –` | `7.92 / – / 22.00 / 39.87` | `30.95 / –` | Published |
| **DMFAT** | IEEE TCSVT 2023 | **HERO top-10** | RN152+SF + RoBERTa | – | `13.75 / – / 34.20‡ / –` | `7.99 / – / 23.81 / 36.89` | `30.80 / –` | Published |
| **MINUTE** | arXiv 2023 ([2301.13606](https://arxiv.org/abs/2301.13606)) | **HERO\* top-10** | RN152+SF + RoBERTa | – | `19.22 / – / – / –` | `10.70 / – / 29.37 / 45.09` | – | Published |
| **EventFormer** | arXiv 2024 / ECIR 2026 ([2402.13566](https://arxiv.org/abs/2402.13566)) | **Own top-10** | RN152+SF + RoBERTa | – | `16.04‡ / – / 35.12‡ / –` | `10.12 / – / 27.54 / 42.88` | `28.44 / –` | Published |
| **PREM (own VR)** | ACM ICMR 2024 ([2402.13576](https://arxiv.org/abs/2402.13576)) | **Own top-10** | RN152+SF + RoBERTa | – | `16.08 / – / – / –` | `9.01 / – / – / –` | `26.70 / –` | Published |
| **PREM† (HERO\* VR)** | ACM ICMR 2024 ([2402.13576](https://arxiv.org/abs/2402.13576)) | **HERO\* top-10** | RN152+SF + RoBERTa | – | `19.74 / – / – / –` | `11.12 / – / – / –` | – | Published |
| **DeMUL (Published)** | IEEE TCSVT 2026 ([TCSVT26-DeMUL](https://github.com/iLearn-Lab/TCSVT26-DeMUL), DOI `10.1109/TCSVT.2026.3705906`) | **HERO top-10** | **RN152+SF + RoBERTa** | **0.7** | **`21.37 / 34.11 / 39.31 / 47.43`** | **`11.92 / 25.27 / 31.34 / 39.79`** | `29.01 / 63.07` | Published |
| **DeMUL (Reproduced — Mốc Khóa)** | Local repro (`demul_repro/val_full/`, `96a332fb`, `model.ckpt`) | **HERO top-10** | **RN152+SF + RoBERTa** | **0.7** | **`21.37 / 34.11 / 39.31 / 47.43`** | **`11.93 / 25.28 / 31.34 / 39.79`** | `29.01 / 63.07` | **Reproduced** |

> **Điều kiện thắng khóa chặt cho Track 2 (`max(Published, Reproduced)` trên từng cột):** Một cấu hình hợp lệ duy nhất phải đồng thời vượt **cả 8 cột**:
> - `IoU=0.5`: `R@1 > 21.37%`, `R@5 > 34.11%`, `R@10 > 39.31%`, `R@100 > 47.43%`
> - `IoU=0.7`: `R@1 > 11.93%`, `R@5 > 25.28%`, `R@10 > 31.34%`, `R@100 > 39.79%`

#### Bảng 1B: Nhóm Open Features / Extra Foundation Models / Training-Free & Công trình PRVR 2025–2026 (Đối chiếu bối cảnh — KHÔNG cùng điều kiện Matched Features)
| Phương pháp | Năm, Venue & URL | Task & Supervision | Features / Mô hình bổ sung | TVR Val Kết quả chính | Giá trị học thuật rút ra cho VIDENTRA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GenSpan** | arXiv Mar 2026 ([2603.22121v2](https://arxiv.org/abs/2603.22121)) | VCMR, Fully-Sup | CLIP + LLaMA-3.1 + CogVideoX | `@0.5: 18.77/40.56`, `@0.7: 12.12/33.31` | Mạnh ở multi-verb span generation |
| **DiTraR (Single)** | arXiv Nov 2026 ([2611.27931v1](https://arxiv.org/abs/2611.27931)) | VCMR, Fully-Sup | CLIP ViT-B/32 + RN152+SF + BGE-base | `@0.5: 20.23/44.30`, `@0.7: 11.07/31.40/47.97` | Exhaustive witness-interval energy + same-show hard negatives |
| **DiTraR (4× Ens / +Qwen3.5-27B)** | arXiv Nov 2026 ([2611.27931v1](https://arxiv.org/abs/2611.27931)) | VCMR, Fully-Sup | 4× Scorers (+ Qwen3.5-27B verifier) | Ens: `22.83 / 12.76`; Full: **`24.36 / 13.55`** | Multi-seed/multi-scorer energy calibration + transcript verification |
| **RELAY (Video+Sub)** | arXiv Nov 2026 ([2611.29877v1](https://arxiv.org/abs/2611.29877)) | VCMR, Training-Free | Open VLM + subtitle prompt cache | `@0.5 R@1 = 10.50` (VR R@1 = 23.9%) | Cho thấy giá trị lớn của RRF + truy xuất phụ đề |
| **GMMFormer / v2** | AAAI 2024 / arXiv 2025 | **PRVR (VR-only)** | Visual-only (no subtitles) | PRVR TVR (visual-only) | Multi-scale Gaussian-weighted clip pooling tránh pha loãng ngữ nghĩa |
| **AMDNet** | arXiv Apr 2025 | **PRVR (VR-only)** | Visual-only | PRVR TVR / ActivityNet | Active moment anchor discovery lọc nền video dài |
| **HLFormer** | ICCV 2025 | **PRVR (VR-only)** | Visual-only | PRVR TVR / ActivityNet | Cấu trúc thứ bậc `moment ≺ video` (clip-level max alignment) |
| **MSC-PRVR** | NeurIPS 2025 | **PRVR (VR-only)** | Visual-only | PRVR TVR / ActivityNet | Chống semantic collapse giữa các sự kiện khác nhau trong cùng video |

### 1.2. Track 1 — ActivityNet Captions VPRG `val_2` (`4.885` paragraphs, `17.031` sentences)
| Phương pháp | Năm, Venue & URL | Task & Query | Supervision & Features | R@10 @0.3 | R@100 @0.3 | **R@10 @0.5** | R@100 @0.5 | R@10 @0.7 | R@100 @0.7 | Ghi chú giao thức |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **JSG** | ACM MM 2023 ([Code_JSG](https://github.com/CFM-MSG/Code_JSG)) | VSRG (1 câu) | Fully-Sup, I3D + RoBERTa | 13.27 | 40.61 | 8.76 | 29.98 | 3.83 | 15.78 | Corpus single-sentence (`IoU >= m`) |
| **DMR-JRG (BERT)** | IEEE TMM 2025 ([2411.17481](https://arxiv.org/html/2411.17481v1)) | **VPRG (Paragraph)** | Weakly-Sup, C3D + BERT | 15.23 | 53.11 | 13.86 | 47.42 | 8.29 | 29.04 | DMR-JRG Table VI |
| **DMR-JRG (W2V+BiLSTM)** *(Mốc chính)* | IEEE TMM 2025 (Vol. 27, pp. 5879–5894, DOI `10.1109/TMM.2025.3565981`, `X7J92/DMR-JRG` `b9223edd`) | **VPRG (Paragraph)** | Weakly-Sup, C3D 500d + W2V 300d | **16.19** | **55.54** | **14.05** | **48.04** | **8.65** | **29.22** | `IoU > m`; cảnh báo `acnet.yaml` `TEST.RECALL=10` & V2T bug |
| **DIIR / Multi-Event VTRG** | IEEE TIP 2025 (`10.1109/tip.2025.3630883`) | **VPRG (Multi-Event)** | Weakly-Sup, C3D | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | Cùng nhóm tác giả Mengzhao Wang; không có repo/bảng mở |
| **DCIML** | IEEE TMM 2026 (`10.1109/tmm.2026.3660172`) | VSRG (1 câu) | Weakly-Sup, C3D | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | Đơn câu VSRG, không phải VPRG |
| **EventFormer / GenSpan / RELAY** | ECIR 2026 / arXiv 2026 | VCMR (1 câu) | Fully-Sup / Training-Free | — | — | `4.32–11.01` *(R@1)* | — | `2.75–4.22` *(R@1)* | — | Khác task (đơn câu, không phải VPRG paragraph) |

---

## 2. Phân rã Lỗi Định lượng trên `tvr_dev` & Kiểm toán LMDB `train_select100_top2000`

### 2.1. Kiểm toán Nghiêm trọng LMDB `train_select100_top2000` (Giải thích 45 câu thiếu & Rò rỉ Train→Dev)
Kiểm toán trực tiếp trên `10.920` câu `tvr_dev.jsonl` (`2.184` video dev tách từ `tvr_train_release.jsonl`):
- **Độ phủ key `desc_id`:** `10.875 / 10.920` (`99.59%`), **thiếu `45` câu** (`28 v`, `14 t`, `3 vt`).
- **Nguồn gốc 45 câu thiếu:** Trong `tvr_feature_release/data/`, tệp `tvr_train_select100_release.jsonl` chỉ có `86.784 / 87.175` dòng (`-391` dòng so với `tvr_train_release.jsonl`). Mã nguồn `DeMUL/data_loader/dataset.py#L234-L235` ép `assert 0 <= location < 100` — nghĩa là upstream CONQUER/DeMUL đã **cố tình loại bỏ các câu train mà GT video không lọt Top-100 của mô hình Stage-1**, và `45/391` câu bị loại đó rơi vào `tvr_dev`!
- **Bằng chứng RÒ RỈ TRAIN→DEV tuyệt đối:**
  - `first_stage_trained_model/model.ckpt` là mô hình Stage-1 của CONQUER (`1-layer Transformer 768d + NetVLAD + Conv1d(k=5)`) đã train **`195 epochs` trên toàn bộ `tvr_train_release.jsonl` (gồm cả `tvr_dev`!)**.
  - Kiểm tra hạng GT trên `10.920` câu `tvr_dev` (mẫu số đủ `10.920`):
    - Trên toàn bộ `17.435` video train: `GT found = 10.875/10.875`, **`max_rank = 100`**, `R@1 = 31.90%`, `R@10 = 79.98%`, `R@100 = 99.59%`.
    - Khi lọc về `2.184` video `tvr_dev`: **`max_rank = 21`**, **`R@1 = 61.87%`**, `R@5 = 94.27%`, **`R@10 = 98.53%`**, `R@100 = 99.59%` (`v = 59.52/98.51%`, `t = 64.74/97.22%`, `vt = 70.62/99.30%`)!
- **Kết luận Quản trị Khoa học (BẮT BUỘC):**
  1. `train_select100_top2000` **KHÔNG PHẢI** shortlist HERO chưa nhìn thấy nhãn trên `tvr_dev`! Nó bị rò rỉ nặng (`R@10 = 98.53%` so với HERO thật trên `tvr_val` chỉ `63.07%`) và đã chọn mẫu theo GT (`max_rank = 100`).
  2. **CẤM TUYỆT ĐỐI** dùng `train_select100_top2000` để đánh giá VCMR hay tune hệ số fusion trên `tvr_dev` (nếu tune `alpha_vr` trên tập rò rỉ `R@10 = 98.53%`, trọng số sẽ cực đoan hóa VR và sụp đổ nặng khi chuyển sang `tvr_val_top100_hero` thật!).
  3. **Sử dụng hợp lệ duy nhất:** Chỉ dùng để trích xuất pool hard negative cho **`tvr_train_sub`** sau khi đã loại sạch `100%` video thuộc `tvr_dev` (và tốt hơn nữa là thay hoàn toàn bằng hard negatives tự đào từ `VIDENTRA-VR v3` train trên `tvr_train_sub` để bảo đảm **100% Own-Pipeline Zero-Leakage**!).

### 2.2. Phân rã Lỗi Định lượng Stage-2 v1 & Stage-1 v2 trên `tvr_dev` (`10.920` câu, `2.184` video)

#### A. Phân rã Nhân tính (Multiplicative) & 6 Nhóm Lỗi Loại trừ Lẫn nhau tại `VCMR R@1 IoU=0.7`
*(Trên `vcmr_stage2/tvr_dev_preds_top100.json` K=50, shortlist `vr_stage1` Dual-Softmax)*:
- **VR đầu vào (`vr_stage1` Dual-Softmax):** `R@1 = 11.51%`, `R@5 = 30.59%`, `R@10 = 42.23%`, `R@30 = 62.45%`, `R@50 = 72.03%`, `R@100 = 84.10%`.
- **Stage-2 v1 sau rerank (`K=50`):**
  - Video Rank cảm ứng từ Top-K moment của Stage-2: **`R@1 = 15.70%`** (`+4.19 pp` so với Stage-1), `R@5 = 23.56%`, `R@10 = 28.49%`, **`R@100 = 50.75%`** (**mất `-21.28 pp`** so với Stage-1 `R@50 = 72.03%`!).
  - Số video duy nhất trung bình mỗi truy vấn: **`Top-10 = 2.93` video**, **`Top-100 = 11.91` video**!
  - **Conditional Localization khi xếp đúng Top-1 Video (`n = 1.714`):** `IoU >= 0.5 = 51.69%`, **`IoU >= 0.7 = 31.16%`**!
  - Độ lệch biên (first GT-video moment, `n = 5.542`): `med Δst = +0.00s` (mean `-1.23s`), `med Δed = +0.01s` (mean `-0.11s`), `med(pred/gt) = 1.07×` → Round-Edge + Continuous Offset đã triệt tiêu gần như hoàn toàn lỗi phình `+1.5s` của DeMUL!

| Nhóm lỗi loại trừ lẫn nhau tại `VCMR R@1 IoU=0.7` | Số câu | Tỷ lệ (`%`) | Chẩn đoán nút thắt & Đòn bẩy sửa |
| :--- | :---: | :---: | :--- |
| **`A`: HIT@1 (`IoU >= 0.7`)** | 534 | **4.89%** | Thành công (`15.70% × 31.16% = 4.89%`) |
| **`B1`: Đúng Top-1 Video, cận biên `0.5 <= IoU < 0.7`** | 352 | **3.22%** | Thiếu độ sắc biên (đặc biệt moment `< 3s`) |
| **`B2`: Đúng Top-1 Video, sai vị trí `IoU < 0.5`** | 828 | **7.58%** | Grounding sai trong video (nâng bởi Stage-2 v2/v3) |
| **`C1`: Sai Top-1 Video, NHƯNG đã có span `IoU >= 0.7` trên GT video trong Top-100!** | **2.386** | **21.85%** | **NÚT THẮT #2 (Xếp hạng liên-video):** Grounder đã tìm đúng, chỉ bị VR yếu / z-score đẩy xuống dưới rank 1! |
| **`C2`: GT video nằm trong VR Top-50 nhưng KHÔNG có span `IoU >= 0.7` trong Top-100** | **3.766** | **34.49%** | **NÚT THẮT #2B (Starvation):** `21.28 pp` GT video bị `top-600` pre-NMS & `vr_z` đẩy khỏi Top-100 trước khi NMS! |
| **`D`: GT video ngoài Stage-1 VR Top-50** | **3.054** | **27.97%** | **NÚT THẮT #1 (Stage-1 VR yếu):** Bị mất ngay từ vòng loại Stage-1! |

#### B. Phân tầng theo Loại Truy vấn (`v` / `t` / `vt`) & Thời lượng Moment
| Phân nhóm (`tvr_dev`) | Số câu (`n`) | Top-1 Video Acc | Cond `IoU>=0.5` | Cond `IoU>=0.7` | VCMR `R@1@0.5` | VCMR `R@1@0.7` | VCMR `R@100@0.7` | `C1` (Rank Miss) | `D` (VR50 Miss) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v` (Visual-only)** | 8.095 (74.1%) | 15.38% | 50.84% | 30.28% | 7.82% | 4.66% | 34.07% | 20.94% | 28.30% |
| **`t` (Subtitle-only)** | 970 (8.9%) | **12.16%** | 52.54% | **35.59%** | **6.39%** | **4.33%** | **33.51%** | 22.47% | **28.97%** |
| **`vt` (Both)** | 1.855 (17.0%) | 18.92% | 54.42% | 32.76% | 10.30% | 6.20% | 43.23% | 25.50% | 25.98% |
| **`< 3s`** | 2.589 (23.7%) | 12.67% | **35.67%** | **16.46%** | 4.52% | **2.09%** | **18.81%** | — | — |
| **`3–6s`** | 3.838 (35.1%) | 15.95% | 53.76% | 31.37% | 8.57% | 5.00% | 38.67% | — | — |
| **`6–15s`** | 2.908 (26.6%) | 17.74% | 56.59% | 35.08% | 10.04% | 6.22% | 41.88% | — | — |
| **`15–36s`** | 1.172 (10.7%) | 16.38% | 53.65% | 41.15% | 8.79% | 6.74% | 44.97% | — | — |
| **`> 36s`** | 413 (3.8%) | 15.98% | 68.18% | 42.42% | 10.89% | 6.78% | 40.92% | — | — |

### 2.3. Giải mã Khoảng cách `Own VR (12.40%)` vs `XML (18.5%) / ReLoCLNet (22.6%) / EventFormer (28.4%) / HERO (29.0%) / SQuiDNet (31.6%)`

Kiểm toán trực tiếp mã nguồn `train_vr_stage1_v2.py`, `dataset.py` đối chiếu với `TVRetrieval/baselines/crossmodal_moment_localization/model_xml.py` và thực nghiệm chẩn đoán trên `tvr_dev` chỉ ra **5 nguyên nhân gốc**:

1. **Bag-of-Words ColBERT đánh mất tính liên tục thời gian:** `train_vr_stage1_v2.py#L198-L201` tính `mean_w max_t cos(q_w, c_t)` cho phép mỗi từ trong câu khớp một clip rời rạc ở hai đầu video 90s; trong khi `XML` (`model_xml.py#L448-L452`), `ReLoCLNet`, `CONQUER Stage-1`, `GMMFormer` tính **Sentence-to-Clip Max-Pooling** $\max_t \cos(q_{\text{sent}}, c_t)$ buộc toàn bộ sự kiện đồng xuất hiện tại cùng một cửa sổ thời gian!
2. **Cô lập tuyệt đối luồng Visual và Subtitle (Mù nhân vật TV):** `RN152+SF` là đặc trưng ImageNet/Kinetics không nhận diện được khuôn mặt nhân vật (*Rachel, Ross, Sheldon, House, Castle*). Trong `vr_stage1_v2`, `vis_stream` và `sub_stream` không hề có cross-attention trao đổi ngữ cảnh; trái lại, `XML` (`cross_encode_context`, `model_xml.py#L344-L355`), `ReLoCLNet`, `HERO`, `CONQUER Stage-1` dùng **intra-video cross-attention (`V↔S`)** để truyền danh tính nhân vật & chủ đề hội thoại từ phụ đề vào clip hình ảnh!
3. **Lỗi Mask phụ đề rỗng + Nhiễu chéo Modality Loss phá hỏng hoàn toàn nhánh `t` (`8.76%` R@1):**
   - `dataset.py#L165-L169` gán `s_mask[i, :ns] = True` ngay cả với `12.7%` clip phụ đề vector `0`.
   - `train_vr_stage1_v2.py#L275` ép `0.25 * l_s` lên **100% câu hỏi** (trong đó `74.1%` là câu `v` thuần hình ảnh không khớp hội thoại!) và `0.25 * l_v` lên cả `8.9%` câu `t` thuần hội thoại! (Thực nghiệm phụ cũng xác nhận raw RoBERTa MLM vectors là anisotropic — zero-shot cosine đạt `0.00%` — nên projection + contrastive sạch trên `t`/`vt` là bắt buộc).
4. **Bỏ phí hoàn toàn giám sát `[st, ed]` (Thiếu FrameCL):** Trong `tvr_train_sub.jsonl`, chúng ta có đủ mốc thời gian `[st, ed]` của `76.255` moment. `vr_stage1_v2` chỉ học video-level InfoNCE (1 vector gộp cho cả video 90s để tìm moment 4.5s — lỗi *semantic dilution* kinh điển trong PRVR!), không hề có **FrameCL / Moment-Level Contrastive Loss** kéo `q` về các clip trong `[st, ed]` và đẩy khỏi clip nền ngoài `[st, ed]` trong cùng video!
5. **Bỏ qua tín hiệu BM25 từ vựng trên phụ đề gốc chính thức `tvqa_preprocessed_subtitles.jsonl`:**
   - **Kết quả chẩn đoán thực nghiệm ngay trên `tvr_dev` (`10.920` câu, CPU 16s, 0 training, 0 model ngoài, 100% phụ đề chính thức từ `TVRetrieval/data/`):**

| Phương pháp Stage-1 VR trên `tvr_dev` (`2.184` video, 0 HERO) | VR R@1 | VR R@5 | VR R@10 | VR R@30 | VR R@50 | VR R@100 | `v` R@1/10 | `t` R@1/10 | `vt` R@1/10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vr_stage1_v1` (Dual-Softmax) | 11.51 | 30.59 | 42.23 | 62.45 | 72.03 | 84.10 | — | — | — |
| `vr_stage1_v2` (Dual-Softmax) | 12.05 | 31.17 | 42.88 | 62.66 | 72.34 | 84.77 | 12.2 / 42.8 | **8.8 / 37.7** | 13.3 / 45.8 |
| `vr_v2_fused` (v1+v2 Dual-Softmax) | 13.74 | 33.92 | 45.77 | 66.13 | 75.05 | 85.92 | — | — | — |
| **Pure Lexical BM25 (Official TVR Subtitles, 0 train)** | **13.11** | 28.19 | 35.53 | — | 55.01 | 66.54 | 10.6 / 31.0 | **20.0 / 48.5** | **20.6 / 48.6** |
| **RRF (`vr_v2_fused` + `0.8 × BM25`, 0 retrain)** | **18.99** | **43.04** | **54.94** | 71.70 | 79.32 | 87.44 | **17.5 / 52.9** | **20.2 / 57.8** | **24.9 / 62.5** |
| **RRF (`vr_v2_fused` + `0.5 × BM25`, 0 retrain)** | 18.72 | 41.59 | 53.30 | **72.03** | **80.15** | **88.17** | 17.8 / 52.1 | 17.9 / 52.7 | 23.2 / 58.7 |

> **Phân tích tính khả thi vượt DeMUL bằng `Own Exhaustive VR` (KHÔNG CẦN HERO):**
> - DeMUL đạt `VCMR R@1@0.7 = 11.93%` nhờ `SVMR R@1@0.7 = 26.85%` và `HERO VR R@1 = 29.01% / R@10 = 63.07%` (cắt cứng `K=10` nên `VR R@100 = 63.07%`, khiến `VCMR R@100@0.7 = 39.79%`).
> - Nếu `Stage-1 VR v3 + BM25` đạt **`Own VR R@1 = 26–31%`, `R@10 = 62–69%`, `R@50 = 84–88%`**, kết hợp với `Stage-2 v2/v3` (`SVMR R@1@0.7 >= 28–31%`, `K_cand = 30–50`, zero-starvation NMS), ta có thể **vượt cả 8 cột của DeMUL hoàn toàn bằng `Own Exhaustive VR`** — VÀ đồng thời chạy thêm nhánh đối chứng **Matched HERO Top-100 + Own-VR v3 Calibrated Fusion** (báo tách biệt 2 hàng) để vượt xa hơn nữa ở nhóm dùng cùng tài nguyên HERO với DeMUL/CONQUER/PREM†!

---

## 3. Top 3 Giả thuyết Vòng 2 Bác bỏ Được cho Track 2 (TVR VCMR) & Đặc tả TDD cho Hydrogen Workers

> **Thứ tự thực thi tối ưu sau khi `@tvr-trainer` hoàn tất Stage-2 v2 epoch 8:**
> Chạy **R2-H2 trước** (inference-only `< 5 phút`, áp dụng ngay trên `Stage-2 v2` + `RRF(vr_v2_fused + BM25)` để lấy mốc nhảy ngay lập tức!) → song song triển khai & train **R2-H1 (`Stage-1 VR v3 + Speaker/Dialogue BM25`)** (`~25 phút`, `< 2.2 GiB`) → đánh giá lại `Stage-2 v2` trên shortlist `VR v3 + BM25` → nếu chưa vượt mạnh cổng dev (`0.7-r1 >= 12.5%`, `0.5-r1 >= 22.0%`, `0.7-r100 >= 43.0%` trên `Own VR`), triển khai **R2-H3 (`Stage-2 v3` với `n_neg=10`, fix `use_sub_loss`, sigmoid MoE, dual 2-layer BiGRU, neighborhood offset)** (`~45 phút`, `< 3.4 GiB`).

### Giả thuyết R2-H1 — `VIDENTRA-VR-TVR v3` (Cross-Modal `V↔S` + Multi-Scale Moment MaxSim + FrameCL + Official Subtitle BM25)

1. **Cơ sở khoa học & Toán học:**
   - **Sửa lỗi mask:** `s_mask = (s_feat.abs().sum(dim=-1) > 1e-3)` ở cả train và eval.
   - **Kiến trúc `VIDENTRAVRStage1V3` (`d_model = 512`, `nhead = 8`, `~11.5M params`, FP16 peak VRAM `< 2.2 GiB`):**
     - **Step 1 (Unimodal Temporal Encoding):** 1-layer Transformer + Conv1d(`k=5`) độc lập cho `V` (`4352→512`) và `S` (`768→512`, masked theo `s_mask`) → $H_v^{(1)}, H_s^{(1)} \in \mathbb{R}^{B \times T \times 512}$.
     - **Step 2 (Intra-Video Bidirectional Cross-Attention `V↔S`, kế thừa XML/HERO):**
       $$H_v^{(2)} = \text{LN}\big(H_v^{(1)} + \text{MHA}(Q=H_v^{(1)}, K=H_s^{(1)}, V=H_s^{(1)}, \text{mask}=s\_mask)\big) \rightarrow \text{FFN}$$
       $$H_s^{(2)} = \text{LN}\big(H_s^{(1)} + \text{MHA}(Q=H_s^{(1)}, K=H_v^{(1)}, V=H_v^{(1)}, \text{mask}=v\_mask)\big) \rightarrow \text{FFN}$$
       (Fallback sạch: nếu video không có clip subtitle nào, $H_v^{(2)} = \text{SelfAttn}(H_v^{(1)})$).
     - **Step 3 (Multi-Scale Contiguous Clip Bank, kế thừa PRVR/GMMFormer):** Xây dựng ngân hàng clip đa tỷ lệ trên $H_v^{(2)}$ và $H_s^{(2)}$ bằng `AvgPool1d` không tham số với kernel $k \in \{1, 3, 5, 9\}$ (tương ứng `1.5s, 4.5s, 7.5s, 13.5s` — bao trọn phân vị p10–p85 độ dài moment TVR!) → $C_v \in \mathbb{R}^{B \times T_{\text{ms}} \times 512}$, $C_s \in \mathbb{R}^{B \times T_{\text{ms}} \times 512}$ (hoặc projection chuẩn hóa L2).
     - **Step 4 (Modular Query Encoder + Auxiliary 3-Class Modality Router):**
       - 2-layer Transformer trên `Q` (`768→512`) → 2 vector query tách biệt bằng modular attention (`q_v, q_s ∈ R^{B×512}`, chuẩn hóa L2) + nhánh dự đoán phân phối loại câu hỏi $\hat{p}_{\text{type}}(q) = \text{softmax}(\text{MLP}(q_{\text{pool}})) \in \Delta^2$ (`[p_v, p_t, p_vt]`) và **independent sigmoid weights** `[w_v, w_s] = σ(MLP(q_pool))` (không dùng softmax để không làm loãng câu `vt`!).
     - **Step 5 (Contiguous Moment MaxSim + LogSumExp Clip Score):**
       $$s_m(q, v) = \frac{1}{2}\max_{c \in C_m(v)} \cos(q_m, c) + \frac{1}{2}\,\tau_{\text{pool}} \log \sum_{c \in C_m(v)} \exp\!\big(\cos(q_m, c) / \tau_{\text{pool}}\big), \qquad m \in \{v, s\}$$
       $$S_{\text{neural}}(q, v) = \frac{w_v(q)\,s_v(q, v) + w_s(q)\,s_s(q, v)\cdot \mathbb{I}[\text{has\_sub}(v)]}{w_v(q) + w_s(q)\cdot \mathbb{I}[\text{has\_sub}(v)] + \epsilon}$$
   - **Hàm mất mát (4 thành phần, khắc phục hoàn toàn nhiễu chéo & thiếu `[st, ed]`):**
     1. **Video-Level Symmetric InfoNCE (`L_vid`):** trên $S_{\text{neural}}$ (batch `B = 128` unique videos, 50% same-show hard batches) + Hard-Negative Margin Ranking (`margin = 0.15`, top-5 hardest in-batch negatives).
     2. **Type-Masked Unimodal InfoNCE (`L_uni`):** tính `InfoNCE(s_v)` **chỉ trên tập con batch có `type ∈ {v, vt}`**, và tính `InfoNCE(s_s)` **chỉ trên tập con batch có `type ∈ {t, vt}` & `has_sub`** (tuyệt đối không phạt `sub_stream` trên câu `v`-only!).
     3. **Moment-Level FrameCL (`L_frame`, dùng nhãn `[st, ed]` trên `tvr_train_sub`):** Với mỗi cặp dương $(q_i, v_i)$, định nghĩa clip dương $c^+ = \text{mean}_{t \in [i_s, i_e]} H^{(2)}_{i,t}$ và tập clip âm gồm **toàn bộ clip nền ngoài `[i_s, i_e]` trong chính video $v_i$** + **top-16 clip max-sim từ các video âm cùng batch**:
        $$\mathcal{L}_{\text{frame}} = -\log \frac{\exp(\cos(q, c^+)/\tau_f)}{\exp(\cos(q, c^+)/\tau_f) + \sum_{c^- \in \mathcal{N}_{\text{intra}} \cup \mathcal{N}_{\text{inter}}} \exp(\cos(q, c^-)/\tau_f)}$$
     4. **Auxiliary Query-Type Router Loss (`L_type`):** `0.15 * CE(type_logits, y_type)` (chỉ dùng `type` lúc train; **inference hoàn toàn blind với `type`**!).
     - Tổng: $\mathcal{L}_{\text{VR-v3}} = \mathcal{L}_{\text{vid}} + 0.3\,\mathcal{L}_{\text{uni}} + 0.4\,\mathcal{L}_{\text{frame}} + 0.15\,\mathcal{L}_{\text{type}}$.
   - **Hậu xử lý & Hybrid Fusion (Official TVR Subtitles BM25 — 100% Matched Protocol, 0 Model Ngoài):**
     - Xây chỉ mục BM25 hai trường trên `data/datasets/tvr/annotations/tvqa_preprocessed_subtitles.jsonl`: (a) **Dialogue BM25** (toàn văn lời thoại + bigram) và (b) **Speaker/Entity BM25** (tên nhân vật trước dấu `:` như `Rachel:`, `Sheldon:`, `House:`) — cả hai tính trên tập gallery hiện tại (Dev `2.184v` hoặc Val `2.179v`), 0 training, 0 tham số bên ngoài.
     - Chuẩn hóa cột bằng **Train-QB Norm** (hoặc Dual-Softmax `τ=0.05`) cho `S_neural` + **Query-Adaptive Calibrated Fusion** với BM25 dựa trên $\hat{p}_{\text{type}}(q)$ dự đoán từ mạng (tăng trọng số BM25 tự động khi $\hat{p}_t + \hat{p}_{vt}$ cao!):
       $$S_{\text{own-VR}}(q, v) = \tilde{S}_{\text{neural}}(q, v) + \big(\lambda_0 + \lambda_t\,\hat{p}_t(q) + \lambda_{vt}\,\hat{p}_{vt}(q)\big)\,\tilde{S}_{\text{BM25}}(q, v)$$
       (tinh chỉnh $(\lambda_0, \lambda_t, \lambda_{vt})$ bằng grid nhỏ **chỉ trên `tvr_dev`**).
2. **Chi phí & Ngân sách Phần cứng (RTX 3060 6GB):**
   - `d_model = 512`, `B = 128`, FP16 AMP: peak VRAM **`~2.0–2.4 GiB`** (`< 4.0 GiB`), `~110–130s/epoch × 15 epochs ≈ 28 phút`. BM25 index + scoring CPU: `< 15 giây`.
3. **Dự đoán Định lượng & Tiêu chí Bác bỏ (`tvr_dev`, `10.920`q / `2.184`v):**
   - **Kỳ vọng:**
     - `Own Neural VR v3` (chưa BM25): **`VR R@1 >= 21.0%`**, `R@10 >= 55.0%`, `R@50 >= 80.0%`, `R@100 >= 89.0%` (`+8.6 pp R@1` so với `vr_stage1_v2 = 12.40%`).
     - `Own Hybrid VR v3 + Official BM25` (0 HERO): **`VR R@1 >= 26.0%`**, **`R@10 >= 63.0%`**, **`R@50 >= 85.0%`**, **`R@100 >= 92.0%`** (ngang hoặc vượt HERO `29.01% / 63.07%` hoàn toàn không cần pretraining ngoài!).
   - **Bác bỏ nếu:** `Own Neural VR v3` (chưa BM25) đạt `VR R@1 < 17.5%` (hoặc `t`-query `VR R@1 < 18.0%`), HOẶC `Hybrid VR v3 + BM25` không đạt `VR R@10 >= 58.0%`.
4. **Đặc tả TDD cho Hydrogen Workers (`tests/external_benchmarks/test_tvr_vr_v3.py`):**
   - `test_sub_mask_excludes_zero_vectors`: vector phụ đề toàn `0` bắt buộc có `s_mask == False`; video không có subtitle nào không sinh `NaN` sau cross-attention `V↔S`.
   - `test_type_masked_unimodal_loss_ignores_v_in_sub`: đổi giá trị `s_feat` trên mẫu `type == "v"` không làm đổi `l_s` (gradient `l_s` theo `s_feat` của mẫu `v` bằng đúng `0`).
   - `test_framecl_positive_clip_mask_bounds`: `i_s <= i_e < L_v`, hoạt động đúng với clip ngắn `1` clip và video không có clip ngoài `[i_s, i_e]` (fallback dùng inter-video negatives, không `NaN`).
   - `test_bm25_speaker_dialogue_deterministic_and_zero_leakage`: index xây duy nhất trên danh sách gallery video IDs đầu vào; hoán vị thứ tự video không đổi điểm/hạng.
   - `test_vr_v3_vram_and_atomic_checkpoint`: forward+backward `B=128, T=100` trên GPU/CPU không OOM, checkpoint lưu đủ `model_state_dict, optimizer, scheduler, scaler, rng_states, args, epoch, best_metric` bằng `tmp + os.replace`.

---

### Giả thuyết R2-H2 — Zero-Starvation Probabilistic Cross-Video Ranking & Per-Video NMS (Inference-Only — Chạy Ngay trên Stage-2 v2!)

1. **Cơ sở khoa học & Toán học:**
   - Giải quyết trực tiếp **`-21.28 pp` video recall leak** (`72.03% → 50.75%`) và **`C1_IN_VR50_HAS_07_IN_TOP100 = 21.85%`** mà **không cần train lại Stage-2**!
   - **Sửa lỗi 1 (Calibrated Log-Probabilities thay cho Z-Score méo):**
     Trên $K_{\text{cand}} \in \{10, 20, 30, 50\}$ video ứng viên của truy vấn $q$, thay `vr_z` và `vm_z` không bị chặn bằng phân phối log-xác suất chuẩn hóa có nhiệt độ (tổng quát hóa công thức DeMUL `inference.py#L308-L324`):
     $$\log p_{\text{VR}}(v \mid q) = \log \text{softmax}\!\Big(\frac{s_{\text{VR}}(q, v)}{\tau_{\text{vr}}}\Big), \qquad \log p_{\text{VM}}(v \mid q) = \log \text{softmax}\!\Big(\frac{v_{\text{match}}(q, v)}{\tau_{\text{vm}}}\Big)$$
     $$\text{Score}(q, v, s, e) = \log p_{\text{SN}}(v, s, e \mid q) + \alpha_{\text{vr}} \log p_{\text{VR}}(v \mid q) + \gamma_{\text{vm}} \log p_{\text{VM}}(v \mid q) + \beta_{\text{iou}} \log(\hat{q}_{v,s,e} + 10^{-4})$$
     *(Cho phép thêm tham số hiệu chuẩn thứ hạng `λ_rrf * log(1 / (k_0 + rank_VR(v)))` để so sánh ablation trực tiếp với `log_softmax` trên `tvr_dev`!)*
   - **Sửa lỗi 2 (Per-Video Top-`M` → Per-Video NMS `IoU > 0.7` → Global Merge Top-100):**
     - Trong code cũ (`train_vcmr_stage2_v2.py#L438-L462`), cắt `top-600` toàn cục **trước NMS** làm top-10 video chiếm sạch 600 ứng viên và bóp nghẹt hoàn toàn video hạng `11..50`!
     - **Giao thức mới (100% tương đương toán học với `max_before_nms = ∞` + per-video NMS `> 0.7`, giữ nguyên `allow_multiple_moments_per_video = True`, `force_diverse_video = False`):**
       1. Với **từng video ứng viên** $v \in \{1..K_{\text{cand}}\}$, lấy top-$M_v = 40$ span có điểm cao nhất trong video $v$.
       2. Chạy **per-video Temporal NMS (`IoU > 0.7`)** độc lập trong từng video $v$, giữ tối đa $C_v = 15$ moment sau NMS mỗi video.
       3. Gộp toàn bộ $\le K_{\text{cand}} \times 15$ moment đã qua NMS của cả $K_{\text{cand}}$ video, sắp xếp giảm dần toàn cục theo `Score`, cắt đúng **Top-100** và đưa vào `TVRetrieval/standalone_eval/eval.py`!
   - **Cơ chế Fusion Không Rò rỉ cho Nhánh Đối chứng `Matched HERO + Own-VR` (cho `tvr_val` Final):**
     - Vì `train_select100_top2000` đã bị chứng minh rò rỉ trên `tvr_dev`, **tuyệt đối không tune hệ số HERO trên `tvr_dev`**.
     - Để có nhánh đối chứng **Matched HERO Top-100 + Own-VR v3** hợp lệ khoa học trên `tvr_val`, dùng **Rank-Calibrated Parameter-Free RRF / Equal-LogProb Fusion** được kiểm định trước trên `tvr_dev` giữa 2 nguồn VR độc lập không rò rỉ (`Own VR v3 Neural` + `BM25` hoặc `CONQUER-Stage1 retrained strictly on tvr_train_sub`):
       $$s_{\text{fused}}(q, v) = w_h \cdot \frac{1}{k_r + \text{rank}_{\text{HERO}}(q, v)} + (1 - w_h) \cdot \frac{1}{k_r + \text{rank}_{\text{OwnVR}}(q, v)}, \quad w_h \in \{0.5, 0.6\}, k_r = 20$$
       (video không có trong HERO top-100 nhưng nằm trong Own-VR top-100 vẫn được giữ với đóng góp từ Own-VR, phá vỡ trần cứng `VR R@100 = 63.07%` của DeMUL mà **không cần bất kỳ nhãn `tvr_val` nào**!).
2. **Chi phí:** `0 MiB` VRAM huấn luyện; chạy CPU trong `< 3 phút` trên `raw_cache` của Stage-2 v2 (đảm bảo lưu `collect_top_per_vid = 25` span mỗi video cho `K_cand = 50`!).
3. **Dự đoán Định lượng & Tiêu chí Bác bỏ (`tvr_dev`, paired cluster bootstrap `10.000×` theo `vid_name`):**
   - **Kỳ vọng:**
     - Tăng số video duy nhất trung bình trong Top-100 từ `11.9` lên `>= 22`, giảm rò rỉ video recall Top-100 từ `-21.28 pp` xuống `< -5.0 pp`.
     - Trên cùng checkpoint `Stage-2 v2` & cùng shortlist VR: tăng **`VCMR R@100@0.7` thêm `>= +2.5 pp`**, **`VCMR R@10@0.7` thêm `>= +1.0 pp`**, và **`VCMR R@1@0.7` thêm `>= +0.4 pp`** (`CI95_low > 0`).
   - **Bác bỏ nếu:** `Δ VCMR R@100@0.7 < +1.0 pp` hoặc `VCMR R@1@0.7` giảm quá `-0.1 pp` so với bản `vr_z` + `top-600` cũ.
4. **Đặc tả TDD cho Hydrogen Workers (`tests/external_benchmarks/test_tvr_ranking_calibration.py`):**
   - `test_per_video_nms_before_global_sort_matches_exact_untruncated_nms`: với `M_v = T*L`, chứng minh kết quả `per-video NMS -> global sort top-100` trùng khớp 100% với `global sort (no truncation) -> per-video NMS -> global sort top-100`, đồng thời chứng minh `top-600` cũ bỏ sót video hạng 15 khi video hạng 1 có nhiều span trùng lặp.
   - `test_log_softmax_vr_score_bounded_and_shift_invariant`: cộng hằng số `c` vào mọi `s_vr` của 1 query không đổi `log_softmax(s_vr / tau)` và không đổi thứ hạng cuối.
   - `test_no_forced_diverse_video_allows_multiple_moments`: một video có 2 moment rời nhau (`IoU = 0`) đều điểm cao phải cùng xuất hiện trong top-2 (đảm bảo `force_diverse_video = False` đúng protocol lock).
   - `test_hero_dev_lmdb_leakage_guard`: hàm loader từ chối (raise `ValueError`) nếu gọi đánh giá/tune dev với đường dẫn `train_select100_top2000`.

---

### Giả thuyết R2-H3 — `VIDENTRA-VCMR-TVR v3` (Stage-2: `n_neg = 10` Shared-Norm + Fix Modality Loss + Sigmoid MoE + Dual 2-Layer BiGRU + Neighborhood Offset)

1. **Cơ sở khoa học & Kiến trúc (Giải quyết đồng thời `C1 = 21.85%`, `B1 = 3.22%`, `B2 = 7.58%` và `< 3s Cond0.7 = 16.46%`):**
   - **Nâng cấp 1 — `n_neg = 10` Hard Negatives trong Shared-Norm (`M = 11` khớp DeMUL):**
     - Dùng `batch_size = 10` (`T <= 72`) / `6` (`T > 72`), `grad_accum = 4` (effective BS `= 40`), `n_neg = 10` → `n_bm = 110` chuỗi (tương đương `bs=20 × M=5 = 100` của Stage-2 v2!).
     - Đào hard negatives **sạch 100% từ `VIDENTRA-VR v3 + BM25` trên `tvr_train_sub`** (6 hard từ hạng 1–25 + 4 semi-hard từ hạng 26–100; 0 video `tvr_dev`). Tăng cường độ triệt false-positive liên-video gấp `2.5×` trong cả `L_bnd`, `L_span_sn`, `L_iou`, `L_vid`!
   - **Nâng cấp 2 — Sửa lỗi Modality Loss (`use_sub_loss` & `use_vis_loss`) + Independent Sigmoid MoE Gate:**
     - Sửa `train_vcmr_stage2.py#L142`: đổi `use_sub_loss = (type in ("t","vt")) or gt_sub_any` thành **`use_sub_loss = (type in ("t","vt")) and gt_sub_any`**, và bổ sung **`use_vis_loss = (type in ("v","vt"))`** (chỉ dùng trong training loss mask; inference hoàn toàn blind!).
     - Đổi `q_moe_gate` từ `softmax` (làm loãng câu `vt` còn `0.5/0.5`) sang **`torch.sigmoid`** (cho phép `vt` đạt `(0.9, 0.9)` như `DeMUL/encoder.py#L187`, cộng residual scaling để giữ ổn định biên độ) + thêm **auxiliary 3-class query-type head** trên `q_pool` để truyền tín hiệu phân biệt `v/t/vt` vào `q_encoder`!
   - **Nâng cấp 3 — Separate 2-Layer Start/End BiGRUs + Windowed Local Relative-Position Cross-Modal Block:**
     - Tách `bnd_gru` dùng chung 1 lớp trong `model_vcmr_v2.py#L41` thành **hai `nn.GRU(384, 192, num_layers=2, bidirectional=True)` riêng cho `start` và `end`** (giống `DeMUL/model/head.py#L32-L37`) để tránh xung đột đặc trưng biên đầu/cuối trên moment siêu ngắn `1–2` clip (`< 3s`)!
     - Giữ `d_model = 384`, `nhead = 6`, `max_ctx_len = 100`, `max_pred_l = 36`, `span_h = 128`, `span_chunk = 32`.
   - **Nâng cấp 4 — Neighborhood-Supervised Continuous Offset + Short-Moment GIoU Weighting (`< 4.5s`):**
     - Trong `train_vcmr_stage2_v2.py#L156-L175`, `delta_st` và `delta_ed` chỉ được supervise tại đúng 1 chỉ số `(i_s, i_e)`. Tại inference, dự đoán lệch 1 clip nhận offset ngẫu nhiên!
     - **Sửa:** Supervise `delta_st[s]` trên cả 3 vị trí $s \in [\max(0, i_s-1), \min(L-1, i_s+1)]$ với đích $\text{clip}(t_s^* - 1.5s, -0.75, +0.75)$ và `delta_ed[e]` trên $e \in [\max(0, i_e-1), \min(L-1, i_e+1)]$ với đích $\text{clip}(t_e^* - 1.5(e+1), -0.75, +0.75)$. Áp trọng số `w_dur = 1.5` cho moment `< 4.5s` (và `1.0` cho phần còn lại) trong $\mathcal{L}_{\text{GIoU}}$, đồng thời giảm `sigma` của soft Gaussian từ `0.5` xuống **`0.35`** (với `< 3s` dùng sharp target `sigma = 0.25`) để không làm nhòe ranh giới moment 1–2 clip!
   - **Tùy chọn Chốt Thắng (Matched-Feature 2-Seed Ensemble):** Nếu 1 seed `Stage-2 v3` trên `tvr_dev` đạt sát mốc (`0.7-r1 ≈ 11.8–12.3%`), huấn luyện thêm **seed thứ 2** (`seed = 20261215`) cùng kiến trúc, cùng `100% Matched Features` và hợp nhất energy trung bình (`0.5 * E_1 + 0.5 * E_2`, chạy tuần tự 1 model/pha `< 2.0 GiB` VRAM) — đúng kỹ thuật đã chứng minh `+1.5–1.8 pp` ở DiTraR mà vẫn giữ 100% Matched Features!
2. **Chi phí & Ngân sách Phần cứng (RTX 3060 6GB):**
   - Số tham số `~22.5M params` (vẫn nhẹ, checkpoint ~90 MB / full ckpt ~270 MB).
   - Peak VRAM training (`bs=10, M=11, span_chunk=32, FP16 AMP`): dự kiến **`3.1–3.5 GiB`** (`< 4.0 GiB` bắt buộc; kiểm thử smoke 10 steps + `nvidia-smi` trước khi chạy full!).
   - Thời gian: `~6–8 phút/epoch × 10 epochs ≈ 65–80 phút`.
3. **Dự đoán Định lượng & Tiêu chí Bác bỏ (`tvr_dev`, `10.920`q / `2.184`v, paired cluster bootstrap `10.000×`):**
   - **Kỳ vọng:**
     - `SVMR @0.7-r1 >= 29.5%` (vượt DeMUL `26.85%` gần `+3 pp`), nhóm `< 3s Cond0.7` tăng từ `16.46% → >= 22.0%`.
     - Với **Own Hybrid VR v3 + BM25 (0 HERO)** + **R2-H2 ranking**: **`VCMR @0.5-r1 >= 21.8%`**, **`VCMR @0.7-r1 >= 12.4%`**, **`VCMR @0.7-r100 >= 44.0%`** (vượt toàn bộ 8 cột DeMUL ngay trên `tvr_dev` mà chưa cần HERO!).
   - **Bác bỏ nếu:** `Stage-2 v3` không vượt `Stage-2 v2` (cùng shortlist VR và cùng R2-H2 ranking) ít nhất **`+0.6 pp` ở `VCMR @0.7-r1`** (`CI95_low > 0`) hoặc peak VRAM vượt `4.0 GiB`.
4. **Đặc tả TDD cho Hydrogen Workers (`tests/external_benchmarks/test_tvr_vcmr_v3.py`):**
   - `test_modality_loss_masking_strict_and`: xác minh `type="v"` có `gt_sub_any=True` cho `use_sub_loss == False`; `type="t"` cho `use_vis_loss == False`; `type="vt"` với subtitle có mặt cho cả hai `True`.
   - `test_sigmoid_moe_gate_non_exclusive`: xác minh `gate ∈ (0, 1)^2` không bị ràng buộc tổng bằng `1` (có thể đồng thời `> 0.6` cho cả `v` và `s`).
   - `test_neighborhood_offset_gradients_reach_adjacent_clips`: kiểm tra gradient của `l_off` khác `0` tại `i_s - 1`, `i_s`, `i_s + 1` và `i_e - 1`, `i_e`, `i_e + 1` (không chỉ đúng 1 điểm `(i_s, i_e)`).
   - `test_vcmr_v3_resume_strict_and_atomic`: lưu checkpoint đầy đủ (model, optimizer, scheduler, scaler, RNG Python/NumPy/Torch, epoch, global_step, args), giả lập truyền sai path phải raise lỗi rõ (không âm thầm train từ đầu!), và resume từ epoch 1 cho cùng bước kế tiếp.
   - `test_vcmr_v3_peak_vram_under_4gib_worst_case`: forward+backward worst-case (`bs=6, M=11, T=100` và `bs=10, M=11, T=72`) trên CUDA giữ `max_memory_reserved < 4096 MiB`.

---

## 4. Chiến lược Track 1 (VPRG) & Phân tích Quản trị Xung đột Niêm phong `val_2` vs `test`/`fresh_test`

### 4.1. Định hướng Tối ưu `VPRG Dev (N = 4.885)` & Lựa chọn `1-BB` vs `2-BB`
- **Thực trạng đã kiểm chứng trên `VPRG Dev (N = 4.885, strict_1p_t2v)`** (giao thức **chặt hơn** code `TEST.RECALL=10` của DMR-JRG):
  - Mốc DMR-JRG (`val_2`, Weakly-Sup C3D): `R@10/100 @0.3 = 16.19/55.54`, **`@0.5 = 14.05/48.04`**, `@0.7 = 8.65/29.22`.
  - **VIDENTRA `vpg_v4_rl` (1-BB `PE-Core-L`, H1 primary):** `R@10@0.5 = 57.91%`, `R@100@0.5 = 62.77%`, `R@10@0.7 = 36.13%`.
  - **VIDENTRA `vpg_v5_pel_1bb_ft` (1-BB `PE-Core-L`, H1 primary):** `R@10@0.5 = 57.06%`, `R@100@0.5 = 62.17%`, `R@10@0.7 = 37.41%`.
  - **VIDENTRA `vpg_v5` (2-BB `PE-Core-L + SigLIP2`, H1 primary):** `R@10@0.5 = 59.61%`, `R@10@0.7 = 38.93%` (`+1.70 pp @0.5` và `+2.80 pp @0.7` so với 1-BB `v4`; 3-BB chỉ thêm `+0.55 pp` không đáng chi phí `PE-Core-bigG`).
- **Giả thuyết Vòng 2 nhẹ cho Track 1 Dev (Chỉ chạy trên Dev — ~2 phút, 0 retrain):**
  - Ngay sau khi `@vprg-audit-dev` hoàn tất tách sạch `h1_primary` vs `h1_extra_rerank`, lưu top-100 spans trước evaluator và sửa single-backbone loader, chạy kiểm thử **H3-T1 (Anti-Over-Expansion Boundary Tightening)** trên `VPRG Dev`: thay expectation toàn cục trên đuôi `p_start/p_end` (đang gây phình biên `+4.84s` đến `+6.18s`, khiến `GT < 10s` chỉ đạt `Cond0.5 = 36.8%`) bằng cửa sổ cục bộ quanh đỉnh `argmax ± W` (`W ∈ {2, 3}` bins, `T ∈ {0.5, 0.7}`) hoặc nội suy parabol 3 điểm. Kỳ vọng tăng thêm `+1.0 pp @0.5` và `+1.5 pp @0.7` (`CI95_low > 0` qua `10.000×` paired bootstrap theo `video_id`).
- **Quyết định `1-BB` vs `2-BB`:**
  - **Khóa `1-BB PE-Core-L-14-336` (`~2.04 giờ` local, peak VRAM `1.52 GiB`) làm cấu hình chính ưu tiên:** `1-BB` trên Dev đã vượt DMR-JRG **`+14 đến +44 pp` trên cả 6 cột** (ngay dưới `strict_1p_t2v`!). Không cần trích xuất thêm `SigLIP2` (`+2.65 giờ`) trừ khi còn dư thời gian & quota sau khi Track 2 TVR đã hoàn tất.
  - Bắt buộc báo cáo **2 hàng tách biệt** để bảo đảm công bằng học thuật: (i) **`VIDENTRA Zero-Shot (1-BB PE-Core-L + Soft-DP)`** (Training-Free, không dùng GT timestamps) và (ii) **`VIDENTRA vpg_v5_pel_1bb_ft / vpg_v4_rl (1-BB PE-Core-L + H1)`** (Fully-Sup Open Features — ghi rõ khác biệt supervision & feature tier với DMR-JRG Weakly-Sup C3D).

### 4.2. Phân tích Quản trị Xung đột Niêm phong: ActivityNet `val_2` vs `test` / `fresh_test`

**Bản chất xung đột đã xác minh bằng hash & canonical YouTube ID:**
- ActivityNet `val_2.json` (`4.885` video, `17.031` câu) là tập con `100%` theo video ID của `val_1.json` (`4.917` video).
- Tập huấn luyện của VIDENTRA (`train_clean` `2.400` + `train_clean_ext` `6.807` + `tune` `400`) có **`0 / 4.885` trùng lặp** với `val_2` → **Zero Train→Eval Leakage tuyệt đối** cho benchmark VPRG ngoài!
- **Tuy nhiên:** `test_manifest.json` (nội bộ, `200` video ANet từ `val_1`) chồng **`199` video** với `val_2`, và `fresh_test_manifest.json` (nội bộ, `200` video ANet từ `val_1`) chồng **`199` video** với `val_2` (tổng **`398 / 4.885 = 8.15%`** video của `val_2`, khác annotator/paragraph nhưng cùng video gốc).

**Đối chiếu Quy định (`AGENTS.md` §4 vs `swarm_resume_20261215.md` §2 & §6):**
1. `AGENTS.md` §4 quy định `test` và `fresh_test` là phân vùng niêm phong, **chỉ chạy benchmark cuối 1 lần**, không train/validate/tune/phân tích lỗi trên đó.
2. `swarm_resume_20261215.md` §2 yêu cầu: *"Không mở valid_confirm, test, fresh_test. Lock ghi ActivityNet val_2 chồng 199 video với từng tập test và fresh_test. Xử lý xung đột niêm phong theo AGENTS.md trước khi chạy final, không lách bằng đổi tên split hay tự loại bớt video. Nếu chưa có quyền hợp lệ thì chỉ phát triển trên dev và tiếp tục track khác."*
3. `swarm_resume_20261215.md` §6 lại đặt điều kiện thắng bắt buộc: *"VPRG đúng ActivityNet val_2, 4.885 đoạn, 17.031 câu, một cấu hình vượt cả 6 cột R@10/100 ở IoU 0,3/0,5/0,7 của DMR-JRG theo lock."*

**Phán quyết Quản trị của `research-lead` (Áp dụng Bắt buộc cho `@coordinator`):**
- **Cấm tuyệt đối mọi biện pháp lách:** Không tự cắt bỏ `398` video (phá vỡ mẫu số `4.885 / 17.031` của DMR-JRG), không đổi tên split, không mở `test_manifest.json`, `fresh_test_manifest.json`, `valid_confirm_manifest.json` hay thư mục `work/activitynet_videocomp_20261124/features/test/`.
- **Phân định Quyền Hạn Rõ Ràng (2 Giai đoạn):**
  1. **Được phép thực hiện NGAY (0 vi phạm niêm phong):**
     - Hoàn tất kiểm toán, H3-T1 và khóa cấu hình Track 1 hoàn toàn trên **`VPRG Dev (N = 4.885)`** (`0` overlap `val_2`/`test`/`fresh_test`).
     - Dồn toàn lực GPU cho **Track 2 (TVR VCMR)** trước (vì Track 2 là nút thắt khó hơn nhiều và có **0 xung đột** với mọi tập niêm phong nội bộ!).
     - Trích xuất feature `PE-Core-L` (frozen vision encoder, **không đọc nhãn/câu/timestamp**) từ `data/datasets/activitynet/media/` sang thư mục cách ly hoàn toàn `work/external_benchmarks/vprg_val2/features_pel/` (chỉ đọc danh sách `video_id` từ `val_2.json`, tách biệt `100%` khỏi `features/test/`).
  2. **Cổng Niêm phong trước Lượt Chấm Final `val_2` Duy nhất (`STRICT_SINGLE_SHOT_GATE`):**
     - Một lượt chấm tổng hợp duy nhất trên `val_2` (sau khi đóng băng `100%` mô hình/cấu hình từ Dev) **vẫn tương thích tinh thần "single final pass" của `AGENTS.md` §4** — **NHƯNG** vì nó tiêu thụ lượt chấm duy nhất trên `398` video trùng với `test` (`199`) & `fresh_test` (`199`), và `swarm_resume_20261215.md` §2 yêu cầu *"Nếu chưa có quyền hợp lệ thì chỉ phát triển trên dev và tiếp tục track khác"*:
     - **Khuyến nghị hành động cho `@coordinator`:**
       - Nếu cần tuân thủ nguyên tắc thận trọng cao nhất: **giữ `val_2` ở trạng thái `READY_AWAITING_OWNER_SEALING_SIGNOFF`** sau khi đã hoàn tất `VPRG Dev` + trích xuất `features_pel` + thắng **Track 2 TVR**, rồi **báo rõ cho chủ dự án xác nhận 1 dòng** cho phép tiêu thụ lượt chấm cuối duy nhất trên `4.885` video `val_2` (và **không** kích hoạt `shutdown.exe` khi Track 1 final chưa chạy!).
       - Chỉ khi chủ dự án đã xác nhận (hoặc `@coordinator` xác minh văn bản yêu cầu chạy final `val_2` đủ `4.885` video ở `swarm_resume_20261215.md` §6 là ủy quyền hợp lệ duy nhất), thực thi **đúng 1 lần** kèm 5 biện pháp bảo vệ cứng:
         1. Khóa trước `work/external_benchmarks/vprg_val2/final_val2_lock.json` (SHA-256 checkpoint, config, seed, evaluator, `strict_1p_t2v`).
         2. Tuyệt đối không mở `valid_confirm_manifest.json`, `test_manifest.json`, `fresh_test_manifest.json`, `features/test/`.
         3. Chỉ xuất 6 cột tổng hợp + `VR R@10/100` + sanity checks (`permutation`, `random`); **cấm tuyệt đối** in/soi lỗi từng video hay phân lát trên `398` video chồng lấn.
         4. Ghi tệp công bố minh bạch `work/external_benchmarks/vprg_val2/val2_sealing_disclosure.json` nêu rõ `398` video (`199 test + 199 fresh_test`) đã được đánh giá trong 1 lượt tổng hợp zero-feedback (để mọi benchmark nội bộ ActivityNet trong tương lai ghi nhận đúng trạng thái phơi nhiễm 1 lần không phản hồi).
         5. **Cấm tuyệt đối** chạy lại `val_2` lần thứ 2 dưới bất kỳ lý do chỉnh tham số nào.

---

## 5. Lộ trình Thực thi Đề xuất cho Wave 2 (Phân công Hydrogen Workers)

1. **Ngay lập tức sau khi `@tvr-trainer` xong Stage-2 v2 (epoch 8):**
   - Chạy **R2-H2** (CPU `< 5 phút`): xây chỉ mục BM25 phụ đề gốc TVR (`tvqa_preprocessed_subtitles.jsonl`) + `RRF(vr_v2_fused + BM25)` + probabilistic log-softmax ranking + per-video NMS trước global sort trên `Stage-2 v2` (`tvr_dev`) → lập tức có baseline Vòng 2 sạch trên `tvr_dev`!
2. **GPU Pha 2 (`~28 phút`, `< 2.4 GiB` VRAM):**
   - Hydrogen implement TDD + train **R2-H1 (`VIDENTRA-VR-TVR v3` + Speaker/Dialogue BM25)** trên `tvr_train_sub` → `tvr_dev`. Đánh giá lại `Stage-2 v2` trên shortlist `VR v3 + BM25` mới (`K=10, 30, 50`).
3. **GPU Pha 3 (`~70 phút`, `< 3.5 GiB` VRAM):**
   - Hydrogen implement TDD + train **R2-H3 (`VIDENTRA-VCMR-TVR v3`: `n_neg=10` từ `VR v3 + BM25`, fix `use_sub_loss`/`use_vis_loss`, sigmoid MoE, dual 2-layer BiGRU, neighborhood offset)** trên `tvr_train_sub` → `tvr_dev`, chấm bằng **R2-H2**, so paired cluster bootstrap `10.000×` với Stage-2 v2.
   - Khi vượt chắc cổng dev (`Own VR`: `VCMR @0.5-r1 >= 21.8%`, `@0.7-r1 >= 12.4%`, `@0.7-r100 >= 44.0%`), khóa cấu hình & huấn luyện bản final trên `tvr_train_release.jsonl` (`87.175`q) với cùng siêu tham số/seed (và cân nhắc 2-seed nếu cần), chấm **`tvr_val_release.jsonl` ĐÚNG 1 LẦN** cho cả **(A) Own Exhaustive VR v3 + BM25** và **(B) Matched HERO Top-100 + Own-VR v3 Rank-Calibrated Fusion** kèm paired cluster bootstrap `10.000×` đối đầu trực tiếp với `demul_repro/val_full/preds_top100.json`!
4. **Track 1 VPRG (Song song CPU / GPU sau Track 2):**
   - Kiểm thử **H3-T1** trên `VPRG Dev` sau khi `@vprg-audit-dev` hoàn tất Wave 1; khóa `1-BB PE-Core-L`; áp dụng cổng quản trị niêm phong §4.2 trước bất kỳ đánh giá `val_2` cuối nào.
