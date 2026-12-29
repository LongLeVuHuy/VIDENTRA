# Khảo sát & Kiểm toán Giao thức Benchmark Công khai cho VIDENTRA (Track 1: VPRG ActivityNet Captions `val_2` & Track 2: VCMR TVR Validation)

- **Ngày thực hiện:** 2026-12-14
- **Vai trò:** `bench-researcher` (Nhà nghiên cứu & Kiểm toán Giao thức — Giai đoạn 1)
- **Skills sử dụng:** `literature-review` (global), `paper-lookup` (global), `reproducibility-check` (global)
- **Phạm vi kiểm toán:** Xác minh trực tiếp mã nguồn evaluator upstream, trích xuất bảng đối chứng SOTA 2020–2026, kiểm toán dữ liệu & Zero-Leakage cục bộ, đánh giá khả năng tải tài nguyên ngoài, và đề xuất Protocol Lock JSON cho cả 2 track.
- **Ràng buộc an toàn đã tuân thủ:** Không chỉnh sửa `src/`, `tests/`, `scripts/`; không chạy tiến trình GPU; **không đọc nhãn/truy vấn/timestamps** của các tập niêm phong (`valid_confirm_manifest.json`, `test_manifest.json`, `fresh_test_manifest.json`) — chỉ đọc ID (`video_id`, `source_group_id`, `canonical_yt_id`) và SHA-256 hash.

---

## 1. Tóm tắt Điều hành (Executive Summary)

1. **Track 1 — VPRG trên ActivityNet Captions `val_2` (Giao thức DMR-JRG):**
   - **Nguồn đã khóa:** Paper DMR-JRG ([arXiv:2411.17481v1](https://arxiv.org/html/2411.17481v1), đăng chính thức *IEEE TMM 2025*, DOI `10.1109/TMM.2025.3565981`) và repo tác giả [`X7J92/DMR-JRG`](https://github.com/X7J92/DMR-JRG) tại commit `b9223edd329ca3e9123d344c8061ab09efb23194`.
   - **Phát hiện kiểm toán nghiêm trọng trong code gốc DMR-JRG:**
     1. **Mẫu số là tổng số câu (`17.031` câu của `4.885` video)**, không phải `4.885` cặp video-paragraph (`dense_train.py#L49-L72`). Mọi câu trong paragraph `i` dùng chung hạng video `rank_i` của paragraph đó.
     2. **Dấu so sánh IoU là nghiêm ngặt `>` (`overlap > t`)**, không phải `>=` (`lib/core/eval.py#L86`).
     3. **Xung đột giữa `acnet.yaml` (`RECALL: 10`) và văn bản paper:** `acnet.yaml#L19` đặt `TEST.RECALL: 10` và `dense_train.py#L69` lấy `iou_masks[idx, 0, :total_sentences]` → kiểm tra **bất kỳ proposal nào trong Top-10 sau NMS 0.5** trên GT video, thay vì Top-1 proposal/câu! Điều này giải thích mức điểm `R@100 IoU=0.5 = 48.04%` bất thường cao đối với một mô hình **weakly-supervised** dùng C3D.
     4. **Lỗi trong repo chưa dọn:** `dense_train.py#L438` tính `sims_l = video @ text.T` (hướng V2T thay vì T2V như comment #L84), dòng #L440 gọi biến `sims_g` chưa khai báo, và file `best_test.py` nêu trong README không có trong repo.
   - **Khuyến nghị phân xử công bằng:** Khóa **Strict-1P (Top-1 span/câu/video, hướng T2V đúng, `IoU > m`)** làm giao thức chấm chính cho VIDENTRA (bảo thủ & chặt hơn code tác giả). Nếu VIDENTRA vượt mốc DMR-JRG (`16.19 / 55.54`, `14.05 / 48.04`, `8.65 / 29.22`) ngay dưới Strict-1P thì kết quả thắng là không thể tranh cãi.

2. **Track 2 — VCMR trên TVR Validation (Giao thức `TVRetrieval` + `DeMUL`):**
   - **Nguồn đã khóa:** [`jayleicn/TVRetrieval`](https://github.com/jayleicn/TVRetrieval) (`7e819959a1213731c6bfa8857098885c7a474e88`) và [`iLearn-Lab/TCSVT26-DeMUL`](https://github.com/iLearn-Lab/TCSVT26-DeMUL) (`96a332fb3ada5ebc9a367944f729f55fb42a7ded`, *IEEE TCSVT 2026*, DOI `10.1109/TCSVT.2026.3705906`, có sẵn `checkpoints/demul_tvr/model.ckpt` 67.1 MB).
   - **Diff evaluator:** `DeMUL/standalone_eval/eval.py` **giống hệt về toán học 100%** với `TVRetrieval/standalone_eval/eval.py` (chỉ tắt `use_desc_type` và đổi `np.bool` → `bool`). Sử dụng `IoU >= threshold`, cho phép nhiều moment cùng video, giới hạn `max_pred_per_query=100`, NMS theo từng video với ngưỡng `0.7` (loại `IoU > 0.7`), chấm trên `10.895` queries / `2.179` videos (full modality video+subtitles).
   - **Cảnh báo cấu trúc baseline:** DeMUL (`VCMR R@1@0.7 = 11.92%`, `R@1@0.5 = 21.37%`) là hệ **Matched-Feature SOTA (ResNet+SlowFast + RoBERTa)** nhưng **phụ thuộc vào shortlist HERO top-100** (`tvr_val_top100_hero`, chỉ localize trong top-10 video của HERO). Ở nhóm **Open-Feature SOTA (2026)**, **DiTraR** ([arXiv:2611.27931v1](https://arxiv.org/html/2611.27931v1), 20/11/2026) tìm vét cạn toàn bộ 2.179 video đạt `20.23 / 11.07` (single scorer), `22.83 / 12.76` (4-model ensemble) và **`24.36 / 13.55`** (+ Qwen3.5-27B transcript verifier).

3. **Kiểm toán Dữ liệu Cục bộ, Zero-Leakage & Blocker:**
   - **Tin cực tốt (Track 1):** `data/datasets/activitynet/media/` đã có sẵn **14.926 video gốc (41.95 GB)** → phủ **100,00% `val_2` (4.885/4.885)** và **100,00% `val_1` (4.917/4.917)**!
   - **Zero-Leakage xác minh hoàn chỉnh:**
     - `val_2` (4.885) là **tập con 100%** của `val_1` (4.917; chỉ có 32 video nằm trong `val_1 \ val_2`).
     - Toàn bộ `train_clean` (2.400) + `train_clean_ext` (6.807) + `tune` (400) + `valid_confirm[activitynet]` (400) = **10.007 video ActivityNet train**, tách rời từng đôi một và có **0/4.885 chồng lấn** với `val_2`!
     - **Phát hiện va chạm liên tập (Cross-Dataset Collision):** `valid_confirm[youcook2]` có **2 YouTube ID** (`7hfaWQgcDyo`, `dn1qrAHh7k0`) trùng với ActivityNet `val_2` (cần loại trừ nếu dùng `valid_confirm` làm gì ngoài xác nhận nội bộ; không ảnh hưởng các mô hình chỉ train trên `train_clean` + `train_clean_ext` vì 0 video YC2).
     - `test` (199/200 trong `val_2`) và `fresh_test` (199/200 trong `val_2`) là 2 tập con rời nhau của `val_2` → **tuyệt đối không tune hay phân tích lỗi trên `val_2`**, mọi phát triển VPRG phải làm trên `dev` tách từ `train` (hoặc `tune` 400q).
   - **Blocker dữ liệu chính:**
     - **Track 1 (Feature extraction):** Kho `.npz` cục bộ (`pe_bigg`, `pe_l`, `sig400`) mới có `199/4.885` video `val_2` (thiếu **`4.686` video `val_2`**). Do media gốc đã có 100% trên đĩa, không bị block tải video nhưng cần trích xuất feature cho 4.686 video (khoảng ~32 shard 48f; trên RTX 3060 6GB cần chia pha tuần tự từng backbone hoặc xin người dùng cho phép chạy Modal GPU). Ngoài ra nếu muốn chạy thêm dòng *Matched Features (C3D)*, cần tải `sub_activitynet_v1-3.c3d.hdf5` (~1.2 GB, link Box/Dropbox của 2D-TAN còn sống HTTP 200).
     - **Track 2 (TVR):** Chưa có dữ liệu TVR trong `data/datasets/`. Annotations + subtitles có sẵn trong `jayleicn/TVRetrieval/data/` (~65 MB, CC BY-NC-SA 4.0); gói feature chuẩn CONQUER/DeMUL `tvr_feature_release.tar.gz` (**21 GB**, ResNet+SlowFast + RoBERTa + HERO top-100 VR LMDB) trên Google Drive **CÒN SỐNG (HTTP 200)** (link 33 GB cũ của TVRetrieval đã **chết 404**). Lưu ý bản quyền video TV show gốc không phân phối công khai; nếu cần khung hình cho Open-Feature (CLIP/SigLIP2/PE-Core), HuggingFace `axgroup/Ranking_TVR` đang mở (non-gated) có sẵn `frames_tar/frames.tar.gz_*`.

---

## 2. Kiểm toán Công thức Evaluator Từng Dòng Code

### 2.1. Track 1 — VPRG trên ActivityNet Captions `val_2` (DMR-JRG)

- **Nguồn xác minh:**
  - Paper: `https://arxiv.org/html/2411.17481v1` (Mục III-A, III-H2, IV-A, IV-B, Bảng II & Bảng VI); phiên bản xuất bản: *IEEE Transactions on Multimedia*, 2025, DOI `10.1109/TMM.2025.3565981`.
  - Repo: `https://github.com/X7J92/DMR-JRG` — commit HEAD `b9223edd329ca3e9123d344c8061ab09efb23194`.

#### A. Tiền xử lý dữ liệu & chia câu (`lib/datasets/dense_activitynet.py`)
| Chi tiết giao thức | Mã nguồn gốc (`X7J92/DMR-JRG`) | Giá trị thực tế trên `val_2.json` |
| :--- | :--- | :--- |
| Split đánh giá | `dense_activitynet.py#L48`: `val_1.json` → `val`, `val_2.json` → `test`; Paper Mục IV-A: đánh giá trên `val_2` (`4.885` video-paragraph) | `4.885` videos, `17.031` câu (TB `3.49` câu/paragraph trên `val_2`, `3.63` toàn bộ dataset) |
| Lọc timestamp lỗi | `dense_activitynet.py#L259-L266`: bỏ toàn bộ video nếu có bất kỳ câu nào `timestamp[0] >= timestamp[1]` | Trên `train.json`: loại `4` video (`10.009 → 10.005`). Trên `val_2.json`: loại **`0` video** (giữ đủ **`4.885` video / `17.031` câu**) |
| Cách chia câu | Dùng trực tiếp mảng `video_anno['sentences']` và `video_anno['timestamps']` của ActivityNet JSON (`#L291-L299`), không tách câu bằng regex/NLTK trên đoạn nối | Toàn bộ `tot_sentence` câu được nạp theo đúng thứ tự gốc (`idx_sample = list(range(tot_sentence))`) |
| Giới hạn 8 câu? | `dense_activitynet.py#L304-L316` (đã comment out): ở `train` cũ từng random sample `1..8` câu, ở `test` giữ toàn bộ. `lib/core/eval.py#L71`: `if not (len(segs) == len(dats['timestamps']) or len(segs) == 8): continue` | Trong `val_2.json`, có `44` video dài `>8` câu (tổng `+111` câu dư). Nếu model sinh đủ `len(dats['timestamps'])` câu, không câu nào bị cắt; nếu thiếu do `score.sum() < 1e-3` (`dense_train.py#L290`), video bị bỏ qua im lặng! |
| Visual / Text features | `acnet.yaml#L10-L15, L49, L63`; `dense_activitynet.py#L427-L431`: **C3D 500-d** (`sub_activitynet_v1-3.c3d.hdf5`, L2-norm, `average_to_fixed_length(256)`, stride 8 → lưới `32×32`) + **Word2Vec 300-d + Bi-LSTM** (Bảng VI cũng thử BERT) | **Weakly-Supervised**: `dense_train.py#L254-L275` KHÔNG truyền `map_gt` vào loss; chỉ dùng `weakly_supervised_loss` + `overlaps_tensor_z/f` (pseudo-label tiến/lùi) + InfoNCE/Triplet/MSE |

#### B. Sinh Proposal, Sắp xếp, Ties, NMS và So sánh IoU (`dense_train.py` & `lib/core/eval.py`)
1. **Sinh proposal mỗi câu trên 1 video (`moment_localization/dense_train.py#L284-L302`):**
   - Bản đồ điểm `joint_prob = sigmoid(prediction) * map_mask` kích thước `T × T` với `T = 256 // 8 = 32` (`528` khoảng hợp lệ `i <= j`).
   - Sắp xếp giảm dần bằng `np.argsort(score.ravel())[::-1]` (NumPy quicksort không đảm bảo thứ tự ổn định khi tie; trên tập tie 0 ở `map_mask`, index lớn có thể đứng trước nếu không lọc mask trước, nhưng chỉ giữ `item[0] <= item[1]`).
   - Đổi sang giây: `t_start = i / 32 * duration`, `t_end = (j + 1) / 32 * duration`.
2. **NMS trên từng câu (`lib/core/eval.py#L38-L59, L78`):**
   - `nms(seg, thresh=config.TEST.NMS_THRESH, top_k=max_recall)` với `NMS_THRESH = 0.5` (`acnet.yaml#L22`).
   - Công thức IoU trong NMS (`#L55`): `ovr = inter / (len_i + len_j - inter)` (standard union). Giữ lại các box có **`ovr <= thresh`** (loại khi `ovr > 0.5`).
3. **Tính IoU và ngưỡng đánh giá (`lib/core/eval.py#L15-L33, L81-L86`):**
   - `iou(pred, gt)`: `inter = max(0, min(p1, g1) - max(p0, g0))`, `union = max(0, max(p1, g1) - min(p0, g0))` (bounding-span union; bằng standard union khi `inter > 0`, bằng 0 khi rời nhau).
   - **Dấu so sánh là NGHIÊM NGẶT `>`:**
     ```python
     # lib/core/eval.py L84-L86
     for i, t in enumerate(tious):        # t in [0.3, 0.5, 0.7]
         for j, r in enumerate(recalls):  # r in recalls
             eval_result[i][j].append((overlap > t)[:r].any())
     ```
4. **Công thức VPRG kết hợp Retrieval + Grounding (`moment_localization/dense_train.py#L39-L74`):**
   - Ma trận tương đồng `N × N` (`N = 4.885` cặp video-paragraph).
   - Với từng cặp `i ∈ {0, ..., N-1}`:
     ```python
     sorted_indices = torch.argsort(sims[i], descending=True)   # tie-breaking phụ thuộc PyTorch backend
     rank_i = (torch.where(sorted_indices == i)[0] + 1).item()  # 1-indexed
     paragraph_ranks.extend([rank_i] * num_sentences_i)         # nhân bản hạng video cho từng câu
     ```
   - Với mỗi `K ∈ {1, 5, 10, 100}` và `t ∈ {0.3, 0.5, 0.7}`:
     $$\text{VPRG R@}K\text{, IoU=}t = \frac{1}{\sum_{i=1}^{N} M_i} \sum_{i=1}^{N} \sum_{s=1}^{M_i} \mathbb{I}\Big[\,\text{rank}_V(P_i) \le K \;\land\; \max_{p \in \mathcal{P}_{i,s}^{(r)}} \text{IoU}(p, g_{i,s}) > t\,\Big] \times 100\%$$
   - Trong đó $\sum_{i=1}^{N} M_i = 17.031$ là **tổng số câu** (mẫu số của `ranks.numel()` ở `#L72`), $\text{rank}_V(P_i)$ là hạng video đúng trong truy xuất paragraph-to-video, và $\mathcal{P}_{i,s}^{(r)}$ là top-$r$ proposal sau NMS cho câu $s$ trong video đúng $V_i$.

#### C. 4 Điểm Bất nhất / Bug Quan trọng Phát hiện trong Repo `X7J92/DMR-JRG`
| # | Vị trí code | Hiện tượng phát hiện | Tác động & Quy tắc xử lý cho VIDENTRA |
| :-: | :--- | :--- | :--- |
| 1 | `acnet.yaml#L19` & `dense_train.py#L69` | `TEST.RECALL: 10` → `iou_masks[idx, 0, :]` kiểm tra top-$r=10$ proposal/câu (`(overlap > t)[:10].any()`), trong khi văn bản paper (Mục III-H2/IV-A) mô tả dự đoán khoảng thời gian của từng câu | **CỰC QUAN TRỌNG:** VIDENTRA **KHÔNG ĐƯỢC** dùng `r=10` để tự nâng điểm! Khóa **Strict-1P (`r=1`, đúng 1 span tốt nhất/câu/video)** làm chế độ chấm chính; chỉ ghi nhận `r=10` như chẩn đoán tái hiện code DMR-JRG |
| 2 | `dense_train.py#L438` | `sims_l = torch.matmul(sorted_video_l_list_tensor, sorted_text_list_tensor.T)` có dạng `(N_vid, N_txt)` → hàng `i` là V2T (1 video truy vấn mọi paragraph), trái với comment `#L84` (T2V) và định nghĩa bài toán | VIDENTRA bắt buộc chấm đúng hướng **T2V** (`sims[i, j] = score(paragraph_i, video_j)`), có xác minh hoán vị ID/row (permutation invariance) |
| 3 | `dense_train.py#L440` & `README.md#L11` | `#L440` gọi biến `sims_g` chưa định nghĩa (`NameError`); `best_test.py` không có trong commit `b9223edd` | Không thể chạy nguyên văn `best_test.py` từ repo gốc để tự tái hiện checkpoint (cũng không có pretrained `.pkl` phát hành công khai) |
| 4 | Đối chiếu với `JSG` (`CFM-MSG/Code_JSG`, commit `f11e3f7c`) | `JSG` dùng `standalone_eval/eval.py` (giống TVR: truy vấn **từng câu đơn lẻ**, xếp hạng toàn bộ `(video, proposal)` trên toàn corpus, cho phép nhiều moment/video, dấu `IoU >= t`) | Bảng II của DMR-JRG so sánh **VPRG (paragraph query)** trực tiếp với **VSRG (sentence query)** của JSG/ReLoCLNet/XML; trong Baseline Matrix của VIDENTRA bắt buộc tách cột *Query Type* (`Paragraph` vs `Single-Sentence`) |

---

### 2.2. Track 2 — VCMR trên TVR Validation (`TVRetrieval` + `DeMUL`)

- **Nguồn xác minh:**
  - Evaluator chuẩn: `https://github.com/jayleicn/TVRetrieval/blob/master/standalone_eval/eval.py` — commit HEAD `7e819959a1213731c6bfa8857098885c7a474e88`.
  - Baseline mục tiêu: `https://github.com/iLearn-Lab/TCSVT26-DeMUL` — commit HEAD `96a332fb3ada5ebc9a367944f729f55fb42a7ded` (*IEEE TCSVT 2026*, Vol. 36, No. 10, pp. 15069–15081, DOI `10.1109/TCSVT.2026.3705906`).
- **Quy mô chính thức TVR (đọc trực tiếp từ `TVRetrieval/data/*.jsonl`):**
  - `tvr_train_release.jsonl`: **`87.175` queries**, **`17.435` videos** (`v`: 64.745, `vt`: 14.474, `t`: 7.956).
  - `tvr_val_release.jsonl`: **`10.895` queries**, **`2.179` videos** (`v`: 8.097 [74.32%], `vt`: 1.834 [16.83%], `t`: 964 [8.85%]).
  - `tvr_test_public_release.jsonl`: `5.445` queries over `1.089` videos (nhãn ẩn trên CodaLab).
  - `tvr_video2dur_idx.json`: `train: 17.435`, `val: 2.179`, `test_public: 1.089`, `test_challenge: 1.090`.

#### A. Công thức Evaluator `standalone_eval/eval.py` (Xác minh diff `TVRetrieval` vs `DeMUL`)
Kết quả `diff -u TVRetrieval/standalone_eval/eval.py TCSVT26-DeMUL/standalone_eval/eval.py`:
- **Khác biệt duy nhất:** DeMUL gán cứng `use_desc_type=False` (`#L86, #L125, #L149`) để không cần trường `type` (nhằm tương thích DiDeMo) và thay `np.bool` → `bool` (tương thích NumPy >=1.24).
- **Toàn bộ logic chấm VCMR, SVMR, VR giống nhau 100% đến từng phép toán:**
  1. **Input format (`#L98-L105, #L144-L146`):** Mỗi `desc_id` có mảng `predictions` đã sắp xếp giảm dần theo điểm: `[[vid_name_idx, st_sec, ed_sec, score], ...]`. Evaluator **cắt lấy tối đa `max_pred_per_query = 100` phần tử đầu tiên** và **bỏ qua cột `score`** (chỉ tin thứ tự đã xếp sẵn!).
  2. **Kiểm tra khớp ID (`#L134-L136`):** `set(gt_by_desc_id.keys()) == set(predictions_by_desc_id.keys())` bắt buộc khớp đủ `10.895` queries khi `match_number=True`.
  3. **Khớp video & IoU (`#L54-L69, #L149, #L167-L174`):**
     - `vid_name_matched_pred = (pred_info_matrix[:, 0] == video2idx[gt_item["vid_name"]])`
     - `intersection = max(0, min(p_ed, g_ed) - max(p_st, g_st))`
     - `union = max(p_ed, g_ed) - min(p_st, g_st)` (bounding-span union; chia 0 trả về `0.0`).
     - `iou_scores = compute_temporal_iou_batch(pred[:, 1:3], gt_ts) * vid_name_matched_pred` (sai video → IoU = 0).
     - **Dấu so sánh là `>=` (khác với DMR-JRG!):** `iou_corrects = (iou_scores >= iou_thd)` tại `iou_thds = (0.5, 0.7)`.
  4. **Công thức VCMR R@K (`#L190-L196`):**
     $$\text{VCMR R@}K\text{ (IoU=}\mu\text{)} = \mathrm{round}\!\left(\frac{100}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \mathbb{I}\!\left[\sum_{r=1}^{K} \mathbb{I}\big(v_{q,r} = v_q^* \;\land\; \text{IoU}([s_{q,r}, e_{q,r}], [s_q^*, e_q^*]) \ge \mu\big) \ge 1\right],\; 2\right)$$
     với $K \in \{1, 5, 10, 100\}$, $\mu \in \{0.5, 0.7\}$, $|\mathcal{Q}| = 10.895$.
     - **Cho phép nhiều moment cùng 1 video** (`#L92`: `VCMR: vid_name might be repeating`, không áp `diverse_video`!).
     - Làm tròn 2 chữ số thập phân bằng `round(float_number * 100, 2)`.
  5. **Hậu xử lý NMS của DeMUL (`utils/inference_utils.py#L40-L76`, `utils/temporal_nms.py#L25-L74`):**
     - Gom top `max_before_nms = 600` predictions theo từng `video_idx`.
     - Chạy `temporal_non_maximum_suppression` **độc lập trong từng video**: sắp xếp giảm dần theo `score`, loại ứng viên có `compute_temporal_iou(top, cand) > nms_threshold` (**strict `>`** với `nms_thd = 0.7`), giữ tối đa 100/video.
     - Hợp nhất lại tất cả các video, sắp xếp giảm dần toàn cục theo `score`, lấy **top-100** (`max_after_nms = 100`).
     - **Lưu ý cực quan trọng về kiến trúc DeMUL (`inference.py#L216-L343`, `opt.json`):**
       - `clip_length = 1.5s`, `max_ctx_len = 100` (150s), `min_pred_l = 1` (1.5s), `max_pred_l = 24` (36s), `ctx_mode = "visual_sub"`.
       - `visual_dim = 4352` (ResNet-152 2048-d + SlowFast 2304-d từ HERO), `text_dim = query_dim = 768` (fine-tuned RoBERTa từ TVRetrieval).
       - **Phụ thuộc HERO stage-1:** `tvr_data_config.json#L12` nạp `tvr_val_top100_hero`, cắt `max_vcmr_video = 10` (`opt.json#L53`), nhân trọng số VR score (`use_interal_vr_scores = true`, `similarity_measure = "general"`), và chỉ localize trong **top-10 video của HERO**! Do đó `VR R@10 = VR R@100 = 63.07%` trong `checkpoints/demul_tvr/metrics.json`.

---

## 3. Baseline Matrix Đầy đủ (2020–2026)

> **Quy tắc phân tách nghiêm ngặt:** Tách riêng (i) **Published** vs **Reproduced**, (ii) **Weakly-Supervised** vs **Fully-Supervised** vs **Training-Free**, (iii) **Matched Features** vs **Open Features**, và (iv) **Query Granularity / Candidate Source** (không trộn bảng giữa các điều kiện khác nhau).

### 3.1. Track 1 — ActivityNet Captions `val_2` (`4.885` videos, `17.031` câu)

#### Bảng 1A: VPRG & VSRG (Corpus Retrieval + Grounding — So sánh trực tiếp trên `val_2`)
*Mục tiêu phát triển chính: **R@10 IoU=0.5** (cùng đủ 6 cột R@10 & R@100 tại IoU 0.3 / 0.5 / 0.7).*

| Phương pháp | Năm & Venue / URL | Commit / Checkpoint | Trạng thái | Task & Query | Supervision | Features (Matched vs Open) | R@10 IoU=0.3 | R@100 IoU=0.3 | **R@10 IoU=0.5** | R@100 IoU=0.5 | R@10 IoU=0.7 | R@100 IoU=0.7 | Ghi chú giao thức |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MCN** | ICCV 2017 (re-eval JSG 2023) | — | Published (by JSG) | VSRG (1 câu) | Fully-Sup | Matched (C3D/I3D) | – | – | 0.18 | 1.26 | 0.09 | 0.70 | DMR-JRG Table II |
| **CAL** | arXiv 2019 (re-eval JSG 2023) | — | Published (by JSG) | VSRG (1 câu) | Fully-Sup | Matched (C3D/I3D) | – | – | 0.21 | 1.58 | 0.10 | 0.90 | DMR-JRG Table II |
| **XML** | ECCV 2020 (re-eval JSG 2023) | `jayleicn/TVRetrieval` | Published (by JSG) | VSRG (1 câu) | Fully-Sup | Matched (I3D + RoBERTa) | 3.21 | 12.48 | 1.69 | 7.58 | 0.10 | 0.90 | DMR-JRG Table II |
| **HMAN** | TMM 2020 (re-eval JSG 2023) | — | Published (by JSG) | VSRG (1 câu) | Fully-Sup | Matched | – | – | 0.66 | 4.75 | 0.32 | 2.27 | DMR-JRG Table II |
| **ReLoCLNet** | SIGIR 2021 (re-eval JSG 2023) | — | Published (by JSG) | VSRG (1 câu) | Fully-Sup | Matched (I3D + RoBERTa) | 4.82 | 15.80 | 3.01 | 11.22 | 1.47 | 6.30 | DMR-JRG Table II |
| **MS-SL** | CVPR 2022 (re-eval JSG 2023) | `HuiGuanLab/ms-sl` | Published (by JSG) | VSRG (1 câu) | Weak (PRVR) | Matched (I3D + RoBERTa) | 10.80 | 28.31 | 5.85 | 15.65 | 2.46 | 6.60 | DMR-JRG Table II |
| **JSG** *(đối thủ VSRG chuẩn)* | ACM MM 2023 ([Code_JSG](https://github.com/CFM-MSG/Code_JSG)) | `f11e3f7c` / Không có ckpt ANet | Published | VSRG (1 câu) | Fully-Sup | Matched (I3D + RoBERTa) | 13.27 | 40.61 | 8.76 | 29.98 | 3.83 | 15.78 | Corpus moment ranking (`IoU >= m`) |
| **DMR-JRG (BERT)** | IEEE TMM 2025 ([2411.17481](https://arxiv.org/html/2411.17481v1)) | `b9223edd` / Không có ckpt | Published | **VPRG (Paragraph)** | **Weakly-Sup** | Matched (C3D 500d + BERT) | 15.23 | 53.11 | 13.86 | 47.42 | 8.29 | 29.04 | DMR-JRG Table VI |
| **DMR-JRG (Word2Vec+BiLSTM)** *(mốc chính)* | IEEE TMM 2025 ([2411.17481](https://arxiv.org/html/2411.17481v1), `10.1109/TMM.2025.3565981`) | `X7J92/DMR-JRG` `b9223edd` / Không có ckpt | Published | **VPRG (Paragraph)** | **Weakly-Sup** | Matched (C3D 500d + W2V 300d) | **16.19** | **55.54** | **14.05** | **48.04** | **8.65** | **29.22** | Table II (`IoU > m`; cảnh báo `acnet.yaml` `RECALL: 10`) |
| **DIIR / Multi-Event VTRG** *(Wang et al., kế thừa DMR-JRG)* | IEEE TIP 2025 (`10.1109/tip.2025.3630883`) | Không có repo/ckpt công khai | Published (Paywalled) | **VPRG (Multi-Event)** | Weakly-Sup | Matched (C3D) | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | Cùng tác giả chính Mengzhao Wang; trích dẫn DMR-JRG |
| **DCIML** *(Yu, Wang et al.)* | IEEE TMM 2026 (`10.1109/tmm.2026.3660172`) | Không có repo/ckpt công khai | Published (Paywalled) | VSRG (1 câu) | Weakly-Sup | Matched (C3D) | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | Trích dẫn DMR-JRG; bài toán VSRG đơn câu |

#### Bảng 1B: Các công trình liên quan trên ActivityNet Captions (KHÔNG cùng protocol VPRG — chỉ đối chiếu bối cảnh)
| Phương pháp | Năm & Venue / URL | Task thực tế | Khác biệt protocol so với VPRG | Kết quả công bố chính trên ActivityNet Captions |
| :--- | :--- | :--- | :--- | :--- |
| **PRVG** *(Shi et al.)* | CVIU 2024 (`10.1016/j.cviu.2024.103980`) | **VPG** (Single-video) | **Biết trước GT video** (không có retrieval trên 4.885 video), Fully-Sup | Chỉ báo single-video grounding (`mIoU`, `R@1@0.5/0.7`), không có VPRG |
| **HSCNet** / **SiamGTR** | CVPR 2023 / CVPR 2024 | **VPG** (Single-video) | **Biết trước GT video** (HSCNet: Fully-Sup; SiamGTR: Weakly-Sup) | Không có bước retrieval trên corpus 4.885 video |
| **EventFormer** *(Hou et al.)* | arXiv Feb 2024 / ECIR 2026 ([2402.13566](https://arxiv.org/html/2402.13566v1)) | **VCMR** (1 câu) | Truy vấn **1 câu đơn lẻ** (không có ngữ cảnh paragraph), Fully-Sup | VCMR `R@1@0.5 = 4.32`, `R@1@0.7 = 2.75`, `R@10@0.5 = 16.20`, `R@10@0.7 = 9.20` |
| **GenSpan** *(Sun et al.)* | arXiv Mar 2026 ([2603.22121v2](https://arxiv.org/html/2603.22121v2), [Manba-VMR](https://github.com/YunzhuoSun/Manba-VMR) `1a9ee5a2`, code TBD) | **VCMR** (1 câu) | Truy vấn 1 câu đơn lẻ, Open Features (CLIP + LLaMA-3.1 + CogVideoX), Fully-Sup | VCMR `R@1@0.5 = 6.36`, `R@10@0.5 = 19.66`, `R@1@0.7 = 4.22`, `R@10@0.7 = 11.74` (VR `R@1 = 18.73`, `R@10 = 57.72`) |
| **RELAY** *(Agentic VCMR)* | arXiv Nov 2026 ([2611.29877v1](https://arxiv.org/html/2611.29877v1), Table 11) | **VCMR** (1 câu) | Truy vấn 1 câu đơn lẻ, **Training-Free** (VLM + video prompt caching), chấm trên `val_1` | VCMR `R@1@0.5 = 11.01` trên `val_1` (không phải `val_2` paragraph) |

> **Nhận xét học thuật quan trọng cho Track 1:**
> - **Giới hạn đối chứng công bằng (Matched vs Open Features & Weak vs Full Supervision):** DMR-JRG là mô hình **Weakly-Supervised + C3D (500-d) + Word2Vec (300-d)**, không có pretrained checkpoint. Khi VIDENTRA dùng **PE-Core-bigG / PE-Core-L / SigLIP2-SO400M** (Open Vision-Language Features) và/hoặc **CrossModalVPGTransformer** (Fully-Supervised trên `train_clean` + `train_clean_ext`), bắt buộc ghi rõ phân nhóm **Open Features / Full Supervision** (hoặc chạy thêm một hàng đối chứng **Weakly-Supervised / Zero-Shot** và **Matched C3D** nếu muốn so sánh cùng điều kiện tài nguyên).

---

### 3.2. Track 2 — VCMR trên TVR Validation (`10.895` queries, `2.179` videos, Full Modality Video + Subtitles)

*Mục tiêu phát triển chính: **VCMR R@1 IoU=0.7** (xuất đầy đủ `R@1/5/10/100` tại `IoU = 0.5` và `0.7`).*

#### Bảng 2A: Nhóm Matched Features (TVR Standard Features: ResNet+I3D hoặc ResNet+SlowFast + RoBERTa, Fully-Supervised)

| Phương pháp | Năm & Venue / URL | Commit / Checkpoint | Trạng thái | Stage & Candidate Pool | Visual + Text Features | NMS | VCMR R@1 @0.5 | VCMR R@5 @0.5 | VCMR R@10 @0.5 | VCMR R@100 @0.5 | **VCMR R@1 @0.7** | VCMR R@5 @0.7 | VCMR R@10 @0.7 | VCMR R@100 @0.7 | VR R@1 |
| :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XML** | ECCV 2020 ([TVRetrieval](https://github.com/jayleicn/TVRetrieval)) | `7e819959` | Published | 1-Stage (own top-100) | RN152+I3D + RoBERTa | None | 5.28–6.17 | – | 15.90–21.66 | – | 2.62–2.91 | – | 9.05–10.12 | 22.47–25.10 | 18.52 |
| **HAMMER** | arXiv 2020 (`2011.09046`) | — | Published | 1-Stage (own) | RN152+I3D + RoBERTa | – | 9.19 | – | 21.28 | – | 5.13 | – | 11.38 | 16.71 | – |
| **ReLoCLNet** | SIGIR 2021 (`2105.06247`) | — | Published | 1-Stage (own) | RN152+I3D + RoBERTa | 0.5 | 7.99–8.03 | – | 21.37–27.95 | – | 4.11–4.15 | – | 14.06–14.41 | 32.42–32.94 | 22.63 |
| **HERO** | EMNLP 2020 (`2005.00200`) | `linjieli222/HERO` | Published | 1-Stage (HowTo100M+TV pretrain) | RN152+SF + RoBERTa | – | 10.70† | – | 26.71† | – | 5.13 (6.95†) | – | 16.26 | 24.55 | 30.70 |
| **CONQUER** | ACM MM 2021 ([CONQUER](https://github.com/houzhijian/CONQUER)) | `d4af371b` | Published | 2-Stage (**HERO top-10**) | RN152+SF + RoBERTa | 0.7 | 13.57 | – | 32.12† | – | 7.76 | – | 22.49 | 35.17 | 30.33 |
| **SQuiDNet** | ECCV 2022 (`2210.08714`) | — | Published | 1-Stage (own top-10) | RN152+SF + RoBERTa | 0.5/0.7 | 15.05‡ | – | 33.20‡ | – | 8.52 | – | 28.41‡ | – | 31.61 |
| **CKCN** | IEEE TMM 2023 | — | Published | 2-Stage (**HERO top-10**) | RN152+SF + RoBERTa | – | 13.69 | – | 33.98‡ | – | 7.92 | – | 22.00 | 39.87 | 30.95 |
| **DMFAT** | IEEE TCSVT 2023 | — | Published | 2-Stage (**HERO top-10**) | RN152+SF + RoBERTa | – | 13.75 | – | 34.20‡ | – | 7.99 | – | 23.81 | 36.89 | 30.80 |
| **MINUTE** | arXiv 2023 (`2301.13606`) | — | Published | 2-Stage (**HERO\* top-10**) | RN152+SF + RoBERTa | – | 19.22 | – | – | – | 10.70 | – | 29.37 | 45.09 | – |
| **EventFormer** | arXiv Feb 2024 / ECIR 2026 ([2402.13566](https://arxiv.org/html/2402.13566v1)) | — | Published | 2-Stage (own top-10) | RN152+SF + RoBERTa | – | 16.04‡ | – | 35.12‡ | – | 10.12 | – | 27.54 | 42.88 | 28.44 |
| **PREM (own VR)** | ACM ICMR 2024 ([2402.13576](https://arxiv.org/html/2402.13576v2), [PREM](https://github.com/hdy007007/PREM)) | `0cc6bd8f` | Published | 2-Stage (own top-10) | RN152+SF + RoBERTa | – | 16.08 | – | – | – | 9.01 | – | – | – | 26.70 |
| **PREM† (HERO\* VR)** | ACM ICMR 2024 ([2402.13576](https://arxiv.org/html/2402.13576v2)) | `0cc6bd8f` | Published | 2-Stage (**HERO\* top-10**) | RN152+SF + RoBERTa | – | 19.74 | – | – | – | 11.12 | – | – | – | – |
| **DeMUL** *(mốc Matched SOTA)* | IEEE TCSVT 2026 ([TCSVT26-DeMUL](https://github.com/iLearn-Lab/TCSVT26-DeMUL), `10.1109/TCSVT.2026.3705906`) | `96a332fb` / **`model.ckpt` (67 MB)** | **Published + Ckpt Verified** | 2-Stage (**HERO top-10**, `use_interal_vr_scores=True`) | **RN152+SF (4352d) + RoBERTa (768d)** | **0.7** | **21.37** | **34.11** | **39.31** | **47.43** | **11.92** | **25.27** | **31.34** | **39.79** | **29.01** |

*(†: số trích theo bảng so sánh của GenSpan/PREM; ‡: số báo cáo lại trong DiTraR/GenSpan có khớp cột IoU=0.7 với paper gốc; lưu ý bảng của DeMUL `metrics.json` là số nguyên bản chính thức từ checkpoint đã xác minh.)*

#### Bảng 2B: Nhóm Open Features / Extra Foundation Models / Training-Free trên TVR Validation (2025–2026)

| Phương pháp | Năm & Venue / URL | Commit / Checkpoint | Supervision | Candidate Pool | Features & Extra Models | NMS | VCMR R@1 @0.5 | VCMR R@10 @0.5 | **VCMR R@1 @0.7** | VCMR R@10 @0.7 | VCMR R@100 @0.7 | Ghi chú |
| :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **RELAY (Frames-only)** | arXiv Nov 2026 ([2611.29877v1](https://arxiv.org/html/2611.29877v1), Table 11) | Chưa công bố | **Training-Free** | Own batch search | Open VLM + embedding (no subtitles) | – | 6.77 | – | – | – | – | Không dùng subtitles |
| **RELAY (Video+Sub)** | arXiv Nov 2026 ([2611.29877v1](https://arxiv.org/html/2611.29877v1), App. D.1) | Chưa công bố | **Training-Free** | Own RRF search | Open VLM + subtitles prompt cache | – | 10.50 | – | – | – | – | VR R@1 = 23.9% |
| **SCAC** *(Zhao et al.)* | IEEE TIP 2026 (`10.1109/tip.2026.3723243`) | Chưa công bố | **Training-Free** | Event chain search | LLM + VLM event chains | – | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | *Paywalled* | Trích dẫn trong DiTraR §1-2 |
| **GenSpan** *(Sun et al.)* | arXiv Mar 2026 ([2603.22121v2](https://arxiv.org/html/2603.22121v2)) | `Manba-VMR` `1a9ee5a2` (code TBD) | Fully-Sup | Not stated | **CLIP + LLaMA-3.1 + CogVideoX** | – | 18.77 | 40.56 | **12.12** | 33.31 | – | Mạnh nhất ở multi-verb (`≥3` verbs) |
| **DiTraR (Single Scorer)** | arXiv Nov 2026 ([2611.27931v1](https://arxiv.org/html/2611.27931v1), Table 1) | Chưa công bố | Fully-Sup | **Exhaustive all 2.179 videos** | CLIP ViT-B/32 + RN152+SF + BGE-base (no LLM) | **0.7** | 20.23 | 44.30 | 11.07 | 31.40 | 47.97 | 193M params, 1 H100-hr, không dùng HERO |
| **DiTraR (Ensemble, no LLM)** | arXiv Nov 2026 ([2611.27931v1](https://arxiv.org/html/2611.27931v1), Table 1) | Chưa công bố | Fully-Sup | **Exhaustive all 2.179 videos** | 4× Witness-Interval Scorers (CLIP+RN+SF+BGE) | **0.7** | 22.83 | 47.81 | 12.76 | 34.96 | 51.69 | Không dùng LLM verifier |
| **DiTraR (Full)** *(mốc Open SOTA 2026)* | arXiv Nov 2026 ([2611.27931v1](https://arxiv.org/html/2611.27931v1), Table 1 & 6) | Chưa công bố | Fully-Sup | **Exhaustive all 2.179 videos** | 4× Scorers + **Qwen3.5-27B** transcript verifier | **0.7** | **24.36** | **49.36** | **13.55** | **36.70** | **51.69** | Query types (`v/t/vt` R@1@0.7): `10.77 / 18.67 / 23.12` |

---

## 4. Kiểm toán Dữ liệu Cục bộ, Ma trận Zero-Leakage & Nguồn Tải / Blocker

### 4.1. Kiểm toán File Annotations & Manifests (SHA-256 & Quy mô)

| Tệp cục bộ | Đường dẫn | SHA-256 | Số Video (ActivityNet) | Số Video (YouCook2) | Số Câu / Mục |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `train.json` | [train.json](file:///d:/PROJECT/VIDENTRA/data/datasets/activitynet/annotations/train.json) | `704536b2779011c1a729c927ae30e39ea9c90c38557836bbe969499917243d69` | 10.009 (10.005 hợp lệ `t0<t1`) | 0 | 37.421 câu |
| `val_1.json` | [val_1.json](file:///d:/PROJECT/VIDENTRA/data/datasets/activitynet/annotations/val_1.json) | `466aaccb9ebe45c6db4c98488a4ddbeb5b22faffe62e1bbce81222c14fc29e1c` | 4.917 (0 lỗi `t0>=t1`) | 0 | 17.505 câu |
| `val_2.json` | [val_2.json](file:///d:/PROJECT/VIDENTRA/data/datasets/activitynet/annotations/val_2.json) | `08fe56568bc92dd02a6150fe1094457a5f2ac72975b8778a922bc9a65aa7f0e9` | **4.885** (0 lỗi `t0>=t1`; 44 video >8 câu) | 0 | **17.031 câu** |
| `train_clean_manifest.json` | [train_clean_manifest.json](file:///d:/PROJECT/VIDENTRA/work/activitynet_videocomp_20261124/splits/train_clean_manifest.json) | `ad265f9dc457a199cbad64daf4edf3994c76d38d9f2fdf4b77d6093bac173d65` | 2.400 | 0 | — |
| `train_clean_ext_manifest.json` | [train_clean_ext_manifest.json](file:///d:/PROJECT/VIDENTRA/work/activitynet_videocomp_20261124/splits/train_clean_ext_manifest.json) | `7fae53ae0c9fd8b71ccd2a624451e6a4ee46c0060d92d1350f5ed22b8f2f3440` | 6.807 | 0 | — |
| `tune_manifest.json` | [tune_manifest.json](file:///d:/PROJECT/VIDENTRA/work/activitynet_videocomp_20261124/splits/tune_manifest.json) | `092cd3176e653652a0463116735bdc7e7be563392d4a17f8d8e601a3a4f462eb` | 400 | 200 | 400 captions + 1.052 comp |
| `valid_confirm_manifest.json` *(niêm phong — chỉ đọc ID/hash)* | [valid_confirm_manifest.json](file:///d:/PROJECT/VIDENTRA/work/activitynet_videocomp_20261124/splits/valid_confirm_manifest.json) | `0bc4127802fec7a761055cb7f2646de9a1b57faa13a4d717a87129cee495b94b` | 400 | 200 *(2 trùng `val_2`!)* | — |
| `test_manifest.json` *(niêm phong — chỉ đọc ID/hash)* | [test_manifest.json](file:///d:/PROJECT/VIDENTRA/work/activitynet_videocomp_20261124/splits/test_manifest.json) | `24e5a40a2606a1e08caa38771de26d972fa9e72c0abc09bfd9d8f6cb6f8d13b5` | 200 | 100 | — |
| `fresh_test_manifest.json` *(niêm phong — chỉ đọc ID/hash)* | [fresh_test_manifest.json](file:///d:/PROJECT/VIDENTRA/work/activitynet_videocomp_20261124/splits/fresh_test_manifest.json) | `e38bb8701b1719109a15dc014abc8051afce711f0b823a613abe02b4a8cd611d` | 200 | 0 | — |
| `split_lock_receipt.json` | [split_lock_receipt.json](file:///d:/PROJECT/VIDENTRA/work/activitynet_videocomp_20261124/splits/split_lock_receipt.json) | `0f17c39f201762b210cfc29319616101dcd5ab4d538d2f9381d1ecb2bc4b8bbd` | — | — | Seed `20261124` |

### 4.2. Ma trận Chồng lấn Zero-Leakage (Theo Canonical YouTube ID — bỏ tiền tố `v_`)

#### A. Quan hệ nội tại giữa 3 phân vùng chính thức ActivityNet Captions
- `|train ∩ val_1| = 0`, `|train ∩ val_2| = 0` (tách rời hoàn toàn).
- **`|val_1 ∩ val_2| = 4.885`**, `|val_1 \ val_2| = 32`, **`|val_2 \ val_1| = 0`** → **`val_2` là tập con 100% theo video ID của `val_1`** (cùng video, khác annotator). Tuyệt đối không được xem `val_1` và `val_2` là độc lập theo video!

#### B. Ma trận chồng lấn giữa 6 Manifests VIDENTRA và ActivityNet `{train, val_1, val_2}`

| Manifest VIDENTRA | Tổng ID ActivityNet | `∩ train` (10.009) | `∩ val_1` (4.917) | `∩ val_2` (4.885) | `YC2 ∩ val_2` | Chồng lấn giữa 6 manifests | Trạng thái Zero-Leakage với `val_2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `train_clean` | 2.400 | 2.400 | **0** | **0** | **0** | 0 với 5 tập còn lại | **SẠCH 100%** (dùng train hợp lệ) |
| `train_clean_ext` | 6.807 | 6.807 | **0** | **0** | **0** | 0 với 5 tập còn lại | **SẠCH 100%** (dùng train hợp lệ) |
| `tune` | 400 | 400 | **0** | **0** | **0** | 0 với 5 tập còn lại | **SẠCH 100%** (dùng dev/tune hợp lệ) |
| `valid_confirm` | 400 | 400 | **0** | **0** | **2** (`7hfaWQgcDyo`, `dn1qrAHh7k0`) | 0 với 5 tập còn lại | **SẠCH trên nhánh ActivityNet**, nhưng có **2 ID YouCook2 trùng `val_2`** (cần lọc nếu dùng YC2) |
| `test` | 200 | 0 | 200 | **199** | 0 | 0 với 5 tập còn lại | **Tập con của `val_2`** — niêm phong! |
| `fresh_test` | 200 | 0 | 200 | **199** | 0 | 0 với 5 tập còn lại | **Tập con của `val_2`** (rời nhau với `test`) — niêm phong! |

> **Tổng cộng nhánh train cục bộ:** `2.400 + 6.807 + 400 + 400 = 10.007 / 10.009` video của `train.json` (chỉ thiếu đúng 2 video không tải được về `data/datasets/activitynet/media/`). Toàn bộ mô hình đã/sẽ huấn luyện trên `train_clean` + `train_clean_ext` (9.207 video) và phát triển trên `tune` (400 video) đều **Zero-Leakage tuyệt đối (`0/4.885`)** so với ActivityNet Captions `val_2`. Tuy nhiên vì `test ∪ fresh_test` chiếm `398/4.885` video của `val_2`, **chỉ được đánh giá `val_2` ĐÚNG MỘT LẦN sau khi đã khóa model trên `dev` (tách từ `train`/`tune`)**, tuyệt đối không dùng `val_2` để chỉnh tham số hay phân tích lỗi!

### 4.3. Kiểm toán Kho Media & Feature Cục bộ

#### A. Raw Media & Index cục bộ (`data/datasets/activitynet/media`, `data/processed/`)
- `data/datasets/activitynet/media/`: **`14.926` tệp video (`41,95 GB`)**, gồm `13.540 .mp4` + `1.386 .mkv`.
  - Phủ **`train`: `10.007 / 10.009` (`99,98%`, thiếu 2 video)**.
  - Phủ **`val_1`: `4.917 / 4.917` (`100,00%`, thiếu 0)**.
  - Phủ **`val_2`: `4.885 / 4.885` (`100,00%`, thiếu 0)**!
- `data/datasets/activitynet/keyframes/`: `200` thư mục (`200` thuộc `train`, `0` thuộc `val_2`).
- `data/processed/catalog/corpus_metadata.db`: chỉ chứa `220` video nội bộ (không dùng cho external benchmark).

#### B. Kho Feature `.npz` cục bộ (`work/activitynet_videocomp_20261124/features/*`)
Tất cả 7 thư mục dùng chung định dạng `.npz` với 3 visual-text backbones + metadata PTS chính xác (`video_frame_ordinals`, `video_frame_pts_sec`, `video_durations_sec`):
- `pe_bigg_frames`: `(N×F, 1280)` `float16` / `pe_bigg_texts`: `(T, 1280)` `float32` — **PE-Core-bigG-14-448**
- `pe_l_frames`: `(N×F, 1024)` `float16` / `pe_l_texts`: `(T, 1024)` `float32` — **PE-Core-L-14-336**
- `sig400_frames`: `(N×F, 1152)` `float16` / `sig400_texts`: `(T, 1152)` `float32` — **SigLIP2-SO400M-384**

| Thư mục feature | Shards `.npz` | Dung lượng | Frames/vid | Nguồn trích xuất | Video items (`full` + `clip`) | Phủ `train` | Phủ `val_1` | **Phủ `val_2`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train_clean` | 16 | 911,1 MB | 48 | Modal L40S | 2.400 `full` | 2.400 | 0 | 0 |
| `train_clean_ext` | 46 | 2.531,1 MB | 48 | Modal H100 | 6.807 `full` | 6.807 | 0 | 0 |
| `tune` | 8 | 422,6 MB | 48 | Modal L40S | 600 `full` + 466 `clip` | 400 | 0 | 0 |
| `tune_dense128` | 8 | 331,2 MB | 128 | Modal L40S | 420 `full` | 400 | 0 | 0 |
| `valid_confirm` | 8 | 430,0 MB | 48 | Modal L40S | 600 `full` + 478 `clip` | 400 | 2 *(YC2)* | 2 *(YC2)* |
| `valid_confirm_dense128` | 7 | 310,8 MB | 128 | Modal L40S | 398 `full` | 398 | 0 | 0 |
| `test` | 4 | 222,2 MB | 48 | Modal L40S | 300 `full` + 230 `clip` | 0 | 200 | **199** |
| **TỔNG HỢP (UNION)** | **97** | **5.159 MB** | 48/128 | — | — | **10.007 / 10.009** | **202 / 4.917** | **199 (+2 YC2) / 4.885** |

- **Khoảng thiếu Track 1 (`val_2` features):** Thiếu **`4.686 / 4.885` video (`95,93%`)** ở định dạng `.npz` (hoặc toàn bộ **`4.885 / 4.885`** nếu build thư mục `val_2_vprg` sạch, tách biệt hoàn toàn khỏi `test` để tránh chạm vào thư mục `test/` niêm phong!).

### 4.4. Bảng Nguồn Tải & Blocker Chính thức (Kèm Dung lượng, URL, Trạng thái & License)

| Track | Tài nguyên | URL chính thức đã kiểm tra | Trạng thái HTTP (2026-12-14) | Dung lượng ước tính | License / Điều kiện | Đánh giá Blocker & Đường giải quyết |
| :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| **1 (VPRG)** | ActivityNet `val_2` raw media (`4.885` video) | Đã có tại [media/](file:///d:/PROJECT/VIDENTRA/data/datasets/activitynet/media) | **LOCAL 100%** | 41,95 GB (toàn bộ 14.926 video) | ActivityNet academic terms | **KHÔNG BLOCK tải media** — chỉ cần chạy trích xuất feature cho `4.885` video `val_2` (ưu tiên `SigLIP2` / `PE-Core-L` local trên RTX 3060 6GB theo pha, hoặc xin người dùng duyệt chạy Modal L40S/H100 cho `PE-Core-bigG` vì 4.885×3 backbones ≈ 33 shard ~3,5h L40S) |
| **1 (VPRG)** | ActivityNet C3D 500-d (`sub_activitynet_v1-3.c3d.hdf5`) *(cho dòng Matched-Features)* | 2D-TAN [Box](https://rochester.box.com/s/8znalh6y5e82oml2lr7to8s6ntab6mav) / [Dropbox](https://www.dropbox.com/sh/dszrtb85nua2jqe/AABGAEQhPtqBIRpGPY3gZey6a?dl=0) | **HTTP 200 (LIVE)** | ~1,2 GB | Academic research | **KHÔNG BLOCK**, nhưng chỉ cần nếu muốn chạy thêm đối chứng Matched-Feature C3D; DMR-JRG không có checkpoint `.pkl` công khai |
| **1 (VPRG)** | DMR-JRG pretrained checkpoint | `https://github.com/X7J92/DMR-JRG` | **KHÔNG PHÁT HÀNH** | — | Không có file LICENSE | **BLOCKER tái hiện bằng checkpoint:** tác giả không công bố weights và thiếu `best_test.py` → đối chứng với **Published metrics (Table II)** + tự audit evaluator |
| **2 (VCMR)** | TVR annotations + subtitles (`val`: 10.895q / 2.179v, `train`: 87.175q / 17.435v) | `https://github.com/jayleicn/TVRetrieval/tree/master/data` | **HTTP 200 (LIVE, đã clone vào scratch)** | ~65 MB | **CC BY-NC-SA 4.0** (`TVRetrieval/data/LICENSE`) | **KHÔNG BLOCK** — sẵn sàng copy sang `data/datasets/tvr/annotations/` (chỉ dùng nghiên cứu phi thương mại) |
| **2 (VCMR)** | DeMUL checkpoint TVR (`model.ckpt` + `opt.json` + `metrics.json`) | `https://github.com/iLearn-Lab/TCSVT26-DeMUL/tree/main/checkpoints/demul_tvr` | **HTTP 200 (LIVE, đã tải 67,1 MB qua Git LFS)** | 67,1 MB | **MIT License** | **KHÔNG BLOCK** — có thể chạy kiểm chứng tái lập DeMUL 100% nguyên bản trên TVR val! |
| **2 (VCMR)** | TVR features chuẩn CONQUER/DeMUL (`tvr_feature_release.tar.gz`: RN152+SlowFast + RoBERTa + HERO top-100 VR) | [Google Drive (DeMUL/CONQUER)](https://drive.google.com/file/d/1DFnMNH-oi6-cZbl1coXqa_KjtsIsObxG/view?usp=sharing) | **HTTP 200 (LIVE)** *(link 33 GB cũ của TVRetrieval đã **404 DEAD**)* | **21 GB** (nén `.tar.gz`, giải nén ~35–45 GB LMDB) | CC BY-NC-SA 4.0 (research) | **SOFT BLOCKER dung lượng/băng thông:** Cần `gdown` / tải 21 GB + ~65 GB ổ đĩa trống (lưu ngoài Git tại `data/datasets/tvr/`). Cần xác nhận dung lượng đĩa trống trước khi tải! |
| **2 (VCMR)** | TVR raw frames (cho Open Features như PE-Core/SigLIP2/CLIP) | HuggingFace [`axgroup/Ranking_TVR`](https://huggingface.co/datasets/axgroup/Ranking_TVR) (`frames_tar/frames.tar.gz_a*`, 35 part) | **HTTP 200 (LIVE, non-gated)** | ~30–50 GB | Non-commercial research (TVQA/TVR frames) | **SOFT BLOCKER tùy chọn:** Chỉ cần nếu muốn chạy Track 2 ở nhóm **Open Features** (đối đầu DiTraR/GenSpan); không cần để chạy **Matched Features** (đối đầu DeMUL/PREM/CONQUER trên `tvr_feature_release.tar.gz`) |

---

## 5. Đề xuất Cấu trúc Protocol Lock JSON (Đăng ký trước khi chạy Giai đoạn 2)

Hai tệp sau nên được lưu cố định tại `benchmark/protocol_locks/` (với SHA-256 tự ký sau khi khóa) trước khi chạy bất kỳ thực nghiệm tối ưu nào:

### 5.1. `benchmark/protocol_locks/track1_vprg_activitynet_val2.lock.json`
```json
{
  "schema_version": "1.0.0",
  "track_id": "track1_vprg_activitynet_val2",
  "locked_date": "2026-12-14",
  "benchmark_name": "ActivityNet Captions VPRG (DMR-JRG Protocol)",
  "dataset": {
    "name": "ActivityNet Captions",
    "eval_split": "val_2",
    "annotation_path": "data/datasets/activitynet/annotations/val_2.json",
    "annotation_sha256": "08fe56568bc92dd02a6150fe1094457a5f2ac72975b8778a922bc9a65aa7f0e9",
    "expected_videos": 4885,
    "expected_paragraphs": 4885,
    "expected_sentences": 17031,
    "allowed_train_splits": ["train_clean", "train_clean_ext"],
    "allowed_dev_split": "tune",
    "sealed_internal_splits_overlap_with_val2": {
      "test": 199,
      "fresh_test": 199,
      "rule": "STRICT_SINGLE_EVAL_ONLY_NO_TUNING_OR_ERROR_ANALYSIS_ON_VAL2"
    },
    "zero_leakage_verified_train_overlap_with_val2": 0
  },
  "upstream_reference": {
    "paper": "Wang et al., Dual-Task Mutual Reinforcing Embedded Joint Video Paragraph Retrieval and Grounding, IEEE TMM 2025 / arXiv:2411.17481v1",
    "repo_url": "https://github.com/X7J92/DMR-JRG",
    "commit_sha": "b9223edd329ca3e9123d344c8061ab09efb23194",
    "published_targets_percent": {
      "R@10_IoU0.3": 16.19,
      "R@100_IoU0.3": 55.54,
      "R@10_IoU0.5": 14.05,
      "R@100_IoU0.5": 48.04,
      "R@10_IoU0.7": 8.65,
      "R@100_IoU0.7": 29.22
    },
    "upstream_regime": {
      "supervision": "weakly_supervised",
      "features": "C3D_500d + Word2Vec_300d_BiLSTM",
      "repo_audit_discrepancies": [
        "acnet.yaml sets TEST.RECALL=10 (top-10 proposals/sentence after NMS 0.5)",
        "dense_train.py L438 computes video@text.T (V2T) instead of T2V",
        "dense_train.py L440 references undefined sims_g; best_test.py missing"
      ]
    }
  },
  "evaluation_contract": {
    "primary_mode": "strict_1p_t2v",
    "ranking_direction": "text_paragraph_to_video",
    "denominator": "total_sentences (17031)",
    "video_rank_expansion": "all sentences in paragraph i inherit paragraph_i video rank",
    "proposals_per_sentence_per_video": 1,
    "iou_comparison_operator": "strict_greater_than (>)",
    "iou_thresholds": [0.3, 0.5, 0.7],
    "recall_cutoffs": [1, 5, 10, 100],
    "reported_official_cutoffs": [10, 100],
    "primary_development_metric": "R@10_IoU0.5",
    "tie_breaking": "deterministic_lexicographic_video_id_ascending",
    "timestamp_source": "decoded_pts_times_time_base_only_no_fps_multiplication",
    "win_criterion": "beat_all_6_columns_and_declare_supervision_feature_tier_explicitly"
  },
  "statistical_protocol": {
    "paired_bootstrap_resamples": 10000,
    "resample_unit": "video_id (source_group_id)",
    "confidence_level": 0.95,
    "mandatory_sanity_checks": ["id_row_permutation_invariance", "random_query_baseline", "golden_edge_cases"]
  }
}
```

### 5.2. `benchmark/protocol_locks/track2_vcmr_tvr_val.lock.json`
```json
{
  "schema_version": "1.0.0",
  "track_id": "track2_vcmr_tvr_val",
  "locked_date": "2026-12-14",
  "benchmark_name": "TVR VCMR Validation (TVRetrieval standalone_eval + DeMUL Protocol)",
  "dataset": {
    "name": "TVR (TV Show Retrieval)",
    "license": "CC-BY-NC-SA-4.0",
    "eval_split": "val",
    "expected_queries": 10895,
    "expected_videos": 2179,
    "query_type_distribution": {"v": 8097, "vt": 1834, "t": 964},
    "modalities": "full_modality (video + subtitles)",
    "dev_split_rule": "hold_out_whole_episodes_from_tvr_train_release_never_tune_on_val"
  },
  "upstream_reference": {
    "evaluator_repo": "https://github.com/jayleicn/TVRetrieval",
    "evaluator_commit_sha": "7e819959a1213731c6bfa8857098885c7a474e88",
    "evaluator_file": "standalone_eval/eval.py",
    "matched_sota_paper": "Yang et al., DeMUL, IEEE TCSVT 2026, vol. 36, no. 10, doi:10.1109/TCSVT.2026.3705906",
    "matched_sota_repo": "https://github.com/iLearn-Lab/TCSVT26-DeMUL",
    "matched_sota_commit_sha": "96a332fb3ada5ebc9a367944f729f55fb42a7ded",
    "matched_sota_checkpoint": "checkpoints/demul_tvr/model.ckpt",
    "matched_sota_targets_percent": {
      "VCMR_0.5_R1": 21.37, "VCMR_0.5_R5": 34.11, "VCMR_0.5_R10": 39.31, "VCMR_0.5_R100": 47.43,
      "VCMR_0.7_R1": 11.92, "VCMR_0.7_R5": 25.27, "VCMR_0.7_R10": 31.34, "VCMR_0.7_R100": 39.79
    },
    "open_sota_reference": {
      "paper": "DiTraR, arXiv:2611.27931v1 (2026-11-20)",
      "single_scorer_VCMR_R1_0.5_0.7": [20.23, 11.07],
      "ensemble_VCMR_R1_0.5_0.7": [22.83, 12.76],
      "full_plus_qwen3.5_27b_VCMR_R1_0.5_0.7": [24.36, 13.55]
    }
  },
  "evaluation_contract": {
    "task_type": "VCMR",
    "evaluator_implementation": "pinned_upstream_TVRetrieval_standalone_eval_eval.py",
    "iou_comparison_operator": "greater_than_or_equal (>=)",
    "iou_thresholds": [0.5, 0.7],
    "recall_cutoffs": [1, 5, 10, 100],
    "max_pred_per_query": 100,
    "allow_multiple_moments_per_video": true,
    "force_diverse_video": false,
    "nms_policy": "per_video_temporal_nms_strict_gt_0.7_then_global_sort_top100",
    "primary_development_metric": "VCMR_0.7_R1",
    "subgroup_reporting": ["v", "t", "vt"],
    "candidate_pool_declaration_required": "must_declare_own_exhaustive_vs_hero_top10_shortlist"
  },
  "statistical_protocol": {
    "paired_bootstrap_resamples": 10000,
    "resample_unit": "vid_name (episode/video-level cluster)",
    "confidence_level": 0.95
  }
}
```

---

## 6. Khuyến nghị Chiến lược Triển khai cho Giai đoạn 2

1. **Ưu tiên chạy ngay Track 1 (VPRG — ActivityNet Captions `val_2`) trước để lấy kết quả nhanh không bị block tải 21 GB:**
   - **Bước 2.1 (Chạy local ngay sau khi `audit-fixer` xong):** Đăng ký `track1_vprg_activitynet_val2.lock.json`, viết bộ `test_vprg_evaluator_parity.py` (golden cases: `IoU == 0.5` phải `False` vì strict `>`, rank `10` vs `11`, `100` vs `101`, sai video, hoán vị ID/row, tie-breaking, video `>8` câu), và đánh giá thử nghiệm đường inference `top_k=100` trên **`tune` (400q)** (Zero-Leakage 100% với `val_2`).
   - **Bước 2.2 (Xử lý feature `val_2` — 4.885 video):** Media gốc đã có 100% trên đĩa (`41,95 GB`). Để mở khóa chấm `val_2` đầy đủ:
     - *Phương án Local-First (RTX 3060 6GB):* Trích xuất trước **`SigLIP2-SO400M`** hoặc **`PE-Core-L`** (48f) cho `4.885` video `val_2` vào thư mục riêng `work/external_benchmarks/vprg_val2/features/` (tách biệt hoàn toàn khỏi `test/`). Nếu cần full 3 backbones (`PE-Core-bigG` + `PE-Core-L` + `SigLIP2`), **đề xuất xin xác nhận người dùng** dùng Modal L40S/H100 (ước tính ~33 shards ≈ 10–15 phút song song thay vì ~15–20 giờ local).
     - *Tách rõ bảng công bố:* Báo cáo rõ VIDENTRA ở cột **Open Features + Full Supervision (9.207 train)** VÀ một dòng **Zero-Shot / Training-Free** (chỉ dùng frozen VLM + temporal DP/scoring) để đối chiếu công bằng về mức độ supervision với DMR-JRG (weakly-supervised).
2. **Triển khai song song / kế tiếp Track 2 (VCMR — TVR Validation):**
   - Kiểm tra ổ đĩa trống (`>= 70 GB`), copy annotations/subtitles từ `TVRetrieval/data/` vào `data/datasets/tvr/annotations/`, và tải `tvr_feature_release.tar.gz` (**21 GB**) từ link Google Drive của DeMUL (`1DFnMNH-oi6-cZbl1coXqa_KjtsIsObxG`).
   - Chạy kiểm chứng tái lập `DeMUL` (`checkpoints/demul_tvr/model.ckpt`) trên `tvr_val_release.jsonl` bằng chính `TVRetrieval/standalone_eval/eval.py` để xác nhận parity `21.37 / 11.92` (`R@1@0.5 / 0.7`).
   - Xây dựng mô hình VIDENTRA trên **cùng feature `tvr_feature_release` (Matched Features)** trước — học trực tiếp từ 3 đòn bẩy đã được chứng minh trong DeMUL + DiTraR: (i) tách luồng visual & subtitle trước khi kết hợp (Decoupled Multimodal Modeling), (ii) chuẩn hóa điểm liên-video trên không gian thống nhất (Shared-Norm / corpus-level softmax trên tập dev tách theo episode từ `tvr_train_release.jsonl`), và (iii) xếp hạng toàn bộ moment `top-100` với per-video NMS `0.7` (không ép `diverse_video`).
3. **Báo cáo & Kỷ luật chống rò rỉ:**
   - Tuyệt đối giữ kín `val_2` (Track 1) và `tvr_val` (Track 2) trong mọi vòng phát triển/ablation; mọi lựa chọn kiến trúc và siêu tham số chỉ thực hiện trên `dev` tách theo `source_group_id` / episode từ `train`, rồi chạy benchmark cuối **1 lần duy nhất** kèm paired bootstrap 10.000 lần và full provenance receipt.
