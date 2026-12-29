# Vòng 3 (`R3-H1`) — Phân rã Lỗi `Stage-2 v3` & Đặc tả Kiến trúc `VIDENTRA-VCMR-TVR v4` (Local-Windowed Packed Continuous-Offset Grounder)

- **Ngày thực hiện:** `2026-12-15`
- **Vai trò:** `research-lead` (Gemini 4 Neon High)
- **Zero-Leakage:** Chỉ phân tích trên `work/external_benchmarks/tvr_videntra/vcmr_stage2_v3/` (`tvr_dev`, `10.920`q / `2.184`v). Tuyệt đối không truy cập nhãn `tvr_val`.

---

## 1. Phân rã Lỗi Định lượng `Stage-2 v3 + R2-H2` (`#46`) — Vì sao Thắng Mạnh ở `R@100` nhưng Tụt `SVMR R@1`?

### 1.1. Kết quả đã đạt được trên `tvr_dev` (`10.920`q, `2.184`v, `12.1` clips/ep, `0%` shared episodes)
- **Đột phá ở Top-100 & Biên thời gian:**
  - `VCMR @0.5`: `8.11 → 12.55%` (`+4.44 pp`), `R@100 = 56.25%` (**vượt DeMUL `47.43%` tới `+8.82 pp`** ngay trên `tvr_dev` khó gấp 5×!).
  - `VCMR @0.7`: `4.89 → 7.65%` (`+2.76 pp`), `R@100 = 44.83%` (**vượt DeMUL `39.79%` tới `+5.04 pp`**!).
  - `SVMR @0.5-r100 = 96.68%` (vs DeMUL `88.89%`, `+7.79 pp`), `SVMR @0.7-r100 = 84.58%` (vs DeMUL `74.49%`, **`+10.09 pp`**!).
  - Sai lệch biên trung vị: `med Δst = +0.00s`, `med Δed = -0.14s`, **`med(pred/gt) = 1.00×`** (triệt tiêu hoàn toàn lỗi phình `+1.5s` của DeMUL!).
  - `Unique videos in Top-100` tăng `11.91 → 16.30`; Video recall Top-100 tăng `50.75% → 68.85%`.

### 1.2. 4 Nguyên nhân Gốc khiến `SVMR R@1` (`41.96 / 24.96%`) & Cross-Video Reranking (`+3.15 pp`) vẫn thua `DeMUL` (`48.92 / 26.85%` & `+15 pp`)
1. **Unpacked 2-Layer BiGRUs bị nhiễu zero-padding ngược (`model_vcmr_v3.py#L167-L168`):** `st_gru` và `ed_gru` chạy backward qua `40–50` bước padding toàn `0` ở cuối mỗi video, làm suy biến trạng thái ẩn ngược ở biên phải (khác `DeMUL/model/head.py#L46-L51` dùng `pack_padded_sequence`!).
2. **Global Full Self-Attention (`T×T`) gây nhòe sự kiện & overfit sớm ở epoch 6:** `Stage-2 v3` đạt đỉnh sớm tại epoch 6 rồi tụt ở epoch 8 (`7.60 → 7.39%`). Full self-attention trên toàn bộ 100 clip trộn ngữ cảnh cả video 90s vào moment 4.5s, trong khi **Local Windowed Self-Attention (`win_size = 5` clips = `7.5s`, `use_rel_pe = True`) + `AffineDropPath(0.1)`** giữ sắc cạnh ranh giới cục bộ và tổng quát hóa tốt hơn nhiều!
3. **Xung đột Gradient giữa 6 Loss & Chi phí 2D Span Head (`47 phút/epoch`):**
   - Trong `Stage-2 v3`, `0.5 * L_span_sn + 1.0 * L_iou + 0.6 * L_vid + 1.0 * L_off` áp đảo gradient của `L_bnd` (`L_span_sn` phạt cả span `IoU = 0.65` vào mẫu số âm; `L_iou` tính BCE trên 98% span `IoU = 0`; `L_vid` mất 3 epoch hầu như không giảm `1.93 → 1.81`).
   - Đồng thời 2D span head `(n_bm, T, 36, 128)` khiến `VCMR v3` nặng VRAM (`3.65 GiB` ở `n_neg=6`) và chậm `47 phút/epoch`, buộc phải giảm `n_neg` từ `10` xuống `6`!
4. **Soft Gaussian (`sigma = 0.35`) làm nhòe đỉnh biên trên moment `< 3s` (`Cond0.7 = 14.86%`):** Với moment dài 1–2 clip (`1.5–3s`), nhãn 1-hot chính xác trên chỉ số Round-Edge `(i_s, i_e)` kết hợp offset liên tục (`δ_st, δ_ed`) sắc nét hơn soft Gaussian rất nhiều!

---

## 2. Đặc tả Giả thuyết `R3-H1`: `VIDENTRA-VCMR-TVR v4` (Local-Windowed Packed Continuous-Offset Grounder)

**Nguyên lý thiết kế:** Hợp nhất **xương sống localization sắc nét đã kiểm chứng của DeMUL** (local windowed self-attention `win=5`, relative PE, `AffineDropPath`, NetVLAD sigmoid MoE, **packed** 2-layer start/end BiGRUs, `ConvSE`, pure Shared-Norm CE với `n_neg = 10`) với **4 nâng cấp độc quyền của VIDENTRA**:
1. **Round-Edge Exact Target + Continuous Sub-Clip Offset Head (`δ_st, δ_ed ∈ [-0.75s, +0.75s]`) + `max_pred_l = 36` (`54s`)** (nâng trần `IoU >= 0.7` từ `71.06% → 99.33%`, `+48.77 pp` ở nhóm `< 6s`!).
2. **Type-Masked Clean Unimodal Losses** (`use_vis = type in ('v','vt')`, `use_sub = (type in ('t','vt')) and gt_sub_any`; inference hoàn toàn blind!).
3. **Loại bỏ 2D Span Head nặng (`O(T)` thay vì `O(T × L)`):** Giảm VRAM xuống **`~2.2–2.8 GiB`** và tăng tốc **`3×` (~10–14 phút/epoch)**, mở khóa trọn vẹn **`n_neg = 10` (`M = 11` videos/query)** trên `tvr_train_sub_vr_v3_bm25_negs.json`!
4. **Zero-Starvation Per-Video NMS + Expanded `K_cand = 30 / 50` (`R2-H2`)** với công thức xác suất chuẩn hóa khớp DeMUL (`log p_st + log p_ed + α_vr * log p_vr`, không bị z-score hay `top-600` bóp nghẹt!).

### 2.1. Kiến trúc Chi tiết (`src/videntra/benchmarks/tvr/model_vcmr_v4.py`)
- **Hyperparameters chuẩn:** `d_model = 384`, `nhead = 8` (`head_dim = 48`), `win_size = 5` (tức cửa sổ cục bộ `±2` clip = `7.5s`), `max_ctx_len = 100`, `max_desc_len = 30`, `min_pred_l = 1`, `max_pred_l = 36` (`54s`), `dropout = 0.1`, `drop_path = 0.1`.
- **1. Input Projections & Embeddings:**
  - `V (B*M, T, 4352) → Linear(4352→384) + PosEmb(100) + TypeEmb(0) → LN → Drop(0.1)`
  - `S (B*M, T,  768) → Linear( 768→384) + PosEmb(100) + TypeEmb(1) → LN → Drop(0.1)` (masked theo `compute_nonzero_sub_mask`)
  - `Q (B, L_q,  768) → Linear( 768→384) + TypeEmb(1) → LN → Drop(0.1)`
- **2. Query Encoder:** 1-layer Pre-LN Transformer (`d=384, nhead=8, d_ff=1536, AffineDropPath(0.1)`) → `H_q ∈ R^{B × L_q × 384}`.
- **3. Decoupled Local-Windowed Video & Subtitle Encoders (2 blocks mỗi nhánh, hoàn toàn độc lập):**
  - Mỗi block gồm:
    - **Local Windowed Self-Attention (`win_size = 5`, `±2` clips) với Learned Relative Position Bias (`2*2+1 = 5` offsets)** — cài gọn bằng banded additive attention mask (`|i - j| > 2 → -1e4`, cộng `rel_bias[i - j + 2]`, chạy qua `F.scaled_dot_product_attention` siêu nhanh trên RTX 3060, `O(B*M*H*T*T)` với `T<=100` chỉ tốn ~12 MB fp16, KHÔNG cần custom chunk indexing phức tạp dễ bug!) + `AffineDropPath(scale_init=0.1)`.
    - **Cross-Modal Attention (`Q = video_clip`, `K, V = H_q`, masked by `q_mask`)** + `AffineDropPath(0.1)`.
    - **FFN (`384 → 1536 → 384`, GELU)** + `AffineDropPath(0.1)`.
  - Đảm bảo zero-mask đầu ra (`x = x * mask.unsqueeze(-1)`) sau mỗi block; khi video không có subtitle (`~has_s`), `safe_mask[:, 0] = True` chỉ dùng tạm trong attention rồi nhân `sm` về 0.
- **4. Query-Conditioned Sigmoid MoE Fusion + Missing-Modality Fallback:**
  - **NetVLAD Pooling** trên `H_q` (`K = 32` clusters, masked theo `q_mask` trước softmax assignment!) → `Dropout(0.1)` → `Linear(32*384 → 2)` → `torch.sigmoid` → `[w_v, w_s] ∈ (0, 1)^2` (không độc quyền, cho phép `vt` đạt `(0.9, 0.9)`!).
  - Fusion: `Z_raw = w_v * Z_v + w_s * Z_s`; thay vị trí `only_v = vm & ~sm` bằng `Z_v` và `only_s = ~vm & sm` bằng `Z_s`; `fus_mask = vm | sm`.
- **5. Shared Packed Localization & Lightweight Continuous Offset Head (`_PackedBoundaryOffsetHead`):**
  - **Packed 2-Layer Separate BiGRUs:**
    - `st_gru = nn.GRU(384, 192, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)`
    - `ed_gru = nn.GRU(384, 192, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)`
    - **BẮT BUỘC dùng `pack_padded_sequence(z, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)` → `pad_packed_sequence(..., total_length=T)`** để loại bỏ 100% nhiễu zero-padding ở chiều ngược!
    - *(Lưu ý kỹ thuật cho nhánh `sub` khi clip đầu có thể rỗng nhưng clip sau có chữ: `lengths_sub` lấy `last_valid_idx + 1` thay vì `sm.sum()` để không cắt cụt subtitle xuất hiện sau khoảng im lặng, và nhân `mask` sau khi unpack!)*
  - **ConvSE Scorers (tách riêng `st` và `ed`):** `Conv1d(384→128, k=5, pad=2, bias=False) → ReLU → Conv1d(128→1, k=1)` → `b_st, b_ed ∈ R^{B*M × T}` (masked `~mask → -1e4`).
  - **Lightweight Continuous Sub-Clip Offset Heads (chỉ chạy trên nhánh `fus`):**
    - `off_st = 0.75 * tanh(Conv1d(384→64→1, k=3, pad=1)(h_st))`
    - `off_ed = 0.75 * tanh(Conv1d(384→64→1, k=3, pad=1)(h_ed))`
    - *(Chú ý: truyền `h_st.detach()` và `h_ed.detach()`? **KHÔNG**, để gradient nhỏ `0.35 * L_off` đi qua `h_st, h_ed` giúp biên sắc nét hơn mà không phá `L_bnd`!)*

### 2.2. Hàm Mất mát Sạch (Clean Non-Conflicting Loss)
Với mỗi truy vấn $q$, $M = 1 + N_{\text{neg}} = 11$ video (1 dương ở vị trí `0`, 10 hard negative sạch từ `tvr_train_sub_vr_v3_bm25_negs.json`):
1. **Nhãn biên Round-Edge Chính xác (1-Hot, KHÔNG dùng soft Gaussian để giữ độ sắc `< 3s`!):**
   - $i_s^* = \text{clip}(\lfloor t_s^*/1.5 + 0.5 \rfloor, 0, L_0 - 1)$, $i_e^* = \text{clip}(\max(i_s^*, \lfloor t_e^*/1.5 - 0.5 \rfloor), 0, L_0 - 1)$.
   - Chỉ số phẳng trên $M \cdot T$ vị trí của video dương `m=0`: target chính là `i_s` và `i_e` (vì `m=0` nằm ở `0..T-1`!).
2. **Unified Shared-Norm Cross-Entropy (`L_bnd`):**
   - $\mathcal{L}_{\text{SN}}(b_{\text{st}}, b_{\text{ed}}) = \text{CE}(b_{\text{st}}^{\text{flat}}, i_s^*) + \text{CE}(b_{\text{ed}}^{\text{flat}}, i_e^*)$ (trên toàn bộ $M \cdot T$ vị trí).
   - Áp cho 3 nhánh (dùng `use_vis = type in ('v','vt')` và `use_sub = (type in ('t','vt')) and gt_sub_any` để không nhiễu chéo!):
     $$\mathcal{L}_{\text{bnd}} = \mathcal{L}_{\text{SN}}^{\text{fus}} + 0.5\,\mathcal{L}_{\text{SN}}^{\text{vis}} + 0.5\,\mathcal{L}_{\text{SN}}^{\text{sub}}$$
3. **Lightweight 3-Clip Neighborhood Continuous Offset Loss (`0.35 * L_off`):**
   - Tái sử dụng `compute_neighborhood_offset_loss` từ `model_vcmr_v3.py` (3-clip `±1` SmoothL1 + `< 4.5s` `1.5×` GIoU weight).
   - **Tổng hàm mất mát:** $\mathcal{L}_{\text{v4}} = \mathcal{L}_{\text{bnd}} + 0.35\,\mathcal{L}_{\text{off}}$. (Sạch 100%, không còn `L_span_sn`, `L_iou`, `L_vid` đánh nhau với `L_bnd`!)

### 2.3. Công thức Suy luận (Probabilistic DeMUL-Exact + Zero-Starvation `K_cand = 10 / 30 / 50`)
- Trên $K_{\text{cand}} \in \{10, 30, 50\}$ video ứng viên của truy vấn $q$:
  $$\log p_{\text{st}}(v, s) = \log \text{softmax}_{v, s}\big(b_{\text{st}}(v, s)\big), \qquad \log p_{\text{ed}}(v, e) = \log \text{softmax}_{v, e}\big(b_{\text{ed}}(v, e)\big)$$
  $$\log p_{\text{VR}}(v) = \log \text{softmax}_{v}\!\Big(\frac{s_{\text{VR}}(q, v)}{\tau_{\text{vr}}}\Big)$$
  $$\text{Score}(v, s, e) = \log p_{\text{st}}(v, s) + \log p_{\text{ed}}(v, e) + \alpha_{\text{vr}}\,\log p_{\text{VR}}(v), \qquad 1 \le e - s + 1 \le 36$$
  *(Lưu ý: với $\alpha_{\text{vr}} = 2.0, \tau_{\text{vr}} = 1.0, K_{\text{cand}} = 10$, công thức này **trùng khớp chính xác 100% về mặt toán học** với `DeMUL/inference.py#L301-L324` trong không gian log, đồng thời tổng quát hóa sang $K_{\text{cand}} \in \{10, 30, 50\}$ và $\tau_{\text{vr}}$ có thể sweep trên CPU từ raw cache!)*
- Tọa độ giây liên tục: `ts = clip(1.5*s + δ_st[v, s], 0, dur)`, `te = clip(max(ts + 0.25, 1.5*(e+1) + δ_ed[v, e]), 0, dur)`.
- Hậu xử lý: `zero_starvation_per_video_nms` (`per_video_top_m = 40`, per-video NMS `IoU > 0.7`, `per_video_max_keep = 15`, global sort Top-100, `force_diverse_video = False`) → chấm trực tiếp bằng `TVRetrieval/standalone_eval/eval.py` (`used_upstream=True`).
- **SVMR eval tích hợp ngay mỗi kỳ eval (hoặc cuối run):** tính trên GT video (`M = 1`), dùng đúng `log_softmax(b_st) + log_softmax(b_ed)` + continuous offsets + NMS `0.7` (`< 20s` GPU!).

---

## 3. Dự toán Phần cứng, Lịch Huấn luyện & Tiêu chí Bác bỏ (`tvr_dev`)

- **Cấu hình Train (`scripts/train_tvr_vcmr_v4.py`):**
  - `--n-neg 10 --batch-size 16 --long-batch-size 8 --grad-accum 2` (effective `BS = 32`, `M = 11` khớp DeMUL!), `lr = 1.5e-4`, `wd = 0.01`, cosine decay + 1 epoch warmup, `epochs = 12`, `eval_every = 2`, atomic checkpoint mỗi epoch (`src/videntra/runtime/checkpointing.py`).
  - **VRAM dự kiến:** `~2.2–2.9 GiB` (`< 4.0 GiB`, **bắt buộc smoke test `--max-steps 10` đo `nvidia-smi` trước!**; nếu `> 3.7 GiB`, hạ `--batch-size 12 --long-batch-size 6 --grad-accum 3`).
  - **Thời gian dự kiến:** Không còn 2D span head → `~10–14 phút/epoch × 12 epochs ≈ 2.2–2.6 giờ`.
- **Tiêu chí Đạt / Bác bỏ (`R3-H1` trên `tvr_dev`, `10.920`q / `2.184`v, cùng shortlist `ens_bm25`):**
  - **ĐẠT CỔNG DEV → LÊN FULL-TRAIN + FINAL `tvr_val`:**
    - `SVMR @0.5-r1 >= 46.5%` (vượt `v3` `41.96%` tới `>= +4.5 pp`) và `SVMR @0.7-r1 >= 27.5%` (vượt `v3` `24.96%` và vượt DeMUL `26.85%` ngay trên `tvr_dev`!).
    - `VCMR (Own VR ens_bm25)` `K=50`: `@0.5-r1 >= 15.0%`, `@0.7-r1 >= 9.2%`, `@0.7-r100 >= 46.5%` (`CI95_low > 0` qua `10.000×` paired cluster bootstrap theo `vid_name` so với `v3`!).
  - **BÁC BỎ nếu:** `SVMR @0.5-r1 < 44.5%` hoặc `VCMR @0.7-r1` không vượt `v3` (`7.65%`) ít nhất `+0.8 pp` (`CI95_low > 0`).

---

## 4. Đặc tả TDD Bắt buộc cho `@tvr-builder` (`tests/benchmarks/test_tvr_vcmr_v4.py`)

1. `test_local_windowed_attn_strictly_zeroes_outside_window`: với `win_size = 5` (`±2` clips), thay đổi feature ở vị trí `t = 9` không làm đổi output của `_LocalWindowSelfAttn` tại vị trí `t = 0` (`max_abs_diff == 0.0`).
2. `test_packed_bigru_invariant_to_trailing_padding`: chạy `_PackedBoundaryOffsetHead` với cùng video dài `L = 12` được pad tới `T = 20` vs pad tới `T = 60` phải cho ra `b_st[:, :12]`, `b_ed[:, :12]`, `delta_st[:, :12]`, `delta_ed[:, :12]` **trùng nhau chính xác** (`atol = 1e-4`), và kiểm tra `sub` có clip đầu rỗng + clip sau không rỗng (`last_valid_idx + 1`) không bị cắt cụt!
3. `test_netvlad_sigmoid_moe_masked_and_non_exclusive`: padding tokens trong `q_mask == False` không ảnh hưởng output NetVLAD, và `gate ∈ (0, 1)^2` không bị ép tổng bằng 1.
4. `test_vcmr_v4_clean_loss_and_modality_masking`: kiểm tra `L_v4 = L_bnd + 0.35 * L_off` hữu hạn, `type="v"` có `use_sub=False`, `type="t"` có `use_vis=False`, và gradient của `L_off` tới đủ 3 clip lân cận `[i_s-1, i_s, i_s+1]`.
5. `test_vcmr_v4_inference_logprob_matches_demul_product`: chứng minh xếp hạng `log_p_st + log_p_ed + 2.0 * log_p_vr` trùng khớp 100% với thứ tự `p_st * p_ed * (p_vr ** 2)` của `DeMUL/inference.py#L320-L324`, đồng thời hoạt động đúng với `max_pred_l = 36` và `zero_starvation_per_video_nms`.
6. `test_vcmr_v4_trainer_resume_and_zero_leakage`: `--resume-ckpt` lỗi phải raise exception cứng; `train_select100_top2000` / `tvr_val` bị từ chối khi chưa có `--allow-locked-val` + 64-char lock SHA.
