# Thiết Kế Nghiên Cứu: Tái Định Vị Thời Gian Chọn Lọc Theo Độ Bất Định Cho Truy Hồi & Định Vị Chuỗi Sự Kiện

> **Tên phương pháp nghiên cứu:** *Uncertainty-Guided Selective Temporal Re-localization & Multi-Candidate Chain Decoding*  
> **Triển khai chính thức:** [`src/videntra/localization/selective_relocalization.py`](../../src/videntra/localization/selective_relocalization.py), [`src/videntra/localization/vpg_transformer.py`](../../src/videntra/localization/vpg_transformer.py), [`scripts/train_selective_relocalization_models.py`](../../scripts/train_selective_relocalization_models.py)  
> **Zero Leakage:** Mọi tham số học được (`uncertainty_lgbm.txt`, `candidate_tiou_lgbm.txt`, Platt scaler, `vpg_v4_center_short`) huấn luyện tuyệt đối chỉ trên `train_clean` (`2,400` captions). Mọi đánh giá ablation chỉ chạy trên `Tune 200q` (`seed=20261213`); `Valid-Confirm`, `Test`, `fresh_test` giữ niêm phong 100%.

---

## 1. Động Lực Từ Phân Tích Nguyên Nhân Gốc (`Tune 200q`)

Phân tích hậu suy luận ([`docs/audit/root_cause_analysis_20261213.md`](../audit/root_cause_analysis_20261213.md)) trên baseline `audit_20261213` cho thấy:
1. **Điểm nghẽn nằm ở tầng định vị chuỗi sau khi đã tìm đúng video:** `125/142` (`88.0%`, `auto`) ca thất bại nằm trên video Top-1 đúng (`VH@1 = 91.50%`, `FC@1 = 29.00%`).
2. **Trần hình học của hiệu chỉnh độ dài quanh tâm cũ chỉ là `41.5%`:** Trong `317` sự kiện trượt (`auto`), `237` (`74.8%`) dài gấp `>2×` GT nhưng `195/317` (`61.5%`) đồng thời bị **lệch tâm ra ngoài GT**. Do đó co giãn đơn thuần quanh tâm cố định chỉ đạt trần oracle `83/200 (41.5%)`, trong khi tái định vị tâm đạt `182/200 (91.0%)`.
3. **Thất bại tập trung vào 1–2 sự kiện yếu trong chuỗi dài:** Có `48` chuỗi chỉ trượt đúng `1` sự kiện (`weak1_oracle = 53.0%`) và `31` chuỗi trượt `2` sự kiện (`weak2_oracle = 68.5%`). Đặc biệt vị trí `middle` chỉ đạt `50.5%` và tương quan `t_center` vs `k/(K-1)` của model (`r = 0.9236`) vượt GT (`0.8851`) — dấu hiệu của **temporal position bias**.

---

## 2. Kiến Trúc Thuật Toán 4 Pha

```
Video Shortlist Top-N + 48f/128f VPG Spans (base_spans, seed_spans, P_start, P_end)
   │
   ▼
[1] Event Uncertainty Estimator (15 đặc trưng không GT)
   │  └─ Calibrated LightGBM P(tIoU < 0.5) [Tune AUROC = 0.7949, Prec@Top1 = 55.19%]
   ▼
[2] Chọn tối đa Top-1..2 sự kiện bất định cao nhất (vượt uncertainty_thresh)
   │
   ▼
[3] PTS-Voronoi Candidate Generator + Asymmetric Boundary Refinement
   │  ├─ Không dùng timestamp × FPS; dùng PTS × time_base & _voronoi_frame_edges
   │  ├─ Đa đỉnh cosine toàn cục + change-point L2 của frame embeddings
   │  └─ Mở rộng biên trái/phải bất đối xứng quanh từng đỉnh ứng viên
   │     [Reachability trên Tune: 653/808 (80.82%), cứu 162/317 (51.10%) sự kiện trượt]
   ▼
[4] Candidate Quality Predictor (LightGBM 19d, OOF r=0.7736) + Chain Consistency DP
      ├─ Giữ phương án cũ nếu chênh lệch < delta_accept hoặc giảm điểm chất lượng
      └─ DP O(K·C²) bảo toàn before / after / simultaneous / unknown (không ép rời cặp đồng thời)
```

### 2.1. Ước Lượng Độ Bất Định Từng Sự Kiện (`EventUncertaintyEstimator`)
Vector `15` đặc trưng [`UNCERTAINTY_FEATURE_NAMES`](../../src/videntra/localization/selective_relocalization.py) gồm:
- `seed_disagreement`, `start_std`, `end_std`, `center_std` (từ `seed_spans` của ensemble 3 seeds `42/102/202`),
- `start_entropy`, `end_entropy` (Shannon entropy chuẩn hóa trên `p_start_global`, `p_end_global`),
- `z_peak`, `peak_margin_12`, `backbone_std` (độ sắc nét đỉnh và bất đồng giữa 3 backbones `PE-bigG` / `PE-L` / `SigLIP2-SO400M`),
- `rel_dur`, `dur_vs_uniform` (`(e-s) / (D/K)`), `local_contrast` (trong khoảng vs ngoài khoảng),
- `neighbor_overlap_conflict`, `is_middle_event`, `rel_center_pos`.

Ba chế độ đã so sánh trên `Tune 200q` (`808` sự kiện thuộc Top-1 video đúng, receipt [`work/experiments/phase4_uncertainty_20261213/uncertainty_eval.json`](../../work/experiments/phase4_uncertainty_20261213/uncertainty_eval.json)):

| Phương pháp ước lượng bất định | AUROC | AUPRC | Prec@Top1 / chuỗi | Prec@Top2 / chuỗi | Miss Recall @40% Budget |
|---|---:|---:|---:|---:|---:|
| Rule-based Uncertainty Heuristic | 0.7474 | 0.7106 | 49.18% | 43.17% | 64.35% |
| Training-free Standardized Z-Score | 0.7438 | 0.6845 | 45.36% | 43.44% | 61.51% |
| Calibrated LightGBM Failure Predictor (`train_clean`) | **0.7949** | **0.7539** | **55.19%** | **45.90%** | **67.19%** |

### 2.2. Sinh Ứng Viên Đa Đỉnh Trên Lưới PTS & Điểm Biên Bất Đối Xứng
- Dùng `_voronoi_frame_edges(timestamps_sec, duration_sec)` chuyển khoảng PTS sang chỉ số khung thực; không bao giờ nội suy bằng `timestamp * FPS`.
- Tính `jumps = ||f_{t} - f_{t-1}||_2` chuẩn hóa làm bằng chứng change-point cục bộ.
- Sinh bốn nhóm ứng viên độc lập cho từng ablation:
  1. `duration_only`: giữ nguyên tâm gốc, co tỷ lệ về 35%–100%.
  2. `center_reloc`: tìm đỉnh `dense_curve` trên toàn video / hành lang quan hệ, gắn cửa sổ đối xứng ±duration.
  3. `asymmetric_boundary`: quét hai phía trái/phải từ đỉnh theo ngưỡng `z_curve` + nhảy change-point, dừng riêng từng biên khi bằng chứng đứt gãy.
  4. `full_selective`: kết hợp tái định vị đa đỉnh toàn cục + tinh chỉnh biên bất đối xứng + ứng viên gốc (`anchor`).
- Bộ dự đoán chất lượng `CandidateSpanQualityScorer` (`learned_lgbm` 19 đặc trưng, huấn luyện `100,025` span / `2,223` nhóm `train_clean`) đạt **OOF RMSE = `0.1649`**, **OOF Pearson `r = 0.7736`**.

### 2.3. Huấn Luyện Sạch Center + Short-Event VPG (`vpg_v4_center_short`)
Bổ sung `compute_center_regression_loss` (`--center-loss-weight 0.35`) và `compute_short_event_boundary_iou_loss` (`--short-iou-weight 0.25`) vào `CrossModalVPGTransformer` ([`vpg_transformer.py`](../../src/videntra/localization/vpg_transformer.py)), khởi tạo từ `vpg_sota_v4/rl`, train `8` epochs × `3` seeds (`42, 102, 202`) trên `train_clean` với `peak VRAM = 1,841.15 MiB`.

---

## 3. Kết Quả Thực Nghiệm & Bài Học Khoa Học (`benchmark/ablation_report_20261213.json`)

| Phương pháp | VH@1 | FC@1 | Strict FC@1 | PE tIoU>=0.5 | K>=6 FC@1 | ΔFC@1 vs Baseline (CI95) | P50 (ms) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Chuỗi VPG 3-Backbone Chuẩn (Baseline Đông Cứng) | 90.50% | **29.00%** | 8.00% | 55.81% | 0.00% | Baseline | 699.4 | 527.4 |
| Hiệu chỉnh độ dài đơn thuần trên 3-Backbone VPG | 90.50% | 24.50% | 9.00% | 52.70% | 0.00% | -4.50pp [-8.00, -1.50] | 719.0 | 527.4 |
| Tái định vị tâm sự kiện (Center Re-localization) | 91.00% | 22.50% | 8.00% | 53.85% | 0.00% | -6.50pp [-10.00, -3.50] | 723.6 | 528.5 |
| Tinh chỉnh biên bất đối xứng (Asymmetric Boundary Refinement) | **92.00%** | 26.50% | **9.00%** | 55.35% | 0.00% | -2.50pp [-5.00, +0.00] | 718.2 | 528.5 |
| Chọn lọc sự kiện theo độ bất định đã hiệu chuẩn | 90.50% | 15.50% | 3.00% | 50.75% | 0.00% | -13.50pp [-19.50, -8.00] | 795.8 | 528.5 |
| Tái định vị chọn lọc với bộ chấm điểm tIoU (LightGBM) | 91.50% | 28.50% | 8.00% | 56.73% | **3.03%** | -0.50pp [-3.00, +2.00] | 799.8 | 528.5 |
| Giải mã chuỗi đa ứng viên DP (Multi-Candidate Chain DP) | 91.00% | **29.00%** | 8.00% | 56.39% | 0.00% | +0.00pp [+0.00, +0.00] | 807.2 | 528.5 |
| VPG 3-Backbone huấn luyện bù tâm và sự kiện ngắn (`train_clean`) | 91.00% | 28.00% | 7.50% | **57.08%** | 0.00% | -1.00pp [-3.50, +1.50] | 701.5 | 528.5 |
| Tổ hợp tốt nhất (Giải mã chuỗi đa ứng viên DP) | 91.00% | **29.00%** | 8.00% | 56.39% | 0.00% | +0.00pp [+0.00, +0.00] | 817.0 | 528.5 |
| Kiểm chứng mã hóa trực tuyến (Forced Online SigLIP2 + DP) | 89.50% | 28.00% | 7.50% | 50.86% | **3.03%** | -1.00pp [-5.00, +3.00] | 1637.5 | 510.8 |

### Phân Tích Các Phát Hiện Âm & Dương
1. **Tại sao các phương pháp `training_free` hậu xử lý thất bại trên `FC@1`?** Các hàm cosine frame-text đơn lẻ rất nhiễu (cũng lý giải `dense128_zpeak` ở Phase 3 không phân tách mạnh bằng `seed_consensus`). Khi bộ chấm `training_free` thay thế span đã chuẩn hóa bởi VPG Transformer dựa trên chênh lệch cosine thô (`delta_accept = 0.03–0.05`), nó phá hủy các span biên đúng (`-13.50pp` ở `A4`, `+6/-33`).
2. **Giá trị của bộ chấm chất lượng LightGBM (`CandidateSpanQualityScorer`):** Đưa `FC@1` hồi phục **`+13.00 pp`** (`15.50% → 28.50%`), tăng `VH@1` lên `91.50%`, `PE@0.5` lên `56.73%`, và lần đầu tiên phá mốc `0/33` ở **`K >= 6` (`1/33 = 3.03%`)** ở cả chế độ `auto` và `online` (`1/33 = 3.03%`).
3. **Vai trò của Multi-Candidate Chain DP:** Chặn sạch mọi ca sụp chuỗi do đổi span sai (`+0/-0` so với baseline, giữ `29.00% FC@1`, nâng `VH@1` lên `91.00%`, `PE@0.5` lên `56.39%`), nhưng đồng thời khử luôn ca `K>=6` do ngưỡng chuyển đổi bảo thủ.
4. **Quyết định thăng hạng (Phase 10 Gate):** Chưa phương án nào đạt `CI95_low > 0` cho `FC@1`. Do đó **giữ nguyên `vpg_sota_v4/rl` mặc định** (`selective_reloc_config=None`), giữ toàn bộ module mới ở chế độ opt-in minh bạch để tiếp tục nghiên cứu bước tiếp theo (kết hợp feature-map `dense128` 2D end-to-end hoặc cross-attention decoder trên toàn lưới `128f` cho chuỗi `K>=4`).
