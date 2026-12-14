# Đánh Giá Đóng Góp Khoa Học & Khả Năng Phát Triển Paper (Novelty Assessment)

Tài liệu phân tách minh bạch giữa thành phần có sẵn / tái triển khai / tích hợp kỹ thuật và đóng góp thuật toán được xác minh thực nghiệm, hướng tới bản thảo bài báo cho địa chỉ nghiên cứu đa phương thức.

## 1. Phân loại Trung thực Thành phần Hệ thống

| Thành phần trong VIDENTRA (Phiên bản 2026-12-14) | Phân loại Khoa học | Căn cứ / Tài liệu Gốc |
|---|---|---|
| Backbone nhúng (`SigLIP2-SO400M`, `PE-Core-bigG/L`, `ViT5`, `Opus-MT`, `LightGBM`) | **Existing Pretrained / Tooling** | Meta PE-Core, Google SigLIP2, Helsinki-NLP, Microsoft LightGBM |
| `CrossModalVPGTransformer` cơ sở (`v4/rl`: Axial `K×M` DETR, PR-DETR prior, CCL, Motion Tokens, GIRL-RL) | **Reimplementation / Baseline V4** | Triển khai trước Phase 0 của phiên làm việc này (`vpg_sota_v4/rl`) |
| Sửa lỗi `P0-01..P0-08` (Fixed-pool literal verify, raw-logit Platt, 2-stage OOF, directional DP, single-source evaluator, provenance fingerprint) | **Engineering Correctness & Experimental Rigor** | Khắc phục các lỗi triển khai phát hiện bởi Audit 14/12/2026 |
| **Multi-Hypothesis VPG (`inside_probs` CC + boundary mode pairs + seed spans) + Unbalanced Sinkhorn OT có Dustbin** | **Novel Adaptation + Empirically Validated** | Kết hợp đầu ra foreground DETR với Partial/Unbalanced OT (`ot_span` + `ot_mass_ratio`) làm tăng oracle `tIoU>=0.5` từ `33.3% -> 51.2%` (`Tune`) và `71.8% -> 90.0%` (`train_clean`) |
| **Ngân sách Tái định vị Theo Khối Bất Định (`uncertainty_mass`) + VPG v5 (`compute_strict_disjoint_order_loss` + `compute_boundary_focal_distribution_loss` + `K>=4` boost)** | **Original Algorithmic Contribution + Empirically Validated** | Phối hợp phạt tách rời không chồng lấn bảo toàn `simultaneous`, Focal KL trên biên liên tục, và tái định vị OT có điều kiện bất định -> nâng `Strict FC@1` **`8.00% -> 12.50%`** (`+4.50 pp`, `CI95 = [+1.50, +8.00]`), `PE@0.5` **`+2.41 pp`**, mở khóa `K>=6` từ `0% -> 6.06%` |
| **Structure-Preserving VI→EN Clause Translation với Sentinel Số Học & Bảo vệ Mệnh đề 1 Từ** | **Novel Engineering / Algorithmic Adaptation** | Giữ nguyên ngữ nghĩa quan hệ + literal tiếng Việt trước seq2seq MT: nhất quán Metamorphic `K` tăng **`16.67% -> 100.00%`** (Dev) và **`50.00% -> 87.50%`** (tập Độc lập 192q) |
| **Tách Tầng Xác Minh Literal + Hiệu Chuẩn OOF Z-Standardized Bất Định** | **Adaptation + Validated Fix** | Loại nhiễu từ vựng hiếm khỏi OOD trực quan + chuẩn hóa z-score mỗi fold CV: giảm từ chối nhầm `48.33% -> 0.00%` (`AUROC = 0.9991`, `ECE = 0.0398`) |
| **Góc nhìn Phản biện — Thành phần KHÔNG hiệu quả** | **Negative Empirically Validated Finding** | (1) Post-hoc tabular LightGBM 1D khó tự vượt neural decoder khi thiếu neo (`corrupt > fixed`); (2) Cưỡng bức phạt chồng lấn cứng tại DP hậu kỳ làm giảm mạnh `FC@1` (`29.5% -> 23.5%`) |

---

## 2. Khung Bài Toán Đề Xuất (Working Paper Formulation)

**Working Title:** *VIDENTRA: Uncertainty-Guided Adaptive Re-Localization and Strict-Order Focal Grounding for Multi-Event Video Retrieval on Commodity GPUs*

### Ký hiệu & Hàm Mục tiêu
Cho video $V$ có $M$ khung hình tại các mốc PTS tăng dần $\tau = (\tau_1, \dots, \tau_M) \in [0, 1]^M$ và truy vấn gồm $K$ mệnh đề sự kiện có quan hệ liền kề $\mathcal{E} = \{(c_k, r_k)\}_{k=1}^K$ với $r_k \in \{\text{start}, \text{before}, \text{after}, \text{simultaneous}, \text{unknown}\}$:

1. **Huấn luyện End-to-End (`VPG v5`) với Ràng buộc Tách Rời Bảo Toàn Đồng Thời & Focal Biên:**
   $$\mathcal{L}_{\text{V5}} = \mathcal{L}_{\text{base}}(\hat{B}, B^*) + \lambda_{\text{strict}} \mathcal{L}_{\text{strict}}(\hat{B}, B^*, r) + \lambda_{\text{focal}} \mathcal{L}_{\text{focal}}(p_s, p_e, B^*, \tau)$$
   với:
   $$\mathcal{L}_{\text{strict}} = \frac{1}{|\mathcal{P}_{\text{disj}}|} \sum_{(k-1,k)\in\mathcal{P}_{\text{disj}}} \max\big(0,\, \hat{e}_{k-1} - \hat{s}_k\big), \quad \mathcal{P}_{\text{disj}} = \{k : e^*_{k-1} \le s^*_k + \epsilon \;\wedge\; r_k \notin \{\text{simultaneous}, \text{after}\}\}$$
   và trọng số hội tụ biên:
   $$\mathcal{L}_{\text{focal}} = \frac{1}{2K}\sum_{k=1}^K \sum_{b \in \{s, e\}} \Big(0.2 + 0.8\big(1 - \sum_m \min(q^{(b)}_{k,m}, p^{(b)}_{k,m})\big)^\gamma\Big)\, D_{\mathrm{KL}}\big(q^{(b)}_k \,\|\, p^{(b)}_k\big)$$

2. **Tái Định Vị Chọn Lọc Đa Giả Thuyết dưới Ngân Sách Khối Bất Định:**
   - Gọi $\hat{u}_k = \sigma(a \cdot z^{\text{raw}}_k + b)$ là xác suất bất định đã hiệu chuẩn (Stage-1 LightGBM + raw-margin Platt).
   - Chọn tập sự kiện cần tinh chỉnh $\mathcal{S} \subseteq \{1..K\}$ theo thứ tự giảm dần $\hat{u}_k \ge \theta_u$ đến khi tổng khối bất định $\sum_{k\in\mathcal{S}} \hat{u}_k \ge M_{\text{mass}}$ (tối đa $B_{\max}$ sự kiện).
   - Sinh tập ứng viên đa nguồn $\mathcal{C}_k = \{\hat{B}_k\} \cup \mathcal{C}^{\text{seed}}_k \cup \mathcal{C}^{\text{mode}}_k \cup \mathcal{C}^{\text{inside}}_k \cup \mathcal{C}^{\text{OT}}_k$, trong đó $\mathcal{C}^{\text{OT}}_k$ giải bài toán *Unbalanced Sinkhorn OT* giữa $K$ mệnh đề và $M$ khung hình có hàng nền *dustbin*.
   - Giải chuỗi cực đại hóa bằng quy hoạch động bậc nhất $O(K |\mathcal{C}|^2)$ bảo toàn đúng quan hệ `before` / `after` / `simultaneous` / `unknown`.

### Độ phức tạp Thời gian & Bộ nhớ
- **Thời gian Inference mỗi video ứng viên:** $\mathcal{O}(L (K + M)^2 d)$ cho Axial Decoder + $\mathcal{O}(n_{\text{OT}} K M)$ cho Sinkhorn OT + $\mathcal{O}(K |\mathcal{C}|^2)$ cho Chain DP. Trên RTX 3060 6GB (`M=48/128`, `K<=12`, `C<=24`), tổng P50 đạt **`349.8 ms`** (chỉ VPG v5) và **`477.8 ms`** (VPG v5 + OT), đỉnh VRAM phục vụ chỉ **`527.4 MiB`**.
- **Bộ nhớ Huấn luyện:** Bucket float16 trên RAM kết hợp AMP bfloat16 giữ peak GPU ở **`1,116.25 MiB`** khi huấn luyện trên `9,207` chuỗi đa sự kiện.

---

## 3. Tính Sẵn Sàng Cho Paper & Khoảng Trống Còn Lại
- **Điểm mạnh sẵn sàng công bố:** Giao thức Zero-Leakage 3 phân vùng chặt chẽ, chứng minh độc lập bằng đối chứng kiểm soát (`G0..G4` và `R0..R9`), tìm thấy cơ chế giải thích tại sao hậu kỳ LightGBM gặp trần đặc trưng trong khi kết hợp Neural `Strict Disjoint + Boundary Focal` và `Sinkhorn OT` mang lại cải thiện có ý nghĩa thống kê trên `Strict FC@1` (`+4.50 pp`, `CI95 = [+1.50, +8.00]`) và mở khóa chuỗi `K>=6` (`0% -> 6.06%`).
- **Khoảng trống cần hoàn tất trước khi nộp bài báo:**
  1. **Mở khóa & kiểm chứng single-shot `Valid-Confirm` (400q) và cuối cùng `Test` / `fresh_test`** (hiện đang đóng đúng giao thức theo yêu cầu).
  2. **Chạy GIRL-RL với Strict-Order Reward** trên nền `VPG v5` để thu hẹp khoảng trễ `K=3` (`48.8% -> 47.7%`) và đẩy `FC@1` vượt mốc `35%`.
  3. **Đối chứng trên tập gallery lớn toàn corpus ActivityNet (`~4,917` video)** và chạy thêm đa seed / cross-dataset trên Charades-STA hoặc QVHighlights nếu hướng tới hội nghị hạng A* (`CVPR`/`ICCV`/`ACM MM`).
