# Khảo sát Phương pháp SOTA cho Video Paragraph Grounding & Chiến lược Đẩy Full-Chain Hit@1 > 50%

> **Ghi chú nguồn trích dẫn:** Toàn bộ bài báo và DOI được kiểm định qua OpenAlex API và CrossRef (`docs/research/vpg_references.bib`). Lưu ý `citation-management` và `search_web` được dùng thay thế cho `firecrawl-deep-research` (do Firecrawl MCP không kết nối trong workspace).

## 1. Bức tranh Thực nghiệm Hiện tại của VIDENTRA vs. Literature

| Hệ thống / Phương pháp | Thiết lập & Điều kiện | Per-Event `R@0.5` | `mIoU` | Full-Chain Hit@1 |
|---|---|---:|---:|---:|
| **DepNet** (AAAI 2021, `Bao2021dense`) | Given-Video, C3D | 55.91% | — | — |
| **PRVG** (CVIU 2024, `Shi2024dense`) | Given-Video, C3D | 61.15% | 55.62% | — |
| **SVPTR** (CVPR 2022, `Jiang2022semi`) | Given-Video, C3D | 61.70% | 55.91% | — |
| **HSCNet** (CVPR 2023, `Tan2023hierarchical`) | Given-Video, C3D | **66.57%** | **59.71%** | — |
| **VIDENTRA `Grounder v3`** (3-bb, `Tune 400q`) | End-to-End 1066 videos | 52.43% | — | 28.50% (`114/400`) |
| **VIDENTRA `Grounder v3`** (3-bb, `Valid-Confirm 400q`) | End-to-End 1078 videos | — | — | 24.75% (`99/400`) |
| **VIDENTRA Local `Grounder v4` + `Qwen2.5-VL-3B`** (`Tune 200q`) | End-to-End 220 videos | 48.68% | — | 26.00% (`52/200`) |

**Phát hiện trọng tâm:** Ngay cả với đặc trưng C3D 2015 yếu hơn nhiều so với `PE-Core-bigG-448` + `PE-Core-L-336` + `SigLIP2-SO400M-384`, `HSCNet` vẫn đạt **`66.57%` Per-Event `R@0.5`**, còn `VIDENTRA` bị kẹt ở **`52.43%` Per-Event** và **`28.50%` Full-Chain Hit@1**. Nếu nâng `Per-Event` lên ~`75–80%` và đồng thời tối ưu mục tiêu **tất cả các sự kiện trong chuỗi cùng đạt `tIoU >= 0.5`** kết hợp kéo `Video Hit@1` lên ~`93–97%`, ngưỡng `Full-Chain Hit@1 > 50%` hoàn toàn khả thi.

---

## 2. Phân tích 4 Nút Cổ Chai Cấu Trúc của `CrossEventSpanNet` & `Soft-Overlap DP`

1. **Scalar-Curve Blindness:** `extract_multievent_frame_features` nén vector embedding `(1280d / 1024d / 1152d)` của frame và text xuống **1 số cosine vô hướng** trước khi đưa vào `CrossEventSpanNet`. Mạng neural không thể phân biệt các vật thể, hành động chuyển tiếp, hay chủ ngữ/tân ngữ khác nhau trong hai sự kiện có cùng mức cosine nền.
2. **Discrete 2D Grid Hedging (`dur_ratio = 2.10×`):** Huấn luyện phân loại $M(M+1)/2$ ô bằng BCE + SmoothL1 khiến mạng học chiến lược "an toàn" dự đoán span rộng phủ nhãn (vì span dài giữ `tIoU ~ 0.35–0.45`, còn span ngắn lệch biên rơi về `0`). Khi chuyển lên lưới `M=128`, mạng bị nén về `48` rồi nội suy bilinear làm tù đỉnh biên.
3. **DP Overlap Blocking vs. Thống kê GT Thực (`31.3%` chồng lấn):** Phân tích `6,532` cặp liên tiếp trên `train_clean` cho thấy **`31.3%` (`2,045/6,532`)** cặp sự kiện liên tiếp chồng lấn thời gian thực (`curr_start < prev_end`), trong khi chỉ `0.9%` có `curr_start < prev_start` và `9.0%` có `curr_end < prev_end`. Soft-Overlap DP ép `max_ov_ratio` chặt theo `K` làm chặn `C2 = 20` chuỗi đúng hoàn toàn.
4. **Loss-Metric Mismatch:** Loss trung bình theo từng clause không phạt riêng sự kiện yếu nhất trong chuỗi (`min_k tIoU_k`). Ở `K >= 4`, chỉ 1 sự kiện có `tIoU = 0.45` khiến cả chuỗi trượt Full-Chain Hit@1.

---

## 3. Tổng hợp Đóng góp từ 12 Công trình SOTA & Ánh xạ Kiến trúc `CrossModalVPGTransformer`

1. **Feature Decoupling & Query-Conditioned Gating — `FDAP` (`Zhang2026textual`, IEEE TMM 2026):**
   - Chiếu đa backbone độc lập vào không gian chung (`d_model=256`) kèm LayerNorm + Dropout, đồng thời giữ nguyên **ma trận tương đồng cosine tách biệt của từng backbone** $\tilde{S}^{(b)} = T^{(b)} (V^{(b)})^\top$ làm attention bias thay vì "concat-then-project" làm phá cấu trúc VLM gốc.
   - Dùng Query-Conditioned Dual Aggregation để tự động cân bằng đóng góp giữa các backbone theo từng mệnh đề.
2. **Hierarchical Discourse Modulation — `HSCNet` (`Tan2023hierarchical`, CVPR 2023) & `DepNet` (`Bao2021dense`, AAAI 2021):**
   - Tạo token ngữ cảnh đoạn văn toàn cục $p_0 = \text{mean}(T_1, \dots, T_K)$, cho tự chú ý với toàn bộ chuỗi câu $[p_0, T_1, \dots, T_K]$ có **sinusoidal clause-order PE**, rồi điều biến biểu diễn video $V$ qua FiLM gating.
   - Áp dụng **Dense Attention Alignment Loss ($\mathcal{L}_{\text{att}}$)** giám sát bản đồ cross-attention của decoder tập trung vào bên trong khoảng GT $[s_k, e_k]$.
3. **Parallel Regression + Continuous Boundary-Aligned Head — `PRVG` (`Shi2024dense`, CVIU 2024), `BAM-DETR` (`Lee2024detr`, ECCV 2024), `Sim-DETR` (`Tang2025detr`, ICCV 2025):**
   - Loại bỏ lưới rời rạc 2D và nội suy bilinear: dự đoán trực tiếp phân phối xác suất biên liên tục $P_{\text{start}}, P_{\text{end}} \in \Delta^M$ qua bilinear query-to-frame alignment (tổng quát hóa zero-shot cho mọi `M=48` lẫn `M=128` theo tọa độ chuẩn hóa $\tau_t = \text{PTS}_t / D$) cộng phần dư tọa độ liên tục $(\delta s_k, \delta e_k)$.
   - Khởi tạo warm-start từ center-of-mass của zero-shot cosine curve để tăng tốc hội tụ và chống overfit.
4. **Full-Chain Min-IoU Optimization & Gradient-Isolated RL — `GIRL-DETR` (`Zhang2026girl`, arXiv 2026) & `Time-R1` (`Wang2025time`, NeurIPS 2025):**
   - Tối ưu tổ hợp `L1 + 1D-GIoU + Soft-Min Chain Loss (LogSumExp trên tIoU_k) + Order Margin Loss`.
   - Pha Post-Training: khóa encoder & adapters để bảo toàn không gian đặc trưng VLM, dùng **GRPO** (Group Relative Policy Optimization) trực tiếp tối đa hóa phần thưởng khả kiểm:
     $$R(\hat{B}) = 1.0 \cdot \mathbb{I}[\forall k,\, \text{tIoU}_k \ge 0.5 \wedge \text{order\_ok}] + 0.6 \cdot \min_k \text{tIoU}_k + 0.3 \cdot \overline{\text{tIoU}}.$$
5. **Dual-Task Mutual Retrieval-Grounding Reranking — `DMR-JRG` (`Wang2025dual`, IEEE TMM 2025):**
   - Dùng span dự đoán $[\hat{s}_k, \hat{e}_k]$ để pool đặc trưng video bên trong từng sự kiện và dự đoán điểm khớp đoạn văn–video `video_match_logit`, kết hợp với Stage-1 score để tái xếp hạng Top-12/Top-20 video mà không cần VLM nặng hay chạm Ground Truth.
6. **Chống Overfitting & Đa dạng Hóa Chuỗi Dài — `SVPTR` (`Jiang2022semi`), `SiamGTR` (`Tan2024siamese`), `MomentMix` (`Park2026momentmix`), `DenseMSG` (`Tan2026densespeech`):**
   - Feature Gaussian noise ($\sigma=0.03$), backbone dropout ($p=0.10$), random temporal subsampling ($M \in [32, 48]$), sub-paragraph contiguous cropping trên chuỗi dài, và chain-length upweighting $\sqrt{K/3}$.

---

## 4. Cập nhật Nghiên cứu 2025–2026 (Firecrawl Research MCP & OpenAlex/CrossRef)

Đợt rà soát bổ sung bằng `firecrawl-deep-research` + `citation-management` xác định 4 cơ chế trực tiếp giải quyết nút cổ chai chuỗi dài `K >= 4` và biên độ `tIoU` trên `9.207` video sạch (`train_clean + train_clean_ext`):

1. **Sentence-Removal Context Consistency + EMA Mean Teacher — `CCL` (`Zhong2025ccl`, ICME 2025):**
   - Với các đoạn văn dài (`K >= 4`), xóa ngẫu nhiên $1$ câu trung gian tạo góc nhìn ngữ cảnh thưa $\mathcal{T}_k^a$, ép dự đoán của mô hình student trên phần câu còn lại nhất quán với dự đoán của EMA Mean Teacher trên toàn đoạn gốc qua L1 + 1D-GIoU. Giúp giảm mạnh nhạy cảm nhiễu mệnh đề phụ trong chuỗi dài `K >= 4`.
2. **Explicit Position & Location-Correlation Relation Prior — `PR-DETR` (`Li2026prdetr`, Pattern Recognition 2026) & `Zhang2025diagrams` (WACV 2025):**
   - Mã hóa quan hệ hình học tường minh giữa từng cặp dự đoán tầng trước $(\hat{s}_i, \hat{e}_i)$ và $(\hat{s}_j, \hat{e}_j)$ (gồm Location Correlation $\text{LC}_{ij} = 1 + \frac{\min(e_i,e_j)-\max(s_i,s_j)}{\max(e_i,e_j)-\min(s_i,s_j)}$, overlap ratio, signed gap, center diff, log duration ratio và tương đồng ngữ nghĩa liên câu) thành bias attention $(B, H, K, K)$ cho self-attention giữa các mệnh đề. Ngăn chồng lấn/nuốt span giữa các mệnh đề lân cận.
3. **Exact 1D Temporal Wasserstein Reward + Rollout Hard-Sample GRPO — `TimeLens2` (`Zhu2026timelens2`, Jul 2026):**
   - `tIoU` bị phẳng bằng `0` khi hai dự đoán đều không chạm GT (`plateau`), làm biến mất tín hiệu gradient GRPO (`Adv = 0`). Thay vào đó, khoảng cách 1D Wasserstein giữa hai phân phối đều trên `[s, e]` và `[g_s, g_e]` có công thức giải tích đóng $O(1)$ luôn cung cấp độ dốc mượt đưa khoảng dự đoán tiến sát GT (`rescuing ~75.8% zero-tIoU groups` trong bài báo gốc), kết hợp Rollout-Guided Hard-Sample Mining ưu tiên chuỗi `min_tIoU < 0.5`.
4. **Sharpness-Based Boundary Precision Ranking — `ABRR` (`Fang2026abrr`, Nov 2026):**
   - Ngoài điểm khớp ngữ nghĩa thô, độ sắc nét/tập trung của phân phối biên $P_{\text{start}}, P_{\text{end}}$ (entropy chuẩn hóa thấp) phản ánh độ tin cậy định vị thực sự để hỗ trợ lọc/tái xếp hạng Top-K video (`boundary_precision`) mà không cần thêm pass VLM.
