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
---

## 5. Systematic Literature Review & Extraction Matrix (Phase 2, 2026-12-06)

> **Quy tắc liêm chính khoa học:** Mọi tên bài báo, tác giả, địa điểm công bố, URL và điểm benchmark đều lấy từ bài báo gốc hoặc kết quả tái hiện có kiểm chứng trong repo (`Not Reported` / `N/A` nếu chưa xác minh hoặc không công bố — tuyệt đối không suy đoán).

### 5.1. Ma trận Trích xuất Toàn diện theo 5 Nhóm Nghiên cứu (Categories A–E)

#### Nhóm A — Video-Text Retrieval & Vision-Language Backbones

| Hệ thống | Tác giả & Địa điểm / Ngày | URL Paper / Repo | License | Task & Kiến trúc | Backbone | Eval Split / Gallery / Metrics & Published Scores | VRAM / Hardware / Reproducibility | Khả năng áp dụng & Giới hạn với VIDENTRA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CLIP4Clip** | Luo et al., *Neurocomputing* 508 (2022) | [arXiv:2104.08860](https://arxiv.org/abs/2104.08860) · [ArrowLuo/CLIP4Clip](https://github.com/ArrowLuo/CLIP4Clip) | MIT *(repo)* | Paragraph/Clip-to-Video Retrieval; mean/seqTransf/tight similarity over CLIP frames | CLIP ViT-B/32 | ActivityNet `val_1` (~4,917 vids), FT: `R@1 = 40.5–43.1%`, `R@5 = 70.5–73.4%`, `R@10 = 81.2%`, `MedR = 2.0` | Not Reported for 6GB; reproducible public checkpoints | Baseline Tier A chuẩn khi benchmark đủ `val_1`; không hỗ trợ temporal grounding đa sự kiện |
| **X-CLIP** | Ma et al., *ACM MM* (2022) | [arXiv:2207.07285](https://arxiv.org/abs/2207.07285) | Not Reported | Multi-grained contrastive learning + Attention Over Similarity Matrix (AOSM) | CLIP ViT-B/32 / B/16 | ActivityNet Captions `val_1`: exact split scores Not Verified in this audit | Not Reported | Ý tưởng AOSM liên quan trực tiếp ma trận `K × M` của VIDENTRA; không dự đoán span `[start, end]` |
| **UMT** | Li et al., *ICCV* (2023 Oral) | [arXiv:2303.16058](https://arxiv.org/abs/2303.16058) | Apache-2.0 *(repo)* | Masked video modeling + Unmasked Teacher distillation | ViT-B/16, ViT-L/16 | ActivityNet `val_1`: `UMT-B` ZS `28.3%`, `UMT-L` ZS `41.9–42.8%`, FT `66.8%` `R@1` | Multi-GPU pretrain; inference checkpoint công khai | Mạnh về video-level retrieval; cần >6GB nếu chạy full video encoder lớn online |
| **InternVideo2** | Wang et al., *ECCV* (2024) | [arXiv:2403.15377](https://arxiv.org/abs/2403.15377) | Apache-2.0 / MIT *(OpenGVLab)* | Unified MVM + cross-modal contrastive + next-token prediction | 1B / 6B Video Encoder | ActivityNet `val_1` ZS: `1B R@1 = 60.4% (R@5 83.9%)`, `6B R@1 = 63.2% (R@5 85.6%, R@10 92.5%)` | 1B–6B params vượt ngân sách 6GB VRAM khi chạy online | Tham chiếu Tier B/C cho foundation encoders; không phù hợp serving local 6GB VRAM |
| **VideoPrism** | Zhao et al., *ICML* (2024) | [arXiv:2402.13217](https://arxiv.org/abs/2402.13217) · [google-deepmind/videoprism](https://github.com/google-deepmind/videoprism) | Apache-2.0 | General-purpose frozen video encoder (appearance + motion tokens) | VideoPrism-B / g | Not Reported on ActivityNet `val_1` single-table here | Heavy offline extraction | Đã thử ở VIDENTRA Phase 1 cũ; hiện `data/processed/visual_clips/` trống, có thể xét lại ở Phase 8 nếu cần motion clips |
| **SigLIP 2** | Tschannen et al., *arXiv* (Feb 2025) | [arXiv:2502.14786](https://arxiv.org/abs/2502.14786) | Apache-2.0 | Multilingual sigmoid VL encoder + captioning + self-distillation | `base-224`, `so400m-384` | Multilingual retrieval & dense localization (no ActivityNet-specific score reported here) | `text_only` `so400m` dùng ~`850 MiB` FP16 CUDA | Đang là xương sống Open-Vocab online và 1 trong 3 backbone offline của VIDENTRA |
| **Perception Encoder (`PE-Core`)** | Bolya et al., *NeurIPS* (2025) | [arXiv:2504.13181](https://arxiv.org/abs/2504.13181) · [facebookresearch/perception_models](https://github.com/facebookresearch/perception_models) | Apache-2.0 | Contrastive VL + intermediate-layer visual feature alignment | `PE-Core-L-14-336`, `PE-Core-bigG-14-448` | Not Reported directly on ActivityNet `val_1` table here | Offline extraction only (`bigG` 9.2 GB weights) | Tạo biểu diễn frame cực mạnh cho feature store `48f`/`128f`, không phù hợp online 6GB |

#### Nhóm B — Video Paragraph Grounding & Temporal Video Grounding

| Hệ thống | Tác giả & Địa điểm / Ngày | URL Paper / Repo | License | Task & Kiến trúc | Backbone | Eval Split / Metrics & Published Scores | VRAM / Reproducibility | Khả năng áp dụng & Giới hạn |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DepNet** | Bao et al., *AAAI* (2021) | [DOI:10.1609/aaai.v35i2.16175](https://doi.org/10.1609/aaai.v35i2.16175) · [75995038/DepNet](https://github.com/75995038/DepNet) | Not Reported | Dense Events Grounding; paragraph-level temporal interaction | C3D | ActivityNet `val_2` Given-Video: `R1@0.3 72.81%`, `R1@0.5 55.91%`, `R1@0.7 33.46%` | Lightweight (~<1GB); reproducible code | Baseline VPG cổ điển; thiếu continuous boundary & multi-backbone |
| **SVPTR** | Jiang et al., *CVPR* (2022) | [DOI:10.1109/cvpr52688.2022.00250](https://doi.org/10.1109/cvpr52688.2022.00250) | Not Reported | Semi-supervised Video-Paragraph Transformer + contrastive encoder | C3D | ActivityNet `val_2` Given-Video (FS): `R1@0.3 78.07%`, `R1@0.5 61.70%`, `R1@0.7 38.36%`, `mIoU 55.91%` | Lightweight on pre-extracted features | Đã kế thừa feature noise/subsampling; chỉ Given-Video |
| **HSCNet** | Tan et al., *CVPR* (2023) | [DOI:10.1109/cvpr52729.2023.01819](https://doi.org/10.1109/cvpr52729.2023.01819) | Not Reported | Hierarchical Semantic Correspondence + paragraph FiLM modulation | C3D + I3D | ActivityNet `val_2` Given-Video (FS): `R1@0.3 81.89%`, `R1@0.5 66.57%`, `R1@0.7 44.03%`, `mIoU 59.71%` | Lightweight on pre-extracted features | Đã tích hợp paragraph FiLM & dense attention loss vào `CrossModalVPGTransformer`; cần đạt ≥66.6% PE@0.5 ở Phase 8 |
| **PRVG** | Shi et al., *CVIU* 242 (2024) | [DOI:10.1016/j.cviu.2024.103980](https://doi.org/10.1016/j.cviu.2024.103980) · [MCG-NJU/PRVG](https://github.com/MCG-NJU/PRVG) | Not Reported | Parallel Regression for Video Paragraph Grounding (DETR-style) | C3D | ActivityNet `val_2` Given-Video (FS): `R1@0.3 78.27%`, `R1@0.5 61.15%`, `R1@0.7 37.83%`, `mIoU 55.62%` | Public repo; pre-extracted C3D | Nền tảng cho parallel regression `K×M` của VIDENTRA |
| **PR-DETR** | Li et al., *Pattern Recognition* (2026) | [DOI:10.1016/j.patcog.2026.113872](https://doi.org/10.1016/j.patcog.2026.113872) | Not Reported | Position & Location-Correlation relation prior in DETR | Video features | Dense video captioning/grounding | Lightweight prior matrix `(B,H,K,K)` | Đã tích hợp 6D pairwise relation prior vào `CrossModalVPGTransformer` |
| **TimeChat** | Ren et al., *CVPR* (2024) | [arXiv:2312.02051](https://arxiv.org/abs/2312.02051) · [RenShuhuai-Andy/TimeChat](https://github.com/RenShuhuai-Andy/TimeChat) | Apache-2.0 | Time-sensitive Video-LLM (7B) with timestamp-aware frame binder | LLaMA-2-7B + ViT | ActivityNet Captions Given-Video: `R1@0.3 32.2%`, `R1@0.5 13.4%`, `mIoU 23.9%` | 7B LLM (>14 GB FP16; ~5–6 GB 4-bit, latency cao) | Không phù hợp E2E retrieval trên 6GB VRAM; chỉ tham khảo |
| **VTimeLLM** | Huang et al., *CVPR* (2024) | [arXiv:2311.18445](https://arxiv.org/abs/2311.18445) · [huangb23/VTimeLLM](https://github.com/huangb23/VTimeLLM) | Not Reported | 3-stage boundary-aware Video-LLM (7B / 13B) | Vicuna-7B/13B + CLIP | ActivityNet Captions Given-Video: `7B R1@0.5 27.5%`, `R1@0.7 11.4%`, `mIoU 31.2%`; `13B R1@0.5 34.3%` | 7B–13B (>6GB VRAM cho serving + latency vài giây) | R1@0.5 thấp hơn VPG chuyên biệt trên ActivityNet; tham khảo boundary alignment |
| **TRACE** | Guo et al., *ICLR* (2025) | [arXiv:2410.05643](https://arxiv.org/abs/2410.05643) · [gyxxyg/TRACE](https://github.com/gyxxyg/TRACE) | Apache-2.0 *(repo)* | Causal Event Modeling interleaving frame, timestamp, salient, text tokens | 7B Video-LLM | ActivityNet Captions Given-Video: `R1@0.3 61.7%`, `R1@0.5 41.4%`, `R1@0.7 41.4%`, `mIoU 54.0%` | 7B Video-LLM (>6GB FP16, latency cao) | Ý tưởng causal event sequence modeling có giá trị; nặng hơn nhiều so với VIDENTRA `vpg_sota_v4` (`181–380 MiB`) |
| **Time-R1** | Wang et al., *NeurIPS* (2025) | [DOI:10.52202/085713-2793](https://doi.org/10.52202/085713-2793) · [xiaomi-research/time-r1](https://github.com/xiaomi-research/time-r1) | Apache-2.0 | GRPO Reinforcement Learning with verifiable IoU rewards for Video-LLM | Qwen2.5-VL-3B/7B | TVG benchmarks (exact ActivityNet split breakdown Not Verified uniformly here) | 3B/7B VLM | Ý tưởng GRPO verifiable reward đã được điều chỉnh cho `CrossModalVPGTransformer` (chỉ ~`181 MiB` VRAM) |
| **TimeLens2 / ABRR / GIRL-DETR / FDAP / CCL** | Zhu et al. (2026) / Fang et al. (2026) / Zhang et al. (2026) / Zhong et al. (ICME 2025) | [vpg_references.bib](vpg_references.bib) | Mixed / arXiv | 1D-Wasserstein RL reward, sharpness ranking, gradient-isolated RL, feature decoupling, sentence-removal EMA | Video features / MLLM | Reported gains in respective papers; `TimeLens2` W1 tested in VIDENTRA (`vpg_sota_v4_w1`) | Lightweight heads (`<300 MiB` khi không dùng MLLM) | Ứng viên trực tiếp cho Phase 7–8 (đặc biệt giải quyết over-length và chuỗi dài `K ≥ 4`) |

#### Nhóm C — Joint Video Retrieval & Grounding + All-or-Nothing Event Alignment

| Hệ thống / Task | Tác giả & Địa điểm / Ngày | URL Paper / Repo | License | Task & Kiến trúc | Backbone | Eval Split / Metrics & Published Scores | VRAM / Reproducibility | Liên hệ với VIDENTRA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DMR-JRG** | Wang et al., *IEEE TMM* 27 (2025) | [arXiv:2411.17481](https://arxiv.org/abs/2411.17481) · `X7J92/DMR-JRG` | `None` *(repo)* | Dual-Task Mutual Reinforcing Joint Video Paragraph Retrieval & Grounding | C3D + GloVe | Paper (`val_2`): `R@10 IoU=0.5 = 14.05%`; Clean repro (`VC 400q`, ep8): `VH@1 = 0.50%`, `GV R1@0.5 = 12.46%`, `FC@1 = 0.00%` | `514–622 MiB` eval; upstream thiếu ckpt & có 2 lỗi cấu trúc | Hệ thống gần bài toán nhất (Tier A khi cùng kho sạch); chứng minh ưu thế của VIDENTRA |
| **MeVTR** | Zhang et al., *ICCV* (2023) | [arXiv:2308.11551](https://arxiv.org/abs/2308.11551) | Not Reported | Multi-Event Video-Text Retrieval (`Me-Retriever`) + **All-Hit Recall** | CLIP-based | ActivityNet Captions (event-to-video retrieval & All-Hit metrics; exact numbers Not Reported here) | Not Reported | Chứng minh khái niệm **All-Hit** trên multi-event đã có tiền lệ trong văn học; VIDENTRA mở rộng thành E2E Top-1 + all-events `tIoU>=0.5` + temporal order |
| **TRAKE Task** *(VBS / AI Challenge HCMC)* | Lokoč, Gurrin et al. (MMM/VBS 2024–2025; HCMC AI Challenge) | [VBS Hall of Fame](https://videobrowsershowdown.org/hall-of-fame/) | Competition Benchmark | Temporal Retrieval and Alignment of Key Events (KIS + ordered multi-moment frames) | Multi-modal interactive | Interactive timed human+tool score (`N/A` single-shot automated) | Interactive | Khẳng định bài toán thực chiến của VIDENTRA (`Full-Chain Hit@1` & export `aic_trake`) gắn chặt chuẩn TRAKE |

#### Nhóm D — Competitive Interactive Video Search Systems (VBS & AI Challenge HCMC)

| Hệ thống | Nhóm & Giải thưởng | URL | Kiến trúc nổi bật | Giao thức chấm & So sánh |
| :--- | :--- | :--- | :--- | :--- |
| **VISIONE 5.0** | ISTI-CNR (Amato et al.), **VBS 2024 Overall Winner** | [aimh-lab/visione](https://github.com/aimh-lab/visione) | Modular retrieval (OpenCLIP, CLIP2Video, color/object/text + UI lưới tối giản) | **Tier C (Interactive timed VBS session)** — không xếp hạng trực tiếp với single-shot tự động của VIDENTRA |
| **NII-UIT** | NII Japan + UIT Vietnam, **VBS 2025 Overall Winner** | VBS 2025 / MMM proceedings | LLM query expansion + dynamic temporal block search | **Tier C (Interactive VBS)** — truyền cảm hứng cho `QueryGraph` & chuỗi sự kiện liên tiếp |
| **vitrivr** | Univ. Basel, **VBS 2019 & 2021 Winner** | [vitrivr](https://github.com/vitrivr) | Open-source multimedia stack (`vitrivr-engine`), multi-modal temporal queries | **Tier C** — chuẩn tham chiếu kiến trúc mô-đun hóa |
| **SOMHunter** | Charles Univ. SIRET, **VBS 2020 Winner** | [SOMHunter](https://github.com/siret/somhunter) | Self-Organizing Maps + rapid interactive Bayesian/Rocchio feedback | **Tier C** — truyền cảm hứng trực tiếp cho `Rocchio/Bayesian + MMR` (`~1.4 ms`) trong VIDENTRA |
| **Vibro** | HTW Berlin, **VBS 2022 & 2023 Winner** | HTW Berlin / MMM | High-speed textual KIS, compact visual browsing | **Tier C** — ảnh hưởng thiết kế nền trắng tối giản 4 cột của VIDENTRA |
| **diveXplore** | Klagenfurt Univ. | AAU ITEC / MMM | Novice-oriented deep interactive video exploration (OpenCLIP) | **Tier C** — tham chiếu quy trình khám phá video nhanh |

#### Nhóm E — Compositional Video Understanding

| Hệ thống | Tác giả & Địa điểm / Ngày | URL Paper / Repo | License | Task & Kiến trúc | Eval Split / Metrics & Published Scores | Liên hệ với VIDENTRA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **VideoComp** | Kim et al. (Google DeepMind), *CVPR* (2025) | [arXiv:2504.03970](https://arxiv.org/abs/2504.03970) · [google-deepmind/video_comp](https://github.com/google-deepmind/video_comp) | Apache-2.0 *(repo)* | Compositional alignment: `Order`, `Replace`, `Mismatch`, `All` (ActivityNet-Comp & YouCook2-Comp) | Paper Table 2: `VidCLIP CompPretrain+Loss` đạt `ANet-Comp All = 35.0%` (`68.2 / 75.4 / 68.0`), `YC2-Comp All = 28.4%` (`58.2 / 70.3 / 69.5`) | VIDENTRA 3-Axis Scorer trên phân vùng Test nội bộ đạt `ANet-Comp 36.61%`, `YC2-Comp 64.64%` (**Tier B** vì khác split nội bộ vs official val) |

---

### 5.2. Phân Loại So Sánh (Tier A / Tier B / Tier C)

- **Tier A — Directly Comparable (Cùng dataset, split, gallery, metric):**
  - Tái hiện sạch `DMR-JRG` trên `Valid-Confirm 400q` (`0` overlap).
  - Các simple baselines sẽ tái lập ở Phase 6 (`SigLIP2-only`, `PE-Core-only`, `Uniform sampling`, `Independent grounding`, `Training-free reranking`) và standard ActivityNet `val_1`/`val_2` benchmark ở Phase 5.
- **Tier B — Partially Comparable (Cùng task/dataset, khác gallery size, split hoặc backbone):**
  - Retrieval `val_1` (`CLIP4Clip`, `UMT-L`, `InternVideo2-1B/6B`) vs VIDENTRA `2,674`-video gallery (cần đồng bộ sang `~4,917` video `val_1` ở Phase 5 để lên Tier A).
  - Given-Video Grounding `val_2` (`DepNet`, `PRVG`, `SVPTR`, `HSCNet`, `TimeChat`, `VTimeLLM`, `TRACE`) — khác backbone (`C3D` / `Video-LLM 7B` vs `3-BB`) và kích thước tập (`val_2` ~4,885 vs `1,199q` gộp).
  - `VideoComp` (paper official val vs VIDENTRA `Test` nội bộ).
- **Tier C — Related Work (Khác giao thức đánh giá — tuyệt đối không xếp hạng trực tiếp):**
  - Toàn bộ hệ thống thi đấu tương tác người+máy (`VISIONE`, `NII-UIT`, `vitrivr`, `SOMHunter`, `Vibro`, `diveXplore`, `TRAKE` interactive).

---

### 5.3. Tổng Kết Nghiên Cứu, Tính Mới Thực Sự & Cơ Hội Cải Tiến (Xếp Hạng Cho VRAM 6–8 GB)

1. **Bài toán VIDENTRA giải quyết:** End-to-End Local-First Multi-Event Video Retrieval & Temporal Grounding trên máy cá nhân 6–8 GB VRAM, hỗ trợ song ngữ Việt–Anh và xuất chuẩn thi đấu (`KIS` / `TRAKE`).
2. **Hệ thống gần nhất:** `DMR-JRG` (về mặt bài toán joint retrieval + paragraph grounding) và `HSCNet` / `PR-DETR` (về mặt grounding đa sự kiện), kết hợp triết lý UI/Feedback của `SOMHunter` / `Vibro` / `VISIONE`.
3. **Phân tách rõ Đóng góp Mới vs. Tích hợp Phương pháp Hiện có:**
   - **Tích hợp & thích nghi kỹ thuật có sẵn:** `SigLIP2`, `PE-Core`, `Qwen2.5-1.5B/VL-3B`, `LightGBM LambdaRank`, `CSLS/DIS` hubness, `Sinkhorn OT`, `Rocchio/MMR`, `HSCNet` FiLM, `PR-DETR` 6D prior, `GIRL-DETR` RL, `CCL` sentence removal.
   - **Đóng góp kiến trúc & kỹ thuật thực sự của VIDENTRA:**
     1. *VFR 0-based Presentation-Order PTS Ledger* + *63-AC pHash `hybrid_adaptive`* loại bỏ trôi timestamp và tích hợp đa phương thức cục bộ.
     2. *Lean 3-Stage VPG Cascade* trên ngân sách `<= 6 GiB` VRAM: tách tháp văn bản `siglip2_so400m_text_only` (`1152d`), Coarse-to-Fine `48f -> dense128`, `CrossModalVPGTransformer` (`~181–380 MiB` VRAM) kết hợp `LightGBM LambdaRank` 31 đặc trưng (`0 ms` GPU) để đạt VLM-Free `90–92.5%` VH@1 trong `~400 ms` cached.
     3. *3-Axis Compositional Scorer* (Semi-Markov Order + CoM + Min-Clause + Coverage) tối ưu chuyên biệt cho `VideoComp`.
4. **Điểm yếu hiện tại so với SOTA:**
   - **Nút cổ chai 1 (`K ≥ 4` FC@1 = `13.27%`):** Given-Video `R1@0.5` của VIDENTRA (`60.16–65.45%`) vẫn chưa vượt `HSCNet` (`66.57%` dù dùng C3D!), trong khi `too_long` span hedging (`dur_ratio = 2.71×` ở ca lỗi) làm sụp chuỗi dài.
   - **Nút cổ chai 2 (Live Unseen Latency `~1.86 s`):** LLM chunker (`Qwen2.5-1.5B NF4`) tốn `~1.37 s` mỗi câu unseen — gấp `3×` toàn bộ phần retrieval+grounding (`~0.46 s`).
   - **Nút cổ chai 3 (Thiếu Standard `val_1` ~4,917 gallery):** Chưa chạy benchmark trên đầy đủ `~4,917` video chuẩn ActivityNet để đối chiếu Tier A với `CLIP4Clip`/`UMT`/`InternVideo2`.
5. **Danh sách Cơ hội Nghiên cứu (Xếp hạng cho Phase 7–9 trên 6–8 GB VRAM):**
   - **Rank #1 (Rất cao — Khả thi 6GB, rủi ro thấp):** *Joint Event-Chain Decoding & Weakest-Event Reranking trên Top-N đa dạng giả thuyết* + *Khử over-length không làm hỏng sự kiện dài* (dựa trên `GIRL-DETR` / `TimeLens2` $W_1$ / `ABRR` sharpness), nhắm thẳng vào nhóm `K ≥ 4`.
   - **Rank #2 (Cao — Tối ưu Latency `< 1.0–1.5 s`):** *Cascade Query Parsing* (mở rộng rule-based grammar cho mẫu câu phức tạp + chỉ fallback sang `Qwen2.5-1.5B` khi rule confidence thấp) & loại bỏ encode lặp `SigLIP2-base` khi chạy 3-BB.
   - **Rank #3 (Cao — Độ tin cậy học thuật):** *Standard ActivityNet `val_1`/`val_2` Benchmark (`~4,917` videos)* tận dụng kho `14,926` video có sẵn cục bộ + kiểm chứng ngưỡng prefilter `N > 5,000`.
   - **Rank #4 (Trung bình — Retrieval Open-Vocab):** *Late Interaction / Event-Level Shortlist Fusion* cho open-vocab `1-BB` (`sig400` + `fts_ocr`/`fts_asr`) để thu hẹp khoảng cách `1-BB` vs `3-BB`.



---

## 6. Kiểm Chứng Độc Lập 5 Nhóm Công Trình (Phase 2 — 2026-12-13)

> **Nguyên tắc liêm chính:** Toàn bộ thông số chưa công bố hoặc chưa có bằng chứng kiểm chứng trực tiếp được ghi rõ là `Not Reported` / `Not Verified`. Bản tái hiện `DMR-JRG` đạt `2/400` Video Hit@1 ở epoch 8 là kết quả của **model collapse** trong mã upstream (`dense_train.py` & `tan.py`), **tuyệt đối không dùng làm bằng chứng VIDENTRA vượt trội thuật toán gốc DMR-JRG**. Repo `https://github.com/ph4mHoa/aic2026-video-retrieval` chưa được index công khai tại thời điểm kiểm tra (ghi nhận `Not Publicly Indexed`; đối chiếu bổ sung các repo công khai cùng bài toán AIC 2026 như `dinhqhuy7/HCM-AIChallenge2026-VideoRetrieval`).

### 6.1. Bảng Đặc Tả 15 Chiều Theo Nhóm Nghiên Cứu

| Công trình | Task thực tế | Input / Output | Dataset & Split | Backbone | Supervision | Loss function | Temporal rep | Boundary decoding | Evaluation metric | Code | Ckpt | Hardware | 6 GB GPU? | Đã có trong VIDENTRA | Khoảng trống còn lại |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **DepNet** (AAAI 2021) | Given-Video Paragraph Grounding | Video + Paragraph → K spans | ActivityNet `val_2`, TACoS | C3D | Full timestamps | Temporal regression + BCE + attention reg | Frame/clip seq + soft graph | Anchor/regression endpoints | `R1@0.3/0.5/0.7`, `mIoU` | Yes | Partial | Not Reported | Yes (offline feat) | Paragraph context + attention reg | Multi-event global chain consistency & open-corpus retrieval |
| **PRVG** (CVIU 2024) | Given-Video Paragraph Grounding | Video + K clauses → K parallel spans | ActivityNet `val_2`, Charades-CD, TACoS | C3D / I3D | Full timestamps | L1 + GIoU + boundary KL | Continuous normalized coords | Parallel DETR regression | `R1@0.3/0.5/0.7`, `mIoU` | Yes | Not Verified | Not Reported | Yes (offline feat) | Parallel regression `K×M` + continuous head | Center displacement on short events inside long chains |
| **HSCNet** (CVPR 2023) | Given-Video Paragraph Grounding | Video + K clauses → K spans | ActivityNet `val_2`, TACoS | C3D + I3D | Full timestamps | L1 + GIoU + dense attention alignment | Hierarchical video-text FiLM | Parallel span regression | `R1@0.3/0.5/0.7`, `mIoU` | Not Verified | Not Verified | Not Reported | Yes (offline feat) | Paragraph FiLM + dense attention loss | Open-vocab retrieval & inference-time uncertainty refinement |
| **SVPTR** (CVPR 2022) | Semi-supervised VPG | Video + K clauses → K spans | ActivityNet `val_2`, TACoS | C3D | Full + unlabelled | Contrastive + temporal regression | Transformer sequence | Regression | `R1@0.3/0.5/0.7`, `mIoU` | Not Verified | Not Verified | Not Reported | Yes (offline feat) | Feature noise + random temporal subsampling | All-events chain objective & dense PTS re-localization |
| **DMR-JRG** (IEEE TMM 2025, `2411.17481`) | Joint Paragraph Retrieval + Grounding | Paragraph + Corpus → Top-K videos + K spans | ActivityNet `train`/`val_2` | C3D + GloVe | Weakly / paragraph-level | Cross-modal contrastive + 2D TAN score | 2D temporal map `32×32` | 2D map scoring | `R@10/100 @ IoU=0.3/0.5/0.7` | Yes (`X7J92/DMR-JRG`) | No (`0` ckpts) | `bs=16` >6GB; `bs=8` 2.6 GiB | Yes (`bs=8`), collapse observed | `video_match_logit` head | Fair clean convergence without collapse; Full-Chain@1 metric |
| **XML** (ECCV 2020, `2001.09099`) | Video Corpus Moment Retrieval (VCMR) | Single query + Video+Sub corpus → Video + span | TVR, ActivityNet | ResNet+I3D+RoBERTa | Full timestamps | InfoNCE + ConvSE start/end CE | Late-fusion 1D feature | Conv1D start/end logits | `VCMR R@1/5/10/100 @ IoU=0.5/0.7` | Yes | Yes | Not Reported | Yes (offline feat) | Two-tower late fusion + start/end heads | Multi-event ordered chains & asymmetric boundary refinement |
| **ReLoCLNet** (SIGIR 2021, `2105.06247`) | VCMR | Single query + corpus → Video + span | TVR, ActivityNet | ResNet+I3D+RoBERTa | Full timestamps | VideoCL + FrameCL + start/end | Dual contrastive frame+video | Start/end span predictor | `VCMR R@K @ IoU=0.5/0.7` | Yes | Not Verified | Not Reported | Yes (offline feat) | Frame-level + video-level scoring | Multi-clause ordering (`before`/`simultaneous`) |
| **CONQUER** (ACM MM 2021, `2109.10016`) | VCMR | Single query + corpus → Video + span | TVR | Pre-extracted + RoBERTa | Full timestamps | Query-aware ranking + localization | Query-conditioned fusion | Bi-directional attention span | `VCMR R@K @ IoU=0.5/0.7` | Yes | Not Verified | Not Reported | Yes (offline feat) | Top-K Stage-2 cross-modal reranking | Scaling multi-event chain verification across long videos |
| **MeVTR** (ICCV 2023, `2308.11551`) | Multi-Event Video-Text Retrieval | Video → All matching event texts | ActivityNet Captions | CLIP | Video-event pairs | Contrastive + multi-event matching | Event-slot alignment | Retrieval only (no span regression) | Event recall & All-Hit recall | Not Verified | Not Verified | Not Reported | Yes | All-events success conceptual lineage | Asymmetric text→video Full-Chain with explicit temporal boundaries |
| **VideoComp** (CVPR 2025, `2504.03970`) | Compositional Video-Text Alignment | Video + original vs disrupted captions | ANet-Comp, YC2-Comp | VidCLIP / ViT | Compositional pairs | Compositional contrastive | Clip sequence | Order/Replace/Mismatch scoring | `Order/Replace/Mismatch/All` | Yes | Not Verified | Not Reported | Yes (inference) | Semi-Markov DP & 3-Axis scorer | Integrating VideoComp order sensitivity into grounding |
| **DANTE** (arXiv `2512.13169`, 2025) | Interactive TRAKE | Ordered query sequence → Keyframe path | HCMC AI Challenge 2025 | Multimodal + Milvus | Zero-shot / interactive | N/A (retrieval + DP) | Continuous keyframe index | DP over keyframe candidates | Competition TRAKE score | Not Verified | N/A | Not Reported | Yes | `localize_event_chain_dp` | Converting discrete keyframe DP into continuous `[start, end)` spans |
| **EVISTA / TEMPO-P** (arXiv `2610.14510`, 2026) | Interactive KIS / TRAKE | Multimodal query (Vis+OCR+ASR) → Path | HCMC AI Challenge | Visual + OCR + ASR | Zero-shot / interactive | N/A (fusion + DP) | Keyframe graph | Evidence-aware DP path | Competition TRAKE/KIS | Not Verified | N/A | Not Reported | Yes | Visual + OCR/ASR fusion + DP | Quantitative boundary tIoU evaluation & uncertainty estimation |
| **Moment-DETR** (NeurIPS 2021, `2107.09609`) | Single-Query MR & HD | Video + 1 query → K moment slots + saliency | QVHighlights | SlowFast + CLIP | Moment spans + saliency | L1 + GIoU + CE + saliency | Transformer encoder-decoder | DETR slot center/width | `MR R1@0.5/0.7`, `mAP`, `HD mAP` | Yes | Yes | Not Reported | Yes | Axial `K×M` DETR lineage | Multi-event paragraph chains with relational constraints |
| **QD-DETR** (CVPR 2023, `2303.13874`) | MR & HD | Video + 1 query → moments + saliency | QVHighlights, TVSum | SlowFast + CLIP | Spans + negative pairs | L1 + GIoU + negative saliency | Query-dependent cross-attn | Center/width slots | `MR R1@0.5/0.7`, `mAP` | Yes | Yes | Not Reported | Yes | Query-dependent FiLM/attn | Paragraph-level multi-event uncertainty gating |
| **UniVTG** (ICCV 2023, `2307.16715`) | Unified MR / HD / VS | Video + query → boundary offsets + saliency | QVHighlights, ActivityNet | CLIP + SlowFast | Unified pretrain + FT | Boundary offset + contrastive + saliency | Multi-scale temporal pyramid | Offset around center bins | `R1@0.5/0.7`, `mIoU` | Yes | Yes | Not Reported | Yes | Unified retrieval + grounding view | Multi-backbone 6 GB online + selective dense re-localization |
| **EaTR / CG-DETR / TR-DETR** (ICCV23 / arXiv23 / AAAI24) | MR & HD | Video + 1 query → moments + saliency | QVHighlights, Charades-STA | CLIP + SlowFast | Spans + saliency | L1 + GIoU + dummy/reciprocal attn | Event slots / dummy tokens | DETR slots | `R1@0.5/0.7`, `mAP` | Yes | Yes | Not Reported | Yes | Slot & cross-modal attention design | Handling K>=6 paragraph event collapse |
| **ActionFormer** (ECCV 2022, `2202.07925`) | Temporal Action Localization | Video → `(t_s, t_e, class)` | ActivityNet-1.3, THUMOS14 | I3D / SlowFast | Action spans | Focal + DIoU regression | Multi-scale local attn pyramid | Anchor-free start/end offsets | `Avg mAP@[0.5:0.95]` | Yes | Yes | 1-GPU trainable | Yes | Multi-scale temporal jumps | Natural language open-vocab queries |
| **TriDet** (CVPR 2023, `2303.07347`) | Temporal Action Localization | Video → `(t_s, t_e, class)` | ActivityNet-1.3, THUMOS14 | I3D / VideoMAE | Action spans | Focal + DIoU + boundary dist | SGP pyramid | Trident relative boundary dist | `Avg mAP@[0.5:0.95]` | Yes | Yes | 1-GPU trainable | Yes | Boundary distribution (`P_start`, `P_end`) | Text-conditioned asymmetric peak refinement |
| **EMB** (Huang et al., ECCV 2022, `2206.12923`) | Activity Localization w/ Boundary Uncertainty | Video + query → flexible endpoints | ActivityNet Captions, Charades | C3D / I3D | Timestamps | Elastic boundary mining loss | Frame-level alignment | Elastic endpoint search | `R1@0.5/0.7`, `mIoU` | Yes | Not Verified | Not Reported | Yes | Concept of soft boundary tolerance | Inference-time global re-localization for displaced centers |
| **VISIONE / vitrivr / SOMHunter / NII-UIT / AIC26** | Interactive VBS / AIC Search | Interactive human+text/OCR/ASR/RF → Top-K | VBS / HCMC AIC | CLIP/SigLIP2/OpenCLIP | Zero-shot + human RF | N/A | Keyframes / shots | Keyframe or block display | Timed VBS / AIC points | Yes (VISIONE/vitrivr/SOMHunter) | N/A | Workstation/Server | Yes (serving) | White VBS UI, Rocchio+MMR, TRAKE export, clip stream | Automated Full-Chain evaluation + calibrated abstention |

---

## 7. Prior-Art Check Cho Giả Thuyết Phase 4 (*Uncertainty-Guided Selective Temporal Re-localization*)

1. **Đã có trong Literature:**
   - Coarse-to-fine temporal scanning (C2F / FlashVTG / UniVTG), boundary probability distributions (TriDet / BAM-DETR), elastic boundary tolerance (EMB), DP path alignment over keyframes (DANTE / EVISTA / VIDENTRA `localize_event_chain_dp`), and GRPO rollout variance (URPA / Time-R1).
2. **Đã có trong VIDENTRA (không được nhận mới trùng lặp):**
   - `compute_seed_consensus_scores`, `calibrate_overlength_spans_with_peak_support`, `refine_single_disagreement_event_with_dense_pts` (searches only ±4s around existing span!), `compute_worst_clause_chain_loss`, `compute_asymmetric_duration_loss`, `compute_order_margin_loss`, `compute_temporal_w1_reward`.
3. **Khoảng trống nghiên cứu thực sự (Chưa có trong VIDENTRA & ít được giải quyết ở Multi-Event VPG):**
   - Các phương pháp trước (kể cả `refine_single_disagreement_event_with_dense_pts` trong VIDENTRA) **khóa cửa sổ tìm kiếm quanh tâm dự đoán ban đầu** hoặc **co ngắn đối xứng quanh tâm**, trong khi audit 13/12/2026 chứng minh `169/237` sự kiện quá dài bị **lệch tâm ra ngoài GT** (trần duration-only = `41.5%`).
   - Kết hợp **đa tín hiệu bất định cấp sự kiện (không dùng GT)** để chọn lọc `1–2` sự kiện yếu nhất trong chuỗi dài (`K >= 4`), giải phóng tìm kiếm **toàn cục theo hành lang quan hệ PTS** (`global peak relocation`) kết hợp **chỉnh biên trái/phải bất đối xứng theo change-point** và **giải mã DP đa ứng viên tôn trọng `before`/`simultaneous`/`unknown`** là đóng góp thuật toán mới có thể kiểm chứng thực nghiệm trực tiếp.
