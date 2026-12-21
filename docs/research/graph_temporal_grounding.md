# Track C — Nghiên cứu & Thiết kế Graph-Based Temporal Grounding (`Gq <-> Gv`)

> **Trạng thái:** Design Wave 1 (chưa sửa `src/` — chờ `@scientist-reviewer` phản biện trước khi triển khai TDD).  
> **Ràng buộc:** Local-first (`RTX 3060 Laptop 6 GB VRAM`, `32 GB RAM`, **CPU-first** cho bước giải đồ thị candidate-local), **Sparse / Candidate-Local** (chỉ dựng `Gv` cho Top-`N` shortlist video, tuyệt đối không dựng graph dày trên toàn gallery), tuân thủ `PTS × time_base` zero-based presentation-order ledger, missing evidence = `unknown` (không tự động `false`), Zero Leakage.

---

## 1. Phân tích Khoảng trống Codebase & Bằng chứng Thực nghiệm Hiện tại

Đọc trực tiếp [vpg_transformer.py](../../src/videntra/localization/vpg_transformer.py), [selective_relocalization.py](../../src/videntra/localization/selective_relocalization.py), [alignment.py](../../src/videntra/retrieval/alignment.py), cùng các báo cáo đóng băng [root_cause_analysis_20261213.md](../audit/root_cause_analysis_20261213.md) và [temporal_grounding_improvements.md](temporal_grounding_improvements.md):

### 1.1. Những gì VIDENTRA đã có
- **Neural Axial VPG (`CrossModalVPGTransformer`):** [vpg_transformer.py:272-500](../../src/videntra/localization/vpg_transformer.py#L272-L500) giữ ma trận `K × M` đa backbone, FiLM discourse (`HSCNet`), 6D geometric pairwise relation prior (`PR-DETR`, dòng 218–237), boundary head (`inside`, `start`, `end`), `compute_strict_disjoint_order_loss` (dòng 972), `compute_boundary_focal_distribution_loss` (dòng 1040).
- **Multi-Hypothesis Candidate Generator + Unbalanced Sinkhorn OT:** [selective_relocalization.py:435-690](../../src/videntra/localization/selective_relocalization.py#L435-L690) sinh ứng viên từ seed spans, `top-4 × top-4` `(p_start, p_end)` modes, `inside_probs` connected components, asymmetric change-point boundaries, và Unbalanced Sinkhorn OT với **1 hàng dustbin** (`bg_penalty=0.15`, damping `0.65`).
  - *Bằng chứng thực nghiệm (đính chính sau kiểm toán `#10` & `#12`):* Oracle reachability tổng hợp của bộ sinh `vpg_multihyp` đạt **`89.99%`** trên `train_clean` 3-BB (`8,932` events) và **`51.20%`** trên `Tune 200q` (các sự kiện sai được chọn), nhưng **tác động nhân quả riêng của OT proposal (`OT on vs off`) trong đợt kiểm toán độc lập chỉ là `0.0 pp`** (lợi ích reachability chủ yếu đến từ `seed_spans`, `(p_start, p_end)` modes và `inside_probs` connected components).
  - *Kết quả E2E `Tune 200q` (`seed=20261213`):* `VPG v5 + Tái định vị Sinkhorn OT` đạt `VH@1 = 91.50%`, `FC@1 = 29.50%`, `Strict FC@1 = 12.50% (+4.50 pp, CI95 [+1.50, +8.00])`, `PE@0.5 = 58.11%`, `K>=6 = 6.1% (2/33)` so với baseline `VPG v4` (`29.00% / 8.00% / 55.70% / 0.0%`). **Lưu ý hồi quy `CE-2` (`#10`):** cấu hình này làm `concurrent_separated_pairs` tăng gần gấp đôi **`40/209 → 72/209`** và `under_lt05x` tăng `24 → 46`.
- **Adjacent-Pair Markov-1 DP:** [selective_relocalization.py:1010-1130](../../src/videntra/localization/selective_relocalization.py#L1010-L1130) `decode_multicandidate_chain_dp` giải chính xác $O(K C^2)$ cho các cặp **liền kề `(k-1, k)`** với 4 nhãn `{before, after, simultaneous, unknown}`.

### 1.2. 6 Nút thắt Cấu trúc Cần Giải quyết ở Track C

| # | Nút thắt | Bằng chứng định lượng / Vị trí code |
| :--- | :--- | :--- |
| 1 | **Markov-1 chỉ xét cặp liền kề** | Docstring [selective_relocalization.py:1022-1025](../../src/videntra/localization/selective_relocalization.py#L1022-L1025) nêu rõ DP không tối ưu được đồ thị ràng buộc **không liền kề** (`(i, j)` với `|j-i|>1`), không mô hình hóa được nested (`during`/`contains`), partial-order DAG hay `repeat_of` (phạt trùng giữa 2 sự kiện không kề nhau!). |
| 2 | **Unary scorer mù cấu trúc (1D cosine)** | `CandidateSpanQualityScorer` ([selective_relocalization.py:692-953](../../src/videntra/localization/selective_relocalization.py#L692-L953)) chấm từng ứng viên **độc lập** bằng đường cong cosine 1D + `inside_prob` — *negative finding*: phá `30` sự kiện đúng để cứu `20` sự kiện sai khi bỏ neo `anchor=0.0`! Thiếu tính nhất quán thực thể, thiếu đối chứng `OCR/ASR` cục bộ, thiếu tiềm năng cấu trúc cặp. |
| 3 | **Khoảng cách lớn giữa Oracle và Selector** | Trên `Tune 200q` (`#10`, đính chính bug ở `analyze_full_chain_root_causes.py:387`): `215/317` (`67.8%`) sự kiện trượt có đỉnh trong Top-5 `dense128`, `194/318` bị lệch tâm ngoài GT, `43` sự kiện `event_identity_confusion`, `24` truy vấn `adj-merge`. Trần **fixed-duration center-shift thực tế chỉ là `67/200 (33.5%, +4.50 pp)`**, **fixed-center dur-only là `83/200 (41.5%, +12.50 pp)`**, còn **`182/200 (91.0%, +62.00 pp)`** là **joint center+duration ceiling** (phải tối ưu đồng thời tâm và độ dài!). Oracle `weak2 = +37.00 pp` (`132/200`). |
| 4 | **Xung đột `before` cứng vs `31.3%` chồng lấn thực tế** | Phạt chồng lấn cứng `strict_overlap_penalty` hậu kỳ làm tụt `FC@1 = 29.50% → 23.50%` (`temporal_grounding_improvements.md:19`), vì `21.1%` cặp trên `Tune` và `31.3%` cặp trên `train_clean` giao nhau thực sự; nhưng `Strict FC@1` lại đòi `ea <= sb` trên các cặp tách rời. Cần biểu diễn **Allen relation set mềm** thay vì nhị phân cứng! |
| 5 | **OT thiếu cấu trúc cạnh & dustbin cho Event** | `compute_event_frame_ot_alignment` ([selective_relocalization.py:435-486](../../src/videntra/localization/selective_relocalization.py#L435-L486)) chỉ có **1 hàng dustbin cho frame nền**, không có **1 cột dustbin cho sự kiện thiếu bằng chứng (`unknown`)** và không có số hạng **Gromov-Wasserstein** bảo toàn quan hệ cặp `(e_i, e_j) ↔ (span_a, span_b)`. |
| 6 | **Thiếu đồ thị bằng chứng video `Gv` tái sử dụng được** | Hiện chưa có cấu trúc chuẩn hợp nhất `SigLIP2/PE-Core` span embeddings, `VPG` multi-hyp proposals, `OCR/ASR` hits theo PTS, và scene/change-point boundaries trên **Top-N shortlist** cho các bộ giải đồ thị/cross-event (Track B & C). |

---

## 2. Khảo sát Tài liệu Đã Xác minh (Track C)

> Quy tắc liêm chính: mọi paper/URL/DOI/repo đều được kiểm chứng trực tiếp qua `search_web` hoặc [vpg_references.bib](vpg_references.bib). **Không so sánh chéo điểm** giữa `C3D` / `Video-LLM 7B` / `3-BB` hoặc khác split/gallery (`Not Reported` nếu chưa trích từ toàn văn).

| Phương pháp | Venue & Năm | URL Paper / Repo (License) | Cơ chế / Formulation chính | Giao thức & Điểm (chỉ tham chiếu) | Chuyển giao vs Không tương thích | CPU / RTX 3060 6GB |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DepNet** (Bao et al.) | AAAI 2021 | [DOI:10.1609/aaai.v35i2.16175](https://doi.org/10.1609/aaai.v35i2.16175) · [75995038/DepNet](https://github.com/75995038/DepNet) (`Not Reported`) | Dense Events Propagation Network: tương tác ngữ nghĩa/thời gian mềm giữa các sự kiện trong đoạn văn. | ActivityNet `val_2` Given-Video (`C3D`): `R1@0.5 = 55.91%`. | Chuyển giao: lan truyền ngữ cảnh liên sự kiện. Hạn chế: không có Allen graph hay retrieval E2E. | Nhẹ (offline feat). |
| **SVPTR** (Jiang et al.) | CVPR 2022 | [DOI:10.1109/cvpr52688.2022.00250](https://doi.org/10.1109/cvpr52688.2022.00250) (`Not Reported`) | Semi-supervised Video-Paragraph Transformer + contrastive encoder. | ActivityNet `val_2` Given-Video (`C3D`, FS): `R1@0.5 = 61.70%`, `mIoU = 55.91%`. | Đã kế thừa augmentation noise/subsampling. Hạn chế: Given-Video only. | Nhẹ. |
| **HSCNet** (Tan et al.) | CVPR 2023 | [DOI:10.1109/cvpr52729.2023.01819](https://doi.org/10.1109/cvpr52729.2023.01819) (`Not Reported`) | Hierarchical Semantic Correspondence (video-word / video-paragraph FiLM + dense attention alignment). | ActivityNet `val_2` Given-Video (`C3D+I3D`, FS): `R1@0.5 = 66.57%`, `mIoU = 59.71%`. | Đã tích hợp FiLM & `L_att` vào `CrossModalVPGTransformer`. Chưa có graph constraint solver. | Nhẹ. |
| **PRVG** (Shi et al.) | CVIU 2024 | [arXiv:2109.11265](https://arxiv.org/abs/2109.11265) · [MCG-NJU/PRVG](https://github.com/MCG-NJU/PRVG) (`Not Reported`) | Parallel Regression Transformer (DETR-style) dự đoán trực tiếp K span song song. | ActivityNet `val_2` Given-Video (`C3D`, FS): `R1@0.5 = 61.15%`, `mIoU = 55.62%`. | Nền tảng kiến trúc song song hiện tại; dễ bị center displacement khi `K >= 4`. | Nhẹ. |
| **PR-DETR** (Li et al.) | Pattern Recognition 2026 | [DOI:10.1016/j.patcog.2026.113872](https://doi.org/10.1016/j.patcog.2026.113872) (`Not Reported`) | Position & Location-Correlation pairwise relation prior `(B, H, K, K)` làm attention bias giữa các câu. | Dense video captioning/grounding (`Not Reported` exact table). | Đã tích hợp 6D prior; hạn chế: chỉ học ngầm qua attention, **không** nhận ràng buộc Allen tường minh từ `Gq`. | Rất nhẹ. |
| **DMR-JRG** (Wang et al.) | IEEE TMM 2025 | [arXiv:2411.17481](https://arxiv.org/abs/2411.17481) · `X7J92/DMR-JRG` (`None`) | Dual-task Mutual Reinforcing Joint VPR & VPG: nhánh retrieval & nhánh grounding bổ trợ nhau. | ActivityNet `val_2` (`C3D+GloVe`): `R@10 IoU=0.5 = 14.05%` (theo paper). | Gần bài toán E2E nhất; VIDENTRA đã tích hợp `video_match_logit`. Upstream có lỗi collapse nếu train trực tiếp. | Eval `~514–622 MiB`. |
| **MeVTR** (Zhang et al.) | ICCV 2023 | [arXiv:2308.11551](https://arxiv.org/abs/2308.11551) (`Not Reported`) | Multi-Event Video-Text Retrieval + khái niệm **All-Hit Recall**. | ActivityNet Captions (`Not Reported` exact scores). | Tiền lệ cho All-Hit multi-event; không giải graph boundary localization. | Khả thi. |
| **G2L** (Li et al.) | ICCV 2023 (Oral) | [arXiv:2307.14277](https://arxiv.org/abs/2307.14277) · [lihxxxxx/G2L](https://github.com/lihxxxxx/G2L) (`Not Reported`) | Geodesic distance đo tương quan giữa các temporal moments + Semantic Shapley Interaction (game theory) xử lý semantic overlapping & sparse annotations. | Video grounding (`Not Reported` exact table). | **Chuyển giao:** Ý tưởng **tránh phạt oan các moments có ngữ nghĩa chồng lấn** khi đo quan hệ liên sự kiện (khớp với `31.3%` GT overlap!). | Nhẹ trên pre-extracted features. |
| **Allen's Interval Algebra** (Allen) | CACM 1983 (Vol. 26, No. 11, pp. 832–843) | Classic citation (no repo) | 13 quan hệ khoảng cơ bản (`b, bi, m, mi, o, oi, d, di, s, si, f, fi, eq`) + bảng hợp thành (composition table) & thuật toán **Path Consistency `O(K^3)`**. | Lý thuyết logic thời gian. | **Nền tảng cốt lõi** cho `TemporalConsistency` và phát hiện mâu thuẫn trên `Gq <-> Gv`! | CPU `< 0.1 ms` cho `K <= 12`. |
| **Sinkhorn Distances** (Cuturi) | NeurIPS 2013 | [arXiv:1306.0895](https://arxiv.org/abs/1306.0895) | Entropic-regularized OT giải bằng lặp ma trận Sinkhorn-Knopp (`O(T · K · M)` thay cho LP `O(n^3 log n)`). | Lý thuyết OT. | Đã dùng trong `selective_relocalization.py`. | CPU `< 1 ms`. |
| **Unbalanced OT** (Chizat et al.) | Math. Comp. 2018 (arXiv 2016) | [arXiv:1607.05816](https://arxiv.org/abs/1607.05816) | Nới lỏng ràng buộc biên bằng phân kỳ KL cho các phân bố **không cùng tổng khối lượng** (hỗ trợ tạo/hủy khối, kháng outlier). | Lý thuyết UOT. | Cơ sở toán học để mở rộng **cả hàng dustbin (frame nền) VÀ cột dustbin (`unknown` event)**. | CPU `< 1 ms`. |
| **Fused Gromov-Wasserstein (FGW)** (Vayer et al.) | ICML 2019 | [arXiv:1811.02834](https://arxiv.org/abs/1811.02834) · [arXiv:1805.09114](https://arxiv.org/abs/1805.09114) · [tvayer/FGW](https://github.com/tvayer/FGW) (`Not Reported`) | Kết hợp chi phí **đặc trưng đỉnh (Wasserstein)** và **cấu trúc cạnh (Gromov-Wasserstein)**: $\min_\pi (1-\alpha)\langle M, \pi\rangle + \alpha \langle L(C_q, C_v)\otimes \pi, \pi\rangle$. | Graph classification, structured matching & time-series (`Not Reported` video scores). | **Cực kỳ phù hợp** để khớp mềm `(Gq, Gv)` có kích thước khác nhau mà không cần isomorphism cứng! Hạn chế: bài toán không lồi (cần khởi tạo tốt & $\alpha$ nhỏ tránh nhiễu parser). | CPU rất nhanh vì `K <= 12`, `|Vv| <= 30–60`. |
| **QROT** (Liu et al.) | CVPR 2025 | [CVPR 2025 Open Access](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Boosting_Point-Supervised_Temporal_Action_Localization_through_Integrating_Query_Reformation_and_CVPR_2025_paper.html) | Query Reformation + Optimal Transport (Hungarian) chọn pseudo-label/proposal cho Point-TAL. | THUMOS14, ActivityNet-v1.3 (`Not Reported` exact numbers). | **Chuyển giao:** Ý tưởng ghép đề xuất không chồng chéo toàn cục qua OT / bipartite assignment. | Nhẹ. |
| **Soft-DTW** (Cuturi & Blondel) | ICML 2017 | [arXiv:1703.01541](https://arxiv.org/abs/1703.01541) · [mblondel/soft-dtw](https://github.com/mblondel/soft-dtw) (`Not Reported`) | Làm trơn `min` bằng `soft-min` ($\gamma > 0$) trong DTW để **khả vi hoàn toàn** làm loss/similarity. | Time-series benchmarks. | Chuyển giao: loss căn chỉnh mềm cho chuỗi tuyến tính. **Hạn chế:** Bắt buộc khớp **mọi** phần tử và chỉ hỗ trợ thứ tự toàn phần. | Rất nhẹ (`O(K M)`). |
| **OTAM** (Cao et al.) | CVPR 2020 | [arXiv:1906.11415](https://arxiv.org/abs/1906.11415) | Ordered Temporal Alignment Module kiểu DTW khả vi với đầu/cuối tự do (subsequence alignment). | Few-shot video classification (`Not Reported`). | Chuyển giao: nới lỏng điểm bắt đầu/kết thúc cho chuỗi sự kiện con nằm trong video dài hơn. | Rất nhẹ. |
| **Drop-DTW** (Dvornik et al.) | NeurIPS 2021 | [arXiv:2108.11996](https://arxiv.org/abs/2108.11996) · [SamsungLabs/Drop-DTW](https://github.com/SamsungLabs/Drop-DTW) (`Not Reported`) | Mở rộng DTW bằng một trạng thái **drop outlier** tích hợp thẳng vào DP khả vi đơn nhất (`O(K M)`). | COIN instructional step localization (`Not Reported`). | **Chuyển giao rất cao** (nền tảng cho non-graph challenger của Track D & phần dustbin của Track C!). **Hạn chế:** chỉ tuyến tính đơn điệu, không xử lý `contains`/`after` đảo ngược hay `repeated` phân nhánh. | Rất nhẹ CPU/GPU. |
| **TRW-S** (Kolmogorov) | IEEE TPAMI 2006 (Vol. 28, No. 10, pp. 1568–1583) | Classic citation (no repo) | Sequential Tree-Reweighted Message Passing tối ưu năng lượng rời rạc MAP trên đồ thị có chu trình; **đảm bảo cận dưới không giảm** (khác loopy max-product BP không đảm bảo hội tụ). | Vision MRF energy minimization. | **Chuyển giao cốt lõi** cho bài toán gán nhãn `Gq -> Gv` khi `Gq` **không phải cây** (có cạnh không liền kề `before`, `repeat_of`, `same_entity`!). | CPU `< 2 ms` cho `K <= 12, C <= 16`. |
| **TRACE** (Guo et al.) & **Time-R1** (Wang et al.) | ICLR 2025 / NeurIPS 2025 | [arXiv:2410.05643](https://arxiv.org/abs/2410.05643) · [DOI:10.52202/085713-2793](https://doi.org/10.52202/085713-2793) | `TRACE`: causal event modeling tách token. `Time-R1`: GRPO RL với verifiable IoU reward. | Video-LLM benchmarks (`TRACE` ActivityNet `R1@0.5=41.4%`, `7B`). | **Không tương thích serving 6GB** nếu dùng LLM 7B; chỉ lấy nguyên lý event boundary tokens & verifiable reward. | Không dùng trực tiếp. |

---

## 3. Thiết kế Sparse / Candidate-Local Video Evidence Graph (`Gv`)

**Nguyên tắc chi phí:** **Tuyệt đối không** dựng graph dày trên toàn gallery `220`–`5,000` video. `Gv` chỉ được tạo **tại runtime / post-shortlist cho Top-`N` video ứng viên** (`N = 5..10`), hoàn toàn tái sử dụng tài sản cache có sẵn + `PTS × time_base`!

### 3.1. Thành phần `Gv = (Vv, Ev, Av)` cho 1 video ứng viên $v$

- **Đỉnh `Vv` (size $|V_v| \approx K \cdot C \le 12 \times 12$ hoặc pool khử trùng $\le 60$ nodes):**
  1. **Span Proposal Nodes ($u \in V_v^{\text{span}}$):** Khử trùng (`tIoU >= 0.90`) từ hợp của:
     - VPG multi-hyp (`seed_spans`, `top-4 × top-4` `(p_start, p_end)` modes, `inside_probs` connected components ở `{0.35, 0.50, 0.65}`),
     - Unbalanced Sinkhorn OT spans,
     - Multi-scale peak + asymmetric change-point boundaries (`dense128`).
     - Mỗi node $u$ lưu: `[s_u, e_u]` (theo **decoded presentation-order PTS**, Voronoi edges), mean-pooled L2-normalized embedding `h_u` từ cache `SigLIP2` / `PE-Core` (không re-encode!), boundary sharpness `(p_start_mass, p_end_mass, l_jump, r_jump)`, `inside_prob_mean`.
  2. **Scene / Shot Boundary Nodes ($b \in V_v^{\text{shot}}$):** Từ `compute_frame_change_points` + cache shot/pHash boundaries (để gắn cạnh `aligned_with_shot`).
  3. **Lexical Evidence Nodes ($o \in V_v^{\text{ocr/asr}}$):** Chỉ lấy những đoạn `OCR/ASR` nằm trong video $v$ có khớp từ khóa/literal với `Gq` (từ SQLite/FTS5 hiện có), mang timestamp PTS chính xác (`missing` ⇒ không tạo node, **không tạo node phủ định giả**!).
  4. **Virtual `UNKNOWN` Dustbin Node ($\bot$):** Đỉnh đặc biệt biểu diễn *"không có quan sát đủ tin cậy / sự kiện bị che khuất hoặc ngoài độ phân giải"*, tuân thủ bất biến `missing evidence = unknown`.
- **Cạnh `Ev` (thưa, chỉ nối các cặp liên quan):**
  1. **Temporal Allen relation edges** giữa hai proposal spans $(u, u')$ tính **tất định** từ $[s_u, e_u], [s_{u'}, e_{u'}]$ với dung sai $\tau_{\text{tol}} = \max(0.5\text{ s},\, 0.02 \cdot D)$ (tôn trọng `PTS`!).
  2. **Visual Entity Continuity edges** giữa $(u, u')$: độ tương đồng cosine đa backbone giữa đặc trưng vùng lõi của $u$ và $u'$ (chỉ dùng làm **bằng chứng mềm**, *không* khẳng định cùng danh tính `same_identity` nếu thiếu tracker!).
  3. **Evidence Grounding edges** giữa $u$ và $o \in V_v^{\text{ocr/asr}}$ khi khoảng PTS của $o$ giao với $[s_u, e_u]$ (`contains`/`overlaps`).
- **Thuộc tính toàn cục `Av`:** `video_id`, `duration_sec`, `n_frames_dense`, `time_base_verified`, `available_backbones`, `has_ocr_index`, `has_asr_index` (nếu `has_asr_index == False` ⇒ ASR evidence là `unknown`, **không phạt!**).

---

## 4. Thuật toán Căn chỉnh Chéo `Gq <-> Gv`

Đặt biến gán $\pi: V_q^{\text{ev}} \to \mathcal{C}_k \cup \{\bot\}$ với $\mathcal{C}_k \subset V_v^{\text{span}}$ là tối đa $C$ ứng viên đề xuất cho sự kiện $k$ (luôn chứa ứng viên `0` là VPG gốc để bảo toàn fallback, $C \le 12$ hoặc $16$).

### 4.1. Hàm Mục tiêu Tổng thể & Phân tích Từng Số hạng

$$S(G_q, G_v, \pi) = w_s S_{\text{sem}}(\pi) + w_t S_{\text{temp}}(\pi) + w_e S_{\text{ent}}(\pi) + w_r S_{\text{rel}}(\pi) + w_c S_{\text{cov}}(\pi) - w_p P_{\text{contra}}(\pi)$$

Định nghĩa sạch (tránh double counting — xem mục 4.3):
1. **$S_{\text{sem}}(\pi)$ (Unary Event-Span Semantic Fit):** Tổng điểm khớp ngữ nghĩa của từng mệnh đề $k$ với span $\pi(k)$ từ scorer đã khử neo `is_original_vpg` (dùng **z-normalized cosine + inside_prob + boundary sharpness**; nếu $\pi(k) = \bot$ gán mức nền trung tính $\mu_{\bot} \approx 0$ đã hiệu chuẩn).
2. **$S_{\text{temp}}(\pi)$ (Allen Temporal Consistency):** Chỉ tính trên **các cặp cạnh thời gian tường minh hoặc `precedes_monotonic`** $(i, j) \in E_q^{\text{temp}}$:
   $$\psi_{\text{temp}}(i, j; u, v) = \gamma_{ij} \cdot \log\big(P_{\text{Allen}}(R_{\text{obs}}(u, v) \mid R_{ij}) + \epsilon\big)$$
   Trong đó:
   - Với `precedes_monotonic` (câu kể `.` mặc định): **KHÔNG** phạt chồng lấn vừa phải (vì `31.3%` GT chồng lấn!), chỉ phạt mạnh khi đảo start/end vượt $\tau_{\text{tol}}$ (`si > sj + tol` hoặc `ei > ej + tol`).
   - Với `before/after` tường minh (`explicit=True`): phạt vi phạm thứ tự mạnh hơn + phạt nhẹ chồng lấn cao (`tIoU > 0.75`) để tránh `adjacent_event_merging`.
   - Với `concurrent_or_overlap` (`while/trong khi`): thưởng khi `overlaps/during/contains/equals` (`inter > 0`), phạt nhẹ khi tách rời hoàn toàn.
   - Với `contains/during` (lồng nhau): kiểm tra $s_u \le s_v + \tau$ và $e_v \le e_u + \tau$.
   - Với `unknown`: $\psi_{\text{temp}} \equiv 0$!
   - Với $\pi(i)=\bot$ hoặc $\pi(j)=\bot$: $\psi_{\text{temp}} \equiv 0$ (missing evidence = neutral!).
3. **$S_{\text{ent}}(\pi)$ (Entity / Actor / Object Continuity — giao thoa với Track B):** Chỉ tính trên các cạnh `coreference = same_entity` nối 2 sự kiện **khác nhau** $(i, j)$ và `distinct_from`:
   - `same_entity`: cộng điểm nhỏ khi `cos(h_u, h_v)` cao **sau khi đã trừ** nền video toàn cục $\bar{h}_v$ (centered similarity để khử bias *"mọi frame trong cùng video đều giống nhau"*!).
   - `distinct_from` / `repeat_of`: phạt **chỉ khi** hai sự kiện trùng gần hoàn toàn (`tIoU(u, v) > 0.65`) — giải quyết triệt để lỗi gộp sự kiện lặp lại (`repeated actions`) và `adjacent_event_merging`!
4. **$S_{\text{rel}}(\pi)$ (Non-Temporal Relation Compatibility — Spatial / OCR / ASR):** Kiểm tra phần **không chồng với `S_sem`**:
   - Nếu $G_q$ có yêu cầu `OCR literal` trong $k$: `+bon` khi node $o \in V_v^{\text{ocr}}$ khớp literal giao với $[s_u, e_u]$; nếu `has_ocr_index == False` ⇒ `0` (`unknown`); nếu `has_ocr_index == True` nhưng không thấy ⇒ `-pen_soft` (vì `not_visible != non_existent` khi OCR bỏ sót!).
   - Tương tự cho `ASR phrase`.
   - Quan hệ `spatial`/`causal`: tính ở dạng `soft` với confidence nhỏ; nếu không có bằng chứng detector/VLM cục bộ ⇒ `0` (`unknown`).
5. **$S_{\text{cov}}(\pi)$ (Evidence Coverage — chống collapse về $\bot$):** Khuyến khích gán các sự kiện **có tín hiệu rõ** thay vì thả toàn bộ vào dustbin $\bot$:
   $$S_{\text{cov}}(\pi) = \frac{1}{K} \sum_{k=1}^K \mathbb{I}[\pi(k) \ne \bot] \cdot (1 - \hat{u}_k)$$
   với $\hat{u}_k$ là xác suất bất định đã hiệu chuẩn Platt của sự kiện $k$ (chỉ phạt khi bỏ rơi sự kiện mà mô hình đang *rất chắc chắn*).
6. **$P_{\text{contra}}(\pi)$ (Contradiction Penalty):** Chỉ phạt các vi phạm **cứng** giữa gán $\pi$ và ràng buộc `hard` đã qua kiểm tra không mâu thuẫn (`Aq.contradictions`):
   - Hai sự kiện có `repeat_of` hoặc `distinct_from` tường minh bị gán vào **cùng 1 proposal** (`tIoU > 0.85`).
   - Phủ định tường minh nhưng span có độ tin cậy khớp ngược cực cao (chỉ áp dụng `soft` do rủi ro lỗi VLM/parser).

### 4.2. Bộ giải Lai 3 Nhánh (Exact-When-Possible, Convergent-When-Loopy)

1. **Nhánh 1 — Cây / Chuỗi tuyến tính (`E_q` không có chu trình):** Chạy **exact Viterbi / Dynamic Programming** mở rộng từ `decode_multicandidate_chain_dp` (chỉ thêm `⊥` dustbin & Allen pairwise table) — **tối ưu toàn cục** trong $O(K C^2)$.
2. **Nhánh 2 — Đồ thị Thưa Có Chu Trình (`repeat_of`, `same_entity`, cạnh `temporal_allen` bắc cầu không kề):** Chạy **TRW-S** (Kolmogorov 2006) trên factor graph gồm các nút `k = 1..K` (trạng thái $|\mathcal{C}_k| + 1 \le 13$) và các cạnh có trọng số $\gamma_{ij} > 0$:
   - Phân rã đồ thị thành các chuỗi đơn điệu (*monotonic chains*) và cập nhật thông điệp tuần tự với hệ số $\rho_e \in (0, 1]$ để **đảm bảo cận dưới đối ngẫu không giảm**.
   - Giới hạn $T \le 20$ vòng lặp (early stop khi $\Delta < 10^{-4}$).
3. **Nhánh 3 — Khởi tạo & Đề xuất Toàn cục bằng Unbalanced Fused Gromov-Wasserstein (Tùy chọn C5):**
   - Mở rộng `compute_event_frame_ot_alignment` thêm **1 cột dustbin** (sự kiện `unknown`) + số hạng cấu trúc cặp nhỏ giữa ma trận `C_q` (khoảng cách thứ tự/Allen trên `Gq`) và `C_v` (chênh lệch chuẩn hóa $\tau_t - \tau_{t'}$ trên `Gv`):
     $$\min_{\pi \ge 0} (1 - \alpha) \langle M_{\text{sem}}, \pi \rangle + \alpha \langle L(C_q, C_v) \otimes \pi, \pi \rangle + \varepsilon H(\pi) + \lambda_1 \text{KL}(\pi \mathbf{1} \| a) + \lambda_2 \text{KL}(\pi^\top \mathbf{1} \| b)$$
   - Chạy tối đa 3–5 bước Conditional Gradient / Sinkhorn linearization với $\alpha \in [0.05, 0.20]$ để tạo **đề xuất span có nhận thức cấu trúc**, *không* thay thế thẳng bộ giải factor graph.

### 4.3. Kiểm toán Double Counting, Calibration, Độ phức tạp & Nhạy cảm Lỗi Parser

| Rủi ro | Phân tích kỹ thuật cụ thể | Biện pháp khắc phục bắt buộc |
| :--- | :--- | :--- |
| **Double Counting (Đếm lặp điểm)** | (1) `S_sem` và `S_ent` cùng dùng cosine của `SigLIP2/PE-Core`; nếu không trừ nền video $\bar{h}_v$, `S_ent` sẽ cộng đúp điểm khớp visual. (2) `S_sem` đã dùng `ot_mass_ratio` có positional prior, còn `S_temp` lại phạt thứ tự. (3) `S_cov` và `S_sem` cùng thưởng cho việc không chọn $\bot$. | (1) **`S_ent` bắt buộc dùng video-centered cosine** (`cos(h_u - h_mean, h_v - h_mean)`). (2) Tắt positional prior trong `S_sem` khi bật `S_temp` (`ablation` tách riêng). (3) Đặt mức $\mu_\bot = 0$ rõ ràng và chỉ cho `S_cov` phụ thuộc `(1 - u_k)` (hoặc gộp trực tiếp vào $\mu_\bot = -(1 - \hat{u}_k) \cdot \tau_{\text{cov}}$ để **chỉ 1 số hạng duy nhất**!). (4) `P_contra` chỉ kích hoạt trên vi phạm **độc lập** (`tIoU > 0.85` cho `repeat_of`), không lặp lại phạt thứ tự của `S_temp`. |
| **Score Calibration (Lệch thang điểm)** | Cosine `[-1, 1]`, log-likelihood Allen `[-3, 0]`, `inside_prob` `[0, 1]`, và `LambdaRank` margin có **biên độ khác nhau gấp 5–10×**; cộng thẳng với trọng số tay dễ làm 1 term nuốt toàn bộ! | Chuẩn hóa từng unary/pairwise potential về cùng đơn vị (z-score trong chuỗi hoặc calibrated log-odds trên `train_clean` OOF); học/sweep siêu tham số `(w_s, w_t, w_e, w_r, w_c, w_p)` **chỉ trên `train_clean` / `Tune`**, tuyệt đối không chạm `Valid-Confirm`/`Test`. |
| **Complexity & Search Space Explosion** | Duyệt vét cạn toàn bộ $C^K$ với $C=12, K=6 \implies 2.98 \times 10^6$ (quá chậm); với $K=10 \implies 6.2 \times 10^{10}$ (bùng nổ!). | Giới hạn cứng: (a) Chỉ áp dụng trên **Top-`N` shortlist** (`N <= 5..10`); (b) **Uncertainty-gated candidate pruning**: sự kiện tin cậy cao (`u_k < τ_lock`) giữ $C_k = 1..2$, sự kiện bất định giữ $C_k \le 12$; (c) **Exact DP** `O(K C^2)` (`K=6, C=12 → 864 ops`); (d) **Allen PC** `O(K^3)` (`K=12 → 1,728 ops`); (e) **TRW-S** `O(T · |E_q| · C^2)` (`T=20, |E_q|=15, C=12 → 43,200 ops`); (f) **Linearized FGW** `O(I_fw · (K^2 M + K M^2))` — với `M <= 64, K <= 12` vẫn nhỏ nhưng chậm hơn DP/TRW-S. |
| **Parser Error Sensitivity** | Nếu Track A gán sai `before ↔ after` (đảo chiều) hoặc tách sai `K`, bộ giải `Gq <-> Gv` sẽ khuếch đại lỗi! | Gắn hệ số suy giảm $\gamma_{ij} = \text{conf}_{ij} \cdot (1.0 \text{ nếu explicit, } 0.35 \text{ nếu inferred})$; thêm **stress-test perturbation** cố tình đảo 10% / 20% cạnh thời gian ở ablation để đo độ bền (graceful degradation). |

---

## 5. Xử lý 6 Trường hợp Biên Thời gian Khó

| Trường hợp | Hỗ trợ trong `Gq <-> Gv` |
| :--- | :--- |
| **Partial orders (DAG)** | Factor graph TRW-S giải trực tiếp đồ thị DAG bất kỳ (không ép chuỗi tuyến tính). |
| **Parallel / Simultaneous** | `concurrent_or_overlap` cho phép `o, oi, d, di, s, si, f, fi, eq` và thưởng `inter > 0` thay vì ép rời rạc. |
| **Nested / Contains** | Quan hệ Allen `during/contains/starts/finishes` cho phép sự kiện ngắn nằm gọn bên trong sự kiện dài (ví dụ *answering phone* trong *cooking*). |
| **Repeated actions** | Hai đỉnh `ev_1, ev_2` riêng biệt liên kết bằng `repeat_of` ⇒ phạt `tIoU(u, v) > 0.65` để ép 2 span khác nhau trên trục PTS. |
| **Overlapping events** | `precedes_monotonic` giữ cho `31.3%` cặp GT chồng lấn trong `train_clean` không bị phạt oan, đồng thời `VPG v5` lo phần sắc nét ranh giới cho cặp rời rạc (`Strict FC@1`). |
| **Variable-duration & Missing observations** | Unbalanced OT damping + proposal generator đa thang (`2s`..`0.45*D`) + đỉnh dustbin `⊥` trung tính (`potential = 0` khi thiếu `OCR`/`ASR`/`visual`). |

---

## 6. Thang Ablation Cụ thể cho Track C & Ước lượng Compute

> **Lưu ý trung thực (`AGENTS.md`):** Các con số latency/VRAM dưới đây là **ước lượng lý thuyết dựa trên độ phức tạp toán học và benchmark nền đã đo (`VPG v5 + OT = 477.8 ms / 527.4 MiB`) — chưa đo thực tế cho module `C2–C5` mới.**

| Cấu hình | Mô tả thành phần | Ước lượng Overhead (CPU, Top-5 vid) | VRAM bổ sung | Mục tiêu kiểm chứng |
| :--- | :--- | :--- | :--- | :--- |
| **`C0` — VPG v4 / v5 Baseline** | Không tái định vị hậu kỳ (đã đo: `347.3–349.8 ms`) | `0 ms` (base) | `0 MiB` | Điểm neo (`FC@1 29.00%`, `Strict 8.00%/11.00%`) |
| **`C1` — `vpg_multihyp` + OT + Markov-1 DP** | Cấu hình hiện có (đã đo: `477.8 ms`, `FC@1 29.50%`, `Strict 12.50%`) | `+130.5 ms` *(đã đo)* | `0 MiB` | Điểm neo của OT/DP hiện tại |
| **`C2` — Sparse `Gv` + Allen Factor Graph (DP / TRW-S)** | Thay Markov-1 DP bằng `AllenTemporalFactorGraph` hỗ trợ cạnh không liền kề, `contains/during`, `concurrent_or_overlap`, `repeat_of` | `~+2–15 ms` *(ước lượng CPU)* | `0 MiB` | Cứu `event_identity_confusion`, `repeated collapse`, `simultaneous` & `K>=4/6` |
| **`C3` — + `UNKNOWN` Dustbin & Calibrated Coverage** | Thêm cột dustbin `⊥` cho event thiếu bằng chứng + `S_cov(1 - u_k)` | `~+1–3 ms` *(ước lượng CPU)* | `0 MiB` | Giảm phá sự kiện đúng (`+20/-30` trade-off cũ!) & cải thiện abstention |
| **`C4` — + Centered Entity & OCR/ASR Relation Compatibility** | Thêm `S_ent` (video-centered cosine) + `S_rel` (OCR/ASR PTS hit, missing=`unknown`) | `~+3–10 ms` *(ước lượng CPU, reuse cache)* | `0 MiB` | Tăng độ chính xác phân biệt sự kiện gần giống cùng video & VideoComp `Replace` |
| **`C5` — + Unbalanced FGW Structural Proposal Init** | Thêm FGW linearized proposal có dustbin sự kiện làm đề xuất ứng viên bổ sung vào `Gv` | `~+10–40 ms` *(ước lượng CPU)* | `0 MiB` | Kiểm tra xem cấu trúc cặp có nâng oracle reachability vượt `51.20%` (`Tune 200q`) hay không |

### Ứng viên Prototype Nhanh cho Wave 2 (TDD)
- **Track C Candidate (`C-PROTO-1`):** `src/videntra/localization/graph_grounding.py` — module **CPU-only, zero-new-dependency** (`numpy` + `scipy` đã cài) gồm: (1) dựng Sparse Candidate-Local `Gv` từ outputs VPG/OT/PTS/OCR/ASR hiện có, (2) **Allen-Aware Factor Graph** hỗ trợ đủ 13 quan hệ + `precedes_monotonic` + `concurrent_or_overlap` + `repeat_of` + `UNKNOWN` dustbin, (3) **Exact DP** khi không chu trình / **TRW-S** (`T <= 20`) khi có chu trình, (4) video-centered entity continuity + stress-test parser perturbation. Unit tests so khớp exact brute-force trên đồ thị nhỏ (`K <= 4, C <= 4`), kiểm chứng invariance với `unknown`/missing evidence, kiểm chứng `repeat_of` không collapse, và xác nhận zero double-counting trên synthetic fixtures.

---

## 7. Đề xuất Thứ tự Ưu tiên Thử nghiệm (Phối hợp Tracks A–D)

1. **Prototype 1 (`C-PROTO-1` — Rủi ro thấp, tác động trực tiếp lên `FC@1` & `Strict FC@1`):** Thử nghiệm **Allen-Aware Sparse Factor Graph (`DP`/`TRW-S`) + `UNKNOWN` dustbin + centered entity continuity** ngay trên **cached `VPG v5` outputs của `Tune 200q`** (`0` GPU train time!) để tách bạch lợi ích của thuật toán căn chỉnh so với lỗi parser.
2. **Prototype 2 (`A-PROTO-1` — CPU-only, tấn công câu phức tạp & VI→EN):** Triển khai `QueryRelationGraph v2` (`Vq`, `Eq`, `Aq`) + Allen `O(K^3)` contradiction checker + context-aware coreference + VI-native discourse guard, đo **A0→A5** trên bộ metamorphic `320q` và ghép với `C-PROTO-1` trên `Tune 200q` (và `VideoComp` dev nếu `@coordinator` mở phép).
