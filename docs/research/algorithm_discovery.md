# Khám Phá Thuật Toán Gốc & Lai Định Hướng Theo Lỗi Thực Tế (Algorithm Discovery)

- **Ngày lập:** 2026-12-21
- **Tác giả:** `@scientist-reviewer` (tổng hợp & phản biện chéo từ `@diag-bottleneck` `#10`, `@research-ac` `#11`, `@research-bd` `#9` và kiểm toán mã nguồn trong [`scientific_validity_review.md`](../audit/scientific_validity_review.md)).
- **Nguyên tắc thiết kế:** Không sao chép paper một cách cơ học; mọi đề xuất đều xuất phát trực tiếp từ **bảng điểm nghẽn định lượng (`Tune 200q` + `VPRG Dev N=4,885` + `OV320`)**, vượt qua **5 phản ví dụ chuẩn (`CE-1..CE-5`)**, tránh **đếm trùng (`V-04`)** và **lệch thang điểm chưa hiệu chuẩn (`V-05`)**, và chạy sạch trên **RTX 3060 Laptop 6GB + 32GB RAM**.

---

## 0. Bức tranh Tổng thể 5 Ứng viên Thuật toán (`ALGO-1` .. `ALGO-5`)

| Mã | Tên Thuật toán | Track | Kiểu | Nút thắt Đích (từ `#10` & `VPRG Dev`) | Khắc phục Phản ví dụ | Phân loại Đóng góp Trung thực (Q12) |
| :-: | :--- | :-: | :--- | :--- | :---: | :--- |
| **ALGO-1** | **`MS-Trident-VPG`** — Order-Debiased Multi-Scale Relative-Boundary Pyramid Grounder + Concurrence-Safe Competition | **D** *(Non-Graph #1)* | Neural E2E (`~1.2–1.6 GiB` train) | **Rank #1** (`+62pp` joint center+dur, `middle=51.3%`), **Rank #2** (`<5s` hit `19.9%`, `+4.8–6.2s` over-exp), **Rank #3** (`+17–21pp` Strict), **`CE-2` `40→72`** | `CE-1, CE-2, CE-3, CE-4` | **Candidate Scientific Novelty** |
| **ALGO-2** | **`HubCal-SoftDrop`** — Train-Only Hubness-Calibrated Multi-Scale Clause MaxSim & Concurrence-Aware Drop Alignment | **D** *(Non-Graph #2)* | CPU-First Training-Free / Lightweight | **Rank #5** (`+3.5pp` Tune rerank & **`VPRG Dev N=4,885`** `Para<=3` VR@10 miss `12.7–14.6%`), **Rank #4** (weak visual SNR), VI→EN drift | `CE-1, CE-2, CE-4` | **Adaptation** |
| **ALGO-3** | **`Calibrated-AFG`** — Calibrated Allen-Aware Sparse Factor Graph với Bayes-Log-Odds Dustbin & Anti-Diagonal Cross-Discrimination | **C + B** *(Unified Graph)* | CPU-First Factor Graph (`Exact DP` / `TRW-S`) | **Rank #1/2/3** (joint multi-hyp decoding), **Rank #6** (`43` id-conf, `24` adj-merge, `repeated 8.3%`, `concurrent 40→72`) | `CE-1, CE-2, CE-3, CE-5` | **Candidate Scientific Novelty** |
| **ALGO-4** | **`RelAware-CHNM`** — Relation-Consistent Compositional Hard Negative Mining + Intra-Event Pre→Post Delta & Reliability-Gated Soft-Min | **B** *(Training Regimen)* | Training Loss + Tiny Head (`+0.3 GiB`) | Sửa lỗi `train_vpg_transformer.py#L574-585`, **Rank #6** (`43` id-conf, `repeated 8.3%`), **Rank #5** (`11/18` wrong-top1), `VideoComp` | `CE-1, CE-3, CE-5` | **Adaptation** |
| **ALGO-5** | **`Gq-Lite`** — Zero-New-Dependency Vietnamese-First Discourse, Concurrency, Repeat & Pronoun-Coref Graph với Allen $O(K^3)$ | **A** *(Lean Graph)* | CPU-Only (`< 3 ms`, 0 new deps) | **Rank #8** (`149` `rel_simul_miss`, `68` `before_after`, `12` `repeated`, VI flat `84%→99%`), **Rank #7** (`162/200` pronouns), khử `1,375 ms` LLM tax | `CE-1, CE-2, CE-3, CE-5` | **Engineering / Adaptation** |

> **Cấu trúc Đua Công bằng (Graph vs. Non-Graph):** `ALGO-1` và `ALGO-2` là hai đối thủ **Phi-Đồ-thị (Non-Graph)** hoàn chỉnh, đua trực diện trên cùng dữ liệu, cùng feature store, cùng seed `20261213` với `ALGO-3 + ALGO-5` (Graph) và tổ hợp lai `ALGO-1 + ALGO-3 + ALGO-4`!

---

## 1. `ALGO-1`: `MS-Trident-VPG` (Track D — Non-Graph Challenger #1)

### Trả lời Đầy đủ Cổng Sáng tạo 12 Câu hỏi (Innovation Gate)

- **Q1 (Failure Mode mục tiêu):** Tấn công đồng thời **3 nút thắt lớn nhất**: (1) Joint center displacement + multi-event localization (`>=2ev` miss), (2) Systematic boundary over-expansion trên sự kiện ngắn (`<5s` / `<10s`) và `middle`, và (3) Xung đột Pareto giữa `Strict FC@1` và `concurrent_separated_pairs`.
- **Q2 (Bằng chứng định lượng):**
  - Trên `Tune 200q` ([`core_pipeline_bottleneck_analysis.md`](../audit/core_pipeline_bottleneck_analysis.md)): `92/142 (64.8%)` lỗi là `>=2ev` + `<0.3` region miss (`+62.00 pp` joint center+dur ceiling, trong khi center-only chỉ `+4.50 pp` và dur-only chỉ `+12.50 pp`); `238/318` sự kiện trượt dài `>2× GT`; nhóm `<5s` chỉ đạt `19.9%` (`79.4% > 2× GT`); nhóm `middle` chỉ đạt `51.3%` dù `weak_vis = 14.8%` (thấp hơn `first`/`last`); và `V5+G` làm `concurrent_separated_pairs` vọt từ **`40/209 → 72/209`**.
  - Trên `VPRG Dev (N = 4,885)` ([`round1_hypotheses_and_architecture.md`](round1_hypotheses_and_architecture.md)): `vpg_v5` bị lệch giãn biên hệ thống `st -1.89s`, `ed +4.29s` (`over > 1.5× = 35.2%`), khiến `GT < 10s` chỉ đạt `Cond0.5 = 36.6%` dù oracle lưới `48f` đạt `88.6%`.
- **Q3 (Tại sao cơ chế VIDENTRA hiện tại thất bại về mặt toán học):**
  1. `vpg_transformer.py#L643-L646` nhúng trực tiếp `k_rel_bk = k/(K-1)` và `tau_dev = tau - (k+0.5)/K` vào lưới `sim_meta`, tạo lực kéo tâm cứng về lưới đều (`r = 0.9236` vs GT `0.8851`), phá hủy sự kiện `middle`, lệch tỷ lệ, và đảo thứ tự (`CE-1`).
  2. `vpg_transformer.py#L709-L714` giải mã biên bằng **kỳ vọng softmax toàn cục** $\hat{s}_k = \sum_{m=1}^M p^{\text{start}}_{k,m} \tau_m$ trên 1 lưới phẳng duy nhất: đuôi xác suất nhiễu ở xa kéo $\hat{s}_k$ về sớm (`-1.89s`) và $\hat{e}_k$ về muộn (`+4.29s`), gây phình biên `+5–6s` cho mọi sự kiện ngắn (`CE-4`), đồng thời gây *bimodal expectation collapse* khi có 2 đỉnh.
  3. `vpg_transformer.py#L625-L626` tính `clause_margin = s_fused - s_other_max` trừ max của **mọi** mệnh đề khác kể cả cặp đồng thời/lặp (`CE-2`, `CE-3`), và `compute_strict_disjoint_order_loss` (`#L972-L1037`) chỉ phạt chồng lấn mà không có lực giữ chồng lấn trên cặp GT đồng thời (`31.3%` tập train).
- **Q4 (Cơ chế cốt lõi):** Thay decoder kỳ vọng toàn cục trên lưới phẳng bằng **Kim tự tháp 1D Đa tỷ lệ Neo-Tự-Do với Khoảng cách Biên Tương đối Giới hạn (`Multi-Scale Trident Relative Head`)**, kết hợp **Khử Thiên lệch Vị trí (`Order-Debiased Grid`)**, **Token Nền Rỗng (`Dummy Tokens`)** và **Cạnh tranh Liên-mệnh đề có Cổng Đồng thời (`Concurrence-Safe Gated Competition`)**. Nhờ mỗi tầng tỷ lệ $s \in \{1, 2, 4, 8\}$ chỉ dự đoán khoảng cách cục bộ trong bán kính $B$ bin quanh tâm $(s, t)$, một sự kiện `<5s` ở tầng `s=1` **về mặt vật lý không thể bị khung hình nhiễu ở cách 60s kéo phình**, đồng thời chọn `(s*, t*)` cực đại centerness giải quyết **đồng thời cả tâm lẫn độ dài**!
- **Q5 (Công thức toán học chính xác):**
  1. **Order-Debiased + Concurrence-Safe Grid:** Loại bỏ hoàn toàn `k_rel_bk` và `tau_dev` khỏi `sim_meta`. Cho cặp mệnh đề $(k, j)$, dự đoán cổng loại trừ mềm $g_{kj} \in [0, 1]$ từ `(rel_emb(r_{kj}), cos(t_k, t_j), mean_m(s_k * s_j))`:
     $$g_{kj} = \begin{cases} 0 & \text{nếu } r_{kj} = \text{simultaneous} \\ 1 & \text{nếu } r_{kj} \in \{\text{explicit\_before}, \text{explicit\_after}, \text{repeat\_of}\} \\ \sigma\!\big(w_g^\top [\cos(t_k, t_j),\; \text{coact}_{kj},\; \mathbb{I}(r_{kj}=\text{precedes})]\big) & \text{ngược lại (implicit/unknown)} \end{cases}$$
     Thay `clause_margin` bằng kênh cạnh tranh an toàn đồng thời:
     $$\tilde{m}_{k,m} = s_{k,m} - \max_{j \ne k}\big(g_{kj}\, s_{j,m}\big)$$
     Nối thêm $D_{\text{dummy}} = 4$ vector nền học được vào luồng text trước cross-attention để hấp thụ frame rác (`CG-DETR`, `arXiv:2311.08835`).
  2. **PTS-Aware Multi-Scale Pyramid ($s \in \{1, 2, 4, 8\}$):** Từ lưới tương tác sau axial block $G \in \mathbb{R}^{B \times K \times M \times D_g}$, dựng 4 mức kim tự tháp $G^{(s)} \in \mathbb{R}^{B \times K \times M_s \times D_g}$ ($M_s = \lceil M / s \rceil$) bằng depthwise Conv1d + GroupNorm + SGP gating, đi kèm lưới tọa độ PTS trung tâm thực $\tau^{(s)}_t$ và bước nhảy cục bộ $\Delta\tau^{(s)}_t$ tính trực tiếp từ Voronoi PTS (tôn trọng VFR!).
  3. **Bounded Relative Boundary Distribution (`TriDet`-style, `arXiv:2303.07347`):** Tại mỗi nút $(k, s, t)$, dự đoán xác suất trung tâm $f_{k,s,t} = \sigma(z^f_{k,s,t})$ và 2 phân phối rời rạc trên $B+1$ bin cục bộ ($\delta \in \{0, 1, \dots, B\}$, $B = 12$):
     $$\hat{s}_{k,s,t} = \operatorname{clip}\!\Big(\tau^{(s)}_t - \Delta\tau^{(s)}_t \sum_{\delta=0}^{B} \delta\, P^L_{k,s,t}(\delta),\; 0,\; 1\Big), \quad \hat{e}_{k,s,t} = \operatorname{clip}\!\Big(\tau^{(s)}_t + \Delta\tau^{(s)}_t \sum_{\delta=0}^{B} \delta\, P^R_{k,s,t}(\delta),\; \hat{s}_{k,s,t} + \epsilon_{\min},\; 1\Big)$$
     Tầm phủ cực đại tại tầng $s$: $2 B \Delta\tau^{(s)}$ → tầng $s=1$ chuyên trị `<10s`, tầng $s=4, 8$ chuyên trị `>30s`, **không có đếm trùng** giữa các tầng (mỗi GT được gán đúng tầng có tỷ lệ thời lượng khớp với $[r_{\min}^{(s)}, r_{\max}^{(s)}]$ theo kiểu `ActionFormer`/`FlashVTG`).
  4. **Concurrence-Preserving Dual-Margin Loss:**
     $$\mathcal{L}_{\text{ALGO1}} = \mathcal{L}_{\text{Focal}}(f, f^*) + \lambda_{\text{diou}} \mathcal{L}_{\text{DIoU+W1}}(\hat{b}, b^*) + \lambda_{\text{dfl}} \mathcal{L}_{\text{DFL}}(P^L, P^R) + \lambda_{\text{disj}} \mathcal{L}_{\text{strict\_disj}} + \lambda_{\text{conc}} \mathcal{L}_{\text{conc\_preserve}}$$
     trong đó số hạng mới bảo toàn đồng thời trên các cặp GT thực sự chồng lấn $\mathcal{P}_{\text{ov}} = \{(i, j) : \text{tIoU}(b^*_i, b^*_j) > 0.1\}$:
     $$\mathcal{L}_{\text{conc\_preserve}} = \frac{1}{|\mathcal{P}_{\text{ov}}|} \sum_{(i,j)\in\mathcal{P}_{\text{ov}}} \max\!\Big(0,\; \min\big(0.35,\, 0.5\cdot \text{tIoU}(b^*_i, b^*_j)\big) - \text{tIoU}(\hat{b}_i, \hat{b}_j)\Big)$$
     (Thang đo đồng nhất $[0, 1]$ khớp với $\mathcal{L}_{\text{strict\_disj}}$, không xung đột vì $\mathcal{P}_{\text{disj}} \cap \mathcal{P}_{\text{ov}} = \emptyset$!).
  5. **Multi-Scale Candidate Extraction (Inference):** Với mỗi mệnh đề $k$, thu thập top-$C$ ứng viên sau 1D Soft-NMS trên toàn bộ 4 tầng $(s, t)$ (chấm điểm bởi centerness đã hiệu chuẩn $\tilde{f}_{k,s,t}$): vừa dùng trực tiếp làm đối thủ **Non-Graph thuần túy** (chọn $\arg\max_{s,t} \tilde{f}_{k,s,t}$ + `enforce_monotonic_start_order` nếu cần), vừa có thể xuất trực tiếp thành tập proposal sạch cho `ALGO-3`!
- **Q6 (Khác biệt bản chất so với công trình gần nhất):**
  - `FlashVTG` (*WACV 2025*, `arXiv:2412.13441`) & `TriDet` (*CVPR 2023*, `arXiv:2303.07347`): thiết kế cho **single-query moment retrieval / action localization** trên lưới đều (fixed FPS), **không** có multi-event `K×M` competition, **không** có VFR Voronoi PTS scaling $\Delta\tau^{(s)}_t$, và **không** giải quyết xung đột `disjoint vs implicit concurrent` trong paragraph grounding.
  - `HSCNet` (*CVPR 2023*) / `PR-DETR` (*PR 2026*) / `VPG v5`: vẫn dùng 1 lưới phẳng + global softmax expectation + narrative position bias `k/(K-1)`.
  - `ALGO-1` hợp nhất **PTS-aware Multi-Scale Relative Boundary Distribution** với **Concurrence-Safe Gated Competition** và **Concurrence-Preserving Dual-Margin Loss** cho multi-event VPG.
- **Q7 (Phản ví dụ & Điều kiện thất bại của chính `ALGO-1`):**
  - *Thất bại 1 (Repeated actions `CE-3` ở chế độ Non-Graph độc lập):* Khi chạy độc lập (chọn `argmax` từng clause $k$), 2 mệnh đề giống hệt nhau vẫn có thể chọn cùng 1 đỉnh $(s^*, t^*)$. *Phòng vệ:* (a) `g_{kj} = 1` trên cặp `repeat_of` hoặc khi kiểm chứng bản lai với `ALGO-3` (decoder phạt trùng lặp).
  - *Thất bại 2 (Scale assignment boundary discontinuity):* Sự kiện có độ dài nằm đúng ranh giới 2 tầng (ví dụ `12s`) có thể bị phân tán gradient. *Phòng vệ:* Cho khoảng gán tầng chồng lấn `20%` (`overlap ratio = 0.2`) và cộng `1D-W1` loss liên tục.
  - *Thất bại 3 (Quá ngắn `< 2Δt` ở `48f`):* Nếu video dài `240s` chỉ có `48f` (`Δt = 5s`), tầng `s=1` vẫn bị lượng tử hóa bởi lưới đầu vào. *Phòng vệ:* Chạy inference trên `dense128` (`<2Δt` chỉ còn `4.8%`) như pipeline hiện có.
- **Q8 (Độ phức tạp Thời gian & Bộ nhớ):**
  - Thời gian: $O\big(K \cdot M \cdot \sum_{s\in\{1,2,4,8\}} \frac{1}{s}\big) = O(1.875\, K M)$ — **tuyến tính theo $M$**, nhỏ hơn nhiều so với 2D span head $O(K M^2 / 2)$.
  - Bộ nhớ kích hoạt: $O(B \cdot K \cdot 2M \cdot (D_g + 2B_{\text{bins}}))$.
- **Q9 (Khả thi trên RTX 3060 6GB + 32GB RAM):**
  - Tham số bổ sung cho pyramid + Trident head: `~0.9M` params (tổng model `~3.8M` params).
  - Dự kiến training BF16/FP16 trên `train_clean + train_clean_ext` (`9,207` video, batch buckets giống `vpg_v5`): peak VRAM **`~1.3–1.7 GiB`** (baseline `vpg_v5` đã đo thực tế là `1.12 GiB`), thời gian train ước lượng `~12–18 phút` / seed trên RTX 3060. Inference `~530–650 MiB` VRAM, latency gần tương đương `vpg_v5` (`~350 ms` P50). *(Ghi rõ là ước lượng kiến trúc, bắt buộc đo thực tế khi chạy Wave 2!)*
- **Q10 (Thí nghiệm Bác bỏ Tối thiểu):**
  - Bước 1 (`D2a` — Ablation Khử Position Bias + Dual-Margin trên nền `VPG v5`, chưa đổi head): kiểm chứng liệu bỏ `k_rel_bk`/`tau_dev` + thêm `L_conc_preserve` có kéo `concurrent_separated` từ `72 → <= 45` và nâng `middle` `PE@0.5` `>= +2.0 pp` không.
  - Bước 2 (`D2b` — Thay `frame_head` thành Multi-Scale Trident Pyramid `s={1,2,4,8}`): train 1 seed (`seed=42`) trên `train_clean + ext`, đo trên **`Tune 200q` VÀ `VPRG Dev (N=4,885)`**.
  - **Kill Criterion:** Bác bỏ nếu trên `VPRG Dev`, `over > 1.5×` không giảm ít nhất `-6.0 pp` (từ `35.2%` xuống `< 29%`), HOẶC `GT < 10s Cond0.5` không tăng `>= +4.0 pp` (từ `36.6%` lên `>= 40.6%`), HOẶC `Tune 200q FC@1` không tăng `>= +2.0 pp` so với `VPG v5`.
- **Q11 (Điểm tích hợp sạch trong VIDENTRA):**
  - Module mới gọn: `src/videntra/localization/multiscale_vpg.py` (tái sử dụng `_AxialVPGBlock`, `_compute_voronoi_dtau`, adapters từ `vpg_transformer.py`, xuất đúng schema `pred_spans`, `top_candidates`, `video_match_logit`, `boundary_precision` tương thích 100% với `unified_pipeline.py` và `multievent_evaluator.py`).
- **Q12 (Phân loại Đóng góp Trung thực):** **`Candidate Scientific Novelty`** — cơ chế *PTS-Aware Multi-Scale Relative-Boundary Pyramid + Concurrence-Safe Gated Competition + Dual-Margin Loss* giải quyết trực tiếp xung đột `Strict Disjoint vs. Implicit Concurrent` và lệch giãn biên hệ thống trên VPG đa sự kiện.

---

## 2. `ALGO-2`: `HubCal-SoftDrop` (Track D — Non-Graph Challenger #2, CPU-First)

### Trả lời Đầy đủ Cổng Sáng tạo 12 Câu hỏi (Innovation Gate)

- **Q1 (Failure Mode mục tiêu):** (1) **Rank #5 Retrieval/Reranking Demotion** (`18` ca sai Top-1 trên Tune, `16/18` nằm Top-5; đặc biệt lỗ hổng gallery lớn **`VPRG Dev N=4,885`** nơi `Para <= 3` mất `12.7–14.6%` ngay ở Top-10 — rủi ro `V-03`); (2) **Rank #4 Weak Visual SNR & Distractor Dominance** (`70/318` sự kiện trượt); (3) **VI→EN Lexical Drift** (`Top-5 Jaccard ~0.28`).
- **Q2 (Bằng chứng định lượng):**
  - `Tune 200q` (`#10`): `18/142 (12.7%)` fail là R@1 miss (`100%` trong Top-20, `16/18` trong Top-5), pure rerank win `+3.50 pp` (`7/18` `R0`, `8/17` `V5+G`), `sig400` SNR (`0.768`) yếu hơn nhiều `pe_bigg` (`0.923`).
  - `VPRG Dev (N=4,885)` (`round1_hypotheses_and_architecture.md#L29-L55`): `VR miss > Top10` là `7.85%–13.56%`; riêng `Para <= 3` hụt `12.7–14.6%` và `Vid < 60s` hụt `13.0–18.4%`.
- **Q3 (Tại sao cơ chế hiện tại thất bại về mặt toán học):**
  1. Stage-1 pooling toàn video làm loãng sự kiện ngắn (nếu sự kiện chỉ chiếm 5% video, mean-pool 95% nền rác dìm mất tín hiệu); đồng thời cosine thô bị **hubness** (một số video nền phổ biến luôn gần mọi câu truy vấn).
  2. `temporal_sinkhorn_alignment_score` / `compute_event_frame_ot_alignment` (`selective_relocalization.py#L461-481`) ép tiên nghiệm `(k+0.5)/K` (`CE-1`), khối lượng đều `0.70/K` (`CE-4`), và loại trừ cột `sum_k P_{k,m} <= 1/M` (`CE-2`), còn `Drop-DTW` gốc (`arXiv:2108.11996`) đơn điệu cứng (vỡ ở `CE-1` và `CE-2`).
- **Q4 (Cơ chế cốt lõi):** Chạy **hoàn toàn trên CPU (`0 MiB` VRAM thêm)** trên Top-$N_{\text{cand}}$ (`20–100`) video shortlist:
  1. **Train-Only Query-Bank Hubness Calibration (`QB-Norm / CSLS`):** Chuẩn hóa ma trận tương đồng từng video/frame theo phân phối của ngân hàng truy vấn **`train_clean` duy nhất** (0 transductive leakage giữa các câu eval!).
  2. **Multi-Scale Windowed Clause-MaxSim (khớp đúng kiến trúc pooled embeddings của VIDENTRA):** Tính max similarity của từng mệnh đề $k$ trên các cửa sổ đa tỷ lệ $w \in \{1, 3, 7\}$ frame (bắt được cả sự kiện flash 1 frame lẫn hành động kéo dài 7 frame mà không cần word-token hidden states chưa tồn tại).
  3. **Concurrence-Aware Drop Alignment:** Mở rộng `Drop-DTW` thêm cạnh chuyển **đồng thời không tiến frame `(k-1, m) → (k, m)`** có trọng số chi phí $c^{\text{conc}}_{k-1,k}$ (thấp khi `while`/đồng thời, cao khi `explicit before`), và kết hợp với `MeanMaxSim` qua **Shift-Invariant Log-Softmax Pool Fusion** (tái sử dụng nguyên lý từ `postprocess_vcmr.py`).
- **Q5 (Công thức toán học chính xác):**
  1. **Train-Only Hubness Calibration:** Với ngân hàng truy vấn chuẩn hóa $\mathcal{Q}_{\text{train}}$ (lấy ngẫu nhiên $N_Q = 2,000$ mệnh đề cố định từ `train_clean`, seed cố định), với mỗi video $V$ và frame $m$ trên backbone $b$, tính sẵn offline $(\mu^{(b)}_{V,m}, \sigma^{(b)}_{V,m})$ của phân bố $\{\langle q', v^{(b)}_m\rangle : q' \in \mathcal{Q}_{\text{train}}\}$. Khi truy vấn $q = \{c_1, \dots, c_K\}$ đến:
     $$\tilde{s}^{(b)}_{k,m} = \frac{\langle t^{(b)}_k, v^{(b)}_m\rangle - \mu^{(b)}_{V,m}}{\sigma^{(b)}_{V,m} + \epsilon}$$
     Hợp nhất đa backbone (không dùng GT) theo trọng số cố định hoặc entropy nghịch đảo: $\tilde{s}_{k,m} = \sum_b \alpha_b \tilde{s}^{(b)}_{k,m}$.
  2. **Multi-Scale Windowed Clause-MaxSim:** Với cửa sổ $w \in \{1, 3, 7\}$, đặt $\bar{s}^{(w)}_{k,m} = \frac{1}{w}\sum_{j=0}^{w-1} \tilde{s}_{k, m+j}$. Điểm phi-thứ-tự (an toàn `CE-1`, `CE-2`, dịch VI):
     $$S_{\text{MS-LI}}(q, V) = \frac{1}{K} \sum_{k=1}^K \max_{w \in \{1,3,7\}} \max_{m} \bar{s}^{(w)}_{k,m}$$
  3. **Concurrence-Aware Drop-DTW:** Đặt $C_{k,m} = -\tilde{s}_{k,m}$ và ngưỡng loại nền động $d_m^{\text{drop}} = -\text{quantile}_{p}(\{\tilde{s}_{k,m}\}_k)$ ($p = 0.5$ hoặc hằng số chuẩn hóa $z_{\text{drop}} = 0.25$). Quy hoạch động `softmin_γ` mở rộng thêm bước chuyển đồng thời:
     $$D^{\text{match}}_{k,m} = C_{k,m} + \operatorname{softmin}_\gamma\!\Big(D^{\text{match}}_{k-1,m-1},\; D^{\text{drop}}_{k-1,m-1},\; D^{\text{match}}_{k,m-1},\; \underbrace{D^{\text{match}}_{k-1,m} + c^{\text{conc}}_{k-1,k}}_{\text{cho phép sự kiện đồng thời!}}\Big)$$
     $$D^{\text{drop}}_{k,m} = d_m^{\text{drop}} + \operatorname{softmin}_\gamma\!\Big(D^{\text{match}}_{k,m-1},\; D^{\text{drop}}_{k,m-1}\Big)$$
     (Chạy theo thứ tự topo của `Gq-Lite` nếu có `after` tường minh; $c^{\text{conc}} = 0$ khi `simultaneous`, $+\infty$ khi `explicit_before`/`repeat_of`, và $\delta_{\text{soft}} \approx 0.3$ khi dấu `. ` ngầm định).
  4. **Calibrated Pool Rerank Fusion (bất biến tịnh tiến — giải quyết `V-05`):** Trên tập Top-$N_{\text{cand}}$ video ứng viên:
     $$\text{Score}(q, V_n) = \lambda_0 \log\operatorname{softmax}_\tau(\mathbf{s}_{\text{base}})_n + \lambda_1 \log\operatorname{softmax}_\tau(\mathbf{S}_{\text{MS-LI}})_n + \lambda_2 \log\operatorname{softmax}_\tau(-\mathbf{D}^{\text{total}}/K)_n + \lambda_3 \log\operatorname{softmax}_\tau(\mathbf{s}_{\text{vpg\_match}})_n$$
     với $(\lambda_0..\lambda_3, \tau)$ học bằng logistic / ListNet trên `train_clean` OOF (`0` tuning trên `Valid-Confirm`).
- **Q6 (Khác biệt bản chất so với công trình gần nhất):**
  - `QB-Norm` (Bogolin et al., *CVPR 2022*, `arXiv:2112.12777`) & `HAT-VTR` (*ICLR 2026*, `arXiv:2604.20851`): dùng hubness normalization ở mức toàn video; `ALGO-2` đưa xuống mức **frame-wise** với ngân hàng chỉ từ `train_clean` (zero transductive leakage).
  - `Video-ColBERT` (`arXiv:2503.19009`): đòi hỏi token-level cross-encoding mới; `ALGO-2` thích nghi trực tiếp lên **multi-scale windowed pooled embeddings** có sẵn của VIDENTRA (`0` re-extraction!).
  - `Drop-DTW` (*NeurIPS 2021*, `arXiv:2108.11996`): đơn điệu nghiêm ngặt; `ALGO-2` bổ sung chuyển trạng thái đồng thời có cổng $c^{\text{conc}}$ để không vi phạm `CE-2`.
- **Q7 (Phản ví dụ & Điều kiện thất bại):**
  - *Thất bại 1 (Non-adjacent `after` / DAG có nhánh):* Nếu `E2` phải nằm trước `E0` còn `E1` đồng thời `E2`, chuỗi 1D không biểu diễn đủ mọi DAG. *Phòng vệ:* Khi `Gq-Lite` báo DAG phân nhánh phức tạp, đặt $\lambda_2 \to 0$ (tự động lùi về `S_MS-LI` bất biến thứ tự).
  - *Thất bại 2 (OOD domain shift giữa `train_clean` query bank và domain ngoài như YouCook2):* Nếu query bank chỉ gồm ActivityNet, z-score có thể lệch nhẹ trên YouCook2. *Phòng vệ:* Kiểm tra độ nhạy trên cả `Tune 200q` (có 20 YC2 distractors) và `VPRG Dev (N=4,885)`.
- **Q8 (Độ phức tạp Thời gian & Bộ nhớ):**
  - Offline: $O(N_{\text{vid}} \cdot M \cdot N_Q)$ tính 1 lần lưu thành 2 mảng float16 `(N_vid, M)` ($\approx 1.2\text{ MB}$ cho `4,885` video × `48f`).
  - Online CPU: $O(N_{\text{cand}} \cdot K \cdot M)$ — với $N_{\text{cand}}=50, K=6, M=48$: `~14,400` ops → **`< 5–10 ms`/query trên CPU**, `0 MiB` VRAM.
- **Q9 (Khả thi RTX 3060 6GB + 32GB RAM):** **100% CPU-only**, `0 MiB` VRAM, `< 50 MB` RAM, chạy kiểm chứng trên toàn bộ `VPRG Dev (400q × 4,885v)` chỉ trong vài chục giây!
- **Q10 (Thí nghiệm Bác bỏ Tối thiểu):**
  - Chạy ngay trên **cached features của `Tune 200q` VÀ `VPRG Dev (N=4,885)`** (0 GPU train): tách từng bước `Base` → `+Train-Only Frame Hubness` → `+Multi-Scale Clause MaxSim` → `+Concurrence Drop-DTW` → `+VPG Match Log-Softmax Fusion`.
  - **Kill Criterion:** Bác bỏ nếu trên `VPRG Dev (N=4,885)`, `VR@10` không tăng `>= +1.0 pp` HOẶC `R@10 IoU>0.5` không tăng `>= +0.8 pp` (`CI95_low > 0`), HOẶC trên `Tune 200q` làm tụt `VH@1` / `FC@1`.
- **Q11 (Điểm tích hợp sạch trong VIDENTRA):**
  - Module mới: `src/videntra/retrieval/hubcal_alignment.py`; gọi tại bước shortlist reranking trong `src/videntra/retrieval/unified_pipeline.py` và script `scripts/eval_vprg_benchmark.py` (kết nối tự nhiên với `H1-T1` trong `round1_hypotheses_and_architecture.md`).
- **Q12 (Phân loại Đóng góp Trung thực):** **`Adaptation`** — kết hợp nguyên lý không rò rỉ (`QB-Norm`, `Drop-DTW` mở rộng đồng thời, `log-softmax` pool calibration) cho bài toán multi-event retrieval gallery lớn trên CPU.

---

## 3. `ALGO-3`: `Calibrated-AFG` (Track C + Track B Unified — Graph Champion)

### Trả lời Đầy đủ Cổng Sáng tạo 12 Câu hỏi (Innovation Gate)

- **Q1 (Failure Mode mục tiêu):** Tấn công (1) **Rank #3 Strict Non-Overlap Gap** (`+17–21 pp` trên `Tune 200q`) **mà không phá cặp đồng thời** (`40→72` của `V5+G`), (2) **Rank #6 Cross-Event Consistency** (`43` event identity confusion, `24` adj-merge, `6` dup-span, `repeated` `FC@1 = 8.3%`), và (3) **Joint multi-hypothesis decoding** trên tập ứng viên đa nguồn (từ `VPG v5` hoặc `ALGO-1`).
- **Q2 (Bằng chứng định lượng):**
  - `Tune 200q` (`#10`): `42/184 (22.8%)` lỗi Strict trên `R0` (`34/175` trên `V5+G`) là Mono PASS → Strict FAIL (`448` cặp overlap, median `3.197s`); `43` sự kiện khớp nhầm GT sự kiện khác trong cùng video; `24` truy vấn bị gộp sự kiện kế cận; `12` truy vấn `repeated` chỉ đạt `FC@1 = 8.3%` (`Strict = 0%`).
  - Lịch sử Phase 6 (`experimental_findings.md`): `CandidateSpanQualityScorer` 1D không cấu trúc phá `30` sự kiện đúng để cứu `20` sai (`anchor = 0`), và phạt overlap cứng hậu kỳ kéo `FC@1` tụt `29.5% → 23.5%`.
- **Q3 (Tại sao cơ chế hiện tại thất bại về mặt toán học):**
  1. `decode_multicandidate_chain_dp` (`selective_relocalization.py#L1010-L1129`) chỉ là **Markov bậc 1** (`(k-1, k)`): mù hoàn toàn trước ràng buộc phi liền kề (`E0 before E2`, `repeat_of(E0, E2)`, `same_entity(E0, E3)`).
  2. Cộng trực tiếp điểm unary `[0, 1]` bị **đếm trùng 3 lần tín hiệu VLM** (`sim_sig + p_mass + ip_sig + ot_ratio`) với hằng số phạt cứng `-2.5`, `-1.2`, `+0.15` chưa hiệu chuẩn (`V-04`, `V-05`).
  3. Không có trạng thái `UNKNOWN` ($\bot$) hiệu chuẩn theo Bayes log-odds nên buộc phải chọn 1 span ngay cả khi sự kiện bị che khuất (`not_visible`), kéo sụp các sự kiện lân cận.
- **Q4 (Cơ chế cốt lõi):** Hợp nhất toàn bộ Track B + Track C thành **1 Đồ thị Nhân Thưa Hiệu Chuẩn (`Calibrated Allen-Aware Sparse Factor Graph`)** chạy trên CPU chỉ cho Top-$N$ (`N <= 5`) video ứng viên:
  - Dùng **1 thế năng unary duy nhất đã hiệu chuẩn log-odds** + **đỉnh dustbin $\bot$ có thế năng đúng bằng Bayes log-odds của `EventUncertaintyEstimator`** (xóa sổ hoàn toàn đếm trùng `S_cov`!).
  - Dùng **4 thế năng cặp trực giao tuyệt đối** (Allen mềm + **Anti-Diagonal Cross-Discrimination** sửa lỗi đếm trùng đại số của `#9` + Video-Centered Observability-Gated Entity Continuity + Repeated Non-Collapse).
  - Giải bằng **Exact Viterbi DP** khi đồ thị là cây/chuỗi và **TRW-S (Kolmogorov, TPAMI 2006)** khi có chu trình (đảm bảo hội tụ cận dưới đối ngẫu!), với **toàn bộ 5 trọng số học bằng Structured-Margin trên `train_clean` OOF** (không chỉnh tay!).
- **Q5 (Công thức toán học chính xác):**
  Cho đồ thị truy vấn `Gq-Lite` có $K$ sự kiện, mỗi sự kiện có tập ứng viên $\mathcal{C}_k \cup \{\bot\}$ ($|\mathcal{C}_k| \le C \le 12$, luôn có ứng viên `0` là đề xuất gốc và tối đa $C-1$ đề xuất đa tỷ lệ khử trùng `tIoU < 0.90`). Tìm phép gán $\pi = (u_1, \dots, u_K)$ cực đại hóa năng lượng chuẩn hóa:
  $$E(\pi \mid G_q, G_v; \mathbf{w}) = \sum_{k=1}^K \phi_{\text{unary}}(k, u_k) + \sum_{(i,j)\in E_q^{\text{pair}}} \mathbf{w}^\top \boldsymbol{\psi}(i, j; u_i, u_j)$$
  1. **Calibrated Unary + Exact Bayes-Log-Odds Dustbin (0 đếm trùng `S_cov`):**
     $$\phi_{\text{unary}}(k, u) = \begin{cases} \operatorname{logit}\big(\hat{p}_{\text{hit}}(k, u)\big) & \text{nếu } u \in \mathcal{C}_k \\ \operatorname{logit}\big(\hat{u}_k\big) = \log\dfrac{\hat{u}_k}{1 - \hat{u}_k} & \text{nếu } u = \bot \end{cases}$$
     trong đó $\hat{p}_{\text{hit}}(k, u) \in (0, 1)$ là xác suất $P(\text{tIoU} \ge 0.5)$ đã hiệu chuẩn Platt trên `train_clean` OOF (từ 1 nguồn duy nhất: `ALGO-1` centerness hoặc calibrated VPG+curve classifier), và $\hat{u}_k \in (0, 1)$ là xác suất lỗi $P(\text{tIoU} < 0.5)$ từ `EventUncertaintyEstimator` đã hiệu chuẩn OOF (`ECE = 0.0711`). Khi sự kiện có độ tin cậy cao ($\hat{u}_k \to 0.05$), $\phi(k, \bot) \approx -2.94$ (không bao giờ chọn $\bot$); khi mờ/bất định cao ($\hat{u}_k \to 0.85$), $\phi(k, \bot) \approx +1.73$ (tự nhiên nhường chỗ thay vì phá các sự kiện lân cận!).
  2. **4 Thế năng Cặp Trực giao $\boldsymbol{\psi} = [\psi_{\text{Allen}}, \psi_{\text{anti}}, \psi_{\text{ent}}, \psi_{\text{rep}}]^\top$** (bằng **`0` tuyệt đối** nếu $u_i = \bot$ hoặc $u_j = \bot$):
     - **Allen Soft-Relation $\psi_{\text{Allen}}(i, j; u_i, u_j)$:** Tính xác suất mềm theo khoảng thời gian thực PTS của $(u_i, u_j)$ với dung sai $\tau = \max(0.5\text{s}, 0.015 D)$:
       - `explicit_before`: phạt đảo thứ tự $-\frac{\max(0, s_i - s_j) + \max(0, e_i - e_j)}{D}$ và phạt chồng lấn mềm $-\max(0, \text{ov\_frac} - 0.10)$.
       - `precedes_monotonic` (mặc định câu `. `): phạt đảo start/end, **KHÔNG phạt chồng lấn** khi có bằng chứng đồng thời thị giác $\text{coact}_{ij} > \theta_{\text{co}}$ (ngăn tái diễn lỗi `40→72`!), chỉ phạt chồng lấn cao `tIoU > 0.65` để chống gộp.
       - `concurrent_or_overlap` / `during` / `contains`: thưởng $\min(1, \text{inter} / \min(\text{dur}_i, \text{dur}_j)) - 0.5$.
       - `unknown`: $\equiv 0$.
     - **Anti-Diagonal Cross-Discrimination $\psi_{\text{anti}}(i, j; u_i, u_j)$ (Sửa lỗi đếm trùng `#9`!):**
       $$\psi_{\text{anti}}(i, j; u_i, u_j) = -\frac{1}{2}\Big(\tilde{s}(t_i, h_{u_j}) + \tilde{s}(t_j, h_{u_i})\Big)$$
       trong đó $\tilde{s}$ là cosine đã z-chuẩn hóa theo video. Trực giao 100% với unary $\tilde{s}(t_i, h_{u_i}) + \tilde{s}(t_j, h_{u_j})$: trừng phạt trực tiếp trường hợp span gán cho sự kiện $j$ lại khớp văn bản của sự kiện $i$ (`43` ca event identity confusion!).
     - **Video-Centered Observability-Gated Entity Continuity $\psi_{\text{ent}}(i, j; u_i, u_j)$:**
       $$\psi_{\text{ent}}(i, j; u_i, u_j) = a_{ij} \cdot (1 - \hat{u}_i)(1 - \hat{u}_j) \cdot \Big\langle \operatorname{norm}(h_{u_i} - \bar{h}_V),\; \operatorname{norm}(h_{u_j} - \bar{h}_V) \Big\rangle$$
       Chỉ kích hoạt khi `Gq-Lite` xác nhận `same_entity` tin cậy ($a_{ij} > 0$); tự về `0` khi thiếu bằng chứng (`CE-5`).
     - **Repeated-Action Non-Collapse $\psi_{\text{rep}}(i, j; u_i, u_j)$ (`CE-3`):**
       $$\psi_{\text{rep}}(i, j; u_i, u_j) = -\mathbb{I}\big[\text{repeat\_of}(i, j) \vee (\cos(t_i, t_j) > 0.78 \wedge r_{ij} \ne \text{sim})\big] \cdot \max\big(0,\, \text{tIoU}(u_i, u_j) - 0.35\big)$$
  3. **Học Trọng số Structured-Margin trên `train_clean` OOF (không chỉnh tay!):**
     $$\min_{\mathbf{w} \ge 0} \frac{\lambda}{2}\|\mathbf{w}\|_2^2 + \frac{1}{N_{\text{tr}}} \sum_{n=1}^{N_{\text{tr}}} \max_{\pi} \Big[E(\pi; \mathbf{w}) - E(\pi^*_n; \mathbf{w}) + \Delta_{\text{loss}}(\pi, \pi^*_n)\Big]_+$$
     với $\pi^*_n$ là gán oracle trong tập ứng viên của mẫu `train_clean` $n$, và $\Delta_{\text{loss}}(\pi, \pi^*_n) = \frac{1}{K}\sum_k (1 - \text{tIoU}(u_k, b^*_k)) + 0.5\cdot \text{strict\_viol}(\pi)$. Vì $\mathbf{w} \in \mathbb{R}_{\ge 0}^5$ chỉ có **5 tham số vô hướng**, hoàn toàn chống overfit và học trong `< 5 giây` CPU!
  4. **Bộ giải Lai:** Nếu đồ thị $E_q^{\text{pair}}$ không chu trình → **Exact Viterbi DP** $O(K C^2)$; nếu có chu trình → **TRW-S** tối đa $T = 20$ vòng ($O(T |E_q^{\text{pair}}| C^2)$), trả về span hậu kỳ (`⊥` → fallback an toàn về đề xuất gốc có gắn cờ `status="low_confidence_unknown"` khi xuất API, không làm rỗng evaluator).
- **Q6 (Khác biệt bản chất so với công trình gần nhất):**
  - `TRW-S` (Kolmogorov, *TPAMI 2006*) & `Allen's Interval Algebra` (*CACM 1983*): là thuật toán suy luận/logic nền tảng tổng quát.
  - `G2L` (*ICCV 2023 Oral*, `arXiv:2307.14277`): xử lý overlap trong không gian đặc trưng neural, không dùng factor graph giải mã đa ứng viên có `UNKNOWN` dustbin.
  - `ALGO-3` kết hợp **Bayes-Log-Odds Dustbin** (gắn trực tiếp với `EventUncertaintyEstimator` OOF), **Anti-Diagonal Cross-Discrimination** (khử đếm trùng đại số của $\langle \Delta v, \Delta t\rangle$), **Allen Soft-Relation bảo toàn đồng thời thị giác**, và **5-parameter Structured-Margin weight learning** trên `train_clean` OOF.
- **Q7 (Phản ví dụ & Điều kiện thất bại):**
  - *Thất bại 1 (Proposal Ceiling):* Nếu không có ứng viên nào trong $\mathcal{C}_k$ có `tIoU >= 0.5`, `ALGO-3` không thể tự tạo span mới. *Phòng vệ:* Thiết kế ghép trực tiếp lên top-$C$ ứng viên đa tỷ lệ của **`ALGO-1` (`MS-Trident-VPG`)**!
  - *Thất bại 2 (Parser đảo chiều `before ↔ after`):* Nếu `Gq-Lite` gán sai cạnh `explicit_before`, $\psi_{\text{Allen}}$ phạt ngược. *Phòng vệ:* Gắn hệ số suy giảm $\gamma_{ij}$ theo `explicit vs inferred` và chạy bắt buộc **10% / 20% edge-flip stress test** ở ablation.
  - *Thất bại 3 (Anti-diagonal phạt nhầm hai câu gần đồng nghĩa trong `repeated`):* Nếu $t_i \approx t_j$ (`cos > 0.78`), $\tilde{s}(t_i, h_{u_j})$ tự nhiên cao! *Phòng vệ:* Tắt $\psi_{\text{anti}}(i, j) \equiv 0$ bất cứ khi nào $\cos(t_i, t_j) > 0.75$ hoặc có cạnh `repeat_of` (nhường cho $\psi_{\text{rep}}$ xử lý!). **(Đây là phát hiện phản ví dụ tinh tế giúp cứu toàn bộ nhóm `repeated`!)**
- **Q8 (Độ phức tạp Thời gian & Bộ nhớ):**
  - Chuỗi/cây: $O(K C^2)$. Đồ thị có chu trình: $O(T |E_q^{\text{pair}}| C^2)$ với $K \le 12, C \le 12, |E_q| \le 20, T \le 20 \implies \le 57,600$ phép cộng ma trận nhỏ.
  - Bộ nhớ: $O(|E_q| C^2)$ float64 (`< 1 MB` RAM).
- **Q9 (Khả thi RTX 3060 6GB + 32GB RAM):** **100% CPU-only (`0 MiB` VRAM)**, ước lượng **`~2–10 ms`/video** cho Top-5 video (chỉ tái sử dụng embeddings đã cache).
- **Q10 (Thí nghiệm Bác bỏ Tối thiểu):**
  - Bước 1 (Unit test toán học): Kiểm tra **exact parity với brute-force** trên đồ thị nhỏ `K <= 4, C <= 4`, kiểm tra đủ `CE-1..CE-5`, kiểm tra invariance với `unknown`.
  - Bước 2 (Offline Protocol A trên cached `VPG v5` predictions + capture của `Tune 200q`, `0` GPU): So sánh trực tiếp `VPG v5 + Markov-1 DP` vs `VPG v5 + Calibrated-AFG` (`w` học chỉ trên `train_clean` OOF!).
  - **Kill Criterion:** Bác bỏ nếu `Calibrated-AFG` không giảm `concurrent_separated_pairs` từ `72 → <= 50` trong khi giữ hoặc tăng `Strict FC@1 >= 12.5%` và `FC@1 >= 30.0%`, HOẶC làm tăng số sự kiện bị phá vượt quá số sự kiện được cứu (`net <= 0`).
- **Q11 (Điểm tích hợp sạch trong VIDENTRA):**
  - Module mới: `src/videntra/localization/calibrated_afg.py` (tái sử dụng `EventUncertaintyEstimator` và thay thế/mở rộng `decode_multicandidate_chain_dp` trong `selective_relocalization.py` qua cờ cấu hình sạch).
- **Q12 (Phân loại Đóng góp Trung thực):** **`Candidate Scientific Novelty`** — cơ chế *Bayes-Log-Odds Dustbin + Anti-Diagonal Cross-Discrimination (tự ngắt trên câu lặp) + Allen TRW-S học trọng số Structured-Margin* giải quyết cả 3 vấn đề kinh điển: double-counting, uncalibrated potentials, và non-adjacent multi-event consistency.

---

## 4. `ALGO-4`: `RelAware-CHNM` (Track B — Counterfactual Training Regimen)

### Trả lời Đầy đủ Cổng Sáng tạo 12 Câu hỏi (Innovation Gate)

- **Q1 (Failure Mode mục tiêu):** Sửa lỗi `torch.roll` đã xác minh tại `scripts/train_vpg_transformer.py#L574-L585`, tấn công **Rank #6** (`43` identity confusion, `repeated` `FC@1 = 8.3%`), **Rank #5** (`11/18` ca sai Top-1 mà ngay cả video vàng cũng trượt grounding), và nâng năng lực tổ hợp (`Order`/`Replace`/`Mismatch`).
- **Q2 (Bằng chứng định lượng):**
  - Kiểm tra mã nguồn `scripts/train_vpg_transformer.py#L574-L585`: hoán vị `torch.roll(..., shifts=1)` giữ nguyên `rel_ids` gốc và không lọc cặp chồng lấn (`31.3%` cặp `train_clean` chồng lấn → tạo nhãn negative giả!).
  - `Tune 200q` (`#10`): `43` event identity confusions, `repeated FC@1 = 8.3%`, `11/18` video vàng xếp dưới hạng 1 có chuỗi dự đoán trượt.
- **Q3 (Tại sao cơ chế hiện tại thất bại):**
  1. `torch.roll` không cập nhật `rel_ids` và không loại trừ cặp đồng thời → nhiễu gradient cho `video_match_logit`.
  2. Không có partial-chain negative (chỉ có 1 video khác hoàn toàn) → `video_match_logit = 0.65*mean + 0.35*min` (`vpg_transformer.py#L749`) học lối tắt khớp trung bình thay vì kiểm tra đủ mọi sự kiện, đồng thời `min` cứng bị sụp khi 1 sự kiện mờ (`not_visible`).
  3. `motion_token_proj` chỉ thấy sai phân 1–2 frame kề nhau, không có mục tiêu phân biệt chiều thời gian tiến vs ngược (`forward vs reversed`).
- **Q4 (Cơ chế cốt lõi):** Thay thế cụm negative sampling lỗi bằng **4 loại Counterfactual Hard Negatives sạch trên `train_clean + train_clean_ext`** (cập nhật đúng `rel_ids` & lọc cặp disjoint) + **Intra-Event Pre→Post Transition Head** (trực giao hoàn toàn với $v^{\text{in}}$) + **Reliability-Gated Soft-Min Video Match Head**.
- **Q5 (Công thức toán học chính xác):**
  1. **4 Counterfactual Negatives (100% `train_clean + ext`, 0 leakage):**
     - `N1 (Disjoint Order-Swap)`: Chọn ngẫu nhiên 1 cặp $(i, j)$ có $e^*_i \le s^*_j$ và $\cos(t_i, t_j) < 0.80$; hoán vị `clause_embs`, `word_shares`, và **tính lại `rel_ids` tương ứng**.
     - `N2 (Video Reversal)`: Nếu chuỗi có ít nhất 1 cặp disjoint với khoảng cách $\ge 0.05 D$, đảo ngược `frame_embs.flip(dims=[1])` và `pts' = D - pts.flip(dims=[1])`.
     - `N3 (Single-Clause Partial-Chain Swap)`: Chọn 1 mệnh đề $k$ và thay bằng mệnh đề gần nhất trong khoảng $0.45 \le \cos \le 0.78$ từ Top-1 hard-negative video trong batch (giữ nguyên `K-1` mệnh đề đúng!).
     - `N4 (Synthetic Repeat-Duplication)`: Trên chuỗi không có hành động lặp ($\max_{i \ne j}\cos(t_i, t_j) < 0.75$), nhân đôi 1 mệnh đề thành `[..., c_k, c_k, ...]` làm negative chống sập 2 mệnh đề vào 1 span.
  2. **Orthogonal Intra-Event Pre→Post Transition Feature:** Với mỗi sự kiện $k$, tách 2 cửa sổ viền ngoài $v_k^{\text{pre}} \in [s_k - \delta, s_k]$ và $v_k^{\text{post}} \in [e_k, e_k + \delta]$ (rời hoàn toàn khỏi $v_k^{\text{in}}$ → **0 đếm trùng** với unary similarity!). Tính vector chuyển trạng thái $\Delta v_k = \operatorname{norm}(v_k^{\text{post}} - v_k^{\text{pre}})$ nạp vào `match_head` (zero-init residual). Dưới phép đảo ngược `N2`, $\Delta v_k \mapsto -\Delta v_k$, cung cấp tín hiệu định hướng sạch!
  3. **Reliability-Gated Soft-Min Video Match Head (tuân thủ `not_visible != non_existent`):**
     Thay `0.65*mean + 0.35*min` bằng Soft-Min có trọng số quan sát $r_k = \sigma(z^{\text{obs}}_k) \in (0, 1)$ (học từ `boundary_precision` & `in_vs_out_contrast`, không từ GT):
     $$m_{\text{vid}} = 0.65\,\frac{\sum_k r_k\, m_k}{\sum_k r_k + \epsilon} - 0.35\,\frac{1}{\beta}\log\Big(\frac{\sum_k r_k\, e^{-\beta m_k}}{\sum_k r_k + \epsilon}\Big)$$
     Khi 1 mệnh đề bị mờ/khuất ($r_k \to 0$), nó không kéo sụp cả video; ngược lại khi 1 mệnh đề bị thay sai rõ ràng trong `N3` ($r_k$ cao, $m_k \ll 0$), soft-min phạt rất mạnh!
  4. **Compositional Margin Loss:**
     $$\mathcal{L}_{\text{CHNM}} = \text{BCE}(m_{\text{vid}}^+, 1) + \sum_{n \in \{N1, N2, N3, N4\}} w_n \operatorname{Softplus}\!\Big(3.0\big(\mu_n - (m_{\text{vid}}^+ - m_{\text{vid}}^{(n)})\big)\Big)$$
     với $\mu_{N3} = 0.30$ (partial-chain) và $\mu_{N1,N2,N4} = 0.45$.
- **Q6 (Khác biệt bản chất so với công trình gần nhất):** Kết hợp `TACT` (*CVPR 2023*, `arXiv:2301.02074`), `Paxion` (*NeurIPS 2023*, `arXiv:2305.10683`), `VELOCITI` (`arXiv:2410.10889`) và `ChangeIt` (*CVPR 2022*, `arXiv:2203.11637`), nhưng đưa thêm **ràng buộc lọc disjoint bảo toàn 31.3% cặp đồng thời**, **Pre→Post viền ngoài trực giao với `v_in`**, và **Reliability-Gated Soft-Min** khớp bất biến `unknown` của VIDENTRA.
- **Q7 (Phản ví dụ & Điều kiện thất bại):**
  - *Thất bại 1 (Video đối xứng thời gian):* Hành động tuần hoàn (*"jumping jacks"*, *"swaying"*) khi đảo ngược vẫn hợp lệ → `N2` tạo false negative. *Phòng vệ:* Chỉ áp dụng `N2` khi có ít nhất 2 sự kiện khác nhau về ngữ nghĩa ($\cos(t_i, t_j) < 0.70$) và cách nhau rõ ràng (`gap >= 0.05 D`).
  - *Thất bại 2 (Over-regularize làm giảm grounding loss):* Quá nhiều negative steps làm loãng gradient cho `L_DIoU`. *Phòng vệ:* Chỉ chạy 1 counterfactual luân phiên mỗi `neg_every = 2` step và giữ tổng trọng số `<= 0.35`.
- **Q8 (Độ phức tạp):** Thêm đúng 1 forward pass counterfactual mỗi 2 training steps (`~+25%` thời gian train, **`+0 ms` latency inference** vì negative sampling chỉ chạy lúc train; Pre→Post head chỉ tốn `< 0.5 ms` inference!).
- **Q9 (Khả thi RTX 3060 6GB + 32GB RAM):** Dự kiến thêm **`~0.25–0.40 GiB` VRAM** lúc train (tổng `~1.5–1.9 GiB` khi ghép với `ALGO-1`, sâu dưới trần `4.5 GiB`), `0` bước giải mã thêm lúc inference.
- **Q10 (Thí nghiệm Bác bỏ Tối thiểu):**
  - Tách đúng 1 biến: Huấn luyện `VPG v5` (hoặc `ALGO-1`) có vs không có `RelAware-CHNM` (cùng seed `42`, cùng epochs trên `train_clean + ext`).
  - **Kill Criterion:** Bác bỏ nếu `VH@1` / `VPRG Dev VR@10` (sau match rerank) không tăng `>= +0.5 pp`, HOẶC `VideoComp` dev `Order/Replace` không tăng `>= +2.0 pp`, HOẶC làm tụt `PE@0.5` quá `-0.5 pp`.
- **Q11 (Điểm tích hợp sạch trong VIDENTRA):**
  - Sửa trực tiếp khối negative sampling trong `scripts/train_vpg_transformer.py#L550-L586` (qua hàm helper thuần testable `src/videntra/localization/counterfactual_negatives.py`) + tùy chọn `use_prepost_transition` trong `vpg_transformer.py` / `multiscale_vpg.py`.
- **Q12 (Phân loại Đóng góp Trung thực):** **`Adaptation`** (sửa bug huấn luyện thực tế + thích nghi nguyên lý counterfactual learning có kiểm soát đồng thời & reliability gating).

---

## 5. `ALGO-5`: `Gq-Lite` (Track A — Lean Surgical Query Relation Graph)

### Trả lời Đầy đủ Cổng Sáng tạo 12 Câu hỏi (Innovation Gate)

- **Q1 (Failure Mode mục tiêu):** **Rank #8 & #7** — (1) Phát hiện quan hệ đồng thời tường minh/bán-tường minh, đảo thứ tự đa mệnh đề (`after/before`, `68q`), và hành động lặp (`repeated`, `12q`, `FC@1 = 8.3%`); (2) Giải quyết đại từ liên mệnh đề (`162/200q` `k>0`) mà **không cần gọi `Qwen2.5-1.5B` (`1,375 ms`)**; (3) Bảo toàn cấu trúc tiếng Việt trước dịch (`84% → 99%`).
- **Q2 (Bằng chứng định lượng):**
  - `#10`: `Tune 200q` có `k_mismatch = 0/200`, nhưng `68q` `before_after`, `64q` `while_simultaneous`, `12q` `repeated` (`FC@1 = 8.3%`), `162/200q` có đại từ ở mệnh đề `k > 0`, `113/200q` multi-actor; trên `OV320`, dịch phẳng VI→EN làm `K` acc rớt `84.4%/83.9%` vs `99.2%/99.0%` khi tách Việt trước.
- **Q3 (Tại sao cơ chế hiện tại thất bại):**
  - `rules.py#L598` chỉ sinh cạnh tuyến tính liền kề `(idx-1, idx)`; `#L494-499` chỉ ghép 2 từ đầu câu 0 cho `V-ing` (mù hoàn toàn trước `he/she/it/they/anh ấy/nó`); không phát hiện `repeat_of`; `query_understanding.py#L437-450` vứt bỏ mọi cạnh `|j - i| > 1`; `translator.py#L471` dịch rời từng mệnh đề mù ngữ cảnh.
- **Q4 (Cơ chế cốt lõi):** Thay vì xây parser AMR/LLM 9-node nặng nề (dễ over-engineering và lan truyền lỗi), xây **module CPU tất định `< 3 ms`, 0 dependency mới (`Gq-Lite`)** chỉ trích xuất **4 cấu trúc có bằng chứng đầu ra trực tiếp**:
  1. `Event` nodes + `narrative_to_chronological` DAG với tập quan hệ Allen (`before`, `after`, `precedes_monotonic`, `concurrent_or_overlap`, `during/contains`, `unknown`), qua **Allen $O(K^3)$ Path Consistency** tự hạ cấp chu trình mâu thuẫn về `unknown`.
  2. `repeat_of` edges (từ khóa `again/twice/once more/returns/lần nữa/quay lại` HOẶC trùng lemma động từ + đối tượng giữa 2 mệnh đề phi liền kề).
  3. **Salience-Stack Pronoun Coreference** (EN + VI, kiểm tra số ít/nhiều, người/vật, giới tính; mặc định `unknown_identity` khi mơ hồ!) xuất: (a) trọng số mềm `same_entity` $a_{ij}$ cho `ALGO-3`, và (b) `resolved_clause_text` (giữ nguyên `original_query` bất biến!) để cấp cho encoder thị giác khi kiểm chứng A/B.
  4. **VI-Native Discourse + Negation Scope Guard** chạy TRƯỚC `translator.py`, bảo toàn liên từ, phủ định cục bộ từng mệnh đề và literal.
- **Q5 (Công thức toán học chính xác):**
  - Biểu diễn quan hệ thời gian giữa mọi cặp $(i, j)$ bằng bitmask 13-bit $R_{ij} \subseteq \mathcal{A}$ (13 quan hệ Allen cơ bản). Chạy thuật toán hợp thành chuẩn:
    $$R_{ij} \leftarrow R_{ij} \cap \big(R_{ik} \circ R_{kj}\big), \quad \forall i, j, k \in \{1..K\}$$
    Nếu tồn tại $R_{ij} = \emptyset$ → tìm cạnh `inferred` / confidence thấp nhất trong tam giác $(i, k, j)$, đặt lại $R = \mathcal{A}$ (`unknown`), ghi vào `contradictions`, lặp lại đến bất động điểm (luôn dừng vì số bit giảm đơn điệu, $\le 13 K^2$).
  - Độ tin cậy cạnh có hệ số suy giảm tường minh: $\gamma_{ij} = 1.0$ nếu `explicit`, $0.35$ nếu `inferred`, $0.0$ nếu `unknown` hoặc có cờ mâu thuẫn.
- **Q6 (Khác biệt bản chất so với công trình gần nhất):** Thừa kế tư duy `VAGUE`-first của `MATRES` (*ACL 2018*, `arXiv:1804.07828`) và `Allen's Interval Algebra` (*CACM 1983*), nhưng tinh giản tối đa theo nguyên tắc `/ponytail` cho truy vấn tìm video song ngữ VI–EN chạy `0` dependency mới trong `< 3 ms` CPU (không cần `spaCy`, `PhoNLP` hay `Qwen2.5-1.5B` ở đường mặc định).
- **Q7 (Phản ví dụ & Điều kiện thất bại):**
  - *Thất bại 1 (Coreference sai khi có 2 người cùng giới):* `"A boy pushes another boy. He falls down."` — không xác định được `He` là ai. *Phòng vệ:* Khi salience stack có $\ge 2$ thực thể cùng lớp/giới/số trong cùng cửa sổ câu, **bắt buộc gán `unknown_identity` ($a_{ij} = 0$, không thay đại từ!)** — tuyệt đối không đoán mò.
  - *Thất bại 2 (Sửa text làm lệch phân bố encoder VPG):* Thay `"He"` thành `"A man in a red shirt"` có thể làm thay đổi phân bố embedding khác với dữ liệu train `train_clean` của `VPG`! *Phòng vệ:* Bắt buộc A/B tách riêng giữa **(i) chỉ truyền cấu trúc cạnh `Gq-Lite` (`Eq`)** vs **(ii) có thay văn bản đại từ cho encoder**.
- **Q8 (Độ phức tạp):** Allen PC $O(K^3)$ ($K \le 12 \implies \le 1,728$ phép bit-ops); Regex/Salience Coref $O(K \cdot L_{\text{tok}})$. Bộ nhớ $O(K^2)$.
- **Q9 (Khả thi RTX 3060 6GB + 32GB RAM):** **100% CPU-only (`0 MiB` VRAM)**, ước lượng **`< 3 ms`/query**, `0` gói pip mới.
- **Q10 (Thí nghiệm Bác bỏ Tối thiểu):**
  - Bước 1 (Parser + Metamorphic trên `OV320` + mini-suite `CE-1..CE-5`, 0 GPU): đạt `>= 99%` `K` acc, `100%` cycle catch, `>= 90%` `repeat_of` & reversed-order accuracy trên synthetic/OV320, latency `< 5 ms`.
  - Bước 2 (E2E trên `Tune 200q` khi nối với `ALGO-3`): đo riêng nhóm `repeated` (`12q`), `before_after` (`68q`), `while_simultaneous` (`64q`) và stress-test 10%/20% edge-flip.
  - **Kill Criterion:** Bác bỏ (giữ `rules.py` gốc) nếu trên `Tune 200q`, `Gq-Lite` gây tụt `FC@1` hoặc `Strict FC@1` trên bất kỳ nhóm `K=3..6` nào do lỗi parser, HOẶC latency vượt `15 ms` P95.
- **Q11 (Điểm tích hợp sạch trong VIDENTRA):**
  - Module mới: `src/videntra/query/relation_graph.py` (mở rộng tương thích ngược `schemas.py` `schema_version="2.0"`, cung cấp `to_legacy_event_clauses()` và `build_query_relation_graph()`).
- **Q12 (Phân loại Đóng góp Trung thực):** **`Engineering / Adaptation`** — thiết kế hệ thống ngôn ngữ tất định gọn nhẹ, tương thích song ngữ VI–EN và an toàn trước mâu thuẫn thời gian.
