# Lộ Trình Nghiên Cứu Cốt Lõi & Hàng Đợi Giả Thuyết Tiền Đăng Ký (Core Research Roadmap)

- **Ngày ban hành:** 2026-12-21
- **Chủ biên:** `@scientist-reviewer` (phối hợp `@coordinator`)
- **Cơ sở bằng chứng:**
  - Kiểm toán hợp lệ khoa học & Cổng 12 câu hỏi: [`docs/audit/scientific_validity_review.md`](../audit/scientific_validity_review.md)
  - Bảng điểm nghẽn định lượng (`Tune 200q`, `OV320`): [`docs/audit/core_pipeline_bottleneck_analysis.md`](../audit/core_pipeline_bottleneck_analysis.md) (`14 passed`)
  - Khám phá 5 thuật toán gốc/lai: [`docs/research/algorithm_discovery.md`](algorithm_discovery.md)
  - Khảo sát tài liệu đã xác minh: [`query_relation_graph.md`](query_relation_graph.md), [`graph_temporal_grounding.md`](graph_temporal_grounding.md), [`cross_event_reasoning.md`](cross_event_reasoning.md), [`alternative_video_retrieval_methods.md`](alternative_video_retrieval_methods.md)
- **Tài nguyên hiện hữu (`#8`):** GPU `RTX 3060 Laptop 6GB` đang trống `0 / 6,144 MiB`, RAM `32 GB`, Quota `RUNNING` (weekly `74.75%`, 5h `91.54%`), stall watchdog + 10-min atomic mid-epoch checkpointing đã sẵn sàng.

---

## 1. Liên Kết Bảng Điểm Nghẽn → Hàng Đợi Giả Thuyết (`H-CORE-1` .. `H-CORE-6`)

| Thứ tự Ưu tiên | Mã Giả thuyết | Thuật toán (`algorithm_discovery.md`) | Track | Thiết bị / Chi phí | Nút thắt Đích & Headroom Định lượng | Metric Quyết định Chính (Chỉ 1!) |
| :-: | :-: | :--- | :-: | :--- | :--- | :--- |
| **#1 (Sóng 2A — CPU ngay)** | **`H-CORE-1`** | `ALGO-2`: **`HubCal-SoftDrop`** (Train-Only Frame Hubness + Multi-Scale Clause MaxSim + Concurrence Drop-DTW) | **D** *(Non-Graph)* | **CPU-only** (`0 MiB` VRAM, `< 5 phút` chạy eval) | **Rank #5** (`+3.5pp` Tune rerank) & **`V-03` Gallery lớn `VPRG Dev (N=4,885)`** (`Para<=3` VR@10 miss `12.7–14.6%`), **Rank #4** (weak visual SNR) | **`VPRG Dev R@10 IoU>0.5`** *(phụ: `Tune VH@1`, `VPRG VR@10`)* |
| **#2 (Sóng 2A — CPU song song)** | **`H-CORE-2`** | `ALGO-5`: **`Gq-Lite`** + `ALGO-3`: **`Calibrated-AFG`** (Bayes-Log-Odds Dustbin + Anti-Diag + Allen TRW-S trên cached `VPG v5`) | **A + C + B** *(Unified Graph)* | **CPU-only** (`0 MiB` VRAM, `< 5 phút` OOF fit + eval) | **Rank #3** (`+17–21pp` Strict gap), **Rank #6** (`43` id-conf, `repeated 8.3%`, **`CE-2` `concurrent_separated 40→72`**), **Rank #8** (`149` `rel_simul_miss`, VI `84%→99%`) | **`Tune 200q Strict FC@1`** *(kèm guardrail giảm `concurrent_separated` về `<= 48` & `FC@1 >= 29.5%`)* |
| **#3 (Sóng 2B — GPU Ưu tiên #1)** | **`H-CORE-3`** | `ALGO-1 (Step 1)`: **Order-Debiased + Concurrence-Safe Dual-Margin VPG** (tách biến trước khi đổi sang Pyramid!) | **D** *(Non-Graph Neural)* | **RTX 3060 6GB** (`~1.2 GiB` VRAM, `~12 phút` 1 seed) | **Rank #1** (`middle=51.3%` do position bias), **`CE-2`** (`concurrent 40→72`), **Rank #3** (`Strict`) | **`Tune 200q FC@1`** *(kiểm chứng chéo `VPRG Dev R@10@0.5`)* |
| **#4 (Sóng 2B — GPU Ưu tiên #2)** | **`H-CORE-4`** | `ALGO-1 (Full)`: **`MS-Trident-VPG`** (4-Level PTS-Aware Multi-Scale Trident Relative-Boundary Pyramid + Dummy Tokens) | **D** *(Non-Graph Neural)* | **RTX 3060 6GB** (`~1.4–1.7 GiB` VRAM, `~15–20 phút`/seed) | **Rank #1** (`+62pp` joint center+dur), **Rank #2** (`+16pp` 1-ev near miss, `<5s` `19.9%`, **`VPRG Dev` `+4.8–6.2s` over-expansion**, `<10s` `36.6%`) | **`Tune 200q FC@1`** & **`VPRG Dev R@10 IoU>0.5`** *(bắt buộc đồng thắng trên cả `GT<10s` & tổng thể!)* |
| **#5 (Sóng 2C — GPU)** | **`H-CORE-5`** | `ALGO-4`: **`RelAware-CHNM`** (Fix `torch.roll` bug + 4 Disjoint-Safe Counterfactuals + Pre→Post Delta + Reliability-Gated Soft-Min) | **B** *(Training Regimen)* | **RTX 3060 6GB** (`~1.6–1.9 GiB` VRAM, `~20 phút`/seed) | Bug `train_vpg_transformer.py#L574-585`, **Rank #6** (`43` id-conf, `repeated 8.3%`), **Rank #5** (`11/18` wrong-top1), `VideoComp` | **`Tune 200q FC@1`** *(phụ: `VH@1`, `VPRG VR@10`, `repeated` subset)* |
| **#6 (Sóng 2D — Cuộc đua Cuối & Hợp nhất)** | **`H-CORE-6`** | **Head-to-Head Champion Synthesis:** So găng `Pure Non-Graph (H-CORE-1 + H-CORE-4)` vs `Pure Graph (VPG v5 + H-CORE-2)` vs `Hybrid (H-CORE-1 + H-CORE-4 + H-CORE-5 + H-CORE-2)` | **A + B + C + D** | **3-seed ensemble** trên cấu hình thắng (`~45 phút` GPU) | Khóa **duy nhất 1 Champion** vượt mọi đối thủ & vượt ngưỡng `Holm-Bonferroni` để chuẩn bị single-shot `Valid-Confirm 400q` | **`Tune 200q FC@1`** *(kèm `Strict FC@1` & `VPRG Dev R@10@0.5/0.7`)* |

> **Lịch sử & Quy tắc Tài nguyên GPU:** Đồng thuận hoàn toàn với khuyến nghị `#8` của `@ops-monitor`: **ưu tiên GPU cho `H-CORE-3 → H-CORE-4 → H-CORE-5`** (~1–1.5 giờ tổng cộng, ROI trực tiếp trên cốt lõi VIDENTRA) trước khi quyết định nối tiếp `H-TVR-6` (~2.5–3 giờ). Trong khi GPU chạy `H-CORE-3/4`, hai luồng CPU-only (`H-CORE-1` và `H-CORE-2`) chạy **song song ngay lập tức** không đụng GPU!

---

## 2. Thẻ Tiền Đăng Ký Đầy Đủ (Pre-Registration Cards: `H-CORE-1` .. `H-CORE-6`)

### Quy định Thống kê Chung cho Toàn bộ Họ Kiểm định Wave 2 ($M = 6$ Giả thuyết)
- **Tập dữ liệu được phép (Zero Leakage tuyệt đối):**
  - `Tune 200q`: `200` `source_group_id`, `869` events, `220` video gallery (`work/activitynet_videocomp_20261124/splits/tune_manifest.json`).
  - `VPRG Dev`: `400` paragraphs (`1,644` câu), `4,885` video gallery (`work/external_benchmarks/vprg_dev/dev_4885_manifest.json`, `0` overlap `val_2`).
  - `OV320`: `tests/fixtures/open_vocab_robustness_320.json` (chỉ kiểm thử parsing/translation/metamorphic).
  - **Huấn luyện / OOF Fit:** CHỈ `train_clean` (`2,400`) + `train_clean_ext` (`6,807`).
  - **NIÊM PHONG TUYỆT ĐỐI trong toàn bộ Wave 2:** `Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val`.
- **Kiểm định thống kê bắt buộc:**
  1. **Paired Cluster Bootstrap:** `n_resamples = 10,000`, `seed = 20261213`, cụm = `source_group_id` (`Tune`) hoặc `video_id` (`VPRG Dev`).
  2. **Exact McNemar Test (2 phía):** Bắt buộc báo cáo song song với Bootstrap cho mọi chỉ số hit nhị phân (`FC@1`, `Strict FC@1`, `VH@1`) — đặc biệt khi số cặp bất đồng $d = \text{rescued} + \text{lost} < 25$.
  3. **Hiệu chỉnh So sánh Bội (Holm-Bonferroni):** Áp dụng trên toàn họ $M = 6$ giả thuyết Wave 2 (`α = 0.05`: ngưỡng bậc 1 là `0.0083`, bậc 2 `0.0100`, ..., bậc 6 `0.0500`) cho quyết định `EXPLORATORY_STRONG`; đồng thời mọi tuyên bố xác nhận cuối cùng đều phải qua **single-shot `Valid-Confirm 400q`**.
- **Neo Baseline Đóng băng (`git HEAD ccd92c0b`):**
  - `R0_e2e` (`vpg_sota_v4/rl`, `Tune 200q`): `VH@1 = 91.00%`, `FC@1 = 29.00% (58)`, `Strict = 8.00% (16)`, `PE@0.5 = 55.70%`, `concurrent_sep = 40/209`, `P50 = 343 ms`.
  - `V5_plus_G_e2e` (`VPG v5 + Sinkhorn OT`, `Tune 200q`): `VH@1 = 91.50%`, `FC@1 = 29.50% (59)`, `Strict = 12.50% (25)`, `PE@0.5 = 58.11%`, `concurrent_sep = 72/209`, `P50 = 478 ms`.
  - `vpg_v5_2bb` / `3bb` (`VPRG Dev N=4,885`): `VR@10 = 91.73% / 92.15%`, `R@10 IoU>0.5 = 58.76% / 58.94%`, `R@10 IoU>0.7 = 38.32% / 38.50%`, `GT<10s Cond0.5 = 36.8% / 36.6%`, `over>1.5× = 32.9% / 35.2%`.

---

### Card `H-CORE-1`: `HubCal-SoftDrop` (Track D — Non-Graph Retrieval & Alignment Reranker)
1. **Claim Type & Single-Variable Delta:** Predictive / Causal-Ablation — thay raw Stage-1 video score bằng `Train-Only Frame Hubness + Multi-Scale Clause MaxSim + Concurrence-Aware Drop-DTW + Log-Softmax Pool Fusion` (CPU-only, `0 MiB` VRAM).
2. **Discriminating Predictions vs. Rival:**
   - Dự đoán: Trên `VPRG Dev (N=4,885)`, tăng `VR@10` thêm `>= +1.2 pp` (đặc biệt `Para <= 3` tăng `>= +2.0 pp`) và tăng `R@10 IoU>0.5` thêm `>= +1.0 pp` (`CI95_low > 0`); trên `Tune 200q`, tăng `VH@1` từ `91.5%` lên `>= 93.5%` (`+4` video cứu ròng ở Top-5).
   - Đối thủ: `Base Stage-1 + VPG Match Rerank` (không có Frame Hubness & Drop-DTW).
   - **Negative Control:** Khi thay query bank bằng nhiễu ngẫu nhiên hoặc hoán vị độc lập giữa các câu eval (kiểm tra 0 transductive leakage: điểm của câu `q_i` **phải bất biến 100% theo byte** dù đánh giá 1 câu đơn lẻ hay batch `400` câu!).
3. **Primary Metric & Guardrails:**
   - Primary: **`VPRG Dev R@10 IoU>0.5`** (tách biệt theo `2-BB` và `3-BB`).
   - Guardrails: `Tune 200q FC@1 >= 29.50%`, `Strict FC@1 >= 12.50%`, CPU overhead `<= 20 ms`/query, `0 MiB` VRAM, **100% single-query invariance**.
4. **Acceptance / Kill Criteria:**
   - **PROMOTE:** `VPRG Dev Δ R@10@0.5 >= +0.8 pp` với `CI95_low > 0` (hoặc `Tune VH@1 >= +2.0 pp` & `FC@1 >= +1.5 pp`), qua toàn bộ guardrails.
   - **KILL:** `VPRG Dev Δ R@10@0.5 < +0.3 pp` hoặc `CI95` chứa `0`, hoặc bất kỳ vi phạm nào của single-query invariance.

### Card `H-CORE-2`: `Gq-Lite` + `Calibrated-AFG` (Track A + C + B Unified Graph Decoder)
1. **Claim Type & Single-Variable Delta:** Mechanistic / Causal-Ablation — thay `rules.py` tuyến tính + `decode_multicandidate_chain_dp` (Markov-1 uncalibrated) bằng `Gq-Lite` (`Allen O(K^3)`, `repeat_of`, `same_entity`) + `Calibrated-AFG` (`Bayes-Log-Odds Dustbin`, `Anti-Diagonal Cross-Discrimination`, `Allen TRW-S`, 5 trọng số học OOF trên `train_clean`) chạy trên **cùng tập proposal của `VPG v5`**.
2. **Discriminating Predictions vs. Rival:**
   - Dự đoán: Trên `Tune 200q` (cached `VPG v5`), (a) giảm mạnh `concurrent_separated_pairs` từ `72/209` xuống **`<= 48/209`**, (b) nâng `Strict FC@1` từ `12.50%` lên **`>= 15.00%`**, (c) giảm `event_identity_confusion` và cứu ít nhất `2` câu `repeated` (`8.3% → >= 25%`), trong khi `FC@1 >= 31.0%`.
   - Đối thủ: `VPG v5 + Markov-1 DP` (hiện hành) và `VPG v5 + Non-Graph Argmax`.
   - **Negative Controls & Stress Tests:** (i) Truyền toàn bộ cạnh là `unknown` ⇒ `Calibrated-AFG` phải thu về đúng baseline unary (không phạt giả); (ii) `Parser Edge-Flip Stress Test` (cố tình đảo ngẫu nhiên 10% và 20% cạnh `before ↔ after`) ⇒ độ sụt `FC@1` phải `<= 1.5 pp` (chứng minh soft graceful degradation!).
3. **Primary Metric & Guardrails:**
   - Primary: **`Tune 200q Strict FC@1`** (vì giữ cố định proposal `VPG v5`, tác động trực tiếp nhất là cấu trúc quan hệ/đồng thời/chống trùng).
   - Guardrails: `FC@1 >= 29.50%`, `concurrent_separated_pairs <= 50/209` (bắt buộc sửa regression của `V5+G`!), `Gq-Lite` latency `<= 5 ms`, `AFG` latency `<= 15 ms` CPU, `0 MiB` VRAM, exact brute-force parity `K<=4, C<=4`.
4. **Acceptance / Kill Criteria:**
   - **PROMOTE:** `Strict FC@1 >= 14.5%` (`Δ >= +2.0 pp` vs `V5+G`) VÀ `concurrent_separated <= 50/209` VÀ `FC@1 >= 30.0%` (tốt hơn hoặc bằng `V5+G`).
   - **KILL:** Không cải thiện `Strict FC@1` (`Δ < +1.0 pp`) HOẶC không sửa được `concurrent_separated` (`> 55/209`) HOẶC số sự kiện bị phá > số sự kiện được cứu (`net <= 0`).

### Card `H-CORE-3`: Order-Debiased + Concurrence-Safe Dual-Margin VPG (`ALGO-1` Step 1)
1. **Claim Type & Single-Variable Delta:** Mechanistic — giữ nguyên kiến trúc backbone `CrossModalVPGTransformer` (`vpg_v5`), **chỉ đổi đúng 3 cơ chế toán học**: (1) xóa `k_rel_bk` & `tau_dev` khỏi `sim_meta`, (2) thay `clause_margin` bằng Concurrence-Safe Gated Competition $\tilde{m}_{k,m}$, (3) thêm `L_conc_preserve` vào loss `vpg_v5`. (Cô lập tác động de-biasing trước khi đổi sang Pyramid!)
2. **Discriminating Predictions vs. Rival:**
   - Dự đoán: Nâng `middle` `PE@0.5` thêm **`>= +2.5 pp`** (`55.2% → >= 57.7%`), kéo `concurrent_separated` từ `72/209` về **`<= 45/209`**, nâng `Tune 200q FC@1` lên **`>= 32.0%`** (ngay cả không cần post-hoc OT!) mà không làm sụt `Strict FC@1` (`>= 11.5%`).
   - Đối thủ: `VPG v5` thuần (`FC@1 = 27.5%`, `Strict = 11.0%`, `PE@0.5 = 57.42%`) và `V5+G` (`29.5% / 12.5%`).
   - **Negative Control (`CE-1` & `CE-2` unit probe):** Đảo thứ tự 2 mệnh đề có nhãn `after` hoặc gán `simultaneous` ⇒ phân phối đầu ra không bị kéo về `(k+0.5)/K` và không triệt tiêu nhau.
3. **Primary Metric & Guardrails:**
   - Primary: **`Tune 200q FC@1`** (đo kèm `VPRG Dev R@10@0.5`).
   - Guardrails: `K=3 FC@1 >= 47.0%` (sửa bệnh tụt `K=3` của `vpg_v5`!), `Strict FC@1 >= 11.0%`, `concurrent_separated <= 48/209`, Peak training VRAM `<= 2.0 GiB`.
4. **Acceptance / Kill Criteria:**
   - **PROMOTE:** `Tune FC@1 >= 31.5%` (vượt `V5+G` `+2.0 pp`) HOẶC `middle PE@0.5 >= +2.5 pp` kèm `concurrent_separated <= 48/209` và `VPRG Dev R@10@0.5 >= 59.5%`.
   - **KILL:** Không cải thiện `middle PE@0.5` (`< +1.0 pp`) VÀ không giảm `concurrent_separated` (`> 55/209`).

### Card `H-CORE-4`: `MS-Trident-VPG` Full Pyramid (`ALGO-1` Full — Non-Graph Champion Challenger)
1. **Claim Type & Single-Variable Delta:** Predictive / Mechanistic — nâng cấp từ `H-CORE-3` (hoặc `vpg_v5` nếu `H-CORE-3` có thành phần bị loại) bằng **4-Level PTS-Aware Multi-Scale Pyramid (`s={1,2,4,8}`) + Bounded Relative Boundary Distribution (`B=12`) + `CG-DETR` Dummy Tokens (`D=4`)**.
2. **Discriminating Predictions vs. Rival:**
   - Dự đoán (tấn công trực diện Nút thắt #1 & #2):
     - Trên `VPRG Dev (N=4,885)`: Giảm `over > 1.5×` từ `35.2%` xuống **`< 26.0%`**, đẩy **`GT < 10s Cond0.5`** từ `36.6%` lên **`>= 44.0%`** (`+7.4 pp`!), đẩy `R@10 IoU>0.5` từ `58.94%` lên **`>= 61.5%`** và `R@10 IoU>0.7` từ `38.50%` lên **`>= 42.0%`** (`CI95_low > 0`).
     - Trên `Tune 200q`: Đẩy **`<5s` hit** từ `19.9% / 29.8%` lên **`>= 38%`**, đẩy **`FC@1`** từ `29.50%` lên **`>= 34.0%`** (`CI95_low > 0`) và `PE@0.5` lên **`>= 62.0%`**!
   - Đối thủ: `VPG v5 + Sinkhorn OT` (baseline), `H-CORE-3` (single-scale debiased), và `H-CORE-2` (Graph post-hoc trên `VPG v5`).
   - **Negative Control (`CE-4` Synthetic Test):** Video dài `180s` với 1 sự kiện flash `3s` ở giữa và nhiễu cosine xa `60s` ⇒ tầng `s=1` phải giữ độ dài dự đoán `< 6s` (không bị kéo phình như global softmax).
3. **Primary Metric & Guardrails:**
   - Primary: **`Tune 200q FC@1`** (co-validated bắt buộc trên **`VPRG Dev R@10 IoU>0.5`**).
   - Guardrails: `GT > 30s Cond0.5` không tụt quá `-1.5 pp` (`>= 81.0%`), `K=3 FC@1 >= 47.0%`, `VH@1 >= 91.0%`, Peak VRAM train `<= 3.0 GiB`, serving P50 `<= 450 ms`.
4. **Acceptance / Kill Criteria:**
   - **PROMOTE:** Đạt `Tune FC@1 >= 33.5%` (`Δ >= +4.0 pp`) HOẶC `VPRG Dev R@10@0.5 >= 61.0%` (`CI95_low > 0`) VÀ `GT < 10s Cond0.5 >= +4.0 pp` không vi phạm guardrails.
   - **KILL:** `over > 1.5×` không giảm `>= -5.0 pp` HOẶC `GT < 10s Cond0.5` tăng `< +2.5 pp` HOẶC `Tune FC@1 <= 30.0%`.

### Card `H-CORE-5`: `RelAware-CHNM` (Track B — Counterfactual Hard Negatives + Pre→Post Delta)
1. **Claim Type & Single-Variable Delta:** Causal-Ablation — áp dụng lên kiến trúc thắng giữa `H-CORE-3` và `H-CORE-4`: sửa lỗi `torch.roll` (`rel_ids`), bật 4 nhóm Counterfactual Negatives (`N1..N4` trên `train_clean + ext`), bật `Pre→Post Transition Delta` và `Reliability-Gated Soft-Min Match Head`.
2. **Discriminating Predictions vs. Rival:**
   - Dự đoán: Nâng `Tune VH@1` (`>= +1.5 pp`), nâng `VPRG Dev VR@10` sau match-rerank (`>= +0.8 pp`), giảm `event_identity_confusion` (`43 → <= 30`), nâng `repeated` subset (`8.3% → >= 25%`), và nâng `VideoComp` dev (`Order` & `Replace` `>= +3.0 pp`).
   - Đối thủ: Cùng kiến trúc grounding (`H-CORE-4`) huấn luyện với negative sampling cũ (`torch.roll`).
3. **Primary Metric & Guardrails:**
   - Primary: **`Tune 200q FC@1`** (chẩn đoán trọng tâm: `VH@1`, `event_identity_confusion`, `repeated` subset).
   - Guardrails: `PE@0.5` không tụt quá `-0.5 pp`, Peak VRAM train `<= 3.5 GiB`, inference latency thêm `<= 5 ms`.
4. **Acceptance / Kill Criteria:**
   - **PROMOTE:** Cải thiện ròng `FC@1 >= +1.0 pp` (hoặc `VH@1 >= +1.5 pp` & `VPRG Dev R@10@0.5 >= +0.6 pp`, `CI95_low > 0`) mà không làm giảm `PE@0.5`.
   - **KILL:** Không cải thiện `VH@1` và `event_identity_confusion` hoặc làm giảm `PE@0.5 > 1.0 pp`.

### Card `H-CORE-6`: Head-to-Head Racing & Champion Lock (Graph vs. Non-Graph vs. Hybrid)
1. **Mục tiêu:** Đua công bằng 3 hệ thống hoàn chỉnh (3 seeds `42, 102, 202`, cùng feature store, cùng gallery, cùng bootstrap `10,000×` + Holm-Bonferroni):
   - **Challenger 1 (Pure Non-Graph):** `H-CORE-1 (HubCal-SoftDrop)` + `H-CORE-4 (MS-Trident-VPG)` (+ `H-CORE-5` nếu thắng)
   - **Challenger 2 (Graph-Enhanced Baseline):** `VPG v5` + `H-CORE-2 (Gq-Lite + Calibrated-AFG)`
   - **Challenger 3 (Best Hybrid):** `H-CORE-1` + `H-CORE-4/5 (Multi-Scale Top-C Proposals)` + `H-CORE-2 (Calibrated-AFG trên Multi-Scale Proposals)`
2. **Quy tắc Chọn Champion (Anti-Bloat / `/ponytail`):**
   - Nếu **Pure Non-Graph (Challenger 1)** bằng hoặc hơn **Hybrid (Challenger 3)** trong phạm vi `0.5 pp` → **CHỌN PURE NON-GRAPH** (đơn giản hơn, nhanh hơn, miễn nhiễm lỗi parser!).
   - Chỉ giữ nhánh **Graph (`Gq-Lite + Calibrated-AFG`)** trong Hybrid Champion nếu chứng minh được **lợi ích tăng thêm có ý nghĩa** (`Δ FC@1 >= +1.5 pp` hoặc `Δ Strict FC@1 >= +2.5 pp` với `CI95_low > 0` và `concurrent_separated` không tăng) so với Pure Non-Graph!
   - **Khóa single-shot `Valid-Confirm 400q`:** Chỉ sau khi Champion vượt mốc trên **CẢ `Tune 200q` VÀ `VPRG Dev (N=4,885)`**, mới đề nghị `@coordinator` duyệt 1 lượt đánh giá xác nhận duy nhất trên `Valid-Confirm 400q` (tuyệt đối giữ niêm phong `Test`, `fresh_test`, `val_2`, `tvr_val`).

---

## 3. Ma Trận Ablation Chi Tiết (Single-Variable Discipline)

| ID Chạy | Cấu hình | Đổi đúng 1 biến so với hàng neo | Neo so sánh | Split kiểm chứng |
| :--- | :--- | :--- | :---: | :--- |
| `BASE-0` | `VPG v4/rl` (`R0_e2e`) & `VPG v5 + OT` (`V5_plus_G_e2e`) | Mốc đóng băng | — | `Tune 200q`, `VPRG Dev` |
| `D1-a` | `+ Train-Only Frame Hubness` | Chuẩn hóa frame theo `train_clean` query bank | `BASE-0` | `VPRG Dev`, `Tune 200q` |
| `D1-b` | `+ Multi-Scale Clause MaxSim (w=1,3,7)` | Thêm cửa sổ đa tỷ lệ | `D1-a` | `VPRG Dev`, `Tune 200q` |
| `D1-c` | `+ Concurrence-Aware Drop-DTW + Log-Softmax Fusion` | Thêm căn chỉnh drop đồng thời | `D1-b` | `VPRG Dev`, `Tune 200q` |
| `AC-a` | `VPG v5 + Gq-Lite` (chỉ đổi `rel_ids`, giữ Markov-1 DP) | Cô lập tác động parser `Gq-Lite` | `BASE-0` | `OV320`, `Tune 200q` |
| `AC-b` | `+ Calibrated-AFG (Allen + Bayes-Dustbin, chưa có anti-diag/ent)` | Thay Markov-1 bằng Allen TRW-S + Dustbin | `AC-a` | `Tune 200q` |
| `AC-c` | `+ Anti-Diagonal Cross-Discrimination + Repeat Non-Collapse` | Thêm $\psi_{\text{anti}}$ (tắt khi repeat) + $\psi_{\text{rep}}$ | `AC-b` | `Tune 200q` |
| `AC-d` | `+ Video-Centered Entity Continuity (gated 1 - u_k)` | Thêm $\psi_{\text{ent}}$ | `AC-c` | `Tune 200q` |
| `AC-stress` | `AC-d` với `10%` và `20%` random edge-flip | Stress-test độ nhạy lỗi parser | `AC-d` | `Tune 200q` |
| `D2-a` | `VPG v5` + Order-Debiased + Concurrence-Safe Gate + Dual-Margin | Khử `k/(K-1)` + bảo toàn đồng thời | `VPG v5` | `Tune 200q`, `VPRG Dev` |
| `D2-b` | `D2-a` + 4-Level PTS-Aware Trident Pyramid + Dummy Tokens (`MS-Trident-VPG`) | Thay global expectation bằng relative pyramid | `D2-a` | `Tune 200q`, `VPRG Dev` |
| `B-a` | `D2-b` + Fix `torch.roll` (`N1+N2` Order/Reversal) | Sửa bug negative sampling | `D2-b` | `Tune 200q`, `VPRG Dev` |
| `B-b` | `B-a` + Partial-Chain `N3` + Repeat `N4` + Pre→Post + Rel-SoftMin | Đủ `RelAware-CHNM` | `B-a` | `Tune 200q`, `VPRG Dev` |
| `RACE-1..3` | `Pure Non-Graph` vs `Graph-on-V5` vs `Best Hybrid` (3 seeds) | Đua tổng hợp quyết định Champion | `BASE-0` | `Tune 200q`, `VPRG Dev` |

---

## 4. Phân Công Triển Khai TDD Wave 2 (Top 3 Prototype Specs Sẵn Sàng Khởi Chạy Ngay)

Để tối ưu tốc độ trên **1 GPU RTX 3060 6GB + CPU 32GB RAM** mà không xung đột file write scope giữa các worker, chia Wave 2 thành **3 Prototype độc lập tuyệt đối** chạy song song (2 CPU + 1 GPU):

### Prototype Spec #1 — `H-CORE-1` (`HubCal-SoftDrop`, CPU-Only Worker)
- **Write scope độc quyền:**
  - `src/videntra/retrieval/hubcal_alignment.py` (new)
  - `scripts/eval_hcore1_hubcal_softdrop.py` (new)
  - `tests/retrieval/test_hubcal_softdrop.py` (new)
  - `work/experiments/core_wave2_hcore1/*` (new)
- **Yêu cầu TDD bắt buộc:**
  1. Test **single-query invariance** (zero transductive leakage: chạy 1 query vs 100 queries ra đúng 1e-12).
  2. Test `CE-1` (đảo thứ tự không phá `MS-LI`), `CE-2` (2 mệnh đề đồng thời chia sẻ cùng frame không bị phạt khi `c_conc=0`), `CE-4` (sự kiện flash 1 frame được bắt ở `w=1` không bị pha loãng bởi `w=7`).
  3. Fit query bank (`N_Q=2000`, `seed=20261213`) **chỉ trên `train_clean`**, chạy ablation `D1-a → D1-c` trên **`VPRG Dev (N=4,885)` VÀ `Tune 200q`**, xuất receipt có SHA-256 + paired cluster bootstrap `10,000×` + Exact McNemar.

### Prototype Spec #2 — `H-CORE-2` (`Gq-Lite` + `Calibrated-AFG`, CPU-Only Worker)
- **Write scope độc quyền:**
  - `src/videntra/query/relation_graph.py` (new)
  - `src/videntra/localization/calibrated_afg.py` (new)
  - `scripts/eval_hcore2_calibrated_afg.py` (new)
  - `tests/query/test_relation_graph.py` & `tests/localization/test_calibrated_afg.py` (new)
  - `work/experiments/core_wave2_hcore2/*` (new)
- **Yêu cầu TDD bắt buộc:**
  1. `Gq-Lite`: Test Allen $O(K^3)$ cycle detection & soft downgrade về `unknown`, test `repeat_of`, test coref `unknown_identity` khi có 2 người cùng giới, test VI-native guard trên `OV320` (`>= 99%` K acc, `< 5 ms`).
  2. `Calibrated-AFG`: Test **exact parity với brute-force** trên `K <= 4, C <= 4`, test `unknown -> 0` (tất cả cạnh `unknown` trùng unary), test anti-diagonal **tự ngắt trên câu lặp** ($\cos > 0.75$), test `Bayes-Log-Odds Dustbin` ($\hat{u}_k \to 0$ không chọn $\bot$, $\hat{u}_k \to 1$ ưu tiên $\bot$).
  3. Fit 5 trọng số Structured-Margin **chỉ trên `train_clean` OOF**, chạy `AC-a → AC-d` + `AC-stress` (10%/20% edge-flip) trên **cached `VPG v5` `Tune 200q`**, báo cáo kèm `concurrent_separated_pairs`, bootstrap `10,000×` + Exact McNemar.

### Prototype Spec #3 — `H-CORE-3` & `H-CORE-4` (`MS-Trident-VPG`, GPU Worker — Độc quyền RTX 3060 6GB)
- **Write scope độc quyền:**
  - `src/videntra/localization/multiscale_vpg.py` (new)
  - `src/videntra/localization/counterfactual_negatives.py` (new — dùng tiếp cho `H-CORE-5`)
  - `scripts/train_multiscale_vpg.py` (new — tích hợp bắt buộc `stall_watchdog` + `--ckpt-every-sec 600` của `#8`!)
  - `tests/localization/test_multiscale_vpg.py` (new)
  - `work/experiments/core_wave2_hcore34/*` (new)
- **Yêu cầu TDD bắt buộc:**
  1. Test VFR PTS scaling trên chuỗi timestamps không đều (irregular PTS), test `CE-1` (bỏ `tau_dev`/`k_rel_bk`), test `CE-2` (`Concurrence-Safe Gate` + `L_conc_preserve` gradient > 0 khi cặp đồng thời bị tách), test `CE-4` (giới hạn vật lý bán kính bin tầng `s=1`), test gradient hữu hạn FP16/BF16 & smoke peak VRAM `< 2.5 GiB`.
  2. Chạy tuần tự 2 thực nghiệm sạch (`seed=42`, `train_clean + train_clean_ext`, `0` overlap `val_2`):
     - **`D2-a` (`H-CORE-3`):** Order-Debiased + Concurrence-Safe Dual-Margin trên nền `VPG v5` (~12 phút GPU).
     - **`D2-b` (`H-CORE-4`):** Full `MS-Trident-VPG` 4-level Pyramid + Dummy Tokens (~15–20 phút GPU).
  3. Đo đầy đủ trên **`Tune 200q` VÀ `VPRG Dev (N=4,885)`** (bao gồm `GT<10s`, `middle`, `over>1.5×`, `concurrent_separated`, `FC@1`, `Strict FC@1`, peak VRAM thực `nvidia-smi`, P50/P95 latency) trước khi nối `H-CORE-5` (`RelAware-CHNM`) và bước vào cuộc đua `H-CORE-6`!

---

## 5. Checklist Kiểm Soát Trước Khi Mở `Valid-Confirm 400q` (Cổng Duyệt Cuối của `@scientist-reviewer`)
1. Toàn bộ unit tests + counterexample tests (`CE-1..CE-5`) + `test_isolation.py` đạt `100%`.
2. Mọi kết quả Wave 2 có đủ SHA-256 của toàn bộ checkpoint/seed/manifest/calibrator và ghi cờ hoàn tất sau cùng.
3. Bảng tổng hợp `H-CORE-1..6` báo cáo đầy đủ **kể cả kết quả âm (negative findings)**, có `paired_source_group_bootstrap_ci (10,000×)`, `Exact McNemar p`, và `Holm-Bonferroni p_adj`.
4. Xác nhận **1 Champion duy nhất** thắng cuộc đua Graph vs Non-Graph vs Hybrid và được `@coordinator` phê duyệt trước khi mở `Valid-Confirm 400q` (1 lần duy nhất).

---

## 6. Bảng Chốt Kết Quả Thực Thi Wave 1–6 & Quyết Định Khóa Champion (2026-12-21)

- **Trạng thái niêm phong:** `Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val` giữ **100% nguyên niêm phong** (zero leakage).
- **Trạng thái Champion mặc định:** Giữ nguyên **`vpg_sota_v4/rl`** trên `README.md` / serving mặc định theo quy tắc `/ponytail` & Holm-Bonferroni (`M = 6`, xem bảng chi tiết tại [`docs/audit/scientific_validity_review.md`](../audit/scientific_validity_review.md) §8).
- **Thành phần duy nhất ĐỦ ĐIỀU KIỆN thăng hạng single-shot (`Valid-Confirm` / `val_2`):**
  1. **`H-CORE-1` (`D1-1b`: `0.5*raw + 0.5*train_only_frame_hubcal`, Non-Graph CPU `<1 ms`, `0 MiB` VRAM, `max_diff <= 2.84e-7` single-query invariant):** Thắng nhất quán **4/4 mô hình** (`V5`: `+1.46pp [+0.12,+2.94]` 2-BB / `+1.22pp` 3-BB; `H-CORE-4b`: `+1.58pp [+0.18,+3.15]`; `H-CORE-5` & `H-CORE-5b`: **`+1.46pp [+0.29,+2.80]`**).
  2. **Ứng viên `[EXPLORATORY]` bổ trợ cho `VPRG` (zero retrain, `0.004 ms/para` CPU):** `V5 + H-CORE-4b Adaptive Trident + D1-1b` (`DurGateTight` đẩy `R@10@0.5 = 60.58%/60.64%`, `GT<10s +5.99/+5.14pp`, `over>1.5x -4.64/-3.98pp`; `SpanAvg(0.5/0.5)` đẩy `2-BB R@10@0.7 = 40.75%`).
- **Tài sản khoa học & kỹ thuật đã kiểm chứng giữ lại cho Wave kế tiếp:**
  - `src/videntra/runtime/stall_watchdog.py` + 10-min atomic mid-epoch checkpointing (`50 passed`).
  - `src/videntra/evaluation/core_research_stats.py` (`paired_cluster_bootstrap`, `exact_mcnemar_pvalue`, `holm_bonferroni_adjust`).
  - `src/videntra/query/relation_graph.py` (`Gq-Lite`: `100% OV320`, `0.2–1.0 ms`), `calibrated_afg.py`, `video_evidence_graph.py` (fixed `mu_corpus` `AUROC=0.9995–1.0000` & v2 `sparse_gv_evidence`), `counterfactual_negatives.py` (`97.7%` non-proxy `train_clean` coverage), `multiscale_vpg.py` (`adaptive_avg_pool1d(48//s)`).
  - **Bài học định hướng Wave kế tiếp (từ `NR-14..NR-21`):** (1) Thay global vector `Pre→Post` bằng **query-conditioned bilinear `Pre→Post`** (`<W_v Δv, W_t t_k>`) để phân biệt động từ trái nghĩa (`open` vs `close`); (2) Giảm `w_conc <= 0.08` để giữ cân bằng Pareto `Strict vs Concurrent`; (3) Dùng `D1-1b` làm chuẩn truy hồi non-transductive mặc định cho đánh giá `val_2` / `Valid-Confirm`.

---

## 7. Kết Quả Thực Thi Wave 7 & Quyết Định Khóa Giao Thức Single-Shot (2026-12-21)

- **Trạng thái niêm phong:** `Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val` tiếp tục giữ **100% nguyên niêm phong** (zero leakage).
- **3 Kết quả Chính Đã Kiểm Toán Độc Lập (`@critic-w7`, chi tiết tại [`scientific_validity_review.md`](../audit/scientific_validity_review.md) §9):**
  1. **`D1-1b` Feature-Flag Integration (`enable_train_only_hubcal=False` mặc định):** Đã tích hợp sạch, rollback tức thì vào `unified_pipeline.py` & `hubcal_alignment.py` (`19 passed`, single-query invariant `atol=1e-6`, `<2 ms` CPU, `0 MiB` VRAM, chặn cứng `ALLOWED_HUB_SPLITS`). Mở rộng chuỗi thắng có ý nghĩa thống kê lên **6/6 mô hình** (`H-CORE-8`: **`@0.3 +1.70pp [+0.29,+3.30]`, `@0.5 +1.46pp [+0.29,+2.80]`, `@0.7 +1.09pp [+0.06,+2.23]`**). → **ĐẠT CHUẨN `Primary Arm (H_confirm_1)`** cho single-shot `Valid-Confirm` / `val_2`.
  2. **Zero-Leakage Complementary Fusion (`V5 + H-CORE-4b + D1-1b`, `work/experiments/hcore7_fusion/fusion_results.json`):** Khóa tham số `dur_gate_tight_oof (tau=0.2, ratio=0.75)` hoàn toàn trên `train_clean` internal val `300q` (`0` tuning trên `Tune`/`VPRG`). Dương nhất quán mọi ngưỡng (`Tune V5+G Strict +1.50pp [0.0,+3.5] p=0.250`, `FC@1 +0.00pp`; `VPRG Dev 3-BB/2-BB R@10@0.5 +0.30/+0.37pp`, `GT<10s +5.99/+5.14pp`, `over>1.5x -4.77/-4.09pp`), nhưng mọi `CI95` chính đều phủ `0` (`p>=0.25`) và tốn thêm checkpoint `H-CORE-4b`. → **Chỉ xếp `Secondary Co-Evaluation Arm (H_confirm_2)`** (không bật mặc định serving; Holm-Bonferroni `M=2`).
  3. **`H-CORE-7` & `H-CORE-8` (`s42`, Query-Conditioned Bilinear `Pre→Post` + `explicit_simul_only` + `D1-1b`):**
     - **Thắng cơ chế & `VPRG`:** Giải triệt để lỗi rank-1 `#91` (`q_state_dir` `reversal AUROC=0.9978–0.9980`, `cross-video AUROC=0.8676`, within-video same-`p0_ctx` cross-clause `AUROC=0.8054, n=1,580`); lần đầu `object_state_transition` không vòng lặp cải thiện `Gv` (`+0.50pp`, `Dup 22→16`). `H-CORE-8` đạt kỷ lục **clean 1-seed `VPRG Dev @0.7`**: **`40.39% R@10@0.7 / 43.37% R@100@0.7`** (`60.10% R@10@0.5`, `+0.79pp [0.00,+1.61]` vs `V5_s42+D1-1b`).
     - **Kiểm chứng Nhân quả Đóng Vòng (`#111` → `H-CORE-8`, `NR-23`):** Tắt `concurrence_gate=False` hậu kỳ trên `H-CORE-7` (`#111`) đẩy `VPRG` lên `61.13%/41.12%` và `Tune 27.0%/11.0%`, **nhưng** train sạch `H-CORE-8` với `explicit_simul_only` (`g=1.0` từ step 0) **không** tái lập (`Tune FC@1=25.50%, Strict=9.50% [-3.00pp, 0W/6L, p=0.03125]`, `VPRG 60.10%/40.39%`). Chứng minh `#111` là **hiệu ứng inference competition-sharpening (`0.55→1.0`)**, còn lỗi `Strict -3.00pp` lặp lại trên cả 3 mô hình (`H5b`, `H7`, `H8`) xuất phát từ **Stage-2 multi-task `48f→128f` regimen**.
     - **Phán quyết Chốt Wave 7 (Dừng GPU — Quota tuần `18.23%`):** **HOLD `H-CORE-7`/`H-CORE-8` (`NR-22`, `NR-23`)**, KHÔNG scale 3-seed; giữ nguyên Champion mặc định `vpg_sota_v4/rl`; bảo tồn toàn bộ module sạch (`D1-1b`, `q_state_dir`, `explicit_simul_only`, `28 passed`). Nếu mở nghiên cứu sau: cô lập **inference-time margin scaling** (CPU-only, không retrain) hoặc sửa trực tiếp `48f→128f` Stage-2 training.


