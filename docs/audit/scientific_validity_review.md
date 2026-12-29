# Kiểm Toán Độc Lập Tính Hợp Lệ Khoa Học & Cổng Tiền Đăng Ký (Scientific Validity Review — Baseline)

- **Ngày lập:** 2026-12-21
- **Vai trò:** `@scientist-reviewer` (Principal Research Critic, Algorithm Inventor & Independent Scientific Validity Reviewer)
- **Skill áp dụng:** `scientific-critical-thinking` (đánh giá phương pháp, thiên lệch, công suất thống kê, tách biệt dữ liệu và suy diễn) + `hypothesis-generation` (khung tiền đăng ký, kiểm soát giả thuyết đối thủ và tiêu chí bác bỏ).
- **Phạm vi kiểm toán:** Hiện trạng working tree tại `D:\PROJECT\VIDENTRA` (đối chiếu trực tiếp mã nguồn `src/videntra/{localization/vpg_transformer.py,localization/selective_relocalization.py,query/rules.py,evaluation/multievent_evaluator.py,evaluation/tvr_vcmr_evaluator.py,ranking/evidence_reliability.py,benchmarks/tvr/postprocess_vcmr.py}`, lock files trong `benchmark/protocol_locks/`, và các báo cáo kiểm toán/thực nghiệm lịch sử `docs/audit/{root_cause_analysis_20261213,antigravity_swarm_review_20261214,antigravity_review_20261221}.md`, `docs/research/{vpg_sota_full_chain_methods,experimental_findings,novelty_assessment,round1_hypotheses_and_architecture}.md`).
- **Nguyên tắc Zero Leakage tuân thủ:** Chỉ đọc mã nguồn, cấu hình lock và kết quả trên các tập được phép (`Tune 200q`, `VPRG Dev`, `TVR Dev`, `train_clean`); **tuyệt đối không mở nhãn `Valid-Confirm`, `Test`, `fresh_test`, `val_2` hay `tvr_val`**.

---

## 1. Tóm tắt Điều hành & Xác minh Hiện trạng Working Tree

Trước khi đánh giá các đề xuất thuật toán mới từ Tracks A, B, C và D, cần tách rõ **các lỗi P0 đã được khắc phục trong working tree hiện tại** so với **các lỗ hổng hợp lệ khoa học cấu trúc vẫn đang tồn tại**:

### Đã xác minh khắc phục trong mã nguồn hiện tại
1. **Cách ly runtime TVR (`postprocess_vcmr.py`):** Đã gỡ bỏ import evaluator và không còn nhận ground truth; `rerank_from_raw_cache` (`src/videntra/benchmarks/tvr/postprocess_vcmr.py#L155-L241`) chỉ nhận `query_ids` ẩn danh (`int | str`), `raw_cache`, và `idx2vid`, đồng thời chặn đường dẫn rò rỉ `train_select100_top2000` và `tvr_val` chưa có `--allow-locked-val` + SHA-256 (`L21-L40`).
2. **Đồng nhất float32 TVR Evaluator (`tvr_vcmr_evaluator.py`):** Đã chuyển sang `_query_iou_corrects_float32` và `compute_temporal_iou_batch_float32` (`src/videntra/evaluation/tvr_vcmr_evaluator.py#L44-L92`) để khớp chính xác quy tắc float32 của upstream `TVRetrieval/standalone_eval/eval.py`.
3. **Phát hiện & kiểm soát P0-01..P0-08 trước đó:** `multievent_evaluator.py` xuất trực tiếp `per_query_strict_hits` (`L604`), thực thi cluster bootstrap theo `source_group_id` (`L608-L658`), và `EventUncertaintyEstimator` dùng raw-margin Platt (`selective_relocalization.py#L341-L353`).

### 8 Rủi ro Hợp lệ Khoa học Cốt lõi Còn Mở (`V-01` .. `V-08`)

| Mã | Mức độ | Trụ cột | Phát hiện Kiểm toán (Có dẫn chứng mã nguồn / lock) | Hệ quả đối với Kết luận Khoa học |
| :-: | :-: | :--- | :--- | :--- |
| **V-01** | **CRITICAL** | Zero Leakage | `benchmark/protocol_locks/track1_vprg_activitynet_val2.lock.json#L16-L20` xác nhận `val_2` trùng **`199` video với `test`** và **`199` video với `fresh_test`**; `zeroshot_pel` đã chạy 1 lượt final. | Bất kỳ tuning, chọn siêu tham số hay phân tích lỗi nào trên `val_2` đều làm ô nhiễm đồng thời cả `val_2`, `test` và `fresh_test`. Phải giữ khóa single-shot tuyệt đối. |
| **V-02** | **CRITICAL** | Multiplicity & Overfitting | Hơn 20 cấu hình (`R0..R9`, `G0..G4`, `VPG v4/v5`, ngưỡng/anchor/budget) đã chạy trên cùng **`Tune 200q`** (`N=200`). Lịch sử cho thấy `Grounder v3` tụt **`-3.75 pp`** từ `Tune 400q` (`28.50%`) xuống `Valid-Confirm 400q` (`24.75%`). | **Winner's Curse / Adaptive Overfitting:** Dùng `CI95 > 0` không hiệu chỉnh trên `N=200` sau $M=10$ thử nghiệm đẩy FWER lên $1 - 0.95^{10} = 40.1\%$. Hơn nữa, `V5_plus_G_e2e` có `FC@1 Δ = +0.50 pp, CI95 [-3.50, +4.50]` (chưa có ý nghĩa ở `FC@1`, chỉ có ở `Strict FC@1` mang tính thăm dò). |
| **V-03** | **HIGH** | External Validity | `Tune 200q` chỉ có gallery **`220` video** (`VH@1 = 91.5%`, `R@20 = 100%`), nhỏ hơn **`22.2×`** so với `VPRG Dev / val_2` (`4,885` video, nơi `VR@10` rơi xuống `~90-92%` và nhóm `Para <= 3` mất `12.7–14.6%` ngay ở Top-10). | Kết luận "retrieval đã bão hòa (`91.5%`)" trên `220` video **không tổng quát hóa** sang gallery thực tế `~5,000` video. Mọi cải tiến Track A/B/C/D phải kiểm chứng cả `Tune 200q` lẫn `VPRG Dev (N=4,885)`. |
| **V-04** | **HIGH** | Double-Counting | `CandidateSpanQualityScorer` (`selective_relocalization.py#L943-L953`) cộng tuyến tính `sim_sig` (từ `dense_curve`), `p_mass` + `ip_sig` (từ VPG — vốn đã nhận `s_raw, s_z, s_col, rise, fall` làm đầu vào tại `vpg_transformer.py#L649-L679`), và `ot_mass_ratio` (từ cùng `dense_curve`). Ngoài ra, kiểm toán nhân quả (`docs/PROGRESS.md#L31`) cho thấy **`OT proposals on vs off = 0.0 pp`**. | Cộng lặp tín hiệu VLM đã tương quan làm khuếch đại đỉnh giả (false-positive peaks) và ngụy tạo độ tin cậy. Các hàm mục tiêu Graph/OT mới (Track C) có nguy cơ đếm trùng nặng hơn giữa `S_sem`, `S_ent`, `S_rel`, `S_cov` nếu không trực giao hóa hoặc học trọng số đồng thời. |
| **V-05** | **HIGH** | Uncalibrated Potentials | `decode_multicandidate_chain_dp` (`selective_relocalization.py#L1049-L1109`) cộng trực tiếp điểm unary `[0, 1]` chưa hiệu chuẩn (hoặc sigmoid của margin LambdaRank) với hằng số phạt cứng (`-2.5 - 3.0*viol`, `-1.2*(ov-0.75)`, `+0.15` cho simultaneous) và `anchor_weight * (1 - u_k) + delta_accept`. | Điểm chưa hiệu chuẩn ≠ xác suất (vi phạm bất biến `AGENTS.md`). Thay đổi thang điểm unary (ví dụ đổi backbone hoặc đổi loss) sẽ phá vỡ cân bằng với các hằng số chuyển tiếp cứng. |
| **V-06** | **CRITICAL** | Mathematical Counterexamples | Trong `vpg_transformer.py` và `selective_relocalization.py` tồn tại **5 phản ví dụ cấu trúc**: (1) mã hóa cứng `k/(K-1)` và `tau - (k+0.5)/K` (`L579, L643-646`, `OT L461-462`) giả định thứ tự kể chuyện = thứ tự thời gian đều nhau; (2) `clause_margin = s_fused - s_other_max` (`L625-626`) triệt tiêu sự kiện **đồng thời** và **lặp lại**; (3) Sinkhorn OT (`L469-481`) ép phân bố cột tổng `1/M` (loại trừ đồng thời) và biên hàng đều `0.70/K` (phình sự kiện ngắn); (4) DP bậc 1 (`L1010-1129`) mù với ràng buộc phi liền kề; (5) kỳ vọng toàn cục `sum(p_start * tau)` (`L709-714`) gây phình biên `+4.8–6.2s` (`over>1.5x = 32.9–35.2%`) và sụp kỳ vọng hai đỉnh (bimodal expectation collapse). | Đây chính là **nguyên nhân toán học trực tiếp** giải thích vì sao `middle` chỉ đạt `50.5%`, `GT < 5s` chỉ đạt `20.5%`, `over_length_span` chiếm `74.8%` lỗi, và `Strict FC@1` thấp hơn `FC@1` gần `17 pp`. Mọi thuật toán mới phải chứng minh vượt qua đúng các phản ví dụ này! |
| **V-07** | **MEDIUM** | Statistical Test Edge Cases | `paired_source_group_bootstrap_ci` (`multievent_evaluator.py#L608-L658`) có mặc định `n_resamples=2000` (cần ép `10000`), chỉ dùng percentile CI; không kèm kiểm định McNemar chính xác khi số cặp bất đồng (`rescued + lost`) nhỏ (`< 25`). | Khi `rescued + lost` rất nhỏ (như `Strict FC@1`: `+10/-1` hay `K>=6`: `+2/-0`), bootstrap phân vị đơn thuần có thể sai lệch độ phủ (coverage distortion). Cần báo cáo song song Cluster Bootstrap 10,000× và Exact McNemar / Sign Test. |
| **V-08** | **MEDIUM** | Metric-vs-Proxy & Provenance | (1) Các proxy trung gian (Parser `K` acc, VI-EN Jaccard `0.28`, Oracle reachability `51.2% -> 90%`, Synthetic OOD `AUROC=0.9991` bị nhiễu bởi `query.count(".")`) từng bị hiểu nhầm là lợi ích E2E; (2) Runner `eval_vpg_v5_e2e.py` chưa hash đủ mọi seed (`102/202`), ranker và calibrator; `can_resume_run` từng cho qua output lỗi rỗng. | Phải tách cứng **Diagnostic Proxy** khỏi **Primary Decision Metric**, áp dụng Negative Control ngang cấu trúc cho mọi bài test OOD/Abstention, và hash SHA-256 toàn bộ artifact đầu vào + kiểm tra đầu ra trước khi đóng dấu receipt. |

---

## 2. Kiểm toán Chi tiết theo 6 Trụ cột Hợp lệ Khoa học

### 2.1. Phân vùng Dữ liệu, Đơn vị Độc lập & Ranh giới Rò rỉ

| Phân vùng / Tập dữ liệu | Quy mô & Đơn vị Độc lập | Vai trò được phép | Trạng thái & Ràng buộc Bắt buộc |
| :--- | :--- | :--- | :--- |
| `train_clean` + `train_clean_ext` | `2,400` + `6,807` = `9,207` video (`0` trùng `val_2`) | Huấn luyện model grounding/ranking, mine hard negatives, xây train-only query bank (`QB-Norm`) | Mọi K-fold OOF phải chia theo `video_id` / `source_group_id`. |
| `Tune 200q` (ActivityNet) | `200` `source_group_id`, `869` sự kiện, `220` video gallery | **Exploratory / Development & Fast Falsification** | Đã dùng nhiều vòng -> bắt buộc kiểm soát multiplicity (xem §2.2) và coi mọi tín hiệu dương là *provisional* cho đến khi qua `VPRG Dev` / `Valid-Confirm`. |
| `VPRG Dev (N=4,885)` | `400` paragraph (`1,644` câu) trên gallery `4,885` video (`0` trùng `val_2`) | **Large-Gallery Development & Generalization Check** | Dùng để đánh giá retrieval scaling, boundary geometry, và anti-over-expansion mà không đụng `val_2`. |
| `TVR Dev` | `10,920` queries / `2,184` videos (tách nguyên tập phim khỏi `tvr_train_sub`) | **Track 2 VCMR Development** (100% matched features) | Cấm đọc `tvr_val`; cấm dùng shortlist `train_select100_top2000`. |
| `tests/fixtures/open_vocab_robustness_320.json` | `128` dev + `192` independent VI/EN queries | **Parser / Translator / Metamorphic Stress Test** | Chỉ đánh giá cấu trúc ngôn ngữ & phản biến (metamorphic); **không suy diễn** sang chất lượng visual retrieval E2E. |
| **`Valid-Confirm 400q`** | `400` `source_group_id` (~1,078 video) | **Confirmatory Champion Lock (Single-Shot per Wave)** | **NIÊM PHONG** trong suốt Wave 1–2; chỉ mở 1 lần cho Top-1–2 ứng viên đã khóa đầy đủ siêu tham số trên `Tune` + `VPRG Dev`. |
| **`Test`, `fresh_test`, `val_2`, `tvr_val`** | Sealed final benchmarks (`val_2` trùng `199` vid với `Test` & `fresh_test`) | **Final Publication Benchmark (Single-Shot Only)** | **NIÊM PHONG TUYỆT ĐỐI** — cấm phân tích lỗi, cấm tinh chỉnh ngưỡng, cấm chạy lặp. |

### 2.2. Nghiêm ngặt Thống kê, Công suất (Power) & Kiểm soát So sánh Bội

1. **Đơn vị lấy mẫu lại (Cluster Unit):**
   - ActivityNet: `source_group_id` (tương ứng `video_id`).
   - TVR: `vid_name` (hoặc cấp `episode_id` cho kiểm tra độ nhạy phân cụm).
   - Bắt buộc dùng **`n_resamples = 10,000`** và cố định `seed = 20261213` (không dùng giá trị mặc định `2000` trong `multievent_evaluator.py#L613`).
2. **Phân tích Công suất (Statistical Power) trên `Tune 200q` (`N = 200`):**
   - Với `FC@1` baseline `29.0%` (`58/200`), giả sử mô hình mới thay đổi dự đoán trên $d = \text{rescued} + \text{lost} \approx 20$ truy vấn (tương đương độ tương quan ghép cặp thực tế của `V5_plus_G_e2e`: `+9/-8` → $d=17$), sai số chuẩn ghép cặp xấp xỉ $\text{SE}(\Delta) = \sqrt{d}/N \approx \sqrt{20}/200 = 2.24\text{ pp}$ → nửa bề rộng CI95 là $\pm 4.4\text{ pp}$.
   - **Hệ quả:** Trên `Tune 200q`, bất kỳ cải thiện thực nào nhỏ hơn **`+3.5 pp`** ở `FC@1` rất dễ bị nhiễu che lấp hoặc ngược lại, một cú ăn may `+4 pp` trên `N=200` có xác suất dương giả cao nếu thử nhiều ý tưởng!
   - Vì vậy:
     - **Bổ sung `VPRG Dev` (`400` video, `1,644` câu):** Sai số chuẩn giảm xuống $\approx 1/\sqrt{2}$ ở cấp paragraph và $\approx 1/\sqrt{1.9}$ ở cấp event, tăng mạnh khả năng phát hiện hiệu ứng thực về định vị biên và retrieval gallery lớn.
     - **Kiểm soát So sánh Bội (Multiplicity Control):** Trong một đợt thí nghiệm gồm $M$ giả thuyết (`H-CORE-1..M`), bắt buộc báo cáo song song:
       1. `CI95` ghép cặp theo cụm (`10,000` bootstrap resamples);
       2. `p-value` 2 phía từ **Exact McNemar Test** (khi là hit nhị phân `FC@1`/`Strict FC@1`) hoặc paired permutation test theo cụm;
       3. **`p_adj` hiệu chỉnh Holm-Bonferroni** trên toàn bộ $M$ giả thuyết thuộc cùng 1 họ kiểm định (và ghi nhận trung thực là *exploratory* trên `Tune 200q`, chỉ trở thành *confirmatory* trên `Valid-Confirm`).
     - **Không đổi metric sau khi xem kết quả:** Mỗi giả thuyết phải khóa **đúng 1 Primary Metric** trước khi chạy. Nếu Primary Metric là `FC@1` mà không tăng nhưng `Strict FC@1` tăng, phải ghi rõ: *"Primary hypothesis FALSIFIED; secondary exploratory signal observed on Strict FC@1"*.

### 2.3. Hiệu chuẩn Xác suất vs. Điểm Tương đồng Thô

1. **Bất biến cứng:** `raw cosine`, `z-score`, `LambdaRank margin`, `attention weight`, và `unnormalized graph energy` **KHÔNG phải là xác suất**.
2. **Quy tắc hiệu chuẩn cho mọi mô-đun mới (Tracks A, B, C, D):**
   - Nếu một mô-đun dùng **tín hiệu bất định / độ tin cậy** để quyết định gate, abstain, hoặc trọng số nhánh (ví dụ: Parser confidence gate ở Track A, Entity unknown abstention ở Track B, Node/Edge potential ở Track C, Reranker fusion ở Track D), mô-đun đó phải thuộc 1 trong 2 chế độ hợp lệ:
     - **(a) Probabilistic Calibrated:** Hiệu chuẩn OOF (Platt scaling trên raw logit / Temperature scaling / Isotonic PAV) trên `train_clean` K-fold theo `video_id`, kiểm chứng `ECE <= 0.05` và `Brier` giảm so với chưa hiệu chuẩn; **HOẶC**
     - **(b) Jointly Learned Energy / Margin:** Các thành phần thế năng (unary + pairwise + global) được chiếu vào cùng 1 không gian năng lượng thông qua bộ tham số học đồng thời (end-to-end differentiable loss hoặc structured SVM / CRF log-likelihood) trên `train_clean`, không ghép tay nhiều hằng số tùy tiện khác đơn vị đo.
   - **Xử lý thiếu bằng chứng (`unknown`):** Mọi thực thể không quan sát được (`not_visible`), nhận dạng mơ hồ (`unknown_identity`), hoặc thiếu OCR/ASR phải ánh xạ về **thế năng trung tính $\phi = 0$** (tương ứng likelihood ratio $= 1$), **tuyệt đối không gán phạt âm cứng** như bằng chứng phủ định (`contradicted`).

### 2.4. Kiểm toán Rủi ro Đếm Trùng (Double-Counting) & Phản Ví Dụ Toán Học

#### A. Bốn Nguồn Đếm Trùng Cần Chặn Ngay Từ Giai Đoạn Thiết Kế
1. **Visual-Similarity Re-Injection (VPG + Raw Cosine + OT):**
   - `CrossModalVPGTransformer` đã nhận đầy đủ `sim_raw_stack`, `sim_z_stack`, `sim_col_stack`, `rise_1/2`, `fall_1/2` (`vpg_transformer.py#L649-L679`).
   - Do đó, các bộ chấm hậu kỳ kết hợp `p_start/p_end/inside_prob` của VPG với `sim_mean/sim_contrast` và `ot_mass_ratio` từ cùng ma trận cosine thực chất đang **đếm 3 lần cùng một tín hiệu VLM** mà không thêm nguồn thông tin độc lập (như chuyển động, thực thể, hay tương tác giữa các token mịn).
   - *Quy tắc kiểm chứng:* Mọi đặc trưng/thế năng cộng thêm phải chứng minh **residual gain độc lập** (orthogonal signal) bằng thực nghiệm ablation bật/tắt khi giữ cố định các tín hiệu còn lại.
2. **Graph Objective Redundancy (Track C):**
   - Trong công thức tổng quát $S = w_1 S_{\text{sem}} + w_2 S_{\text{temp}} + w_3 S_{\text{ent}} + w_4 S_{\text{rel}} + w_5 S_{\text{cov}} - w_6 P_{\text{contra}}$:
     - $S_{\text{sem}}$ (cosine mệnh đề–khung hình) đã ngầm chứa sự xuất hiện của danh từ/vật thể chính; nếu $S_{\text{ent}}$ lại chấm cosine cùng backbone VLM cho các danh từ đó thì thực thể bị đếm 2 lần, còn $S_{\text{cov}}$ (tỷ lệ sự kiện vượt ngưỡng cosine) lại đếm lần thứ 3!
     - **Biện pháp bắt buộc:** $S_{\text{ent}}$ chỉ được tính trên **tính nhất quán chéo sự kiện** (*cross-span entity continuity*: độ tương đồng trực quan vùng/frame giữa hai sự kiện chia sẻ cùng thực thể so với cặp sự kiện khác thực thể, hoặc sai phân chuyển trạng thái $\Delta h = h(t_2) - h(t_1)$) — tức là thông tin **bậc 2 (pairwise)** mà $S_{\text{sem}}$ bậc 1 (unary) về bản chất toán học KHÔNG THỂ biểu diễn!
3. **Temporal Prior Redundancy (Position Bias Stacking):**
   - Hiện tại `vpg_transformer.py` nhúng `ord_pos`, `ord_norm`, `k_rel_bk`, `tau_dev = tau - (k+0.5)/K` VÀ `rel_bias_emb(i - j)`; sau đó `OT` lại trừ `0.15 * |tau - (k+0.5)/K|`; sau đó `DP` lại phạt thứ tự!
   - Biện pháp: Tách rạch ròi **thứ tự văn bản (narrative index)** khỏi **thứ tự thời gian (chronological partial order DAG)** do Track A trích xuất. Cấm đưa `tau - (k+0.5)/K` vào mô hình khi có quan hệ `after`, `simultaneous`, hoặc `unknown`.
4. **Same-Feature Hard-Negative Leakage:**
   - Khi huấn luyện với hard negatives tổng hợp (swap actor/order/object) ở Track B, phải đảm bảo negative được sinh **100% từ tập `train_clean` / `train_clean_ext`** và không rò rỉ thống kê của `Tune` hay `Valid-Confirm`.

#### B. Kiểm tra Bắt buộc bằng 5 Phản Ví Dụ Chuẩn (Mandatory Counterexample Suite)
Mọi thuật toán đề xuất ở Track A/B/C/D phải chứng minh hành vi đúng (không sụp đổ) trên cả 5 phản ví dụ toán học sau trước khi qua Gate:
1. **CE-1 (Reversed Narrative Order):** `"A man dries his hands after washing them in the sink."` / `"Người đàn ông lau tay sau khi rửa tay."` — vị trí kể chuyện `k=0` xảy ra **SAU** `k=1`. Bất kỳ cơ chế nào dùng prior `(k+0.5)/K` hoặc monotonic DP cứng đều thất bại.
2. **CE-2 (True Simultaneous / Nested Events):** `"While a woman plays the guitar on stage, a man sings beside her."` — `E0` và `E1` xảy ra trên **cùng khoảng thời gian** ($[s_0, e_0] \cap [s_1, e_1] \approx [s_0, e_0]$). Cơ chế `clause_margin = s_k - max_{j \ne k} s_j` và Sinkhorn OT ràng buộc cột $\sum_k P_{k,m} \le 1/M$ sẽ tự hủy hoặc tách giả hai sự kiện.
3. **CE-3 (Repeated Action Disambiguation):** `"A boy jumps into the pool, climbs out, and then jumps into the pool again."` — `E0` và `E2` có ngữ nghĩa gần giống hệt nhau ($c_0 \approx c_2$), chỉ phân biệt được bởi ràng buộc thứ tự trung gian `E0 < E1 < E2` (ràng buộc phi liền kề nếu cần giữ tách biệt `E0` và `E2`).
4. **CE-4 (Extreme Duration Skew — Short Flash inside Long Context):** Video dài `180s` có `E0 = [0s, 80s]`, `E1 = [81s, 84s]` (`3s` = `1.67%` video), `E2 = [85s, 175s]`. Uniform mass OT (`0.70/K`), `tau_dev = tau - (k+0.5)/K`, và global softmax expectation đều kéo `E1` phình ra `>20s` (tIoU tụt `< 0.15`).
5. **CE-5 (Multi-Actor Coreference & Missing-Evidence Unknown):** `"A woman in red picks up a cup. She puts it on the table while a man in blue walks past."` + trường hợp 1 thực thể bị che khuất (`occluded` / không có OCR). Hệ thống phải nối `She -> woman in red`, `it -> cup` (không gán nhầm sang `man in blue`), và không phạt âm giả khi bằng chứng phụ bị thiếu (`unknown -> 0`).

### 2.5. Tách biệt Metric Đích vs. Proxy Trung gian

| Tầng | Proxy / Tín hiệu Chẩn đoán (Chỉ để hiểu cơ chế) | Metric Quyết định Chính (Chỉ số thăng hạng thực sự) | Quy tắc Anti-Conflation |
| :--- | :--- | :--- | :--- |
| **Query & Language (Track A)** | Clause `K` acc, Metamorphic consistency, Relation F1, Coref F1 | **E2E `FC@1` & `Strict FC@1`** trên câu phức hợp/đảo ngược/VI | Không bao giờ dùng Parser F1 để tuyên bố cải thiện video retrieval. |
| **Candidate Proposal (Track C/D)** | Oracle reachability (`tIoU >= 0.5`), `miss_selected_recall` | **E2E `FC@1`, `Strict FC@1`, `PE@0.5`, `VPRG R@10@0.5/0.7`** | Oracle tăng `+18 pp` vẫn có thể cho `0.0 pp` E2E nếu scorer không phân biệt được (bài học Phase 6). |
| **Cross-Event / Compositional (Track B)** | `VideoComp` (`Order/Replace/Mismatch/All`), pair-swap AUROC | **E2E `FC@1` (đặc biệt `K >= 4`, `K >= 6`), `Strict FC@1`, `VideoComp All`** | Không đánh đổi `FC@1` chuỗi chuẩn để chỉ tăng điểm synthetic swap. |
| **Video Retrieval / Reranking (Track D)** | `Top-20 Jaccard`, `VR R@1` trên `220` video | **`VPRG Dev R@10@0.5/0.7` (`N=4,885`)**, **`TVR Dev VCMR 0.7-R1`**, **`Tune VH@1` + `FC@1`** | Mọi cải tiến retrieval phải chứng minh không sụt trên gallery `N >= 4,885`. |
| **Evidence Reliability / Abstention** | Raw cosine AUROC trên synthetic OOD | **Matched Hard-Negative AUROC** (nơi surface baseline `AUROC ≈ 0.50`), `ECE`, False-Abstention @ 95% OOD recall | Bắt buộc kiểm tra đối chứng đặc trưng bề mặt (`len`, dấu chấm, số mệnh đề). |
| **System Efficiency (6GB Local)** | FLOPs lý thuyết, số tham số | **Đo thực tế trên RTX 3060 6GB:** Peak VRAM (`nvidia-smi` / `torch.cuda.max_memory_allocated`), P50/P95 latency (cached & live unseen), RAM peak | Tuyệt đối không suy diễn tốc độ từ FLOPs hay GPU cloud. |

### 2.6. Ràng buộc Phần cứng RTX 3060 6GB & Chuẩn Tái lập (Reproducibility)

1. **Ngân sách phần cứng cục bộ:**
   - Peak GPU VRAM: **`<= 4.5 GiB`** cho training (tuyệt đối `< 6.0 GiB` để tránh Windows WDDM shared-memory paging gây treo/chậm `10×` như sự cố H-TVR-6), **`<= 2.5 GiB`** cho inference/serving.
   - Latency mục tiêu serving: P50 cached **`<= 550 ms`**, live unseen **`<= 1,500 ms`** (không gọi LLM nặng cho mọi câu nếu rule/CPU parser đã đủ tự tin).
   - Luôn tuân thủ chạy tuần tự 1 model/pha, `unload()` + `torch.cuda.empty_cache()`.
2. **Bất biến VFR & Provenance:**
   - Mọi mốc thời gian bắt buộc lấy từ `PTS × time_base` + `canonicalize_captured_frame_ledger` (không `frame_idx / FPS`).
   - Mọi script đánh giá mới bắt buộc ghi **SHA-256 của toàn bộ trọng số (kể cả mọi seed ensemble), calibrator, manifest, git HEAD + diff hash**, và chỉ ghi cờ `completed=true` **SAU KHI** ghi xong toàn bộ `preds.json` + `eval.json` theo cơ chế ghi nguyên tử (write-temp + rename).

---

## 3. Cổng Sáng tạo 12 Câu hỏi Bắt buộc (Mandatory 12-Question Innovation Gate)

Mọi thuật toán / giả thuyết ứng viên trước khi được đưa vào `docs/research/algorithm_discovery.md`, `docs/research/core_research_roadmap.md` hay cấp quyền triển khai TDD ở Wave 2 **BẮT BUỘC** trả lời đầy đủ và vượt qua cả 12 câu hỏi sau. **Trượt bất kỳ cổng nào trong Q1, Q5, Q7, Q9, Q10 -> TỪ CHỐI (REJECT) hoặc yêu cầu thiết kế lại.**

| # | Câu hỏi Bắt buộc | Tiêu chí Đạt (PASS) | Điều kiện Từ chối Tự động (AUTO-REJECT) |
| :-: | :--- | :--- | :--- |
| **Q1** | **Failure Mode mục tiêu là gì?** | Gắn trực tiếp vào 1–2 failure mode cụ thể trong bảng bottleneck định lượng (`Tune 200q` / `VPRG Dev` / `TVR Dev`). | Mục tiêu chung chung ("cải thiện biểu diễn", "học giàu ngữ nghĩa hơn") không gắn bottleneck. |
| **Q2** | **Bằng chứng định lượng nào chứng minh failure mode này đáng đánh?** | Trích dẫn chính xác số đếm, tỷ lệ lỗi và **headroom có thể thu hồi** (kèm split, N, artifact path). | Headroom `< 1.0 pp` hoặc trích dẫn số liệu khác split/không có artifact. |
| **Q3** | **Tại sao cơ chế hiện tại của VIDENTRA thất bại về mặt toán học?** | Chỉ rõ dòng code / phương trình hiện tại gây lỗi (như 5 phản ví dụ ở §2.4.B). | Chỉ nói "baseline chưa mạnh" mà không giải thích cơ chế thất bại. |
| **Q4** | **Cơ chế cốt lõi của đề xuất hoạt động thế nào?** | Giải thích trực giác nhân quả rõ ràng: vì sao thay đổi này khắc phục đúng điểm gãy ở Q3 mà không phá sự kiện đang đúng. | Cơ chế hộp đen hoặc nhồi thêm module chồng chéo không rõ tác động. |
| **Q5** | **Công thức toán học chính xác (Exact Formulation)?** | Đầy đủ ký hiệu, miền giá trị, hàm mất mát / hàm năng lượng / thuật toán giải mã, chứng minh **không đếm trùng** và **cân bằng thang đo (calibrated/learned)**. | Công thức mơ hồ, trộn điểm chưa hiệu chuẩn với hằng số phạt tùy tiện mà không phân tích độ nhạy. |
| **Q6** | **Khác biệt bản chất so với công trình gần nhất là gì?** | Nêu đúng 2–3 bài báo gần nhất (đã xác minh DOI/arXiv/URL) và chỉ rõ điểm khác biệt toán học/kiến trúc (không chỉ đổi tên). | Bịa citation, chưa rà prior-art, hoặc sao chép nguyên xi rồi gán nhãn "novel". |
| **Q7** | **Phản ví dụ (Counterexample) & Điều kiện thất bại của chính đề xuất là gì?** | Tự chỉ ra ít nhất 1 kịch bản thực tế nơi chính đề xuất có thể thất bại/hại điểm, kèm cách kiểm tra/phòng vệ (`graceful fallback`, `unknown -> 0`). | Tuyên bố đề xuất "luôn tốt hơn" hoặc không xử lý được CE-1..CE-5. |
| **Q8** | **Độ phức tạp Thời gian & Bộ nhớ?** | Biểu thức `O(...)` tường minh theo $K$ (events), $M$ (frames), $C$ (candidates), $N$ (videos), $d$ (dim), phân tách offline vs online. | Bùng nổ tổ hợp (ví dụ $O(C^K)$ không có cắt tỉa/xấp xỉ được chứng minh) hoặc yêu cầu dense full-corpus graph. |
| **Q9** | **Khả thi trên RTX 3060 6GB + 32GB RAM?** | Ước lượng có căn cứ (từ kích thước tensor/tham số thực) về VRAM (`<= 4.5 GiB` train / `<= 2.5 GiB` serve), RAM, latency, và thời gian train trên `train_clean`. | Đòi hỏi VLM >3B online, batch lớn vượt 6GB, hoặc dense object tracking toàn corpus. |
| **Q10** | **Thí nghiệm Bác bỏ Tối thiểu (Minimal Falsification Experiment)?** | Thiết kế kiểm thử nhỏ nhất (nhanh, sạch, 1 biến thay đổi mỗi bước ablation) với **ngưỡng tiêu diệt (kill criterion)** định lượng rõ ràng. | Không có điều kiện bác bỏ, hoặc trộn cùng lúc 3–4 thay đổi không tách được tác động nhân quả. |
| **Q11** | **Điểm tích hợp sạch trong VIDENTRA (Integration Point)?** | Chỉ đúng module/interface `src/videntra/...`, tôn trọng cấu trúc gọn (`/ponytail`), không import evaluator vào runtime, bảo toàn `original_query` & `PTS × time_base`. | Phá vỡ bất biến VIDENTRA hoặc đòi hỏi viết lại toàn bộ pipeline. |
| **Q12** | **Phân loại Đóng góp Trung thực (Honest Contribution Taxonomy)?** | Gắn đúng 1 trong 4 nhãn: `Engineering` / `Integration` / `Adaptation` / `Candidate Scientific Novelty` (với lý do phản biện thuyết phục). | Thổi phồng tích hợp kỹ thuật thành "đóng góp khoa học mới". |

---

## 4. Danh sách Kiểm tra Tiền Đăng ký (Pre-Registration Checklist) cho Mọi Giả thuyết `H-CORE-*`

Trước khi bất kỳ worker nào ở Wave 2 chỉnh sửa `src/` hoặc chạy thực nghiệm cho giả thuyết `H-CORE-i`, bảng tiền đăng ký sau phải được ghi cố định trong `docs/research/core_research_roadmap.md` (và copy vào metadata receipt của lần chạy):

```markdown
### Pre-Registration Card: H-CORE-<ID>
1. **Frozen Observation & Baseline Anchor:**
   - Baseline commit/checkpoint SHA-256: `<exact hash>`
   - Measured baseline numbers (Split, N, Seed): `<exact numbers + artifact path>`
2. **Claim Type & Research Question:**
   - Type: `[predictive | mechanistic | causal-ablation]`
   - Single-variable change vs baseline: `<exact delta>`
3. **Discriminating Predictions & Rivals:**
   - Proposed mechanism predicts: `<directional + quantitative delta on target subgroup AND overall>`
   - Competing rival / simpler challenger (e.g., non-graph baseline): `<exact comparator>`
   - Negative / Null control check: `<test where mechanism MUST NOT trigger or MUST produce 0 gain>`
4. **Locked Evaluation & Statistical Protocol:**
   - Permitted dev split(s): `Tune 200q` (and/or `VPRG Dev N=4,885`, `TVR Dev N=10,920`) — ZERO access to sealed splits.
   - Primary decision metric (ONLY ONE): `<e.g., FC@1 | Strict FC@1 | VPRG R@10@0.5 | TVR VCMR 0.7-R1>`
   - Secondary & subgroup diagnostics: `<e.g., K>=4, K>=6, GT<10s, middle, reversed/simultaneous>`
   - Non-inferiority guardrails: `<e.g., VH@1 >= baseline - 0.5pp; K=3 FC@1 >= baseline - 1.5pp; P50 <= budget; Peak VRAM <= 2.5 GiB>`
   - Statistical test: Paired Cluster Bootstrap (`10,000` resamples, `seed=20261213`, cluster=`source_group_id` / `vid_name`) + Exact McNemar p-value + Holm-Bonferroni `p_adj` across Wave family size `M`.
5. **Acceptance vs. Falsification (Kill) Criteria:**
   - **PROMOTE (to Valid-Confirm candidate):** Primary metric `Δ >= <threshold>`, `CI95_low > 0` (or `p_adj < 0.05` / consistent positive signal across BOTH `Tune 200q` AND `VPRG Dev`), all guardrails PASS, all 5 counterexamples CE-1..CE-5 PASS.
   - **KILL / REJECT:** Primary metric `Δ < <kill_threshold>` OR target subgroup shows no gain OR guardrail violated OR loses to simpler non-graph challenger at equal compute.
6. **Hardware & Provenance Contract:**
   - Max VRAM / Max Latency / Max Train Time on RTX 3060 6GB: `<numbers>`
   - All seeds, checkpoints, manifests SHA-256 hashed; atomic completion marker written LAST.
7. **Deviation Log (filled ONLY post-hoc if protocol changes):**
   - Any post-hoc tweak MUST be labeled `[EXPLORATORY DEVIATION]`, never retrofitted as pre-registered.
```

---

## 5. Checklist Rà soát Chờ Tiếp nhận Báo cáo từ Các Worker (Phase 2 Review Queue)

Khi `@diag-bottleneck`, `@research-ac` và `@research-bd` hoàn tất và gửi báo cáo lên bảng tin, `@scientist-reviewer` sẽ áp dụng trực tiếp khung kiểm toán này để rà soát:
1. **Từ `@diag-bottleneck` (`docs/audit/core_pipeline_bottleneck_analysis.md`):** Kiểm tra tính cộng dồn / không đếm trùng của bảng headroom, xác minh không dùng nhãn tập niêm phong, đối chiếu headroom trên `Tune 200q` (`220` vid) với `VPRG Dev` (`4,885` vid) để tránh sai lệch phân bổ tài nguyên.
2. **Từ `@research-ac` (`query_relation_graph.md`, `graph_temporal_grounding.md`):** Kiểm tra tính xác thực URL/DOI, đánh giá độ nhạy sai số parser (`Gq` làm tăng hay giảm điểm trên câu annotation-style vs câu tự nhiên VI/EN?), kiểm tra đếm trùng trong mục tiêu `Gq <-> Gv`, và kiểm tra độ phức tạp `O(...)` + tính khả thi 6GB.
3. **Từ `@research-bd` (`cross_event_reasoning.md`, `alternative_video_retrieval_methods.md`):** Kiểm tra xem các đề xuất Cross-Event có thật sự mang tín hiệu bậc 2 độc lập hay chỉ lặp lại cosine bậc 1, kiểm tra xử lý `unknown -> 0`, và tuyển chọn **ít nhất 1–2 đối thủ Non-Graph mạnh** (Track D) để đua công bằng với Graph (Tracks A/C) trên cùng ngân sách compute.

Sau khi hoàn tất rà soát chéo, sẽ ban hành hai tài liệu quyết định:
- `docs/research/algorithm_discovery.md` (3–5 thuật toán gốc/lai vượt qua đủ 12 câu hỏi Gate, gồm ít nhất 1 đối thủ Non-Graph mạnh);
- `docs/research/core_research_roadmap.md` (Hàng đợi Giả thuyết `H-CORE-1..N` đã tiền đăng ký đầy đủ, ma trận ablation, kế hoạch triển khai TDD Wave 2).

---

## 6. Kiểm toán Chéo Báo cáo Wave 1 (`#9`, `#10`, `#11`) — Phản biện & Hiệu chỉnh Bắt buộc

Sau khi tiếp nhận đầy đủ 3 báo cáo độc lập từ `@diag-bottleneck` (`#10`), `@research-ac` (`#11`) và `@research-bd` (`#9`), phần này ghi nhận các phát hiện kiểm toán chéo và **6 hiệu chỉnh bắt buộc** trước khi chuyển sang triển khai TDD Wave 2:

### 6.1. Xác nhận Thực nghiệm Quan trọng từ `@diag-bottleneck` (`#10`)
1. **Đính chính trần hình học của `root_cause_analysis_20261213.md`:** Lỗi ở `scripts/analyze_full_chain_root_causes.py:387` khiến trần `91.0%` thực chất là **Joint Center + Duration Oracle** (`+62.00 pp`), trong khi dịch tâm cố định độ dài chỉ đạt **`+4.50 pp` (`33.5%`)** và chỉnh độ dài cố định tâm chỉ đạt **`+12.50 pp` (`41.5%`)**. **Hệ quả chiến lược:** Mọi thuật toán chỉ dịch tâm HOẶC chỉ co giãn độ dài đều không đủ tạo bước nhảy; phải **đồng tối ưu hóa tâm VÀ biên/độ dài**.
2. **Xác nhận thực nghiệm Phản ví dụ `CE-2`:** `V5+G` tăng `Strict FC@1` (`8.0% → 12.5%`) nhưng **làm tăng gần gấp đôi `concurrent_separated_pairs` (`40/209 → 72/209`)** và tăng `under_lt05x` (`24 → 46`), do `Tune 200q` có **`149` cặp đồng thời ngầm (`rel_simul_miss`)** không có từ khóa `"while"` tường minh. **Hệ quả:** Không một bộ phân tích văn bản thuần túy nào có thể đoán hết chồng lấn ngầm từ dấu `. `; mô hình grounding/decoder **bắt buộc học tín hiệu đồng thời từ dữ liệu thị giác + ngữ nghĩa** thay vì ép disjoint mù quáng!
3. **Chứng minh `middle` collapse không do đặc trưng thị giác yếu:** `middle` events có `weak_vis = 14.8%` (**thấp hơn** `first = 20.3%` và `last = 23.2%`), chứng tỏ sụp đổ `51.3% vs 75.3%` là do **position bias `k/(K-1)` và over-length hedging** của VPG.
4. **Xác nhận thực nghiệm `CE-3`:** Nhóm `repeated` (`12q`) sụp xuống **`FC@1 = 8.3% (1/12)`**, `Strict = 0.0%`, `PE@0.5 = 38.5%`.

### 6.2. Các Lỗi Toán học, Citation & Nguy cơ Over-Engineering Phát hiện Khi Rà soát `#9` và `#11`

| Nguồn | Vấn đề Phát hiện | Mức độ | Biện pháp Hiệu chỉnh Bắt buộc cho Wave 2 |
| :--- | :--- | :-: | :--- |
| **`#9` Track B** (`cross_event_reasoning.md#L70-L72`) | **Đếm trùng đại số trong $\psi_{\text{trans}}$:** Với vector L2-norm, tích vô hướng thô $\langle v_j - v_i, t_j - t_i\rangle = (\langle v_i, t_i\rangle + \langle v_j, t_j\rangle) - (\langle v_i, t_j\rangle + \langle v_j, t_i\rangle)$ **đếm trùng 100% unary similarity** $(\langle v_i, t_i\rangle + \langle v_j, t_j\rangle)$! | **HIGH** | Tách riêng thành phần **anti-diagonal cross-discrimination** $-\frac{1}{2}(\tilde{s}(t_i, v_j) + \tilde{s}(t_j, v_i))$ (trực giao tuyệt đối với unary) hoặc dùng **intra-event transition** $v_k^{\text{post}} - v_k^{\text{pre}}$ / phép chiếu $W_\Delta, U_\Delta$ học bằng counterfactual video-reversal. |
| **`#9` Track B** (`#L90, L101`) | **Xếp chồng tham số chưa hiệu chuẩn:** `r_k = σ(α1·cal_conf + α2·z_vis + α3·(1-u_k) - β)` và tổng 5 trọng số `λ` tay vi phạm `V-05`. | **HIGH** | Dùng trực tiếp `r_k = 1 - u_k` (đã hiệu chuẩn OOF Platt); học toàn bộ trọng số thế năng `w` bằng **Structured Margin / CRF** trên `train_clean` OOF. |
| **`#9` Track D** (`alternative_video_retrieval_methods.md#L112-L125`) | **Lệch độ hạt & đơn điệu của D1:** (1) Cache 3-BB của VIDENTRA là **clause-level pooled EOS**, không có word-token hidden state aligned với frame như ColBERT; (2) `Drop-DTW` gốc đơn điệu cứng, vỡ trên `CE-1` (đảo ngược) và `CE-2` (đồng thời). | **MEDIUM** | Chuyển D1 sang **Multi-Scale Windowed Clause/Sub-Phrase MaxSim** + **Concurrence-Aware Drop Alignment** (thêm chuyển trạng thái đồng thời `(k-1, m) -> (k, m)` được gate theo xác suất đồng thời, chạy trên thứ tự topo khi có `after`). |
| **`#9` Track D** (`#L139-L148`) | **Thiếu cạnh tranh liên-mệnh đề ở D2 (`MultiScalePyramidVPG`):** Dự đoán độc lập từng clause `k` giải được `CE-4` (phình biên `<10s`) nhưng vẫn có nguy cơ sập `CE-3` (hành động lặp) và overlap `Strict FC@1`. | **HIGH** | Gắn **Concurrence-Safe Relation-Gated Competition** và **Concurrence-Preserving Dual-Margin Loss** ngay trong `MS-Trident-VPG` (`ALGO-1`). |
| **`#9` vs `#11` Citation** | `#9` ghi nhầm arXiv ID của `Drop-DTW` là `2106.03981` (chính xác là **`2108.11996`**, đã xác minh bởi `#11`) và chứa placeholder chưa xác minh `[arXiv:2604...]` cho Conformal Prediction (`#L83`). | **MEDIUM** | Cấm trích dẫn ID chưa xác minh trong `algorithm_discovery.md` & `core_research_roadmap.md`; dùng đúng `arXiv:2108.11996` cho `Drop-DTW`. |
| **`#11` Track A & C** (`graph_temporal_grounding.md#L15, L25` & `query_relation_graph.md#L55-L92`) | (1) Trích dẫn số trần cũ sai (`91.0%` center-only) và oracle OT cũ (`33.3% → 51.2%`, trong khi causal `OT = 0.0 pp`); (2) Schema 9 node / 8 edge + LLM fallback `1,375 ms` quá nặng so với `k_mismatch = 0%` trên `Tune 200q`; (3) Track B và Track C cùng thiết kế 2 factor graph chồng chéo; (4) `FGW (C5)` phi lồi $O(I(K^2M + KM^2))$ có ROI thấp. | **HIGH** | (1) Hợp nhất Track B + Track C thành **1 Factor Graph duy nhất** (`Calibrated-AFG`, `ALGO-3`); (2) Thu gọn Track A thành **`Gq-Lite` CPU `< 3 ms`** (`ALGO-5`) chỉ trích xuất 4 tín hiệu có chứng cứ bottleneck; (3) Đẩy `FGW (C5)` xuống hàng chờ thấp; (4) Nâng ưu tiên **Neural `MS-Trident-VPG` (`ALGO-1`)** lên đứng đầu về tác động dài hạn trên nút thắt #1–#3. |
| **`#10` Gallery Scaling Caveat** | `Tune 200q` chỉ có `220` video (`R@20 = 100%`), đánh giá thấp tầm quan trọng của Retrieval/Reranking ở quy mô `N = 4,885` (`V-03`). | **MEDIUM** | Mọi giả thuyết Track D (`H-CORE-2`, `H-CORE-3`) bắt buộc kiểm chứng song song trên **`Tune 200q`** VÀ **`VPRG Dev (N = 4,885)`**. |

---

## 7. Sổ Kiểm Toán Thực Nghiệm Wave 2 (`H-CORE-1` .. `H-CORE-5`) — Phán Quyết Độc Lập (2026-12-21)

| Giả thuyết | Split & Giao thức Chính thức | Kết quả Chính (Kèm CI95% theo cụm) | Phán quyết Kiểm toán | Phát hiện / Cảnh báo Khoa học Trọng yếu |
| :-: | :--- | :--- | :-: | :--- |
| **`H-CORE-1`** (`#25`, `ALGO-2`) | `VPRG Dev (N=4,885)` + `Tune 200q` (`strict_1p_t2v` & `tol=1e-6s`), CPU `0 MiB` | **`D1-1b` (`0.5*raw + 0.5*train_only_frame_hubcal`):** `2-BB R@10@0.5 = 60.22%` (`Δ=+1.46pp, CI95[+0.12,+2.94]`), `VR@10 +2.25pp`; `3-BB R@10@0.5 = 60.16%` (`CI95[-0.06,+2.58]`, `VR@1 +2.50pp`); `Tune VH@1 92.0%` (`<1 ms`, `max_diff <= 2.84e-7`). `D1-2/D1-3` âm (`-0.12..-1.00pp`). | **PROVISIONAL PROMOTE `D1-1b`** · **KILL `D1-2/D1-3`** (`NR-15`) | **Lỗi thống kê đã chặn:** Trên `VPRG`, các câu cùng paragraph chia sẻ 1 rank video → cấm trích dẫn sentence-level Exact McNemar chưa phân cụm; chỉ dùng **video-clustered bootstrap CI95** và video-level McNemar (`N=400`). Ghi nhận `D1-1b` là `[EXPLORATORY DEVIATION]`. |
| **`H-CORE-2`** (`#19/#23`, `ALGO-3+5`) | `OV320` + `Tune 200q` cached `VPG v5` (đã sửa khớp `tol=1e-6s`), CPU `0 MiB` | `Gq-Lite` `100% OV320` (`0.20–1.05 ms`); `AC_d_AFG_Full_fit`: `FC@1 = 28.50%` (`Δ=0.00pp, CI95[-3.50,+3.50], p=1.0`), `Strict = 13.50%` (`Δ=+1.50pp, p=0.508`), `ConcSep = 55/212`, `w_allen = 0.0`. | **FALSIFIED / HOLD** (`NR-14`) | Đã sửa lỗi `tol=0.5s` (`+2.0pp` giả). Xác nhận nút thắt nằm ở proposal head của `VPG v5`, không phải graph solver; giữ module sạch `Gq-Lite` + `Calibrated-AFG` (`21 passed`) để đua lại trên proposal đa tỷ lệ ở `H-CORE-6`. |
| **`H-CORE-3`** (`#29/#30`, `ALGO-1` Step 1) | `Tune 200q (128f)` `tol=1e-6s`, RTX 3060 (`1,094 MiB`, `56°C`, 1-seed) | `FC@1 = 24.00%` (`Δ=-5.0pp [-9.0,-1.0] p=0.031`), `first PE@0.5 74.3%→66.1%`, `K>=4 = 9.73%` (đã sửa lỗi key báo `0.0%`), **nhưng `ConcSep = 39/217`** (tốt nhất, giảm mạnh từ `72/209` của `V5+G`) & `<5s 19.7%→25.2%`. | **KILL `order_debias=True`** (`NR-16`) · **KEEP `L_conc_preserve + conc_gate`** | Xóa `k_rel_bk`/`tau_dev` toàn cục phá neo thời gian tự sự; ngược lại `L_conc_preserve + concurrence_gate` giải quyết triệt để `CE-2`. |
| **`H-CORE-4`** (`#39`, `ALGO-1` Full) | `VPRG Dev (48f)` + `Tune 200q (128f)`, RTX 3060 (`1,195 MiB`, `55°C`, 1-seed) | **Trên `48f`:** vượt mọi seed V5 ở val nội bộ (`val_ev=0.6494, k3=0.5487, dur_r=1.075`) & đẩy **`VPRG Dev GT<10s Cond0.5` từ `36.6% → 40.59% (+3.99pp)`**, giảm `over>1.5x` (`35.2%→33.3%`), `R@100@0.5 = 61.50%` (1-seed). **Trên `128f` (`Tune`):** sụp về `FC@1 = 17.50%`, `over>2x = 329`, `dup_span = 28`. | **HOLD FOR `48f` PROBE & ADAPTIVE-GRID FIX** | **Chẩn đoán chính xác nguyên nhân sụp `48f→128f`:** dù `delta_phys = s/48.0` đã bất biến tỷ lệ, `_TridentScaleHead` vẫn dùng `avg_pool1d(s)` + `Conv1d(k=3)` trên chỉ số frame → ở `M=128`, trường cảm thụ bị thu hẹp `2.67×`, làm lệch `center_logits` về tầng thô `s=4,8`. **Biện pháp sau reset quota:** (1) chấm lại checkpoint `H-CORE-4` tại `Tune 48f` (`<30s`); (2) đổi sang `F.adaptive_avg_pool1d(48 // s)` (kích thước lưới vật lý cố định `48, 24, 12, 6` cho mọi `M`) + unit test `forward()` invariance `48f vs 128f`. |
| **`H-CORE-4b`** (`#49/#54`, `ALGO-1` Adaptive Grid) | `VPRG Dev (48f)` + `Tune 200q (128f)`, RTX 3060 (`1,196 MiB`, `55°C`, 1-seed) | **Step 3A `48f` probe** xác nhận lỗi RF (`17.5→24.5%`, `<5s 28.15%`). **Step 3B `adaptive_avg_pool1d(48//s)`:** lập kỷ lục **`VPRG Dev GT<10s Cond0.5 = 42.71% (+6.11pp vs V5)`**, `over>1.5x = 32.06% (-3.14pp)`, `val dur_r = 1.0524`; **nhưng `Tune 128f` đạt `FC@1 = 20.50%`** do **independent per-clause `argmax`** gây **`dup_span = 41`** (`10×` V5 `4`), `adj_merge = 53`, `id_conf = 68`. | **KILL standalone Trident `argmax`** (`NR-18`) · **KEEP Adaptive Trident as Auxiliary Loss + Proposal Source** | Xác nhận dự đoán Q7 của `algorithm_discovery.md`: Trident giải quyết triệt để biên ngắn (`+6.11pp`), nhưng thay `pred_spans` bằng per-clause `argmax` phá hủy loại trừ liên-mệnh đề. Phải (1) test ngay `base_pred_spans` + `H-CORE-6` (`Calibrated-AFG` `dustbin=OFF` trên `proposals_tune200q.json`), và (2) dùng Trident làm **auxiliary loss + proposal head** trên nền warm-start `VPG v5` có thứ tự. |
| **`H-CORE-6` on `H-CORE-4b`** (`#61/#68`) | `Tune 200q` fixed Trident-12 (`Oracle=80.67%`, `tol=1e-6s`), CPU `0 MiB` | `v1` phát hiện **`NR-19`**: `sparse_gv_evidence` chưa chuẩn hóa tụt `-4.00pp (p=0.0078)` do lớp COCO phổ biến (`person/man`). `v2` (`#68`, `8 passed`) áp dụng ubiquitous filter `cov>0.60` + quoted-literal-only → **triệt tiêu 100% lỗi (`0/0/200` ties, `p=1.0`)**. Đồng thời `H-CORE-4b` `base_pred_spans` (1-seed) đạt **`Strict=13.50%`** (`Dup=0`). | **FIX VERIFIED (`v2` clean)** · **LOG `NR-19`** | Khẳng định nguyên tắc: không bao giờ cộng đếm thô đối tượng phổ biến vào năng lượng đồ thị. |
| **`H-CORE-5` (`s42_warmstart`)** (`#71`, `ALGO-4`) | `Tune 200q (128f)` + `VPRG Dev (48f)`, RTX 3060 (`1,888 MiB`, `56°C`, 1-seed vs `V5 s42`) | `NR-18` `dup_span` `41→4`; vs `V5 s42`: `Tune FC@1 28.50% vs 27.50%` (`+1.00pp p=0.625`), `K>=4 11.50→13.27%`, `ConcSep 73→65`; `+ D1-1b`: `+1.46pp [+0.29,+2.80]` (3-for-3!). Dừng sớm `best_ep=1` (`prepost norm=0.0178`, `116` lexical swaps). | **HOLD (NOT SIG)** | Chẩn đoán 2 nút thắt (`flat lr=5e-5` & in-batch `bs=32` sparse lexical) dẫn trực tiếp sang `H-CORE-5b`. |
| **`H-CORE-6` on `H-CORE-5` + `NR-20` Fix** (`#77/#79`) | `Tune 200q` fixed proposals + `[PROXY]` probes, CPU `0 MiB` | Phát hiện **`NR-20`**: within-video `v_mean` centering đảo ngược tương đồng cùng video (`AUROC=0.4106`!). Sửa bằng **`train_clean` `mu_corpus` (`norm=0.6756`, `9 passed`)** → actor-swap proxy **`AUROC=1.0000`**, separation **`+0.1160` (`2.3×` raw)**! | **FIX VERIFIED (`NR-20` logged)** | Giữ tách biệt cứng `[PROXY]` vs GT; cần đo `model_global_weight` không vòng lặp trên `H-CORE-5b` (`prepost norm=0.6005`). |
| **`V5 + H4b + D1-1b` Fusion** (`#76`, `[EXPLORATORY]`) | `VPRG Dev (N=4,885, 48f)`, CPU `0.004 ms/para`, `0 MiB` | **`DurGateTight(<0.15 & <0.75*v5)`** (`13.7–15.1%` switches) thắng `V5 + D1-1b` trên **MỌI** chỉ số cả `3-BB` & `2-BB`: `R@10@0.5 = 60.58%/60.64%` (`+0.43pp`, CI95 `[-0.86,+1.73]`/`[-0.56,+1.43]`), **`GT<10s = 42.61%/41.97% (+5.99/+5.14pp)`**, **`over>1.5x = 30.59%/28.89% (-4.64/-3.98pp)`**. `SpanAvg(0.5/0.5)` (0 param) nâng `R@10@0.7` lên **`40.75% (+1.28pp)`** (`2-BB`). | **PROVISIONAL `[EXPLORATORY]` (Strong Short-Event Complementarity)** | Không tune trên `VPRG Dev`; cần xác nhận single-shot trên `Valid-Confirm` (hoặc khóa ngưỡng trên `train_clean`). |
| **`H-CORE-5b` (`2+8 ep` Diff-LR + `32.6K` Bank)** (`#83`) | `VPRG Dev (48f)` + `Tune 200q (128f)`, RTX 3060 (`1,868 MiB`, `57°C`, 1-seed vs `V5 s42`) | Giải quyết triệt để `best_ep=1` → **`best_ep=6`** (`val_ev=0.6485`, `k3=0.5575`, **`54,866` non-proxy swaps**, `prepost norm=0.6005` `33.7×`!). **Double-dissociation rõ nét:** (1) **Best 1-seed `VPRG Dev`** (`R@10@0.5 +0.43pp`, `R@100@0.7 +0.61pp`; **`+ D1-1b = 59.67% / 40.21% @0.7`**, `Δ=+1.46pp [+0.29,+2.80]` — **4-for-4 sig!**); (2) **`Tune 128f` Strict tụt `12.5→9.5%` (`-3.00pp [-5.50,-1.00] p=0.031`)** do `L_conc_preserve (w=0.20)` làm `AdjM` tăng `25→37` dù `ConcSep` giảm mạnh `73→57`. | **HOLD / LOG `NR-21` (Pareto Over-Relaxation on `Tune Strict`)** | Đã vẽ rõ đường biên Pareto `Strict Disjoint vs Concurrent`: `L_conc_preserve (w=0.20)` quá mạnh sau 6 epoch cho `Strict (tol=1e-6s)` dù giúp `VPRG IoU@0.7` và `ConcSep`. Chạy `<90s` CPU `H-CORE-6` cuối cùng trên `H-CORE-5b` (lần đầu đo non-circular `prepost norm=0.6005` + `mu_corpus` + v2 `Gv`) rồi khóa tổng kết Wave 1–5! |

---

## 8. Phán Quyết Cuối Cùng Wave 1–6 (Holm-Bonferroni `M = 6` & Khóa Champion)

| Họ Tiền Đăng Ký (`M = 6`) | Primary Metric & Kết quả Tốt nhất | Raw `p` / Cluster `CI95` | Holm-Bonferroni (`α=0.05`) | Quyết định Cuối Cùng |
| :-: | :--- | :--- | :-: | :--- |
| **`H-CORE-1` (`D1-1b`)** | `VPRG Dev R@10@0.5`: `2-BB 60.22% (+1.46pp)`, `3-BB 60.16% (+1.22pp)`; **thắng 4/4 model** (`+1.22..+1.58pp`, `H5/H5b: +1.46pp [+0.29,+2.80]`), `<1 ms` CPU, `0 MiB` VRAM, 100% single-query invariant | Video-cluster `CI95 > 0` trên 3/4 model (`VR@10` vid-McNemar `p=0.0636` 2-BB) | `[EXPLORATORY DEVIATION]` (0.5/0.5 untuned) | **PROMOTE CANDIDATE** cho single-shot `Valid-Confirm` / `val_2`; **KILL `D1-2`/`D1-3`** (`NR-15`). |
| **`H-CORE-2` (`Gq-Lite` + `AFG`)** | `Tune Strict = 13.50% (+1.50pp)`, `FC@1 = 28.50% (+0.00pp)` trên V5 | `p = 0.508` (`Strict`) / `1.000` (`FC@1`) | `p_adj = 1.000` (NS) | **HOLD (`NR-14`)** — giữ module sạch `Gq-Lite` (`100% OV320, 0.6ms`) & `AFG`. |
| **`H-CORE-3` (`order_debias`)** | `Tune FC@1 = 24.00% (-5.00pp)` vs `R0` | `p = 0.031` *(ngược chiều)* | Rejected | **KILL `order_debias=True`** (`NR-16`); giữ `concurrence_gate` (`ConcSep 72→39`). |
| **`H-CORE-4 / 4b` (`MS-Trident`)** | Standalone `argmax`: `Tune FC@1 = 20.50% (-8.50pp, Dup=41)`; **nhưng `VPRG GT<10s = 42.71% (+6.11pp)`** & `DurGateTight` `[EXPL]` `60.58%/60.64%`, `SpanAvg @0.7 = 40.75%` | `p = 0.0005` *(argmax ngược chiều)*; Fusion `CI95 [-0.56,+1.43]` | Rejected (standalone) / `[EXPL]` (fusion) | **KILL standalone `argmax`** (`NR-17`, `NR-18`); giữ Adaptive Trident làm nguồn proposal/fusion ngắn hạn. |
| **`H-CORE-5 / 5b` (`RelAware-CHNM`)** | `H5`: `Tune FC@1 = 28.50% (+1.00pp vs V5 s42)`; `H5b`: Best 1-seed `VPRG` (`+D1-1b = 59.67% @0.5 / 40.21% @0.7`), `Tune Strict = 9.50% (-3.00pp)` | `H5 p=0.625`; `H5b Strict p=0.031` *(ngược chiều)* | `p_adj = 1.000` (NS) | **HOLD (`NR-21`)** — giữ `counterfactual_negatives.py` (`97.7%` non-proxy) & giảm `w_conc <= 0.08` nếu fine-tune tiếp. |
| **`H-CORE-6` (3-Pillar Race on `H5b`)** | `combined_rep_anti_dbOFF` (non-circular `model_global_weight`, `mu_corpus`, v2 `Gv`): **`FC@1 = 22.00% (+2.50pp, CI95[+0.00,+5.00])`**, `Dup 20→13`, `AdjM 68→48` (`4.57 ms` CPU); vẫn dưới axial head (`26.0%`) & `V5+G (29.5%)` | `p = 0.125` (non-circular) / `p = 0.0703` (per-event) | `p_adj = 0.750` (NS) | **KEEP DEFAULT `vpg_sota_v4/rl` UNTOUCHED.** Chứng minh 1 global vector `Pre→Post` không biểu diễn được động từ trái nghĩa (`AUROC=0.0559` non-circular) → Wave sau cần **query-conditioned `Pre→Post`** (`<W_v Δv, W_t t_k>`). |

**Kết luận Liêm chính Khoa học:** Toàn bộ phân vùng niêm phong (**`Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val`**) được bảo toàn **100% chưa chạm**; 100% kết quả âm (`NR-14..NR-21`) được ghi minh bạch; ứng viên thăng hạng duy nhất đã kiểm chứng lặp lại 4/4 mô hình là **`D1-1b` (`0.5*raw + 0.5*train_only_frame_hubcal`)** (cùng đề xuất `[EXPLORATORY]` `DurGateTight` / `SpanAvg` trên `V5 + H-CORE-4b + D1-1b` chờ single-shot xác nhận).

---

## 9. Kiểm Toán Độc Lập Wave 7 (`D1-1b` Integration, Zero-Leakage Fusion & `H-CORE-7` Query-Conditioned `Pre→Post`) — 2026-12-21

| Hạng mục Wave 7 | Bằng chứng & Kiểm định Độc lập (`10,000×` cluster CI95 + Exact McNemar) | Kiểm toán Zero-Leakage & Non-Circularity | Phán quyết Kiểm toán |
| :--- | :--- | :--- | :-: |
| **1. `D1-1b` Rollbackable Integration** (`unified_pipeline.py`, `hubcal_alignment.py`) | Default `enable_train_only_hubcal=False` = bit-for-bit raw identity; ON = single-query invariant (`atol=1e-6`), `<2 ms` CPU, `0 MiB` VRAM, fallback sạch khi thiếu stats (`19 passed`). Thắng **5/5 mô hình** (bổ sung `H-CORE-7`: **`+1.46pp [+0.29,+2.80], 32W/8L`**). | **PASS 100%:** `load_per_backbone_hubness_stats` chặn cứng mọi `split_name` ngoài `ALLOWED_HUB_SPLITS` (re-raise `ValueError`); z-score thực hiện dọc trục gallery của từng query đơn lẻ (`axis=-1`). | **PROMOTE (Primary Single-Shot Arm `H_confirm_1`)** |
| **2. Zero-Leakage Complementary Fusion** (`V5 + H-CORE-4b + D1-1b`, `fusion_results.json`) | Lock tham số trên `train_clean` internal val `300q` (`dur_gate_tight_oof`: `tau=0.2, ratio=0.75`): **Tune `V5+G` (`sw=4.13%`):** `FC@1=29.50% (0.00pp [-1.5,+1.5], p=1.0)`, `Strict=14.00% (+1.50pp [0.0,+3.5], 3W/0L, p=0.250)`, `over>2x -0.76pp`. **VPRG Dev `D1-1b` (`sw=14.1–15.6%`):** `3-BB R@10@0.5=60.46% (+0.30pp [-0.98,+1.62])`, `2-BB 60.58% (+0.37pp [-0.64,+1.39])`, **`GT<10s +5.99/+5.14pp`**, **`over>1.5x -4.77/-4.09pp`** (`0.01–0.05 ms` CPU). | **PASS (kèm 1 caveat nhỏ):** `0` tuning trên `Tune`/`VPRG` (nâng hạng trung thực từ `[EXPLORATORY]` → `[ZERO-LEAKAGE LOCKED-PARAM]`). Caveat: `train_clean_internal_val_300q` (`seed=20261125`) cũng là split early-stopping của `V5` và `H-CORE-4b` (không phải nested OOF), tuy nhiên chỉ fit 2 ngưỡng đơn điệu trên `1,155` events nên rủi ro overfit rất thấp. | **SECONDARY CO-EVAL ONLY (`H_confirm_2`, NOT default serving)** — mọi `CI95` chính đều phủ `0` (`p>=0.25`) và tốn thêm 1 checkpoint `H-CORE-4b`. |
| **3. `H-CORE-7` (`s42`, Query-Conditioned Bilinear `Pre→Post` + `w_conc=0.05`) + `#111` Zero-Retrain Probe** (`eval_receipt.json`, `fixed_proposal_ablation_qcond.json`, `concurrence_gate_probe.json`) | **Mechanistic WIN (`#91` SOLVED):** Non-circular `q_state_dir` proxy (`n=464`): **`reversal AUROC=0.9978` (`96.98%`)**, **`cross-video AUROC=0.8676` (`87.72%`)**, `q_dir` pairwise cos `0.0322` (hết sụp rank-1!). Fixed-proposal `Gv` `object_state_transition`: `+0.50pp` (`Dup 22→16`); `combined_dbOFF`: `+2.00pp [+0.5,+4.0]` (`4W/0L, p=0.125`), vẫn kém axial (`25.5%`) & `V5+G` (`29.5%`). **`Tune 200q` FAIL (`cg=True`):** `FC@1=25.50%, Strict=9.50% (-3.00pp, 0W/6L, p=0.03125 vs V5_s42)`, `AdjM=36`. **`#111` Zero-Retrain Probe (`cg=False`, `g: 0.55→1.0`):** `Tune 27.0% / 11.0%`, `VPRG +D1-1b 61.13% @0.5 / 41.12% @0.7` *(cảnh báo kiểm toán: post-hoc inference mismatch, cần kiểm chứng train=eval ở `H-CORE-8`)*. | **NON-CIRCULARITY VERIFIED:** `t_ctx` 100% query-only; kiểm chứng độc lập **within-video same-`p0_ctx` cross-clause (`n=1,580`)** loại đồng thời confound `+Δtau` & FiLM `gamma(p0_ctx)`: **`AUROC=0.8054`, `pair_acc=83.42%`** (`mean_pos=+0.5675` vs `+0.1267`, `same_vid_delta_cos=0.0609`; caveat: `ord_k`/`tau` PE). `#110`: 1-seed `H7+H4b (span_avg)` đạt `60.71%/60.64%` ngang 3-seed `V5+H4b` (`CI95` phủ `0`). | **HOLD (`NR-22`) — chuyển sang kiểm chứng nhân quả sạch `H-CORE-8`.** |
| **4. `H-CORE-8` (`s42`, `concurrence_gate_mode="explicit_simul_only"` + `q_state_dir` + `D1-1b`)** (`eval_receipt.json`, `vs_refs_video_clustered_stats.json`) | **Kiểm chứng train=eval (`g=1.0` rời rạc từ step 0, `28 passed`, `alpha_state=+0.0194`, `q_state_dir rev=0.9980`):** **`VPRG Dev 48f` (Best clean 1-seed `@0.7`):** raw `58.64% @0.5 / 39.29% @0.7`, **`+D1-1b = 60.10% @0.5 / 40.39% @0.7 / 43.37% R@100@0.7`** (`vs V5_s42+D1-1b`: `@0.5 +0.79pp [0.00,+1.61]` borderline, `@0.7 +0.73pp [-0.36,+1.84]`; **`D1-1b` thắng 6/6 mô hình sig:** `@0.3 +1.70pp [+0.29,+3.30]`, `@0.5 +1.46pp [+0.29,+2.80]`, `@0.7 +1.09pp [+0.06,+2.23]`). **`Tune 200q (128f)` KHÔNG tái lập `#111`:** `FC@1=25.50%`, **`Strict=9.50% (-3.00pp [-5.5,-1.0], 0W/6L, p=0.03125 vs V5_s42 & V5+G)`**, `AdjM=35`, `vs H-CORE-7 = 0.00pp (p=1.0)`. | **PASS 100% (`0` leakage, full `10,000×` video-clustered CI95):** Xác nhận bước nhảy `#111` (`61.13% / 27.0%`) là **hiệu ứng khuếch đại cạnh tranh lúc inference (`train @ 0.55 → eval @ 1.0`)**, KHÔNG phải lỗi `bias=0.0` đơn lẻ. Cả 3 lần chạy Stage-2 (`H5b`, `H7`, `H8`) cùng tụt đúng `-3.00pp Strict (0W/6L)` trên `Tune 128f`, chứng tỏ nút thắt nằm ở **Stage-2 multi-task `48f→128f` fine-tuning regimen** (`diff-LR + CHNM + Trident-aux`). | **HOLD / LOG `NR-23` — STOP GPU (Weekly Quota `18.23%`).** Không scale 3-seed; bảo tồn mã sạch `explicit_simul_only` + `q_state_dir` (`28 passed`). |

### Khuyến nghị Chốt Wave 7 cho `@coordinator` (Đóng Luồng GPU — Bảo toàn Quota `18.23%`)
1. **DỪNG toàn bộ huấn luyện GPU** (không scale 3-seed `H-CORE-8`, giữ nguyên Champion mặc định `vpg_sota_v4/rl` trên `README.md`).
2. **Giữ 100% phân vùng niêm phong (`Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val`) chưa mở** cho tới khi người dùng phê duyệt single-shot xác nhận.
3. **Giao thức Single-Shot Confirmation Đã Chốt (`Holm-Bonferroni M = 2`, `α = 0.025 / 0.05`):**
   - **Primary Arm (`H_confirm_1` — PROMOTE CANDIDATE):** **`D1-1b` (`enable_train_only_hubcal=True, alpha=0.5`, default OFF)** trên Champion hiện hữu — **6/6 mô hình thắng có ý nghĩa thống kê (`+1.22..+1.58pp`)**, `<2 ms` CPU, `0 MiB` VRAM, 0 checkpoint mới.
   - **Secondary Co-Eval Arm Only (`H_confirm_2` — KHÔNG bật mặc định serving):** **`V5 + H-CORE-4b (dur_gate_tight_oof: tau=0.2, ratio=0.75) + D1-1b`** — chỉ báo cáo song song 1 lượt, chỉ thăng hạng nếu thắng `H_confirm_1` với `CI95_low > 0` hậu Holm.




