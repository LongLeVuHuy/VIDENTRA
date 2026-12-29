# Track B — Suy luận Liên Sự kiện (Cross-Event Reasoning) & Tính Nhất quán Trạng thái Thực thể Động

- **Ngày thực hiện:** `2026-12-21`
- **Vai trò:** `@research-bd` (CPU / Research Role — không chạy GPU, không sửa `src/`)
- **Skill áp dụng:** `literature-review` + `paper-lookup` (truy vấn kiểm chứng trực tiếp qua `search_web`; không có Firecrawl MCP kết nối trong workspace)
- **Phạm vi:** Phân tích khoảng trống mã nguồn VIDENTRA, tổng hợp tài liệu đã kiểm chứng, thiết kế toán học/kiến trúc **Cross-Event Reasoning (`CER`)** và **Compositional Hard Negative Mining (`CHNM`)** chạy cục bộ trên `RTX 3060 Laptop 6GB + 32GB RAM`, và đề xuất bậc thang ablation sẵn sàng cho Neon review trước TDD.

> **Bất biến bắt buộc (VIDENTRA Invariants):**
> 1. `not_visible != non_existent` — không nhìn thấy thực thể/đối tượng trong span không chứng minh nó không tồn tại.
> 2. `unknown_identity != different_identity` — thiếu bằng chứng định danh không chứng minh hai người/vật là khác nhau.
> 3. `VLM_output != ground_truth` — mọi đặc trưng trích xuất từ VLM/detector là tín hiệu có độ bất định, không phải chân lý.
> 4. `uncalibrated_score != probability` — mọi cosine similarity, energy hoặc logit phải qua hiệu chuẩn trước khi diễn giải như xác suất.
> 5. **Zero Leakage:** Mọi hard negative tổng hợp/khai phá chỉ được phép dùng `train_clean` (`2.400` video) và `train_clean_ext` (`6.807` video); tuyệt đối không chạm `Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val`.

---

## 1. Phân tích Khoảng trống Mã nguồn Hiện tại của VIDENTRA

Qua kiểm tra trực tiếp mã nguồn tại `src/videntra/` và `scripts/train_vpg_transformer.py`:

| Mô-đun hiện tại | Cơ chế liên sự kiện đang có | Khoảng trống cốt lõi (Gaps) cho Track B |
| :--- | :--- | :--- |
| [`vpg_transformer.py`](../../src/videntra/localization/vpg_transformer.py) (`_AxialVPGBlock`, `#L147-L215`) | Self-attention theo trục `K` trên lưới scalar-fused `g ∈ R^{B×K×M×D_g}` + `rel_bias_emb` (khoảng cách chỉ số mệnh đề) + optional 6D `PR-DETR` bias (`loc_corr, ov_ratio, signed_gap, center_diff, log_dur_ratio, text_sim`, `#L218-L238`). | **1. Không có kiểm tra liên tục thực thể thị giác liên-span:** Sau khi dự đoán `ref_spans = (s_k, e_k)`, không có bước trích xuất vector thị giác bên trong `[s_i, e_i]` và `[s_j, e_j]` để so sánh sự liên tục của cùng tác nhân/vật thể.<br>**2. Không có State-Transition Delta cấp sự kiện:** `motion_token_proj` (`#L378-L394`, `#L556-L571`) chỉ tính sai phân cục bộ giữa các frame kề nhau `v_t - v_{t-1}`, `v_{t+2} - v_t` (chuyển động ngắn hạn), chưa tính biến đổi trạng thái *giữa hai sự kiện* `h(e_j) - h(e_i)`. |
| [`vpg_transformer.py`](../../src/videntra/localization/vpg_transformer.py) (`match_head`, `#L729-L750`) | Tổng hợp điểm khớp video bằng `0.65 * mean(clause_match_logits) + 0.35 * min(clause_match_logits)`. | Không có **pairwise consistency energy** hay **unknown/abstention gate**: khi 1 mệnh đề bị che khuất/mờ (`not_visible`), `min` kéo sụp toàn bộ điểm video thay vì gán thế năng trung tính (`0`). |
| [`selective_relocalization.py`](../../src/videntra/localization/selective_relocalization.py) (`decode_multicandidate_chain_dp`, `#L1010-L1129`) | Quy hoạch động **Markov bậc 1** chính xác `O(K·C²)` trên các cặp liền kề `(k-1, k)` với 4 nhãn `before`, `after`, `simultaneous`, `unknown`. | Không nhìn thấy ràng buộc **phi liền kề (non-adjacent)** như: *(i)* thực thể ở sự kiện `k=1` và `k=4` là cùng một người/vật; *(ii)* **repeated-action confusion** (hai sự kiện khác nhau nhưng cùng hành động bị sập về cùng 1 span); *(iii)* tính nhất quán trạng thái đầu–cuối toàn chuỗi. |
| [`scripts/train_vpg_transformer.py`](../../scripts/train_vpg_transformer.py) (`#L550-L586`) | **Negative sampling tối giản:** (1) 1 hard-negative video lấy `argmax` theo mean cosine `sig400` trong cùng mini-batch mỗi `neg_every` bước; (2) 1 clause-order negative bằng `torch.roll(..., shifts=1)` khi `k_ev >= 3`. | **Lỗi/Hạn chế nghiêm trọng:**<br>- **Không có hoán đổi tác nhân/đối tượng (actor-swap, object-swap)**, **không có partial-chain corruption** (thay 1 mệnh đề bằng hành động gần giống từ video khác), **không có repeated-action swap**.<br>- Dòng `#L582` khi `torch.roll` mệnh đề lại **giữ nguyên `rel_ids` gốc** không cập nhật theo hoán vị.<br>- Negative chỉ tác động lên `video_match_logit` (`BCE`), **không ép gradient phân biệt** lên các biểu diễn liên sự kiện hay span attention. |
| [`evidence_reliability.py`](../../src/videntra/ranking/evidence_reliability.py) & [`matcher.py`](../../src/videntra/relations/matcher.py) | `GraphMatcher` hỗ trợ logic 3 giá trị (`supported`, `partial`, `unknown`, `contradicted`) cho OCR/ASR/COCO predicates; `evidence_reliability.py` hiệu chuẩn OOD trực quan + exact literal. | **Tách rời hoàn toàn** khỏi không gian đặc trưng neural của `CrossModalVPGTransformer`: `VPG` không tiêu thụ tín hiệu `unknown` / `contradicted` từ `GraphMatcher`, và `GraphMatcher` không được cấp độ nhất quán liên-span từ `VPG`. |

---

## 2. Khảo sát Tài liệu Đã Kiểm chứng (Track B)

> **Lưu ý liêm chính khoa học:** Toàn bộ bài báo dưới đây đã được xác minh trực tiếp bằng `search_web` ngày `2026-12-21`. Mọi thông tin chưa truy xuất được ghi `Not Verified`. Không so sánh điểm tuyệt đối giữa các benchmark/split/backbone khác nhau.

| Nhóm | Công trình (Venue / Năm) | URL Paper / Official Repo | Cơ chế toán học / Ý tưởng cốt lõi | Khả năng chuyển giao cho VIDENTRA (RTX 3060 6GB / CPU) |
| :--- | :--- | :--- | :--- | :--- |
| **Object State Change** | **ChangeIt / Look for the Change** (Souček et al., *CVPR* 2022) | [arXiv:2203.11637](https://arxiv.org/abs/2203.11637) · [soCzech/LookForTheChange](https://github.com/soCzech/LookForTheChange) | Học đồng thời trạng thái đầu (`initial state`), hành động làm đổi trạng thái (`action`), và trạng thái cuối (`end state`) từ video web chưa cắt (~2.600 giờ, 34K+ thay đổi trạng thái) với ràng buộc thứ tự nhân quả `initial → action → end`. | **Cao (adapter nhẹ):** Truyền cảm hứng trực tiếp cho việc tách `h_pre(s_k)` / `h_mid(s_k, e_k)` / `h_post(e_k)` và kiểm tra tính tương thích `h_post(e_i) ≈ h_pre(e_j)` trên feature store có sẵn. |
| **Open-World State Change** | **VidOSC / HowToChange** (Xue, Ashutosh & Grauman, *CVPR* 2024) | [arXiv:2312.11782](https://arxiv.org/abs/2312.11782) · [facebookresearch/VidOSC](https://github.com/facebookresearch/VidOSC) | Định nghĩa mở (open-world) cho thay đổi trạng thái đối tượng (OSC), dùng VLM + giám sát văn bản để phân đoạn `initial state / transitioning state / end state` và học biểu diễn trạng thái dùng chung liên-vật thể. | **Cao (zero/few-shot state deltas):** Không cần nhãn đóng cố định; tính trực tiếp cosine giữa vector chênh lệch thị giác `Δh_ij` và vector chênh lệch văn bản `e(state_post) - e(state_pre)` từ `SigLIP2/PE-Core`. |
| **Object Permanence** | **TCOW** (Van Hoorick et al., *CVPR* 2023) | [tcow.cs.columbia.edu](https://tcow.cs.columbia.edu/) *(repo URL Not Verified here)* | Theo dõi đối tượng xuyên qua vật chứa và che khuất nặng (*Tracking Through Containers and Occluders in the Wild*). Chứng minh mô hình frame-level sụp đổ khi đối tượng tạm thời khuất tầm nhìn. | **Nguyên tắc thiết kế (`not_visible != non_existent`):** Không chạy dense tracking toàn kho (quá đắt); thay bằng trạng thái `unknown` và cầu nối thời gian có suy giảm theo độ mờ che khuất. |
| **Temporal VL Adaptation** | **TC-CLIP** (Kim et al., *ECCV* 2024) | [arXiv:2404.09490](https://arxiv.org/abs/2404.09490) · [naver-ai/tc-clip](https://github.com/naver-ai/tc-clip) | Temporal Contextualization theo từng tầng Transformer + Video-conditional Prompting giúp tăng cường biểu diễn CLIP động mà không huấn luyện lại từ đầu. | **Trung bình:** Ý tưởng *conditioning prompt/adapter* theo ngữ cảnh toàn video hữu ích cho adapter `CrossModalVPGTransformer` trên feature cache (`<300 MiB`). |
| **PEFT Video Adapter** | **ST-Adapter** (Pan et al., *NeurIPS* 2022) | [arXiv:2206.13559](https://arxiv.org/abs/2206.13559) · [linziyi96/st-adapter](https://github.com/linziyi96/st-adapter) | Gắn depthwise 3D conv bottleneck (~8% tham số) vào backbone ảnh đóng băng. | **Tham khảo:** VIDENTRA đã dùng pre-extracted features, chỉ kế thừa triết lý bottleneck gọn cho adapter liên-span. |
| **Event-Aware Retrieval** | **EA-VTR** (Ma et al., *ECCV* 2024) | [arXiv:2407.07478](https://arxiv.org/abs/2407.07478) *(repo: Not Verified)* | Kết hợp **Event Content Augmentation (ECA)** & **Event Temporal Augmentation (ETA)** với kiến trúc mã hóa song song frame-level và video-level. | **Cao:** Quy tắc ETA (tăng cường trật tự & ghép sự kiện) chuyển hóa trực tiếp sang `CHNM` trên `train_clean + train_clean_ext`. |
| **Temporal Order Hard Negs** | **TACT / Test of Time** (Bagad et al., *CVPR* 2023) | [arXiv:2301.02074](https://arxiv.org/abs/2301.02074) *(repo: Not Verified)* | Phát hiện VidLM mất nhận thức `before/after`; khắc phục bằng **time-order reversal negatives** nội mẫu và liên mẫu trong contrastive loss. | **Rất cao:** Chi phí tính toán gần bằng 0, thay thế phép `torch.roll` lỗi hiện tại trong `train_vpg_transformer.py` bằng reversal + pairwise swap có cập nhật `rel_ids`. |
| **Entity Binding Hard Negs** | **VELOCITI** (CVPR, arXiv Oct 2024) | [arXiv:2410.10889](https://arxiv.org/abs/2410.10889) *(repo: Not Verified)* | Kiểm tra gắn kết **agent–action–scene xuyên thời gian** bằng giao thức **StrictVLE** và **hard negatives dùng chính thực thể/distractor xuất hiện ở đoạn khác trong cùng video**. | **Rất cao:** Giải quyết trực tiếp *actor-swap* / *object-swap* / *cross-event drift* — tạo negative nội video trên `train_clean` để triệt tiêu lối tắt *bag-of-entities*. |
| **Action Dynamics Negs** | **Paxion / ActionBench** (Wang et al., *NeurIPS* 2023 Spotlight) | [arXiv:2305.10683](https://arxiv.org/abs/2305.10683) *(repo: Not Verified)* | Chỉ ra VidLM dùng nhận dạng vật thể làm lối tắt cho hành động; dùng *Action Antonym* và *Video Reversal* kết hợp Discriminative Video Dynamics Modeling (DVDM). | **Cao:** Bổ sung reversed-video feature sequence (`flip(dim=1)`) làm counterfactual negative cho `CrossModalVPGTransformer` (chi phí VRAM gần bằng 0!). |
| **Compositional Benchmarks** | **VideoComp** (*CVPR* 2025) · **VITATECS** (*ECCV* 2024) · **Vinoground** (2024) · **TemporalBench** (2024) | [VideoComp](https://arxiv.org/abs/2504.03970) ([repo](https://github.com/google-deepmind/video_comp)) · [VITATECS](https://arxiv.org/abs/2311.17404) · [Vinoground](https://arxiv.org/abs/2410.02763) · [TemporalBench](https://arxiv.org/abs/2410.10818) | Các chuẩn kiểm tra counterfactual cho `Order`, `Replace`, `Mismatch`, thời lượng, tần suất, và biến đổi trạng thái. | **Cao (Evaluation / Training Design):** Không trộn dữ liệu benchmark; chỉ học taxonomy perturbation (`Order/Replace/Partial/Frequency`) để thiết kế CHNM sạch trên `train_clean`. |
| **Neuro-Symbolic Temporal Logic** | **Towards Neuro-Symbolic Video Understanding** (Choi et al., *ECCV* 2024) | [arXiv:2403.11021](https://arxiv.org/abs/2403.11021) · [UTAustin-SwarmLab/NSVS-TL](https://github.com/UTAustin-SwarmLab/Neuro-Symbolic-Video-Search-Temporal-Logic) | Tách biệt tầng nhận thức (VLM frame-level) và tầng suy luận (Automaton + Metric Temporal Logic — MTL) để truy hồi chuỗi sự kiện phức tạp. | **Trung bình–Cao:** Tương thích triết lý `GraphMatcher` của VIDENTRA; có thể thêm soft-MTL penalty mà không cần VLM nặng. |
| **Neuro-Symbolic Grounding** | **NAVER** (Cai et al., arXiv Feb 2025) | [arXiv:2502.00372](https://arxiv.org/abs/2502.00372) *(repo: Not Verified)* | Automaton hợp thành (compositional neuro-symbolic automaton) dùng xác suất logic để giảm lan truyền lỗi. | **Tham khảo:** Củng cố thiết kế *neutral abstention (`potential = 0`)* khi toán tử trung gian bất định. |
| **Hierarchical Factorized/Agentic Grounding** | **D²VLM** (Dec 2025) · **CoMET-Agent** (arXiv:2606.15320) | [CoMET-Agent](https://arxiv.org/abs/2606.15320) *(chú ý: chỉ trích dẫn tổng quan; chưa dùng số liệu trực tiếp)* | Chuyển multi-event grounding thành bài toán phân rã cấu trúc + tìm kiếm có bộ nhớ toàn cục. | **Tham khảo:** Củng cố nhu cầu *non-adjacent consistency* vượt ngoài Markov bậc 1 hiện tại. |

> **Giới hạn tài liệu:** Đa số công trình State Change (`ChangeIt`, `VidOSC`) và Compositional (`VELOCITI`, `Vinoground`) **không đánh giá trực tiếp `Full-Chain Hit@1` trên ActivityNet Captions E2E**. Do đó, mọi mức tăng dự kiến cho VIDENTRA phải được xác lập bằng ablation nội bộ ghép cặp trên `Tune 200q` (và sau đó khóa 1 lần trên `Valid-Confirm`).

---

## 3. Thiết kế Kiến trúc Đề xuất: Candidate-Local Cross-Event Reasoning (`CER`)

Mục tiêu: **KHÔNG chạy dense object tracking toàn kho video**, chỉ tính các tiềm năng liên sự kiện (*consistency potentials*) trên **Top-$N_{\text{cand}}$ ($N_{\text{cand}} \le 20$) video ứng viên** và trên **tập span đề xuất ($K \le 12$, $C \le 12$ ứng viên/sự kiện)** ngay trên feature store có sẵn (`SigLIP2` / `PE-Core-L` / `PE-Core-bigG` + optional `YOLO/OCR/ASR` đã cache).

### 3.1. Trích xuất Biểu diễn Sự kiện Phân Pha (`Pre / In / Post` Span Representation)

Với mỗi sự kiện $k \in \{1..K\}$ và khoảng dự đoán ứng viên $b_k = [s_k, e_k] \subseteq [0, 1]$ trên lưới PTS $\tau_1 < \dots < \tau_M$:

- Tạo 3 mặt nạ mềm khả vi (cho training neural) hoặc cắt trực tiếp theo cạnh Voronoi (cho CPU reranking):
  - $w_k^{\text{in}}(m) = \text{norm}\big(\sigma(\kappa(\tau_m - s_k))\,\sigma(\kappa(e_k - \tau_m))\big)$ (bên trong sự kiện)
  - $w_k^{\text{pre}}(m)$: cửa sổ ngữ cảnh liền trước $[s_k - \delta_{\text{ctx}}, s_k]$ với $\delta_{\text{ctx}} = \text{clip}(0.25(e_k - s_k), 0.02, 0.12)$
  - $w_k^{\text{post}}(m)$: cửa sổ ngữ cảnh liền sau $[e_k, e_k + \delta_{\text{ctx}}]$
- Thu được 3 vector thị giác L2-normalized cho từng backbone $b$:
  $$v_k^{\text{in}} = \sum_m w_k^{\text{in}}(m)\, v_m, \quad v_k^{\text{pre}} = \sum_m w_k^{\text{pre}}(m)\, v_m, \quad v_k^{\text{post}} = \sum_m w_k^{\text{post}}(m)\, v_m$$
- **State-Transition Delta Embedding (theo tinh thần `ChangeIt` / `VidOSC` — ĐÃ KHỬ DOUBLE-COUNTING):**
  - *Cảnh báo đại số (từ kiểm toán độc lập `@scientist-reviewer` `#12`):* Tích vô hướng thô $\langle v_j^{\text{in}} - v_i^{\text{in}}, t_j - t_i \rangle = (\langle v_i, t_i \rangle + \langle v_j, t_j \rangle) - (\langle v_i, t_j \rangle + \langle v_j, t_i \rangle)$ **đếm trùng 100%** điểm tương đồng đơn biến (*unary*).
  - **Công thức sửa sạch:** Tách riêng 2 tín hiệu trực giao không đếm trùng:
    1. **Intra-Event `Pre → Post` State Change Delta:** $\Delta v_k = \text{norm}(v_k^{\text{post}} - v_k^{\text{pre}})$ đo biến đổi trạng thái *ngay trong lòng sự kiện $k$* (độc lập với điểm trung bình $v_k^{\text{in}}$).
    2. **Pure Anti-Diagonal Cross-Discrimination Potential** (chỉ bật khi $\cos(t_i, t_j) \le 0.75$ và không phải `repeat_of` để tránh phạt oan hành động lặp!):
       $$\psi_{\text{trans}}^{\text{clean}}(i, j) = -\frac{1}{2}\Big(\langle v_i^{\text{in}}, t_j \rangle + \langle v_j^{\text{in}}, t_i \rangle\Big) \cdot \mathbb{I}\big[\cos(t_i, t_j) \le 0.75 \;\wedge\; \neg\text{repeat\_of}(i, j)\big]$$
       Khi span $i$ và $j$ bị gán đảo chiều (hoặc cùng trôi vào 1 hành động), 2 số hạng chéo tăng vọt kéo $\psi_{\text{trans}}^{\text{clean}}$ xuống âm mạnh mà không cộng trùng unary $\langle v_i, t_i \rangle + \langle v_j, t_j \rangle$!

### 3.2. Query-Conditioned Entity Continuity Potential (Không cần Dense Tracking)

Để giải quyết bài toán *"cùng một người đàn ông/con chó/chiếc xe ở sự kiện $i$ và sự kiện $j$"* mà không chạy tracker nặng:

1. **Xác định cặp sự kiện chia sẻ vai thực thể (`shared_role_weight` $a_{ij} \in [0, 1]$):**
   - Tín hiệu CPU nhẹ (không dùng GT): từ output của Track A (`Gq` coreference/entity nodes nếu có) **HOẶC** fallback nhẹ dựa trên trùng lặp thực thể/đại từ (*he/she/they/it/anh ấy/cô ấy/nó*, danh từ chung lặp lại) + tương đồng danh từ trích xuất từ clause $c_i, c_j$.
   - Khi không xác định được có chia sẻ thực thể hay không (`coref_conf == unknown`), đặt $a_{ij} = 0$ (**neutral abstention**, không đoán mò!).
2. **Độ liên tục thị giác có điều kiện truy vấn ($\psi_{\text{ent}}$):**
   - Dùng **background-centered residual visual vector** $\tilde{v}_k = \text{norm}(v_k^{\text{in}} - \bar{v}_{\text{bg}})$ (trừ vector trung bình toàn video để khử thiên lệch *"hai đoạn cùng cảnh quay thì tự nhiên cosine cao"*!).
   - Nếu có đặc trưng **spatial 3×3 patches** đã lưu (`spatial_patches`), lấy patch đạt MaxSim với token vai thực thể $q_{i,\text{ent}}$ và $q_{j,\text{ent}}$ để tính độ giống cấp vùng:
     $$\text{sim}_{\text{ent}}(i, j) = \langle \tilde{v}_i^{\text{ent}},\, \tilde{v}_j^{\text{ent}} \rangle$$
   - Hoặc ở chế độ 1-BB/3-BB thuần frame vector (nhanh, `<1 ms`):
     $$\text{sim}_{\text{ent}}(i, j) = \langle \tilde{v}_i^{\text{in}},\, \tilde{v}_j^{\text{in}} \rangle$$
3. **Tín hiệu Độ Tin Cậy Bằng Chứng & Neutral Abstention (`unknown` State = Potential `0`):**
   - Định nghĩa **cổng quan sát được (observability / reliability gate)** $r_k \in [0, 1]$:
     $$r_k = \sigma\!\big(\alpha_1 \cdot \text{cal\_conf}_k + \alpha_2 \cdot z^{\text{vis}}_k + \alpha_3 \cdot (1 - \hat{u}_k) - \beta\big)$$
     trong đó $\text{cal\_conf}_k$ và $\hat{u}_k$ lấy từ `EventUncertaintyEstimator` / `evidence_reliability.py` đã hiệu chuẩn OOF.
   - **Bất biến `not_visible != non_existent` & `unknown_identity != different_identity`:**
     $$\psi_{\text{ent}}(i, j) = a_{ij} \cdot \underbrace{r_i \cdot r_j}_{\text{=0 khi thiếu bằng chứng!}} \cdot \big(\text{sim}_{\text{ent}}(i, j) - \tau_{\text{ent}}\big)$$
     - Khi $r_i \approx 0$ hoặc $r_j \approx 0$ (một trong hai sự kiện mờ/bị che khuất/low-conf) → $\psi_{\text{ent}}(i, j) \to \mathbf{0}$ (**potential trung tính**, tuyệt đối KHÔNG phạt sai!).
     - Khi có bằng chứng `contradicted` tường minh từ `GraphMatcher` (ví dụ `speaker_mismatch` / literal sai rõ ràng) → áp dụng riêng `contradiction_penalty` có kiểm soát, tách biệt với `unknown`.

### 3.3. Cross-Event Factorized Energy & Message Passing Over Candidate Spans

Với một cấu hình gán span $B = (b_1, \dots, b_K)$ (mỗi $b_k \in \mathcal{C}_k$, trong đó $|\mathcal{C}_k| \le C$ ứng viên từ VPG + Sinkhorn OT):

$$E(B \mid q, V) = \underbrace{\sum_{k=1}^K \phi_{\text{unary}}(k, b_k)}_{\text{VPG + OT + local visual}} + \underbrace{\sum_{(i,j)\in \mathcal{E}_{\text{adj}}} \lambda_{\text{ord}}\,\phi_{\text{temp}}(i, j, b_i, b_j; r_{ij})}_{\text{Allen relation (before/after/sim/unk)}} + \underbrace{\sum_{i < j} \lambda_{\text{ent}}\,\psi_{\text{ent}}(i, j, b_i, b_j)}_{\text{non-adjacent entity continuity}} + \underbrace{\sum_{i < j} \lambda_{\text{tr}}\,\psi_{\text{trans}}(i, j, b_i, b_j)}_{\text{state-transition delta}} + \underbrace{\sum_{i < j} \lambda_{\text{rep}}\,\psi_{\text{rep}}(i, j, b_i, b_j)}_{\text{repeated-action non-collapse}}$$

Trong đó tiềm năng **chống sập hành động lặp (`repeated-action non-collapse`)**:
- Khi hai mệnh đề $i < j$ có độ tương đồng văn bản rất cao ($\cos(t_i, t_j) > \tau_{\text{txt}}$, ví dụ *"nó lại nhảy lên"*) nhưng quan hệ không phải `simultaneous` và không phải `unknown`:
  $$\psi_{\text{rep}}(i, j, b_i, b_j) = -\mathbb{I}\big[\text{tIoU}(b_i, b_j) > 0.5\big] \cdot \big(\text{tIoU}(b_i, b_j) - 0.5\big)$$
  Ngăn hiện tượng hai sự kiện lặp lại bị gán đè lên cùng 1 khoảnh khắc trong video!

**Cơ chế suy luận (Exact vs Message Passing) — Gọn nhẹ trên CPU:**
- **Trường hợp $K \le 5, C \le 6$:** Beam Search giữ top-$W$ (`W = 32`) tiền tố theo chuỗi Markov + chấm lại **non-adjacent potentials** $(\psi_{\text{ent}}, \psi_{\text{trans}}, \psi_{\text{rep}})$ trực tiếp (hoặc giải chính xác khi $K \le 4$).
- **Tổng quát ($K \le 12, C \le 12$):** **2–3 vòng Loopy Max-Product / Damped Mean-Field Message Passing** trên đồ thị nhân $(K \text{ nút}, \binom{K}{2} \text{ cạnh})$ khởi tạo từ kết quả `decode_multicandidate_chain_dp` (độ phức tạp $O(T_{\text{iter}} \cdot K^2 \cdot C^2)$ — với $K=6, C=10, T=3$: chỉ $\sim 10.800$ phép cộng ma trận nhỏ, **< 1–3 ms trên CPU**!).
- **Tích hợp Neural (tùy chọn bên trong `CrossModalVPGTransformer`):** Gắn thêm 1 lớp `CrossEventConsistencyHead` nhẹ (sau `layer_spans[-1]`) nhận ma trận cặp `(B, K, K, d_pair)` gồm `[cos(v_i^in, v_j^in), cos(Δv_{i->j}, Δt_{i->j}), text_sim_ij, tIoU_ij, signed_gap_ij, r_i * r_j]` → xuất residual logit cho `video_match_logit` và auxiliary boundary adjustment `δ_s, δ_e` (zero-initialized như `offset_head` để đảm bảo an toàn khởi tạo!).

### 3.4. Thiết kế Khai phá Hard Negative Tổ hợp (`CHNM`) — 100% trên `train_clean` + `train_clean_ext`

Khắc phục triệt để lỗ hổng `torch.roll` trong `scripts/train_vpg_transformer.py#L573-L585`. Tạo **4 nhóm Counterfactual Hard Negatives** (zero leakage, 0 gọi VLM/API tốn kém):

| Loại Hard Negative | Cách sinh trên `train_clean` / `train_clean_ext` | Ràng buộc an toàn & Căn chỉnh Nhãn | Mục tiêu sửa lỗi |
| :--- | :--- | :--- | :--- |
| **1. True Order-Swap + Relation Update** *(TACT-style)* | Với cặp mệnh đề $(i, j)$ có GT **không chồng lấn** (`ge_i <= gs_j`) và $r_{i,j} \in \{\text{before}, \text{after}\}$: hoán vị $(i \leftrightarrow j)$ trong `clause_embs` và **cập nhật lại `rel_ids` & `word_shares` tương ứng**. Tránh hoán đổi 2 mệnh đề đồng nghĩa (`cos(t_i, t_j) > 0.85`). | Không tạo negative giả trên cặp `simultaneous` hoặc trùng nghĩa. | Sửa lỗi đảo thứ tự (`Order` trên VideoComp & `Strict FC@1`). |
| **2. Video Reversal Negative** *(Paxion/DVDM-style)* | Đảo ngược trục thời gian `frame_embs.flip(dims=[1])` và ánh xạ lại `pts_sec' = dur - pts_sec.flip(dims=[1])` cho cùng câu truy vấn có ít nhất 1 cặp `before/after` rời nhau rõ ràng (`gap >= 0.05·dur`). | Không dùng cho video tĩnh hoặc 1 sự kiện đối xứng thời gian. | Buộc mạng học hướng trạng thái `Δv_{i→j}` thay vì bag-of-frames. |
| **3. Cross-Video Entity/Action Swap (Partial-Chain)** *(VELOCITI / EA-VTR-style)* | Lấy Top-1 hard-negative video cùng cụm chủ đề (có cosine trung bình cao nhất trong batch hoặc kNN offline trên `train_clean`!), chọn 1 mệnh đề $k$ trong chuỗi gốc và thay bằng mệnh đề có độ giống từ/embedding trung bình–cao (`0.45 <= cos <= 0.78`) từ video hard-negative đó. | Giữ `K-1` mệnh đề đúng, chỉ sai đúng 1 mệnh đề (`partial-chain mismatch`)! Buộc `video_match_logit` không được ăn may nhờ trung bình `K-1` câu đúng. | Trực tiếp đánh vào nút thắt **`min_k tIoU_k` & reranking Top-K** (`VideoComp Replace/Mismatch`). |
| **4. Repeated-Action / Actor-Swap Augmentation (Role-Perturbed Text)** *(tùy chọn Offline CPU trên `train_clean`)* | Với tập câu có cấu trúc SVO rõ trong `train_clean` (dùng spaCy/dependency CPU, không chạm Val/Test): *(a)* đổi chủ–tân ngữ (*"man chases dog"* → *"dog chases man"*), hoặc *(b)* nhân đôi 1 mệnh đề liên tiếp (`[e1, e2, e3]` → `[e1, e2, e2, e3]`) làm **negative cho video chỉ diễn ra hành động 1 lần** (lọc bằng self-similarity giữa các span GT `< 0.75`). | Lưu offline dưới dạng manifest phiên bản hóa trên `train_clean` + kiểm tra tự động loại câu vô nghĩa. | Giảm nhầm lẫn vai thực thể & repeated-action collapse. |

**Hàm mất mát tương phản tổ hợp (`Compositional Margin / InfoNCE`):**
$$\mathcal{L}_{\text{comp}} = \text{BCE}\big(s(q, V^+), 1\big) + \sum_{n \in \mathcal{N}_{\text{hard}}} w_n \cdot \text{Softplus}\!\Big(\gamma_{\text{comp}}\big(m_n - \big(s(q, V^+) - s(q^-, V^+)\big)\big)\Big)$$
với $s(\cdot)$ là `video_match_logit` (hoặc tổng `unary + CER energy`), $m_n \in [0.25, 0.5]$ (mềm hơn cho partial-chain so với full video negative).

---

## 4. Rủi ro, Phản ví dụ (Counterexamples) & Ràng buộc Không Đếm Trùng (Double-Counting)

1. **Phản ví dụ 1 — Đổi góc máy / Ánh sáng (False Continuity Break):** Cùng một người mặc đồ giống nhau nhưng đổi góc quay từ toàn cảnh sang cận cảnh khiến $\cos(\tilde{v}_i, \tilde{v}_j)$ thấp → nếu không có `background-centered` + `unknown gate` $r_i r_j$, $\psi_{\text{ent}}$ sẽ phạt nhầm video đúng! **Biện pháp:** chỉ kích hoạt phạt khi độ tin cậy đủ cao và giới hạn biên độ $|\lambda_{\text{ent}} \psi_{\text{ent}}| \le \tau_{\max}$.
2. **Phản ví dụ 2 — Đổi người giữa chuỗi (Narratives with Multiple Actors):** Nếu một paragraph mô tả *"Anh A mở cửa, rồi cô B bước vào"*, việc ép `v_1 ≈ v_2` là **sai hoàn toàn**! **Biện pháp:** chỉ đặt $a_{ij} > 0$ khi có bằng chứng chia sẻ thực thể (`coref` / cùng noun phrase); mặc định $a_{ij} = 0$.
3. **Phản ví dụ 3 — Double Counting giữa `clause_attn`, `PR-DETR`, `CER`, `ψ_trans` và `Order Margin`:** Mạng `CrossModalVPGTransformer` đã có `PR-DETR` bias (`text_sim`, `ov_ratio`, `signed_gap`) ở các tầng decoder, và tích thô $\langle v_j - v_i, t_j - t_i \rangle$ sẽ đếm trùng 100% unary. Do đó phải dùng **`ψ_trans^clean` (anti-diagonal) + `Pre→Post` trực giao**, chỉ áp đặt 1 lớp nhất quán tại mỗi mức và tách ablation từng biến độc lập để chứng minh lợi ích ròng (tránh cộng dồn cả `strict_overlap_penalty` cứng vốn đã là *negative finding* ở Wave 2A: tụt `FC@1` từ `29.5% → 23.5%`!).
4. **Rủi ro Parsing / Coreference tiếng Việt–Anh:** Nếu Track A parse sai `coref`, `a_{ij}` sai sẽ lan truyền lỗi vào `ψ_ent`. **Biện pháp:** khi `coref_conf < θ_coref`, gán `a_{ij} = 0` (graceful degradation về hệ thống hiện tại).

---

## 5. Dự toán Tài nguyên (`RTX 3060 Laptop 6GB` + `32GB RAM`) & Bậc thang Ablation Track B

### 5.1. Chi phí Tính toán Ước lượng (Cần đo thực tế khi triển khai)
- **CPU Post-Hoc `CER` Reranker / Message Passing (Zero GPU):** Với `20` video ứng viên, `K <= 12`, `C <= 12`, `d = 1152/1024`: ma trận tương đồng cặp & 3 vòng message passing ước lượng **`~2–8 ms/query` trên CPU**, `< 20 MB RAM` thêm (tái sử dụng embedding `48f/128f` đã nằm sẵn trên RAM).
- **Neural `CrossEventConsistencyHead` + `CHNM` Training trên `train_clean + train_clean_ext` (`9.207` video):**
  - Baseline `VPG v5` training dùng `~1.12 GiB` VRAM (`bfloat16`).
  - Thêm `Pre/In/Post` pooling + `(B, K, K, d_pair)` head (`~0.15M` params) + 1 counterfactual forward (`flip` hoặc `swap` xen kẽ mỗi step): **dự kiến peak VRAM `~1.4–1.8 GiB`** (an toàn sâu dưới 6 GiB).

### 5.2. Bậc thang Ablation Bắt buộc (Paired Bootstrap `10.000×` theo `source_group_id` trên `Tune 200q`)

| Bậc | Tên cấu hình | Thành phần bật thêm (chỉ đổi đúng 1 biến) | Chỉ số kỳ vọng & Điều kiện Bác bỏ (Falsification) |
| :-: | :--- | :--- | :--- |
| **B0** | `Independent / Current Baseline` | `VPG v5 + Sinkhorn OT` (hoặc baseline hiện hành `FC@1 = 29.50%`, `Strict = 12.50%`, `PE@0.5 = 58.11%`) | Mốc đối chứng cố định, giữ nguyên Top-20 shortlist ở Giao thức A trước khi mở E2E (Giao thức B). |
| **B1** | `+ Entity Consistency (ψ_ent)` | Chỉ thêm $\psi_{\text{ent}}(i, j)$ có `unknown gate` $r_i r_j$ và `background-centered` (chỉ bật khi `a_{ij} > 0`) | Đo `Δ FC@1`, `Δ Strict FC@1`, `Δ VH@1` (reranking). Bác bỏ nếu `CI95` chứa `0` hoặc `K>=4` tụt. |
| **B2** | `+ Temporal & Non-Collapse (ψ_temp + ψ_rep)` | Thêm non-adjacent temporal consistency & repeated-action non-collapse $\psi_{\text{rep}}$ (giải bằng Message Passing 3 vòng) | Đo riêng số ca `repeated_action_collapse` được cứu & `Strict FC@1`. Bác bỏ nếu `FC@1` tụt `> 0.5 pp` do ép rời nhau quá mức. |
| **B3** | `+ Cross-Event Attention & Consistency Head` | Thêm `CrossEventConsistencyHead` nhẹ vào `CrossModalVPGTransformer` (huấn luyện không dùng CHNM trước) | Tách riêng đóng góp *kiến trúc* vs *negative sampling*. Bác bỏ nếu không vượt `B0` trên `PE@0.5` hoặc `val_chain`. |
| **B4** | `+ State-Transition Delta (ψ_trans)` | Bật thêm $\Delta v_{i \to j} = \text{norm}(v_j^{\text{in}} - v_i^{\text{in}})$ và $\Delta t_{i \to j}$ | Đo riêng nhóm `before/after` & `VideoComp Order` (tập train/dev nội bộ). Bác bỏ nếu `Order` không tăng `>= +1.0 pp`. |
| **B5** | `+ CHNM Hard Negatives (TACT + Paxion + VELOCITI)` | Bật true swap (cập nhật `rel_ids`) + video reversal + partial-chain mismatch | Kiểm tra fix bug `rel_ids` dòng `#L582` trước; so sánh trực tiếp vs `torch.roll`. Bác bỏ nếu `VH@1` & `Order` không cải thiện (`CI95_low > 0`). |
| **B6** | `Combined (Best Verified Components)` | Chỉ giữ những thành phần **thắng độc lập ở B1–B5** (không ghép cưỡng bức thành phần âm!) | Phải đạt `CI95_low > 0` so với `B0` trên `FC@1` hoặc `Strict FC@1` mà không vi phạm guardrail `VH@1`/`K>=4`. |
