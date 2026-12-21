# Track D (Ưu tiên cao) — Nghiên cứu Mở & Khám phá Thuật toán Phi-Đồ-thị (Non-Graph Alternatives)

- **Ngày thực hiện:** `2026-12-21`
- **Vai trò:** `@research-bd` (CPU / Research Role — không chạy GPU, không sửa `src/`)
- **Skill áp dụng:** `literature-review` + `paper-lookup` (xác minh trực tiếp qua `search_web`; không có Firecrawl MCP kết nối trong workspace)
- **Mục tiêu:** **Phản biện trực diện** giả định rằng đồ thị (`Gq <-> Gv`) luôn tốt hơn! Khảo sát các hướng **Non-Graph & Hybrid SOTA** chạy được trên `RTX 3060 Laptop 6GB + 32GB RAM`, so sánh trung thực đánh đổi *Graph vs Non-Graph*, và đề xuất **ít nhất 2 ứng viên cạnh tranh phi-đồ-thị** sẵn sàng đua trực tiếp (head-to-head) với Track A/B/C!

> **Nguyên tắc liêm chính:** Mọi bài báo, arXiv ID và repo GitHub đều được xác minh trực tiếp ngày `2026-12-21`. Không trộn lẫn điểm số từ các split/gallery/backbone khác nhau. Tuân thủ nghiêm ngặt Zero Leakage (`train_clean` + `train_clean_ext` để huấn luyện; `Tune` để sweep; `Valid-Confirm`/`Test`/`fresh_test`/`val_2`/`tvr_val` niêm phong).

---

## 1. Vì sao phải Thách thức Cách tiếp cận Đồ thị (Graph Skepticism)?

Trong thực tế hệ thống VIDENTRA (tham khảo `docs/research/experimental_findings.md` và `benchmark/multilingual_robustness.md`), cách tiếp cận **Graph-based (`Gq <-> Gv`)** đối diện 4 rủi ro lớn:

1. **Độ nhạy với lỗi Parser & Translator (Error Propagation):** Khi dịch VI→EN hoặc phân tách mệnh đề sai `1` cạnh `before/after/simultaneous` hoặc gán sai vai `agent/patient`, ràng buộc cứng trên đồ thị có thể **trực tiếp loại bỏ video/span đúng**! (Bằng chứng lịch sử trong VIDENTRA: `strict_overlap_penalty` cứng ở Wave 2A làm `FC@1` tụt từ `29.50% → 23.50%`!).
2. **Nén thông tin sớm (Lossy Symbolic Bottleneck):** Ép câu mô tả tự nhiên giàu sắc thái (trạng thái, ánh sáng, động tác tinh tế, góc máy) thành bộ ba `(subject, verb, object)` hay nhãn cạnh rời rạc làm mất hàng trăm chiều ngữ nghĩa liên tục vốn đang rất mạnh trong `SigLIP2` / `PE-Core`.
3. **Bùng nổ không gian tìm kiếm & Over-engineering:** Subgraph matching tổng quát là NP-hard; nếu cắt tỉa bằng heuristic/beam quá chặt thì mất nghiệm tối ưu toàn cục, còn để rộng thì tăng độ trễ vượt ngân sách `< 1s` của serving cục bộ.
4. **Hiệu quả trên dữ liệu thực tế `train_clean + train_clean_ext` (`9.207` video):** Một mô hình **dense multi-vector / differentiable alignment** ít phụ thuộc luật tay, học trực tiếp phân phối liên tục từ `9.207` video (và tận dụng trực tiếp pretrained VLMs!) thường có độ bền cao hơn với truy vấn mở (open-vocabulary), câu ẩn dụ, và dịch máy không chuẩn ngữ pháp.

---

## 2. Phân tích Khoảng trống Non-Graph Hiện có trong VIDENTRA

| Cơ chế Non-Graph đã có | Vị trí mã nguồn | Giới hạn hiện tại (Chưa khai thác hết!) |
| :--- | :--- | :--- |
| **Late Interaction MaxSim** (`compute_late_interaction_maxsim`) | [`augmented_vector.py#L714-L744`](../../src/videntra/indexing/augmented_vector.py#L714-L744) | Mới chỉ dùng cho *spatial 3×3 patches* trong 1 cửa sổ ứng viên, **chưa** triển khai **ColBERT-style Clause/Token × Dense-Frame MaxSim** (hoặc *Video-ColBERT MeanMaxSim*) xuyên toàn bộ `M=48/128` frame cho Stage-1 retrieval / reranking! |
| **Unbalanced Sinkhorn OT** (`temporal_sinkhorn_alignment_score` & `compute_event_frame_ot_alignment`) | [`alignment.py#L400-L483`](../../src/videntra/retrieval/alignment.py#L400-L483), [`selective_relocalization.py#L435-L505`](../../src/videntra/localization/selective_relocalization.py#L435-L505) | Chỉ là thuật toán **post-hoc NumPy không khả vi** với tiên nghiệm vị trí tuyến tính cứng `-0.15 * |tau - pos_c|`. **Chưa có:** *(i)* differentiable OT / **Drop-DTW** loss trong quá trình train `VPG`; *(ii)* biến thể **không đơn điệu (non-monotonic)** cho truy vấn kể chuyện đảo thứ tự (*"after"*) hoặc lặp lại. |
| **CrossModalVPGTransformer** (Axial `K×M` DETR) | [`vpg_transformer.py`](../../src/videntra/localization/vpg_transformer.py) | Vẫn phụ thuộc **một phần vào parsing** (`K` clauses + `rel_ids`); dùng **1 layer/scale duy nhất** (`ms_temporal` conv `k=3,5,9`) thay vì kim tự tháp đa tỷ lệ thực thụ (**Multi-Scale Temporal Pyramid** như `ActionFormer`/`TriDet`/`FlashVTG`/`UniVTG`), khiến nhóm **sự kiện ngắn `<10s` bị phình biên `+5–6s`** (`VPRG Dev`: `Cond0.5 = 36.6%` dù oracle `48f = 88.6%`!). |
| **Evidence Reliability & Abstention** | [`evidence_reliability.py`](../../src/videntra/ranking/evidence_reliability.py) | Hiệu chuẩn Platt trên OOD features cấp video (`raw_top1, raw_z, margin, energy`), nhưng **chưa áp dụng Conformal Prediction / distribution-free uncertainty sets** để xác định *số lượng video/span ứng viên động* cho từng câu hỏi khó! |

---

## 3. Khảo sát Tài liệu SOTA Phi-Đồ-thị (Verified Literature — 7 Mũi Nhọn)

> Toàn bộ URL / arXiv ID dưới đây đã kiểm chứng trực tiếp ngày `2026-12-21` (kèm các mốc đã kiểm chứng ở [`vpg_sota_full_chain_methods.md`](vpg_sota_full_chain_methods.md)).

### 3.1. Late Interaction & Multi-Vector Video Retrieval
| Công trình (Venue / Năm) | URL Paper / Official Repo | Đóng góp chính (Không dùng Đồ thị) | Tính khả thi RTX 3060 6GB / CPU |
| :--- | :--- | :--- | :--- |
| **Video-ColBERT** (Reddy et al., arXiv Mar 2025) | [arXiv:2503.19009](https://arxiv.org/abs/2503.19009) · [yogesh-iitj/Video-ColBERT](https://github.com/yogesh-iitj/Video-ColBERT) | Mở rộng ColBERT sang video: tách mã hóa độc lập rồi tính **MeanMaxSim** tinh tế giữa *query tokens/clauses* × *spatial-temporal frame vectors* kèm query/visual expansion và dual sigmoid loss. | **Rất cao (CPU/FAISS/NumPy)!** Vector frame đã cache sẵn (`48f/128f`), chỉ cần tính dot-product batch `Q×V` (`<2 ms` cho Top-100 video). |
| **X-CLIP** (Ma et al., *ACM MM* 2022) | [arXiv:2207.07285](https://arxiv.org/abs/2207.07285) | Học tương phản đa mức (video-sentence, frame-word, video-word, frame-sentence) + **Attention Over Similarity Matrix (AOSM)** — không cần scene graph! | **Cao:** Có thể gắn AOSM trực tiếp lên ma trận tương đồng `K×M` / `L_q×M` có sẵn. |
| **Cap4Video** (Wu et al., *CVPR* 2023 Highlight) | [arXiv:2301.00184](https://arxiv.org/abs/2301.00184) | Dùng auxiliary video captions để tăng cường dữ liệu, tương tác chéo trung gian và nhánh chấm điểm query-caption bổ sung. | **Trung bình:** Chỉ phù hợp nếu dùng caption đã có sẵn / offline; không chạy VLM sinh caption online khi serving. |
| **CLIP-ViP** (Xue et al., *ICLR* 2023) | [arXiv:2209.06430](https://arxiv.org/abs/2209.06430) | Video Proxy mechanism thích nghi encoder ảnh sang video quy mô lớn. | **Tham khảo:** Đã có feature extraction tĩnh mạnh (`PE-Core`, `SigLIP2`). |
| **EMCL** (Jin et al., *NeurIPS* 2022 Spotlight) | [arXiv:2211.11427](https://arxiv.org/abs/2211.11427) | Expectation-Maximization Contrastive Learning học tập cơ sở (low-rank latent bases) giúp biểu diễn nén sắc nét hơn, giảm nhiễu cosine. | **Rất cao:** Lớp EM basis (`K_base=32/64`) chạy trong `<1 ms` CPU/GPU làm bottleneck nén cho adapter `VPG` & Stage-1 retrieval! |
| **UMT / VideoPrism / InternVideo2 / PE-Core / SigLIP 2** | Đã kiểm chứng ở [`vpg_sota_full_chain_methods.md`](vpg_sota_full_chain_methods.md) (`2303.16058`, `2402.13217`, `2403.15377`, `2504.13181`, `2502.14786`) | Biểu diễn đa tỷ lệ mạnh (clip + frame + appearance + motion tokens). | **Offline extraction only** cho backbone lớn; `SigLIP2 text-only` chạy online `~850 MiB`. |

### 3.2. Query-Conditioned Video Representation & Adaptive Temporal Grounding (DETR & Non-DETR)
| Công trình (Venue / Năm) | URL Paper / Official Repo | Đóng góp chính (Transferable sang 6GB) | Tính khả thi RTX 3060 6GB |
| :--- | :--- | :--- | :--- |
| **CG-DETR** (Moon et al., arXiv Nov 2023) | [arXiv:2311.08835](https://arxiv.org/abs/2311.08835) · [wjun0830/CGDETR](https://github.com/wjun0830/CGDETR) | **Dummy tokens + Correlation-Guided Cross-Attention** tự động đẩy các clip *nhiễu không liên quan truy vấn* vào token rỗng (tương đương dustbin trong attention!). | **Rất cao:** Rất gọn, giải quyết trực tiếp bài toán `87%` clip nhiễu trong video dài. |
| **UVCOM** (Xiao et al., *CVPR* 2024) | [arXiv:2311.16464](https://arxiv.org/abs/2311.16464) · [EasonXiao-888/UVCOM](https://github.com/EasonXiao-888/UVCOM) | Tích hợp đa độ hạt tuần tiến (local + global) giữa MR và HD + multi-aspect contrastive learning. | **Cao:** Hợp với feature store `48f + 128f`. |
| **TR-DETR** (Zhou et al., arXiv Jan 2024) | [arXiv:2401.02309](https://arxiv.org/abs/2401.02309) · [mingyao1120/TR-DETR](https://github.com/mingyao1120/TR-DETR) | Tương hỗ 2 chiều giữa Highlight/Saliency (`inside_probs`) và Boundary Regression. | **Rất cao:** Trực tiếp nâng cấp `frame_head` của `CrossModalVPGTransformer`. |
| **EaTR** (Jang et al., *ICCV* 2023) | [jinhyunj/EaTR](https://github.com/jinhyunj/EaTR) *(arXiv ID: Not Verified here)* | Event-aware Transformer sinh dynamic event slots từ chính đặc trưng video thay vì fixed anchors. | **Cao:** Giảm lệ thuộc vào giả định độ dài cố định. |
| **R²-Tuning** (Liu et al., *ECCV* 2024) | [arXiv:2404.00801](https://arxiv.org/abs/2404.00801) · [yeliudev/R2-Tuning](https://github.com/yeliudev/R2-Tuning) | **Reversed Recurrent Tuning** lấy đặc trưng đa tầng của CLIP đóng băng với bộ nhớ cực nhẹ. | **Rất cao:** Nếu trích xuất multi-layer features cho `PE-Core-L` (cùng 1 pass). |
| **Moment-DETR / QD-DETR / UniVTG** | Đã kiểm chứng (`2107.09609`, `2303.13874`, `2307.16715`) | Saliency negative pairs (`QD-DETR`), multi-scale temporal pyramid + offset (`UniVTG`). | **Rất cao:** Nền tảng trực tiếp cho **Prototype #2** (mục 5). |

### 3.3. Boundary-Aware & Proposal-Free 1D Pyramids (Không cần DETR Slot hay Graph!)
| Công trình (Venue / Năm) | URL Paper / Official Repo | Đóng góp chính | Ưu điểm trực tiếp cho VIDENTRA |
| :--- | :--- | :--- | :--- |
| **FlashVTG** (Cao et al., *WACV* 2025) | [arXiv:2412.13441](https://arxiv.org/abs/2412.13441) · [Zhuo-Cao/FlashVTG](https://github.com/Zhuo-Cao/FlashVTG) | **Temporal Feature Layering (TFL)** đa tỷ lệ + **Adaptive Score Refinement (ASR)** — đánh thẳng vào **moment ngắn** vốn bị các decoder thưa bỏ sót! | **Cực cao!** Trên `VPRG Dev`, moment `<10s` chỉ đạt `36.6%` (vs `82.5%` ở `>30s`). TFL + ASR giải quyết chính xác bệnh này trên feature cache! |
| **TimeLoc** (arXiv Mar 2025) | [arXiv:2503.06526](https://arxiv.org/abs/2503.06526) · [sming256/TimeLoc](https://github.com/sming256/TimeLoc) | Framework 1 tầng thống nhất xử lý video rất dài (`>30K` frame) bằng **temporal chunking** + regression biên trực tiếp. | **Cao:** Truyền cảm hứng cho xử lý video dài `>150s` mà không bị lượng tử hóa thô xuống 48f. |
| **ActionFormer / TriDet** | Đã kiểm chứng (`2202.07925`, `2303.07347`) | Kim tự tháp **SGP (Scalable-Granularity Perception)** + **Trident Relative Boundary Distribution** dự đoán khoảng cách `[d_s, d_e]` từ mọi tâm `t` ở nhiều tỷ lệ `l=1,2,4,8`. | **Cực cao!** Triệt tiêu *global expectation pull* gây phình biên `+5–6s` của softmax toàn cục! |

### 3.4. Differentiable Dynamic Programming & Optimal Transport Alignment
| Công trình (Venue / Năm) | URL Paper / Official Repo | Đóng góp chính (Không cần Parsing Cạnh!) | Tính khả thi RTX 3060 6GB |
| :--- | :--- | :--- | :--- |
| **Drop-DTW** (Dvornik et al., *NeurIPS* 2021) | [arXiv:2108.11996](https://arxiv.org/abs/2108.11996) · [SamsungLabs/Drop-DTW](https://github.com/SamsungLabs/Drop-DTW) | Mở rộng `Soft-DTW` cho phép **tự động loại bỏ frame rác / outlier** (phần nền video không thuộc bất kỳ mệnh đề nào) ngay trong hàm loss **khả vi hoàn toàn**! | **Cực cao!** Kích thước `K×M` (`K<=12, M<=128`) chạy `<0.5 ms` GPU/step, thay thế tiên nghiệm vị trí cứng của Sinkhorn post-hoc! |
| **Soft-DTW** (Cuturi & Blondel, *ICML* 2017) | [arXiv:1703.01541](https://arxiv.org/abs/1703.01541) | Làm mượt `min` bằng `softmin_γ` để lan truyền gradient qua mọi đường căn chỉnh tuần tự. | **Cực cao:** Nền tảng toán học cho loss căn chỉnh liên-chuỗi không cần đồ thị. |
| **OTAM** (Cao et al., *CVPR* 2020) | [CVF Open Access](https://openaccess.thecvf.com/content_CVPR_2020/html/Cao_Few-Shot_Video_Classification_via_Temporal_Alignment_CVPR_2020_paper.html) *(repo: Not Verified)* | Căn chỉnh có thứ tự với biên tự do đầu/cuối video (unaligned start/end). | **Rất cao:** Không ép mệnh đề 1 phải bắt đầu ở frame 0 hay mệnh đề cuối ở frame `M-1`! |

### 3.5. Transferable Insights từ Reasoning Video-LLMs (Nhẹ hóa cho 6GB)
| Công trình (Venue / Năm) | URL Paper / Repo | Ý tưởng có thể rút trích **mà KHÔNG cần load LLM 7B** |
| :--- | :--- | :--- |
| **TimeZero** (Wang et al., arXiv Mar 2025) | [arXiv:2503.13377](https://arxiv.org/abs/2503.13377) | Huấn luyện thuần RL giúp tổng quát hóa OOD mạnh (Charades → ActivityNet). Khẳng định RL trực tiếp trên IoU reward tốt hơn SFT cứng trên tập hẹp. |
| **V-STaR** (CVPR, arXiv Mar 2025) | [arXiv:2503.11495](https://arxiv.org/abs/2503.11495) | Thứ tự suy luận **Coarse-to-Fine (*what → when → where*)**: khóa sự kiện xảy ra lúc nào trước khi khoanh vùng chi tiết — tương ứng `Stage-1 VR → Global Peak → Local Sub-Clip Pyramid`. |
| **TRACE** (*ICLR* 2025) & **Time-R1** (*NeurIPS* 2025) & **TimeLens / TimeLens2** | `arXiv:2410.05643` · `DOI:10.52202/085713-2793` · [TencentARC/TimeLens](https://github.com/TencentARC/TimeLens) · [MCG-NJU/TimeLens2](https://github.com/MCG-NJU/TimeLens2) | **1D Temporal Wasserstein reward** (chống plateau `tIoU=0`), **interleaved timestamp encoding** trực tiếp vào token stream (áp dụng được cho `CrossModalVPGTransformer` nhỏ ~180 MiB mà không cần 7B LLM!). |

### 3.6. Test-Time Adaptation (Zero-Leakage) & Uncertainty-Aware Retrieval
| Công trình (Venue / Năm) | URL Paper / Repo | Ý tưởng áp dụng an toàn (Zero Transductive Leakage!) |
| :--- | :--- | :--- |
| **HAT-VTR** (Zhang et al., *ICLR* 2026) | [arXiv:2604.20851](https://arxiv.org/abs/2604.20851) | Giảm hiện tượng **hubness** khi gặp query shift bằng **Hubness Suppression Memory** và multi-granular consistency loss. **Lưu ý Zero-Leakage:** trong VIDENTRA, memory bank **CHỈ được khởi tạo từ `train_clean` query bank**, TUYỆT ĐỐI KHÔNG cập nhật bằng các câu eval khác! |
| **Split Conformal Prediction (khái niệm nền tảng)** | Phương pháp cổ điển (không gắn arXiv ID cụ thể trong đợt rà soát này) | Cho **guaranteed coverage set** $C_\alpha(q)$ (chọn động số video shortlist `K_cand(q)` hoặc số span giả thuyết theo độ bất định thay vì `top-12` cố định!). *(Lưu ý: cần calibrate duy nhất trên `train_clean` internal val hoặc `Tune` tách fold, không chạm `Test`.)* |

---

## 4. So sánh Trung thực: Graph (`Tracks A/C`) vs. Non-Graph (`Track D`)

| Tiêu chí | Graph-based (`Gq <-> Gv`, Track A/C) | Non-Graph (`Multi-Vector / Drop-DTW / Multi-Scale Pyramid`, Track D) | Đánh giá thực chiến cho VIDENTRA |
| :--- | :--- | :--- | :--- |
| **Trần độ chính xác (Accuracy Ceiling)** | Rất cao trên truy vấn có cấu trúc logic/literal/phủ định/quan hệ không-thời gian phức tạp (*"A says X while holding Y before B enters"*). | Rất cao trên mô tả tự nhiên giàu sắc thái hình ảnh, hành động liên tục, chuỗi `K=1..8` mô tả tuần tự và câu bị dịch máy lệch ngữ pháp. | **Bổ sung cho nhau:** Track D mạnh hơn ở *continuous visual matching & short-event boundary*; Graph mạnh hơn ở *symbolic verification (OCR/ASR/negation)*. |
| **Độ mong manh trước lỗi Parser / MT** | **Cao** — 1 cạnh `before`↔`after` hoặc 1 nút thực thể parse sai có thể phá toàn bộ ràng buộc. | **Rất thấp** — chế độ *token/clause late interaction* và *non-monotonic OT* vẫn hoạt động tốt ngay cả khi nhãn cạnh là `unknown` hoặc dịch máy lộn xộn. | **Lợi thế rõ rệt của Track D** (đặc biệt cho song ngữ Việt–Anh nơi Jaccard VI vs EN hiện mới `~0.28`!). |
| **Độ chính xác biên sự kiện ngắn `<10s`** | Kém nếu chỉ làm node matching trên proposal có sẵn (vì proposal bị phình biên `+5–6s`). | **Xuất sắc** — kim tự tháp đa tỷ lệ `FlashVTG/TriDet` (`TFL + Trident relative offset`) được thiết kế riêng cho moment ngắn! | **Track D giải quyết trực tiếp nút thắt #1** trên `VPRG Dev` (`<10s` chỉ đạt `36.6%` vs `82.5%` ở `>30s`). |
| **Latency Online (`RTX 3060 6GB`)** | Trung bình–Cao nếu cần LLM/SRL parser (`Qwen2.5-1.5B` hiện tốn `~1.37s`/câu unseen!). | **Rất thấp** — `MeanMaxSim` `<2 ms` CPU, `Drop-DTW` `<1 ms`, `Multi-Scale Pyramid` `~5–15 ms` GPU (`<400 MiB` VRAM). | **Track D vượt trội về tốc độ serving.** |
| **Khả năng huấn luyện trên `9.207` video (`train_clean + ext`)** | Khó huấn luyện end-to-end vì không có nhãn gold scene-graph / coreference trên ActivityNet Captions. | **Trực tiếp 100%!** Tận dụng toàn bộ `9.207` cặp video–timestamp có sẵn + loss khả vi (`Drop-DTW`, `DIoU/GIoU`, `Focal`, `W1`). | **Ưu thế quyết định của Track D** về tín hiệu giám sát sạch. |
| **Khả năng giải thích (Interpretability)** | **Cao** — trả về từng nút/cạnh `supported / unknown / contradicted` gắn bằng chứng cụ thể. | Trung bình — trả về heatmap tương đồng `L×M`, trọng số vận chuyển `OT` và bản đồ `inside_probs` / saliency. | Kết hợp đầu ra: dùng Track D để *truy hồi & định vị*, dùng `GraphMatcher` nhẹ **chỉ** cho exact literal / phủ định / speaker check. |

---

## 5. Đề xuất Top 2 Ứng viên Phi-Đồ-thị Cạnh tranh (Sẵn sàng Đua Head-to-Head với Tracks A/B/C)

Hai kiến trúc dưới đây hoàn toàn **không phụ thuộc Scene Graph / Coreference Parser**, đánh thẳng vào **2 nút thắt lớn nhất của VIDENTRA**, và chạy nhẹ nhàng trên `RTX 3060 6GB + 32GB RAM`:

### Ứng viên D1 — **`Drop-DTW` + `Query-Conditioned Video-ColBERT` (Differentiable Non-Graph Alignment & Reranking)**
*(Tên đề xuất: `DiffDropAlignmentReranker` — kết hợp `Video-ColBERT` `arXiv:2503.19009` + `Drop-DTW` `arXiv:2108.11996` + `HAT-VTR` Train-Only Hubness Calibration `arXiv:2604.20851`)*

1. **Vấn đề giải quyết:**
   - **Stage-1/2 Reranking:** Sửa lỗi truy hồi video ngắn / ít câu (`Para<=3` hụt `12.7–14.6%` VR@10) và dịch Việt–Anh không khớp từ vựng toàn cục mà không tốn LLM/VLM.
   - **End-to-End Grounding Alignment:** Thay tiên nghiệm tuyến tính cứng của Sinkhorn post-hoc bằng **Drop-DTW khả vi** tự động loại frame rác (background dustbin) ngay khi tính loss và suy luận!
2. **Công thức toán học chính xác:**
   - **Bi-Granular Multi-Vector Score (không dùng graph):** Cho tập vector mệnh đề/từ khóa $Q = \{q_1, \dots, q_L\}$ (lấy từ token/clause `SigLIP2/PE-Core` đã cache, không cần parse quan hệ!) và tập $M$ vector frame $V = \{v_1, \dots, v_M\}$ chuẩn hóa L2:
     - *Non-Monotonic Late Interaction (`MeanMaxSim`):*
       $$S_{\text{LI}}(q, V) = \frac{1}{L}\sum_{l=1}^L w_l \cdot \max_{m \in \{1..M\}} \langle q_l, v_m \rangle$$
       *(An toàn tuyệt đối trước câu đảo thứ tự `"after"`, câu liệt kê không thứ tự, hoặc lỗi dịch Việt–Anh!)*
     - *Hubness-Suppressed Train-Only Calibration (theo `HAT-VTR` / `QB-Norm`, 0 transductive leakage):*
       Thay cosine thô bằng z-score chuẩn hóa theo ngân hàng câu **chỉ từ `train_clean`**: $\tilde{c}_{l,m} = \frac{\langle q_l, v_m \rangle - \mu^{\text{train}}_m}{\sigma^{\text{train}}_m + \epsilon}$.
   - **Differentiable `Drop-DTW` Loss & Alignment (khi cần thứ tự linh hoạt + bỏ frame nền):**
     Đặt ma trận chi phí khớp $C_{k,m} = -\tilde{c}_{k,m}$ và chi phí loại bỏ frame nền $d_m^{\text{drop}} = \text{percentile}_{p}(\{C_{k,m}\}_k)$ (hoặc tham số học được $\delta_{\text{drop}}(v_m)$ theo saliency của CG-DETR dummy token!). Quy hoạch động 2 trạng thái `(match, drop)` làm mượt với `softmin_γ`:
     $$D^{\text{match}}_{k,m} = C_{k,m} + \text{softmin}_\gamma\Big(D^{\text{match}}_{k-1,m-1},\; D^{\text{drop}}_{k-1,m-1},\; D^{\text{match}}_{k,m-1}\Big)$$
     $$D^{\text{drop}}_{k,m} = d_m^{\text{drop}} + \text{softmin}_\gamma\Big(D^{\text{match}}_{k,m-1},\; D^{\text{drop}}_{k,m-1}\Big)$$
     **Điểm số cuối cùng (Hybrid Monotonic vs Order-Free):**
     $$S_{\text{D1}}(q, V) = (1 - \alpha_{\text{ord}})\, S_{\text{LI}}(q, V) - \alpha_{\text{ord}}\, \frac{1}{K}\, D^{\text{total}}_{K,M}(q, V)$$
     Trong đó $\alpha_{\text{ord}}$ được **tắt mềm (`→ 0`)** khi đầu ra `Drop-DTW` phát hiện entropy cao hoặc khi câu không có từ khóa thứ tự!
     **Trích xuất Span trực tiếp từ Gradient của `Drop-DTW` (hoặc Soft-Backtrack):**
     $$P^{\text{align}}_{k,m} = -\frac{\partial D^{\text{total}}_{K,M}}{\partial C_{k,m}} \in [0, 1]$$
     Nhờ tính chất tuyệt đẹp của `Drop-DTW`, đạo hàm theo chi phí $C_{k,m}$ **chính là xác suất biên frame $m$ được gán cho mệnh đề $k$** (và tự động `= 0` trên mọi frame rác bị dropped!).
3. **Độ phức tạp & Khả thi RTX 3060 6GB:**
   - **CPU inference:** $O(K \cdot M)$ (`K <= 12, M <= 128` → ~1.500 phép tính/video → **`< 0.5 ms`/video**, `< 15 ms` cho Top-30!).
   - **GPU training (tích hợp làm loss phụ cho VPG):** `< 50 MiB` VRAM thêm.
   - **Điểm mạnh nhất:** *Cực kỳ ít tham số, có thể chạy ngay dạng Zero-Shot / Training-Free baseline trên CPU để so găng với Graph trước khi train!*

### Ứng viên D2 — **`Flash-TriDet` Multi-Scale Anchor-Free Pyramid Grounder (Thay thế DETR Global Expectation)**
*(Tên đề xuất: `MultiScalePyramidVPG` — kết hợp `FlashVTG` TFL+ASR `arXiv:2412.13441` + `TriDet` Trident Boundary Distribution `arXiv:2303.07347` + `CG-DETR` Dummy Filtering `arXiv:2311.08835`)*

1. **Vấn đề giải quyết (Tấn công thẳng Nút thắt #1 của VIDENTRA):**
   - Audit trên `VPRG Dev` chứng minh `vpg_v5` bị **lệch giãn biên hệ thống (`st -1.89s`, `ed +4.29s`, `over > 1.5× = 35%`)**, khiến moment ngắn `<10s` chỉ đạt `Cond0.5 = 36.6%` (dù oracle `48f = 88.6%`!). Nguyên nhân sâu xa: `CrossModalVPGTransformer` dự đoán phân phối `p_start`, `p_end` trên **1 lưới phẳng duy nhất** và lấy kỳ vọng toàn cục `sum(p * tau)`!
2. **Kiến trúc toán học (Không cần Graph, Không cần DETR Slots, Hoàn toàn Proposal-Free):**
   - **Bước 1 — Query-Conditioned Dummy-Token Filtering (`CG-DETR`):** Nối thêm `D_dummy = 4` token rỗng học được vào text stream `t_raw` trước khi tính cross-attention từ video `V ∈ R^{B×M×D}` → hấp thụ frame nền/nhiễu (`87%` nền rác trong video dài).
   - **Bước 2 — Multi-Scale Temporal Feature Layering Pyramid (`FlashVTG` / `ActionFormer`):** Với từng mệnh đề $k$ trên ma trận đặc trưng `G_k ∈ R^{M × D_g}`, dựng kim tự tháp 4 tỷ lệ $s \in \{1, 2, 4, 8\}$ (độ phân giải $M, M/2, M/4, M/8$ theo tọa độ PTS chuẩn hóa thực $\tau_t$!) bằng depthwise Conv1d + GroupNorm + SGP local gating → giữ nguyên độ sắc cao nhất cho sự kiện ngắn ở tầng `s = 1` và ngữ cảnh rộng cho sự kiện dài ở tầng `s = 8`.
   - **Bước 3 — Trident Relative Boundary Offset Head (`TriDet`):** Tại mỗi nút thời gian $t$ của tỷ lệ $s$, dự đoán:
     - Điểm trung tâm / foreground $f_{k,s,t} = \sigma(\text{logit}_{k,s,t})$ (giám sát bằng Focal Loss theo *centerness*!).
     - **Phân phối khoảng cách tương đối** (không lấy kỳ vọng toàn cục trên toàn video!) $P^{\text{left}}_{k,s,t}(\delta), P^{\text{right}}_{k,s,t}(\delta)$ với $\delta \in \{0, 1, \dots, B_{\text{bins}}\}$ (ví dụ `B_bins = 16` bins cục bộ theo tỷ lệ $s$):
       $$\hat{s}_{k,s,t} = \tau_{s,t} - \Delta\tau_s \cdot \sum_{\delta=0}^{B_{\text{bins}}} \delta\, P^{\text{left}}_{k,s,t}(\delta), \qquad \hat{e}_{k,s,t} = \tau_{s,t} + \Delta\tau_s \cdot \sum_{\delta=0}^{B_{\text{bins}}} \delta\, P^{\text{right}}_{k,s,t}(\delta)$$
       *(Giải thích tại sao triệt tiêu phình biên:* mỗi tầng chỉ dự đoán khoảng cách cục bộ trong tầm nhìn của tỷ lệ $s$ — tầng `s=1` **vật lý không thể** bị đuôi nhiễu ở cách 60 giây kéo giãn span `<10s` ra `+6s`!)
   - **Bước 4 — Adaptive Score Refinement (`FlashVTG` ASR) + DIoU/W1 Loss:**
     - Kết hợp `f_{k,s,t}` với **biên độ sắc nét** (`boundary sharpness`) và **giá trị tương phản trong/ngoài span** dự đoán: $\tilde{f} = f \cdot \sigma(\text{MLP}([s_{\text{in}}, s_{\text{in}} - s_{\text{out}}, \text{sharp}_l, \text{sharp}_r]))$.
     - Chọn span tốt nhất mỗi mệnh đề (hoặc nạp top-$C$ đề xuất đa tỷ lệ trực tiếp vào `decode_multicandidate_chain_dp` hiện có của VIDENTRA!).
     - Loss: `Focal (centerness) + DIoU/GIoU + 1D-Wasserstein (TimeLens2) + Distribution Focal Loss (DFL) trên left/right bins`.
3. **Độ phức tạp & Khả thi RTX 3060 6GB:**
   - Số tham số ước lượng: **`~2.5–4.0M` params** (gọn nhẹ tương đương hoặc nhỏ hơn `CrossModalVPGTransformer`).
   - Độ phức tạp: $O(K \cdot M \cdot \sum_s 1/s) = O(2 \cdot K \cdot M)$ — **tuyến tính theo $M$**, KHÔNG bị $O(M^2)$ hay 2D span head $O(M \cdot L)$!
   - Peak VRAM training dự kiến: **`~0.9–1.5 GiB` FP16/BF16** trên `train_clean + train_clean_ext` (`9.207` video), chạy song song được trên máy cục bộ RTX 3060 6GB (~5–10 phút/run).
   - **Lưu ý tích hợp:** Tái sử dụng 100% data loader `_pack_gpu_buckets`, `_slice_gpu_batch`, `enforce_monotonic_start_order`, và `multievent_evaluator` — chỉ thay head/backbone decoder trong module mới (cho phép **đua công bằng 1-đối-1** cùng feature store, cùng seed, cùng split với `VPG v5` và Track A/B/C!).

---

## 6. Bậc thang Đua Đối chứng (Head-to-Head Racing Matrix: Track D vs Tracks A/B/C)

| Hệ thống đua | Phân loại | Yêu cầu parser `Gq`? | Tấn công nút thắt chính | Giao thức chấm công bằng (Same Split / Same Gallery / Same Features) |
| :--- | :--- | :---: | :--- | :--- |
| **VPG v5 + Sinkhorn OT** | Baseline hiện hành | Có (`K` clauses + `rel_ids`) | — | `Tune 200q` (3-BB / 1-BB), `seed=20261213`, bootstrap `10.000×` theo `source_group_id`. |
| **Track A+C (`Gq <-> Gv`)** | Graph-based | **Có (đầy đủ)** | Cấu trúc phức tạp, literal, phủ định | Cùng Top-20 shortlist (Giao thức A) & E2E (Giao thức B). |
| **Track B (`CER + CHNM`)** | Hybrid Relational | Một phần (`coref` mềm, fallback `0`) | Cross-event consistency, actor/order swap | Cùng feature store `train_clean + ext`, đo thêm `Order` & `repeated_action`. |
| **D1 (`Drop-DTW + Video-ColBERT`)** | **Non-Graph** | **Không** (chỉ list token/clause) | VR@1/10 (`Para<=3`), VI→EN robust, outlier frame | (a) CPU Zero-Shot rerank trên Top-20/50 shortlist; (b) làm loss/proposal thay Sinkhorn post-hoc. |
| **D2 (`Flash-TriDet` Pyramid)** | **Non-Graph** | **Chỉ `K` clauses** (không cần `rel_ids` cứng!) | Phình biên `+5–6s`, **moment ngắn `<10s`**, `K>=4/6` | Train đúng `train_clean + ext` cùng số epochs/seed với `VPG v5`; đo riêng `GT < 10s`, `over > 1.5×`, `PE@0.5`, `FC@1`, `Strict FC@1`. |

**Tiêu chí Chuyển sang TDD (Wave 2):**
1. **D1 (rất rẻ, CPU-only trước):** Kiểm chứng ngay trên `Tune 200q` (và `VPRG Dev` nếu áp cho Track 1) không cần chờ GPU! Kỳ vọng `MeanMaxSim + Train-Only Hubness` tăng `VH@1` / `VR@10` hoặc cải thiện rõ `VI→EN` Jaccard (`~0.28`).
2. **D2 (GPU nhẹ ~1.0–1.5 GiB):** Ưu tiên số 1 cho GPU vì tấn công trực tiếp lỗi **Systematic Over-Expansion & Short Events `<10s`** với kiến trúc đơn giản, tuyến tính $O(KM)$, không bị mong manh bởi lỗi parser!
3. **Bác bỏ công bằng:** Nếu D1 hoặc D2 không vượt `VPG v5 + OT` (`CI95` chứa `0` hoặc tụt `Strict FC@1` / `K>=4`), giữ kết quả âm minh bạch và phân tích xem kết hợp proposal **D2 + Track B consistency / GraphMatcher literal verify** có tạo bổ trợ thực sự không.
