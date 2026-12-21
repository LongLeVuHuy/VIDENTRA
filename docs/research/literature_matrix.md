# Ma Trận Tài Liệu Khoa Học Đã Xác Minh (`Tracks A–D`, VIDENTRA)

- **Ngày tổng hợp:** `2026-12-21` · **Nguồn hợp nhất:** [query_relation_graph.md](query_relation_graph.md) (Track A), [cross_event_reasoning.md](cross_event_reasoning.md) (Track B), [graph_temporal_grounding.md](graph_temporal_grounding.md) (Track C), [alternative_video_retrieval_methods.md](alternative_video_retrieval_methods.md) (Track D).
- **Quy tắc liêm chính:** Mọi paper, DOI, arXiv ID và repo dưới đây đều đã được kiểm chứng trực tiếp qua `search_web` ngày `2026-12-21` hoặc [vpg_references.bib](vpg_references.bib). Mọi trường chưa xác minh ghi rõ `Not Reported` / `Not Verified`. Đã đính chính **`Drop-DTW` = `arXiv:2108.11996`** (bỏ ID nhầm `2106.03981`) và loại bỏ placeholder Conformal chưa xác minh. Tuyệt đối **không** so sánh điểm số giữa các benchmark/split/backbone khác nhau.

---

## 1. Track A — Query Relation Graph (`Gq`), SRL, Coreference & Vietnamese Parsing

| Công trình / Toolkit | Venue & Năm | Paper / Repo (License) | Giao thức & Vai trò chuyển giao | RTX 3060 6GB / CPU Fit |
| :--- | :--- | :--- | :--- | :--- |
| **HGR** (Chen et al.) | CVPR 2020 | [arXiv:2003.00392](https://arxiv.org/abs/2003.00392) · [cshizhe/hgr_v2t](https://github.com/cshizhe/hgr_v2t) (`Not Reported`) | Video-text retrieval; phân cấp 3 tầng `Event → Action → Entity` | Khả thi CPU/GPU (graph 5–15 nodes) |
| **HANet** (Wu et al.) | ACM MM 2021 | [arXiv:2107.12059](https://arxiv.org/abs/2107.12059) · [Roc-Ng/HANet](https://github.com/Roc-Ng/HANet) (`Not Reported`) | Retrieval; căn chỉnh đối xứng đa mức hạt `event/action/entity` | Khả thi với feature cache |
| **SGRAM** (Choi et al.) | DLG4NLP@NAACL 2022 | [2022.dlg4nlp-1.4](https://aclanthology.org/2022.dlg4nlp-1.4/) · [arXiv:2210.08675](https://arxiv.org/abs/2210.08675) (`Not Reported`) | AMR→Scene Graph; tham khảo vai trò ngữ nghĩa `ARG0/ARG1/LOC/TMP` | Nặng online (chỉ lấy schema) |
| **Simple BERT SRL/RE** (Shi & Lin) | arXiv 2019 | [arXiv:1904.05255](https://arxiv.org/abs/1904.05255) (`Not Reported`) | CoNLL SRL/RE không cần cây cú pháp ngoài | Khả thi CPU nếu thêm encoder ~110M |
| **MATRES** (Ning et al.) | ACL 2018 | [arXiv:1804.07828](https://arxiv.org/abs/1804.07828) · [qiangning/matres](https://github.com/qiangning/matres) (`Not Reported`) | TempEval-3; nhãn **`VAGUE` (`unknown`)** & tập trung start-point | Rất nhẹ (schema/rule CPU) |
| **OmniEvent** | THU-KEG | [THU-KEG/OmniEvent](https://github.com/THU-KEG/OmniEvent) (`Not Reported`) | Event detection/argument extraction chuẩn hóa | Khả thi offline |
| **PhoNLP** (Nguyen & Nguyen) | NAACL 2021 | [arXiv:2101.01476](https://arxiv.org/abs/2101.01476) · [VinAIResearch/PhoNLP](https://github.com/VinAIResearch/PhoNLP) (`Not Reported`) | POS+NER+Dep tiếng Việt (PhoBERT) trước dịch VI→EN | Optional offline (chưa cài trong `.venv`) |
| **GLiNER** | NAACL 2024 | [arXiv:2311.08526](https://arxiv.org/abs/2311.08526) · [urchade/GLiNER](https://github.com/urchade/GLiNER) (`Not Reported`) | Zero-shot open-vocab NER encoder hai chiều | Rất khả thi CPU |
| **Maverick** | ACL 2024 | [arXiv:2407.21489](https://arxiv.org/abs/2407.21489) · [SapienzaNLP/maverick-coref](https://github.com/SapienzaNLP/maverick-coref) (`Not Reported`) | Coreference EN (~500M DeBERTa-v3), nhanh hơn LLM 13B `~170×` | Khả thi CPU/GPU tách pha |
| **Vgent** (Shen et al.) | NeurIPS 2025 | [arXiv:2510.14032](https://arxiv.org/abs/2510.14032) (`Not Reported`) | Long video RAG graph; chỉ tham khảo bước verification trung gian | LVLM gốc quá nặng |
| **RAVU** | arXiv 2025 | [arXiv:2505.03173](https://arxiv.org/abs/2505.03173) (`Not Reported`) | Phân rã multi-hop compositional query | Chỉ lấy decomposition |
| **SGRAF / VTG-LLM** | AAAI | [Paranioar/SGRAF](https://github.com/Paranioar/SGRAF) · [gyxxyg/VTG-LLM](https://github.com/gyxxyg/VTG-LLM) (`Not Reported`) | Filtration khử nhiễu cạnh/node confidence thấp | Filtration cực nhẹ CPU |

---

## 2. Track B — Cross-Event Reasoning, State Change & Counterfactual Hard Negatives

| Công trình | Venue & Năm | Paper / Repo (License) | Giao thức & Ý tưởng chuyển giao | RTX 3060 6GB / CPU Fit |
| :--- | :--- | :--- | :--- | :--- |
| **ChangeIt** (Souček et al.) | CVPR 2022 | [arXiv:2203.11637](https://arxiv.org/abs/2203.11637) · [soCzech/LookForTheChange](https://github.com/soCzech/LookForTheChange) (`Not Reported`) | Học `initial → action → end state` trên video chưa cắt; gợi ý **Pre/In/Post pooling** | Cao (adapter nhẹ trên cache) |
| **VidOSC / HowToChange** (Xue et al.) | CVPR 2024 | [arXiv:2312.11782](https://arxiv.org/abs/2312.11782) · [facebookresearch/VidOSC](https://github.com/facebookresearch/VidOSC) (`Not Reported`) | Open-world state change; intra-event `Pre→Post` delta trực giao | Cao (không cần nhãn đóng) |
| **TCOW** (Van Hoorick et al.) | CVPR 2023 | [tcow.cs.columbia.edu](https://tcow.cs.columbia.edu/) (`Not Verified`) | Object permanence xuyên che khuất → bất biến `not_visible != non_existent` | Nguyên tắc gate `unknown -> 0` |
| **TC-CLIP** (Kim et al.) | ECCV 2024 | [arXiv:2404.09490](https://arxiv.org/abs/2404.09490) · [naver-ai/tc-clip](https://github.com/naver-ai/tc-clip) (`Not Reported`) | Temporal contextualization & video-conditional prompting | Trung bình (`<300 MiB` adapter) |
| **ST-Adapter** (Pan et al.) | NeurIPS 2022 | [arXiv:2206.13559](https://arxiv.org/abs/2206.13559) · [linziyi96/st-adapter](https://github.com/linziyi96/st-adapter) (`Not Reported`) | Bottleneck 3D adapter trên backbone đóng băng | Tham khảo thiết kế gọn |
| **EA-VTR** (Ma et al.) | ECCV 2024 | [arXiv:2407.07478](https://arxiv.org/abs/2407.07478) (`Not Verified`) | Event Content & Temporal Augmentation → CHNM trên `train_clean` | Cao (zero extra GPU inference) |
| **TACT / Test of Time** (Bagad et al.) | CVPR 2023 | [arXiv:2301.02074](https://arxiv.org/abs/2301.02074) (`Not Verified`) | Time-order reversal negatives sửa `before/after` (thay `torch.roll` lỗi) | Rất cao (~0 chi phí VRAM) |
| **VELOCITI** | CVPR (arXiv 2024) | [arXiv:2410.10889](https://arxiv.org/abs/2410.10889) (`Not Verified`) | Agent–action–scene binding; intra-video distractor hard negatives | Rất cao |
| **Paxion / ActionBench** (Wang et al.) | NeurIPS 2023 Spot. | [arXiv:2305.10683](https://arxiv.org/abs/2305.10683) (`Not Verified`) | Video reversal counterfactual negative chống bag-of-objects shortcut | Cao (~0 VRAM) |
| **VideoComp** | CVPR 2025 | [arXiv:2504.03970](https://arxiv.org/abs/2504.03970) · [google-deepmind/video_comp](https://github.com/google-deepmind/video_comp) (`Not Reported`) | Benchmark chuẩn `Order/Replace/Mismatch/All` | Evaluation/taxonomy |
| **VITATECS / Vinoground / TemporalBench** | ECCV 2024 / 2024 | [2311.17404](https://arxiv.org/abs/2311.17404) · [2410.02763](https://arxiv.org/abs/2410.02763) · [2410.10818](https://arxiv.org/abs/2410.10818) (`Not Reported`) | Taxonomy counterfactual cho thời lượng, tần suất, trạng thái | Taxonomy only (0 data mix) |
| **Neuro-Symbolic Video (NSVS-TL)** | ECCV 2024 | [arXiv:2403.11021](https://arxiv.org/abs/2403.11021) · [NSVS-TL](https://github.com/UTAustin-SwarmLab/Neuro-Symbolic-Video-Search-Temporal-Logic) (`Not Reported`) | Automaton + Metric Temporal Logic tách nhận thức & suy luận | Trung bình–Cao (CPU) |
| **NAVER** | arXiv 2025 | [arXiv:2502.00372](https://arxiv.org/abs/2502.00372) (`Not Verified`) | Compositional probabilistic automaton, neutral abstention | Tham khảo |

---

## 3. Track C — Graph-Based Temporal Grounding (`Gq <-> Gv`) & Combinatorial Solvers

| Công trình | Venue & Năm | Paper / Repo (License) | Giao thức & Điểm (chỉ tham chiếu) | RTX 3060 6GB / CPU Fit |
| :--- | :--- | :--- | :--- | :--- |
| **DepNet** (Bao et al.) | AAAI 2021 | [DOI:10.1609/aaai.v35i2.16175](https://doi.org/10.1609/aaai.v35i2.16175) · [75995038/DepNet](https://github.com/75995038/DepNet) (`Not Reported`) | ANet `val_2` Given-Video (`C3D`): `R1@0.5=55.91%` | Nhẹ |
| **SVPTR** (Jiang et al.) | CVPR 2022 | [DOI:10.1109/cvpr52688.2022.00250](https://doi.org/10.1109/cvpr52688.2022.00250) (`Not Reported`) | ANet `val_2` Given-Video (`C3D`): `R1@0.5=61.70%`, `mIoU=55.91%` | Nhẹ (đã kế thừa aug) |
| **HSCNet** (Tan et al.) | CVPR 2023 | [DOI:10.1109/cvpr52729.2023.01819](https://doi.org/10.1109/cvpr52729.2023.01819) (`Not Reported`) | ANet `val_2` (`C3D+I3D`): `R1@0.5=66.57%`, `mIoU=59.71%` | Nhẹ (đã tích hợp FiLM) |
| **PRVG** (Shi et al.) | CVIU 2024 | [arXiv:2109.11265](https://arxiv.org/abs/2109.11265) · [MCG-NJU/PRVG](https://github.com/MCG-NJU/PRVG) (`Not Reported`) | ANet `val_2` (`C3D`): `R1@0.5=61.15%`, `mIoU=55.62%` | Nhẹ |
| **PR-DETR** (Li et al.) | PR 2026 | [DOI:10.1016/j.patcog.2026.113872](https://doi.org/10.1016/j.patcog.2026.113872) (`Not Reported`) | 6D pairwise relation attention bias (đã tích hợp) | Rất nhẹ |
| **DMR-JRG** (Wang et al.) | IEEE TMM 2025 | [arXiv:2411.17481](https://arxiv.org/abs/2411.17481) · `X7J92/DMR-JRG` (`None`) | ANet `val_2` (`C3D+GloVe`): `R@10@0.5=14.05%` | Eval `~514–622 MiB` |
| **MeVTR** (Zhang et al.) | ICCV 2023 | [arXiv:2308.11551](https://arxiv.org/abs/2308.11551) (`Not Reported`) | Multi-Event Retrieval & All-Hit Recall | Khả thi |
| **G2L** (Li et al.) | ICCV 2023 Oral | [arXiv:2307.14277](https://arxiv.org/abs/2307.14277) · [lihxxxxx/G2L](https://github.com/lihxxxxx/G2L) (`Not Reported`) | Geodesic distance / tránh phạt oan moments chồng lấn | Nhẹ trên features |
| **Allen's Interval Algebra** | CACM 1983 | Classic citation (no repo) | 13 quan hệ khoảng + Path Consistency `O(K^3)` | CPU `< 0.1 ms` (`K<=12`) |
| **Sinkhorn / Unbalanced OT** | NeurIPS 2013 / M.Comp 2018 | [arXiv:1306.0895](https://arxiv.org/abs/1306.0895) · [arXiv:1607.05816](https://arxiv.org/abs/1607.05816) | Entropic OT & KL-relaxed unbalanced OT + dustbin | CPU `< 1 ms` |
| **FGW** (Vayer et al.) | ICML 2019 | [arXiv:1811.02834](https://arxiv.org/abs/1811.02834) · [tvayer/FGW](https://github.com/tvayer/FGW) (`Not Reported`) | Graph matching không lồi *(tạm hoãn C5 theo `#12`)* | CPU (chậm hơn TRW-S) |
| **QROT** (Liu et al.) | CVPR 2025 | [CVPR 2025 OA](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Boosting_Point-Supervised_Temporal_Action_Localization_through_Integrating_Query_Reformation_and_CVPR_2025_paper.html) | Query reformation + bipartite OT | Nhẹ |
| **TRW-S** (Kolmogorov) | IEEE TPAMI 2006 | Classic citation (no repo) | Tree-reweighted MAP inference (cận dưới không giảm cho đồ thị chu trình) | CPU `< 2 ms` (`K<=12, C<=16`) |

---

## 4. Track D — Non-Graph Alternatives (Late Interaction, Multi-Scale Pyramids, Diff-DP, Hubness)

| Công trình | Venue & Năm | Paper / Repo (License) | Cơ chế chính (Không dùng Graph) | RTX 3060 6GB / CPU Fit |
| :--- | :--- | :--- | :--- | :--- |
| **Video-ColBERT** (Reddy et al.) | arXiv Mar 2025 | [arXiv:2503.19009](https://arxiv.org/abs/2503.19009) · [yogesh-iitj/Video-ColBERT](https://github.com/yogesh-iitj/Video-ColBERT) (`Not Reported`) | **MeanMaxSim** clause/token × dense frames | Rất cao CPU (`<2 ms`/100 vids) |
| **X-CLIP** (Ma et al.) | ACM MM 2022 | [arXiv:2207.07285](https://arxiv.org/abs/2207.07285) (`Not Reported`) | Multi-grained contrast + AOSM | Cao |
| **Cap4Video / CLIP-ViP / EMCL** | CVPR 23 / ICLR 23 / NeurIPS 22 | [2301.00184](https://arxiv.org/abs/2301.00184) · [2209.06430](https://arxiv.org/abs/2209.06430) · [2211.11427](https://arxiv.org/abs/2211.11427) | Caption aux, video proxy, EM latent bases | Rất cao (`EMCL` `<1 ms`) |
| **CG-DETR** (Moon et al.) | arXiv Nov 2023 | [arXiv:2311.08835](https://arxiv.org/abs/2311.08835) · [wjun0830/CGDETR](https://github.com/wjun0830/CGDETR) (`Not Reported`) | **Dummy tokens** hấp thụ frame nền nhiễu | Rất cao (`H-CORE-4`) |
| **UVCOM / TR-DETR / EaTR / R²-Tuning** | CVPR 24 / arXiv 24 / ICCV 23 / ECCV 24 | [2311.16464](https://arxiv.org/abs/2311.16464) · [2401.02309](https://arxiv.org/abs/2401.02309) · [jinhyunj/EaTR](https://github.com/jinhyunj/EaTR) · [2404.00801](https://arxiv.org/abs/2404.00801) | Saliency↔Boundary feedback, dynamic slots, multi-layer tuning | Cao |
| **FlashVTG** (Cao et al.) | WACV 2025 | [arXiv:2412.13441](https://arxiv.org/abs/2412.13441) · [Zhuo-Cao/FlashVTG](https://github.com/Zhuo-Cao/FlashVTG) (`Not Reported`) | **TFL multi-scale pyramid** + ASR cho moment ngắn `<10s` | Cực cao (`~0.9–1.5 GiB` VRAM) |
| **ActionFormer / TriDet** | ECCV 22 / CVPR 23 | `arXiv:2202.07925` · `arXiv:2303.07347` | **Trident relative boundary bins** khử global expectation pull | Cực cao (`H-CORE-4`) |
| **TimeLoc** | arXiv Mar 2025 | [arXiv:2503.06526](https://arxiv.org/abs/2503.06526) · [sming256/TimeLoc](https://github.com/sming256/TimeLoc) (`Not Reported`) | Temporal chunking + direct boundary reg cho video dài | Cao |
| **Drop-DTW** (Dvornik et al.) | NeurIPS 2021 | [**arXiv:2108.11996**](https://arxiv.org/abs/2108.11996) · [SamsungLabs/Drop-DTW](https://github.com/SamsungLabs/Drop-DTW) (`Not Reported`) | Differentiable DP kèm drop outlier state `O(K M)` | Cực cao CPU/GPU (`H-CORE-1`) |
| **Soft-DTW / OTAM** | ICML 17 / CVPR 20 | [arXiv:1703.01541](https://arxiv.org/abs/1703.01541) · [arXiv:1906.11415](https://arxiv.org/abs/1906.11415) | Differentiable monotonic / subsequence alignment | Rất cao |
| **TimeZero / V-STaR / TRACE / Time-R1** | arXiv 25 / CVPR / ICLR 25 / NeurIPS 25 | [2503.13377](https://arxiv.org/abs/2503.13377) · [2503.11495](https://arxiv.org/abs/2503.11495) · [2410.05643](https://arxiv.org/abs/2410.05643) · `10.52202/085713-2793` | Chỉ trích xuất W1 reward, coarse-to-fine, RL IoU *(không serve LLM 7B)* | Nhẹ hóa ý tưởng |
| **HAT-VTR** (Zhang et al.) | ICLR 2026 | [arXiv:2604.20851](https://arxiv.org/abs/2604.20851) (`Not Verified`) | Hubness suppression → dùng **train-only** query bank (`0` transductive leakage) | Rất cao CPU (`H-CORE-1`) |
