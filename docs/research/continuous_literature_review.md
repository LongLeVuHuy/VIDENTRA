# Continuous Literature Review & Failure-Driven Research Synthesis (Wave 2 — 2026-12-14)

> **Quy trình nghiên cứu:** `OBSERVE → DIAGNOSE → SEARCH LITERATURE → FORM HYPOTHESIS → DESIGN → IMPLEMENT → EVALUATE → ANALYZE → REFINE OR REJECT`.  
> Tài liệu này tổng hợp các công trình đã xác minh từ nguồn chính thức (CVPR, ECCV, ICCV, NeurIPS, ICLR, arXiv) và ánh xạ trực tiếp vào các failure modes thực chứng sau Phase 2 của VIDENTRA (`Tune 200q`: `VH@1 = 92.00%`, `FC@1 = 29.00%`, `Strict FC@1 = 8.00%`, `K>=6 = 0/33`, candidate reachability `33.33%`, miss selection `11.25%`).

---

## 1. Phân Tích Nút Thắt Sau Phase 2 (Observation & Diagnosis)

1. **Nút thắt ứng viên (`Candidate Generation Failure`):** Khi đã sửa double-sigmoid và training-serving mismatch, bộ sinh ứng viên dựa trên đường cosine thô `dense_curve` chỉ đạt độ bao phủ oracle **`33.33%`** trên các sự kiện bị chọn (và chỉ `16.87%` với `duration_only`, `2.78%` với `center_reloc`), vì nhiều sự kiện ngắn/trung gian không có đỉnh cosine đơn lẻ tách biệt mà bị mờ do kỳ vọng toàn cục `sum(p_start * tau)` trên phân phối hai đỉnh (bimodal) hoặc bất đồng giữa 3 seed.
2. **Nút thắt ngân sách & chọn lọc (`Budget & Selector Failure`):** Với `max_events_to_refine=2` và `thresh=0.35`, chỉ `11.25%` số sự kiện sai được chọn vào tinh chỉnh (`K>=4` chiếm `113/200` chuỗi và `K>=6` có `18/33` chuỗi sai `>=3` sự kiện).
3. **Nút thắt khóa neo của Scorer (`Base-Span Anchor Bias`):** `CandidateSpanQualityScorer` học hồi quy `tIoU` chứa 2 đặc trưng `is_original_vpg` và `iou_with_base`, khiến mô hình cộng thêm `anchor_weight` luôn chấm ứng viên 0 cao nhất (`R7 == R0` trong Giao thức A), trong khi scorer `training_free` + DP có hướng (`R8_e2e`) lại nâng được `FC@1` lên **`29.50%`** (`PE@0.5 = 57.08%`).
4. **Khoảng trống Strict Order (`29.00%` Monotonic vs `8.00%` Strict):** Phần lớn các chuỗi `K>=4` đạt `tIoU >= 0.5` nhưng bị chảy biên chồng lấn sang sự kiện kế tiếp (`ea > sb`) do mô hình neural `vpg_sota_v4/rl` dùng `compute_order_margin_loss` chủ yếu ràng buộc `s_i <= s_j` và `e_i <= e_j`, chưa phạt trực tiếp `e_i - s_j` trên các cặp GT rời rạc.

---

## 2. Tổng Hợp Tài Liệu Theo 5 Trụ Cột Kỹ Thuật

### 2.1. Video Paragraph Grounding & Multi-Event Localization
- **DepNet** (Bao et al., *CVPR 2021*), **PRVG** (Shi et al., *MM 2021*), **HSCNet** (Tan et al., *CVPR 2023*), **SVPTR** (Jiang et al., *ICCV 2023*), **DMR-JRG** (Zhang et al., *2024–2025*): Chuỗi bài toán định vị đa sự kiện cho thấy mô hình hóa tương tác chéo giữa các mệnh đề (`K × M`) và đồng tối ưu hóa retrieval–grounding giảm trôi ngữ cảnh, nhưng các mạng hồi quy trực tiếp dễ bị *center-pull bias* và *global expectation collapse* khi `K >= 4`.
- **TRACE** (Guo et al., *ICLR 2025*, arXiv:2410.05643, `gyxxyg/TRACE`): Mô hình hóa chuỗi sự kiện nhân quả (causal event modeling) tách riêng token sự kiện và ranh giới thời gian tuần tự; gợi ý trực tiếp việc giữ nguyên trạng thái xác suất biên & mặt nạ bên trong (`inside_probs`) của VPG thay vì chỉ dùng cosine thô khi đề xuất giả thuyết ứng viên.
- **CoMET / CoMET-Bench** (*Conditional Multi-Event Temporal Grounding in Long-Form Video*): Nhấn mạnh việc tách câu phức tạp thành các sự kiện có ràng buộc thứ tự và lọc theo điều kiện cấu trúc thay vì chỉ dự đoán một khoảng đơn lẻ.

### 2.2. Temporal Sentence Grounding & Boundary Calibration
- **BAM-DETR** (Lee & Byun, *ECCV 2024*, arXiv:2312.00050): Chỉ ra điểm yếu *center misalignment* khi dự đoán tâm + độ dài, đề xuất giải mã hai nhánh tập trung trực tiếp vào biên trái/phải.
- **CG-DETR** (Moon et al., *CVPR 2024*, arXiv:2311.08835): Dùng dummy tokens và tương quan clip-từ để tách nền khỏi đoạn khớp câu truy vấn.
- **UVCOM** (Xiao et al., *CVPR 2024*, arXiv:2311.16491): Học tương phản đa khía cạnh ở nhiều mức hạt mịn giữa cục bộ (moment retrieval) và toàn cục (highlight detection).
- **TriDet** (Shi et al., *CVPR 2023*, arXiv:2303.07347) & **Distribution Focal Loss (DFL)**: Mô hình hóa xác suất biên rời rạc/liên tục thay vì hồi quy điểm cứng; khi áp dụng *Boundary Focal Distribution Loss* lên `p_start`, `p_end` quanh PTS mục tiêu sẽ làm sắc nét đỉnh biên thực và giảm sụp kỳ vọng hai đỉnh.
- **CVA** (*CVPR* — Query-aware Context Diversification & Context-invariant Boundary Discrimination) & **HERO** (*CVPR 2026* — Hierarchical Embedding-Refinement): Ủng hộ chiến lược tinh chỉnh phân cấp và phân biệt biên bất biến bối cảnh bằng cách dùng tín hiệu nội bộ (`inside_probs`, boundary peaks) kết hợp tương phản biên trái/phải.

### 2.3. Optimal Transport & Structured Temporal Alignment
- **QROT** (Liu et al., *CVPR 2025* — *Boosting Point-Supervised Temporal Action Localization through Integrating Query Reformation and Optimal Transport*) & **Monge-Kantorovich / Sinkhorn Boundary Alignment**: Chuyển căn chỉnh chuỗi sự kiện–khung hình thành bài toán vận tải tối ưu bất cân bằng (Unbalanced / Partial Sinkhorn Optimal Transport) cho phép nhiều khung hình thuộc về một sự kiện dài và cho phép khung hình nền không bị ép gán vào bất kỳ sự kiện nào.

### 2.4. Reinforcement Learning & Verifiable Rewards cho Grounding
- **Time-R1** (Wang et al., *NeurIPS 2025*, arXiv:2503.13377) & **TimeLens** (*CVPR*): Dùng phần thưởng có thể kiểm chứng (tIoU, non-overlap/order) để hậu huấn luyện khả năng định vị chính xác trên chuỗi dài. Trong VIDENTRA, thay vì chạy Video-LLM 7B vượt ngưỡng 6 GiB VRAM, ta chuyển giao trực tiếp nguyên lý này thành **hàm mất mát ranh giới chặt rời rạc có điều kiện** (`compute_strict_disjoint_order_loss`) và **tái xếp hạng danh sách theo phân tầng tIoU** (`LambdaRank` phi thiên kiến).

---

## 3. Liên Kết Trực Tiếp Sang Backlog Thực Nghiệm Wave 2

| Vấn đề VIDENTRA | Thành phần chuyển giao từ Literature | Thử nghiệm Wave 2 |
|---|---|---|
| Reachability ứng viên thấp (`33.33%`) & sụp kỳ vọng 2 đỉnh | TRACE / BAM-DETR boundary modes + `inside_probs` connected components + individual seed spans | **`vpg_multihyp` candidate generator** (`Step 2`, Phase 6A) |
| Ngân sách cố định `B=2` bỏ sót `88.75%` sự kiện sai trên `K>=4` | CoMET conditional budget + Uncertainty-mass proportional allocation | **Adaptive budget (`proportional`, `uncertainty_mass`, `threshold_all`)** (`Step 2–3`, Phase 6A/B) |
| Scorer khóa vào `is_original_vpg` (`R7 == R0`) | Listwise ranking (LambdaRank) loại bỏ bias khoảng gốc + dùng `inside_probs` & OT mass | **Debiased `candidate_ranker_lgbm` (LambdaRank)** (`Step 3`, Phase 6B) |
| Căn chỉnh khung hình – sự kiện cho chuỗi dài | QROT / Unbalanced Sinkhorn Optimal Transport | **`compute_event_frame_ot_alignment`** (`Step 2–3`, Phase 6A/B) |
| `Strict FC@1` thấp (`8%`) & làm mờ biên trên `K>=4` | TriDet / DFL boundary focal + strict disjoint order penalty trên cặp không chồng lấn + `train_clean + train_clean_ext` (`9,207` video) | **`VPG v5 (strict_disjoint + boundary_focal + k4_boost)`** (`Step 4`, Phase 6C) |
