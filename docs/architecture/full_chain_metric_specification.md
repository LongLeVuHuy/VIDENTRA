# Đặc Tả Kiểm Toán & Chuẩn Hóa Metric `Full-Chain Hit@1` (Phase 3)

- **Module nguồn:** [`src/videntra/evaluation/multievent_evaluator.py`](../../src/videntra/evaluation/multievent_evaluator.py)
- **Kiểm thử TDD:** [`tests/evaluation/test_multievent_evaluator.py`](../../tests/evaluation/test_multievent_evaluator.py)

---

## 1. Định Nghĩa Chính Xác `Full-Chain Hit@1`

Một truy vấn đa sự kiện $q$ gồm tập các sự kiện Ground Truth $E_q = \{e_0, \dots, e_{K-1}\}$ trên video mục tiêu $v_q^*$ và tập cặp thứ tự thời gian tham chiếu $\mathcal{O}_q \subseteq E_q \times E_q$ đạt `Full-Chain Hit@1` khi **ứng viên Top-1** $(\hat{v}_1, \{\hat{s}_k, \hat{e}_k\}_{k=0}^{K-1})$ thỏa mãn đồng thời 4 điều kiện:

1. **Đúng Video Top-1:** $\hat{v}_1 = v_q^*$ (và $v_q^* \in \text{indexed\_video\_ids}$ nếu chỉ định).
2. **Đủ Toàn Bộ Sự Kiện:** Mọi `clause_id` trong $E_q$ đều có span dự đoán tương ứng và không mang `status == "missing"`.
3. **Ngưỡng Định Vị Từng Sự Kiện:** Với mọi $k \in \{0, \dots, K-1\}$, $\text{tIoU}([\hat{s}_k, \hat{e}_k], [s_k^*, e_k^*]) \ge \theta$ (mặc định $\theta = 0.5$).
4. **Thỏa Mãn Ràng Buộc Thứ Tự Thời Gian:** Với mọi cặp $(a, b) \in \mathcal{O}_q$, thứ tự dự đoán thỏa mãn giao thức kiểm tra.

$$\text{Full-Chain Hit@1} = \frac{\sum_{q=1}^{N} \mathbb{I}[\text{Success}(q)]}{N}$$

Mẫu số $N$ luôn cố định theo `len(locked_queries)` (không loại bỏ video thiếu khỏi mẫu số).

---

## 2. Kết Quả Kiểm Toán Logic Thứ Tự Thời Gian (Monotonic vs. Strict Non-Overlapping)

Kiểm toán trực tiếp hàm `_check_candidate_full_chain()` trong `multievent_evaluator.py`:

```python
if sa > sb + 1e-6 or ea > eb + 1e-6:
    return False, matched_events, total_events
```

- **Kết luận kiểm toán:** Biểu thức gốc kiểm tra `sa <= sb + 1e-6` **và** `ea <= eb + 1e-6`. Đây là **Monotonic Temporal Ordering** (thứ tự đơn điệu theo cặp đầu–cuối), **KHÔNG phải** Strict Non-Overlapping Ordering (`ea <= sb + 1e-6`).
  - Ví dụ: Nếu GT là `[0, 10]` và `[12, 20]` (có cặp `("e0", "e1")`), dự đoán `[0, 13]` và `[11, 20]` có `tIoU` lần lượt `0.769` và `0.889`, thỏa `0 <= 11` và `13 <= 20` nên **ĐẠT** `full_chain_hit_at_1` (Monotonic), nhưng **TRƯỢT** `full_chain_hit_at_1_strict_order` (`13 > 11`).
- **Quyết định tách báo cáo (bảo toàn đối chiếu lịch sử):**
  - Giữ nguyên key lịch sử `full_chain_hit_at_1` (= `full_chain_hit_at_1_monotonic`) để toàn bộ benchmark cũ giữ nguyên giá trị đối chiếu.
  - Bổ sung tách bạch `full_chain_hit_at_1_strict_order` (`ea <= sb + 1e-6` và đơn điệu) và `given_video_full_chain_hit_at_1_strict_order` — **không trộn hai giao thức**.

---

## 3. Xử Lý Edge Cases & Tách Độ Dài Chuỗi (`K = 1` vs. `K >= 2`)

- **Phát hiện lỗ hổng cũ & bản vá:** Trước kiểm toán, `_length_bucket(k)` gộp `k <= 2` vào nhãn `"2"`, làm sai lệch diễn giải nếu có truy vấn đơn sự kiện `K = 1`. Nay đã sửa:
  - `_length_bucket(1)` trả về `"1"` (tách riêng trong `by_chain_length` khi có câu `K=1`).
  - Bổ sung `by_exact_chain_length` tách đủ 6 nhóm: `"1"`, `"2"`, `"3"`, `"4"`, `"5"`, `">=6"` kèm số lượng `queries` và `events` tường minh.
- **Duplicate `clause_id`:** Giữ span đầu tiên cho mỗi `clause_id` (thay vì ghi đè âm thầm) và tăng bộ đếm `diagnostics["duplicate_clause_id_queries"]`.
- **Khoảng thời gian lỗi (`end_sec <= start_sec` hoặc `NaN`/`inf`):** Guard bằng `math.isfinite()`, trả `tIoU = 0.0` và ghi nhận trong `diagnostics["invalid_interval_spans"]`.
- **Sự kiện đồng thời (Concurrent GT overlap):** `_extract_gt_strict_order_pairs` chỉ tạo cặp thứ tự khi `et_a <= st_b + 1e-6`; các cặp GT giao nhau thực (`min(et_a, et_b) - max(st_a, st_b) > 1e-6`) được đo riêng qua `temporal_relations["concurrent_overlap_consistency"]`.

---

## 4. Bộ Chỉ Số Chuẩn Hóa Bổ Sung & Tính Hợp Lệ Học Thuật

| Nhóm chỉ số | Trường trong output `evaluate_activitynet_full_chain` |
| :--- | :--- |
| **Retrieval** | `retrieval.{r_at_1, r_at_5, r_at_10, r_at_20, mrr, medr, ndcg_at_10}` |
| **Given-Video Temporal Grounding** | `given_video_grounding.{r1_at_03, r1_at_05, r1_at_07, miou}` |
| **End-to-End Retrieval & Grounding** | `e2e_per_event_recall`, `e2e_mean_tiou`, `full_chain_hit_at_1` (`monotonic`), `full_chain_hit_at_1_strict_order`, `full_chain_hit_at_5`, `given_video_full_chain_hit_at_1`, `conditional_full_chain_hit_at_1_given_top1_video` |
| **Temporal Relations** | `temporal_relations.{total_order_pairs, monotonic_order_accuracy, strict_order_accuracy, total_concurrent_pairs, concurrent_overlap_consistency}` |

- **Tính hợp lệ học thuật (Literature Validity):** Khái niệm metric hợp nhất toàn chuỗi kiểu "all-or-nothing" đã tồn tại trong tài liệu nghiên cứu gần đây — tiêu biểu là **MeVTR** (`ICCV 2023`, *All-Hit Recall*), **DMR-JRG** (`IEEE TMM 2025`, *joint video paragraph retrieval and grounding*) và bài toán **TRAKE** (*Temporal Retrieval and Alignment of Key Events* tại VBS / AI Challenge HCMC). Do đó, VIDENTRA **không** tuyên bố `Full-Chain Hit@1` là một phát minh metric hoàn toàn mới, mà là phép tổng hợp chuẩn hóa nghiêm ngặt giữa Retrieval Top-1 + Multi-Event Grounding `tIoU ≥ 0.5` + Temporal Ordering phù hợp thực nghiệm End-to-End.
