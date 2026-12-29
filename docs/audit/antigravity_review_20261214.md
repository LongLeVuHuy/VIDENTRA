# Kiểm tra độc lập sau 4 commit Antigravity · 14/12/2026

**Khuyến nghị giữ Champion, tạm hoãn phát hành.** Bảy ca lỗi gốc đã được xử lý trên máy. Bản Git thiếu evaluator và API có thể xác nhận nhầm chứng cứ. Lượt chạy mới nhanh hơn lượt 13/12 nhưng cùng 58 câu đạt Full-Chain. Chưa có bằng chứng để thay model.

## 1. Hai vấn đề chặn phát hành

### P0 · Bản Git thiếu một phần sửa lỗi

- Đối chiếu `96ef413..514f70a` với working tree. Trên máy, `python -B -m pytest -q --tb=short -r fEs` đạt **992 passed, 4 warnings** trong 98,08 s. Chạy lại đúng file `tests/test_system_audit.py` lấy từ `96ef413` với `--runxfail` đạt **28/28**. File hiện tại có **20** ca. Diff đã bỏ 3 trường hợp PTS bất quy tắc và 5 trường hợp đảo quan hệ có bất định. Cần khôi phục chúng, giữ nguyên các sửa lỗi đã đạt.
- Tạo thư mục tạm từ `git archive 514f70a`, dùng chính Python của dự án và đặt `PYTHONPATH` vào bản trích. Chạy `python -B -m pytest -q --runxfail tests/test_system_audit.py tests/evaluation/test_evaluator_numeric_safety.py` được **12 failed, 18 passed, 1 skipped**. Chỉ thay [evaluator](../../src/videntra/evaluation/multievent_evaluator.py#L99) trong bản tạm bằng file trên máy rồi chạy lại được **31/31**. Đã dọn hai thư mục tạm.
- Cần review và commit phần evaluator còn nằm ngoài Git cùng test tương ứng, sau đó chạy CI từ checkout sạch. Không đưa các tệp đang sửa dở khác vào cùng commit. Báo cáo này giữ nguyên toàn bộ thay đổi có sẵn.

### P0 · Xếp hạng cao có thể bị công bố là đã xác minh

Đã gọi `POST /v1/search` qua TestClient dùng factory thật, `accurate`, `diverse_video`, `verify_relations=true`, rules-only, Opus-MT và text encoder trên CPU, grounder trên CUDA. Các ID dưới đây thuộc [bộ câu synthetic](../../tests/fixtures/open_vocab_robustness_120.json#L144).

| Ca | Kết quả quan sát |
|---|---|
| Ba dấu cách | HTTP 422, lỗi cũ đã hết. |
| OV121, chim cánh cụt chơi violin trên Sao Hải Vương | `supported`, `evidence_verified=true`, quan hệ `unknown`, raw visual 0,0745. |
| OV126, bắt buộc có chữ `KLMNONEXIST99412` | Cùng top video, cùng score 1,112 và raw visual 0,1453. `top_k=1` cho `unknown`, `top_k=5` và `10` cho `supported` và `evidence_verified=true`. Quan hệ `unknown`, lexical hit 0 cả ba lần. |

Đã tra SQLite chỉ đọc, không thấy chuỗi OV126 trong `raw_text` hoặc `normalized_text` của 5.880 OCR và 1.167 ASR. Điều này cho thấy thiếu chứng cứ trong index. Chưa thể kết luận nội dung thực tế của mọi frame.

[API](../../src/videntra/api/search.py#L326) đưa số điểm đã cắt theo top-k vào hàm đánh giá, không truyền `expected_literal` và dùng danh sách được boost thay cho xác minh đúng chuỗi. [Bộ đánh giá](../../src/videntra/ranking/evidence_reliability.py#L87) cho phép `unknown` thành `supported` nhờ margin hoặc z-score. Không có điểm sự kiện vẫn có thể lấy coverage 1 từ điểm xếp hạng.

**Cách sửa đề xuất.** Tách xác minh khỏi ranking. Với truy vấn bắt buộc có chữ, lấy đúng literal từ câu gốc và kiểm chứng trên video, khoảng thời gian và modality tương ứng. Khi thiếu, trả `unknown` và `evidence_verified=false`. Tính đặc trưng trên tập ứng viên cố định trước khi cắt top-k. Test cùng một top video với k = 1, 5, 10 trên cả HTTP và SSE. Giữ kết quả gợi ý khi chưa xác minh.

## 2. Lỗi ảnh hưởng nghiên cứu và ablation

| Ưu tiên | Phát hiện đã kiểm tra | Xử lý tiếp |
|---|---|---|
| P1 | [Fit Platt](../../scripts/train_selective_relocalization_models.py#L289) lấy logit bằng `raw_score=True`. [Inference](../../src/videntra/localization/selective_relocalization.py#L276) lấy xác suất LightGBM rồi áp sigmoid lần nữa. Với a=0,971927 và b=−0,017601, đầu ra bị nén vào [0,4956, 0,7220]. Ngưỡng 0,35 luôn qua khi model nạp thành công. | Dùng đúng logit, kiểm tra calibration bằng Brier/ECE và tỷ lệ qua ngưỡng. Phép biến đổi vẫn đơn điệu nên AUROC cao không loại trừ lỗi. |
| P1 | [Chọn sự kiện](../../src/videntra/localization/selective_relocalization.py#L720) bỏ threshold khi budget ≥ K. Với hai điểm 0,155, budget 2 và ngưỡng 1 vẫn chọn cả hai. Budget 0, ngưỡng 0 chọn index 0. | Lọc theo ngưỡng rồi giới hạn số lượng. Budget 0 phải là no-op. |
| P1 | [Feature lúc train](../../scripts/train_selective_relocalization_models.py#L166) lấy `u_mat[k,0]` là bất đồng seed. [Lúc chạy](../../src/videntra/localization/selective_relocalization.py#L762) cùng cột `event_uncertainty` lại là đầu ra estimator. File model tIoU hiện ghi feature này được dùng trong 240 lần split. | Dùng chung định nghĩa, ưu tiên điểm out-of-fold theo source group cho tầng sau. Retrain scorer sau khi chốt chuẩn. |
| P1 | [DP](../../src/videntra/localization/selective_relocalization.py#L622) phạt `after` như `before`, trái [quy ước grounder](../../src/videntra/localization/vpg_transformer.py#L1118). Với E0=[10,12], E1 có [2,4] điểm 0,95 và [14,16] điểm 0,4, cả hai quan hệ đều chọn [14,16]. | Đổi hướng kiểm tra cho after. Bổ sung test đảo chiều, simultaneous và unknown. |
| P1 | [Phase 9](../../scripts/run_phase9_ablations.py#L242) tự chấm Strict trên các cặp liền kề và mặc định before. Với baseline, tổng `per_strict_hits` bằng **3**, evaluator chính được **16**. Cả 10 cấu hình lệch. | Xuất vector Strict từ evaluator duy nhất, assert tổng bằng số hit báo cáo. Bảng tổng vẫn đúng, CI hiện dùng monotonic nên không suy ra CI đó sai. |
| P1 | [Thí nghiệm duration-only](../../src/videntra/localization/selective_relocalization.py#L798) còn căn lại thứ tự. [Center-only](../../src/videntra/localization/selective_relocalization.py#L418) thử nhiều độ dài. Trong top 20 ghép theo query, video và clause, duration-only đổi tâm 375/1.057 khoảng đã đổi, center-only đổi độ dài 603/858 khoảng đã đổi, dung sai 0,01 s. Top video cũng thay đổi lần lượt ở 4 và 5 câu. | Khóa xếp hạng khi đánh giá riêng grounding. Kiểm tra bất biến tâm và độ dài bằng assertion. Chạy riêng E2E để đo rerank. |
| P2 | [Điều kiện promotion](../../scripts/run_phase9_ablations.py#L479) chỉ xét K=4 thay vì K≥4. `0.285 - 0.29` bằng −0,0050000000000000044 khiến A5 trượt sát ngưỡng cho phép. | So bằng số hit nguyên, cộng đúng 113 câu K≥4. A5 vẫn chưa đạt CI để thay Champion. |
| P2 | [Runner](../../scripts/run_phase9_ablations.py#L318) tái dùng kết quả theo tên thư mục, không so fingerprint. [Ghi file](../../scripts/run_phase9_ablations.py#L443) có thể ghi đè khi force hoặc thiếu một file. Receipt 10 lượt ghi `c2cb412`, dirty, thiếu hash hai booster phụ. A8 trùng toàn bộ predictions của A6. | Dùng thư mục riêng theo run, lưu hash code/config/model. Đếm A8 như lặp lại, không tính thêm bằng chứng độc lập. |

**Phạm vi.** Các lỗi chọn sự kiện, scorer và DP nằm trong nhánh thử nghiệm. Lượt Champion mặc định tắt selective relocation. Không quy 0/33 của Champion cho lỗi calibration. Chẩn đoán AUROC ở [script training](../../scripts/train_selective_relocalization_models.py#L337) chỉ giữ video top 1 đúng, dựng mảng theo sự kiện nhãn và có placeholder khi thiếu. Chỉ nên diễn giải như phân tích có điều kiện. Để đo serving, sinh feature và lưu prediction trước khi evaluator ghép nhãn.

## 3. Kiểm chứng định lượng

Chạy lại `benchmark/audit_tune.py` qua `run(out, False)`, sau đó dùng evaluator với danh sách câu Tune đã khóa. Không mở Valid-Confirm, Test hoặc fresh_test. RTX 3060 Laptop 6 GB, rules-only, text CPU 4 luồng, VPG CUDA, C2F 5, không LLM/VLM, seed 20261213. Cùng 200 câu, 869 sự kiện, 220 video, 198 câu dùng store và 2 online. Dữ liệu chi tiết trên máy ở `work/experiments/review_20261214/{auto,http}.json`.

| Phương pháp | Video R@1 | Full-Chain @1 | Strict @1 | PE ≥ 0,5 | P50 |
|---|---:|---:|---:|---:|---:|
| [Audit gốc 13/12](../../benchmark/system_audit_20261213.json) | 91,5% | 29% | 8% | 56,50% | 720,47 ms |
| [Baseline Phase 9 đã lưu](../../benchmark/ablation_report_20261213.md) | 90,5% | 29% | 8% | 55,81% | 699,4 ms |
| Đo mới 14/12 | 91,5% | 29% | 8% | 56,04% | 368,06 ms |

P95 465,70 ms, P99 1.335,45 ms, PyTorch peak allocated 518,46 MiB. Có tác vụ CPU đồng thời. Một lượt này không xác định riêng đóng góp từng tối ưu. So với audit gốc, 6 câu đổi top video, 183 đổi danh sách hoặc thứ tự top 20. Video đúng thêm 2 và mất 2, Δ0 điểm phần trăm, CI95 [−2, +2] bằng paired bootstrap 10.000 lần, 200 nhóm, seed 20261213. Full-Chain giữ đúng cùng 58 câu. [Hoãn encode](../../src/videntra/retrieval/unified_pipeline.py#L4868) cũng bỏ [ứng viên bổ sung qua FAISS](../../src/videntra/retrieval/unified_pipeline.py#L2483) khi vector là None. Cần A/B cùng phiên bản để tách nguyên nhân.

Đã chấm lại 10 bộ prediction Phase 9 từ đĩa, khớp Full-Chain, Strict tổng và PE đã công bố. Không train lại hay chạy lại inference cho cả 10 cấu hình. Tổ hợp DP chưa tăng số chuỗi đúng. Chưa có căn cứ đổi Champion.

## 4. Nâng cấp nên làm tiếp

1. **Khóa khả năng tái lập và tính đúng của API.** Sửa hai P0, khôi phục test, chấm Strict nhất quán. Chặn phát hành nếu checkout sạch không qua hoặc OV126 vẫn được xác minh khi thiếu literal.
2. **Sửa calibration, feature và DP, chạy lại từng biến.** Dùng một tập ứng viên đóng băng rồi so baseline, sửa logit, sửa feature, sửa DP. Tách tỷ lệ chọn đúng sự kiện sai, tỷ lệ có ứng viên tốt, tỷ lệ chọn đúng ứng viên và số chuỗi bị phá. Chưa cần đổi backbone.
3. **Giữ cấu trúc câu tiếng Việt trước dịch.** [QA của Antigravity](../../benchmark/open_vocab_functional_qa_20261213.json) có 128/128 phản hồi đạt contract nhưng 19 sai số mệnh đề, chỉ 1/6 nhóm diễn đạt lại nhất quán về K. Tự chạy lại OV009, OV010 cho 1 thay vì 2 mệnh đề. OV067 đổi chữ “TRƯỚC VÀ SAU” thành “WRlTH AND AFTER”. Tách quan hệ và khóa literal trước khi dịch từng mệnh đề, rồi kiểm tra song song với dịch toàn câu. Kết luận này áp dụng cho Opus-MT đã thử, chưa kiểm chứng đường Qwen.
4. **Ưu tiên chuỗi dài theo khả năng sửa.** Lượt mới có 16/113 chuỗi K≥4 và 0/33 K≥6 đạt. Trong 33 câu dài nhất, 32 đã đúng video. Có 8 câu trượt 1 sự kiện, 5 trượt 2, 18 trượt ít nhất 3 và 1 thiếu span. Nếu giữ video, chỉ được sửa tối đa 2 khoảng, không thêm span và giữ nguyên phần còn lại thì nhiều nhất 13/33 ca có cơ hội phục hồi. Đây là chẩn đoán hậu nghiệm. Khi triển khai, chọn ngân sách theo tín hiệu mô hình và độ dài dự đoán, tuyệt đối không dùng số lỗi thật.
