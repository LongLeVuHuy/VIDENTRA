# Kiểm tra bàn giao Swarm VIDENTRA ngày 15/12/2026

**Kết luận** Có thể tiếp tục Stage 2 v2 từ epoch 2 sau khi sửa lệnh. Chưa có kết quả final VIDENTRA đủ điều kiện công nhận thắng cả hai track. [Prompt tiếp tục](../plans/swarm_resume_20261215.md).

## Trạng thái được kiểm chứng

- Đối chiếu [handoff](../plans/swarm_external_benchmarks_handoff_20261214.md) lúc 00:22 ngày 15/12, `work/checkpoints/external_benchmarks_checkpoint.json` và working tree trên HEAD `ab0dd5f`. Antigravity chưa commit các sửa đổi. `work/external_benchmarks/tvr_videntra/` và `work/external_benchmarks/scripts/` nằm ngoài Git. Clone mới sẽ thiếu cả trainer, nguồn đối chứng và dữ liệu. Không dọn work/ khi tiếp tục.
- Chạy `.venv/Scripts/python.exe -B -m pytest -q tests/test_audit_20261214_fixes.py tests/evaluation/test_external_benchmark_evaluators.py --tb=short` đạt 18/18. Full suite `.venv/Scripts/python.exe -B -m pytest -q --tb=short` đạt **1.236 passed, 4 warnings**. Bản handoff ghi 1.231 trước khi cộng 5 test evaluator. Đây là kết quả working tree trên máy có upstream, chưa chứng minh clone sạch sẽ pass.
- Hai protocol lock, các tệp trong 4 nhóm SHA256SUMS và ba commit upstream đã đối chiếu. **17/17 hash khớp**. Chỉ hash theo byte với file nhãn thuộc manifest, không dùng nhãn final để đánh giá. Không train lại hay chạy inference final. Hash prediction và metrics của DeMUL khớp receipt. Chưa tự tái lập lượt inference DeMUL.
- Checkpoint `work/external_benchmarks/tvr_videntra/vcmr_stage2_v2/latest_vcmr_v2.pt` nặng 191.366.746 byte, SHA-256 `793d2decd35d8ba0db269d048d19615a3e9ab3b1e409fdcf16c115324fd55b5f`. Nạp CPU với `weights_only=True`, `load_state_dict(strict=True)` khớp toàn bộ model 384d, 6 heads, context 100, span_h 128, max_pred_l 36. Tham số hữu hạn, epoch 1, best_ep 0, scheduler last_epoch 1933, có optimizer và scaler. Thiếu RNG và args trong latest. Resume giữ trạng thái học đã lưu nhưng có thể lệch đường huấn luyện liên tục.

## Những điểm cần sửa trước khi tin vào kết quả

1. **Lệnh bàn giao.** `SHA256SUMS.json` không có khóa `files`. Duyệt `protocol_locks`, `track1_annotations`, `track2_tvr_annotations`, `upstream_pinned_files` và đọc `path` mỗi phần tử. Trainer tại `work/external_benchmarks/tvr_videntra/train_vcmr_stage2_v2.py` dòng 663, 762–776 chỉ khôi phục khi có `--resume-ckpt` và file tồn tại. Lệnh cuối handoff bỏ cờ này, cùng `--out-dir` cũ có thể ghi đè checkpoint. Dòng 839–850 ghi thẳng latest. Chuyển sang thư mục mới và lưu atomic.
2. **VPRG.** Đã chấm lại 24 bộ `preds.json` trên Dev 400 đoạn, 1.644 câu, gallery 4.885 video. Tất cả khớp hash receipt, 12 metric chính và vector hit từng câu. Đây là chấm lại output đã lưu, chưa kiểm chứng toàn bộ span của từng candidate. [Runner](../../scripts/eval_vprg_benchmark.py#L763) đã rerank với trọng số 0,35 trong H1. [Đoạn tùy chọn](../../scripts/eval_vprg_benchmark.py#L845) áp thêm một lần. [Output](../../scripts/eval_vprg_benchmark.py#L883) chỉ lưu ranking chính và proposal của video đúng nếu lọt top K. [Bootstrap](../../scripts/eval_vprg_benchmark.py#L1069) dùng vector chính. Tách riêng trước khi viết báo cáo.

| Phương pháp | R@10 IoU 0,5 chính | Sau rerank bổ sung | R@10 IoU 0,7 chính | Sau rerank bổ sung |
|---|---:|---:|---:|---:|
| V4 PE-Core-L H1 | 57,9075% | 58,2117% | 36,1314% | 36,3139% |
| V5 PE-Core-L fine-tune H1 | 57,0560% | 57,5426% | 37,4088% | 37,5912% |
| V5 hai backbone H1 | 59,6107% | 59,6107% | 38,9294% | 38,9294% |
| V5 ba backbone H1 | 60,1582% | 60,4623% | 39,4161% | 39,7202% |

Bootstrap ghép cặp theo video chạy lại 10.000 mẫu, seed 20261214. Hai backbone từ 58,7591% lên 59,6107%, chênh +0,8516 điểm, CI95 [0,1828, 1,6870]. Ba backbone từ 58,9416% lên 60,1582%, chênh +1,2165 điểm, CI95 [0,2270, 2,3585]. Không gắn CI thứ hai với 60,4623%. Mốc 36,74% ở hàng v4 trong handoff không khớp biến thể nào ở trên. [Loader](../../scripts/eval_vprg_benchmark.py#L991) yêu cầu ALL_BACKBONES ngay cả khi chỉ định một backbone. Cần smoke với shard chỉ chứa PE-Core-L và text tương ứng trước khi trích xuất hàng loạt. Năm test evaluator gồm đối chiếu NMS của DMR-JRG, chưa xác minh toàn bộ protocol gốc. Theo lock, upstream có sai khác hướng xếp hạng và số proposal. Ghi rõ mức độ so sánh, supervision và feature.

3. **TVR.** Đếm lại train_sub và dev cho 76.255 / 10.920 câu, 15.251 / 2.184 video, 805 / 119 episode, giao nhau bằng 0 ở cả ba cấp. Không thấy video dev trong pool hard negative đã lưu của train_sub. Chấm lại `tvr_dev_preds_top100.json` Stage 2 v1 bằng `TVRetrieval/standalone_eval/eval.py` đã pin, cả 8 cột khớp cho từng K.

| Phương pháp | VCMR R@1 IoU 0,5 | VCMR R@1 IoU 0,7 | VCMR R@100 IoU 0,7 |
|---|---:|---:|---:|
| Stage 2 v1 K10 | 7,80% | 4,65% | 29,15% |
| Stage 2 v1 K30 | 8,09% | 4,88% | 34,49% |
| Stage 2 v1 K50 | 8,11% | 4,89% | 35,58% |

SVMR 83,50% là định vị khi biết video trên dev. DeMUL 74,49% là SVMR trên val. Chênh 9,01 điểm giữa hai tập không chứng minh VIDENTRA thắng. DeMUL VCMR val tái hiện R@1 IoU 0,7 đạt 11,93% theo receipt. Own VR file `tvr_dev_vr_fused_top100.json` chỉ có khóa `dual_softmax` đủ 10.920 câu. `train_select100_top2000` dạng LMDB có key desc_id cho 10.875/10.920 câu dev, thiếu 45. Chưa xác minh các key hiện diện là ranking HERO hợp lệ và không bị chọn theo nhãn. Không loại câu thiếu, không đưa gold vào pool. VRAM reserved trong receipt DeMUL cũ là 4.898 MiB, vượt mục tiêu mới dưới 4 GiB. Không dùng lại nguyên batch trước khi đo.

4. **Các lỗi cũ.** Tests mới và receipt cho thấy cờ OT đã đi đến hàm sinh ứng viên. Có 9 lượt chọn OT, không tăng Full-Chain/Strict trên Tune. Cả 1.000 bản ghi capture có bốn tín hiệu nhưng chỉ 945 đạt `shape_pts_valid`. Kiểm tra cache cho 55 bản ghi của 49 truy vấn, 20 video có 2.699 cặp PTS liên tiếp bằng nhau, không có bước âm. Có 54 bản ghi lưới 128 và 1 bản ghi lưới 48. Kiểm tra sampling/padding, mask và ánh xạ tại [đoạn kiểm tra](../../scripts/run_adaptive_grounding_experiments.py#L733) trước khi kết luận.
5. **Hiệu chuẩn.** Surface AUROC 0,5 là tiến bộ. [Fit toàn tập](../../scripts/eval_phase8_evidence_reliability.py#L502) và [đánh giá hard negatives](../../scripts/eval_phase8_evidence_reliability.py#L555) dùng lại 80 positive. AUROC 0,9475 chưa phải đánh giá độc lập. Hàm `load_evidence_calibrator()` trả None trong môi trường review. Artifact ở `work/experiments/audit_verify_20261214/api_reliability_v2/evidence_calibrator.json`, khác đường mặc định. So sánh một feature vector với hàm score chưa đủ để kết luận serving đã nạp model.

## Điều kiện vận hành

`agy usage --json` trên máy trả lỗi yêu cầu đăng nhập CLI. Con số 16% trong handoff là lịch sử, không phân biệt hai hạn mức. Xem [quota](https://antigravity.google/docs/cli/commands/usage/?app=antigravity-ide), [Swarm](https://antigravity.google/docs/swarm/) và [timer](https://antigravity.google/docs/commands/schedule/) của Google. Khi cạn quota, Swarm không tự chạy lại chỉ vì quota hồi. Timer thuộc phiên hiện tại. Cần thử wake-up trước khi dựa vào cơ chế đó. [Microsoft](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/shutdown/) cho biết timeout dương ngầm buộc đóng ứng dụng. Phiên review này không tạo timer, không chạy shutdown và không sửa production.
