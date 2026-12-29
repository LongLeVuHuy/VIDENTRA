# Kiểm tra Antigravity ngày 21/12/2026

**Điểm tiếp tục là TVR v4 trên Dev. Tạm khóa mọi lượt final.** [Prompt cho Swarm](../plans/swarm_upgrade_loop.md) thay phần điều hành của handoff cũ. Đây là kiểm tra working tree local tại HEAD `565ebe5`. Trước review có 19 file sửa, 15 file xóa và 53 file chưa được Git theo dõi. Không thể quy từng thay đổi cho một agent chỉ từ Git.

## Đã làm đến đâu

- So với HEAD, working tree có thay đổi về kiểm tra literal OCR/ASR, calibrator và uncertainty trong API, xử lý frame trùng theo PTS, evaluator VPRG/TVR, trainer v3/v4, checkpoint, prefetch và telemetry. Nhiều script cũ đang ở trạng thái xóa. Không tự chấp nhận các thay đổi này trong commit review.
- `work/checkpoints/external_benchmarks_checkpoint.json` còn hướng dẫn tiếp tục v2. Trong `work/external_benchmarks/tvr_videntra/vcmr_stage2_v4_fixed/`, cả best và latest v4 nạp strict trên CPU ở epoch 10, global step 21.650, 15.572.934 tham số. Chỉ latest có optimizer, scheduler, scaler và RNG. Hash trainer trong checkpoint bắt đầu bằng `dcf8e766`, file hiện tại bằng `df8369a9`. Nạp được trọng số chưa chứng minh resume sẽ tái lập cùng đường học.
- Kiểm tra theo byte đạt 17/17 mục trong `benchmark/protocol_locks/SHA256SUMS.json` và 11/11 mục trong `work/external_benchmarks/vprg_val2/final_val2_lock.json`. Không dùng nhãn final để đánh giá lại.
- **VPRG đã mở một phần.** Trong `vprg_val2/final_eval/`, chỉ `zeroshot_pel` có đủ receipt và hai output đúng SHA-256. Thư mục `vpg_v4_rl_1bb_pel_h1` trống, chưa thấy output `vpg_v5_pel_1bb_ft_h1`. Chưa xác định hai mode đã chạy tới đâu. Disclosure ghi overlap 199 video với mỗi tập test và fresh_test. Giữ nguyên lượt đã chạy, không suy luận từ thiếu file rằng được phép chạy lại. Chưa tìm thấy `tvr_val_final_metrics.json` của VIDENTRA trong work. Kết quả DeMUL là đối chứng riêng.

## Kiểm tra thực tế

Windows, Python 3.12.10, PyTorch 2.14.1+cu126, RTX 3060 Laptop 6 GiB. Chạy ở thư mục gốc.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/benchmarks tests/evaluation/test_external_benchmark_evaluators.py tests/test_audit_20261214_fixes.py tests/test_audit_20261215_fixes.py tests/test_runtime_hardware_profiles.py tests/test_swarm_quota_policy.py tests/test_tvr_stage2_v2_resume.py --tb=short
.\.venv\Scripts\python.exe -m pytest -q --tb=short
```

- Nhóm mục tiêu đạt 90 test, 2 cảnh báo chia không hợp lệ từ TVRetrieval ở fixture nhóm rỗng.
- **Full suite có 1 failed, 1.307 passed, 6 warnings** trong 129,60 giây. Ngoài 2 cảnh báo trên có 3 cảnh báo quantization và 1 cảnh báo nested tensor. Chạy lại riêng `.\.venv\Scripts\python.exe -m pytest -q tests/evaluation/test_isolation.py::test_runtime_imports_no_evaluator_or_legacy --tb=short` vẫn lỗi.
- Smoke GPU dùng best v4, seed 20261221, tensor giả B=2, M=3, T=12, Lq=6, autocast FP16, loss với offset_weight=0.35 và backward. Loss 17,9692 và 168 tensor gradient hữu hạn. Không optimizer step, không ghi weights. Phép thử này chỉ kiểm tra đường tính toán.
- Chấm CPU lại `tvr_dev_v4_preds_top100.json` bằng `load_demul_predictions_by_desc_id` và `evaluate_tvr_vcmr(..., use_upstream_if_available=True)` trên `tvr_dev/tvr_dev.jsonl`. Đủ 10.920 query, upstream hoạt động. K=50 là số video ứng viên, R@100 đếm moment. 7/8 ô khớp `tvr_dev_v4_metrics.json`.

| Phương pháp | R@1 | R@5 | R@10 | R@100 |
|---|---:|---:|---:|---:|
| TVR v4 Dev K=50, IoU ≥ 0,5, chấm lại | 16,22% | 28,52% | 35,03% | 57,50% |
| TVR v4 Dev K=50, IoU ≥ 0,7, chấm lại | 10,05% | 21,25% | 27,40% | 46,68% |
| TVR v4 Dev K=50, IoU ≥ 0,7, báo cáo gốc | 10,05% | 21,25% | 27,40% | 46,67% |

## Lỗi cần chuyển thành regression test

**Sửa trước tiên lỗi isolation đã có test đỏ.** [postprocess_vcmr.py dòng 18](../../src/videntra/benchmarks/tvr/postprocess_vcmr.py#L18) import evaluator vào runtime. Hàm `rerank_from_raw_cache` nhận cả ground truth, dùng `desc_id` để lặp rồi chấm ở dòng 210. Tách rerank chỉ nhận ID ẩn danh, cache và thông tin ứng viên. Chuyển phần chấm sang evaluator hoặc script offline. Giữ nguyên [test isolation](../../tests/evaluation/test_isolation.py#L60), thêm kiểm tra dự đoán bất biến khi tráo nhãn. Chưa có bằng chứng reranker dùng nhãn đúng để tăng điểm.

1. **P0 · Cách ly dữ liệu.** Với đường dẫn giả, `validate_v4_run_paths` nhận `train_jsonl=Path("tvr_val_release.jsonl")` cùng dev eval. Khi bật cờ locked, hàm cũng nhận chuỗi `"Z" * 64` làm hash. [Trainer](../../scripts/train_tvr_vcmr_v4.py#L97) kiểm tra tên full train và kiểm tra giao video với tập eval về sau. Các kiểm tra này chưa chứng minh nguồn train được phép. Bao phủ cả nhánh train-only. Đây là lỗi kiểm soát, chưa có bằng chứng đã train trên val.
2. **P0 · Chạy final một lần.** [Guard TVR](../../scripts/eval_tvr_vcmr_v4_final.py#L55) chấp nhận cùng file tạm chứa `{}` với hash của chính file đó hai lần. CLI cho truyền lock tùy ý và ghi output vào thư mục có sẵn. Bắt buộc đối chiếu manifest tin cậy, kiểm tra cấu hình và ghi trạng thái nguyên tử theo protocol/dataset/mode trước khi mở dữ liệu. Test bằng fixture tạm, kể cả hai tiến trình cạnh tranh, crash và đổi out-dir.
3. **P0 · Bootstrap lệch evaluator.** Trên chính predictions Dev đã lưu, trung bình hit nội bộ tại IoU 0,7 cho R@5 và R@10 là 21,27% và 27,42%, cao hơn upstream 0,02 điểm phần trăm mỗi ô. [Evaluator](../../src/videntra/evaluation/tvr_vcmr_evaluator.py#L124) tính hit bằng float64 trong khi upstream tính float32. Fixture dưới đây tái hiện sai lệch ngay cả khi không ghi ra đĩa. Tách riêng vấn đề replay R@100 ở trên. [Trainer](../../scripts/train_tvr_vcmr_v4.py#L728) làm tròn biên 3 chữ số sau khi chấm, cần A/B trên Dev để xác nhận tác động.

```python
from videntra.evaluation.tvr_vcmr_evaluator import evaluate_tvr_vcmr

gt = [dict(desc_id=i, vid_name="demo", ts=[0.6, 1.6], type=t, desc="text")
      for i, t in enumerate(["v", "t", "vt"])]
pred = {i: [("demo", 0.6, 1.3, 1.0)] for i in range(3)}
r = evaluate_tvr_vcmr(gt, pred, use_upstream_if_available=True)
print(r["used_upstream"], r["metrics"]["0.7-r1"], r["per_query_hits"]["0.7-r1"])
# Quan sát True 0.0 [1, 1, 1]
```

4. **P0 · Cache VPRG.** Với loader giả, manifest tạm, receipt sai SHA-256, có eval và thiếu preds, [--skip-existing](../../scripts/eval_vprg_benchmark.py#L1206) vẫn in “Reusing verified existing output” và sinh summary. Receipt còn [ghi cứng ngày](../../scripts/eval_vprg_benchmark.py#L1038). Kiểm tra đủ file, hash, dữ liệu, config, version, mode và timestamp UTC. Với lượt đã khóa, thiếu bằng chứng phải dừng để đối soát. Giữ nguyên script và receipt đã đóng băng, tách phiên bản phát triển.
5. **P1 · Huấn luyện và tái lập.** [Vòng lặp](../../scripts/train_tvr_vcmr_v4.py#L586) chia loss cố định cho grad_accum kể cả nhóm cuối thiếu batch. Khi dừng giữa epoch, luồng vẫn có thể eval, ghi latest theo epoch rồi resume sang epoch tiếp. Đây là rủi ro từ đọc code, chưa đo tác động lên run cũ. Kiểm tra nhóm cuối 1/3, 2/3, AMP overflow, dừng giữa epoch và khôi phục trong thư mục mới. Nhiều trainer và evaluator còn import `work.external_benchmarks.tvr_videntra` bị Git ignore. Cần kiểm tra import khi không có work/.

Không dùng kết quả giữa các split để tuyên bố thắng. Số đo tốc độ trong [báo cáo phần cứng](../../benchmark/hardware_optimization_results.md) thuộc lần đo trước, cần đo lại với code hiện tại.
