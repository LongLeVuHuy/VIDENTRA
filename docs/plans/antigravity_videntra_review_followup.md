# Kế hoạch cho Antigravity · Sửa benchmark và nâng chất lượng truy vấn live của VIDENTRA

**Mục tiêu:** Sửa các sai lệch đã xác nhận, sau đó xác định bằng số liệu cách cải thiện Full-Chain Hit@1 cho truy vấn người dùng nhập trên RTX 3060 Laptop 6 GB. Triển khai tuần tự bằng `executing-plans` và đánh dấu từng bước khi đã có bằng chứng.

**Mốc đối chiếu:** Commit đánh giá `bb81c96`, [nhật ký](../PROGRESS.md), [ablation grounding](../../benchmark/vpg_chain_upgrade_ablation_20261203.md) và [quy tắc dự án](../../AGENTS.md). Trên Valid-Confirm hiện có, Champion 48f đạt Video Hit@1 371/400, Full-Chain Hit@1 124/400 và Given-Video 137/400. Đây là kết quả với mệnh đề chuẩn. Hai truy vấn web đã đo đủ để kiểm tra luồng SSE, chưa đủ để ước lượng p95.

**Điều kiện thực thi:** Chạy PowerShell từ root repo, đặt `$py = '.\.venv\Scripts\python.exe'`. Đọc 50–100 dòng đầu của nhật ký và kiểm tra `git status --short`. Để nguyên các thay đổi có sẵn của người dùng. Bảo toàn checkpoint, receipt và run lịch sử. Mỗi lần chạy ghi vào đường dẫn mới. Chạy local, một model mỗi pha theo AGENTS.md. Dùng Tune cho ablation, train_clean nếu cần học tham số. Chỉ evaluator được đọc nhãn, video đích và timestamp chuẩn. Giữ Test và fresh_test niêm phong.

## 1. Sửa mẫu số gallery và tái lập bốn test lỗi

- [ ] Đối chiếu `_build_captions_stage1_ctx` trong `scripts/run_activitynet_videocomp_pipeline.py`. Với Tune và Valid-Confirm, đếm riêng số `video_item_ids` duy nhất trong các shard, số `gallery_video_ids` ActivityNet và số ID gallery có feature `full::<id>`. Mốc đã thấy lần lượt là **1.066 / 400 / 400** và **1.078 / 400 / 400**. Sửa README §5.2 và tiêu đề bảng §5 của báo cáo ablation 03/12. Phân biệt số câu, số video xếp hạng và số item trong kho. Bảo toàn các điểm số và receipt gốc.
- [ ] Chạy bốn node bên dưới trước khi sửa. Với mỗi lỗi, lưu nguyên nhân và chạy lại đúng node sau thay đổi.

```powershell
$cases = @(
  'tests/evaluation/test_split_lock.py::test_canonical_avc_pair_and_multitarget_connected_components'
  'tests/retrieval/test_bugfixes_phase7.py::test_bug6_search_request_rerank_with_relations_forwarded'
  'tests/sampling/test_keyframe_upgrades.py::test_offline_processor_pts_preservation_cli_compare_and_api_ts'
  'tests/timeline/test_extended_fixtures.py::test_audio_preroll_negative_origin'
)
& $py -B -m pytest -q @cases --tb=short
```

| Test | Điều cần xác minh và cách sửa |
|---|---|
| Split lock | `resolve_canonical_source_group` hiện nằm trong `src/videntra/evaluation/provenance.py`. Kiểm tra các caller trước khi sửa import cũ. Giữ assertion về hai cửa sổ cùng nguồn và nhóm liên thông nhiều target luôn cùng fold. |
| SearchResponse | Fixture hiện trả `MagicMock` cho `parser_status` và `query_graph`. Dùng stub có kiểu phù hợp với hợp đồng decomposer hoặc parser thật. Giữ assertion chuyển tiếp `rerank_with_relations` và kiểm tra response hợp lệ. |
| FFmpeg | Test gọi thẳng `ffmpeg`. Kiểm tra `Get-Command ffmpeg`, cách bộ fixture và CI tìm binary, rồi dùng executable đã kiểm chứng. Ghi phiên bản, chạy thật test có offset và xác nhận PTS qua CLI/API. Nếu máy thiếu binary, ghi rõ dependency môi trường và kết quả chưa kiểm được. |
| Audio preroll | Đối chiếu PTS đầu audio/video trong fixture với origin mà `src/videntra/timeline/maps.py` dùng. Nếu mux làm mất preroll thì sửa fixture. Nếu media có preroll nhưng mapping mất dấu thì sửa phép quy đổi. Kiểm tra cả −200.000 µs, trường hợp +350.000 µs trong `tests/timeline/test_maps.py` và round-trip serialize. |

**Nghiệm thu:** Hai bảng công bố đúng gallery. Bốn test thực sự chạy đạt trên môi trường có FFmpeg. Ghi riêng điều kiện môi trường còn thiếu nếu có. Dùng kết quả full suite hiện có **708 passed, 4 failed** làm mốc so sánh.

## 2. Đo khoảng cách giữa benchmark và truy vấn live

**Điểm sửa:** Tái sử dụng `scripts/benchmark_local_unified.py`, `_resolve_or_encode_mb_clauses` trong `src/videntra/retrieval/unified_pipeline.py` và `src/videntra/encoders/multibackbone_text.py`. Xem các cờ hiện có bằng `& $py scripts/benchmark_local_unified.py --help`. Chỉ bổ sung khả năng ép đường encoder trong harness nếu chưa có.

- [ ] Cố định query ID trên Tune, gallery, checkpoint, seed, VLM gate, ngưỡng tIoU và ngân sách frame. Ghi manifest hash, checkpoint hash, cấu hình, danh sách query ID và cache hit/miss cho mỗi lượt. Các đầu vào mệnh đề chuẩn chỉ gồm nội dung ngôn ngữ dùng ở phía truy vấn.
- [ ] Chạy A/B/C trên cùng mẫu. **A:** mệnh đề chuẩn + 3 backbone từ store. **B:** đúng các mệnh đề A + chỉ Sig400 qua encoder online. **C:** câu thô qua parser phục vụ + chỉ Sig400 online. Vô hiệu hóa lookup embedding có sẵn cho B/C trong harness. Nếu C rơi về nhánh dự phòng thì ghi đường thực tế và giữ câu đó trong mẫu số. A→B đo thay đổi đường encoder, B→C đo ảnh hưởng tách câu. Đối chiếu vector Sig400 offline/online trên cùng mệnh đề để phát hiện sai khác tiền xử lý.
- [ ] Thêm một nhóm truy vấn diễn đạt lại bằng tiếng Anh và tiếng Việt trên Tune để đo trải nghiệm thực. Gắn cặp với câu gốc, ghi số mẫu từng nhóm và báo cáo riêng. Chấm Video Hit@1, Full-Chain Hit@1 ở tIoU ≥ 0,5, kết quả theo K, lỗi thiếu/thừa sự kiện, p50/p95 và peak VRAM. Báo cáo ca cứu được, ca mới trượt và paired bootstrap CI 95% theo `source_group_id`.
- [ ] Nếu suy giảm chủ yếu ở B→C, chọn một kiểu lỗi parser phổ biến, viết regression test và sửa đúng đường live. Nếu tập trung ở A→B, kiểm tra parity Sig400 trước rồi thử từng thay đổi như giữ embedding của mệnh đề đã có với cơ chế xử lý backbone thiếu. Nếu hai phép so sánh chưa phân biệt được nguyên nhân, giữ cấu hình và bàn giao bảng chẩn đoán.

**Nghiệm thu:** Receipt xác nhận cùng query/gallery cho A/B/C, thể hiện số backbone thực dùng và đủ mọi query kể cả fallback. Mọi nâng cấp parser/encoder phải có kết quả đối chứng riêng.

## 3. Thử tinh chỉnh biên đúng một sự kiện thiếu đồng thuận

- [ ] Dùng `src/videntra/localization/vpg_transformer.py`, `scripts/diagnose_chain_buckets.py` và harness H2 tại `scripts/ablate_h2_span2d_decoding.py`. Mốc động cơ trên Tune 200 của v4 là **42/49** ca trượt đúng một sự kiện bị kéo quá dài. Ghi lại baseline của chính checkpoint chọn thử trước khi so sánh.
- [ ] Đóng băng parser, encoder, shortlist, checkpoint và các biên ban đầu. Ở mỗi query/video ứng viên, chọn tối đa một sự kiện bằng độ bất đồng giữa các seed dự đoán. Dùng các frame PTS từ dense128 quanh biên dự đoán, ghi số điểm thời gian thực sự có trong cửa sổ. Thiếu coverage thì giữ kết quả ban đầu. Ground truth chỉ dùng để chấm dự đoán đã đóng băng.
- [ ] Viết test RED trước cho bốn tình huống: tắt tính năng khôi phục đúng baseline, đồng thuận cao giữ nguyên chuỗi, thiếu frame giữ nguyên chuỗi, tinh chỉnh một sự kiện bảo toàn thứ tự và biên của các sự kiện khác. Chạy `& $py -B -m pytest -q tests/localization/test_vpg_transformer.py` sau sửa.
- [ ] So sánh bật/tắt trên Tune, theo dõi toàn bộ tập, K≥4, sự kiện <10 s (nhóm do evaluator tính), số ca cứu/hỏng, paired CI, p95 và peak VRAM. **Quy tắc đề xuất:** chỉ đưa một ứng viên sang Valid-Confirm khi net Full-Chain dương, nhóm K≥4 không giảm và vẫn phục vụ được trong 6 GiB. Chốt ngưỡng và ngân sách độ trễ trên Tune trước khi mở Valid-Confirm một lần. Nếu hiệu ứng chưa rõ, giữ Champion và công bố kết quả thử nghiệm.

## 4. Đo rồi xử lý hàng đợi SSE

- [ ] Gắn timing theo request tại `src/videntra/api/search.py` và `search_with_metadata()` trong `src/videntra/retrieval/unified_pipeline.py`. Tách thời gian chờ khóa, thời gian suy luận, thời gian client nhận `partial` (TTFR) và `final` (E2E). Với truy vấn chỉ có `final`, ghi kiểu kết quả đầu.
- [ ] Sau warm-up, chạy cùng tập query với tải **1, 2 và 4 request đồng thời**, lưu số lượt, thông tin cache, p50/p95 của từng pha và peak VRAM. Ghi cold start riêng. Đo bằng client đọc SSE qua HTTP thực trên RTX 3060; unit test chỉ xác nhận giao thức.
- [ ] Nếu chờ khóa chiếm phần lớn độ trễ ở tải cao, triển khai hàng đợi hữu hạn dùng chung cho hai endpoint phục vụ cùng pipeline, giới hạn một lượt inference tại một thời điểm. Với stream đã ngắt trước khi đến lượt, bỏ job và giải phóng slot. Khi đầy, trả mã quá tải được tài liệu hóa trước khi gửi SSE headers.
- [ ] Kiểm thử bằng pipeline giả có barrier để chủ động tạo tranh chấp: thứ tự partial/final, client hủy khi đang chờ, queue đầy, worker lỗi vẫn nhả slot, `request_id` không lẫn và endpoint thường vẫn hoạt động. Chạy `& $py -B -m pytest -q tests/api/ tests/retrieval/test_bugfixes_phase7.py`. Đo lại cùng workload và báo cáo cả request thành công, bị từ chối, bị hủy.

## Bàn giao sau triển khai

- [ ] Với mỗi thay đổi production, lưu lần test RED/GREEN và lệnh tái lập. Chạy `& $py -B -m pytest -q` trước commit. Chạy `git diff --check` và kiểm tra phạm vi staged.
- [ ] Cập nhật README và `benchmark/` cho thay đổi phương pháp hoặc phép đo, ghi tiến độ trong `docs/PROGRESS.md`. Chạy `graphify update` nếu có thay đổi cấu trúc code. Mỗi commit chỉ chứa thay đổi thuộc đầu việc đã xác minh.
- [ ] Báo cáo lại bốn mục: lỗi đã sửa và test, bảng A/B/C, kết quả grounding, số đo SSE. Mỗi bảng dẫn tới receipt, nêu mốc so sánh và quyết định giữ/thay cấu hình. Ghi rõ thử nghiệm nào chưa chạy và vì sao.
