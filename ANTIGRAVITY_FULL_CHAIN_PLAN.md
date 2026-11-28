# Kế hoạch sửa Full-chain Hit@1 cho VIDENTRA

**Giao cho Antigravity · 28/11/2026 · ActivityNet Captions, Rules + Grounder v3, local RTX 3060 Laptop 6 GB.**

**Bắt đầu bằng bước 0 và 1.** Câu hỏi đầu tiên là trong 121 ca đã tìm đúng video nhưng trượt chuỗi, có bao nhiêu ca thiếu một span tốt và bao nhiêu ca đã có đủ span tốt nhưng bộ giải chọn sai. Kết quả này quyết định nhánh sửa tiếp theo. Mỗi lần chỉ thay một thành phần để biết thay đổi nào thực sự cứu được truy vấn.

## 0. Tái lập mốc đối chứng

| Phương pháp | Đúng video top 1 | Full-chain top 1 | Given-Video | Chuỗi 3 sự kiện | Chuỗi ≥4 sự kiện |
|---|---:|---:|---:|---:|---:|
| Rules + Grounder v3 + K-Scaled DP, 200 truy vấn Tune đã index | 160/200 | 39/200 | 47/200 | 32/86 | 6/113 |

Nguồn đối chiếu là [benchmark JSON](benchmark/local_unified_benchmark_results.json), mục lịch sử `activitynet_rules_grounder_v2`, và [bảng ghi tên cấu hình thực chạy](benchmark/local_unified_benchmark_results.md). Truy vấn 2 sự kiện còn lại đạt 1/1. Có 40 ca sai video và 121 ca đúng video nhưng trượt chuỗi. Given-Video là phép chấm riêng. Run 400 truy vấn và slice VLM 30 truy vấn có mẫu số khác.

1. Đọc `AGENTS.md` và phần đầu `docs/PROGRESS.md`. Kiểm tra working tree vì bản v3 có thể gồm thay đổi chưa commit. Ghi commit, hash các file nguồn thực chạy, checkpoint, cấu hình, manifest Tune, index và feature shards vào receipt. Đối chiếu checkpoint thực được loader chọn.
2. Tạo thư mục mới dưới `work/experiments/` cho mỗi run. Dùng đường Rules của [benchmark local](scripts/benchmark_local_unified.py), gồm cả `select_representative_moments_by_video`. Ghi thứ hạng video, chuỗi top 1, PTS/ordinal và query ID cho đủ 200 truy vấn. Dùng input của inference gồm query text và corpus. Evaluator mới join nhãn sau khi lưu dự đoán. Ở vòng này chỉ mở Tune.
3. Kiểm tra các tử số ở bảng và so sánh predictions từng query nếu có capture cùng phiên bản. Nếu lệch, đối chiếu lần lượt tập query, checkpoint được nạp, cấu hình DP, backbone thực dùng và moment đại diện trước khi tính delta. File `preds_rules_m48.json` cũ cần xác minh provenance trước khi tái sử dụng.

## 1. Xác định từng nguyên nhân trên 121 chuỗi trượt

**Điểm gắn trace.** Dùng [JointMultiEventGrounder.predict_emissions](src/videntra/localization/span_grounder.py), đường giải [localize_soft_overlap_segment_dp](src/videntra/retrieval/alignment.py) và [evaluator đa sự kiện](src/videntra/evaluation/multievent_evaluator.py). Thêm chế độ chẩn đoán tắt mặc định. Thu trace cho video do serving xếp top 1 ở **cả 200 query** rồi mới lọc ở evaluator. Kiểm tra đầu ra top 1 giống nhau khi bật/tắt trace.

1. Với mỗi clause, lưu span DP đã chọn và 5 span hữu hạn điểm cao nhất từ emission trước DP. Để tránh năm biến thể gần trùng, chọn theo điểm giảm dần, bỏ span có tIoU > 0,8 với span đã giữ; hòa điểm thì sắp theo ordinal đầu, sau đó ordinal cuối. Đây là quy ước chẩn đoán đề xuất. Lưu cả PTS, ordinal, `clause_id`, điểm, backend thực dùng, số span giữ được và lý do nếu rơi sang fallback. Lưu span DP riêng vì nghiệm tốt nhất của cả chuỗi có thể nằm ngoài top 5 của một clause.
2. Evaluator đếm số sự kiện trượt trên mỗi chuỗi (0, 1, ≥2), kể cả thiếu `clause_id`. Kiểm riêng lỗi thứ tự dù tất cả span đạt tIoU. Với các span sai có đối ứng, ghi tIoU, sai lệch đầu/cuối theo giây và tỉ số độ dài dự đoán/nhãn. Báo riêng K=3 và K≥4, kèm mẫu số đúng video top 1 của từng nhóm.
3. Phân loại mỗi ca đúng video nhưng trượt chuỗi đúng một lần theo thứ tự trong bảng. Với các ca có đủ đề xuất, dùng **hợp của top 5 và span DP đã chọn** cho mỗi clause. Chỉ evaluator được dùng nhãn để tìm đường khả thi. Kiểm đường tìm được bằng chính quy tắc tIoU và `strict_order_pairs` hiện hành; tái sử dụng các ràng buộc cứng và cấu hình thực của solver khi xét nhóm C/D.

| Nhóm | Dấu hiệu để ghi nhận | Việc tiếp theo |
|---|---|---|
| A. Thiếu đầu ra | Thiếu clause, trace hoặc chuỗi vì đi qua fallback | Sửa đường truyền dữ liệu theo bước 2, chạy lại parity |
| B. Thiếu span đạt | Ít nhất một clause không có đề xuất đạt tIoU ≥ 0,5 trong tập vừa lưu | Kiểm tra backbone ở bước 2, sau đó lưới và biên ở bước 3 |
| C. Không ghép được | Mỗi clause có span đạt nhưng không có chuỗi qua evaluator, hoặc có chuỗi qua evaluator nhưng solver cấm | Tách riêng hai số đếm. Với trường hợp đầu, xem lại độ đa dạng đề xuất. Với trường hợp sau, làm bước 4a |
| D. Chọn sai chuỗi | Có đường qua cả evaluator lẫn ràng buộc solver nhưng chuỗi serving trượt | Kiểm tra mục tiêu chấm điểm ở bước 4b |

**Điều kiện nghiệm thu.** A+B+C+D = 121 khi đã tái lập baseline. Lấy một ví dụ đã ẩn nhãn khỏi input cho mỗi nhóm có dữ liệu. Trước khi kết luận nhóm B cần train, thử lại trên toàn bộ span hữu hạn của lưới cho các query nhóm B ở evaluator. Nếu lưới có span đạt, lỗi thuộc thứ hạng đề xuất hoặc bước lọc top 5. Nếu cả lưới cũng thiếu span đạt cho một clause, ưu tiên tăng độ phân giải hoặc sửa cách dựng biên.

## 2. Sửa fallback backbone và lệch feature giữa train và serving

**Hành vi đã thấy trong code.** Trong [UnifiedMultimodalSearchPipeline](src/videntra/retrieval/unified_pipeline.py), `_localize_with_grounder_v2` chỉ dùng shard ba backbone khi mọi clause tra được text vector. Một clause không tra được có thể đưa toàn bộ query–video về nhánh local một backbone. Tần suất và tác động trên baseline v3 cần đo. Khi `multibackbone_features_dir` chưa cấu hình, ghi nhận rõ đó là chế độ local một backbone.

1. Thêm telemetry tại điểm chọn backend. Phân biệt tắt bằng config, thiếu shard video, thiếu text vector của clause, thiếu frame, lỗi inference và chạy thành công. Đếm theo query–video, đồng thời báo độ phủ riêng cho video top 1.
2. Nếu lỗi do cache text, chuẩn hóa và version hóa cache key theo query text, encoder, processor và revision. Encode clause bị thiếu bằng đúng text encoder tương ứng nếu asset local sẵn có. Nếu thiếu asset, đi theo fallback đã khai báo và ghi lý do. Mỗi text vector phải khớp backbone của frame vector; không thay clause lạ bằng vector ở dòng 0. Giữ nguyên query và thứ tự clause.
3. Nếu serving thường chỉ có một backbone, dùng `train_clean` để huấn luyện đối chứng trên đúng feature local, kiểm tra tên encoder thực, kích thước, normalization và PTS. So checkpoint này với v3 tại cùng lưới, cùng rank video và cùng feature runtime. Chỉ đánh giá nhánh ba backbone trên cùng tập query; báo thêm số ca có đủ feature ở cả hai nhánh.
4. Test tối thiểu gồm tất cả clause hit cache, một clause miss, video thiếu shard và hai chuỗi cùng text nhưng khác encoder revision. Xác minh fallback trả đúng số clause, đúng thứ tự và có lý do. Test thêm đường benchmark để query mới không được âm thầm ghép với clause gần giống trong vocab.

## 3. Sửa lỗi độ phân giải và tinh chỉnh biên

**Hành vi đã thấy trong code.** Trong [CrossEventSpanNet.predict_maps](src/videntra/localization/span_grounder.py), khi số mốc khác `base_m`, nhánh neural đưa feature về `base_m`, chạy mạng rồi nội suy score map. Ở nhánh shard ba backbone, serving dùng PTS có sẵn trong shard; đổi riêng `grounder_v2_grid_m` chưa chứng minh nhánh này đã nhận 128 mốc.

1. Trên cùng video và rank, ghi số mốc khả dụng, số mốc thật đưa vào mạng, kích thước score map và độ phủ dense shard. Dùng cùng nguồn PTS để rút 48 mốc từ lưới tối đa 128. Đánh dấu video ít mốc; không đếm điểm nội suy như frame được quan sát.
2. So ba cấu hình theo cặp: 48 mốc với hành vi hiện tại; tối đa 128 mốc với nội suy hiện tại; cùng đầu vào tối đa 128 mốc với neural head chấm trực tiếp. Dùng lại `_resolve_span_geometry` và `forward_batch`; kiểm tra cả `predict_maps` và `predict_maps_batch`, mask tam giác, thứ tự trục của pair bonus. Giữ nguyên checkpoint, LightGBM, trọng số fusion và DP. Ở `M=base_m` đối chiếu điểm trong sai số số học và đường giải với đường cũ.
3. Nếu nhóm B chủ yếu có span trượt sát ngưỡng vì biên sai, thử **tinh chỉnh cục bộ** trên cấu hình vừa chọn. Quanh từng đầu/cuối của span dự đoán, lấy các PTS lân cận từ ledger dày, chấm các cặp biên hợp lệ, giữ cả span ban đầu và giải lại cả chuỗi. Chỉ thêm head học offset nếu phép thử này cho thấy lưới chi tiết có đường đúng nhưng scorer hiện tại bỏ sót. Huấn luyện head bằng `train_clean`.
4. Test PTS không đều, video ngắn hơn 48 mốc, biên đầu/cuối video, span một mốc và trường hợp không đủ mốc. Kiểm tra ordinal theo presentation order, `0 ≤ start ≤ end ≤ duration`. Đo latency median/p95 và VRAM thực trên RTX 3060; chạy từng pha, batch size 1.

## 4. Sửa ràng buộc DP hoặc cách chấm chuỗi theo kết quả chẩn đoán

**4a · Solver loại đường hợp lệ.** Trong [hàm _solve_pairwise_soft_dp](src/videntra/retrieval/alignment.py), tái hiện một ca nhóm C bằng tensor nhỏ. Liệt kê các đường trên lưới nhỏ và so đường tốt nhất với nghiệm DP dùng đúng các hệ số gap, overlap, edge và pair bonus. Nếu lệch optimum, sửa recurrence/backpointer và thêm regression test. Nếu solver đạt đúng optimum nhưng một ràng buộc cứng chặn đường qua evaluator, thử riêng điều kiện overlap theo K hoặc end-order trên Tune. Giữ điều kiện thứ tự do truy vấn yêu cầu; dùng cặp thứ tự từ nhãn chỉ tại evaluator.

**4b · Scorer ưu tiên nhầm chuỗi.** Với nhóm D, tính lại điểm đường serving và đường khả thi trên cùng emission, transition và penalties. Nếu đường mà solver chọn có điểm thấp hơn, quay lại 4a. Nếu solver chọn đúng đường có điểm cao hơn nhưng chuỗi đó trượt, thử thêm loss xếp hạng chuỗi trong [trainer Grounder](scripts/train_grounder_v3_local.py). Trên `train_clean`, dùng một chuỗi dương đạt điều kiện và một chuỗi âm khó chỉ sai một sự kiện (lệch biên hoặc nhầm lần lặp). Tái dùng điểm emission/transition mà inference dùng; thêm margin loss vào loss v3. Bỏ mẫu không có cặp hợp lệ, báo số mẫu dùng được. So với cùng backbone, grid và seed; có đối chứng trọng số loss mới bằng 0. Tách riêng chạy train, sweep Tune và xác nhận để trainer cũ không tự mở Valid-Confirm trong lúc còn thử nghiệm.

## 5. Chọn kết quả và bàn giao

- **Trên Tune:** chạy ablation với thứ hạng video cố định trước, sau đó chạy lại qua entry point unified với reranking thực. Báo số hit/mẫu số, Full-chain Hit@1 toàn tập và theo K, Video Hit@1, Given-Video, Per-Event, số query được cứu/bị mất, CI95 ghép cặp theo `source_group_id`, latency và peak VRAM. Phân biệt rõ số chẩn đoán có dùng nhãn ở evaluator với kết quả serving.
- **Quy tắc đề xuất để chọn:** ứng viên phải tăng số chuỗi đúng toàn tập và ở K≥4 trên Tune. Nếu K=3 lùi, ghi rõ số ca mất và nguyên nhân trước khi chọn. Công bố khoảng bất định kể cả khi chứa 0. Đóng băng checkpoint, config và danh sách ablation trước đúng một lượt xác nhận ứng viên trên Valid-Confirm. Nếu xác nhận thất bại, giữ Champion cũ và ghi kết quả. Test và fresh_test nằm ngoài công việc này.
- **Đầu ra:** receipt có commands tái lập, hash input/checkpoint, file dự đoán, bảng A–D và bảng đối chứng theo cặp trong thư mục run mới. Lưu cả thất bại/OOM. Khi thay đổi pipeline hoặc có benchmark mới, cập nhật `benchmark/`, `README.md` và `docs/PROGRESS.md` theo AGENTS.md. Bảo toàn checkpoint và run hiện có.

Chạy các test liên quan sau từng sửa đổi từ thư mục gốc. Bổ sung ca regression tương ứng vào module cùng chức năng. Chạy toàn bộ suite trước khi khóa thay đổi code.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/evaluation/test_multievent_evaluator.py tests/evaluation/test_vlm_capture_representative.py
.\.venv\Scripts\python.exe -m pytest -q tests/localization/test_span_grounder.py
.\.venv\Scripts\python.exe -m pytest -q tests/retrieval/test_multievent_chain.py tests/retrieval/test_full_chain_upgrades.py
```

**Bàn giao đầu tiên:** bảng A–D cho 121 ca, bảng riêng cho K≥4 và một quyết định có số liệu về nhánh nên sửa trước. Sau đó thực hiện nhánh được chọn và báo delta so với 39/200. Các phương án trong kế hoạch chưa có mức cải thiện đo được trên v3.
