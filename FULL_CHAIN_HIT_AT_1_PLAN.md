# Kế hoạch cải thiện Full-chain Hit@1 trên ActivityNet

**Ưu tiên trước mắt là sửa cách benchmark Phase C lưu kết quả, sau đó đo Grounder trên chuỗi từ 4 sự kiện.** Trên 200 truy vấn ActivityNet Captions thuộc `Tune`, pipeline tìm thấy video đúng trong top 20 cho 199 truy vấn, nhưng chỉ trả đúng toàn bộ chuỗi ở top 1 cho 37 truy vấn. Có 107 ca trượt thuộc nhóm từ 4 sự kiện. [Benchmark local](benchmark/local_unified_benchmark_results.json)

## Mốc đối chiếu ngày 28/11/2026

Cấu hình đối chiếu dùng Rules Sentence-Aligned, Grounder v2 và lưới tối đa 48 keyframe. Full-chain Hit@1 yêu cầu kết quả đầu tiên đúng video, mỗi `clause_id` có span đạt `tIoU ≥ 0,5` và các cặp sự kiện thỏa thứ tự mà evaluator kiểm tra. Given-Video chấm chuỗi trên video đúng. [Evaluator](src/videntra/evaluation/multievent_evaluator.py)

| Phép đo | Kết quả | Ý nghĩa cho kế hoạch |
|---|---:|---|
| Video Hit@1 / Recall@20 | 151/200 · 199/200 | Tập ứng viên thường đã chứa video đúng. |
| Full-chain Hit@1 / Given-Video Hit@1 | 37/200 · 50/200 | Ngay cả khi xét đúng video, 150 truy vấn còn trượt chuỗi. |
| Full-chain Hit@1 với 3 sự kiện | 30/86 (34,9%) | Mốc so sánh với chuỗi dài. |
| Full-chain Hit@1 với ≥4 sự kiện | 6/113 (5,3%) | Nhóm ưu tiên. Truy vấn còn lại có 2 sự kiện và đạt 1/1. |

## 1. Sửa lỗi ghi đè cửa sổ chính trong benchmark VLM

**Lỗi đã xác định trong code.** Một video có thể trả về cửa sổ chính cùng cửa sổ phụ `+multi_window`. Phase C dựng dictionary theo `video_id`, nên cửa sổ xuất hiện sau có thể thay điểm xếp hạng và ghi đè chuỗi bằng danh sách span rỗng. Chưa đo được số truy vấn bị ảnh hưởng. [Đoạn capture của benchmark](scripts/benchmark_local_unified.py) · [Đoạn tạo RankedMoment](src/videntra/retrieval/unified_pipeline.py)

- [ ] Chọn cùng cửa sổ đại diện mà pipeline dùng để xếp hạng video. Lấy score, span và khoảng thời gian đưa vào storyboard từ cùng cửa sổ đó. Giữ định danh cửa sổ để truy vết.
- [ ] Viết regression test cho một video có cửa sổ chính chứa span và cửa sổ phụ rỗng. Đảo thứ tự đầu vào và kiểm tra vẫn thu được đúng score, span và khoảng thời gian của cửa sổ chính.
- [ ] Chạy lại đúng 30 query ID của Phase C. Trước khi bật VLM, đối chiếu từng video, score và span với đầu ra trực tiếp của pipeline. Báo số truy vấn từng bị ghi đè và các chỉ số trước/sau rerank trên cùng 30 truy vấn. Ghi riêng latency tìm kiếm và latency của riêng reranker.

## 2. Xác định vì sao Grounder trượt chuỗi dài

**Khác biệt đã xác định giữa train và serving.** Đường train dùng ba backbone `pe_bigg`, `pe_l`, `sig400`. Đường local truyền một ma trận điểm vào khóa `sig400`. Feature extractor sao chép ma trận đầu tiên sang các kênh PE thiếu. Mức ảnh hưởng đến 107 ca trượt chuỗi dài vẫn cần đo. [Đường train](scripts/run_activitynet_grounder_upgrade.py) · [Đường serving](src/videntra/retrieval/unified_pipeline.py) · [Feature extractor](src/videntra/localization/span_grounder.py)

- [ ] Giữ nguyên truy vấn Rules, thứ tự clause, candidate pool, checkpoint, tham số DP và 48 vị trí PTS. Chạy cùng Grounder lần lượt với đầu vào local hiện tại và đầu vào đúng ba backbone lúc train. Kiểm tra revision của encoder, chuẩn hóa embedding và PTS từng frame trước khi tái sử dụng feature cache.
- [ ] Lưu prediction trước khi evaluator đọc nhãn. Với từng truy vấn, evaluator ghi có đúng video hay không, clause nào thiếu, clause nào trượt tIoU, và trường hợp mọi span đạt nhưng trượt thứ tự. Tách thêm các ca pipeline phải dùng fallback.
- [ ] Dùng **Given-Video Full-chain Hit@1 trên 113 truy vấn có ≥4 sự kiện** để đánh giá tác động riêng lên Grounder. Báo cả số ca được cứu, số ca mất và Full-chain Hit@1 đầu cuối trên đủ 200 truy vấn. Nếu hai cấu hình cùng trượt ở một clause, kiểm tra đường điểm theo thời gian và span mà DP chọn trước khi chỉnh trọng số.

## 3. Đo lợi ích thực tế của lưới 128 keyframe

Phép kiểm tra hình học dùng PTS thật và nhãn trong evaluator. Với lưới 48, **175/200** truy vấn có ít nhất một span đạt cho mỗi sự kiện khi xét riêng. Ghép theo ràng buộc DP còn **158/200** chuỗi khả thi. Với lưới 128, số chuỗi khả thi là **171/200**. Riêng nhóm ≥4 tăng từ **76/113 lên 87/113**. Các số này mô tả những chuỗi mà lưới *có thể* biểu diễn nếu chọn đúng span. [Nhật ký phép kiểm tra](docs/PROGRESS.md)

- [ ] Sau bước 2, cố định bộ feature, checkpoint và tham số DP. So sánh 48 với 128 trên cùng nguồn keyframe, lấy mẫu độc lập với nhãn. Dùng decoded PTS và giữ các video ít frame trong mẫu số.
- [ ] Báo thay đổi Given-Video và Full-chain đầu cuối, median/p95 latency và peak VRAM trên RTX 3060 Laptop 6 GB. Nếu khả năng biểu diễn tăng nhưng Hit@1 thực đo đứng yên, ưu tiên điều tra điểm span và đường đi DP trước khi tăng mật độ frame tiếp.

## 4. Tìm bước làm tụt hạng video đúng

Video Hit@1 lần lượt là **159/200 ở visual**, **152/200 trước rerank** và **151/200 ở đầu ra**. Chênh lệch ròng là 8 video. Số liệu tổng hợp chưa chỉ ra nhánh fusion nào gây tụt hạng hoặc có bao nhiêu truy vấn đồng thời được cứu ở chiều ngược lại. [Điểm theo từng stage](benchmark/local_unified_benchmark_results.json)

- [ ] Ghi thứ hạng và điểm thành phần theo query ID ở ba mốc. Đếm riêng các chuyển đổi đúng → sai và sai → đúng, rồi xác định nhánh làm đổi vị trí hai video đứng đầu.
- [ ] Trên cùng candidate pool và cùng event spans, chạy ablation nhánh có nhiều ca tụt nhất. Đánh giá đồng thời Video Hit@1 và Full-chain Hit@1 để biết việc đổi thứ tự có đưa một chuỗi đúng lên đầu hay không.

## 5. Đánh giá riêng Qwen chunking và Qwen-VL reranking

Trên 200 truy vấn, Qwen chunking đưa Video Hit@1 từ **151 lên 153**, còn Full-chain Hit@1 từ **37 xuống 34**. Trên 30 truy vấn Phase C, Qwen-VL đưa video đúng top 1 từ **21 lên 26** và chuỗi đúng từ **2 lên 3** theo phép đo trước khi sửa capture. Reranker tái sử dụng span đã tính. [Bảng đối chiếu](benchmark/local_unified_benchmark_results.md)

- [ ] Với Qwen chunking, so từng truy vấn thắng/thua so với Rules. Kiểm tra sự tương ứng giữa câu gốc, nội dung clause và thứ tự clause, kể cả khi hai cách tách trả cùng số sự kiện.
- [ ] Với Qwen-VL, dùng kết quả đã sửa ở bước 1, giữ cố định span của mỗi video và đếm số lần rerank đưa **video có đủ chuỗi đúng** lên đầu. Giữ riêng kết quả slice 30 và kết quả tập 200 khi báo cáo.

## Điều kiện chọn cấu hình

Thực hiện các phép so sánh trên `Tune` với cùng query ID và mẫu số. Lưu predictions, cấu hình, revision, danh sách PTS và telemetry theo từng run để tái lập. Chỉ evaluator dùng gold video ID và timestamp để chấm hoặc kiểm tra giới hạn hình học. Chạy local, tuần tự một model mỗi pha trên RTX 3060, ưu tiên feature đã có và cấp thư mục đầu ra riêng cho mỗi run.

Chọn ứng viên theo Full-chain Hit@1 đầu cuối, đối chiếu Given-Video trên nhóm ≥4 để giải thích nguồn cải thiện. Báo chênh lệch ghép cặp và khoảng tin cậy bootstrap theo `source_group_id`. Chốt cấu hình trên `Tune`, kiểm chứng độc lập trên `Valid-Confirm` và áp dụng cổng khóa Champion của dự án trước benchmark cuối trên `Test`. [Hàm bootstrap và evaluator](src/videntra/evaluation/multievent_evaluator.py)
