# Kiểm tra Query Decomposer trên CPU, 30/12/2026

Mục tiêu là kiểm tra lỗi khi bật Transformers trên CPU. Các câu và chỉ mục đều là dữ liệu mô phỏng. Không có nhãn chuẩn để tính Hit@1 hay kết luận chất lượng tìm kiếm trên video thật.

## Thiết lập

- Windows, Ryzen 9 5900HX, Python 3.12, PyTorch 2.14.1+cu126 (CPU oneDNN), Transformers 5.22.1, Qwen2.5-1.5B-Instruct cục bộ. Đặt `CUDA_VISIBLE_DEVICES=-1`, 8 luồng, seed 42, batch 1, greedy, tối đa 96 token. Kiểm tra thiết bị và lớp đầu ra sau khi tải.
- Ở `7f24d0a`, so sánh INT8 mặc định của Transformers trong VIDENTRA với cùng model bỏ qua `_quantize_cpu_model`. Cho sinh đến EOS hoặc hết token, tách riêng thử nghiệm giới hạn 5 giây. Thử thêm INT8 theo kênh trên hai câu đầu cũng cho văn bản lạc đề.
- Đưa từng chuỗi sinh ra qua `AdaptiveQueryDecomposer` mới, tắt cache đĩa. Chạy `UnifiedMultimodalSearchPipeline.search` ở chế độ accurate, A5, top 5, không dịch, không lean VPG. Tạo 8 video giả lập, mỗi video gồm hai vector văn bản SigLIP 2 ở giây 2 và 8. Dùng FAISS IndexFlatIP 768 chiều và bản đệm 864 chiều. Không đọc video hoặc tập test niêm phong.

## So sánh khi cho model sinh đủ thời gian

| Truy vấn | Prompt | INT8 | FP32 tham chiếu | Thay đổi khi dùng FP32 |
|---|---|---|---|---|
| A woman peels an orange and then places the slices on a plate. | event-chunk-v1 | Luật | 2 sự kiện | Điểm đổi, thứ tự top 5 giữ nguyên |
| A man opens the door. He picks up a red bag and walks outside. | event-chunk-v1 | Luật | 3 sự kiện | Hạng 2 và 3 đổi chỗ |
| Một người đàn ông mở cửa rồi bước vào phòng và ngồi xuống ghế. | event-chunk-v1 | Luật | Luật | Như nhau |
| A boy rides a bicycle before he stops to pet a dog. | event-chunk-v1 | Luật | Luật | Như nhau |
| Lặp câu đầu | compact-v1 | Luật | Luật | Như nhau |

Ví dụ ở câu thứ hai, INT8 lặp ví dụ con chó trong prompt. Validator loại kết quả, luật gộp lấy túi và đi ra ngoài vào một mệnh đề. FP32 tách riêng hai hành động này. Hạng đầu giữ nguyên trong cả 5 lượt. Điểm xếp hạng không phải xác suất.

## Kiểm tra hồi quy

Bản sửa dùng FP32 khi bật Transformers trên CPU. Với giới hạn 120 giây, cả 5 chuỗi đầu ra khớp FP32 tham chiếu, cùng phương thức phân tích, các mệnh đề, top 5 và điểm làm tròn 6 chữ số thập phân. Một tiến trình kiểm tra dừng sau ba câu, hai câu cuối được chạy lại trong tiến trình mới.

Thử riêng câu đầu với cả hai prompt ở thời hạn CPU mặc định 5 giây. Cả hai phiên bản đều dùng luật và trả cùng top 5 vì chưa có JSON hợp lệ. FP32 có thể cần nhiều RAM và thời gian hơn. Không thay đổi thời hạn mặc định, đường CUDA, GGUF hoặc cache đóng băng.

Chạy `python -m pytest -q tests/query tests/retrieval/test_unified_pipeline.py`. Test tự động dùng model nhỏ với trọng số chênh lệch lớn và fixture phản hồi lạc đề. Các phép đo Qwen ở trên cần trọng số local và không chạy trong CI.
