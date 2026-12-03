# Kế hoạch Antigravity · Sửa đường truyền sự kiện, kiểm tra hủy SSE và đánh giá lại grounding

**Người thực hiện:** Antigravity, dùng `executing-plans` theo từng mục. **Mốc review:** `8a6902f`; kết quả và bằng chứng ở [nhật ký](../PROGRESS.md), kết quả lịch sử ở [báo cáo 03/12](../../benchmark/review_followup_20261203.md). Kế hoạch này tiếp nối [lượt triển khai trước](antigravity_videntra_review_followup.md).

**Đích bàn giao:** Bốn lỗi có regression test qua đường chạy thật, một bộ receipt A/B/C đáng tin trên Tune và ba thử nghiệm theo thứ tự dưới đây. Mỗi thử nghiệm phải có kết quả và quyết định, kể cả khi hiệu quả âm. Giữ Champion `vpg_sota_v3_span2d` trong suốt phép so sánh.

## Chuẩn bị

- [ ] Từ root repo, đọc [AGENTS.md](../../AGENTS.md), 50–100 dòng đầu nhật ký, kiểm tra HEAD và working tree. Hai file Markdown đã bị xóa trong working tree từ trước; giữ nguyên trạng thái của người dùng. Mốc kiểm thử trước thay đổi là 719 passed, 3 warnings.
- [ ] Chạy local trên RTX 3060 Laptop 6 GB, 32 GB RAM. Giữ nguyên split theo `source_group_id`. Inference chỉ nhận query, đặc trưng gallery và tín hiệu mô hình. Mọi video ID đích, biên và quan hệ lấy từ annotation chỉ được dùng ở evaluator. Câu tách chuẩn trong A/B là **đầu vào ngôn ngữ có kiểm soát**; C nhận câu thô. Dùng một model mỗi pha, ghi cấu hình, peak VRAM và cách tính latency.
- [ ] Tạo thư mục output mới cho mỗi lượt. Các lệnh bên dưới dùng PowerShell với hai biến sau. Khi chạy lại, tạo run mới rồi đối chiếu hash input giữa các lượt.

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = Join-Path 'work/experiments' ('antigravity_review_' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
```

## Giai đoạn 1 · Sửa bốn vấn đề

### 1. Một danh sách sự kiện từ parser đến grounder

- [ ] Trong `tests/retrieval/test_unified_pipeline.py`, dùng decomposer trả mệnh đề cố tình khác cách tách bằng luật. Gọi `search_with_metadata()` với spy ở ranh giới grounder. Test RED cho cả `canonical_clauses` và `fallback`. Kiểm tra ID, nội dung, thứ tự, quan hệ và backbone thực nhận. Thêm ca có cùng K nhưng ghép sai nội dung và ca rơi về đường dự phòng.
- [ ] Sửa `src/videntra/retrieval/unified_pipeline.py` để tạo event chain từ plan đã chọn một lần rồi dùng nhất quán cho shortlist, grounder và diagnostics. Giữ xử lý câu đơn, OCR/ASR, bộ lọc và công khai lý do nếu thiếu feature hoặc chuyển đường. Hoàn tất ánh xạ quan hệ theo mục 2 trước khi bật đường mới cho fallback.
- [ ] Trong `scripts/eval_live_query_gap.py`, lấy số liệu từ diagnostics của **chính lần tìm kiếm vừa chạy**. Mỗi query lưu clause và quan hệ thực dùng, nguồn embedding, backbone, đường fallback và span dự đoán theo ID. Nếu grounder không chạy thì ghi rõ. Chạy `& $py -B -m pytest -q tests/retrieval/test_unified_pipeline.py`.

### 2. Giữ đúng nghĩa và chiều của liên từ

- [ ] Viết test tham số hóa EN/VI trong `tests/query/test_llm_decomposer.py`, gồm LLM timeout, rule fallback và đường parse thành công. Dùng các câu có kết quả đối chiếu rõ: “A trong khi B, rồi C”, “A sau khi B”, “sau khi B, A”, “A rồi B”. Với câu đầu, đòi A và B đồng thời; mệnh đề C giữ quan hệ được câu nêu. Hai cách diễn đạt “sau khi” phải thống nhất B xảy ra trước A. Thêm câu có phủ định và OCR để bảo vệ predicate cũ.
- [ ] Sửa `src/videntra/query/llm.py` và tái sử dụng `src/videntra/query/rules.py`. Giữ connector và vai trò hai đầu khi tạo `QueryGraph`. Bảo toàn source span, polarity, logic và quan hệ chưa rõ. Ở grounder dùng vocabulary hiện có `start/before/after/simultaneous`; quan hệ chưa rõ cần đường xử lý rõ ràng để tránh rơi ngầm vào ID của `before`. Giữ graph đầy đủ cho cạnh ngoài cặp liền kề.
- [ ] Kiểm tra kết quả sau bước PAVA/order projection ở `src/videntra/localization/vpg_transformer.py` cho cả sự kiện chồng lấn và thứ tự kể ngược. Dùng timestamp fixture để chứng minh decoder không đảo kết quả đúng. Chạy `& $py -B -m pytest -q tests/query/test_llm_decomposer.py tests/localization/test_vpg_transformer.py tests/retrieval/test_unified_pipeline.py`.

### 3. Hủy được request SSE trước khi đến lượt

- [ ] Bổ sung test HTTP loopback chạy Uvicorn + pipeline giả có barrier trong `tests/api/test_sse_queue.py`. Giữ request A trong inference, đưa B vào queue, chờ B nhận SSE headers rồi đóng socket B trước event đầu. Khi A còn bị chặn, đợi có timeout hữu hạn và xác nhận `pending_count == 0`. Sau khi nhả A, gửi C và xác nhận pipeline chỉ chạy A, C. Chạy test trên code cũ để tái hiện B vẫn chạy.
- [ ] Trong `src/videntra/api/search.py`, để luồng trả SSE nhận biết tín hiệu client ngắt cả khi chưa có event. Tránh để `event_queue.get()` chặn việc phát hiện disconnect. Xử lý cuộc đua giữa cancel và cấp slot: bỏ job còn chờ, job đã vào inference giữ slot đến khi worker thoát; giải phóng đúng một lần.
- [ ] Chạy `& $py -B -m pytest -q tests/api/test_sse_queue.py tests/api/test_unified_parity.py`. Kiểm tra cả 429 trước headers, worker lỗi, thứ tự partial/final, hai endpoint dùng chung queue và không lẫn request ID.

### 4. Bảo toàn receipt và nhận diện đúng baseline SSE

- [ ] Sửa `scripts/benchmark_sse_concurrency.py`: mặc định sinh output riêng, từ chối đích đã tồn tại **trước khi nạp model**, và dùng cơ chế tạo file độc quyền để hai tiến trình không ghi đè nhau. Áp dụng cùng nguyên tắc cho các harness A/B/C và grounding dùng trong lượt này. Test bằng thư mục tạm: chạy hai lượt, thử đích có sẵn và xác nhận byte/hash receipt cũ không đổi.
- [ ] Ghi commit, trạng thái working tree, phiên bản harness, chế độ queue thực tế, giới hạn active/pending, cache và workload vào receipt. Baseline lịch sử chỉ được dùng với provenance xác minh được. Nếu cần đo mới, dùng worktree cô lập ở bản trước khi thêm queue (`61dda64`) và chạy cùng client/workload; ghi revision client riêng vì script benchmark xuất hiện sau commit này. Nếu chưa tái lập được môi trường, ghi kết quả hiện tại là queued và ghi rõ giới hạn đối chứng.
- [ ] Sau các test tải nhẹ, chạy lại SSE 1/2/4 và ca quá tải/hủy bằng `& $py -B scripts/benchmark_sse_concurrency.py --max-pending 8 --test-overload-cancel --out-json (Join-Path $run 'sse_queued.json')`. Báo số request, số bị hủy trước inference, 429, p50/p95 TTFR/E2E, thời gian chờ và VRAM. Với 8 câu mỗi mức tải, ghi cỡ mẫu bên cạnh p95.

## Giai đoạn 2 · Chạy lại A/B/C sau bốn bản sửa

| Lượt | Đầu vào thực đến grounder | Biến cần kiểm soát |
|---|---|---|
| A | Mệnh đề chuẩn + embedding của đủ PE-bigG, PE-L và Sig400 | Dùng cùng clause ID, text, quan hệ và thứ tự như B. Kiểm tra coverage trước khi chạy. |
| B | Cùng mệnh đề/quan hệ với A + chỉ Sig400 online | Ép qua encoder online, ghi parity Sig400 với store. |
| C | Câu thô → parser serving → Sig400 online | Cùng encoder, cache policy và gallery với B; lấy event chain thực sau parser. |
| EN/VI | Hai cách diễn đạt của cùng 18 query ID qua đường C | Giữ kết quả gốc trên đúng 18 ID để so cặp. Kiểm tra tương đương nghĩa trước khi diễn giải. |

- [ ] Đối chiếu đúng 200 query ID và gallery/index cục bộ của receipt cũ; ghi riêng số video được xếp hạng và số item trong feature store. Khóa seed, checkpoint, cấu hình 48f/dense128, VLM off, cache và môi trường. Ghi hash theo manifest, query ID, gallery, weights và cấu hình.
- [ ] Chạy smoke nhỏ kiểm tra trace rồi chạy đủ: `& $py -B scripts/eval_live_query_gap.py --max-queries 200 --out-json (Join-Path $run 'live_gap.json')`. Nếu A thiếu một embedding, tìm nguyên nhân mapping hoặc tạo đúng vector từ text bằng encoder đã pin nếu khả thi. Nếu vẫn thiếu, báo kết quả vận hành đủ 200 gồm fallback **và** kết quả paired trên giao các query thỏa A/B/C; ghi mẫu số và lý do từng ca. Tuyệt đối tránh gắn nhãn 3-backbone cho đường chỉ dùng Sig400.
- [ ] Xuất bảng Video Hit@1, Full-Chain Hit@1 (tIoU ≥ 0,5), per-event, K≥4, sai nội dung dù đúng K, lỗi quan hệ, fallback, latency p50/p95 và peak VRAM cho từng lượt. Chú thích thời gian parse + inference ghép từ hai pha nếu đo tuần tự. Tính A→B, B→C với rescued/lost và paired bootstrap CI 95% theo source group. Đối chiếu trace A=B ở đầu vào văn bản, B=C ở cấu hình encoder. Lưu dự đoán và ứng viên đoạn đủ để replay offline. Mốc 55/55/52 cũ dùng để truy vết, không phải target buộc phải đạt.

## Giai đoạn 3 · Thử ba phương pháp trên Tune theo đúng thứ tự

### Thử nghiệm 1 — Chấm cả chuỗi theo quan hệ có hướng

- [ ] Dựa trên ý tưởng tìm kiếm có cấu trúc của [CoMET-Agent](https://arxiv.org/abs/2606.15320). Tái dùng bộ xác minh quan hệ hoặc decoder hiện có nơi phù hợp. Với shortlist cố định, giữ một tập nhỏ các lựa chọn biên mà mô hình đã dự đoán cho mỗi sự kiện. Cùng các lựa chọn đó, chạy **off/on** cho đúng một thay đổi: thêm điểm tương thích giữa các span theo cạnh của QueryGraph. Cho phép overlap với `simultaneous`, giữ hướng của `before/after`, bỏ qua cạnh thiếu bằng chứng. Snapshot các ứng viên trước khi giải mã để hai lượt thực sự giống nhau.
- [ ] Đánh giá trên Tune 200 theo đường C đã sửa và nhóm K≥4. Báo thêm số query có cạnh đồng thời/đảo chiều, độ phủ ứng viên, lỗi vi phạm quan hệ trước/sau, net Full-Chain, CI và chi phí. Nếu Tune thiếu loại quan hệ, dùng fixture và các câu EN/VI đã duyệt để chẩn đoán chức năng, ghi rõ mẫu số cho từng kết luận. Giữ kết quả off/on để dùng ở bước 2.

### Thử nghiệm 2 — Đo nhất quán của câu gốc, diễn đạt lại EN và VI

- [ ] Áp dụng phép thử [Rephrased Grounding](https://openaccess.thecvf.com/content/CVPR2025/papers/Jung_On_the_Consistency_of_Video_Large_Language_Models_in_Temporal_CVPR_2025_paper.pdf) cho 18 bộ ba câu đã có. Kiểm tra bằng nội dung văn bản xem bản dịch có giữ tác nhân, hành động, phủ định và quan hệ; ghi các cặp mơ hồ hoặc mất sự kiện, giữ số lượng theo từng loại. Xác lập mapping sự kiện giữa ba câu trước khi xem dự đoán.
- [ ] Với baseline và biến thể bước 1, đo tỷ lệ cùng video Top-1, độ đúng cạnh quan hệ và tIoU giữa các span tương ứng khi cùng video. Công bố riêng trường hợp khác video, thiếu/thừa sự kiện và số cặp có thể so span; đo thêm Full-Chain so nhãn bằng evaluator để nhận diện trường hợp nhất quán nhưng cùng sai. Báo riêng EN và VI, đếm từng ca với mẫu nhỏ. Đây là phép đánh giá, không phải một model để thăng hạng.

### Thử nghiệm 3 — Tinh chỉnh biên bằng độ giống giữa các frame

- [ ] Thử trên Tune 400 theo [phương pháp frame neo, CVPR Workshops 2026](https://openaccess.thecvf.com/content/CVPR2026W/GRAIL-V/papers/Banditakkarakul_Towards_Robust_Zero-Shot_Video_Temporal_Grounding_CVPRW_2026_paper.pdf). Tái sử dụng `scripts/ablate_single_event_boundary_refine.py` và dense128. Giữ Champion, sự kiện được chọn, cửa sổ PTS, frame neo do clause chọn, quy tắc mở biên, blending và ranking policy giống nhau. Chỉ thay chuỗi điểm dùng để mở biên quanh neo từ cosine clause–frame sang cosine frame neo–frame. Dùng frame gốc và PTS; không dùng nhãn để chọn neo.
- [ ] Chạy ba nhánh trên cùng truy vấn: Champion không refine, refine clause–frame, refine frame–frame. Giữ baseline này độc lập với thử nghiệm 1 để quy được hiệu ứng. Test riêng trường hợp thiếu dense128, điểm phẳng, neo ở đầu/cuối video và chuỗi có overlap. Báo Full-Chain, Given-Video, K≥4, sự kiện <10 s, độ phủ cửa sổ, rescued/lost, paired CI, p95 và VRAM. Ghi kết quả dù cả hai biến thể đều thua Champion.

## Điều kiện bàn giao

- [ ] Thực hiện cả ba thử nghiệm theo thứ tự trên dù một ý tưởng cho kết quả âm; chỉ bỏ qua phần thực sự thiếu input và ghi rõ bằng chứng. Dùng đường off của từng thử nghiệm làm đối chứng. Chỉ cân nhắc một ứng viên khi net Full-Chain trên Tune dương, K≥4 không giảm và nằm trong ngân sách đã khóa trước khi xem kết quả. Báo độ bất định nếu CI chứa 0. Chốt trước cấu hình và chỉ chạy Valid-Confirm một lần cho ứng viên đủ điều kiện. Giữ Test và fresh_test niêm phong.
- [ ] Chạy full `& $py -B -m pytest -q` trước khi commit, ghi số test và lệnh. Cập nhật README, báo cáo + JSON gọn trong `benchmark/` và `docs/PROGRESS.md`; giữ receipt chi tiết ở work, kiểm tra `git diff --check` và staged paths. Bàn giao bảng bốn regression, A/B/C mới, ba kết quả nghiên cứu, quyết định về Champion, commit và đường dẫn từng receipt.
