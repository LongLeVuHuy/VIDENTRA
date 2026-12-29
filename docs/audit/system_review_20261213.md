# Đánh giá VIDENTRA trên hệ thống cục bộ · 13/12/2026

**Kết luận.** Khi được phép tra kho embedding, hệ thống chọn đúng video cho 183/200 câu nhưng chỉ định vị đúng cả chuỗi cho 58 câu. Trong 142 câu thất bại, **125 câu (88,0%) đã tìm đúng video**. Ưu tiên tìm lại vị trí sự kiện và sửa lỗi hợp đồng đầu vào trước khi tăng kích thước mô hình truy hồi.

[Receipt tổng hợp](../../benchmark/system_audit_20261213.json) · [Mã chạy lại](../../benchmark/audit_tune.py) · [28 ca tự sinh](../../tests/test_system_audit.py) · [Phản hồi API tóm tắt](../../benchmark/system_smoke_20261213.json)

## 1. Đo trên Tune, không mở Valid-Confirm, Test hoặc fresh_test

Hai lượt dùng cùng 200 câu ActivityNet Captions, 200 `source_group_id`, 869 sự kiện, gallery 220 video gồm 200 ActivityNet và 20 YouCook2. Danh sách câu lấy theo **khóa query** của lượt Tune 200 đã lưu ngày 03/12, không chọn theo kết quả đúng/sai. Search chỉ nhận văn bản cùng cấu hình, không nhận ID video hay timestamp đích. Evaluator chấm riêng sau khi có dự đoán. Đã kiểm tra cả 220 video có mặt trong kho 48 và 128 frame. Không suy rộng tỷ lệ này cho toàn bộ ActivityNet hoặc cho truy vấn tự do tiếng Việt.

| Phương pháp | Video R@1 / R@5 | Full-Chain @1 / @5 | Strict @1 | Từng sự kiện đạt tIoU ≥ 0,5 | E2E mIoU |
|---|---:|---:|---:|---:|---:|
| Tự chọn theo kho embedding | 91,5% / 99% | 29% / 32% | 8% | 56,50% | 0,524 |
| Buộc SigLIP2 online | 90,5% / 98% | 27,5% / 30% | 7,5% | 51,21% | 0,487 |

Full-Chain @1 yêu cầu đúng video đầu tiên, đủ mọi khoảng đạt tIoU ≥ 0,5 và thứ tự đầu/cuối đơn điệu cho các cặp có thứ tự. Strict còn yêu cầu các cặp đó không chồng nhau. Chênh lệch **58 xuống 16 câu** cho thấy lựa chọn định nghĩa ảnh hưởng lớn. Không nên áp strict lên cặp thật sự diễn ra đồng thời.

| Số sự kiện | Số câu | Tự chọn, đúng cả chuỗi | Online, đúng cả chuỗi |
|---|---:|---:|---:|
| 2 | 1 | 0 | 0 |
| 3 | 86 | 42 (48,84%) | 41 (47,67%) |
| 4 | 57 | 11 (19,30%) | 10 (17,54%) |
| 5 | 23 | 5 (21,74%) | 4 (17,39%) |
| ≥6 | 33 | **0** | **0** |

**Độ chắc chắn.** Thay một cờ `disable_mb_text_store_lookup`. Lượt tự chọn dùng 3 backbone cho 198 câu và tự chuyển sang SigLIP2 cho 2 câu. Lượt online dùng SigLIP2 cho cả 200. Reranker cũng tự đổi theo backbone. Đây là so sánh hai đường xử lý, không tách riêng được hiệu ứng của cache hay từng model. Paired bootstrap theo nhóm nguồn, 10.000 lần, seed 20261213, hiệu tự chọn trừ online.

- Video R@1 tăng 1 điểm phần trăm, CI95 [−2,5 – +4,5], thêm 8 câu đúng và mất 6.
- Full-Chain @1 tăng 1,5 điểm phần trăm, CI95 [−2 – +5,5], thêm 9 câu đúng và mất 6. Chưa đủ bằng chứng về ưu thế, cũng chưa kiểm định tương đương.

| Phương pháp | p50 / p95 / p99 (ms) | Peak CUDA allocated / reserved (MiB) |
|---|---:|---:|
| Tự chọn | 720 / 1.056 / 1.874 | 527 / 724 |
| Online | 1.590 / 2.974 / 3.958 | 511 / 540 |

Windows 11, Python 3.12.10, PyTorch 2.14.1+cu126, RTX 3060 Laptop 6 GB. Grounder `vpg_sota_v4/rl` chạy CUDA, text encoder trên CPU, PyTorch 4 luồng, rules-only, tắt LLM và VLM, C2F top 5, span2d off, top 20, diverse video. Đồng bộ CUDA, 5 câu khởi động mỗi lượt được đo lại trong 200 câu. Peak là số liệu allocator của PyTorch, không phải tổng bộ nhớ card. Tắt disk cache, vẫn có cache RAM. Máy có tác vụ CPU song song, thứ tự hai lượt cố định, chỉ đo một lần. Đây là latency của hàm truy vấn, không gồm HTTP, dịch hoặc khởi động. Cấu hình khác baseline 06/12 nên không dùng số này để kết luận hồi quy tốc độ.

## 2. Vì sao không nên chỉ co ngắn khoảng?

Lượt tự chọn có 58 câu đúng, 17 sai video, 48 đúng video nhưng trượt đúng một sự kiện và 77 trượt nhiều sự kiện. Không có ca nào chỉ sai thứ tự đơn điệu. Tăng từ top 1 lên top 5 chỉ thêm 6 chuỗi đúng với kết quả hiện có.

Trong **317 sự kiện trượt** khi đúng video, 237 khoảng dài hơn 2 lần nhãn, 23 ngắn hơn một nửa, 51 có tỷ lệ độ dài từ 0,5 đến 2 và 6 thiếu khoảng. Trong 237 khoảng quá dài, **169 có tâm ngoài đoạn chuẩn**, kể cả khi tính hai đầu mút là hợp lệ. Với 48 câu chỉ trượt một sự kiện, 38 ca quá dài, trong đó 25 còn lệch tâm.

Nếu tâm dự đoán nằm ngoài đoạn chuẩn thì với mọi độ dài, phần giao nhỏ hơn nửa độ dài đoạn dự đoán, trong khi phần hợp ít nhất bằng độ dài dự đoán. Do đó tIoU không thể đạt 0,5. Theo điều kiện cần này, chỉ **25/125** chuỗi sai trên video đúng còn khả năng sửa bằng đổi độ dài quanh tâm cố định. Kể cả cứu hết, giữ nguyên video, không thêm khoảng và không làm hỏng ca nào, trần chỉ là **83/200 = 41,5%**. Lượt online có 17/126 ca còn khả năng, trần 72/200 = 36%. Đây là giới hạn hình học trên dự đoán hiện tại, chưa phải mức cải thiện thực nghiệm.

## 3. Ca thử độc lập và mức ảnh hưởng

**28 ca tự sinh** gồm PTS không đều, đảo quan hệ, thiếu bằng chứng, ngôn ngữ, chữ trong ngoặc kép, chuỗi 1–22 sự kiện, biên tIoU và request rỗng. Khi bỏ đánh dấu lỗi đã biết, 21 đạt, 7 thất bại. Giữ `xfail(strict=True)` cho đúng 7 ca mới để CI báo khi hành vi thay đổi. Không sửa production hay nới điều kiện trong test có sẵn.

| Ưu tiên | Ca thất bại và nơi xử lý | Kỳ vọng sửa |
|---|---|---|
| P0 · 1 ca | [API](../../src/videntra/api/search.py#L23) nhận ba dấu cách, `accurate` và `verify_relations=true` trả 500. Chuỗi rỗng trả 422. | Từ chối chuỗi trống sau strip trước khi xếp hàng, đồng thời giữ nguyên câu hợp lệ. |
| P0 · 2 ca | [Evaluator](../../src/videntra/evaluation/multievent_evaluator.py#L176) ép kiểu lại giá trị `"invalid"` khi chấm cặp gây ValueError. Vòng lặp concurrent tính span `missing` có tọa độ cũ là khớp. | Kiểm tra tọa độ và trạng thái một lần, giữ mẫu số. Cặp thiếu chứng cứ không được ghi là đúng. |
| P1 · 2 ca | [Rules](../../src/videntra/query/rules.py#L469) bỏ tiền tố trước khi xét `Before B, A` và `Trước khi B, A`, dẫn đến B đứng trước A. | Phân tích liên từ đầu câu trước khi chuẩn hóa. So sánh với `A then B` và `B after A`. |
| P1 · 2 ca | [Tách mệnh đề](../../src/videntra/query/rules.py#L399) nhận diện liên từ trong nội dung biển `"BEFORE AND AFTER"` và `"NOW, THEN AND FOREVER"`. Câu gốc còn nguyên nhưng mệnh đề mất chữ. | Bảo vệ phạm vi trích dẫn trong lúc tách, kiểm tra cả nhánh OCR và visual. |

**Smoke FastAPI.** Gửi 10 yêu cầu qua TestClient với pipeline thật, tắt dịch, LLM và VLM. Tám câu không trống đều trả HTTP 200 với 5 kết quả và quan hệ top 1 là `unknown`. Xác nhận lỗi `Before` tiếng Anh và chữ trên biển đi tới mệnh đề của pipeline. Câu giả tưởng chim cánh cụt chơi violin trên Sao Hải Vương cũng trả 5 ứng viên. Đây là hành vi xếp hạng mở, không phải chứng nhận có đáp án. Cần phân biệt trạng thái thực thi `complete` và độ tin cậy của chứng cứ.

Full suite trên working tree có **812 passed, 7 xfailed, 4 warnings** trong 92,73 giây. Cảnh báo liên quan PyTorch quantization và nested tensor. Không có test cũ thất bại.

Hai lượt Tune đều có 17.260 span top 20 mang trạng thái `supported`, không có span `missing` hay tọa độ hỏng theo chẩn đoán top 1. Sáu sự kiện thiếu là thiếu ID tương ứng. Không có bằng chứng hai lỗi evaluator làm sai các số Full-Chain đã báo. Test tiếng Việt ở mức rules, chưa đo chất lượng dịch hay độ chính xác tìm kiếm tiếng Việt thực tế.

## 4. Đâu là đóng góp có thể bảo vệ?

Đối chiếu có chọn lọc ngày 13/12/2026 qua CVF, arXiv, GitHub. Từ khóa chính gồm `video paragraph grounding joint retrieval`, `TRAKE temporal path dynamic programming`, `multi-event video-text retrieval` và `VISIONE temporal queries`. Đọc mô tả phương pháp và tài liệu repo, chưa chạy lại các hệ bên ngoài. Các công trình dưới đây trả lời những câu hỏi khác nhau.

| Công trình / repo | Phần đã có tiền lệ | Điều cần kiểm chứng ở VIDENTRA |
|---|---|---|
| [HSCNet, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Tan_Hierarchical_Semantic_Correspondence_Networks_for_Video_Paragraph_Grounding_CVPR_2023_paper.pdf) | Căn chỉnh nhiều câu trong đoạn văn với các đoạn thời gian trong video. | So riêng khi đã biết video bằng cùng features, cách chia và metric. Không đối chiếu mIoU với Full-Chain. |
| [DMR-JRG](https://arxiv.org/abs/2411.17481) và [mã nguồn](https://github.com/X7J92/DMR-JRG) | Học kết hợp retrieval và grounding khi chưa biết video. Đây là đối chứng gần nhất về bài toán. | Chạy cùng gallery, tách tác động của backbone và giám sát mạnh/yếu. [Bản tái hiện cũ](../../benchmark/dmr_jrg_vs_videntra_comparison_20261202.md) dừng ở 8 epoch, chỉ đúng 2/400 và đã ghi nhận suy biến. Không dùng chênh lệch 92 điểm phần trăm để tuyên bố thắng thuật toán gốc. |
| [MeVTR, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhang_Multi-Event_Video-Text_Retrieval_ICCV_2023_paper.pdf) | Đánh giá khả năng truy hồi đủ các mô tả liên quan trong chiều video → văn bản. | Full-Chain ghép điều kiện đúng video, từng khoảng và thứ tự. Hai metric khác đơn vị, chiều truy hồi và tiêu chí đúng. |
| [VISIONE](https://github.com/aimh-lab/visione) và [repo AIC 2026](https://github.com/ph4mHoa/aic2026-video-retrieval) | VISIONE có Web UI và temporal queries. Repo AIC có SigLIP-2/CLIP, OCR, ASR, fusion và temporal rerank. | Đo lợi ích của việc trả cả khoảng và provenance so với chỉ trả thời điểm. Đối chiếu VI có dấu, không dấu và EN trên cùng nội dung. |
| [DANTE, 2025](https://arxiv.org/abs/2512.13169) và [EVISTA/TEMPO-P, 2026](https://arxiv.org/abs/2610.14510) | Cả hai dùng quy hoạch động cho chuỗi. EVISTA kết hợp chứng cứ hình ảnh, OCR và ASR để chọn đường qua các keyframe có thứ tự. | Dùng cùng shortlist và encoder, so DP keyframe với mô hình dự đoán hai biên. Chấm điểm neo cho cả hai. Muốn so tIoU phải định nghĩa cách chuyển điểm thành khoảng trước khi thử. |

**Đánh giá tính mới.** Giá trị đã thấy là kỹ thuật hệ thống. Trên một laptop có thể tìm trong kho, định vị nhiều khoảng, trả về frame gốc, chuyển đường xử lý khi thiếu embedding và đo riêng lỗi từng tầng. Chi phí tạo feature ban đầu vẫn đáng kể. [Receipt trích xuất cục bộ](../../work/activitynet_videocomp_20261124/features/tune/extract_summary.json) ghi GPU L40S cho kho Tune 48 frame. Chỉ suy luận trong đợt này chạy trên RTX 3060.

**Giả thuyết nghiên cứu đáng đầu tư** là chọn một số ít sự kiện có biên thiếu chắc chắn để tìm lại tâm trên lưới PTS dày, rồi ước lượng riêng biên trái và phải dưới ràng buộc quan hệ. Điểm cần chứng minh là tăng tỷ lệ đúng cả chuỗi dài ở cùng ngân sách tính toán và khi không có embedding câu từ trước. Repo đã có các hàm [hiệu chỉnh độ dài và bất đồng giữa các seed](../../src/videntra/localization/vpg_transformer.py#L1531) cùng [ablation kết quả âm](../../benchmark/vpg_overlength_debias_ablation_20261202.md). Cần dùng chính chúng làm đối chứng trước khi gọi phương pháp là mới.

## 5. Chất lượng kỹ thuật và khả năng tái lập

- **Toàn cảnh.** Graphify ở `567c77e` báo 5.651 nút, 14.565 cạnh, 25 tệp chưa phân loại, chi phí trích xuất ghi 0 token vào/ra. Kiểm kê AST trên working tree đọc được 111 tệp Python của `src/videntra` (47.932 dòng), 48 script và 113 tệp Python trong `tests` sau bổ sung. Đọc sâu đường chạy chính, chưa kiểm toán từng dòng hay huấn luyện lại.
- **Từ video tới kết quả.** [Decode](../../src/videntra/ingestion/decode.py) và [ledger](../../src/videntra/timeline/ledger.py) giữ PTS và ordinal. Catalog, FAISS, OCR/ASR cho phép tra lại chứng cứ. [Cascade](../../src/videntra/retrieval/unified_pipeline.py#L3150) dùng điểm từng mệnh đề, bổ sung ứng viên visual và lexical, [tinh chỉnh top 5](../../src/videntra/retrieval/unified_pipeline.py#L3257) rồi [chọn reranker theo backbone](../../src/videntra/retrieval/unified_pipeline.py#L3544). [API](../../src/videntra/api/search.py#L93) có hàng đợi và hủy yêu cầu. Các test PTS và `unknown` kiểm tra được những bất biến dễ bị mất khi đổi model.
- **Dễ sai khác giữa đường chạy.** [CLI search](../../src/videntra/cli.py#L337) và [serve](../../src/videntra/cli.py#L552) khởi tạo pipeline khác nhau. [Test parity](../../tests/api/test_unified_parity.py#L39) dùng chung một pipeline giả lập nên chưa loại trừ sai lệch cấu hình. Hàm `search` dài 2.815 dòng theo AST, riêng `_run_lean_vpg_cascade` dài 708 dòng. Nên thống nhất factory trước, rồi tách từng bước sau khi có test so sánh đầu ra.
- **Đo cho đúng.** [Benchmark cũ](../../scripts/benchmark_local_unified.py#L366) lấy span có sẵn nếu video đúng lọt danh sách, chỉ tìm lại với filter khi thiếu. Điểm GV ở đó có thể trộn hai điều kiện tính toán. Nên tách evaluation given-video độc lập cho mọi câu. Trong lượt này không sử dụng nhánh GV hay filter ID đích. [Telemetry](../../src/videntra/retrieval/unified_pipeline.py#L3770) cộng cả thời gian VPG vào `t_non_neural_ms`, nên dùng đồng hồ ngoài đã đồng bộ CUDA.
- **Môi trường.** `doctor --strict` và `dataset verify` trả 0, không thiếu media/keyframe theo registry. `pip check` trả 1 với 10 dòng, gồm 2 yêu cầu distribution `onnxruntime` và 8 cảnh báo VietOCR. Máy dùng `onnxruntime-gpu`. Import riêng `onnxruntime`, `rapidocr_onnxruntime`, `faster_whisper`, `vietocr.tool.predictor` đều thành công. Cần test cài sạch và inference offline cho từng nhóm tùy chọn trước khi khẳng định khả năng cài lại.
- **Tính độc lập.** [README](../../README.md) ghi tập Test cũ đã được đánh giá nhiều lần. Tách biệt ID không khôi phục được tính mù sau khi đã xem kết quả. Giữ Test cũ cho lịch sử, không dùng để chọn model. Khóa trước protocol, champion và mã evaluator trước khi đánh giá cuối. Không dùng `fresh_test` để phát triển.

## 6. Thứ tự phát triển đề xuất

1. **Sửa lỗi đo và đầu vào.** Chạy 28 ca với `--runxfail`, yêu cầu 28/28, bỏ dấu lỗi tương ứng và chấm lại chính dự đoán Tune đã lưu. Kiểm tra lại API search và stream với cùng câu. Bổ sung cấu hình pipeline thực dùng vào receipt để phát hiện lệch giữa CLI, API và benchmark.
2. **Thử tìm lại tâm trên chuỗi dài.** Đóng băng retrieval. Dùng độ bất đồng giữa seed hoặc độ phân tán điểm để chọn một sự kiện, không dùng sự kiện sai theo nhãn. So tuần tự baseline, chỉ đổi độ dài, chỉ di chuyển tâm đến đỉnh cục bộ theo PTS, rồi thêm điều chỉnh hai biên. Giữ nguyên số ứng viên và ngân sách frame. Huấn luyện trên train sạch, chọn cấu hình trên Tune. Báo cả số cứu được và làm hỏng, Full-Chain K≥4, K≥6, Strict, p95, peak VRAM và CI theo nhóm. Coi K≥6 là thăm dò vì chỉ có 33 câu.
3. **Đo khả năng dùng thực tế.** Xây bộ câu độc lập có người kiểm tra gồm VI/EN tương đương, đảo thứ tự, phủ định, văn bản trong ngoặc, sự kiện đồng thời và câu không có đáp án. Ghép các biến thể vào cùng nhóm nguồn. Đo tỷ lệ sai thứ tự, độ nhất quán khi viết lại, precision khi hệ thống nhận trả lời và tỷ lệ từ chối. Thử tăng số video gây nhiễu bằng dữ liệu được phép trước khi cân nhắc VLM lớn.
4. **Đóng gói kết quả nghiên cứu.** So với DP và grounder trên cùng feature, thêm thử nghiệm đổi backbone riêng. Khóa các tiêu chí trước khi xác nhận độc lập. Chỉ tuyên bố tiến bộ khi hiệu ứng còn trên dữ liệu độc lập, chênh lệch có khoảng tin cậy và chi phí phù hợp.

## 7. Chạy lại tại thư mục gốc (PowerShell)

Cần môi trường và artifact cục bộ, gồm bộ ID lịch sử tại `work/experiments/vpg_chain_upgrade_20261203/h1_tune200_pre_vlm_preds.json`. Chỉ dùng các khóa của `preds`. Working tree khi đo có sẵn bản evaluator bổ sung Strict chưa commit. Kiểm tra SHA-256 trong receipt trước khi đối chiếu. Một checkout chỉ có HEAD cũ sẽ thiếu các trường mới. Script dưới đây đóng gói lại lệnh chạy hai lượt, chấm điểm và smoke test.

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH='src;.'
$env:HF_HUB_OFFLINE='1'
$py='.venv/Scripts/python.exe'
& $py -B -m videntra doctor --strict
& $py -B -m videntra dataset verify
& $py -m pip check
& $py -B -m pytest -q tests/test_system_audit.py --runxfail --tb=no
& $py -B -m pytest -q --tb=short -r fEs
$dest = 'work/experiments/audit_' + [guid]::NewGuid().ToString('N')
& $py -B benchmark/audit_tune.py run $dest
& $py -B benchmark/audit_tune.py score $dest
& $py -B benchmark/audit_tune.py smoke $dest
```

Có thể chỉ chạy `score` với `$dest='work/experiments/audit_20261213'` để chấm lại không cần suy luận. Các file dự đoán chi tiết giữ trong `work/` và không vào Git. Phần summary và 10 ca synthetic nằm trong `benchmark/`.
