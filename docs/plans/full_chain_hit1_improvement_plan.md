# Kế hoạch Chẩn đoán & Nâng cao Full-Chain Hit@1 (Grounder v4 → Mốc 50%)

**Việc đầu tiên:** tái lập bản Rules + Grounder v4 đang chạy local, xuất dự đoán trên toàn bộ 200 truy vấn Tune, rồi giải thích từng ca trong 115 ca đúng video top 1 nhưng trượt chuỗi. Bàn giao đầu tiên phải trả lời được hai câu hỏi: *có bao nhiêu chuỗi sửa được về mặt hình học trên các frame hiện có, và thí nghiệm nào có thể cứu nhiều chuỗi dài nhất?* Sau bàn giao đó, triển khai nhánh mà số liệu chỉ ra.

## 1. Tái lập đúng đối chứng

| Chỉ số ActivityNet Tune | Mốc cần đối chiếu |
|---|---:|
| Corpus tìm kiếm | 220 video, gồm 200 ActivityNet và 20 YouCook2 |
| Video Hit@1 / Recall@20 | 159/200 · 199/200 |
| Full-Chain Hit@1 / Hit@5 | 44/200 · 55/200 |
| Given-Video Full-Chain Hit@1 | 56/200 |
| Full-Chain theo độ dài | K=2 đạt 1/1, K=3 đạt 34/86, K≥4 đạt 9/113 |
| Phân hoạch 200 truy vấn | 44 đúng chuỗi + 115 đúng video trượt chuỗi + 41 sai video |

Đích 50% trên tập này là 100/200. Giữ thứ hạng video hiện tại thì phải cứu **56 chuỗi ròng**. Giữ cả kết quả ở K≤3 thì riêng K≥4 phải tăng từ 9/113 lên 65/113. Đây là phép tính ngân sách lỗi. Chỉ số độc lập cuối cùng cần một tập xác nhận riêng. [Benchmark nguồn](../../benchmark/local_unified_benchmark_results.json) · [Nhật ký nâng cấp Grounder v4](../PROGRESS.md)

1. Dùng Phase B1 của [benchmark local](../../scripts/benchmark_local_unified.py), giữ nguyên câu gốc, Rules, `search_with_metadata(top_k=20, mode="accurate", ranking_mode="diverse_video")`, Stage 1–6, cách chọn moment đại diện và index đã dùng. Khóa rõ checkpoint `work/activitynet_videocomp_20261124/grounder_v4_3bb_rank`, serving local một backbone, `grounder_v2_grid_m=128`, `direct_high_res=False`. Ghi backend và số frame thực dùng. Tên checkpoint mô tả cách train.
2. Bổ sung export tùy chọn ngay sau khi có `ranked_videos` và `select_representative_moments_by_video`. Cho cả 200 truy vấn, lưu danh sách top 20, span theo clause và rank, đường chạy/fallback, ID và thứ tự clause sinh từ query, cấu hình DP. Lưu cấu hình hiệu lực, lệnh, Git HEAD và hash các file code đang sửa trong working tree, model/processor, weights, index và manifest vào receipt. Dùng thư mục run mới dưới `work/experiments/`; ghi atomically rồi kiểm hash trước khi replay.
3. So trace bật/tắt cùng request, cùng snapshot và input trên 200 truy vấn. Đối chiếu từng query về video, thứ hạng, IDs/PTS các span và quyết định hit. Đối chiếu cả bảng trên. Nếu số tổng lệch, so danh sách query, corpus, checkpoint thực nạp, cap lưới, fallback, capture moment và cache trước khi chạy ablation. Nếu không còn hiện vật để tái lập, báo sai khác và mẫu số thực, giữ nguyên mốc lịch sử.
4. Thích ứng [diagnostic cũ](../../scripts/diagnose_v3_abcd.py) để nhận receipt/capture mới. [Ablation cũ](../../scripts/run_v4_tune_ablations.py) đọc `preds_and_traces_v3.json`, thêm `gt_vid` vào danh sách localization và có điều kiện refine `idx_v == 0 or vid == gt_vid`. Ở lượt so sánh mới, xử lý mọi ứng viên theo cùng chính sách dựa trên rank hoặc tín hiệu inference. Đóng băng kết quả tìm kiếm trước khi evaluator mở nhãn. Given-Video chạy như phép đo có điều kiện độc lập trong evaluator. Đo latency serving riêng với trace tắt, tách khỏi thời gian chẩn đoán và Given-Video.
5. Khi cần chạy lại báo cáo gốc, dùng lệnh dưới đây từ thư mục gốc repo. Lệnh xuất số tổng, vẫn cần bổ sung capture ở bước 2. `--skip-llm-chunking` bỏ pha tạo chunk, các nhánh benchmark khác vẫn theo entry point hiện hữu. Có thể gọi riêng Phase B1 cho vòng phát triển.

```powershell
$runDir = Join-Path 'work/experiments' ('grounder_v4_diagnosis_' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $runDir -ErrorAction Stop | Out-Null
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe scripts/benchmark_local_unified.py --device cuda --skip-llm-chunking --run-vlm-slice 0 --grounder-dir work/activitynet_videocomp_20261124/grounder_v4_3bb_rank --grounder-grid-m 128 --out-json "$runDir/baseline.json" --out-md "$runDir/baseline.md"
```

## 2. Chẩn đoán 115 ca và đo trần của từng cách sửa

**Đơn vị quyết định là truy vấn.** Với cùng top-1 và lưới PTS thật, evaluator ghép từng span theo `clause_id`, tính tIoU ≥ 0,5 và áp dụng đúng `strict_order_pairs`. Ghi số clause trượt, vị trí của clause trượt, min tIoU cả chuỗi, sai số đầu/cuối có dấu, tỷ số độ dài và độ lệch tâm. Tách K=3 và K≥4. Giữ 44 ca đúng làm nhóm kiểm tra tác dụng phụ khi thay đổi scorer. Dùng 41 ca sai video để đo riêng xếp hạng ở mục 4. [Evaluator](../../src/videntra/evaluation/multievent_evaluator.py)

Xuất hoặc tái tính sau capture, theo từng query để tiết kiệm RAM, toàn bộ emission trên tam giác hợp lệ, pair bonus, PTS, frame ordinal, biên ô thời gian và cấu hình transition hiệu lực. Trace hiện tại lấy top 5 đã NMS và pair bonus thưa. Độ phủ top 5 là phép đo chất lượng scorer. DP serving nhận cả lưới. Tính riêng hạng theo emission thô và độ phủ sau NMS ở top 1/5/20, dùng tie-break cố định. Với mỗi query ghi **hạng tệ nhất trong các hạng của span đạt đầu tiên của từng clause**. [Trace Grounder](../../src/videntra/localization/span_grounder.py) · [Solver](../../src/videntra/retrieval/alignment.py)

Phân loại theo thứ tự dưới đây, mỗi query đúng một dòng. Giữ thêm cờ phụ như `too_long`, `wrong_occurrence`, `short_event` để chọn phương pháp. Số 82 ca hụt top 5 và tỷ số 2,22× là của v3, cần đo lại cả hai trên v4.

| Loại | Phép thử tại evaluator | Thí nghiệm đầu tiên khi loại này chiếm nhiều ca |
|---|---|---|
| A · Thiếu đầu ra | Đối chiếu query plan, clause ID, số span, backend và PTS. Nếu thiếu trace nhưng dự đoán đủ thì sửa capture, chấm lại trước khi phân loại. | Sửa đúng đường fallback, ánh xạ clause hoặc xử lý video ít frame. Kiểm parity trên các ca đang đúng. |
| B2 · Lưới thiếu biên | Trên mọi ô PTS hợp lệ, ít nhất một clause có max tIoU < 0,5. | Thử bổ sung PTS thật có cùng ngân sách frame ở mục 3.3. |
| C · Không ghép được chuỗi | Mỗi clause có span đạt. Kiểm tra tồn tại đường trên **toàn lưới** theo các cặp thứ tự của evaluator, rồi thêm ràng buộc cứng của serving. Ghi riêng C1 nếu ngay điều kiện evaluator đã bất khả thi trên lưới, C2 nếu chỉ serving chặn. | C1 thử lưới dày hơn. C2 nới từng ràng buộc có bằng chứng, giữ nguyên cách chấm. |
| B1 · Scorer xếp span đạt quá thấp | Có đường đạt trên toàn lưới theo cả evaluator và serving, nhưng với ít nhất một clause, top 5 sau NMS hợp với span DP đã chọn vẫn thiếu span đạt. | Kiểm checkpoint bằng scorer thật, sau đó so feature native và thí nghiệm biên theo mục 3.1–3.2. |
| D · Chọn sai cả chuỗi | Các ca còn lại có đường đạt trên toàn lưới. Ghi riêng việc top 5 từng clause đã ghép được đường đạt hay chưa. Tính điểm đường serving và đường đạt tốt nhất dưới **cùng** objective. | Nếu có đường hợp lệ điểm cao hơn output, kiểm solver/capture trước. Nếu serving thực sự ưu tiên chuỗi sai, thử hard negative khả thi ở mục 3.4. |

Để kiểm tồn tại, mask span trượt rồi giải bài toán khả thi bằng DP hoặc tìm kiếm chính xác trên tập span đạt. Phép thử evaluator-only chỉ áp dụng các cặp được khai báo. Khi thử cả serving, đường tìm được phải qua cả hai bộ điều kiện. Đối chiếu phép tính với vét cạn trên lưới nhỏ có overlap, tie và chuỗi ≥4. Cho nhóm D, so điểm cả đường cùng penalty biên, gap, overlap, pair bonus và hướng giải đang dùng. Với điểm bằng nhau ghi tie. Tách lỗi tính điểm khỏi lỗi trace bằng cách replay chính đường serving. Toàn bộ mask theo nhãn chỉ tồn tại ở evaluator.

**Bàn giao trước khi huấn luyện:** một bảng theo query, bảng đếm mỗi nhóm theo K, và số chuỗi đạt tối đa trên lưới. Ví dụ, nếu chỉ có `F` trong 115 ca trượt có đường đạt dưới ràng buộc hiện tại thì trần của mọi thay đổi **chỉ chấm lại đường trên cùng lưới/rank** là `(44 + F)/200`. Nếu `F < 56`, đích 50% buộc phải thay đổi thêm lưới, ràng buộc, tập video đứng đầu hoặc cách biểu diễn biên. Khi nhiều nguyên nhân cùng lớn, ưu tiên nhánh có nhiều **query K≥4 có thể cứu**, chạy phép đối chứng ít tốn compute nhất trước. Ghi con số làm căn cứ và tên nhánh chọn trong receipt. Phân hoạch này xét toàn lưới sớm hơn diagnostic v3, nên muốn so A–D giữa hai đời cần chấm lại cùng quy tắc.

Hai ví dụ để quyết định ngay sau khi có bảng. Nếu có 70 ca thuộc B1/D khả thi trên lưới và hạng span đạt tệ nhất thường nằm ngoài top 20, thử chọn checkpoint và feature native trước. Nếu chỉ 40 ca khả thi trong 115 ca, mọi cách chấm lại trên cùng lưới/rank chỉ có thể đạt tối đa 84/200. Khi đó đếm số đường mới xuất hiện khi bổ sung PTS hoặc nới đúng constraint để chọn nhánh kế. Các số trong hai ví dụ là giả định.

## 3. Các thí nghiệm sau khi biết nguyên nhân

### 3.1. Nếu có đường đúng nhưng scorer xếp thấp

1. **Chọn checkpoint bằng scorer serving.** Trainer hiện chọn epoch bằng metric nội bộ của mạng neural trên lưới 48, trong khi serving còn cộng LightGBM, dùng lưới đến 128 và penalty theo K. Trên 2.100 video train theo manifest nội bộ, train cùng seed và giữ vài checkpoint theo epoch. Fit LGBM chỉ trên phần train. Dùng đúng 300 video internal-val để chọn giữa các checkpoint bằng ensemble/scorer và DP local, ưu tiên Full-Chain rồi K≥4 khi hòa. So với quy tắc chọn epoch cũ trên chính các epoch đã lưu, giữ feature, trọng số và seed. Báo cả độ phủ feature native trên internal-val. Nếu chưa có đủ feature cho đường local, trích riêng phần này trước. [Trainer](../../scripts/train_grounder_v4_rank.py) · [Fusion serving](../../src/videntra/retrieval/unified_pipeline.py)
2. **Huấn luyện trên feature thực của laptop.** `1bb_sig400` trong trainer dùng SigLIP2-SO400M. Serving dùng SigLIP2-Base-224 và điền lại curve có sẵn ở các kênh thiếu. Đầu tiên so hai đường encode trên một số query/video thuộc `train_clean` về model revision, processor, chuẩn hóa, cosine theo clause, vector 768d/864d và PTS. Sau đó so hai nhánh train một backbone cùng seed, cùng video/frame, loss, lưới, số epoch và cách chọn checkpoint; biến duy nhất là nguồn feature SO400M hay Base-224 native. Chấm cả hai bằng feature local ở inference. Nếu raw media chỉ phủ một phần, huấn luyện hai đối chứng trên **cùng** tập có media, công bố độ phủ và chỉ mở rộng trích xuất sau pilot. So ứng viên thắng với v4 đang phục vụ.
3. **Quyết định.** Nếu hạng của span đạt cải thiện nhưng Full-Chain ít đổi, đếm lại số query có mọi clause đạt và chạy mục 3.4 trên các lỗi D mới. Nếu span sai vẫn bao quá rộng, chuyển mục 3.2. Nếu span có độ dài đúng nhưng nhầm lần hành động xuất hiện, chuyển sang phương pháp ngữ cảnh ở mục 4.

### 3.2. Nếu dự đoán thường bao quá dài hoặc lệch biên

- Chia span sai thành nhóm gần đúng tâm nhưng quá dài, gần đúng độ dài nhưng lệch tâm, và cả hai cùng lệch. Báo tỷ lệ theo query cho cả span đạt lẫn span trượt, theo độ dài sự kiện và K. Một span dài hơn gấp đôi nhãn có tIoU dưới 0,5 ngay cả khi chứa toàn bộ nhãn.
- **Đối chứng rẻ:** học prior độ dài trên phần train theo độ dài video và K; thêm một hạng phạt mềm vào emission. Có nhánh trọng số 0. Đánh giá số chuỗi dài được cứu cùng số sự kiện thực sự dài bị làm hỏng.
- **Đối chứng biên:** tái dùng cách refine hai đầu trên PTS lân cận trong [ablation hiện có](../../scripts/run_v4_tune_ablations.py), lần này bắt đầu từ v4 128 và áp dụng chính sách thống nhất theo rank. Giữ span ban đầu trong tập ứng viên rồi giải lại toàn chuỗi. So cùng ngân sách ứng viên với prior, đo tỷ lệ có ít nhất một đường đạt trong vùng refine bằng evaluator.
- **Head học offset:** chỉ triển khai nếu vùng refine có đủ đường đạt mà scorer tiếp tục bỏ lỡ. Tận dụng `frame_heads` start/end hiện hữu làm đối chứng. Huấn luyện offset đầu/cuối trong `CrossEventSpanNet` bằng span tự dự đoán trên train, hard negatives kéo dài một đầu và loss biên chuẩn hóa theo độ dài. Ràng buộc start ≤ end, snap về PTS hợp lệ, giải lại thứ tự. So riêng prior, refine, offset rồi mới ghép hai thành phần có lợi riêng. Nếu lệch tâm sang lần xuất hiện khác, dừng thu hẹp span và thử mục 4.

### 3.3. Nếu nhiều sự kiện ngắn không thể biểu diễn hoặc ràng buộc chặn chuỗi

- **B2/C1:** so sampling theo chỉ số frame hiện tại với sampling đều theo thời gian PTS ở cùng cap và số frame hiệu lực. Sau đó thử coarse-to-fine, giữ một phần ngân sách phủ toàn video và phân bổ phần còn lại quanh các đỉnh similarity khác nhau, độ đổi embedding hoặc biên dự đoán. Giữ cả các giả thuyết xa nhau. Lấy quyết định từ video/query trước khi evaluator đọc timestamp nhãn. Ghi số PTS duy nhất thực có, khoảng trống PTS quanh span trượt, oracle đường đạt, Hit@1 và latency decode. Khi SQLite thiếu frame, decode thêm từ media/ledger ở ứng viên do pipeline chọn. Nội suy score map chỉ thay đổi điểm giữa các ô.
- **C2:** replay từng chuỗi sau khi thay đổi riêng cap overlap hoặc ràng buộc end-order của solver. Đếm đường hợp lệ theo evaluator mới xuất hiện và số chuỗi đúng bị mất khi chấm thật. Nếu trần tăng mà output đứng yên, khóa cấu hình khả thi nhất đáp ứng thứ tự evaluator rồi quay lại scorer. Nếu chỉ cần sửa PTS/duration/fallback, làm riêng một ablation sửa dữ liệu trước khi đổi thuật toán.
- Khi PTS dày tạo thêm nhiều đường đạt nhưng network direct-128 còn yếu, train đa độ phân giải trên `train_clean` với feature thật và positional feature theo thời gian. So cùng PTS với v4 nội suy và direct-128 hiện hữu. Báo VRAM trên máy đích trước khi mở rộng.

### 3.4. Nếu có đường đúng nhưng objective ưu tiên sai

- Kiểm parity của điểm huấn luyện và serving ở K=3, 4, 6. Trainer v4 dùng `max(0, K-4)` trong penalty xấp xỉ, còn solver dùng `K-3` khi K≥4 và có cap overlap. Đối chiếu thêm phần LightGBM, cặp chuyển tiếp và tính khả thi của negative. Viết test cho cùng hai đường có thứ tự, một đường vi phạm cap và một tie. [Loss xếp hạng](../../scripts/train_grounder_v4_rank.py) · [Objective DP](../../src/videntra/retrieval/alignment.py)
- Trên `train_clean`, dùng decoder để khai thác **chuỗi âm khả thi** điểm cao chỉ sai một clause hoặc nhầm hành động lặp. Chuỗi dương phải đạt mọi clause/cặp thứ tự; log số mẫu có đủ cặp. Dùng phần LightGBM đã fit như hằng số khi cần đối chiếu điểm. So `rank-loss=0`, loss v4, rồi loss dùng đường khả thi trong cùng feature/grid/seed. Đo số D được cứu, B1 phát sinh và hit K≥4.
- Nếu nhiều chuỗi có một clause yếu bị các clause mạnh bù điểm, thử xếp lại N chuỗi ứng viên bằng điểm tổng kết hợp điểm clause yếu nhất. Tạo danh sách N-best đa dạng trước khi thấy nhãn, giữ cả đường DP gốc. Đo trần “ít nhất một chuỗi đạt trong N” trước khi train/chỉnh reranker. Nếu danh sách hiếm có chuỗi đúng thì quay lại sinh span.

## 4. Phương pháp bổ sung và điều kiện đáng thử

| Tín hiệu sau chẩn đoán | Phương pháp và đối chứng | Khi nào đi tiếp |
|---|---|---|
| Một hành động lặp nhiều lần, tâm span rơi vào lần khác dù lưới có biên | Thêm negative cùng video/cùng động từ nhưng khác lần xuất hiện; chấm tương thích giữa clause trước/sau và clip. So với cross-clause attention sẵn có trong CrossEventSpanNet, cùng embedding và cùng pool. | Bớt nhầm lần xuất hiện và tăng hit cả chuỗi ở K≥4. Nếu chỉ ranh giới sai, về 3.2. |
| Cùng hình tĩnh trước và sau hành động, khó định thời điểm chuyển trạng thái | Thử embedding clip ngắn từ các frame trước/trong/sau span hoặc đặc trưng thay đổi theo thời gian, so với visual boundary jumps đã có. Áp dụng cho cùng ứng viên, cùng frame budget. | Hạng span đúng và hit cải thiện ở nhóm chuyển động, chi phí local phù hợp; sau đó kiểm tra toàn tập. |
| Điểm span phụ thuộc mạnh vào ngữ cảnh cả đoạn | Đối chứng **HSCNet** trên danh sách video đã khóa. Dùng checkpoint có revision, license và danh sách nguồn train kiểm được; đối soát trùng source_group_id. Xuất span từng câu theo clause ID gốc, chấm Given-Video lẫn Full-Chain qua evaluator VIDENTRA. Khi nguồn train không xác minh được, chỉ ghi so sánh tham khảo hoặc thử một head ngữ cảnh phân cấp trong CrossEventSpanNet trên train_clean. | Nếu Given-Video tốt hơn rõ, thử head ngữ cảnh với backbone local. Bài báo chấm theo câu. [HSCNet, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Tan_Hierarchical_Semantic_Correspondence_Networks_for_Video_Paragraph_Grounding_CVPR_2023_paper.html) |
| Grounding đã tốt lên và nhiều trong 41 video sai top 1 có chuỗi đúng ở hạng 2–5 | Thử rerank top 5 bằng điểm retrieval gốc kết hợp độ khớp từng clause và tính nhất quán toàn đoạn, theo hướng joint retrieval–grounding của DMR-JRG. Giữ nguyên top 20 và span ở lần thử đầu. So với Stage 5/6 hiện có, đếm cả đúng→sai và sai→đúng ở video và chuỗi. | Khi đã tăng Full-Chain end-to-end và giữ được các chuỗi đang đúng, mới thử ghép với Grounder thắng. [DMR-JRG, mục III–IV](https://arxiv.org/html/2411.17481v1) |

Riêng rerank, ở baseline đã có 55 chuỗi đúng trong top 5 và 44 ở top 1. Nếu chỉ đổi thứ tự đúng 5 dự đoán đã lưu, trần là 55/200, tức có tối đa 11 chuỗi để cứu thêm. Tính lại con số này sau mỗi lần grounding cải thiện để biết khi nào rerank đáng đầu tư.

## 5. Chọn ứng viên, xác nhận và bàn giao

1. **Mỗi ablation** chạy trên cùng 200 query, cùng corpus, cùng capture v4. Khôi phục đủ 44 hits khi replay đối chứng trước khi dùng harness so sánh. Theo dõi query cứu/mất trong cả 200; 115 là tập phân tích nguyên nhân. Bảng kết quả ghi Full-Chain@1, @5, Given-Video, Video@1, Per-Event, K=3, K≥4, số đường đạt tối đa, số ca cứu/mất và CI 95% ghép cặp theo `source_group_id`. Dùng [bootstrap hiện có](../../src/videntra/evaluation/multievent_evaluator.py). K=2 chỉ có một mẫu. Với nhiều ablation đã xem trên Tune, CI ở đó dùng để sàng lọc.
2. **Quy tắc chọn đề xuất:** ưu tiên ứng viên tăng số hit toàn tập và K≥4 trong cùng phép đo. Nếu tổng tăng nhưng K≥4 giảm, giữ riêng ứng viên và phân tích trao đổi trước khi ghép. Nếu ngang nhau, chọn cấu hình ít tốn tài nguyên. Chạy nhiều seed cho các nhánh học còn triển vọng; sau đó chạy pipeline end-to-end không khóa rank và so trực tiếp với 44/200. Nếu frozen-rank thắng nhưng end-to-end hụt, đối chiếu query đổi rank, moment đại diện và fallback trước khi chi thêm compute.
3. **Xác nhận:** khóa một ứng viên, model/processor, seed, cấu hình, tiêu chí và evaluator trước khi chạy Valid-Confirm. Chạy baseline v4 và ứng viên trong cùng protocol/corpus Valid-Confirm, báo n/N thực tế và CI ghép cặp. Kết quả v3 ba backbone 99/400 thuộc đường chạy khác. Chỉ đề nghị promote khi delta xác nhận dương, K≥4 giữ được cải thiện và tài nguyên đáp ứng local; CI còn chứa 0 thì ghi rõ kết quả chưa chắc chắn. Test lịch sử đã chạy một lần; lượt này chỉ lập kế hoạch Tune và Valid-Confirm, giữ nguyên Test và fresh_test.
4. **Local RTX 3060 6 GB:** CPU cho evaluator/oracle/DP/LGBM; GPU một model mỗi pha, batch 1, FP16 khi hỗ trợ. Đóng/unload rồi `torch.cuda.empty_cache()` khi đổi pha. Ghi median/p95, peak allocated/reserved, số OOM và độ phủ. Nếu một backbone đối chứng vượt ngân sách, ghi giới hạn và dùng đối chứng nhẹ trên cùng tập; cloud cần người dùng chọn riêng.
5. **Hiện vật:** mỗi run có receipt, dự đoán query-only, kết quả evaluator riêng, bảng phân loại, so sánh theo query và quyết định chạy nhánh nào tiếp. Ghi commands tái lập. Chạy test mục tiêu cho evaluator, span grounder, multi-event chain và capture parity. Chạy full suite trước commit; theo dõi riêng các lỗi tiền tồn tại. Cập nhật README và benchmark khi có số đo pipeline mới. Sao lưu run và checkpoint theo thư mục mới.

**Mẫu kết luận sau chẩn đoán:** “v4 tái lập …/200; trong 115 ca có A=…, B2=…, C1=…, C2=…, B1=…, D=…; trần ở rank/lưới/cấu hình hiện tại …/200. Có … ca K≥4 thuộc nhánh … . Chạy … trước, cố định …, chấm bằng … . Nếu chỉ số cơ chế tăng nhưng số chuỗi cứu ròng không tăng, chuyển sang … .”


---

## 6. Đề xuất Bổ sung từ Phân tích Mã nguồn — Chiến lược Đẩy Full-Chain Hit@1 lên Mốc 50%

Qua kiểm tra trực tiếp mã nguồn thực thi tại [`alignment.py`](../../src/videntra/retrieval/alignment.py), [`span_grounder.py`](../../src/videntra/localization/span_grounder.py), [`unified_pipeline.py`](../../src/videntra/retrieval/unified_pipeline.py), [`vlm_reranker.py`](../../src/videntra/ranking/vlm_reranker.py) và [`train_grounder_v4_rank.py`](../../scripts/train_grounder_v4_rank.py), có **6 nút cổ chai cấu trúc** đang ghìm `Full-Chain Hit@1` ở `44/200` (`K≥4` chỉ `9/113`) dù `Video Recall@20` đã đạt `199/200`. Các đề xuất dưới đây bổ sung trực tiếp cho Mục 2–4 mà vẫn tuân thủ ngân sách **RTX 3060 6GB** và quy tắc Zero Leakage.

### 6.1. Đồng bộ không gian Chỉ số (Index-Space) ↔ Thời gian thực (PTS-Space) trong DP & `CrossEventSpanNet`

- **Vấn đề phát hiện trong mã nguồn:**
  1. Trong [`_solve_pairwise_soft_dp`](../../src/videntra/retrieval/alignment.py#L1481-L1488), toàn bộ `gap_f`, `ov_f`, `max_ov_frames` và penalty `w_edge` đều tính theo chỉ số lưới `/ float(m_v)` thay vì giây thực `PTS`. Trong khi đó, trainer dùng đúng `48` frame phân bố đều, còn serving local dùng keyframe `hybrid_adaptive` tập trung dày ở cảnh chuyển động và thưa ở cảnh tĩnh — khiến `gap_f`, `ov_f` và `dz1/dz2` bị méo khi `hybrid_adaptive` không đều theo thời gian.
  2. Nguy hiểm hơn cho `K≥4`: `max_ov_frames = round(eff_max_ov_ratio * m_v)` là tỷ lệ trên **toàn video**. Với video dài `180s`, `8%` toàn video là `14.4s` — đủ để hai sự kiện ngắn `6s` chồng lên nhau **100%** (tức một span bao trọn cả hai sự kiện vẫn hợp lệ!).
  3. Trong [`localize_soft_overlap_segment_dp`](../../src/videntra/retrieval/alignment.py#L1576-L1585), tham số `relations_to_prev` được nhận nhưng **không truyền** xuống `_solve_pairwise_soft_dp`, nên DP đối xử mọi cặp như tuần tự cứng dù clause sau mang quan hệ `simultaneous`.
  4. Trong [`CrossEventSpanNet`](../../src/videntra/localization/span_grounder.py#L495-L555), `pos4` dùng `ta / m_v, tb / m_v` và `m_in` / `m_out` tính trung bình đều theo số lượng keyframe thay vì lấy trọng số theo thời lượng Voronoi `Δt_i` của từng keyframe.
- **Đề xuất nâng cấp:**
  - Quy đổi transition matrix `base_trans` của `_solve_pairwise_soft_dp` sang **giây thực (PTS)**: `gap_sec / dur_sec` và **tỷ lệ chồng lấn cục bộ** `overlap_sec / min(dur_prev, dur_curr)` (chặn tuyệt đối một span ngắn nuốt trọn span kề bên).
  - Truyền `relations_to_prev` vào `_solve_pairwise_soft_dp` để tự động nới `max_ov_ratio` cho các cặp `simultaneous` và giữ chặt `max_ov_ratio` cho cặp `before`/`after`.
  - Thử nghiệm `w_edge = 0.0` (hiện đang phạt `w_edge = 0.25` khiến span đầu/cuối bị kéo sát về `0` hoặc `T_end`, dễ làm phình span qua đoạn intro/outro).
  - Chuyển `pos4` và phép pooling `m_in`/`m_out` trong `CrossEventSpanNet` (cùng đặc trưng `X_spans` của `SpanGrounderLGBM`) sang trọng số theo `PTS` Voronoi (`le`, `re`), giúp nhất quán giữa lưới `48` đều và lưới keyframe `hybrid_adaptive` bất kỳ.

### 6.2. Khử hiện tượng làm mờ (Blur) ở `M=128` & Khai thác `frame_heads` đang bị bỏ phí

- **Vấn đề phát hiện trong mã nguồn:**
  1. Khi `grounder_v2_grid_m=128` và `direct_high_res=False`, [`CrossEventSpanNet.predict_maps`](../../src/videntra/localization/span_grounder.py#L621-L640) bóp `seq_x` từ `128 → 48` (linear interpolate), chạy mạng tại `48`, rồi nội suy bilinear `48×48 → 128×128`. Cùng lúc đó, [`SpanGrounderLGBM.predict_span_scores`](../../src/videntra/localization/span_grounder.py#L885-L908) đặt `stride_above_m=64` nên ở `M=128` tự động nhảy cóc `step=2` rồi zoom nội suy tuyến tính. Cả hai kênh đều **làm nhòe đỉnh điểm và làm tù ranh giới** của các sự kiện ngắn (`3s–8s`) trong chuỗi `K≥4`.
  2. `CrossEventSpanNet` được huấn luyện với `0.50 * l_fr` cho [`frame_heads`](../../scripts/train_grounder_v4_rank.py#L424-L425) (`[inside, start_prob, end_prob]`), nhưng khi inference ở [`predict_maps`](../../src/videntra/localization/span_grounder.py#L589) toàn bộ `frame_logits` bị bỏ đi (`_`).
- **Đề xuất nâng cấp:**
  - **2-Stage Coarse-to-Fine Exact LGBM:** Giữ `stride` để quét nhanh toàn lưới `M=128`, sau đó lấy `top-K` vùng ứng viên mỗi clause và chấm **exact không nội suy** trên cửa sổ lân cận `±4` bước quanh biên `(a, b)` trên lưới `128` gốc (chỉ tốn vài trăm điểm/clause, `0 MB` VRAM).
  - **Kích hoạt `frame_heads`:** Cộng trực tiếp `α_b * (log P_start(a) + log P_end(b)) + α_in * mean_inside(a..b)` vào `emit[k, a, b]` (trước khi chỉnh kiến trúc, ablate ngay trọng số này trên `Tune`).
  - **Multi-Resolution Training (`M ∈ {48, 64, 96, 128}`):** Trong `train_grounder_v4_rank.py`, random subsample/interpolate dữ liệu về độ phân giải hỗn hợp khi train `CrossEventSpanNet` + `SpanGrounderLGBM` để mở khóa `direct_high_res=True` trên lưới `128` mà không bị tụt phân phối.

### 6.3. Sửa căn nguyên toán học của lỗi phình span (`median dur_ratio = 2.22×`) trong Loss

- **Vấn đề phát hiện trong mã nguồn:**
  - Trong [`train_grounder_v4_rank.py`](../../scripts/train_grounder_v4_rank.py#L422-L423), loss chính là `BCE(iou_l, y_iou) + 3.0 * SmoothL1(p_iou, y_iou)` tính đều trên cả `1.176` ô tam giác, và loss xếp hạng [`_compute_batch_chain_rank_loss`](../../scripts/train_grounder_v4_rank.py#L328) chỉ mới chạm tới `1` clause yếu nhất `k*` với `rank_loss_weight=0.15`.
  - Khi tối ưu sai số điểm theo từng ô độc lập dưới sự không chắc chắn về biên, mô hình học chiến lược **"an toàn" (hedging)**: chọn span dài hơn nhãn vì span dài bao trùm nhãn vẫn giữ được `tIoU` nền `0.35–0.45`, trong khi span ngắn mà lệch `1–2` ô sẽ rơi ngay về `tIoU = 0.0`. Hệ quả là `dur_ratio` phình lên `>2×`, giết chết `tIoU ≥ 0.5` và đẩy các clause còn lại vào tình trạng thiếu chỗ ở `K≥4`.
- **Đề xuất nâng cấp:**
  - **2D-Triangle Softmax / ListNet Loss:** Thêm cross-entropy chuẩn hóa trên phân phối `softmax(emit_k / τ)` theo đích `softmax(y_iou_k / τ_gt)` trên toàn tam giác `(a ≤ b)` để ép mô hình tập trung khối lượng xác suất vào đúng cụm đỉnh `tIoU ≥ 0.6` thay vì làm phẳng điểm trên vùng rộng.
  - **Asymmetric Over-Length Penalty:** Phạt mạnh hơn vào các ô có `len(a, b) > 1.5 × len_gt` khi `tIoU ∈ [0.25, 0.50]` (vùng "nuốt trọn nhưng quá dài").
  - **Chain-Length Reweighting (`K≥4`):** Nhân hệ số mẫu `w_k = sqrt(K / 3)` cho cả loss neural và sample weight của `SpanGrounderLGBM` để cân bằng đóng góp giữa `K=3` và `K≥4`.

### 6.4. Bổ sung Ngữ nghĩa Liên Mệnh Đề (Inter-Clause Semantics) & Động lực học Thời gian — `0 MB` VRAM thêm

- **Vấn đề phát hiện trong mã nguồn:**
  - `CrossEventSpanNet` và `SpanGrounderLGBM` hiện tại chỉ nhận bảng điểm cosine vô danh `(K, M)` qua [`extract_multievent_frame_features`](../../src/videntra/localization/span_grounder.py#L144-L263). Mô hình **không hề biết** hai câu liên tiếp đang mô tả *cùng một hành động lặp lại* hay *hai cảnh hoàn toàn khác nhau*, cũng không biết độ dài mô tả văn bản dài hay ngắn.
- **Đề xuất nâng cấp (tính toàn bộ trên CPU từ embeddings đã có):**
  - Thêm kênh liên mệnh đề vào `seq_x` / `X_spans`:
    - `cos(text_k, text_{k-1})` và `cos(text_k, text_{k+1})` (cờ nhận diện hành động lặp để chống trùng span/nhầm lần xuất hiện).
    - `cos(text_k, text_full_query)` và tỷ lệ độ dài văn bản `word_share_k = len(words_k) / sum(words)` (prior tự nhiên cho độ dài tương đối của sự kiện).
    - One-hot/cờ `relation_to_prev` (`start`, `before`, `after`, `simultaneous`).
  - Bổ sung động lực học chuyển cảnh đa thang (`Δ_1, Δ_2, Δ_4, Δ_8` cosine jump + độ lệch chuẩn cục bộ trong cửa sổ `±2` frame) để phân biệt pha *tĩnh chuẩn bị* với pha *chuyển động thực sự*, kèm tín hiệu `OCR`/`ASR` đã index trong SQLite khi câu mô tả có chữ/lời thoại.

### 6.5. Kiến trúc Bất đối xứng Local-First (Asymmetric Retrieval vs Grounding Backbones trên RTX 3060 6GB)

- **Ý tưởng cốt lõi:**
  - Ở **Stage-1 Retrieval** trên toàn corpus (`220`–`1000+` video), `SigLIP2-Base-224` đã quá đủ mạnh (`Recall@5 = 97.5%`, `Recall@20 = 99.5%`). Không cần nâng cấp Stage-1 cho toàn corpus.
  - Ở **Stage-2 Grounding**, hiện pipeline chỉ chạy trên **Top-12** video (hoặc thậm chí chỉ cần **Top-3/Top-5** sau Stage-2 VLM rerank). Với chỉ `3–5` video mỗi query (~`380–640` frames), **RTX 3060 6GB dư sức chạy tuần tự một backbone mạnh hơn** như `SigLIP2-SO400M-384` hoặc `PE-Core-L-336` (~`0.85–0.90 GB` VRAM FP16, cộng cache theo `video_id` trên đĩa).
  - Kết hợp đường curve của `SigLIP2-Base-224` + `1` backbone Stage-2 mạnh ngay trên local sẽ thu hẹp trực tiếp khoảng cách chất lượng `1-bb` vs `3-bb` ở các ca `B1` mà không cần đẩy tác vụ lên cloud.

### 6.6. Chiến lược Hai Mũi Nhọn: Mở rộng trần `Video Hit@1` + `Targeted VLM Chain Verification`

- **Phân tích ngân sách toán học:**
  - Nếu giữ `Video Hit@1 = 159/200`, để đạt `100/200` bắt buộc phải đúng `100/159 = 62.89%` chuỗi (rất gắt ở `K≥4`).
  - Ngược lại, Phase C với `Qwen2.5-VL-3B-Instruct` 4-bit NF4 trên RTX 3060 6GB đã chứng minh khả năng nâng `Video Hit@1` từ `80.00% → 96.67%` (peak VRAM `~4.87 GB` alloc / `5.26 GB` res). Nếu Stage-2 VLM nâng `Video Hit@1` trên 200q từ `159/200` lên `~180–185/200`, yêu cầu Given-Video để chạm `100/200` giảm ngay từ `62.89%` xuống còn **`~54–55%`**, đồng thời **cứu trực tiếp nhóm chuỗi đúng đang kẹt ở hạng video 2–5** (`55 - 44 = 11` ca sẵn có ở baseline).
- **Khai thác lại hạ tầng đã có trong [`vlm_reranker.py`](../../src/videntra/ranking/vlm_reranker.py#L205):**
  - Với các truy vấn `K≥4` có biên độ điểm DP thấp (chuỗi tốt nhất và chuỗi hạng 2 bám sát nhau), sinh `N-best` (`N=3..5`) chuỗi đa dạng trước khi thấy nhãn.
  - Dùng [`build_chronological_storyboard_with_meta`](../../src/videntra/ranking/vlm_reranker.py#L205) (đã có sẵn vẽ storyboard `2×4` từ keyframe JPEG trên đĩa kèm timestamp badge, chỉ tốn `~5–15 ms` CPU) để `Qwen2.5-VL-3B` NF4 chạy tuần tự ở pha sau nhằm: (a) chọn video đứng đầu chuẩn xác hơn trên Top-5, và (b) kiểm chứng/loại bỏ phương án nhầm lần xuất hiện ở nhóm `D`.

### 6.7. Bảng Lộ trình Ưu tiên (Sau khi có bảng chẩn đoán A/B1/B2/C/D của v4)

| Thứ tự | Can thiệp kỹ thuật | Mã nguồn chính liên quan | Chi phí Local (RTX 3060 6GB) | Nhóm lỗi nhắm tới & Tác động kỳ vọng |
|---:|---|---|---|---|
| **1** | **Sửa parity & chuyển DP sang PTS-space + truyền `relations_to_prev` + ablate `w_edge=0` + kích hoạt `frame_heads` có sẵn** | `alignment.py`, `span_grounder.py`, `unified_pipeline.py` | **0 VRAM**, CPU `< 5 ms`/query (chưa cần train lại ngay) | Cứu nhóm `C2`, `D` và giảm phình biên ở biên đầu/cuối |
| **2** | **2-Stage Coarse-to-Fine Exact LGBM ở `M=128` (bỏ blur nội suy `stride=2`) + Sampling đều theo PTS khi `direct_high_res`** | `span_grounder.py`, `unified_pipeline.py` | **0 VRAM**, CPU `~20–40 ms`/query | Khôi phục đỉnh nhọn cho sự kiện ngắn `K≥4` (`B1`/`B2`) |
| **3** | **Train lại Grounder v5 trên `train_clean` (`M ∈ {48..128}`, Voronoi-PTS features, 2D-Triangle ListNet + Asymmetric Over-Length Penalty + Inter-Clause Semantics + chọn epoch theo scorer serving)** | `train_grounder_v4_rank.py`, `span_grounder.py` | `~2.7 GB` VRAM (`~5–8 phút` train 3 seeds trên RTX 3060) | Cắt tận gốc `dur_ratio = 2.22×`, tăng mạnh `B1` & `K≥4` |
| **4** | **Margin-Gated Stage-2 VLM (`Qwen2.5-VL-3B` NF4) trên Top-5 video** | `vlm_reranker.py`, `unified_pipeline.py` | `~4.9 GB` VRAM (chạy pha riêng sau `unload()` LLM/Grounder) | Kéo `Video Hit@1` từ `159 → ~180+`, mở trần cứu chuỗi ở hạng 2–5 |
| **5** | **Asymmetric Stage-2 Visual Backbone (`SigLIP2-SO400M` / `PE-Core-L`) cho Top-3 video** | `unified_pipeline.py`, `encoders/` | `~0.9 GB` VRAM FP16 (chạy pha riêng / cache trên đĩa) | Nâng độ phân biệt hành động tinh tương đương mô hình `3-bb` ngay tại local |
