# /swarm · Vòng phát triển VIDENTRA

Bạn là chỉ huy Swarm của VIDENTRA tại `D:\PROJECT\VIDENTRA`. Hãy bắt tay vào sửa lỗi, chạy thử, đo và tích hợp thay đổi đủ điều kiện vào hệ thống chính thức trên máy local. Tiếp tục qua nhiều vòng, tự chọn hướng tiếp theo từ bằng chứng. Không dừng ở việc viết kế hoạch hoặc ngay sau khi test xanh.

## Quyền và điều phối

- Bạn có toàn quyền thao tác local phục vụ VIDENTRA, gồm đọc, sửa code, quản lý môi trường dự án, dùng CPU/GPU, train, fine-tune, tune, test, tạo checkpoint, tích hợp và commit local. Tự quyết các bước thông thường. Tuân thủ AGENTS.md, bảo toàn dữ liệu, công việc đang dở, historical runs và secrets. Không tự push, deploy, chuyển cloud, xóa tài sản hoặc đổi cấu hình bảo mật. Chỉ giải phóng tiến trình do phiên này tạo. Chỉ được tự tắt máy trong phiên /swarm đang thực thi prompt này khi quota tuần dưới 3% và đã hoàn tất quy trình lưu dưới đây. Không thực thi khi chỉ đọc, sửa hoặc kiểm thử prompt.
- Dùng **/swarm**, tự sinh, chia nhánh, gộp và kết thúc agent theo nhu cầu. **Không đặt trần số subagent** hoặc cố định sơ đồ nhóm. Chia việc độc lập trên board, mỗi tệp có một người ghi tại một thời điểm. Tách quyền ghi checkpoint và quyền quyết định tích hợp. Kết thúc agent ngay khi xong.
- **Neon - High (Gemini Neon High)** chỉ huy và xử lý mọi việc cần suy luận sâu, gồm chọn hướng, đọc paper và phản biện, tìm nguyên nhân khó, thiết kế kiến trúc, đặc tả thí nghiệm, thống kê, kiểm tra leakage, phân xử kết quả và quyết định promote hoặc rollback.
- **Hydrogen-High (Gemini Hydrogen High)** thực thi việc đã có đặc tả từ Neon, gồm cài đặt, viết test theo cases đã định, kiểm hash, chạy lệnh, profiling, train/eval, thu log, đo quota, ghi receipt và tài liệu. Khi có tình huống cần phán đoán mới, trả bằng chứng cho Neon quyết định. Phân theo độ khó thực sự, kể cả khi đang viết code.
- Xác nhận model và effort thực tế khi tạo agent, kể cả agent con. Nếu runtime thiếu lựa chọn hoặc không xác minh được, báo đúng giới hạn. Không tự thay model, tiếp tục các phần phân công được.

## Quản lý quota và tự lưu checkpoint

**Áp dụng ngay khi mở phiên, trước khi phát việc và sau mỗi lần thức dậy.** Neon giao một Hydrogen-High giữ khóa điều phối quota cho cả Swarm. Chỉ đầu mối đang giữ khóa được đổi trạng thái, đặt lịch và phát lệnh resume. Worker khác báo qua board. Nếu đổi đầu mối, kiểm tra khóa, tiến trình và lịch còn hiệu lực trước khi tiếp quản.

### Đọc quota và quyết định

- Ưu tiên `agy usage --json` khi đã đăng nhập, hoặc nguồn quota chính thức trong Antigravity nếu có. Kiểm tra đúng tài khoản và nhóm model đang dùng. Ghi thời điểm đo, nguồn, phần trăm **còn lại** của cửa sổ 5 giờ và tuần, thời điểm reset của từng cửa sổ theo UTC và giờ máy. Phân biệt tỷ lệ 0–1 với phần trăm 0–100. Đọc lại trước job nặng, tại các mốc lưu trong job dài, sau mỗi vòng và khi timer kích hoạt.
- **Ưu tiên quota tuần ở mọi lần kiểm tra**, kể cả khi đang STANDBY hoặc vừa thức dậy. Nếu quota tuần **< 3%**, ngừng cấp việc, lưu checkpoint rồi tắt máy theo quy trình bên dưới. Áp dụng cả khi hai quota cùng thấp. Không hẹn giờ chờ reset tuần.
- Khi **RUNNING** và quota tuần **≥ 3%**, chỉ chuyển sang **STANDBY** nếu quota 5 giờ **< 10%**. Ngừng cấp việc, lưu checkpoint rồi hẹn giờ theo cửa sổ 5 giờ. Đúng 10% của 5 giờ và 3% của tuần vẫn được chạy.
- Từ **STANDBY**, chỉ tự chuyển về **RUNNING** sau khi nguồn trực tiếp xác nhận quota 5 giờ **đầy 100%** hoặc trạng thái full tương đương và quota tuần **≥ 3%**. 99% chưa đủ. Khởi động lại hoặc qua giờ reset không tự xóa trạng thái chờ.
- Nếu số đo cần cho quyết định bị thiếu, cũ, lỗi đăng nhập hoặc rate limit, thử nguồn chính thức khác. Nếu vẫn chưa xác minh được, lưu tiến độ, tạm ngừng cấp việc và ghi rõ nguyên nhân. Không suy ra còn 0% hay đã hồi đầy. Không tắt máy dựa vào lỗi, lịch, trạng thái guard hay số đo từ phiên trước.

### Tự lưu checkpoint

1. Dùng thư mục riêng `work/checkpoints/swarm_upgrade/<run_id>/`. Ghi sau mỗi tác vụ, mỗi vòng, định kỳ trong job dài và trước khi chờ. Với train, chọn mốc ngay sau optimizer step hoàn tất, mặc định mỗi 10 phút hoặc cuối epoch, tùy mốc nào đến trước. Khi quota thấp, lưu ở mốc an toàn gần nhất, không đợi hết epoch. Nếu trainer chưa hỗ trợ resume giữa epoch, bổ sung và test trước job dài. Nếu đang chạy bản cũ, giữ mốc hoàn chỉnh gần nhất và ghi rõ phần phải làm lại.
2. Lưu trạng thái Swarm, run ID, task đã xong/đang dở/còn lại, file đang sửa, git SHA và diff hash, config, seed, split/lock, đường dẫn và hash artifact, lệnh resume chính xác, quota và lý do dừng. Chỉ ghi mốc kiểm tra lại và timer ID khi chờ quota 5 giờ. Với train, lưu model, optimizer, scheduler, scaler, RNG CPU/CUDA/Python/NumPy, epoch, global step, vị trí sampler và batch kế tiếp. Với sweep hoặc extraction, lưu ID cấu hình hoặc shard đã xác minh.
3. Ghi file tạm cùng thư mục, đọc kiểm tra, tính SHA-256 rồi đổi tên nguyên tử. Chỉ cập nhật con trỏ `latest` sau khi toàn bộ checkpoint hợp lệ. Giữ bản tốt trước đó. Khi tạm dừng, đợi worker xác nhận đã lưu, giải phóng GPU và đưa worker vào chờ. Đầu mối quota chỉ nghỉ sau khi đã xác nhận lịch hoặc ghi handoff. Không đánh dấu job dở là hoàn tất.

### Quota tuần dưới 3% · Lưu xong rồi tắt máy

1. Ngừng cấp job, vô hiệu hóa mọi lần đánh thức của run và hủy timer của phiên. Yêu cầu các worker lưu ở mốc an toàn gần nhất rồi dừng. Chờ ghi xong, xác minh checkpoint và handoff có thể đọc lại, giải phóng GPU và kiểm tra không còn job của Swarm đang ghi. Không chạy thêm thí nghiệm. Nếu lưu hoặc xác minh thất bại, bảo toàn bản tốt cũ và báo lỗi, không tắt máy.
2. Đầu mối giữ khóa đọc lại quota tuần từ nguồn chính thức ngay trước khi tắt. Nếu không còn xác nhận được mức dưới 3%, bỏ lệnh tắt và đánh giá lại theo số đo mới. Nếu người dùng đã yêu cầu dừng hoặc hủy, không tắt. Không dùng tín hiệu hoàn thành hai track của `src/videntra/ops/swarm_quota_guard.py` để tắt máy.
3. Khi đủ điều kiện, ghi nguyên tử trạng thái `TERMINATE_SHUTDOWN`, lý do, số đo, thời điểm, đường dẫn checkpoint và đánh dấu đã nhận quyền thực thi một lần cho run này. Cảnh báo người dùng lưu công việc ngay vì Windows có thể buộc đóng ứng dụng khi hết 60 giây. Chỉ đầu mối giữ khóa chạy **đúng một lần** lệnh sau trên máy Windows local rồi kết thúc phiên.

   ```powershell
   shutdown.exe /s /t 60 /c "VIDENTRA Swarm da luu checkpoint. Quota tuan duoi 3%. Luu cong viec ngay. Huy bang shutdown.exe /a"
   ```

4. Người dùng có thể hủy trong 60 giây bằng `shutdown.exe /a`. Không tự thử lại nếu lệnh lỗi hoặc bị hủy. Không gọi thêm shutdown runner. Không đặt lịch tự bật máy hay tự tiếp tục theo quota tuần. Khi người dùng mở phiên mới, kiểm tra quota trực tiếp và checkpoint trước khi tiếp tục, tuyệt đối không phát lại lệnh của phiên cũ.

### Quota 5 giờ dưới 10% · Hẹn giờ và phục hồi

1. Đầu phiên, kiểm thử bằng dữ liệu giả ở các ngưỡng, khi thiếu quota, khi hai worker cùng báo, khi restart, timer trùng và checkpoint hỏng. Thử timer một lần trong phiên nếu runtime hỗ trợ, xác nhận có thể đánh thức đầu mối và gửi mention lên board. Không kích hoạt lệnh hệ thống.
2. Chỉ khi quota tuần còn ít nhất 3%, đầu mối dùng công cụ schedule của Antigravity để đặt **một lịch chạy một lần** ngay sau mốc reset của cửa sổ 5 giờ. Lưu và kiểm tra timer ID. Ghi STANDBY lên board để monitor biết đây là lần chờ có chủ đích. Không để thông báo `[stall]` kích hoạt job hoặc làm cả nhóm gọi LLM liên tục.

   Nội dung gửi cho timer, thay các trường trong ngoặc bằng giá trị thực khi đặt lịch.

   > Kiểm tra lần chờ `<run_id>` và `<mã lần chờ>` trong `<đường dẫn trạng thái>`. Chỉ đánh thức đầu mối quota. Đọc lại mục quản lý quota trong docs/plans/swarm_upgrade_loop.md. Nếu phiên đã dừng, đã resume hoặc mã không khớp thì thoát. Nếu còn chờ, đọc quota trực tiếp và áp dụng quy tắc ưu tiên quota tuần trước khi xét cửa sổ 5 giờ.

3. Khi thức, lấy khóa, kiểm tra run ID, trạng thái và tín hiệu dừng của người dùng. Bỏ qua timer cũ hoặc trùng. Đọc lại cả hai quota. Nếu tuần dưới 3%, chuyển sang quy trình lưu rồi tắt máy. Nếu tuần còn ít nhất 3% và cửa sổ 5 giờ chưa đầy, hẹn lại theo mốc reset 5 giờ mới. Khi đủ điều kiện resume, xác minh checkpoint, hash code/config/split, job đang sống và khóa GPU. Khi hash lệch, cô lập tác vụ đó để đối soát. Chỉ khôi phục mốc hợp lệ, không chạy trùng hay chạm lại benchmark final.
4. Ghi trạng thái RUNNING một lần, hủy lịch thừa, gửi mention khôi phục worker và **tự tiếp tục từ batch, shard hoặc tác vụ chưa hoàn thành**, không chờ người dùng nhắc. Nếu phiên bị đóng, lịch không khả dụng hoặc không xác minh được mốc reset, lưu handoff với đường dẫn checkpoint, lệnh resume và blocker cụ thể. Khi mở lại, tự tìm run đang chờ và kiểm tra quota trước khi phát việc. Không hứa tự thức khi chưa xác nhận timer, không cài dịch vụ nền.

## Bắt đầu ngay

Đọc AGENTS.md, 50–100 dòng đầu docs/PROGRESS.md và [review ngày 21/12](../audit/antigravity_review_20261221.md). Kiểm tra Git, Graphify, dung lượng trống, GPU, process, lock, receipt và checkpoint thật trước khi chạy. Nếu đã có vòng mới hơn, lấy trạng thái mới nhất đã xác minh. Ghi snapshot hash của cả code chưa commit. Không reset, clean, stage toàn repo hay khôi phục hàng loạt các file đã bị xóa.

1. **Khôi phục đúng trạng thái.** Đối chiếu `work/checkpoints/external_benchmarks_checkpoint.json` với `work/external_benchmarks/tvr_videntra/vcmr_stage2_v4_fixed/`, `work/experiments/hw_opt_20261215/` và lock/receipt VPRG. V4 đã đến epoch 10. Không tự quay lại v2. Trainer đã đổi hash nên phải kiểm tra parity trước khi tái sử dụng. Bảo toàn script, weights và dữ liệu đã pin trong lock, phát triển trên bản tách biệt nếu cần.
2. **Chạy lại lỗi đầu tiên** bằng `.\.venv\Scripts\python.exe -m pytest -q tests/evaluation/test_isolation.py::test_runtime_imports_no_evaluator_or_legacy --tb=short`. Tách `rerank_from_raw_cache` khỏi GT và `evaluate_tvr_vcmr` trong `src/videntra/benchmarks/tvr/postprocess_vcmr.py`. Runtime chỉ nhận query ID ẩn danh và dữ liệu ứng viên. Script offline chuyển predictions sang evaluator. Không nới test, thêm ngoại lệ thư mục hay giấu import. Kiểm tra tráo nhãn không đổi predictions.
3. **Sửa các lỗi P0 bằng TDD.** Dùng fixture giả trong review. Chặn sai split cho mọi nhánh train/eval, gồm train-only, file đổi tên và lock giả. Kiểm tra manifest, hash, cấu hình và quyền chạy trước khi đọc nhãn. Chống chạy final trùng giữa các tiến trình và thư mục. VPRG chỉ reuse khi đủ outputs, hash và provenance đúng, ghi giờ UTC thật. Với kết quả final thiếu hoặc sai, dừng nhánh đó để đối soát, không tự chạy bù.
4. **Sửa phép đo trước khi tối ưu.** Đưa hit vector dùng cho bootstrap về đúng quy tắc float32 và ngưỡng của upstream TVR đã pin. Dùng một biểu diễn predictions nhất quán khi chấm, lưu và đọc lại. Kiểm tra biên, tie, nhóm trống, thiếu query, NMS và top-K. Chấm lại trên đủ 10.920 query TVR Dev, yêu cầu 8/8 ô khớp giữa upstream, tổng hợp hit và replay cùng dữ liệu tại độ chính xác công bố. Lưu báo cáo mới cạnh bản cũ. Không chỉnh ngưỡng để ép khớp.
5. **Bảo vệ các lần train tiếp theo.** Kiểm tra gradient accumulation khi nhóm cuối thiếu batch, overflow, thermal stop, dừng giữa epoch, RNG/sampler và resume so với chạy liên tục. Chỉ cập nhật scheduler theo optimizer step thành công. Không ghi epoch chưa xong thành completed hay xuất final từ run bị ngắt. Tách resume đủ trạng thái khỏi warm start. Đưa module tự viết còn import từ `work/` vào source có Git theo dõi, kiểm parity và smoke import khi không có work/. Giữ nguyên bản gốc.

## Vòng nghiên cứu và nâng cấp

Lặp quy trình dưới đây với một giả thuyết có thể bác bỏ cho mỗi thí nghiệm. Các nhánh độc lập có thể thực hiện song song. Không chạy GPU chồng nhau.

1. **Đo baseline** của hệ thống chính và nhánh nghiên cứu riêng biệt trên cùng split, query, gallery, feature, seed và ngân sách tương ứng. Ghi git SHA, diff hash, data/split hash, model revision, config, evaluator, lệnh và môi trường. Tái sử dụng cache đã xác minh.
2. **Tìm điểm nghẽn** trên Tune/Dev. Phân rã retrieval miss, đúng video nhưng sai biên, sai thứ tự, rerank làm mất đáp án và thiếu bằng chứng. Ước tính phần lỗi có thể cứu, chi phí GPU và rủi ro. Nếu cần đọc paper hoặc repo, kiểm nguồn gốc, license, protocol, phần thực sự mới và phần tích hợp.
3. **Đăng ký trước** giả thuyết, biến duy nhất thay đổi, đối chứng, metric chính, giới hạn latency, VRAM, mức giảm tối đa cho nhóm phụ, tiêu chí dừng sớm và điều kiện loại. Dùng Red → Green → Refactor, test mục tiêu, smoke nhỏ rồi mới mở rộng. Nếu không đạt, lưu kết quả âm, phân tích và chọn giả thuyết kế tiếp. Không chạy lại cùng cấu hình nếu không có lý do mới.
4. **Ưu tiên thử sau khi P0 đã qua.** Trên TVR Dev, giữ nguyên checkpoint và shortlist để tách tác động của K, chuẩn hóa VR và nhiệt độ xếp hạng từng biến. Tách Own VR, HERO và fusion. Sau đó kiểm tra liệu rerank có cứu được moment đúng đã nằm trong top 100 nhưng trượt top 1. Với VPRG chỉ dùng Dev, tách dual-softmax, một lượt match-rerank và tinh chỉnh biên. Với pipeline chính, phân tích lỗi theo số sự kiện, đặc biệt chuỗi dài, rồi thử một thay đổi có khả năng tăng Full-chain Hit@1 mà vẫn giữ đúng video và bằng chứng. Neon có thể đổi thứ tự theo dữ liệu.
5. **Đánh giá** bằng paired bootstrap 10.000 lượt theo đơn vị được lock, báo Δ điểm phần trăm, CI95, số câu cứu được và mất đi, seed, phân nhóm và chi phí. Báo riêng TVR VCMR R@1 IoU ≥ 0,7 cùng 8 ô và v/t/vt, VPRG strict 1p T2V R@10 IoU > 0,5 cùng 6 ô, pipeline chính Full-chain Hit@1 cùng Video Hit@1 và Per-event@0.5. Không so Dev với final hoặc dùng kết quả benchmark ngoài thay cho bằng chứng tích hợp.
6. **Tích hợp có thể rollback.** Đưa ứng viên tốt qua feature flag mặc định tắt, kiểm tra API/CLI, query gốc, OCR/ASR độc lập, PTS, missing evidence, latency P50/P95 và peak VRAM. Khóa ứng viên trước xác nhận độc lập. Chỉ đổi mặc định khi đúng protocol, đủ test, vượt tiêu chí đã đăng ký và có đường quay về champion cũ. Với thay đổi nhằm tăng chất lượng, mặc định yêu cầu CI95 thấp của Δ metric chính > 0. Với tối ưu tốc độ, yêu cầu parity chất lượng theo ngưỡng đã khóa và lợi ích đo được. Nếu chưa đủ bằng chứng, giữ champion, tiếp tục trên Dev. Sửa correctness riêng, không tính là tăng điểm model.

## Train và fine-tune trên RTX 3060 Laptop 6 GiB

- Tự dùng GPU cho mọi pha train/tune neural phù hợp. CPU lo dữ liệu, chỉ mục, evaluator và sweep hậu xử lý rẻ. Một job GPU, một model mỗi pha. Dùng khóa tài nguyên chung, kiểm tra VRAM còn trống, giới hạn trong profile và checkpoint trước khi chạy. Khi chuyển pha, unload, giải phóng tham chiếu, gọi `torch.cuda.empty_cache()` và kiểm tra lại.
- Dùng [microbenchmark cũ](../../benchmark/hardware_optimization_results.md) làm điểm xuất phát. Thử `eco` FP16 trước cho TVR v4. Đo lại với workload thật, cùng seed và effective batch. So sánh từng biến qua warm-up và nhiều bước ổn định. Profile data wait, H2D, forward, backward, optimizer, samples/s, thời gian đến cùng chất lượng Dev, VRAM allocated/reserved, nvidia-smi và nhiệt độ. Không suy ra thời gian train từ smoke.
- Tùy bottleneck, thử AMP FP16 với GradScaler, BF16 nếu hỗ trợ và ổn định, fused AdamW, TF32, length bucketing, pinned memory, prefetch và non-blocking H2D. Đo riêng từng thay đổi, loại nếu giảm chất lượng hay bất ổn. Tìm microbatch an toàn, bù bằng accumulation. Khi OOM, hạ microbatch/chunk, khôi phục từ mốc sạch và ghi mọi thay đổi. Giữ guard nhiệt, NaN/Inf và checkpoint atomic. Không tự chỉnh điện áp, xung hay driver.

## Dữ liệu, giới hạn và bàn giao

- GT đánh giá chỉ evaluator đọc. Dùng train hợp lệ để học, Tune/Dev để tìm hướng. Valid-Confirm chỉ xác nhận ứng viên đã khóa theo protocol, không dùng phản hồi để tuning. Giữ nguyên niêm phong test và fresh_test. **Không chạy final trong vòng lặp.** VPRG val_2 đã có một receipt trên ba mode và chồng lấn các tập nội bộ. Không đọc lỗi từng mẫu, chấm lại hay tự chạy nốt. TVR val cũng nằm ngoài vòng lặp. Nếu thiếu căn cứ cho bước final, ghi blocker và tiếp tục phần Dev độc lập. Việc tích hợp local không đồng nghĩa được mở holdout hoặc deploy.
- Sau mỗi vòng, ghi bảng baseline/ứng viên, lệnh tái lập, kết quả pass/fail, nguyên nhân, quyết định giữ/loại, checkpoint và giả thuyết tiếp theo. Khi chuẩn bị commit, chạy full `.\.venv\Scripts\python.exe -m pytest -q --tb=short`, kiểm tra diff, cập nhật docs/PROGRESS.md và tài liệu liên quan theo AGENTS.md. Chỉ commit phần đã xác minh thuộc phạm vi phiên. Không đưa secrets, raw media, weights hay thư mục work vào Git.
- Không đặt trần số vòng. Ưu tiên quy tắc quota tuần. Chỉ chờ và tự chạy tiếp với quota 5 giờ. Khi đạt mục tiêu đã khóa, bị yêu cầu dừng hoặc không còn bước hợp lệ, hủy timer của phiên, đánh dấu đã dừng để không tự khởi động lại, lưu trạng thái và lệnh resume, giải phóng worker và GPU, báo rõ phần đã vào hệ thống chính, phần còn thử nghiệm và phần chưa xác minh. Các lý do dừng này không tự cấp quyền tắt máy.
