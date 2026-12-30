# Prompt Antigravity — VIDENTRA sau P0–P6

Hãy trực tiếp triển khai P7–P12 trong repo VIDENTRA. Mục tiêu là để người bảo trì sửa một stage độc lập, tái sử dụng logic thực nghiệm qua API rõ ràng và tin được kết quả CI. Đọc `AGENTS.md`, 50–100 dòng đầu `docs/PROGRESS.md`, phần liên quan trong `PROJECT.md` và [cây thư mục đích P0–P6](antigravity_maintainability_refactor.md). Dùng `executing-plans` nếu có. Không làm lại các bước đã đạt.

## Giới hạn

- Làm trên nhánh local riêng từ trạng thái hiện tại. Ghi nhận HEAD, staged, unstaged và untracked. Giữ nguyên sửa đổi có trước. Không reset, clean, stash, push, tạo PR, merge hay thay đổi cài đặt GitHub. Repo có bot tự merge khi chủ repo push nhánh.
- TDD cho từng thay đổi. Ghi nhận hành vi cũ bằng fixture trước khi tách. Viết test cho ranh giới mới, xác nhận đỏ đúng nguyên nhân, sửa tối thiểu rồi kiểm tra xanh. Dùng CPU local, dữ liệu tổng hợp, mock và thư mục tạm. Không train, gọi cloud, chạy benchmark thật hoặc đọc split niêm phong.
- Bảo toàn API, CLI, SSE, mặc định, thứ tự hòa điểm, scoring, Champion, seed, timestamp PTS, provenance, kiểm soát Zero Leakage và đường dẫn cũ. Không sửa nội dung hay xuống dòng của `scripts/eval_vprg_benchmark.py` và `scripts/extract_vprg_pel_features.py` đã khóa SHA-256. Không thay hash để hợp thức hóa thay đổi. Giữ nguyên dữ liệu, model, receipt và checkpoint.
- Tự tiếp tục qua các bước độc lập. Khi có xung đột hoặc thiếu quyền, ghi rõ phần bị chặn. Không bỏ assertion, thêm skip, sửa expected theo output mới hay hạ tiêu chuẩn CI để qua test.

## P7 — Đo lại các phụ thuộc

- [ ] Mốc đối chiếu `b4d4162` có 67 cạnh import giữa script/runner, 34 script thực thi ở cấp gốc ngoài 50 shim, sáu module stage nhận `pipeline: Any`. Đo lại trên HEAD. Dùng kết quả đo làm baseline, không hard-code các con số vào test.
- [ ] Mở rộng `tests/test_architecture_invariants.py` với AST cho cả `scripts/` và `experiments/`. Theo dõi import tương đối, import trong hàm, import theo tên file, alias và đích `_TARGET` của shim. Báo riêng quan hệ chuyển tiếp, caller thực, tên riêng bắt đầu bằng `_`, vòng import và import ngược. Tách số đo ban đầu khỏi số đo đã giải quyết alias. Ghi giới hạn với import động.
- [ ] Thêm fixture nhỏ chứng minh bộ kiểm tra bắt được vòng qua shim, chấp nhận wrapper tương thích và phát hiện cạnh mới ngay cả khi tổng số cạnh giảm. Nếu phải giữ ngoại lệ, chỉ chấp nhận từng cặp module đã giải thích. Không miễn cả thư mục.

## P8 — Đưa logic dùng chung về thư viện

- [ ] Bắt đầu với `experiments/ablations/run_phase9_ablations.py` và `scripts/run_corrected_relocalization_ablation.py`. Lần theo `_load_tune200_workload`, `_hardware_info` và `_load_calibrator` tới mọi caller. Đối chiếu chữ ký, định dạng artifact và hành vi khi thiếu file trước khi gộp các hàm trùng tên.
- [ ] Đặt loader đặc thù dataset vào `src/videntra/benchmarks/`, telemetry vào `runtime/` và logic calibration vào module sở hữu nó. Truyền đường dẫn, split và cấu hình tường minh. Tách nhãn dành cho evaluator khỏi đường retrieval. Dùng fixture thay dữ liệu Tune thật.
- [ ] Xử lý tiếp các cụm TVR, VPRG, training và diagnostics theo số caller. Chuyển caller sang API công khai. Giữ shim cũ cho người dùng bên ngoài. Không dùng import động để giấu cạnh, không sao chép thuật toán từ script đã khóa. Tách riêng ngoại lệ do hash hoặc đóng gói worker.
- [ ] Bổ sung `tests/scripts/test_shared_script_library.py` kiểm tra đầu ra, lỗi thiếu dữ liệu và import không kích hoạt model hoặc cloud. Mục tiêu là loại hết import dùng runner khác làm thư viện ở phần có thể sửa an toàn. Báo từng ngoại lệ còn lại kèm vị trí, lý do và cách tháo gỡ.

## P9 — Tách stage khỏi trạng thái toàn pipeline

- [ ] Bắt đầu từ `src/videntra/pipelines/visual_stage.py`, sau đó kiểm tra `query_stage.py`, `lexical_stage.py`, `lean_cascade.py`, `rerank_stage.py` và `localization_finalize_stage.py`. Liệt kê thuộc tính mỗi stage đọc, ghi và phương thức nội bộ nó gọi. Ưu tiên tách các hàm thuần và tận dụng kiểu kết quả trong `pipelines/context.py`.
- [ ] Truyền input theo request, dependency hẹp và callback cần thiết. Để orchestration quản lý việc nạp model, cache và vòng đời tài nguyên. Không thay `Any` bằng kiểu của cả pipeline, một Protocol khổng lồ, dict chứa toàn bộ trạng thái hoặc lớp bọc truy cập ngược qua `self.pipeline`.
- [ ] Giữ `retrieval/unified_pipeline.py` làm điểm vào tương thích. Tách tiếp phần tính toán trong constructor và các hàm dài nếu xác định được trách nhiệm độc lập. Không đặt chỉ tiêu số dòng. Mỗi stage đã tách phải chạy test riêng với fake nhỏ, không khởi tạo `UnifiedMultimodalSearchPipeline`.
- [ ] Mở rộng `tests/retrieval/test_pipeline_stages.py` và `tests/retrieval/test_pipeline_characterization.py`. Kiểm tra fast exit, lean thành công, lean trả None rồi fallback, lazy encode đúng số lần, filters, thiếu OCR/ASR, thứ tự callback, kết quả và diagnostics sau hai request liên tiếp. Kiểm tra CLI, API và SSE bằng test parity hiện có.

## P10 — Hoàn thiện thư mục

- [ ] Đối chiếu mục 7–8 của `scripts/README.md` với file thật. Lập bảng đường dẫn cũ → đích → caller → test. Đặt runner nghiên cứu theo dataset trong `experiments/tvr/`, `experiments/vprg/`, `experiments/videocomp/` hoặc nhóm ablation, diagnostics khi phù hợp. Lệnh vận hành vào đúng nhóm dưới `scripts/` theo AGENTS.md. Chỉ tạo thư mục có code thực tế.
- [ ] Kiểm tra `__file__`, working directory, subprocess, import trực tiếp, mock, CI và cách đóng gói worker trước khi chuyển. Duy trì entry point cũ bằng shim mỏng. Giữ hai script đã khóa tại chỗ. Cập nhật `tests/scripts/test_entrypoint_parity.py` để kiểm tra đường dẫn cũ và mới bằng fixture, không gọi tác vụ thật.

## P11 — Xử lý lượt CI trùng lặp

- [ ] Đối chiếu `.github/workflows/ci.yml`, [push run đạt](https://github.com/LongLeVuHuy/VIDENTRA/actions/runs/52596610764) và [PR run trùng](https://github.com/LongLeVuHuy/VIDENTRA/actions/runs/52596646181). Lượt PR từng ở trạng thái `action_required`, sau đó `failure` với 0 job. Kiểm tra tài liệu hiện hành của GitHub về PR do `GITHUB_TOKEN` tạo trước khi chọn thiết kế.
- [ ] Giữ tính năng tạo hoặc tái sử dụng PR cho mọi nhánh ngoài main do chủ repo push. Test bản kết hợp với main. Chỉ merge nếu test đạt, cùng repo, đúng chủ, đúng head và base đã test, PR mở và không phải draft. Nếu có push mới hoặc main thay đổi, kết quả cũ không được phép merge.
- [ ] Giữ CI cho main, PR mở thủ công và fork ngay khi mở hoặc cập nhật. Không cấp quyền ghi cho job chạy code PR, không checkout code không tin cậy trong `pull_request_target`, không tự phê duyệt lượt chạy và không thêm PAT. Nếu giải pháp cần GitHub App hoặc quyền mới, giữ luồng đang chạy và mô tả chính xác cấu hình cần xin phép.
- [ ] Kiểm tra YAML, shell và điều kiện workflow bằng dữ liệu giả cho push hợp lệ, fork, người khác push, draft, test lỗi, SHA cũ và PR trùng. Phân biệt xác minh local với kiểm chứng thật trên GitHub.

## P12 — Nghiệm thu

- [ ] Chạy test mục tiêu sau từng thay đổi. Trước khi chốt, chạy `.venv/Scripts/python.exe -m pytest -q`, `python -m videntra doctor` bằng cùng môi trường và `git diff --check`. Kiểm tra checkout sạch theo `CONTRIBUTING.md`, xác nhận module được import từ bản sạch. Giữ kiểm tra evaluator TVR đúng commit và SHA. Đối chiếu mốc 1.530 passed, 6 skipped trên bản sạch, giải thích mọi thay đổi.
- [ ] Cập nhật `PROJECT.md`, `scripts/README.md`, `docs/PROGRESS.md` và hướng dẫn CI nếu thay đổi. Chạy `graphify update .` sau thay đổi cấu trúc. Dọn file tạm và commit local theo nhóm trách nhiệm, chỉ bao gồm phần tự sửa.
- [ ] Báo cáo bằng tiếng Việt. Nêu kết quả từng bước, bảng số liệu trước/sau trên cùng phương pháp đo, các dependency còn lại kèm file và dòng, test đã chạy, phần chưa xác minh và danh sách commit. Không tuyên bố hoàn tất nếu còn lỗi chưa xử lý.
