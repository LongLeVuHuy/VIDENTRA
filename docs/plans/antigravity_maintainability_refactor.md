# Prompt cho Antigravity — Tái cấu trúc VIDENTRA để dễ bảo trì

Bạn là kỹ sư phụ trách bảo trì VIDENTRA. Hãy **trực tiếp sửa mã nguồn, viết test và xác minh** trong repo hiện tại. Mục tiêu là để người mới lần được đường đi của một truy vấn từ CLI/API đến kết quả, thay một stage mà không phải sửa nhiều phần khác, và chạy được các công cụ nghiên cứu từ một bản checkout sạch.

Đọc `AGENTS.md`, 50–100 dòng đầu `docs/PROGRESS.md` và phần liên quan trong `PROJECT.md`. Dùng `executing-plans` nếu có. Thực hiện tuần tự P0–P6. Sau mỗi bước đạt kiểm tra, tự tiếp tục. Nếu vướng ở một hạng mục, bảo toàn phần đang làm, ghi rõ nguyên nhân và tiếp tục các hạng mục độc lập an toàn. Đừng dừng ở bản phân tích hoặc đề xuất cây thư mục.

## Ràng buộc xuyên suốt

- Giữ nguyên hành vi quan sát được của CLI, Python SDK, FastAPI, SSE, đường dẫn import công khai, định dạng artifact, checkpoint, cấu hình mặc định và kết quả xếp hạng. Giữ cả fast, lean VPG và fallback. Không thay model, công thức, ngưỡng, feature flag, seed hoặc Champion để làm test qua.
- Chỉ dùng fixture tổng hợp nhỏ, mock và CPU local cho refactor. Không train, tải model, gọi cloud, chạy benchmark thật hay mở các split niêm phong. Giữ nguyên Zero Leakage, PTS, frame ledger, original query, missing evidence, provenance và receipt.
- Tôn trọng mọi thay đổi có trước, kể cả file đã bị xóa, staged và untracked. Không reset, clean, stash, checkout đè, `git add .`, force-push hay tự khôi phục file. Không xóa dữ liệu, lịch sử thực nghiệm hoặc script chỉ vì không thấy import. Không tự commit nội dung có sẵn của chủ repo. Nếu cần đưa một file có sẵn vào Git, liệt kê chính xác file và xin phép riêng. Không push.
- Tách theo trách nhiệm. Ưu tiên module đã có. Tránh đổi tên hàng loạt, tạo thư mục rỗng, chuyển nguyên khối code sang file khác, hoặc truyền toàn bộ pipeline qua `Any`, `**locals()` hay một dict khổng lồ để che dependency. Giữ diff nhỏ, không trộn format toàn repo.

## Cấu trúc thư mục đích

Dùng cây sau để quyết định nơi đặt code ở P2–P5. Các nhánh trong `data/` phản ánh bố cục hiện có trên máy. Các nhóm code mới chỉ tạo khi có triển khai và test đi kèm. Giữ các module chuyên biệt đang hoạt động dù sơ đồ rút gọn không liệt kê mọi file.

```text
VIDENTRA/
├── src/videntra/                  # Thư viện Python dùng chung
│   ├── core/                      # Kiểu và interface dùng xuyên domain khi cần
│   ├── contracts/                 # Schema và validation hiện có
│   ├── config/                    # Đọc cấu hình và phân giải đường dẫn
│   ├── registry/                  # Đăng ký dataset và asset
│   ├── ingestion/                 # Tiếp nhận và decode video
│   ├── sampling/                   # Chọn frame
│   ├── timeline/                   # PTS và ánh xạ frame
│   ├── indexing/                   # Xây dựng chỉ mục
│   ├── storage/                    # Adapter lưu trữ và feature store
│   ├── query/                      # Phân tích truy vấn
│   ├── encoders/                   # Mã hóa văn bản, ảnh và video
│   ├── ocr/                        # Nhận dạng chữ
│   ├── asr/                        # Nhận dạng lời nói
│   ├── evidence/                   # Chuẩn hóa bằng chứng
│   ├── relations/                  # Quan hệ giữa các thực thể
│   ├── retrieval/                  # Truy hồi ứng viên theo từng nguồn
│   ├── fusion/                     # Kết hợp bằng chứng giữa các nguồn
│   ├── ranking/                    # Xếp hạng và rerank
│   ├── localization/               # Định vị sự kiện theo thời gian
│   ├── pipelines/                  # Điều phối stage, nhánh fast, lean và fallback
│   ├── evaluation/                 # Metric và evaluator
│   ├── benchmarks/                 # Adapter và protocol đặc thù benchmark
│   ├── runtime/                    # Thiết bị, bộ nhớ, cache và telemetry
│   ├── ops/                        # Tiện ích vận hành
│   ├── api/                        # FastAPI và SSE
│   └── cli/                        # Các lệnh CLI, duy trì videntra.cli:main
├── experiments/                    # Mã chạy từng nghiên cứu
│   ├── activitynet/
│   ├── videocomp/
│   ├── vprg/
│   ├── tvr/
│   ├── ablations/
│   └── diagnostics/
├── scripts/                        # Lệnh vận hành mỏng, gọi thư viện
│   ├── prepare/
│   ├── train/
│   ├── evaluate/
│   ├── benchmark/
│   └── maintenance/
├── configs/                        # File cấu hình và preset
├── data/                           # Dữ liệu cục bộ
│   ├── datasets.json               # Registry cục bộ do DatasetRegistryManager quản lý
│   ├── datasets/                   # Mỗi dataset một thư mục theo ID
│   │   ├── activitynet/            # media, annotations, keyframes, provenance, snapshots
│   │   ├── youcook2/               # media, annotations, keyframes, provenance, snapshots
│   │   └── tvr/                    # annotations, downloads, features
│   ├── processed/                  # Artifact phục vụ truy hồi
│   │   ├── catalog/                # SQLite corpus_metadata.db
│   │   ├── visual_keyframes/       # FAISS và embedding keyframe
│   │   ├── visual_clips/           # Chỉ mục clip, subclip và manifest
│   │   └── text_evidence/          # Chỉ mục OCR, ASR và caption
│   └── cache/
│       ├── query_embeddings/       # Vector truy vấn
│       ├── query_plans/            # Kết quả phân rã truy vấn
│       └── calibration/            # Tham số hiệu chỉnh
├── models/                         # Trọng số và tài nguyên model cục bộ
├── work/                           # Artifact của từng lần chạy
│   ├── checkpoints/
│   ├── experiments/
│   └── external_benchmarks/
├── benchmark/                      # Báo cáo, protocol lock và receipt đã chọn
├── tests/                          # Test theo domain tương ứng với source
└── docs/                           # Kiến trúc, hướng dẫn, kế hoạch và nhật ký
```

### Quy tắc sắp xếp và bảo toàn dữ liệu

1. **Chuyển code theo nơi sử dụng.** Logic tái sử dụng đặt trong `src/videntra/`. Lệnh dùng thường xuyên đặt trong `scripts/`. Runner riêng cho một giả thuyết hoặc dataset đặt trong `experiments/`. Kết quả chạy giữ ở `work/`. Thư viện và đường phục vụ không được import ngược từ hai thư mục chứa runner.
2. **Bảo toàn import cũ.** Nếu tách `pipelines/` hay `fusion/`, giữ đường dẫn công khai qua lớp chuyển tiếp mỏng tại `retrieval/unified_pipeline.py` và `retrieval/fusion.py` khi cần. Nếu chuyển `cli.py` thành package, xuất `main` qua `cli/__init__.py`, kiểm tra cả `videntra` và `python -m videntra`. Tránh để `cli.py` và `cli/` cạnh tranh cùng tên. Giữ nguyên `test_queries/`, `validation/` và các run cũ trong `work/`.
3. **Giữ dữ liệu tại chỗ.** Không di chuyển, đổi tên, tái tạo, xóa hay tự đưa vào Git dữ liệu dưới `data/`, `models/`, `work/`. Không chạy migration, rebuild index hoặc dọn cache trong đợt này. Giữ các ngoại lệ đang được Git quản lý. Các dataset có thể có cấu trúc con khác nhau. Không tạo thêm thư mục dữ liệu chỉ vì có runner cùng tên.
4. **Dùng đường dẫn hiện có.** Tra `src/videntra/config/paths.py`, `src/videntra/registry/datasets.py` và `.env.example`. Bảo toàn `data_root`, registry, thứ tự ưu tiên tham số CLI, biến `VIDENTRA_DB_PATH`, `VIDENTRA_FAISS_PATH`, `VIDENTRA_MODEL_DIR`, giá trị mặc định và fallback hiện hữu. Không hard-code đường dẫn máy cá nhân. Khi chuyển script, rà lại mọi phép tính root từ `__file__`.

## P0 — Kiểm tra khả năng bàn giao

- [ ] Ghi nhận `git rev-parse HEAD`, `git status --short -uall`, diff staged và unstaged trước khi sửa. Đối chiếu commit trong `graphify-out/GRAPH_REPORT.md` với HEAD. Kiểm tra lại bằng AST trên source hiện tại, gồm cả import trong hàm. Phân biệt import tĩnh, lời gọi thật và phụ thuộc tùy chọn.
- [ ] So sánh file trên đĩa với `git ls-tree -r --name-only HEAD`. Kiểm tra trước `src/videntra/localization/multiscale_vpg.py` và `scripts/eval_multiscale_vpg.py` với `runtime/checkpointing.py`, `benchmarks/vprg_cache.py`, `evaluation/vprg_evaluator.py` dưới `src/videntra/`. Xác minh lại vì trạng thái Git có thể đã đổi.
- [ ] Tách lỗi có sẵn khỏi lỗi mới. Không thêm stub hoặc bỏ qua ImportError để che dependency thiếu. Kiểm tra bản Git riêng với working tree, tránh để editable install trỏ về repo gốc làm sai kết quả. Ghi đường dẫn module thực tế khi smoke test. Nếu thiếu file chưa được phép commit, đánh dấu bàn giao còn vướng.

## P1 — Khóa hành vi trước khi tách code

- [ ] Đọc và chạy baseline mục tiêu từ thư mục gốc bằng PowerShell.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q tests/retrieval/test_pipeline_characterization.py tests/retrieval/test_unified_pipeline.py tests/retrieval/test_deferred_768_mode.py tests/api/test_unified_parity.py tests/api/test_real_factory_parity.py
```

- [ ] Bổ sung case còn thiếu vào `tests/retrieval/test_pipeline_characterization.py`. Chạy trên code cũ để ghi nhận hành vi thật. So sánh ID, thứ tự kể cả hòa điểm, score, frame, timestamp, evidence, cờ fallback và thứ tự callback. Với telemetry chỉ so schema và bất biến, loại thời gian thực khỏi so sánh số tuyệt đối.
- [ ] Bao phủ truy vấn rỗng sau truy vấn hợp lệ, fast exit, lean thành công, lean trả `None` đi tiếp fallback, thiếu OCR/ASR, filter rỗng kết quả và lazy encoding. Dùng fixture cố định. Với mỗi ranh giới mới, viết test thất bại đúng nguyên nhân trước khi triển khai, rồi chạy lại test mới và test hành vi. Không sửa expected theo output mới để che sai lệch.

## P2 — Thu gọn luồng tìm kiếm

- [ ] Lần từ `src/videntra/cli.py` và `api/search.py` qua `retrieval/pipeline_factory.py` tới `UnifiedMultimodalSearchPipeline.search_with_metadata()` và `search()`. Giữ class và chữ ký public trong `src/videntra/retrieval/unified_pipeline.py` để các caller hiện tại tiếp tục hoạt động.
- [ ] Tách từng khối độc lập, bắt đầu từ dựng kết quả và diagnostics, rồi lexical retrieval, gom candidate, fusion, localization và rerank. Tận dụng `result_assembly.py`, `diagnostics_support.py`, `lexical_evidence.py`, `fusion.py`, `alignment.py` khi đúng trách nhiệm. Thứ tự tách code không được làm đổi thứ tự chạy.
- [ ] Tách điều phối lean khỏi fallback. Giữ điều kiện trả sớm, số lần encode, vòng đời cache, reset trạng thái giữa hai request, callback và cleanup. Khai báo tham số và kiểu trả về rõ cho từng stage. Chỉ tạo kiểu dữ liệu mới khi nhiều giá trị thật sự đi cùng nhau.
- [ ] Sau mỗi lần tách, chạy lại nhóm P1 và test stage liên quan. Trước khi đóng P2, chạy thêm `tests/api/test_sse_queue.py`, `tests/retrieval/test_temporal_fusion.py` và `tests/retrieval/test_multievent_chain.py`. Đạt khi đọc `search()` có thể thấy rõ các nhánh và thứ tự stage, còn tính điểm chi tiết đã có test độc lập.

## P3 — Tách thư viện dùng chung khỏi script

- [ ] Bắt đầu từ `_load_split_feature_store` trong `scripts/run_activitynet_videocomp_pipeline.py`. Rà cả trường hợp import bắc cầu qua `scripts/train_vpg_transformer.py` trong `scripts/run_vprg_h4_peakwin4.py`. Tìm tiếp `_load_dense128_frame_data` và `select_representative_moments_by_video`.
- [ ] Đưa logic tái sử dụng về module đúng domain trong `src/videntra/`. Tách I/O đặc thù dataset khỏi runtime phục vụ. Chuyển caller nội bộ sang API công khai. Duy trì wrapper tương thích ở đường dẫn cũ nếu còn caller hoặc lệnh đã công bố. Chỉ giữ một bản triển khai.
- [ ] Thêm test trong `tests/scripts/` với feature store giả, kiểm tra import cũ và mới, split được chuyển đúng, file thiếu và kết quả chọn moment. Xác minh import không tự chạy training, tải dữ liệu hay khởi tạo cloud worker.

## P4 — Gỡ phụ thuộc vòng

- [ ] Kiểm tra từng cặp `retrieval/alignment.py ↔ localization/refine.py`, `contracts/evidence.py ↔ contracts/validation.py` và `scripts/modal_app_functions.py ↔ scripts/modal_videntra_worker.py`. Xác định trách nhiệm chung rồi tách primitive hoặc truyền dependency tối thiểu từ nơi khởi tạo. Không chỉ dời import vào trong hàm.
- [ ] Xem xét `_voronoi_frame_edges` và `_solve_pairwise_soft_dp` dùng xuyên module. Giữ nguyên quy ước biên thời gian và tie-break. Kiểm thử hai thứ tự import trong process độc lập, mock Modal. Chạy `tests/contracts/`, `tests/retrieval/test_sequential_temporal_alignment.py` cùng test localization liên quan.
- [ ] Thêm kiểm tra kiến trúc nhẹ bằng AST cho các vòng đã gỡ và ngăn `src/videntra` import ngược `scripts`. Không thêm dependency chỉ để vẽ đồ thị.

## P5 — Sắp xếp entry point và tài liệu

- [ ] Lập bảng đường dẫn cũ → đường dẫn đích → caller → cách giữ tương thích theo cây trên. Chuyển từng nhóm code đã có test. Ghi lý do nếu giữ nguyên vị trí. Trong `PROJECT.md`, chỉ rõ nơi đặt dữ liệu nguồn, chỉ mục đã xử lý, cache, model và đầu ra thực nghiệm.
- [ ] Chạy `& $py -m pytest -q tests/config/test_data_paths.py tests/registry/test_asset_roots.py tests/registry/test_dataset_manager.py` trước và sau khi chuyển entry point. Dùng `tmp_path` và biến môi trường giả để kiểm tra đường dẫn mặc định, override, lệnh cũ và lệnh mới cùng trỏ tới một bộ fixture. Không ghi vào kho dữ liệu thật.
- [ ] Phân loại toàn bộ script hiện hữu theo chuẩn bị dữ liệu, train, evaluate, benchmark, ablation, diagnostics và vận hành. Tách code nghiên cứu khỏi đường phục vụ mặc định. Chỉ chuyển file khi đã rà import, subprocess, CI, đường dẫn tương đối và lệnh trong tài liệu. Bảo toàn lệnh cũ qua entry point mỏng khi cần.
- [ ] Cập nhật `scripts/README.md` với từng lệnh, mục đích và nhóm tương ứng. Cập nhật `PROJECT.md` bằng sơ đồ gọi thực tế, chỉ rõ vị trí sửa khi thêm retrieval branch, thay ranking, hoặc thêm evaluator. Phân biệt luồng phục vụ với runner thực nghiệm. Đồng bộ README và tài liệu benchmark nếu có thay đổi liên quan. Không thay số liệu khoa học.

## P6 — Xác minh và bàn giao

- [ ] Chạy lại các nhóm test sau lần sửa cuối, chạy `& $py -m pytest -q` trước khi chốt milestone theo AGENTS.md, cùng `git diff --check`. Kiểm tra các lệnh và link mới. Chạy `graphify update .` sau thay đổi cấu trúc, không commit output Graphify.
- [ ] So sánh trước và sau trên cùng phạm vi bằng cùng cách đo. Báo số dòng của `search()`, các dependency vòng, import giữa script và số script chưa có tài liệu. Không dùng số dòng làm tiêu chí duy nhất. Ghi kết quả test thật, lỗi có trước, lỗi mới, phần chưa kiểm chứng và giới hạn của fixture.
- [ ] Cập nhật `docs/PROGRESS.md`. Chỉ commit thay đổi của chính bạn đã review và test, tách theo trách nhiệm. Nếu không thể cô lập hunk của mình khỏi thay đổi của chủ repo, giữ nguyên và báo rõ. Kiểm tra lại checkout sạch sau commit khi khả thi. Không tuyên bố bàn giao thành công nếu checkout còn thiếu module.
- [ ] Trả lời bằng tiếng Việt với sơ đồ ngắn của luồng tìm kiếm mới, bảng file cũ → nơi sửa mới, kết quả kiểm tra, commit và các điểm còn vướng. Chỉ rõ người tiếp quản nên đọc ba file nào đầu tiên.
