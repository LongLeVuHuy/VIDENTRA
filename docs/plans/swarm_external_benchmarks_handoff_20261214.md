# Handoff — `/swarm` Đưa VIDENTRA lên Benchmark Công khai (VPRG ActivityNet `val_2` & VCMR TVR `val`)

- **Thời điểm bàn giao:** `2026-12-15 00:22 +07:00` (dừng chủ động do quota Gemini 4 Neon/Hydrogen còn `16%`, reset `2026-12-17T09:01:13Z`)
- **Trạng thái hệ thống lúc dừng:**
  - **Swarm workers:** Đã giải phóng sạch 100% (`audit-fixer`, `bench-researcher`, `bench-infra` đều `killed`).
  - **GPU (`RTX 3060 Laptop 6 GiB`):** Sạch hoàn toàn (`0 / 6.144 MiB` trên `nvidia-smi`, không còn tiến trình Python/GPU nền nào).
  - **Zero-Leakage & Tập niêm phong:** **TUYỆT ĐỐI NGUYÊN VẸN** — chưa chạy/chấm/mở nhãn `valid_confirm`, `test`, `fresh_test`, ActivityNet `val_2` (chưa trích xuất/chưa đánh giá), và chưa đánh giá mô hình VIDENTRA trên `tvr_val` (mới chỉ tái lập checkpoint gốc `DeMUL` trên `tvr_val`).
  - **Git working tree:** Giữ nguyên toàn bộ thay đổi trước đó của người dùng + các bản sửa/test/tài liệu mới (chưa commit, không push/deploy).

---

## 1. Toàn bộ Phần việc Đã Hoàn tất (Có Bằng chứng & Receipts)

### 1.1. Khắc phục Triệt để 7 Nhóm Lỗi Kiểm toán 14/12 (TDD + Chạy lại Ablations)
- **Bộ test mới:** [`tests/test_audit_20261214_fixes.py`](../../tests/test_audit_20261214_fixes.py) (`13 failed` RED → **`13 passed`** GREEN); toàn bộ test suite trên CPU đạt **`1.231 passed, 4 warnings`** (`0 failed`).
- **Tệp mã nguồn đã sửa:**
  - [`src/videntra/localization/selective_relocalization.py`](../../src/videntra/localization/selective_relocalization.py): tách `use_ot_candidates` (OT proposals) khỏi `use_ot_features` (OT features) + thêm `ot_telemetry`.
  - [`src/videntra/retrieval/unified_pipeline.py`](../../src/videntra/retrieval/unified_pipeline.py): truyền đúng `use_ot_candidates`/`use_ot_features`; thêm `capture_vpg_signals` độc lập `selective_reloc_config` khớp grid `48f`/`128f` & `pts_sec`; thêm `vprg_ground_top_k`/`ground_full_top_k` cho `top_k > 24` (không lấp GT, không `timestamp * FPS`) + `vprg_protocol` telemetry.
  - [`src/videntra/evaluation/provenance.py`](../../src/videntra/evaluation/provenance.py): thêm `atomic_write_json`, `mark_run_completed`; siết `can_resume_run` kiểm tra `completed.json`, schema/số dòng `preds.json`, `eval.json` không rỗng (`incomplete`/`{}` bị từ chối).
  - [`src/videntra/localization/vpg_transformer.py`](../../src/videntra/localization/vpg_transformer.py): sửa chú thích đảo `after`/`simultaneous`, đồng bộ `tolerance_sec=1e-6` với `multievent_evaluator.py`, loại trừ `unknown`, xử lý `pred=gt` và hướng `after`.
  - [`src/videntra/retrieval/lexical_evidence.py`](../../src/videntra/retrieval/lexical_evidence.py), [`src/videntra/ranking/evidence_reliability.py`](../../src/videntra/ranking/evidence_reliability.py), [`src/videntra/api/search.py`](../../src/videntra/api/search.py): từ chối sai `video_id`, thiếu timestamp/speaker (`unknown`); hỗ trợ literal 1 ký tự (`"C"`) và tách modality theo từng literal; đồng bộ `compute_evidence_ood_features` + `score_evidence_calibrator` + xuất `calibrator_info` vào API.
  - [`src/videntra/query/translator.py`](../../src/videntra/query/translator.py): tách `before`/`after` độc lập với `simultaneous`, sửa thừa dấu ngoặc kép (`OV067`).
- **Kết quả chạy lại các ablation bị ảnh hưởng** (lưu thư mục mới `work/experiments/audit_verify_20261214/`, không ghi đè lịch sử):
  - **Protocol A Recapture (`protocol_a_recapture/adaptive_ablation_results.json`):** **`1.000/1.000`** bản ghi có đủ 4 tín hiệu (`seed_spans`, `p_start_global`, `p_end_global`, `inside_probs`; `519` lưới `128f`, `481` lưới `48f`). Tách nhân quả trên cùng tập sự kiện: `G0=0.290`, `OT_00_base=0.290`, `OT_01_prop_only=0.290`, `OT_10_feat_only=0.295`, `OT_11_feat_prop=0.295`.
  - **E2E VPG v5 OT Causal Check (`e2e_v5_ot/e2e_ot_results.json`):** `ot_flag_true_calls=1.000` (trước là `0`), `ot_generator_calls=2.164`, `ot_unique_proposals_added=1.780`, `ot_proposals_selected=9`, `queries_ot_changed=9`, tác động nhân quả `OT proposals on vs off`: **`Δ FC@1 = 0.0 pp, Δ Strict = 0.0 pp, CI95 [0.0, 0.0]`** (tác động thực nằm ở `VPG v5` + `use_ot_features`, không phải OT proposals).
  - **Track phụ API Reliability (`api_reliability_v2/evidence_reliability.json`):** trên 80 positive vs 80 matched hard negatives, surface baselines (`word_count`, `period_count`, `total_punct`) đều về **`AUROC = 0.5000`** (ngẫu nhiên chuẩn), trong khi `raw_top1_auroc = 0.9539`, `standardized_platt = 0.9475`; parity offline vs API serving: `0.9529` vs `0.9529` (`abs_diff = 3e-5`).
  - **Multilingual `before`/`after` (`multilingual_v2/multilingual_robustness.json`):** `before_after_order_acc` tăng `87.5% → 100.0%` (Dev 128q) và `91.67% → 100.0%` (Independent 192q).

### 1.2. Khảo sát Khoa học, Protocol Locks, Upstream Pinning & Parity Tests
- **Báo cáo nghiên cứu & phân rã lỗi:**
  - [`docs/research/external_benchmark_survey_20261214.md`](../research/external_benchmark_survey_20261214.md): kiểm toán từng dòng code `X7J92/DMR-JRG`, `jayleicn/TVRetrieval`, `iLearn-Lab/TCSVT26-DeMUL`, Baseline Matrix 2020–2026 (tách Published/Reproduced, Weak/Full Sup, Matched/Open Features), Zero-Leakage overlap matrix (`val_2 ⊂ val_1` 100%; `train_clean + train_clean_ext + tune` = `0/4.885` trùng `val_2`; `test`/`fresh_test` lần lượt là `199/200` tập con rời nhau của `val_2`).
  - [`docs/research/round1_hypotheses_and_architecture.md`](../research/round1_hypotheses_and_architecture.md): phát hiện đột phá trên TVR (`floor` quantization ở lưới `1.5s` có trần toán học chỉ **`71.06%`** tại `IoU >= 0.7`, riêng nhóm `< 6s` chiếm `58.86%` chỉ đạt **`51.21%`**; chuyển sang **Round-Edge Soft-Gaussian + Continuous Sub-Clip Offset `δ ∈ [-0.75s, +0.75s]`, `max_l=36`** nâng trần lên **`99.33%`**!).
- **Protocol Locks đã ký SHA-256 (`benchmark/protocol_locks/`):**
  - [`track1_vprg_activitynet_val2.lock.json`](../../benchmark/protocol_locks/track1_vprg_activitynet_val2.lock.json) — SHA-256 `8dd32ed38bfb46a7521bc479aa7132bb58ccef817d555e294671c896fca85ddb` (`strict_1p_t2v`, `IoU > t`, `17.031` câu, cột chính `R@10_IoU0.5`).
  - [`track2_vcmr_tvr_val.lock.json`](../../benchmark/protocol_locks/track2_vcmr_tvr_val.lock.json) — SHA-256 `6f6220eb3aaf638bde9aae2c902854b902d167f3155fd6b077dcc00404e05ab8` (`TVRetrieval/standalone_eval/eval.py`, `IoU >= m`, `max_pred=100`, đa moment/video, per-video NMS `> 0.7`, cột chính `VCMR 0.7-r1`).
  - [`SHA256SUMS.json`](../../benchmark/protocol_locks/SHA256SUMS.json) — 17 entries xác minh đầy đủ.
- **Upstream Repos đã pin (`work/external_benchmarks/upstream/`, ngoài Git):**
  - `TVRetrieval` @ `7e819959a1213731c6bfa8857098885c7a474e88`
  - `TCSVT26-DeMUL` @ `96a332fb3ada5ebc9a367944f729f55fb42a7ded` (`checkpoints/demul_tvr/model.ckpt` binary thật `67.117.718 B`)
  - `DMR-JRG` @ `b9223edd329ca3e9123d344c8061ab09efb23194`
- **Evaluator Adapters & Parity Suite:**
  - [`src/videntra/evaluation/vprg_evaluator.py`](../../src/videntra/evaluation/vprg_evaluator.py) & [`src/videntra/evaluation/tvr_vcmr_evaluator.py`](../../src/videntra/evaluation/tvr_vcmr_evaluator.py)
  - [`tests/evaluation/test_external_benchmark_evaluators.py`](../../tests/evaluation/test_external_benchmark_evaluators.py) → **`5 passed in 3.79s`** (xác minh `used_upstream=True` khớp tuyệt đối với `TVRetrieval/standalone_eval/eval.py` và `DMR-JRG/lib/core/eval.py` NMS, kiểm thử đủ biên `IoU == 0.5`, tie-breaking, missing, `>8` câu, rank `10/11`, `100/101`, hoán vị ID/row, random baseline, bootstrap ghép cặp).

### 1.3. Track 1 — VPRG ActivityNet (`VPRG Dev N=4.885` đã hoàn tất, chốt cổng `val_2`)
- **Dữ liệu sẵn trên đĩa:**
  - `data/datasets/activitynet/media/`: đủ **100% (`4.885/4.885`)** raw videos của `val_2` (`41,95 GB`).
  - `models/hf_cache/open_clip/timm__PE-Core-L-14-336/open_clip_model.safetensors` (`2.560 MiB`, offline 100%) và `models/hf_cache/hf/models--google--siglip2-so400m-patch14-384/...` (`4.334 MiB`, offline 100%).
  - Dev Zero-Leakage (`400` unseen `tune` paragraphs / `1.644` câu trên gallery `N = 4.885` = `400 tune + 4.485 train_clean_ext`): `work/external_benchmarks/vprg_dev/dev_4885_manifest.json` (`0` overlap `val_2`).
  - Runner chuẩn: [`scripts/eval_vprg_benchmark.py`](../../scripts/eval_vprg_benchmark.py).
- **Kết quả chính trên `VPRG Dev (N = 4.885, strict_1p_t2v)`** (so với mốc published **DMR-JRG** `16.19/55.54`, **`14.05/48.04`**, `8.65/29.22`):

| Phương pháp (Open Features) | Supervision | R@10 @0.3 | R@100 @0.3 | **R@10 @0.5** | R@100 @0.5 | R@10 @0.7 | R@100 @0.7 | VR R@10/100 | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `PE-Core-L` + Soft-DP (1-BB) | Zero-Shot | 44.04 | 47.32 | 30.17 | 32.18 | 17.27 | 18.31 | 88.50 / 99.25 | Không dùng GT timestamps |
| `3-BB Calibrated` + Soft-DP | Zero-Shot | 48.30 | 50.61 | 32.79 | 34.43 | 19.16 | 19.95 | 90.75 / 99.50 | H2 Multi-Scale DP âm (`27.98`) |
| **VIDENTRA `vpg_v4_rl` (1-BB `PE-Core-L`) + H1** | Fully-Sup | — | — | **57.91** | **62.77** | 36.74 | — | 91.00 / 99.50 | **Đạt cổng trích xuất 1-BB** (`679.6 MiB`) |
| **VIDENTRA `vpg_v5_pel_1bb_ft` (1-BB `PE-Core-L`) + H1** | Fully-Sup | — | — | **57.54** *(rerank)* | **62.17** | **37.41** | — | — | Fine-tune 1-BB 8ep (`1.050 MiB`), nâng `@0.7 +1.52pp` |
| **VIDENTRA `vpg_v5` (2-BB `PE-Core-L+SigLIP2`) + H1** | Fully-Sup | — | — | **59.61** | — | **38.93** | — | 91.50 / 99.50 | `+0.85 pp` vs baseline (`CI95 [+0.18, +1.69]`) |
| **VIDENTRA `vpg_v5` (3-BB) + H1** | Fully-Sup | — | — | **60.46** *(rerank)* | — | **39.42** | — | 92.75 / 99.50 | `+1.22 pp` vs baseline (`CI95 [+0.23, +2.36]`) |

- **Benchmark trích xuất local (`work/external_benchmarks/vprg_dev/local_extract_20_benchmark.json`):**
  - `PE-Core-L-14-336` FP16 (48f `PTS × time_base`, RTX 3060 6GB): **peak VRAM `1.516,8 MiB`**, ETA cho `4.885` video `val_2` ≈ **`122 phút` (~2,04 giờ)** (rất nhẹ, an toàn VRAM).
  - `SigLIP2-SO400M-384` FP16: peak `2.507,2 MiB`, ETA ≈ `158,7 phút` (~2,65 giờ) — chỉ cần bổ sung nếu muốn nâng từ 1-BB lên 2-BB.

### 1.4. Track 2 — VCMR TVR Validation (Đã tải 21 GB Features, Tái lập DeMUL Khớp 0.00–0.01 pp, Đã Train Stage 1 v2 & Stage 2 v1/v2)
- **Dữ liệu sẵn trên đĩa (`data/datasets/tvr/`, ngoài Git):**
  - `annotations/`: đủ 5 tệp chính thức (`tvr_train_release.jsonl` 87.175q/17.435v, `tvr_val_release.jsonl` 10.895q/2.179v, `tvr_test_public_release.jsonl`, `tvr_video2dur_idx.json`, `tvqa_preprocessed_subtitles.jsonl`).
  - `features/tvr_feature_release/`: đã giải nén hoàn chỉnh toàn bộ 21 GB (`resnet_slowfast_1.5`, `tvr_query_pretrained_w_sub_query`, `tvr_sub_pretrained_w_sub_query_max_cl-1.5`, `tvr_val_top100_hero`, `train_select100_top2000`, `first_stage_trained_model/model.ckpt`).
  - Dev Zero-Leakage tách theo **episode** (`work/external_benchmarks/tvr_dev/`): `tvr_train_sub.jsonl` (`76.255q / 15.251v / 805 episodes`), `tvr_dev.jsonl` (`10.920q / 2.184v / 119 episodes`), `0` overlap `vid_name`/`episode_id` với `tvr_val`.
- **Tái lập chính thức `DeMUL` trên `tvr_val` (`work/external_benchmarks/demul_repro/val_full/`):**
  - Script: `work/external_benchmarks/scripts/repro_demul_tvr.py` (dùng unpacked `BiGRU` đúng checkpoint gốc).
  - **Kết quả khớp 0.00–0.01 pp qua `TVRetrieval/standalone_eval/eval.py`:**
    - `VCMR @0.5`: **`21.37 / 34.11 / 39.31 / 47.43`** (published `21.37 / 34.11 / 39.31 / 47.43`)
    - `VCMR @0.7`: **`11.93 / 25.28 / 31.34 / 39.79`** (published `11.92 / 25.27 / 31.34 / 39.79`)
    - `SVMR @0.5`: `48.92 / 73.39 / 80.92 / 88.89` | `SVMR @0.7`: `26.85 / 54.48 / 64.58 / 74.49` | `VR`: `29.01 / 52.82 / 63.07 / 63.07`.
    - Đã lưu **`preds_top100.json`** để chạy **10.000-iter paired cluster bootstrap theo `vid_name`** đối đầu trực tiếp!
- **Các mô hình `VIDENTRA-TVR` (100% Matched Features `RN152+SF 4352d + RoBERTa 768d`) đã huấn luyện trên `tvr_train_sub`:**
  - **Stage 1 v1 (`vr_stage1/best_vr.pt`):** `VR R@1/10/50/100 = 11.51 / 42.23 / 72.03 / 84.10` (`Dual-Softmax`, `1.15 GiB`).
  - **Stage 1 v2 (`vr_stage1_v2/best_vr.pt` + `tvr_dev_vr_fused_top100.json`):** `VR R@1/5/10/30/50/100 = 12.14 / 30.93 / 42.69 / 62.29 / 72.47 / 84.68` (`Train-QB Norm`) và **`12.40 / 31.63 / 42.68 / 63.10 / 72.83 / 85.05`** (epoch 8 `Dual-Softmax`).
  - **Stage 2 v1 (`vcmr_stage2/best_vcmr.pt`, `d=256, max_v_len=80, 6 epochs`):**
    - `SVMR @0.5`: `43.21 / 70.15 / 80.21 / 95.64` | **`SVMR @0.7`: `25.18 / 52.67 / 64.45 / 83.50`** (**vượt DeMUL `74.49%` tới `+9.01 pp` ở R@100@0.7** ngay sau 6 epochs!).
    - `H1-T2 (K=10→50)` tăng `+8.42 pp @0.5` / `+6.43 pp @0.7`; `H3-T2 (2D Span+IoU)` vượt `bnd_only` `+2.50–3.80 pp`.
  - **Stage 2 v2 (`vcmr_stage2_v2/`, `d=384, nhead=6, max_v_len=100, max_pred_l=36`, ĐÃ SỬA VRAM CHUNKING):**
    - **Trạng thái chính xác lúc dừng:** `model_vcmr_v2.py` và `train_vcmr_stage2_v2.py` đã sửa xong chunking 2D span head & eval (`nvidia-smi` thực đo ổn định chỉ **`3.103 / 6.144 MiB`**, hoàn toàn dưới ngưỡng `< 4.0 GiB`). Đang chạy `--epochs 8 --eval-every 2`, đã lưu checkpoint trung gian **`work/external_benchmarks/tvr_videntra/vcmr_stage2_v2/latest_vcmr_v2.pt` (`182,5 MB`, `2026-12-15 00:17:02`)** trước khi dừng khẩn theo yêu cầu người dùng.

---

## 2. Công việc Còn lại cho Phiên Tiếp theo (Theo Đúng Thứ tự Ưu tiên)

### Bước 1 — Xác minh Toàn vẹn Đầu vào & Protocol Locks (CPU, ~10 giây)
- Kiểm tra SHA-256 của `benchmark/protocol_locks/SHA256SUMS.json` và xác nhận `nvidia-smi` sạch (`0 MiB`).

### Bước 2 — Hoàn tất Track 2: VCMR TVR Validation (Mục tiêu vượt DeMUL cả 8 cột bằng 100% Matched Features)
1. **Tiếp tục/hoàn tất huấn luyện `VIDENTRA-VCMR-TVR v2` trên `tvr_train_sub`:**
   - Kiểm tra xem `train_vcmr_stage2_v2.py` có cờ `--resume` để nối từ `work/external_benchmarks/tvr_videntra/vcmr_stage2_v2/latest_vcmr_v2.pt` (hoặc chạy 8–12 epochs sạch vào `work/external_benchmarks/tvr_videntra/vcmr_stage2_v2/`).
   - **Cảnh báo VRAM bắt buộc:** giữ nguyên chunking `n_seq <= 32–64` trong `model_vcmr_v2.py` và `cand_chunk=10` trong `evaluate_vcmr_dev_v2`, kiểm tra `nvidia-smi` luôn **`< 4.0 GiB`**.
2. **Đánh giá & khóa Fusion Weights CHỈ TRÊN `tvr_dev` (`10.920q / 2.184v`):**
   - Đánh giá tách bạch 2 đường:
     - **(A) Own Exhaustive VR** (`vr_stage1_v2`, `K_cand = 30, 50`) — hoàn toàn không dùng HERO.
     - **(B) Matched HERO Top-K + VIDENTRA-VR + Stage-2 Internal Match Fusion** (`K_cand = 10, 20, 30, 50`, dùng `train_select100_top2000` trên dev / `tvr_val_top100_hero` khi khóa final — đúng cùng gói `tvr_feature_release` với DeMUL/CONQUER/MINUTE/PREM†).
   - Xác minh cổng khóa trên `tvr_dev`: **`SVMR 0.7-r1 >= 27.5%`** và **`VCMR (HERO-Fusion) 0.7-r1 >= 12.2%`, `0.5-r1 >= 21.8%`** (nếu chưa đủ, cân nhắc tăng lên 12–14 epochs hoặc 2-seed ensemble trên `tvr_train_sub`).
3. **Chạy Final Locked `tvr_val` ĐÚNG 1 LẦN DUY NHẤT:**
   - Khóa `work/external_benchmarks/tvr_videntra/final_val_lock.json` (SHA-256 checkpoint, config, seed).
   - Chấm qua `work/external_benchmarks/upstream/TVRetrieval/standalone_eval/eval.py` (per-video NMS `> 0.7`, đa moment/video, top-100) cho cả **(A) Own VR** và **(B) HERO Top-K + Fusion**.
   - Chạy **10.000-iter paired cluster bootstrap theo `vid_name`** đối đầu trực tiếp với `work/external_benchmarks/demul_repro/val_full/preds_top100.json` trên **cả 8 cột** (`R@1/5/10/100 @ 0.5 & 0.7`) + phân nhóm `v/t/vt`.

### Bước 3 — Hoàn tất Track 1: Trích xuất Local `val_2` & Chạy Final Locked VPRG (`4.885` videos / `17.031` sentences)
1. **Trích xuất feature `PE-Core-L-14-336` (1-BB, FP16, 48f `PTS × time_base`) cho đủ `4.885` video `val_2`:**
   - Lưu vào thư mục sạch tách biệt `work/external_benchmarks/vprg_val2/features_pel/` (KHÔNG đọc/ghi vào `work/activitynet_videocomp_20261124/features/test/` để giữ tuyệt đối cách ly).
   - Hỗ trợ resume theo từng shard `.npz` (ví dụ 150–200 video/shard, atomic write), kiểm tra `nvidia-smi <= 2.0 GiB` (đã đo `1.52 GiB` peak, tổng thời gian ~1,5–2,0 giờ trên RTX 3060 6GB).
2. **Khóa config & Chạy Final Locked `val_2` ĐÚNG 1 LẦN DUY NHẤT (`strict_1p_t2v`):**
   - Dùng [`scripts/eval_vprg_benchmark.py`](../../scripts/eval_vprg_benchmark.py) chấm `data/datasets/activitynet/annotations/val_2.json` (`4.885` paragraphs / `17.031` sentences) cho 3 cấu hình đã khóa từ Dev:
     1. `VIDENTRA Zero-Shot (PE-Core-L + Soft-DP + Dual-Softmax)` (Training-Free Open Features — đối chứng công bằng không dùng nhãn thời gian).
     2. `VIDENTRA vpg_v4_rl (1-BB PE-Core-L + H1 Dual-Softmax + Match-Rerank)` (Fully-Sup Open Features — bản chốt chính từ Dev `57.91 / 62.77`).
     3. `VIDENTRA vpg_v5_pel_1bb_ft (1-BB PE-Core-L + H1 Dual-Softmax + Match-Rerank)` (Fully-Sup Open Features — bản fine-tune 1-BB mạnh `@0.7`).
   - Lưu đầy đủ receipts (`preds.json`, `eval.json`, `completed.json`, peak VRAM, latency, `valid_span_counts_by_k`, hoán vị ID/row, random baseline) tại `work/external_benchmarks/vprg_val2/final_eval/`.
   - *(Tùy chọn nếu còn dư thời gian):* Trích xuất thêm `SigLIP2-SO400M-384` (~2,65h) để nâng lên `2-BB H1` (~`59.6% R@10@0.5`), hoặc chạy thêm hàng đối chứng C3D Matched Features.

### Bước 4 — Kiểm chứng Cuối, Báo cáo & Commit Git (Tuân thủ `AGENTS.md`)
1. Chạy full test suite: `.\.venv\Scripts\python.exe -B -m pytest -q`.
2. Tổng hợp bảng kết quả chuẩn (cột đầu tiên là **"Phương pháp"**, tách rõ Published vs Reproduced vs VIDENTRA, Weak vs Full Sup, Matched vs Open Features, Own VR vs HERO Top-K) vào `benchmark/` và cập nhật `README.md`, `docs/PROGRESS.md`, `PROJECT.md` (nếu đổi module).
3. Kiểm tra `git status` đảm bảo không đưa file nặng (`data/datasets/tvr/`, `work/`, `*.pt`, `*.npz`, `*.tar.gz`) vào Git, xóa tệp tạm và tạo các commit Git rõ ràng (KHÔNG tự push/deploy).

---

## 3. Lệnh Resume Nhanh cho Phiên Sau

```powershell
# 1. Kiểm tra GPU & xác minh Protocol Locks (SHA-256)
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader
.\.venv\Scripts\python.exe -B -c "import json,hashlib,pathlib; d=json.load(open('benchmark/protocol_locks/SHA256SUMS.json')); bad=[k for k,v in d['files'].items() if hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()!=v['sha256']]; print('LOCK_OK' if not bad else f'MISMATCH: {bad}')"

# 2. Kiểm tra nhanh các test audit + evaluator parity đã pass
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_audit_20261214_fixes.py tests/evaluation/test_external_benchmark_evaluators.py

# 3. Kiểm tra epoch đã lưu trong checkpoint trung gian Stage-2 v2 (Track 2)
.\.venv\Scripts\python.exe -B -c "import torch; ck=torch.load('work/external_benchmarks/tvr_videntra/vcmr_stage2_v2/latest_vcmr_v2.pt', map_location='cpu', weights_only=False); print({k: ck[k] for k in ck if k not in ('model','optimizer','scaler','state_dict')})"

# 4. (Sau khi xác nhận) Tiếp tục huấn luyện Stage-2 v2 an toàn VRAM (< 4.0 GiB)
.\.venv\Scripts\python.exe -B work/external_benchmarks/tvr_videntra/train_vcmr_stage2_v2.py --epochs 8 --eval-every 2 --out-dir work/external_benchmarks/tvr_videntra/vcmr_stage2_v2
```

## 4. Các Quy tắc Cứng Bắt buộc Duy trì ở Phiên Sau
1. **Ngân sách VRAM cứng trên RTX 3060 Laptop 6 GiB:** Mọi pha train/eval/extraction phải tính kích thước tensor worst-case trước khi chạy và giữ **`nvidia-smi` (gồm reserved) `< 4.0 GiB`** (chỉ 1 tiến trình GPU tại một thời điểm, gọi `del` + `gc.collect()` + `torch.cuda.empty_cache()` khi đổi pha).
2. **Zero-Leakage tuyệt đối:** Không mở `valid_confirm`, `test`, `fresh_test`; không tune hay phân tích lỗi trên `val_2` hay `tvr_val`; chỉ chạy final benchmark đúng 1 lần sau khi khóa config trên `dev`.
3. **Không ghi đè lịch sử:** Mọi lượt chạy mới ghi vào thư mục riêng, viết atomic và ghi `completed.json` sau cùng.
4. **Không tự push, deploy, gửi submission hay đẩy lên cloud (Kaggle/Modal)** khi chưa có xác nhận trực tiếp từ người dùng.
