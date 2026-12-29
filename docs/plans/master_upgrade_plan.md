# Master Upgrade Execution Plan — VIDENTRA (Single Source of Truth)

> **Quy tắc vận hành:** Tài liệu này là Single Source of Truth cho toàn bộ kế hoạch nâng cấp Phases 0–13. Mọi task chỉ được chuyển sang `COMPLETED` khi có bằng chứng thực thi và vượt qua QA Gate tương ứng. Trạng thái resume nhanh giữa các phiên nằm tại [`work/checkpoints/master_upgrade_checkpoint.json`](../../work/checkpoints/master_upgrade_checkpoint.json).

## 1. Phân Vai Multi-Agent & Quy Tắc Tránh Xung Đột

| Agent ID | Vai trò | Phạm vi phụ trách chính |
| :--- | :--- | :--- |
| **Agent 01** | Principal Architect & Orchestrator | Điều phối dependency, quản lý checkpoint, quyết định Go/No-Go, ngăn tối ưu cục bộ |
| **Agent 02** | AI Research Scientist | Systematic literature review (Phase 2), xác minh SOTA, đề xuất nâng cấp có cơ sở khoa học |
| **Agent 03** | Benchmark & Data Integrity Engineer | Kiểm toán evaluator (Phase 3), kiểm toán Zero-Leakage (Phase 4), chuẩn hóa ActivityNet/VideoComp benchmarks (Phase 5) |
| **Agent 04** | ML & Retrieval Engineer | Tái lập baseline (Phase 6), Failure Analysis (Phase 7), triển khai nâng cấp Retrieval/VPG/Full-Chain (Phase 8), Ablations (Phase 10) |
| **Agent 05** | Performance & Systems Engineer | Scalability `500–10,000` videos, profiling từng stage, tối ưu latency/VRAM/IO (Phase 9) & Pareto Frontier (Phase 11) |
| **Agent 06** | QA & Independent Reviewer | Kiểm soát 6 QA Gates độc lập (Phase 12), chặn regression/leakage, xác nhận Final Validation (Phase 13) |
| **Agent 07** | Technical Documentation Engineer | Refactor `README.md` (EN) & `README.vi.md`, đồng bộ Mermaid, `PROJECT.md`, Quick Start & báo cáo cuối (Phases 1, 13) |

**Quy tắc chống xung đột:** Tại một thời điểm chỉ một agent được chỉnh sửa một file/module; mọi thay đổi code phải đi kèm unit/integration test và cập nhật trạng thái trong bảng dưới đây.

---

## 2. Ngưỡng Dung Sai Hồi Quy Khóa Trước (Phase 12 Gate 4–5 Tolerances)

- **Baseline đối chiếu:** `videntra_phase0_baseline_20261206` (`Tune 200q`: `VH@1 = 90.00%`, `FC@1 = 28.50%`, `PE@0.5 = 55.35%`, `Med = 400.24 ms`, `p99 = 474.49 ms`, `Peak VRAM alloc = 1,048.81 MiB`).
- **Accuracy Tolerance:** Không chấp nhận giảm `> 1.0 pp` trên `Video Hit@1` hoặc `> 0.5 pp` trên `Full-Chain Hit@1` (hoặc giảm có ý nghĩa thống kê `p < 0.05` theo McNemar/paired bootstrap) cho cấu hình Champion.
- **Performance & Hardware Tolerance (RTX 3060 6GB):** Peak VRAM phục vụ (`serve`) phải duy trì `<= 5,500 MiB` (tránh spill sang shared RAM trên GPU 6 GiB); cấu hình VLM-free cached `Tune 200q` `p99` không vượt `+15%` so với baseline trừ khi chuyển sang `Accuracy Mode`.

---

## 3. Master Task Registry (Phases 0–13)

| Task ID | Phase | Objective | Assigned Agent | Dependencies | Status | Files Modified | Experiment IDs | QA Gate Status | Blockers | Next Actions | Rollback Info |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P0-01** | Phase 0 | Audit toàn bộ 17 thư mục/tệp, phát hiện drift CLI/Docs/Receipts | Agent 01, 06 | — | `COMPLETED` | `docs/audit/phase0_repository_audit_and_baseline_freeze.md` | — | `PASSED` | `B-01, B-02, B-03` (logged) | Chuyển sang Phase 1 | `git checkout` / chỉ đọc |
| **P0-02** | Phase 0 | Xóa an toàn 13 script cũ, 2 plan doc cũ & file tạm `data/`/`work/` | Agent 01 | `P0-01` | `COMPLETED` | Deleted 15 files + `work/audit_vpg_6488327f59/`, updated `scripts/README.md` | — | `PASSED` (`788/788` pytest) | — | Chờ user duyệt danh sách xóa bổ sung (`628 MB` work + `3.17 GB` models) | `git checkout -- scripts docs` |
| **P0-03** | Phase 0 | Chạy fresh `Tune 200q` baseline & đóng băng `baseline_freeze_20261206.json` | Agent 03, 06 | `P0-02` | `COMPLETED` | `benchmark/baseline_freeze_20261206.json`, `work/experiments/phase0_baseline_20261206/` | `EXP-P0-BASE` | `PASSED` | `B-02` (20q unseen thiếu receipt) | Đối chiếu mọi nâng cấp sau với `EXP-P0-BASE` | Read-only artifact |
| **P0-04** | Phase 0 | Thiết lập Master Execution Plan & JSON Checkpoint/Resume | Agent 01 | `P0-03` | `COMPLETED` | `docs/plans/master_upgrade_plan.md`, `work/checkpoints/master_upgrade_checkpoint.json`, `docs/README.md`, `benchmark/README.md`, `docs/PROGRESS.md` | — | `PASSED` | — | Bắt đầu `P1-01` | Revert docs |
| **P1-01** | Phase 1 | Refactor `README.md` sang chuẩn English chuyên nghiệp (12 mục) & giữ `README.vi.md` | Agent 07 | `P0-04` | `COMPLETED` | `README.md`, `README.vi.md` | — | `PASSED` | — | Đồng bộ badge & số liệu từ `baseline_freeze_20261206.json` | `git checkout -- README.md` |
| **P1-02** | Phase 1 | Đồng bộ sơ đồ Mermaid Offline/Online, `PROJECT.md`, `requirements.txt` & phân biệt Cached vs Live latency | Agent 07, 01 | `P1-01` | `COMPLETED` | `README.md`, `README.vi.md`, `PROJECT.md`, `requirements.txt` | — | `PASSED` | — | Rà lại ở Phase 13 sau khi chốt Champion mới | `git checkout` |
| **P1-03** | Phase 1 | Thu thập screenshot Web Workstation thật & thêm `CITATION.cff`, `CONTRIBUTING.md`, đề xuất `LICENSE` | Agent 07 | `P1-01` | `COMPLETED` | `docs/assets/workstation_*.png`, `CITATION.cff`, `CONTRIBUTING.md` | — | `PASSED` (`/browser` 0 console err) | Chờ user chọn license | `LICENSE` chờ user chọn (`Apache-2.0`/`MIT` đề xuất) | Xóa file mới |
| **P2-01** | Phase 2 | Systematic Literature Review 5 nhóm (A–E: Retrieval, VPG, Joint, VBS/AIC, VideoComp) | Agent 02 | `P0-04` | `COMPLETED` | `docs/research/vpg_sota_full_chain_methods.md`, `docs/research/vpg_references.bib` | — | `PASSED` | — | Tham chiếu khi thiết kế Phase 7–8 | Revert docs |
| **P2-02** | Phase 2 | Phân loại Tier A/B/C & xếp hạng Research Opportunities cho VRAM 6–8 GB | Agent 02, 01 | `P2-01` | `COMPLETED` | `docs/research/vpg_sota_full_chain_methods.md` | — | `PASSED` | — | Theo dõi Rank #1–#4 ở Phase 7–9 | Revert docs |
| **P3-01** | Phase 3 | Kiểm toán `multievent_evaluator.py` (Monotonic vs Strict Non-Overlapping, edge cases) | Agent 03, 06 | `P0-04` | `COMPLETED` | `src/videntra/evaluation/multievent_evaluator.py`, `tests/evaluation/test_multievent_evaluator.py` | — | `PASSED` (`99` eval tests pass) | — | Tách báo cáo Monotonic vs Strict ở mọi benchmark mới | `git checkout` |
| **P3-02** | Phase 3 | Bổ sung metrics chuẩn hóa (R@1/5/10/20, MRR, MedR, nDCG, R1@0.3/0.5/0.7, chain-length `1..>=6`) | Agent 03 | `P3-01` | `COMPLETED` | `src/videntra/evaluation/multievent_evaluator.py`, `docs/architecture/full_chain_metric_specification.md` | — | `PASSED` | — | Dùng evaluator nâng cấp cho Phase 5–13 | `git checkout` |
| **P4-01** | Phase 4 | Kiểm toán Zero Leakage toàn diện (15 cặp splits, YT ID, media hash, query cache) & sửa `B-01` | Agent 03, 06 | `P3-01` | `COMPLETED` | `docs/audit/dataset_zero_leakage_audit_20261206.md`, `benchmark/zero_leakage_audit_20261206.json`, `data/datasets.json`, `configs/local/asset_roots.json` | `EXP-P4-LEAK` | `PASSED` (`dataset verify` ok=true, `0` overlap) | `B-01` **RESOLVED**; `B-03` logged (`fresh_test` locked) | Chuyển sang Phase 5 (`Standard ActivityNet Benchmark`) | Không sửa media |
| **P5-01** | Phase 5 | Chuẩn hóa Standard ActivityNet Captions (`val_1`/`val_2` ~4,917 videos) & VideoComp Protocol + Unseen-Query Receipt | Agent 03 | `P4-01` | `TODO` | `scripts/`, `benchmark/` | `EXP-P5-PILOT`, `EXP-P5-STD` | `TODO` | Kiểm tra coverage 14,926 media cục bộ | Pilot coverage & preprocessing cost trên GPU cục bộ; tạo benchmark script cho unseen 20q | Không ghi đè manifest |
| **P6-01** | Phase 6 | Tái lập & đối chứng công bằng (Simple baselines + Native + Controlled Component Comparison) | Agent 04, 03 | `P2-02, P5-01` | `TODO` | `scripts/`, `benchmark/` | `EXP-P6-BASE` | `TODO` | — | Chạy SigLIP2-only, PE-Core-only, Uniform, Independent Grounding, VPG baseline | Không đụng prod code |
| **P7-01** | Phase 7 | Failure Analysis & Oracle Ablation trên `Tune` (phân rã Retrieval vs Query vs Grounding vs Relation) | Agent 04, 02 | `P5-01` | `COMPLETED` | `scripts/analyze_full_chain_root_causes.py`, `docs/audit/root_cause_analysis_20261213.md` | `EXP-P7-FAIL` | `PASSED` | — | Chốt H1–H6, duration-only ceiling 41.5% | Read-only analysis |
| **P8-01** | Phase 8 | Sửa 7 lỗi audit, đồng bộ CLI `pipeline_factory.py`, tách `unified_pipeline.py` & Selective Re-localization | Agent 04 | `P6-01, P7-01` | `COMPLETED` | `src/videntra/{api,query,evaluation,localization,ranking,retrieval}/`, `tests/` | `EXP-P8-20261213` | `PASSED` | — | Keep `vpg_sota_v4/rl` default, Phase 4 opt-in | Git branch / rollback |
| **P9-01** | Phase 9 | Gallery Scalability & Stage-by-Stage Profiling (`t_non_neural_ms`, hoãn 768d trên Lean Cascade) | Agent 05 | `P8-01` | `COMPLETED` | `scripts/profile_pipeline_stages.py`, `benchmark/performance_profile_20261213.json` | `EXP-P9-20261213` | `PASSED` | — | Warm median `1.99×`, cold-start `3.41×`, 0 FC@1 drift | `git checkout` |
| **P10-01** | Phase 10 | Controlled Ablations `A0–A9` (Paired Bootstrap 10,000 resamples by `source_group_id`) | Agent 04, 03 | `P8-01` | `COMPLETED` | `scripts/run_phase9_ablations.py`, `benchmark/ablation_report_20261213.{json,md}` | `EXP-P10-20261213` | `PASSED` | — | Report negative & positive results transparently | Record both pass/fail |
| **P11-01** | Phase 11 | Xây dựng Pareto Frontier & phân loại 4 chế độ (`Champion`, `Fast`, `Accuracy`, `Experimental`) | Agent 01, 05 | `P9-01, P10-01` | `TODO` | `configs/`, `src/videntra/cli.py`, `benchmark/` | `EXP-P11-PARETO` | `TODO` | — | Khóa cấu hình Champion đa mục tiêu | Config rollback |
| **P12-01** | Phase 12 | Thực thi 6 QA Gates độc lập (Code, Data, Functional, Accuracy, Performance, Independent Review) | Agent 06 | `P11-01` | `TODO` | `tests/`, `benchmark/` | — | `TODO` | — | Kiểm tra toàn diện trước khi mở Final Sealed Test | Block integration if FAIL |
| **P13-01** | Phase 13 | Freeze toàn bộ hệ thống, chạy Final Sealed Validation (`fresh_test` / protocol khóa) & đồng bộ tài liệu cuối | Agent 06, 07, 01 | `P12-01` | `TODO` | `README.md`, `README.vi.md`, `PROJECT.md`, `benchmark/`, `docs/` | `EXP-P13-FINAL` | `TODO` | — | Chấm 1 lần duy nhất, xuất Final Upgrade Report & cập nhật số liệu thật | Immutable release tag |
