# Báo cáo Ablation Track A (`Gq-Lite`) & Kiểm chứng Chính thức `H-CORE-2` (`Calibrated-AFG`)

- **Ngày thực thi:** 2026-12-21 (`CPU-only`, `0 MiB` VRAM, zero-new-dependency)
- **Zero-Leakage:** Trọng số `Calibrated-AFG` (5 tham số) chỉ fit trên `train_clean` (`n=250`, `seed=20261213`). Đánh giá chỉ trên `OV320` ([open_vocab_robustness_320.json](../tests/fixtures/open_vocab_robustness_320.json)) và `Tune 200q` (cached `VPG v5` 3-seed ensemble, cố định retrieval `V5_e2e`). Tuyệt đối không chạm `Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val`.
- **Evaluator chính thức:** `videntra.evaluation.multievent_evaluator.evaluate_activitynet_full_chain` (`Strict tol = 1e-6s`) — khớp bit-for-bit với `V5_e2e/eval.json` (`FC@1=27.50%`, `Strict=11.00%`, `PE@0.5=57.42%`) và `V5_plus_G_e2e/eval.json` (`FC@1=29.50%`, `Strict=12.50%`, `PE@0.5=58.11%`).
- **Receipt:** [hcore2_results.json](../work/experiments/hcore2_calibrated_afg/hcore2_results.json) · [train_clean_weights.json](../work/experiments/hcore2_calibrated_afg/train_clean_weights.json) · Script: [eval_hcore2_calibrated_afg.py](../scripts/eval_hcore2_calibrated_afg.py).

---

## 1. Track A — Ablation Phân tích Truy vấn (`OV320` & `Tune 200q`)

| Phương pháp | Tập | Số câu | Độ chính xác `K` | Mean / P95 (ms) | `repeat_of` | `concurrent_or_overlap` | `same_entity` coref | `ambiguous_coref` abstain | `negation` cục bộ | `Allen` contradiction |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Truy vấn gốc (không tách) | `OV320` (`EN`/`VI`) | 320 | — | 0.00 | 0 | 0 | 0 | 0 | 0 | 0 |
| Bộ tách mệnh đề quy tắc hiện có (`rules.py`) | `OV320` (`175 EN + 145 VI`) | 320 | **100.00%** (320/320) | 0.055 / 0.087 | — | — | — | — | toàn cục | — |
| **`Gq-Lite` (`relation_graph.py`)** | `OV320` (`175 EN + 145 VI`) | 320 | **100.00%** (320/320) | **0.201 / 0.575** | **14** (`11 EN + 3 VI`) | **28** (`16 EN + 12 VI`) | **8** (`3 EN + 5 VI`) | 0 | **18** (`10 EN + 8 VI`) | **0** |
| Bộ tách mệnh đề quy tắc hiện có (`rules.py`) | `Tune 200q` (`EN`) | 200 | **100.00%** (200/200) | 0.118 / — | — | — | — | — | toàn cục | — |
| **`Gq-Lite` (`relation_graph.py`)** | `Tune 200q` (`EN`) | 200 | **100.00%** (200/200) | **1.054 / 2.625** | **25** | **35** | **90** | **38** | **9** | **0** |

> **Phân bố cạnh thời gian trên `Tune 200q`:** `24` câu có liên từ tuần tự tường minh (`before`/`after` hard), `195` câu có cạnh câu kể mềm `precedes_monotonic` (bảo toàn chồng lấn tự nhiên `31.3%` trong `train_clean`), và `35` câu có `concurrent_or_overlap`.
> **Lưu ý kiểm thử đơn vị (`tests/query/test_relation_graph.py`):** Các thành phần cốt lõi (`Allen O(K^3)` downgrade chu trình mâu thuẫn, đảo trật tự `after`/`before`, `While X, Y` rút gọn, cô lập phủ định cục bộ, từ chối đoán đại từ mơ hồ `A boy pushes another boy. He falls down.`, bảo toàn quote literal) đều đạt `100%` pass. *(Lưu ý: Các cấu hình trung gian `A2–A4` tách riêng SRL/Coref/Allen trên `OV320` chưa được đo E2E tách biệt do `OV320` không có GT video; ảnh hưởng E2E được đo ở bảng `H-CORE-2` dưới đây.)*

---

## 2. Đánh giá Chính thức `H-CORE-2` trên `Tune 200q` (Protocol A, `tol = 1e-6s`)

- **Trọng số học sạch trên `train_clean` (`n=250`, `6 epochs`, `1,386 updates`):**
  `w_allen = 0.0000`, `w_anti = 0.0406`, `w_ent = 0.0051`, `w_rep = 0.1788`, `w_coact_relax = 0.0929`.
  *(Learner tự đưa `w_allen` về `0.0` vì `VPG v5` đã học thứ tự đơn điệu tốt và `31.3%` cặp GT `train_clean` giao nhau.)*

| Phương pháp | VH@1 | FC@1 | Strict (`tol=1e-6`) | PE@0.5 | E2E mIoU | Mid PE@0.5 | `conc_cons` (official) | `ConcSep` (diag) | `IdConf` | `Rep` (`n=25`) | `K>=6` | Dustbin FB | Solver ms (mean/P95) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `VPG v5` (đóng băng `eval.json`) | 91.50% | 27.50% | 11.00% | 57.42% | 52.03% | 55.34% | 66.67% | 52/212 | 43 | 8.0% | 0.00% | 0 | — |
| `VPG v5` + Sinkhorn OT (đóng băng `eval.json`) | 91.50% | **29.50%** | 12.50% | **58.11%** | 52.79% | 55.95% | 57.08% | **72/209** | 44 | 12.0% | 6.06% | 0 | — |
| `VPG v5` CPU baseline (`C0_V5_cpu_base`) | 91.50% | 28.50% | 12.00% | 56.85% | 52.18% | 53.29% | 66.25% | 53/212 | 48 | 8.0% | 0.00% | 0 | — |
| `Gq-Lite` + Markov-1 DP cũ (`AC_a`) | 91.50% | 28.50% | 13.00% | **58.11%** | **53.04%** | **57.60%** | **49.17%** | **94/212** | 44 | 12.0% | 3.03% | 0 | 0.66 / 1.49 |
| `Calibrated-AFG` (Allen + Dustbin, `AC_b`) | 91.50% | 28.00% | 12.50% | 56.85% | 52.85% | 54.65% | 65.00% | 56/212 | 52 | 12.0% | 6.06% | 193 | 3.65 / 7.41 |
| `Calibrated-AFG` (+ Anti-Diag + Repeat, `AC_c`) | 91.50% | 28.50% | 13.50% | 57.19% | 52.98% | 54.88% | 65.42% | 55/212 | 52 | 12.0% | 6.06% | 194 | 4.06 / 8.79 |
| **`Gq-Lite` + `Calibrated-AFG` Full fit (`AC_d`)** | 91.50% | 28.50% | **13.50%** | 57.19% | 52.98% | 54.88% | **65.42%** | **55/212** | 52 | **12.0%** | **6.06%** | 194 | **4.25 / 8.94** |
| `Calibrated-AFG` Balanced Prior *(chẩn đoán)* | 91.50% | 28.50% | 14.00% | 56.96% | 52.86% | 54.42% | 66.25% | 53/212 | 53 | 8.0% | 6.06% | 192 | 5.24 / 12.86 |
| Stress-test edge-flip `10%` / `20%` | 91.50% | 28.50% | 13.50% | 57.19% | 52.98% | 54.88% | 65.42% | 55/212 | 52 | 12.0% | 6.06% | 194 | 4.69 / 13.87 |

### Kiểm định Thống kê (`10,000×` Cluster Bootstrap theo `source_group_id`, `Exact McNemar 2-phía`)
- **`AC_d` (`Gq-Lite + Calibrated-AFG Full fit`) vs `C0_V5_cpu_base`:**
  - `FC@1`: `Δ = +0.00 pp`, `CI95 = [-3.50, +3.50]`, `+7/-7`, `Exact McNemar p = 1.0000`
  - `Strict FC@1`: `Δ = +1.50 pp`, `CI95 = [-1.50, +4.50]`, `+6/-3`, `Exact McNemar p = 0.5078`
- **`AC_d` vs `VPG v5 + Sinkhorn OT` (`REF_V5_plus_G_frozen`):**
  - `FC@1`: `Δ = -1.00 pp`, `CI95 = [-5.50, +3.50]`, `+9/-11`
  - `Strict FC@1`: `Δ = +1.00 pp`, `CI95 = [-2.50, +4.50]`, `+7/-5`, `Exact McNemar p = 0.7744`
- **Lưu ý minh bạch stress-test:** `flip10`/`flip20` giữ nguyên `0.00 pp` độ lệch chủ yếu vì `w_allen = 0.0` đã tự vô hiệu hóa cạnh thời gian.

---

## 3. Kết luận Trung thực (`NR-14`) & Đề xuất
- **Phán quyết `H-CORE-2` (trên proposal `VPG v5`):** **HOLD / KHÔNG PROMOTE** (ghi vào `docs/research/negative_results.md` là **`NR-14`**): `Δ FC@1 = 0.00 pp` (`CI95` chứa `0`), `ConcSep = 55/212` nhỉnh nhẹ trên ngưỡng `50/209`, `IdConf` tăng nhẹ (`48 → 52`).
- **Giá trị đã kiểm chứng được giữ lại cho `H-CORE-6`:**
  1. `Gq-Lite` đạt **`100%` độ chính xác `K`** trên cả `OV320` (`0.201 ms`) lẫn `Tune 200q` (`1.054 ms`), phát hiện `repeat_of`, `concurrent_or_overlap`, và từ chối đoán mò `38` ca đại từ mơ hồ.
  2. `Calibrated-AFG` (`4.25 ms`, `21/21` unit tests pass) sửa được hồi quy đồng thời nặng của `AC_a` (`conc_cons 49.17% → 65.42%`, `ConcSep 94 → 55`) và của `V5+G` (`conc_cons 57.08% → 65.42%`, `ConcSep 72 → 55`) trong khi mở khóa `K>=6 = 6.06%`.
  3. Điểm nghẽn không nằm ở graph solver mà ở chất lượng proposal / 1D ranker — sẵn sàng đưa `Gq-Lite + Calibrated-AFG` vào cuộc đua `H-CORE-6` trên proposal đa tỷ lệ của `MS-Trident-VPG` (`H-CORE-3/4`).
