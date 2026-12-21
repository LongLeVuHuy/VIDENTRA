# Báo cáo Ablation: Cross-Event Reasoning & Entity/State Transition (Track B)

> **Phạm vi & Tuân thủ Zero Leakage:** Toàn bộ kết quả chỉ dùng tập được phép (`train_clean` `2.400` video, `train_clean_ext` `6.807` video, `Tune 200q` `N=220` gallery, `VPRG Dev` `N=4.885` gallery / `400` đoạn / `1.644` câu). Các tập niêm phong **`Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val`** hoàn toàn chưa chạm.
> **Môi trường phần cứng:** `NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)`, `32 GB RAM`, local-first (`eco` thermal guard).
> **Evaluator chính thức:** `evaluate_activitynet_full_chain(tol=1e-6s)` (`Tune 200q`), `evaluate_vprg(mode="strict_1p_t2v")` (`VPRG Dev`), `paired_cluster_bootstrap(n_resamples=10_000, seed=20261213)` (cluster theo `source_group_id` trên `Tune` và theo `video_id` trên `VPRG`).

---

## 1. Kiến trúc & Dữ liệu Counterfactual 4 Trục (`RelAware-CHNM`)

Module: [counterfactual_negatives.py](file:///D:/PROJECT/VIDENTRA/src/videntra/localization/counterfactual_negatives.py) (`pytest -q tests/localization/test_counterfactual_negatives.py`: **`11 passed`**, hỗ trợ heterogeneous backbone dims `pe_bigg=1280, pe_l=1024, sig400=1152`).

- **Split guard nghiêm ngặt:** `ALLOWED_CHNM_SPLITS = {"train_clean", "train_clean_ext", "synthetic_unit_test"}`; mọi truy cập vào `tune`/`valid_confirm`/`val_2`/`test`/`fresh_test`/`tvr_val` đều raise `ValueError("Zero-leakage")`.
- **Bao phủ lexical + temporal disjoint trên `train_clean` (`2.400` records, `8.932` events, `is_proxy=False`):**
  - `actor_swap`: **`5.083`** cặp (`2.068/2.400` = **`86.17%`**) — bảo toàn hòa hợp số ít/số nhiều (`a man->a woman`, `he->she`, `people->children`, `they->children`).
  - `object_swap`: **`1.294`** cặp (`793/2.400` = **`33.04%`**) — điều chỉnh `a`/`an`, lọc bỏ meta-text quay phim (`camera`) và lệch số ít/nhiều (`drums->flute`).
  - `state_swap`: **`1.809`** cặp (`1.198/2.400` = **`49.92%`**) — cặp động từ/trạng thái trái nghĩa (`begins->finishes`, `starts->stops`, `outside->inside`), lọc bỏ nghĩa giới từ/tính từ (`close to`, `up close`, `finished->began`).
  - `order_swap`: **`2.000`** cặp (`2.000/2.400` = **`83.33%`**) — chỉ hoán đổi cặp disjoint (`Jaccard < 0.70`), cập nhật chính xác `rel_ids` (khắc phục lỗi `torch.roll` cũ).
  - **Tổng hợp:** **`2.345/2.400` (`97.71%`)** records có ít nhất 1 trục (`train_clean_ext`: `6.666/6.807` = **`97.93%`**, `23.309` lexical + `5.612` temporal disjoint).
- **Cơ chế chống đếm trùng (Zero Double-Counting) & Abstention:**
  - `IntraEventPrePostDelta`: tính `delta_v = norm(v_post - v_pre)` strictly exterior trên `[s-ctx, s)` và `(e, e+ctx]`, độc lập 100% với nội dung bên trong `[s, e]`, đảo dấu chính xác khi đảo ngược video.
  - `ReliabilityGatedSoftMinPool`: khi observability `r_k = 0` (`unknown`), mệnh đề đóng góp chính xác `0.0` (không phạt sai).

---

## 2. Chuyển đổi từ In-Batch Mining (`H-CORE-5`) sang Donor Bank 32.6K + 2-Stage Diff-LR (`H-CORE-5b`)

Receipts:
- `H-CORE-5`: [train_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore5_chnm/s42_warmstart/train_receipt.json), [eval_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore5_chnm/s42_warmstart/eval_tune_vprg/eval_receipt.json), [vs_v5_s42_1seed_stats.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore5_chnm/s42_warmstart/eval_tune_vprg/vs_v5_s42_1seed_stats.json)
- `H-CORE-5b`: [train_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore5b_diff_lr_bank/s42_warmstart/train_receipt.json), [eval_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore5b_diff_lr_bank/s42_warmstart/eval_tune_vprg/eval_receipt.json), [vs_refs_1seed_stats.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore5b_diff_lr_bank/s42_warmstart/eval_tune_vprg/vs_refs_1seed_stats.json)

### 2.1 Telemetry Huấn luyện & Số lượng Counterfactual Hợp lệ (`seed=42`, warm-start từ `VPG v5 s42`)

| Cấu hình | Lịch LR | `best_ep` | `val_chain` / `val_ev` / `k3` | Thời gian | Peak VRAM (alloc/resv) | Max Temp | `state / actor / object` swap | Nguồn provenance | `prepost_delta.proj.weight` norm |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`H-CORE-5`** | Phẳng `5e-5` (10 ep) | 1 | 0.4500 / 0.6433 / 0.5310 | 929.38s | 1888.46 / 2340.0 MiB | 56.0°C | 193 / 241 / 183 | `embedding_proxy=501`, `lexical_swap=116` | `0.017813` *(gần như chưa học)* |
| **`H-CORE-5b`** | **2 ep frozen (`3e-4`) → 8 ep diff-LR (`2e-5/2e-4`)** | **6** | **0.4533 / 0.6485 / 0.5575** | 1032.93s | 1867.77 / 2314.0 MiB | 57.0°C | **4.083 / 8.741 / 3.436** | **`54.866` non-proxy (`0` proxy!)** | **`0.600471` (`33.7×`!)** |

*Ghi chú:* Cả hai cấu hình đều giữ nguyên **`order_swap=12.631`**, **`reversal=11.043`**, **`partial_swap=14.932`**, nạp đúng `249` tensors từ `vpg_v5_strict_focal/vpg_transformer_s42.pt` (`unexpected_keys=[]`), `0` thermal pause, `0` stall. `H-CORE-5b` sử dụng donor bank `32.600` mệnh đề từ `train_clean + train_clean_ext` (`donor_bank_state_antonym=4.083`, `donor_bank_actor_swap=8.741`, `donor_bank_object_swap=3.436`).

---

## 3. Hiện tượng Phân ly Đôi (`NR-21`): `VPRG Dev (48f)` vs `Tune 200q (128f)`

### 3.1 `VPRG Dev (N=4.885, 48f)` — `strict_1p_t2v` (Đánh giá 1-seed công bằng)

| Mô hình | `GT<10s Cond0.5` | `over>1.5x` | `R@1/5/10/100 @ IoU 0.5` | `R@1/5/10/100 @ IoU 0.7` |
|---|---:|---:|---:|---:|
| `VPG v5 s42` (raw, 1-seed ctrl) | 36.15% (`171/473`) | 33.58% | 43.92 / 53.83 / 57.79 / 63.26 | 29.56 / 36.25 / 38.75 / 42.27 |
| `H-CORE-5` (raw) | 36.15% (`171/473`) | 34.37% | 43.92 / 54.01 / 57.91 / 63.32 | 29.14 / 36.01 / 38.56 / 42.52 |
| **`H-CORE-5b` (raw)** | 35.94% (`170/473`) | 34.91% | 43.86 / **54.26 / 58.21 / 63.63** | **29.56 / 36.50 / 39.11 / 42.88** |
| `H-CORE-5 + D1-1b` | 36.15% (`171/473`) | 34.37% | 45.80 / 55.78 / 59.37 / 63.69 | 30.11 / 36.98 / 39.72 / 42.88 |
| **`H-CORE-5b + D1-1b`** | 35.94% (`170/473`) | 34.91% | **45.80 / 56.02 / 59.67 / 63.99** | **30.54 / 37.53 / 40.21 / 43.25** |

- **`H-CORE-5b` raw vs `VPG v5 s42` raw (video-clustered 10.000×):**
  - `R@10@0.5`: **`+0.43pp [-0.51, +1.38]`** (`36W/29L`)
  - `R@100@0.5`: `+0.37pp [-0.61, +1.32]` (`37W/31L`)
  - `R@10@0.7`: `+0.37pp [-0.72, +1.47]` (`42W/36L`)
  - **`R@100@0.7`**: **`+0.61pp [-0.55, +1.80]`** (`49W/39L`)
- **`H-CORE-5b + D1-1b` vs `H-CORE-5b` raw:** `R@10@0.5` **`+1.46pp [+0.29, +2.80]`** (`32W/8L`, có ý nghĩa thống kê).

### 3.2 `Tune 200q (128f)` — Official `tol=1e-6s`

| Mô hình | `VH@1` | `FC@1` | `Strict FC@1` | `PE@0.5` | `mIoU` | `K>=4` | `mid PE` | `ConcSep` | `Dup / AdjM / IdC` | Latency P50/P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `VPG v5 s42` (1-seed ctrl) | 91.50% | 27.50% | **12.50%** | 56.16% | 50.99% | 11.50% (`13/113`) | 51.93% | 73/217 | 6 / **25** / **41** | 203.14 ms / — |
| `H-CORE-5 (s42)` | 91.50% | **28.50%** | 12.00% | **56.50%** | 51.06% | **13.27% (`15/113`)** | 52.15% | 65/217 | **4** / 29 / 48 | 196.90 / 211.22 ms |
| **`H-CORE-5b (s42)`** | 91.50% | 26.00% | **9.50%** | 56.16% | **51.15%** | 10.62% (`12/113`) | **52.38%** | **57/217** | 6 / **37** / 48 | 194.39 / 213.46 ms |

- **`H-CORE-5b` vs `VPG v5 s42` (`10.000×` cluster bootstrap + Exact McNemar):**
  - `FC@1`: `-1.50pp [-4.50, +1.50]`, `p=0.5078` (`3W/6L/191T`)
  - **`Strict FC@1`**: **`-3.00pp [-5.50, -1.00]`, `p=0.03125` (`0W/6L/194T`)** — giảm có ý nghĩa thống kê.
- **`H-CORE-5` vs `VPG v5 s42`:** `FC@1` `+1.00pp [-1.00, +3.00]`, `p=0.6250` (`3W/1L/196T`); `Strict` `-0.50pp [-1.50, +0.00]`, `p=1.0000` (`0W/1L/199T`).
- **Chẩn đoán cơ chế `NR-21`:** `L_conc_preserve (w=0.20)` + `concurrence_gate` kéo `ConcSep` từ `73 → 65 → 57/217` (`-16` cặp đồng thời bị tách sai), tăng `mIoU` (`50.99% → 51.15%`), `mid PE` (`51.93% → 52.38%`), và **mọi `VPRG R@5/10/100` ở `IoU 0.5 & 0.7`** (`R@10@0.7 = 40.21%` khi kèm `D1-1b`). Tuy nhiên đến `ep=6`, ràng buộc này làm mềm quá mức ranh giới tuần tự (`AdjM: 25 → 29 → 37`), đánh đổi `Strict FC@1` (`tol=1e-6s`). **Quyết định:** `HOLD` `H-CORE-5b` (không nhân rộng 3 seed, log `NR-21`).

---

## 4. Khắc phục Lỗi `entity_consistency` Within-Video Mean Centering (`NR-20`)

Receipts:
- Buggy within-video `v_mean`: [fixed_proposal_ablation.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore6_on_hcore5/fixed_proposal_ablation.json)
- Raw L2 fallback: [fixed_proposal_ablation_raw_ent.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore6_on_hcore5/fixed_proposal_ablation_raw_ent.json)
- Train-only `mu_corpus`: [fixed_proposal_ablation_corpus_ent.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore6_on_hcore5/fixed_proposal_ablation_corpus_ent.json) (`mu_corpus_train_clean.npy`, `2.400` video / `115.200` frame, `dim=3456`, **`norm=0.6756`**)

### `[PROXY / COUNTERFACTUAL PROBE — KHÔNG PHẢI GT]` (`entity_consistency` cross-video actor-swap, `n=163`, `H-CORE-5` graphs)

| Chiến lược Centering | `AUROC` | `pair_acc` | `mean_pos` | `mean_neg` | Separation (`pos - neg`) | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| Within-video `v_mean` (**BUG / `NR-20`**) | 0.4106 | 0.1534 | `-0.0118` | `+0.0003` | `-0.0121` | Phép trừ `span - v_mean` ép `(a - m)·(b - m) < 0` trên video 2 sự kiện |
| Raw L2 cosine (`mu_corpus=None`) | **1.0000** | **1.0000** | `+0.1182` | `+0.0677` | `+0.0505` | Không bị đảo dấu nhưng chịu anisotropic cone |
| **`train_clean` `mu_corpus` (`norm=0.6756`)** | **1.0000** | **1.0000** | **`+0.1146`** | **`-0.0014`** | **`+0.1160` (`2.3×`!)** | Zero leakage; tách bạch rõ positive vs cross-video distractor |

*Tests:* `pytest -q tests/localization/test_video_evidence_graph.py` → **`9 passed in 2.99s`**.

### Tách biệt `[PROXY]` vs Ground Truth & Hạn chế Dataset

- **Đo lường `object_state_transition` `[PROXY]` (`n=15`, `H-CORE-5`):**
  - `model_global_weight` (phi tuần hoàn, `norm=0.0178` ở `best_ep=1`): `vs_temporal_reversal AUROC=0.0000`, `vs_cross_video_mismatch AUROC=0.5200 (pair_acc=0.6000)`.
  - `proposals_per_event` (**có cảnh báo anchor circularity**): `vs_temporal_reversal AUROC=1.0000`, `vs_cross_video_mismatch AUROC=0.7378 (pair_acc=0.6667)`.
- **Export `state_dir_vec` (`dim=192`, strictly exterior):** `H-CORE-5` (`2.207/4.345` valid, `50.8%`), `H-CORE-5b` (`2.200/4.345` valid, `50.6%`).
- **Kết quả `H-CORE-6` trên `H-CORE-5b` (`norm=0.600471`, receipts: [fixed_proposal_ablation.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore6_on_hcore5b/fixed_proposal_ablation.json), [fixed_proposal_ablation_per_event.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore6_on_hcore5b/fixed_proposal_ablation_per_event.json)):**
  - `entity_consistency` actor-swap `[PROXY]` (`n=163`, `mu_corpus`): **`AUROC=0.9995, pair_acc=1.0000`** (`mean_pos=+0.1943` vs `mean_neg=-0.0023`).
  - `object_state_transition` `model_global_weight` (phi tuần hoàn, `n=61`): `vs_temporal_reversal AUROC=0.0559 (pair_acc=0.0984)`, `vs_cross_video_mismatch AUROC=0.4953 (pair_acc=0.4754)` — **chứng minh 1 vector trọng số toàn cục chưa query-conditioned không thể biểu diễn các cặp trạng thái trái nghĩa (`open` vs `close`)**!
  - `object_state_transition` `proposals_per_event` (`n=56`, có cảnh báo anchor circularity): `vs_temporal_reversal AUROC=1.0000`, `vs_cross_video_mismatch AUROC=0.8814 (pair_acc=0.8750)`.
  - Xem bảng GT đầy đủ các mode `temporal_only`/`combined_rep_anti_dbOFF` tại [temporal_grounding_ablation.md](file:///D:/PROJECT/VIDENTRA/benchmark/temporal_grounding_ablation.md).
- **Hạn chế trung thực (Limitations):** ActivityNet Captions **không có nhãn người-theo-ID (entity track IDs) hay nhãn trạng thái đối tượng (object-state GT)** từ con người; do đó mọi chỉ số `AUROC` trên actor-swap / temporal-reversal / state-swap **đều là `[PROXY]` chẩn đoán cơ chế**, KHÔNG được coi là cải thiện GT localization. Tương tự, đầu ra VLM/detector không phải human truth, và `ASRSegments` vắng mặt trên `200/200` gold video `Tune` phải giữ nguyên trạng thái `UNKNOWN`.

---

## 5. Wave 7–8: Query-Conditioned Bilinear `IntraEventPrePostDelta` (`H-CORE-7` & `H-CORE-8`)

Receipts:
- `H-CORE-7`: [train_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore7_qcond_state/s42_wconc005/train_receipt.json), [eval_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore7_qcond_state/s42_wconc005/eval_tune_vprg/eval_receipt.json), [fixed_proposal_ablation_qcond.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore7_gv_ablation/fixed_proposal_ablation_qcond.json)
- `H-CORE-8`: [train_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore8_explicit_simul_qstate/s42/train_receipt.json), [eval_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore8_explicit_simul_qstate/s42/eval_tune_vprg/eval_receipt.json), [vs_refs_video_clustered_stats.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore8_explicit_simul_qstate/s42/eval_tune_vprg/vs_refs_video_clustered_stats.json)

### 5.1 Giải quyết hoàn toàn lỗi global vector (`#91`) — Kiểm chứng `[PROXY]` Phi Tuần hoàn
Thay `proj.weight` toàn cục bằng bilinear **query-conditioned** `q_dir = norm(W_t(q_k))` và `v_delta = norm(W_v(v_post - v_pre))` (strictly exterior, `0.0` interior dependence) kèm `L_state_dir` (đối sánh đảo dấu `Pre↔Post` và `state_swap` từ donor bank `32.6K`).

| Chỉ số `[PROXY / KHÔNG PHẢI GT]` | `H-CORE-6` (`model_global_weight`, `n=61`) | **`H-CORE-7` (`query_conditioned`, `n=464`)** | **`H-CORE-8` (`query_conditioned`, `explicit_simul_only`)** |
|---|---:|---:|---:|
| `vs_temporal_reversal_auroc` | `0.0559` *(pair_acc `9.84%`)* | **`0.9978`** *(pair_acc **`96.98%`**)* | **`0.9980`** *(quick sym)* |
| `vs_cross_video_mismatch_auroc` | `0.4953` *(pair_acc `47.54%`)* | **`0.8676`** *(pair_acc **`87.72%`**)* | — |
| `entity_consistency` actor-swap (`mu_corpus`, `n=163`) | `0.9995` *(pair_acc `100%`)* | **`0.9996`** *(pair_acc **`100.00%`**)* | — |
| Kiểm chứng độc lập within-video `same-p0_ctx` (`n=1.580`) | — | **`AUROC=0.8054`** *(pair_acc **`83.42%`**, `+0.5675 vs +0.1267`)* | — |
| `alpha_state` (residual scale) / `q_dir` pairwise cos | — | `-0.0718` / `0.0322` *(không collapse)* | **`+0.0194`** / `0.0327` *(không collapse)* |

*Caveat minh bạch:* Kiểm tra within-video `same-p0_ctx` loại trừ phần lớn shortcut `+Δtau`/FiLM `p0_ctx`, dù `t_ctx` vẫn mang `ord_k` và `v_mod` mang `tau` PE. `H-CORE-8` tái lập sạch tín hiệu `q_state_dir` với `alpha_state > 0`.

### 5.2 Tác động trên `VideoEvidenceGraph` (`Trident-12`, `oracle_reach_ev=654/807 = 81.04%`, `41.7s` CPU)
- `non_graph_base`: `FC@1=20.00%, Strict=6.50%, PE@0.5=49.83%, Dup=22, AdjM=69, IdC=76, ConcSep=28/217, 0.06 ms`.
- **`object_state_transition_dbOFF` (`query_conditioned`):** **`20.50% (+0.50pp, CI95[+0.0,+1.5], p=1.0, 1W/0L)`**, **`Dup 22→16`**, `2.31 ms` — lần đầu trụ trạng thái phi tuần hoàn cải thiện `FC@1` và giảm `Dup`.
- **`combined_dbOFF`:** **`22.00% (+2.00pp, CI95[+0.5,+4.0], boot sig=True / McNemar p=0.125, 4W/0L)`**, `6.37 ms`.
- **`combined_rep_anti_dbOFF`:** **`22.00% (+2.00pp, CI95[-0.5,+4.5], p=0.219, 5W/1L)`**, `PE@0.5=50.40% (+0.57pp)`, **`Dup 22→10 (-55%)`**, `AdjM 69→52`, `IdC 76→74`, `6.36 ms`.
- Cả `H-CORE-7` lẫn `H-CORE-8` giữ trạng thái **`HOLD`** (`NR-22`/`NR-23`, không nhân rộng 3 seed do hồi quy `Tune Strict -3.00pp`).
