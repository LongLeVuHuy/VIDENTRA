# Temporal Grounding & Graph Alignment Ablation Report (`Track C`: `H-CORE-2` → `H-CORE-6`)

> **Trạng thái kiểm chứng:** Tất cả số liệu bên dưới được trích trực tiếp từ receipts JSON thực chạy trên **`ActivityNet Captions` `Tune 200q` (`128f`, official `evaluate_activitynet_full_chain`, `tol=1e-6s`)** và **`VPRG Dev` (`N=4,885`, `48f`)** với **`10,000× source_group_id` cluster bootstrap `CI95` + Exact McNemar**.  
> **Zero-Leakage Declaration:** Các tập niêm phong **`Valid-Confirm`, `Test`, `fresh_test`, `val_2`, `tvr_val`** hoàn toàn **chưa chạm**. Mọi trọng số/thống kê (`mu_corpus`, `AFG` weights, `CHNM` donor bank) chỉ fit trên `train_clean` (`2,400` video / `115,200` frames).  
> **Hardware:** Local `NVIDIA GeForce RTX 3060 Laptop GPU (6 GiB VRAM)` + `32 GB RAM` (tất cả `H-CORE-2` & `H-CORE-6` chạy **CPU-only, `0 MiB` VRAM**).

---

## 1. Tổng hợp Thực nghiệm End-to-End Grounding (`Tune 200q`, `tol=1e-6s`)

| Phương pháp | Seed / Frames | `VH@1` | `FC@1` | `Strict` (`1e-6s`) | `PE@0.5` | `mIoU` | `K>=4` (`n=113`) | `<5s PE` | `ConcSep` | `Dup / AdjM / IdC` | Receipt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `R0_e2e` (baseline ref) | 3-seed / 128f | 91.00% | 29.00% | 8.00% | 55.70% | 51.77% | — | 19.70% | 40/209 | 6 / 24 / 43 | `hcore3_order_debiased/.../eval_receipt.json` |
| `V5_e2e` (Champion ref) | 3-seed / 128f | 91.50% | 27.50% | 11.00% | 57.42% | 52.03% | — | 22.73% | 52/212 | 4 / 24 / 43 | `hcore3_order_debiased/.../eval_receipt.json` |
| `V5_plus_G_e2e` (ref) | 3-seed / 128f | 91.50% | **29.50%** | 12.50% | **58.11%** | **52.79%** | — | **29.55%** | 72/209 | 7 / 27 / 44 | `hcore3_order_debiased/.../eval_receipt.json` |
| `VPG v5 (s42)` (1-seed ctrl) | 1-seed / 128f | 91.50% | 27.50% | 12.50% | 56.16% | 50.99% | 11.50% (`13`) | 19.26% | 73/217 | 6 / 25 / **41** | `hcore5_chnm/step4a_controls/step4a_results.json` |
| **`H-CORE-2` (`Gq-Lite + Calibrated-AFG` fit)** | CPU on `V5` | 91.50% | 28.50% | **13.50%** | — | — | — | — | — | — | `hcore2_calibrated_afg/hcore2_results.json` |
| `H-CORE-3` (`OrderDebiased`) | 1-seed / 128f | 91.50% | 24.00% | 7.50% | 54.66% | 50.98% | 0.00% | 25.19% | 39/217 | 6 / 37 / 54 | `hcore3_order_debiased/.../eval_receipt.json` |
| `H-CORE-4` (`MSTrident`, `48f` probe) | 1-seed / 48f | 91.50% | 24.50% | 7.50% | 54.20% | 50.52% | 12.39% (`14`) | 28.15% | 47/217 | 29 / 48 / 60 | `hcore4_ms_trident/.../step3a_results.json` |
| `H-CORE-4` (`MSTrident`, argmax) | 1-seed / 128f | 91.50% | 17.50% | 5.00% | 45.57% | 44.41% | 3.54% (`4`) | 14.07% | 18/217 | 28 / 69 / 78 | `hcore4_ms_trident/.../eval_receipt.json` |
| `H-CORE-4b` (`AdaptiveTrident`, argmax) | 1-seed / 128f | 91.50% | 20.50% | 6.50% | 50.52% | 47.08% | 7.96% (`9`) | 19.26% | 25/217 | 41 / 53 / 68 | `hcore4b_adaptive_trident/.../eval_receipt.json` |
| **`H-CORE-4b` (`base_pred_spans` axial)** | 1-seed / 128f | 91.50% | 26.00% | **13.50%** | 55.35% | 50.86% | 9.73% (`11`) | 23.70% | 55/217 | 5 / 31 / 58 | `hcore5_chnm/step4a_controls/step4a_results.json` |
| **`H-CORE-5` (`RelAware-CHNM` ep=1)** | 1-seed / 128f | 91.50% | **28.50%** | 12.00% | **56.50%** | 51.06% | **13.27% (`15`)** | 20.00% | 65/217 | **4** / 29 / 48 | `hcore5_chnm/s42_warmstart/.../eval_receipt.json` |
| **`H-CORE-5b` (`2-stage + 32.6K Bank`, ep=6)** | 1-seed / 128f | 91.50% | 26.00% | 9.50% | 56.16% | **51.15%** | 10.62% (`12`) | 19.26% | **57/217** | 6 / 37 / 48 | `hcore5b_diff_lr_bank/s42_warmstart/.../eval_receipt.json` |

*Ghi chú:* Tất cả nhánh đều đạt `K>=6 = 0/33 (0.00%)`. Trên `VPRG Dev (N=4,885, 48f)`, `H-CORE-5b + D1-1b` là mô hình 1-seed tốt nhất (`R@10@0.5 = 59.67%`, `R@10@0.7 = 40.21%`, `R@100@0.7 = 43.25%`).

### Chi tiết `H-CORE-2` (`Calibrated-AFG` trên `V5` CPU pool, `hcore2_results.json`)
| Cấu hình | `FC@1` | `Strict` (`1e-6s`) | Mean Solver (`ms`) |
|---|---:|---:|---:|
| `C0_V5_frozen` (official ref) | 27.50% | 11.00% | — |
| `REF_V5_plus_G_frozen` (official ref) | 29.50% | 12.50% | — |
| `C0_V5_cpu_base` | 28.50% | 12.00% | 0.0005 |
| `AC_a_GqLite_Markov1` | 28.50% | 13.00% | 0.66 |
| `AC_b_AFG_Allen_Dustbin` | 28.00% | 12.50% | 3.65 |
| `AC_c_AFG_Anti_Rep` | 28.50% | 13.50% | 4.06 |
| `AC_d_AFG_Full_fit` (`train_clean` `n=250`) | 28.50% | 13.50% | 4.25 |
| `AC_d_AFG_prior_ref` | 28.50% | **14.00%** | 5.24 |
| `AC_stress_flip10` / `flip20` | 28.50% / 28.50% | 13.50% / 13.50% | 4.69 / 5.12 |

---

## 2. `H-CORE-6`: Fixed-Proposal 3-Pillar Ablation (`VideoEvidenceGraph`, CPU-only)

### 2.1. Tổng quan theo Proposal Pool (trên `Tune 200q`, `tol=1e-6s`)

1. **`V5_plus_G` frozen pool** (`work/experiments/hcore6_fixed_proposal_sanity/fixed_proposal_ablation.json`, `73.32s` CPU):
   - `non_graph = 27.50%` (`Strict=12.50%, PE@0.5=57.77%`).
   - Tất cả mode đơn lẻ (`temporal_only`, `entity_consistency`, `object_state_transition`, `sparse_gv_evidence`) = **`27.50%` (`Δ=+0.00pp, CI95[-2.00,+2.00], p=1.0000`)**; `combined` = `27.00% (-0.50pp, p=1.0000)`.
   - Nguyên nhân: `dustbin` fallback cao (`179–198` lần) + thiếu `state_dir_vec`.

2. **`H-CORE-4b` Trident-12 (`oracle_reach_ev = 651/807 = 80.67%`) — `v1` (`NR-19`) vs `v2` (IDF/contrast + quoted-literal-only)**:
   - **`v1` (hist. `NR-19` receipt: `work/experiments/hcore6_on_hcore4b/fixed_proposal_ablation.json`, `62.98s`):**
     - `non_graph_base = 20.50%` (`Strict=6.50%, Dup=20, AdjM=57, IdC=68`).
     - **`sparse_gv_evidence_dbON/dbOFF`:** **`16.50%` (`Δ=-4.00pp, CI95[-7.00,-1.50], p=0.0078`)**, `IdC 68→86`, `AdjM 57→75` (**`NR-19`**: cộng dồn thô `FrameObjects` `person` xuất hiện >90% frames + OCR unquoted gây thiên lệch span dài!).
   - **`v2` fixed (`work/experiments/hcore6_on_hcore4b/fixed_proposal_ablation_v2.json`, `30.89s`):**
     - **`sparse_gv_evidence_dbON/dbOFF`:** **`20.50%` (`Δ=+0.00pp, CI95[+0.00,+0.00], p=1.0000`)** — triệt tiêu hoàn toàn hồi quy `-4.00pp`!
     - `combined_rep_anti_dbOFF`: `20.50%` (`CI95[-3.00,+3.00], p=1.0000`), **`Dup 20→13, AdjM 57→46, ConcSep 25→29/217`**, `4.84 ms`.

3. **`H-CORE-5` Trident-12 (`best_ep=1` → pool sụp, `oracle_reach_ev = 514/807 = 63.69%`)**:
   - `dustbin=ON` fallback **`869/869` (100%)** vì Trident logits phẳng; `non_graph_base = 7.50%` (`Dup=244, AdjM=257`).
   - `dbOFF`: `object_state_transition` (`proposals_per_event`, `60` active `cue&valid` clauses) đạt `9.00% (+1.50pp, CI95[+0.00,+3.50], p=0.2500, 3W/0L)`; `model_global_weight` (non-circular, `norm=0.0178`) = `7.50% (+0.00pp)`.
   - **Phát hiện bug `NR-20`:** Within-video `v_mean` centering trong `entity_consistency` ép 2 span cùng video tương quan âm (`-0.81` trên video 2 event!), `actor-swap AUROC=0.4106` (`fixed_proposal_ablation.json`).
   - **Sửa `NR-20` (`fit_corpus_global_mean` trên `train_clean`, `norm=0.6756`):** `mu_corpus_train_clean.npy` nâng `entity_consistency` actor-swap `AUROC` từ **`0.4106 → 1.0000`** (`pair_acc 0.1534 → 1.0000`, margin **`+0.1160`**, gấp **2.3×** raw L2 cosine fallback `+0.0505`).

4. **`H-CORE-5b` Trident-12 (`best_ep=6`, `oracle_reach_ev = 653/807 = 80.92%` — POOL TỐT NHẤT) + `mu_corpus_train_clean.npy` + `v2` `sparse_gv_evidence`**:
   - Active state: `108/869` `state_cue`, `463` `prepost_valid`, **`61` `cue & valid`**, **`prepost_delta.proj.weight norm = 0.600471` (`33.7×` so với `H-CORE-5`)**.
   - **Bảng đầy đủ (Non-circular `model_global_weight`: `fixed_proposal_ablation.json`, `32.28s` CPU | Per-event anchor: `fixed_proposal_ablation_per_event.json`, `38.5s` CPU):**

| Mode (`dustbin=OFF`, `non_graph_base=19.50%`) | `state_dir_source` | `FC@1` | `Δ vs non_graph` (`CI95`, Exact McNemar `p`) | `Strict` | `PE@0.5` | `Dup / AdjM / IdC` | `ConcSep` | `ms` |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `REF_hcore4b_base_axial` (`H-CORE-5b` axial) | — | 26.00% | ref axial | 9.00% | 55.93% | 0 / 38 / 48 | 57/217 | 0.00 |
| `non_graph_base` (`Trident-12` argmax) | — | 19.50% | ref pool | 6.50% | 49.71% | 20 / 68 / 78 | 27/217 | 0.04 |
| `temporal_only_dbOFF` | — | **21.00%** | `+1.50pp [+0.00,+3.50] p=0.2500` (`3W/0L`) | 6.50% | 50.17% | 20 / 77 / 78 | 34/217 | 3.41 |
| `entity_consistency_dbOFF` (`mu_corpus`) | — | 19.50% | `+0.00pp [+0.00,+0.00] p=1.0000` | 6.50% | 49.71% | 20 / 69 / 78 | 28/217 | 3.29 |
| `sparse_gv_evidence_dbOFF` (`v2`) | — | 19.50% | `+0.00pp [+0.00,+0.00] p=1.0000` | 6.50% | 49.71% | 19 / 69 / 79 | 27/217 | 0.62 |
| `object_state_transition_dbOFF` *(non-circular)* | `model_global_weight` | 19.00% | `-0.50pp [-1.50,+0.00] p=1.0000` (`0W/1L`) | 6.50% | 49.48% | 20 / 68 / 78 | 26/217 | 0.26 |
| `object_state_transition_dbOFF` *(anchor circ.)* | `proposals_per_event` | 20.00% | `+0.50pp [+0.00,+1.50] p=1.0000` (`1W/0L`) | 6.50% | 49.60% | 18 / 68 / 77 | 27/217 | 0.21 |
| `combined_dbOFF` *(non-circular)* | `model_global_weight` | 21.00% | `+1.50pp [+0.00,+3.50] p=0.2500` (`3W/0L`) | 6.50% | 50.06% | 20 / 78 / 77 | 38/217 | 4.23 |
| `combined_dbOFF` *(anchor circ.)* | `proposals_per_event` | 21.50% | `+2.00pp [+0.50,+4.00] p=0.1250` (`4W/0L`) | 6.50% | 50.06% | 17 / 74 / 75 | 38/217 | 4.99 |
| **`combined_rep_anti_dbOFF` *(non-circular)*** | `model_global_weight` | **22.00%** | **`+2.50pp [+0.00,+5.00] p=0.1250`** | 6.00% | **51.09%** | **13 / 48 / 74** | 47/217 | 4.57 |
| **`combined_rep_anti_dbOFF` *(anchor circ.)*** | `proposals_per_event` | **22.50%** | **`+3.00pp [+0.50,+6.00] p=0.0703` (`7W/1L`)** | 6.00% | **51.09%** | **12 / 48 / 72** | 47/217 | 7.31 |

*Trên `dustbin=ON` (non-circular):* `temporal_only=20.00% (+0.50pp, FB=163)`, `combined=20.00% (+0.50pp, FB=159)`, `combined_rep_anti=20.00% (+0.50pp, FB=135, p=1.0000)`. `dustbin=OFF` luôn mở khóa thêm `+1.0..+2.0pp` khi pool đề xuất không sụp (`oracle_reach_ev=80.92%`).

### 2.2. `[PROXY / COUNTERFACTUAL PROBES - NOT GT]` (Tách biệt cứng khỏi GT metrics)

| Probe (`H-CORE-5b` graphs, `seed=20261213`) | `n_pairs` | `AUROC` | `pair_acc` | Ghi chú khoa học |
|---|---:|---:|---:|---|
| `entity_consistency` cross-video actor swap (`mu_corpus`) | 163 | **0.9995** | **1.0000** | `mean_pos=+0.1943` vs `mean_neg=-0.0023` (vs **`0.4106`** trước fix `NR-20`) |
| `object_state_transition` `model_global_weight` vs temporal reversal | 61 | **0.0559** | 0.0984 | Non-circular; **1 vector toàn cục không phân biệt được hướng đối lập (`open` vs `close`)**! |
| `object_state_transition` `model_global_weight` vs cross-video mismatch | 61 | 0.4953 | 0.4754 | Gần ngẫu nhiên khi không điều kiện hóa theo loại `state_cue` |
| `object_state_transition` `proposals_per_event` vs temporal reversal | 56 | 1.0000 | 1.0000 | Có anchor circularity (`state_dir_vec` lấy từ `axial_pred`) |
| `object_state_transition` `proposals_per_event` vs cross-video mismatch | 56 | 0.8814 | 0.8750 | Có anchor circularity — chỉ xem là upper-bound diagnostic |

---

## 3. Compute Telemetry (`NVIDIA RTX 3060 Laptop GPU 6 GiB` + `CPU`)

| Pha / Run | Thiết bị | `best_ep` | Wall Time (`s`) | Peak VRAM Reserved (`MiB`) | Eval `P50 / P95` (`ms`) |
|---|---|---:|---:|---:|---:|
| `H-CORE-3` (`full_s20261213`) | RTX 3060 | 14 | 1,002.15 | 1,352.0 | 153.33 / 164.34 (`65.99 MiB` eval) |
| `H-CORE-4` (`full_s20261213`) | RTX 3060 | 15 | 1,097.09 | 1,522.0 | 183.48 / 217.71 (`67.19 MiB` eval) |
| `H-CORE-4b` (`full_s20261213`) | RTX 3060 | 13 | 955.16 | 1,506.0 | 180.51 / 189.56 (`66.64 MiB` eval) |
| `H-CORE-5` (`s42_warmstart`) | RTX 3060 | 1 | 929.38 | 2,340.0 | 196.90 / 211.22 (`66.76 MiB` eval) |
| `H-CORE-5b` (`s42_warmstart`) | RTX 3060 | 6 | 1,032.93 | 2,314.0 | 194.39 / 213.46 (`66.76 MiB` eval) |
| `H-CORE-6` (`fixed_proposal_ablation`) | **CPU-only** | — | 30.89–73.32 | **0.0** | `0.04–7.31 ms/query` |

---

## 4. Kết luận Khoa học & Hạn chế Chính
1. **`Calibrated-AFG` + `psi_rep` + `psi_anti` (`dbOFF`) thực sự sửa lỗi chồng lấn trên đề xuất đa thang:** Trên `H-CORE-5b` Trident-12 (`oracle_reach_ev=80.92%`), `combined_rep_anti_dbOFF` cắt **`Dup 20→13 (12 per-ev), AdjM 68→48`** và tăng `FC@1` **`+2.50pp` non-circular (`p=0.1250`) / `+3.00pp` per-event (`p=0.0703`, `7W/1L`)** với chi phí `4.57–7.31 ms` CPU — **tuy nhiên chưa vượt ngưỡng ý nghĩa thống kê `p<0.05` sau Holm-Bonferroni**, và chưa thắng được `base_pred_spans` axial (`26.00%` / `V5+G 29.50%`).
2. **Vì sao 2 trụ mới chưa tạo bước nhảy GT:**
   - `sparse_gv_evidence` v2 đã triệt tiêu **`NR-19` (`-4.00pp → +0.00pp`)**, nhưng ActivityNet captions hầu như thiếu quoted OCR literals và `ASR` (`0/200` gold vids).
   - `entity_consistency` đã sửa **`NR-20` (`AUROC 0.4106 → 0.9995–1.0000`)**, nhưng ở cấp độ chọn span *trong cùng một video*, đa số span chia sẻ cùng actor nên tín hiệu `same_entity` khá phẳng (`+0.00pp`).
   - `object_state_transition` không điều kiện hóa (`1` vector `model.prepost_delta.proj.weight` toàn cục) không thể mô hình hóa đồng thời các cặp động từ trái nghĩa (`open` vs `close`, `AUROC=0.0559`); hướng tiếp theo nếu muốn kích hoạt cần **cue-conditioned direction prototypes** (`open`, `close`, `enter`, `exit`, ...).
3. **Bằng chứng Pareto rõ ràng (`NR-21`):** `H-CORE-5b` cải thiện `VPRG Dev` (`IoU 0.7 = 40.21%`, `R@100@0.7 = 43.25%`) và `oracle_reach_ev=80.92%`, nhưng `L_conc_preserve (w=0.20)` đến `ep=6` làm tăng `AdjM 25→37` và hạ `Tune Strict FC@1` (`12.50% → 9.50%, p=0.03125`).

---

## 5. Wave 7–8: Chẩn đoán `NR-21`/`NR-22`/`NR-23` & Zero-Leakage Complementary Span Fusion

Receipts:
- `H-CORE-7` (`w_conc=0.05`): [eval_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore7_qcond_state/s42_wconc005/eval_tune_vprg/eval_receipt.json), [concurrence_gate_probe.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore7_qcond_state/s42_wconc005/concurrence_gate_probe.json)
- `H-CORE-8` (`explicit_simul_only`): [eval_receipt.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore8_explicit_simul_qstate/s42/eval_tune_vprg/eval_receipt.json), [vs_refs_video_clustered_stats.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore8_explicit_simul_qstate/s42/eval_tune_vprg/vs_refs_video_clustered_stats.json)
- Zero-Leakage OOF Fusion: [fusion_results.json](file:///D:/PROJECT/VIDENTRA/work/experiments/hcore7_fusion/fusion_results.json) (`330.6s` CPU, fit trên `train_clean` internal val `300q`, `seed=20261125`)

| Phương pháp / Probe | `Tune FC@1` | `Tune Strict` (`1e-6s`) | `AdjM` | `ConcSep` | `VPRG R@10@0.5` (`+D1-1b`) | `VPRG R@10@0.7` (`+D1-1b`) | `VPRG R@100@0.7` (`+D1-1b`) | Trạng thái |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `H-CORE-7` (`w_conc=0.05`, `cg=learned ~0.55`) | 25.50% | 9.50% *(`-3.00pp, p=0.03125`)* | 36 | 57/217 | 60.10% *(raw `58.64%`)* | 40.15% *(raw `39.05%`)* | 43.25% | `HOLD` (`NR-22`) |
| `H-CORE-7` **post-hoc `cg=False` (`1.0` eval)** | **27.00%** *(`+1.50pp`)* | **11.00%** *(`+1.50pp, 3W/0L`)* | **30** | 65/217 | **61.13%** *(`+1.03pp`, raw `59.67%`)* | **41.12%** *(`+0.97pp`, raw `39.96%`)* | — | Inference-time sharpening (`#111`) |
| **`H-CORE-8` (`explicit_simul_only` train=eval `1.0`)** | 25.50% | 9.50% *(`-3.00pp, 0W/6L, p=0.03125`)* | 35 | 61/217 | 60.10% *(raw `58.64%`)* | **`40.39%`** *(raw `39.29%`)* | **`43.37%`** *(best clean 1s)* | `HOLD` (`NR-23`) |
| **`V5_plus_G_e2e` + `H-CORE-4b` `dur_gate_tight_oof`** | **29.50%** *(`Δ=0.00pp`)* | **`14.00%`** *(`+1.50pp [0.0,+3.5], 3W/0L, p=0.250`)* | — | 74/209 | **60.46%** (`3-BB`) / **60.58%** (`2-BB`) | 39.90% / 39.72% | — | `[ZERO-LEAKAGE LOCKED-PARAM]` |

- **Phát hiện nhân quả (`NR-23`):** Toggling `concurrence_gate=False` sau khi huấn luyện ở `H-CORE-7` (`#111`, `conc_gate_proj` kẹt ở `mean=0.5489`) tạo bước nhảy lớn (`Tune +1.5/+1.5pp`, `VPRG +1.03/+0.97pp → 61.13%/41.12%`). Tuy nhiên, khi huấn luyện sạch `explicit_simul_only` (`g=1.0` từ step 0) trong `H-CORE-8`, **hiện tượng này không tái lập** (`Tune` giữ `25.50% / 9.50%`, `AdjM=35`, `VPRG 60.10% / 40.39%`), chứng minh `#111` là **hiệu ứng competition-sharpening lúc suy luận (`train @ 0.55 → eval @ 1.0`)**, còn hồi quy **`Strict -3.00pp (0W/6L)`** xuyên suốt `H-CORE-5b/7/8` xuất phát từ **chế độ huấn luyện đa nhiệm Stage-2 `48f→128f`**.
- **Complementary Fusion (`dur_gate_tight_oof`: `tau=0.2, ratio=0.75`, `0.010 ms/q` CPU, `0 MiB` VRAM):** Không có rò rỉ (`0` tuning trên `Tune`/`VPRG`; lưu ý nhỏ là `train_clean_internal_val_300q` cũng là tập early-stopping của `V5`/`H4b`). Trên `V5+G Tune`: giữ nguyên `FC@1=29.50%`, `K>=4=15.93%`, `K>=6=6.06%`, `<5s=30.95%`, nâng `Strict 12.50% → 14.00% (+1.50pp)`, giảm `over>2x 23.34% → 22.58%`. Trên `VPRG Dev + D1-1b`: `GT<10s +5.99pp (42.61%) / +5.14pp (41.97%)` và `over>1.5x -4.77pp / -4.09pp`.
