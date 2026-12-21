# Kiểm Toán Tính Nhất Quán Thực Thể, Chuyển Đổi Trạng Thái Vật Thể & Độ Phủ Bằng Chứng (`Tune 200q`)

- **Ngày thực hiện:** `2026-12-21` · **Seed:** `20261213` · **Thiết bị:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0 MiB` VRAM)
- **Git HEAD:** `ccd92c0b3a1ba5bf39e0d958cba0fcee87157dbd`
- **Script:** [`scripts/diagnose_entity_state_errors.py`](../../scripts/diagnose_entity_state_errors.py) · **TDD Tests:** [`tests/evaluation/test_entity_state_diagnostics.py`](../../tests/evaluation/test_entity_state_diagnostics.py) (`4 passed in 4.81s`)
- **Artifact JSON:** [`work/experiments/entity_state_audit_20261221/audit.json`](../../work/experiments/entity_state_audit_20261221/audit.json)
- **Zero Leakage:** Chỉ đánh giá trên `Tune 200q` (`200` queries, `869` events, `220` gallery videos). Không mở `Valid-Confirm`, `Test`, `fresh_test`, `tvr_val`, hoặc `val_2`.

> [!WARNING]
> **Giới Hạn Khoa Học Bắt Buộc (Tách Biệt GT vs. Proxy):**
> ActivityNet Captions / `Tune 200q` **không có** nhãn ground-truth do con người gán cho **ID theo dõi thực thể (entity track IDs)** hay **trạng thái đối tượng (object state labels)**. Mọi lát cắt `entity`, `actor_swap_risk`, `occlusion/re-appearance`, `state_transition` và tín hiệu `Pre→Post` dưới đây đều được gắn nhãn **`[PROXY]`** — chúng chỉ đo tỷ lệ xuất hiện/tín hiệu tương quan trên tập `Tune`, **không** thay thế metric quyết định chính thức (`FC@1`, `Strict FC@1`, `PE@0.5`, `mIoU`) từ `evaluate_activitynet_full_chain(tol=1e-6s)`.

---

## 1. Metric Ground-Truth Chính Thức (`evaluate_activitynet_full_chain`, `tol=1e-6s`)

| Arm (`Tune 200q`) | `VH@1` | `FC@1` (Mono) | `Strict FC@1` | `PE@0.5` (E2E) | `mIoU` (E2E) |
|---|---:|---:|---:|---:|---:|
| **`R0_e2e` (`vpg_sota_v4/rl`)** | `91.00%` | `29.00%` | `8.00%` | `55.70%` | `51.77%` |
| **`V5_plus_G_e2e` (`VPG v5 + Sinkhorn OT`)** | `91.50%` | `29.50%` | `12.50%` | `58.11%` | `52.79%` |

---

## 2. Độ Phủ Bằng Chứng Candidate-Local Hiện Có (`corpus_metadata.db` + `capture_128f`)

| Nguồn bằng chứng | Số dòng | Phủ Gallery (`220` vid) | Phủ Gold (`200` vid) | Ghi chú kỹ thuật & Ràng buộc `UNKNOWN` |
|---|---:|---:|---:|---|
| **`Videos` / `OfflineVideoNarrations`** | `220` | `220/220` (`100.0%`) | `200/200` (`100.0%`) | Metadata gốc + narration offline sẵn có |
| **`Keyframes` / `KeyframeMap` (VFR PTS)** | `36,643` | `220/220` (`100.0%`) | **`200/200` (`100.0%`)** | **`100%`** dòng có đủ `pts`, `time_base` và `phash` |
| **Shot / Cut boundaries (`sampling_reason`)** | — | — | **`193/200` (`96.5%`)** | Gồm `cut_before`/`cut_after`/`change_trigger` (7 video tĩnh không cắt) |
| **`FrameObjects` (YOLO detections)** | `78,972` | `220/220` (`100.0%`) | **`200/200` (`100.0%`)** | `199/200` có `person` (`conf>=0.35`); **`189/200` (`94.5%`) có `>=2 person`/frame** (`[PROXY]` — không phải track ID!) |
| **`OCRObservations`** | `5,880` | `190/220` (`86.4%`) | **`170/200` (`85.0%`)** | `30/200` video không có OCR ⇒ phải giữ trạng thái **`UNKNOWN` (`potential=0`)** |
| **`ASRSegments`** | `1,167` | `20/220` (`9.1%`) | **`0/200` (`0.0%`)** | **Cảnh báo:** `100%` video vàng `Tune` thiếu ASR ⇒ ASR hoàn toàn là `UNKNOWN`, cấm phạt âm! |
| **Capture `128f` (VPG full signals)** | `1,000` rec | Top-5/q | **`198/200` (`99.0%`)** | `base/seed_spans`, `p_start/p_end`, `inside_probs`, `pts` đơn điệu `198/198` |
| **Backbone curves (`capture_128f`)** | — | — | `pe_bigg/pe_l`: **`196/200` (`98.0%`)** · `sig400`: **`198/200` (`99.0%`)** | Đủ 3-BB cho `98%` video vàng |

---

## 3. Phân Tích Nhất Quán Thực Thể (`P1_Entity_Consistency`, `[PROXY]` Slices)

| Lát cắt `[PROXY]` (`Tune 200q`, `N=200`) | `N` (`%`) | Mean `K` | `R0` `FC@1` / `Strict` / `PE@0.5` | `R0` `IdConf` / `AdjM` / `Dup` | `V5+G` `FC@1` / `Strict` / `PE@0.5` | `V5+G` `IdConf` / `AdjM` / `Dup` |
|---|---:|---:|---:|---:|---:|---:|
| **`has_entity_continuity_cue`** | `160` (`80.0%`) | `4.47` vs `3.83` | `28.8%` / `8.1%` / `55.2%` *(no: `30.0%`)* | `34` / `18` / `3` | `29.4%` / `11.3%` / `56.7%` *(no: `30.0%` / `17.5%`)* | `39` / `23` / `4` |
| **`has_same_entity_edge` (`Gq-Lite`)** | `90` (`45.0%`) | `4.53` vs `4.19` | `27.8%` / `8.9%` / `52.9%` *(no: `30.0%`)* | `22` / `11` / `2` | `28.9%` / `13.3%` / `53.7%` *(no: `30.0%` / `62.0%`)* | `29` / `16` / `3` |
| **`has_ambig_coref` (`Gq-Lite` abstain)** | `0` (`0.0%`) | — | *(0 cạnh gắn cờ trên Tune; `38` là tổng cấp edge/tính riêng ở `query_understanding`)* | — | — | — |
| **`has_multi_actor`** | `114` (`57.0%`) | `4.30` vs `4.41` | `35.1%` / `10.5%` / `54.7%` *(no: `20.9%`)* | `21` / `13` / `6` | `35.1%` / `16.7%` / `57.6%` *(no: `22.1%`)* | `23` / `17` / `5` |
| **`actor_swap_risk_proxy`** | `86` (`43.0%`) | `4.52` vs `4.21` | `33.7%` / `9.3%` / `54.2%` *(no: `25.4%`)* | `16` / `9` / `3` | `34.9%` / `14.0%` / `56.0%` *(no: `25.4%`)* | `19` / `13` / `2` |
| **`has_shared_object` (COCO `>=2` clauses)** | **`44` (`22.0%`)** | **`5.25`** vs `4.09` | **`22.7%`** / `4.6%` / `52.4%` *(no: `30.8%`)* | `8` / `5` / `1` | **`20.5%`** / `6.8%` / `55.8%` *(no: `32.1%`)* | `10` / `8` / `1` |
| **`has_occlusion_cue` (lexical)** | `50` (`25.0%`) | `4.50` vs `4.29` | `26.0%` / `6.0%` / `54.2%` *(no: `30.0%`)* | `6` / `7` / `1` | `26.0%` / `8.0%` / `52.9%` *(no: `30.7%`)* | `10` / `14` / `4` |
| **`has_repeat_edge` (`Gq-Lite`)** | **`25` (`12.5%`)** | **`6.56`** vs `4.03` | **`12.0%`** / **`0.0%`** / **`42.7%`** *(no: `31.4%`)* | `6` / `6` / `2` | **`12.0%`** / **`0.0%`** / **`43.3%`** *(no: `32.0%`)* | `9` / `11` / `2` |
| **`has_dip_return_proxy`** (`K>=3`, `197q`) | **`35` (`17.8%`)** | **`7.17`** vs `3.75` | **`8.6%`** / **`0.0%`** / `50.6%` *(no: `33.3%`)* | `11` / `6` / `2` | **`17.1%`** / **`0.0%`** / `56.2%` *(no: `32.1%`)* | `11` / `9` / `0` |

> **Nhận định khoa học (kiểm soát confound `mean_k`):**
> - Trên `Tune 200q`, `94.5%` video có `>=2` người (`FrameObjects`), nhưng nhóm `has_multi_actor` / `actor_swap_risk_proxy` không tệ hơn `no` về `FC@1` (do trong `Tune` các câu `"another person..."` thường mô tả cảnh tương tác rõ ràng; tuy nhiên `PE@0.5` của `has_same_entity_edge` vẫn **thấp hơn `5.2–8.3 pp`** so với `no`).
> - Các nhóm thực sự sụp đổ mạnh nhất là **`has_repeat_edge` (`12.0%` FC@1, `0.0%` Strict, `PE@0.5=42.7%`)**, **`has_dip_return_proxy` (`8.6%–17.1%`, `0.0%` Strict)**, và **`has_shared_object` (`20.5%–22.7%` vs `30.8%–32.1%`)** — **tất cả đều bị confound mạnh bởi `mean_k` (`5.25–7.17` vs `3.75–4.09`)**. Vì vậy khi đánh giá `P1`, bắt buộc so sánh trên **cùng tập proposal cố định (fixed-candidate ablation `H-CORE-6`)** chứ không suy diễn nhân quả từ slice!

---

## 4. Phân Tích Chuyển Đổi Trạng Thái Vật Thể (`P2_Object_State_Transition`, `[PROXY]` Slices)

| Lát cắt `[PROXY]` (`Tune 200q`, `N=200`) | `N` (`%`) | Mean `K` | `R0` `FC@1` / `Strict` / `PE@0.5` | `V5+G` `FC@1` / `Strict` / `PE@0.5` |
|---|---:|---:|---:|---:|
| **`has_any_state_cue`** (12 họ động từ) | `163` (`81.5%`) | `4.47` vs `3.81` | `27.6%` / `7.4%` / `54.0%` *(no: `35.1%` / `64.5%`)* | **`27.0%`** / **`9.2%`** / **`55.9%`** *(no: **`40.5%`** / `27.0%` / `69.5%`)* |
| **`is_cross_event_state_proxy`** (`>=2` clauses) | **`107` (`53.5%`)** | **`4.79`** vs `3.83` | **`25.2%`** / **`5.6%`** / `53.4%` *(no: `33.3%` / `10.8%`)* | **`25.2%`** / **`6.5%`** / `55.8%` *(no: **`34.4%`** / `19.4%`)* |
| **`has_contrastive_state_pair`** (`sit↔stand` `7`, `open↔close` `1`, `on↔off` `1`) | `9` (`4.5%`) | `7.33` vs `4.20` | `11.1%` / `0.0%` / `53.0%` | `33.3%` / `0.0%` / `57.6%` |

- **Top họ động từ trạng thái khó nhất (`R0` / `V5+G` `FC@1` fail rate):** `pour_fill_drink` (`15q`, fail `86.7%`/`66.7%`), `cut_transform` (`18q`, `83.3%`/`77.8%`), `posture_move` (`46q`, `80.4%`/`80.4%`), `cook_heat` (`10q`, `60.0%`/`80.0%`), `wear_remove` (`26q`, `76.9%`/`73.1%`), `attach_build` (`17q`, `76.5%`/`76.5%`), `pick_put` (`50q`, `74.0%`/`76.0%`), `toggle_power` (`37q`, `73.0%`/`75.7%`), `transfer_give` (`67q`, `68.7%`/`73.1%`).

### Tín hiệu trực giao `Pre → Post` Visual State-Change Delta (`1 - cos(v_pre, v_post)`, `[PROXY]`)

| Loại sự kiện (`capture_128f`, `VH@1`) | `R0` Hit (`n`, mean `Δ`) | `R0` Miss (`n`, mean `Δ`) | Chênh lệch `Hit − Miss` | `V5+G` Hit (`n`, mean `Δ`) | `V5+G` Miss (`n`, mean `Δ`) | Chênh lệch `Hit − Miss` |
|---|---:|---:|---:|---:|---:|---:|
| **Sự kiện có state-change cue** | `124`, **`0.1818`** | `109`, **`0.1314`** | **`+0.0504` (`+38.4%`)** | `128`, **`0.1822`** | `106`, **`0.1297`** | **`+0.0525` (`+40.5%`)** |
| **Sự kiện không có state-change cue** | `143`, `0.1632` | `145`, `0.1508` | `+0.0124` (`+8.2%`) | `158`, `0.1742` | `131`, `0.1370` | `+0.0372` (`+27.2%`) |

> **Ý nghĩa thiết kế cho `H-CORE-5` & `H-CORE-6`:** Trên cả `R0` lẫn `V5+G`, các sự kiện chuyển đổi trạng thái được định vị đúng (`tIoU >= 0.5`) có biên độ biến đổi thị giác **`Pre → Post` lớn hơn `38–40%`** so với các sự kiện trượt, và mạnh rõ rệt hơn nhóm `non-state` ở `R0` (`+0.0504` vs `+0.0124`). Điều này cung cấp bằng chứng định lượng hỗ trợ **`IntraEventPrePostDelta`** (`ALGO-4`) như một tín hiệu trực giao không đếm trùng unary.

---

## 5. Khuyến Nghị Thực Thi Cho `H-CORE-5`, `H-CORE-6` & `H-CORE-7`

1. **Ưu tiên cao nhất cho `P3_Video_Evidence_Graph`:** Đã có sẵn **`100%` VFR PTS (`Keyframes`)**, **`100%` YOLO `FrameObjects`**, **`96.5%` shot/cut boundaries**, **`85.0%` OCR** trên `Tune 200q` — **KHÔNG** cần trích xuất lại feature mới cho Wave 3! Tuyệt đối giữ **`ASR = UNKNOWN` (`0%` gold coverage)** và **`30/200` thiếu OCR = `UNKNOWN` (`potential=0`)**.
2. **Kiểm chứng nhân quả đúng chuẩn (`Step 2`):** Vì `shared_object` (`mean_k=5.25`), `repeat` (`6.56`), `dip_return` (`7.17`) và `cross_event_state` (`4.79`) đều bị confound bởi độ dài chuỗi `K`, mọi tuyên bố hiệu quả của `P1/P2/P3` **bắt buộc** chạy qua fixed-candidate / fixed-proposal ablation (`eval_hcore6_fixed_proposal_ablation.py`) kèm `10,000×` `source_group_id` cluster bootstrap CI95.
3. **Train-only Counterfactuals (`Step 3`):** `FrameObjects` cho thấy `94.5%` video có `>=2` người và `81.5%` truy vấn có động từ trạng thái — đủ cơ sở thực nghiệm để kiểm chứng `actor_swap`, `object_swap`, `state_swap`, `order_swap` strictly trên `train_clean / train_clean_ext` (`H-CORE-5`).
4. **Giới hạn cần giữ minh bạch trong báo cáo cuối:** Nếu muốn đánh giá định lượng thực sự cho **tracking ID / state transition** không proxy, cần một benchmark chuyên biệt có nhãn (VD: `VideoComp` / `VELOCITI` / `VidOSC` ở bước sau) thay vì suy diễn quá mức từ `Tune 200q`.
