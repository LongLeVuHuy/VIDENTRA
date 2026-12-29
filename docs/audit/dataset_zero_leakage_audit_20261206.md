# Báo Cáo Kiểm Toán Dataset & Zero-Leakage (Phase 4 — QA Gate Bắt Buộc)

- **Ngày kiểm toán:** `2026-12-06`
- **Receipt JSON gốc:** [`benchmark/zero_leakage_audit_20261206.json`](../../benchmark/zero_leakage_audit_20261206.json)
- **Phạm vi kiểm tra:** Toàn bộ 6 manifests (`train_clean`, `train_clean_ext`, `tune`, `valid_confirm`, `test`, `fresh_test`), `query_bank_train_clean.npz`, `offline_narrations_tune.npz`, `corpus_metadata.db`, `data/cache/query_plans/*.jsonl`, `fast_rerankers` / `vpg_sota_v4` training receipts và `DatasetRegistryManager`.

---

## 1. Quy Mô & Phân Chia Các Phân Vùng Dữ Liệu

| Phân vùng | ActivityNet (records / groups) | YouCook2 (records / groups) | Unique `video_id` | Unique `source_group_id` | Vai trò bắt buộc |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`train_clean`** | `2,400 / 2,400` | `0 / 0` | `2,400` | `2,400` | Huấn luyện VPG (`2.4K`), LightGBM LambdaRank (`3-BB` & `1-BB`), CrossSpaceProjector & Query Bank |
| **`train_clean_ext`** | `6,807 / 6,807` | `0 / 0` | `6,807` | `6,807` | Mở rộng huấn luyện `CrossModalVPGTransformer` (`9.2K` tổng với `train_clean`) |
| **`tune`** | `1,452 / 400` | `564 / 200` | `600` | `600` | Development / Tuning siêu tham số & Failure Analysis (`220` video index cục bộ thuộc tập này) |
| **`valid_confirm`** | `1,456 / 400` | `574 / 200` | `600` | `600` | Kiểm chứng độc lập & khóa Champion trước khi test |
| **`test`** *(Prior Exposed)* | `749 / 200` | `278 / 100` | `300` | `300` | Đã chạy read-only 2 lần (`25/11` & `05/12`) — **không còn được coi là tập niêm phong chưa tiếp xúc tuyệt đối** |
| **`fresh_test`** *(Sealed)* | `200 / 200` | `0 / 0` | `200` | `200` | **Niêm phong nguyên vẹn (`0` lần chấm trong repo)** — dành cho Final Sealed Validation (Phase 13) |

---

## 2. Kết Quả Kiểm Tra Chồng Lấn 15 Cặp Phân Vùng (Pairwise Overlap Audit)

Kiểm tra chéo toàn bộ **15 cặp** giữa 6 manifests theo 4 khóa độc lập:
1. `video_id`
2. `source_group_id`
3. Canonical YouTube ID (chuẩn hóa tiền tố `v_`, `anet_cap_train_`, `anet_cap_val_`, `yc2_` và hậu tố `_seg*`)
4. Văn bản truy vấn chuẩn hóa (`query_text`)

- **Kết quả:** **`0` trùng lặp** trên cả `15/15` cặp phân vùng ở tất cả 4 tiêu chí (`video_id_overlap = 0`, `source_group_id_overlap = 0`, `canonical_yt_id_overlap = 0`, `query_text_overlap = 0`).
- **Kiểm tra SHA-256 media trong `corpus_metadata.db` (`220` video cục bộ):**
  - `200` ActivityNet + `20` YouCook2 (`220/220` thuộc `tune`; **`0`** video thuộc `train_clean`, `train_clean_ext`, `valid_confirm`, `test`, `fresh_test`).
  - `0` tệp media thiếu trên đĩa, `0` tệp keyframe thiếu trên đĩa, `0` trùng lặp SHA-256 nội bộ.
- **Kiểm tra `offline_narrations_tune.npz`:** `220/220` video thuộc `tune`, `0` giao với `valid_confirm` / `test` / `fresh_test` (do đó tại benchmark toàn bộ GT ngày `05/12`, `offline_narrations` đã được tắt công bằng).
- **Kiểm tra `data/cache/query_plans/*.jsonl`:** `qwen25_1_5b_tune_aligned_v2.jsonl` (`503` dòng) và `qwen25_1_5b_tune_chunking.jsonl` (`207` dòng) chứa **`0` trường đáp án (`video_id` / `gt_start` / `gt_end` / `gold_`)** trên mẫu kiểm tra.

---

## 3. Phân Biệt Rõ 6 Dạng Contamination / Isolation & Trạng Thái `Test`

1. **Gallery videos hợp lệ lúc inference:** `220` video cục bộ (`Tune`), `1,066` / `1,078` / `530` / `2,674` feature store đều là các gallery chỉ chứa embedding khung hình không gắn nhãn GT tại runtime.
2. **Annotations dùng khi huấn luyện:** `CrossModalVPGTransformer` (`vpg_sota_v4/rl`) và `LightGBM LambdaRank` (`lgbm_lambdarank*.txt`) chỉ dùng `train_clean` (`2,400`) & `train_clean_ext` (`6,807`).
3. **Evaluation queries dùng cho hyperparameter tuning:** Chỉ `Tune` (`200q` / `400q`) được dùng để chọn `margin_gate`, `C2F`, `alpha`, `rerank_weight`.
4. **Pretrained model contamination (không thể kiểm chứng tuyệt đối):** Các backbone nền tảng web-scale (`SigLIP2`, `PE-Core`, `Qwen2.5-1.5B`, `Qwen2.5-VL-3B`) không công khai danh sách YouTube ID pretraining từng video — được ghi nhận trung thực là giới hạn cố hữu của foundation models.
5. **Query cache:** Chỉ lưu các mệnh đề câu phân rã từ văn bản truy vấn, không lưu GT video ID hay timestamp.
6. **Oracle isolation:** `multievent_evaluator.py` không bao giờ được import bởi `src/videntra/{retrieval,ranking,query,localization,sampling}/`.
7. **Quyết định xử lý phơi nhiễm `test_manifest.json` (`Blocker B-03`):** Do `test_manifest.json` đã được chạy đọc 2 lần (`25/11/2026` và `05/12/2026`), kể từ Phase 4 trở đi **`test_manifest.json` được phân loại lại là Prior-Evaluated Benchmark**, không dùng như Final Unexposed Holdout; **`fresh_test_manifest.json` (`200` video `val_1` chưa từng chạm)** và tập chuẩn ActivityNet `val_1`/`val_2` tách biệt sẽ làm chuẩn đánh giá cuối ở Phase 13.

---

## 4. Khắc Phục `Blocker B-01` (`videntra dataset verify`)

- **Nguyên nhân trước sửa:** `data/datasets.json` chưa được tạo, khiến `videntra dataset verify` thoát mã `2` (`No datasets registered`).
- **Xử lý an toàn (non-destructive):** Dùng `DatasetRegistryManager().add_dataset(...)` đăng ký `activitynet` và `youcook2`, tạo `data/datasets.json` và `data/datasets/<id>/dataset.json`, đồng bộ `configs/local/asset_roots.json` (giữ `denied_roots = ["work/evaluation-only", "validation", "test_queries"]`).
- **Kết quả xác minh:** `.\.venv\Scripts\python.exe -B -m videntra dataset verify` thoát mã **`0`** với `"ok": true` (`200` ActivityNet + `20` YouCook2 video và toàn bộ keyframe đều khớp `100%` trên đĩa, `0` lỗi).
