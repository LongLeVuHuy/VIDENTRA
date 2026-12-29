# Kiểm tra độc lập sau 8 commit Antigravity · 14/12/2026

**Quyết định đề xuất** Giữ `vpg_sota_v4/rl` làm mặc định. V5 có tín hiệu tốt về thứ tự và biên sự kiện trên Tune. Ưu tiên sửa phép đo và triển khai benchmark bên ngoài trước khi chọn Champion. [Prompt cho /swarm](../plans/swarm_external_benchmarks.md).

## Phạm vi và kết quả

Rà soát diff `7f2f0e5..48317ec` (52 file) và đọc AGENTS.md mới ở working tree. Trên snapshot `git archive 48317ec` với Python của dự án, PYTHONPATH trỏ vào snapshot, chạy 11 file liên quan bằng `python -m pytest -q --runxfail --tb=short` được **442 passed**. Bao gồm test_system_audit, test_evaluator_numeric_safety, test_multievent_evaluator, test_ablation_guardrails, test_selective_relocalization, test_evidence_verification_p0, test_evidence_reliability, test_deferred_768_mode, test_translator_structure, test_vpg_transformer và test_open_vocab_metamorphic. Bộ test đầy đủ ở working tree qua `python -m pytest -q` cho kết quả 1.218 passed, 4 warnings trong 94,79 giây (cảnh báo PyTorch về quantization và nested tensor).

Đã kiểm tra 4 bộ `preds.json` Phase 6 bằng evaluator của repo. Hash dự đoán, vector Full-Chain và Strict khớp cả 4 với [JSON đã commit](../../benchmark/adaptive_grounding_results.json). Đã chạy mới từng cấu hình dưới đây trên cùng Tune 200 câu, 869 sự kiện, 200 nhóm nguồn, gallery 220 video, seed 20261213. Dùng `_load_tune200_workload` và `_run_e2e_grounder` từ [runner](../../scripts/eval_vpg_v5_e2e.py) với cấu hình đọc từ fingerprint lịch sử, output mới. RTX 3060 Laptop 6 GB cho VPG, text trên CPU, 4 torch threads, rules only, VLM tắt, 5 warmups. Không train lại, không đọc nhãn Valid-Confirm, Test, fresh_test hay chạy benchmark ngoài. Số đo bên dưới là nội bộ, thời gian có thể chịu tải nền.

| Phương pháp | Video R@1 | Full-Chain | Strict | PE@0,5 | mIoU E2E | K≥6 FC | P50 / P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4 mặc định, auto | 91% | 58/200 | 16/200 | 55,70% | 51,77% | 0/33 | 343 / 386 |
| v5 + tái định vị, auto | 91% | 59/200 | 25/200 | 57,77% | 52,47% | 2/33 | 476 / 596 |
| v5 + tái định vị, ép online | 89,5% | 49/200 | 19/200 | 50,06% | 47,60% | 1/33 | 1.368 / 2.437 |
| v5 + tái định vị, auto, ép truyền cờ OT | 90,5% | 59/200 | 25/200 | 57,77% | 52,40% | 2/33 | 485 / 594 |

- Bootstrap ghép cặp 10.000 lượt, seed 20261213 trên 200 nhóm nguồn riêng biệt. So với v4 cùng lượt auto, v5 + tái định vị cứu 9, mất 8 câu Full-Chain, **+0,5 điểm phần trăm, CI95 [−3,5, +4,5]**. Strict cứu 10, mất 1, **+4,5 điểm, CI95 [+1,5, +8,0]**. Đây là tín hiệu thăm dò sau nhiều thử nghiệm Tune. Trong JSON đã commit, `ci95_excludes_zero` của FC bằng false. Các ngưỡng không suy giảm và kiểm định vượt baseline là hai điều kiện riêng.
- So với receipt cũ v5 + tái định vị, lần chạy mới đổi 49 danh sách/thứ tự top-20 và 3 top-1. Video R@1 cũ 91,5%, PE 58,11%. Chưa xác định nguyên nhân drift. So sánh online với auto cũng thay đổi phạm vi backbone. [README dòng 65](../../README.md#L65) ghi tái định vị online nhưng [runner dòng 217](../../scripts/eval_vpg_v5_e2e.py#L217) truyền `reloc_cfg=None` cho kết quả 26%. Lượt online trong bảng này có bật tái định vị. So với auto cùng v5 + tái định vị, online cứu 6 mất 16 câu FC, chênh −5 điểm phần trăm, CI95 [−9,5, −0,5].
- Lưu cục bộ tại `work/experiments/codex_review_48317ec/` gồm `R0_e2e`, `V5_plus_G_e2e`, `V5_plus_G_e2e_online` và `V5_forward_ot_in_memory`. Giữ nguyên các receipt gốc. [Tóm tắt và hash đối chiếu](antigravity_swarm_review_20261214.json).

## Phát hiện theo ưu tiên

### 1. Cần làm lại ablation dùng Protocol A

[Script capture](../../scripts/run_adaptive_grounding_experiments.py#L480) đặt `selective_reloc_config=None`. [Pipeline ở 48f](../../src/videntra/retrieval/unified_pipeline.py#L2596) và [128f](../../src/videntra/retrieval/unified_pipeline.py#L2646) chỉ ghi event signals khi có config. Đếm trực tiếp trong `phase6_adaptive_grounding_20261214/tune200_vpg4_capture.pt` cho 200 câu × 5 video, cả 1.000 có base spans và dense curve, **0/1.000** có giá trị cho từng trường `seed_spans`, `p_start_global`, `p_end_global`, `inside_probs`. [Phase 2](../../scripts/run_corrected_relocalization_ablation.py#L657) có cùng cách gọi. Vì vậy chưa thể quy mức tăng oracle 33,33% → 51,20% cho đầy đủ bộ sinh đề xuất. Ngân sách và tập sự kiện được chọn cũng khác. Bật capture độc lập với refine, xác nhận grid và tín hiệu, so sánh cùng tập sự kiện rồi mới đổi từng biến.

### 2. Cờ OT bị mất trên đường E2E

[Runner bật cờ](../../scripts/eval_vpg_v5_e2e.py#L207), [pipeline không truyền](../../src/videntra/retrieval/unified_pipeline.py#L2059), [hàm nhận mặc định false](../../src/videntra/localization/selective_relocalization.py#L1131). Schema `debiased` vẫn dùng OT làm feature, nhưng [generator nhận ot_span=None](../../src/videntra/localization/selective_relocalization.py#L1215). Thử đối chứng bằng wrapper trong bộ nhớ đếm cờ, truyền `use_ot_candidates=True` rồi gọi đúng hàm cũ, giữ nguyên file nguồn. Trong 1.025 lần gọi (kể cả warmup), 0 lần pipeline chuyển cờ. Sau can thiệp, 2.218 lượt gọi generator có ot_span. Không có câu nào đổi đúng/sai FC hoặc Strict. Có 3 top-1 đổi giữa hai lượt. Cần kiểm soát drift và đo số ứng viên duy nhất sau lọc để tách tác động nhân quả của OT.

### 3. AUROC 0,9991 không đo được độ tin cậy API ngoài thực tế

[Phase 8](../../scripts/eval_phase8_evidence_reliability.py#L308) lấy 80 đoạn Tune đầu tiên làm positive và 14 câu ngoài miền được gắn nhãn không có đáp án sau khi tách 6 literal. Đối chứng độc lập dùng chính nhãn và tập này, không cần đọc video. Đếm từ bằng `len(query.split())` được AUROC 0,99866 (trung bình 56,89 so với 11,93 từ). Chỉ đếm `query.count(".")` đạt **1,0000** (4,575 so với 1,0 dấu chấm), theo tỷ lệ cặp positive lớn hơn negative cộng nửa số cặp hòa. Kết quả cho thấy thiên lệch dữ liệu, chưa xác định mô hình khai thác đặc điểm nào. Thêm hard negatives cùng cấu trúc, ngôn ngữ, số câu, độ dài và độ gần về mặt hình ảnh. Tách theo nguồn và họ câu, tách đúng/sai top-1 khỏi có/không có đáp án.

[API](../../src/videntra/api/search.py#L386) không truyền calibrator Phase 8. [Feature offline](../../scripts/eval_phase8_evidence_reliability.py#L348) có energy, trong khi [scorer serving](../../src/videntra/ranking/evidence_reliability.py#L182) dùng coverage. Cần xuất model, chuẩn hóa và kiểm tra cùng input cho cùng score trước khi gắn số liệu này cho API.

### 4. Trường hợp biên về bằng chứng, dịch và loss

- [Hàm xác minh](../../src/videntra/retrieval/lexical_evidence.py#L388) trả `verified_all=True` khi truyền trực tiếp một OCR “OPEN” có video_id khác ở 5 giây, hoặc thiếu timestamp trong cửa sổ 0–6 giây, hoặc ASR “OPEN” thiếu speaker khi yêu cầu Alice. Đây là probe cấp hàm, chưa khẳng định endpoint tạo ra ba input này. [Bộ tách](../../src/videntra/ranking/evidence_reliability.py#L53) bỏ literal một ký tự như biển “C”, và gộp cả “OPEN” trên biển lẫn “hello” trong lời nói vào một modality chung. Nên giữ điều kiện theo từng literal, thiếu chứng cứ trả unknown.
- [Đánh giá dịch](../../scripts/eval_multilingual_robustness.py#L80) đếm độ đúng quan hệ trên 9 dev và 14 independent có nhãn simultaneous. 100% không bao quát before/after. Bộ độc lập đạt 190/192 câu có K trong khoảng, 18 câu cho phép nhiều K. Chỉ 19 câu có expected_literal, không có nhóm asr_literal trong số đó. Top-5 Jaccard độc lập từ 0,2776 lên 0,2806, dev từ 0,2791 xuống 0,2665. Không suy ra chất lượng retrieval từ độ chính xác parser.
- [Strict loss](../../src/videntra/localization/vpg_transformer.py#L989) dùng hai bất đẳng thức tương đương, coi overlap tới 1% thời lượng là disjoint. Probe `pred=gt=[(0.1,0.505),(0.5,0.9)]`, relation before, loss vẫn 0,005. Đếm theo duration trong hai manifest train, 307 + 915 cặp kề nhau gắn before có overlap trên 1e−6 giây đến 1% độ dài video, trước khi lọc mẫu và chia nội bộ. Dùng cùng định nghĩa với [evaluator](../../src/videntra/evaluation/multievent_evaluator.py#L76) hoặc công bố tolerance riêng. Chú thích ID after/simultaneous đảo so với enum, cả hai đang cùng bị loại.

### 5. Resume và nguồn gốc số liệu

[Runner v5](../../scripts/eval_vpg_v5_e2e.py#L77) hash manifest và seed 42, còn seed 102/202, ranker và uncertainty model chưa được hash theo nội dung. [can_resume_run](../../src/videntra/evaluation/provenance.py#L820) trả True trên thư mục tạm có đúng fingerprint nhưng preds.json chứa chữ `incomplete` và eval.json là `{}`. Runner ghi fingerprint trước khi hoàn tất nên có nguy cơ gắn output cũ với fingerprint mới khi bị ngắt. [Ranker](../../scripts/run_adaptive_grounding_experiments.py#L112) còn tái sử dụng theo sự tồn tại của hai file. Chưa có bằng chứng các lượt vừa chấm bị hỏng. Cần hash đủ đầu vào, kiểm tra output và ghi dấu hoàn tất sau cùng.

## Phần nâng cấp có cơ sở

- Evaluator, 8 ca audit bị mất và vector Strict đã nằm trong Git. Regression cho raw margin, budget=0, hướng after, K≥4 và ngưỡng theo hit count đều qua trên snapshot. Stage 2 nay nhận feature uncertainty ngoài fold. Chưa tái huấn luyện để xác nhận từng số liệu train.
- TestClient với pipeline thật, factory rules_only, Opus-MT và text trên CPU, VPG trên GPU, ép online. OV121 (k=5) và OV126 (k=1,5,10) đều unknown/false, HTTP và SSE khớp signals. OV126 có điểm rank 1,1038 và literal OCR không tìm thấy. Truy vấn trắng trả HTTP 422. OV009/010 đã tách thành hai mệnh đề. OV067 giữ “TRƯỚC VÀ SAU”, bản dịch còn thừa dấu nháy. Calibrated confidence là null cho các câu đã thử. Lưu kết quả ở `http.json` cùng thư mục review.
- Phase 10 có đối chứng cùng code cho deferred. Receipt gốc ghi 179/200 danh sách top-20 hoặc thứ tự thay đổi, 3 top-1 đổi và giảm 253,05 ms P50. Tác động vượt ra ngoài tốc độ. Chưa chạy lại profiler 3 mode.

## Chuẩn so sánh tiếp theo

1. [DMR-JRG, bảng II và IV-A](https://arxiv.org/html/2411.17481v1) dùng ActivityNet Captions val_2, 4.885 cặp, nhập đoạn văn và chấm theo từng câu. Tại IoU 0,5, R@10 là 14,05% và R@100 là 48,04%. [Repo gốc](https://github.com/X7J92/DMR-JRG) cần được đối chiếu với paper trước khi viết adapter. [Đoạn mở rộng top K](../../src/videntra/retrieval/unified_pipeline.py#L3010) có thể trả thêm video với `event_spans=()`. Cần grounding thực ở các hạng theo giao thức. Không so các số trên với R@1 hay Full-Chain nội bộ.
2. [TVR evaluator](https://github.com/jayleicn/TVRetrieval/blob/master/standalone_eval/eval.py) xếp hạng moment trên kho video. Với TVR validation, [DeMUL](https://github.com/iLearn-Lab/TCSVT26-DeMUL) công bố VCMR R@1/5 tại IoU 0,7 đạt 11,92% / 25,27% với NMS 0,7. Đây là track độc lập. Phải so đúng split, supervision, modality và gallery. Chưa xác nhận sẵn đủ dữ liệu hoặc checkpoint cho hai track.
3. Tài liệu cục bộ `docs/audit/dataset_zero_leakage_audit_20261206.md` dòng 47 ghi test nội bộ từng được đánh giá. Giữ nguyên niêm phong trong phiên này. Kiểm tra bằng source ID/hash trước khi lập giao thức ngoài. Không xem 2/400 của bản tái hiện cũ là mốc chiến thắng.

## Ghi chú về AGENTS.md

Bản tại máy đã thêm process-first, bảng phân nhóm và quy tắc plugin, hiện còn thay đổi ngoài Git. Đếm được 79 SKILL.md global và 101 SKILL.md trong các plugin của ~/.gemini/config. Có 12 tên được hướng dẫn trùng giữa hai nguồn, gồm cả systematic-debugging và test-driven-development. Xác định rõ ưu tiên một bản cho mỗi tác vụ. using-superpowers có trong plugin superpowers. Sự tồn tại của file chưa chứng minh MCP đang kết nối. Nên kiểm tra khả dụng theo runtime, chỉ dùng plugin thực sự kết nối và giới hạn theo mỗi tác vụ. Prompt giao Neon quyền quyết định khoa học, Hydrogen thực thi. Không tự gọi /swarm hay gửi mã, dữ liệu ra ngoài trong đợt kiểm tra này.
