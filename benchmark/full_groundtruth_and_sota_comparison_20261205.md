# Đánh Giá Toàn Bộ Ground Truth & Đối Chứng Với Các Hệ Thống Cùng Dataset (ActivityNet Captions)

- **Phần cứng đo thực tế:** `NVIDIA GeForce RTX 3060 Laptop GPU`
- **Cấu hình Champion mặc định:** `SigLIP2 + Multi-Backbone (3-BB) + LightGBM LambdaRank + Grounder v4 RL` (`span2d=off`, `VLM tắt`)
- **Kiểm chứng toàn vẹn tệp chia dữ liệu (`SHA-256` trước và sau khi chạy khớp 100%):** Không chỉnh sửa bất kỳ tệp nào trong `train_clean`, `tune`, `valid_confirm`, `test`, `fresh_test`.

## 1. Kết Quả VIDENTRA Trên Toàn Bộ Các Phân Vùng Ground Truth (1,199 Queries / 4,877 Events)

| Phương pháp / Phân vùng đánh giá | Queries | Events | Gallery Videos | Stage-1 R@1 | Champion R@1 (95% CI) | R@5 | R@10 | MedR | E2E mIoU | Given-Video mIoU | GV R1@0.3 | GV R1@0.5 | GV R1@0.7 | Full-Chain@1 (0.5) | Latency Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| VIDENTRA Champion — Tune (400q / GT gallery) | 400 | 1644 | 400 | 81.00% | **89.50%** `[86.50%, 92.25%]` | 99.50% | 100.00% | 1.0 | 53.10% | **58.43%** | 80.05% | **64.78%** | **42.94%** | 32.50% | 164.0 ms |
| VIDENTRA Champion — Tune (400q / full store) | 400 | 1644 | 1066 | 73.25% | **87.00%** `[83.50%, 90.25%]` | 98.75% | 99.25% | 1.0 | 51.38% | **58.43%** | 80.05% | **64.78%** | **42.94%** | 33.00% | 222.74 ms |
| VIDENTRA Champion — Valid-Confirm Độc Lập (400q / GT gallery) | 400 | 1702 | 400 | 86.75% | **91.75%** `[89.00%, 94.25%]` | 99.50% | 99.50% | 1.0 | 51.39% | **55.37%** | 75.91% | **60.16%** | **39.01%** | 31.25% | 168.75 ms |
| VIDENTRA Champion — Valid-Confirm Độc Lập (400q / full store) | 400 | 1702 | 1078 | 72.75% | **88.25%** `[85.25%, 91.25%]` | 98.75% | 99.50% | 1.0 | 49.38% | **55.37%** | 75.91% | **60.16%** | **39.01%** | 30.50% | 222.43 ms |
| VIDENTRA Champion — Test Niêm Phong (399q / GT gallery) | 399 | 1531 | 200 | 88.47% | **92.23%** `[89.47%, 94.74%]` | 99.50% | 99.75% | 1.0 | 55.70% | **59.24%** | 80.99% | **65.45%** | **43.57%** | 35.59% | 154.12 ms |
| VIDENTRA Champion — Test Niêm Phong (399q / full store) | 399 | 1531 | 530 | 74.69% | **86.22%** `[82.71%, 89.72%]` | 99.25% | 99.50% | 1.0 | 52.44% | **59.24%** | 80.99% | **65.45%** | **43.57%** | 33.58% | 181.21 ms |
| VIDENTRA Champion — Toàn Bộ 3 Tập Gộp (1,199q / 1,000 GT videos) | 1199 | 4877 | 1000 | 75.81% | **84.65%** `[82.57%, 86.57%]` | 97.16% | 98.50% | 1.0 | 49.93% | **57.62%** | 78.90% | **63.38%** | **41.77%** | 29.77% | 220.1 ms |
| VIDENTRA Champion — Toàn Bộ 3 Tập Gộp (1,199q / 2,674 videos) | 1199 | 4877 | 2674 | 65.14% | **79.65%** `[77.40%, 81.82%]` | 96.16% | 97.83% | 1.0 | 47.10% | **57.62%** | 78.90% | **63.38%** | **41.77%** | 28.52% | 374.18 ms |

## 2. So Sánh Với Các Hệ Thống Video Paragraph Grounding Trên ActivityNet Captions

> Lưu ý phương pháp luận: Các bài báo chuẩn (`3D-TPN`, `DepNet`, `PRVG`, `SVPTR`, `HSCNet`, `DMR-JRG`) báo cáo **Given-Video** (đã cho sẵn đúng video) trên toàn bộ `val_2` (~4.885 video) dùng đặc trưng C3D/I3D hoặc ResNet/CLIP, còn `DMR-JRG` được nhóm tái hiện sạch trên cùng `train_clean+ext` (`9,207` video) và chấm trên `Valid-Confirm 400q`. VIDENTRA được huấn luyện trên `train_clean+ext` (`9,207` video) dùng bộ 3 backbone `SigLIP2 + PE-Core-bigG + PE-Core-L`.

| Phương pháp | Thiết lập / Tập chấm | Đặc trưng hình ảnh | R1@0.3 | R1@0.5 | R1@0.7 | mIoU | Nguồn |
|---|---|---|---:|---:|---:|---:|---|
| `3D-TPN` *(Baseline)* | Given-Video, `val_2` (FS) | C3D | 67.56% | 51.49% | 30.92% | — | HSCNet / arXiv |
| `DepNet` *(AAAI 2021)* | Given-Video, `val_2` (FS) | C3D | 72.81% | 55.91% | 33.46% | — | HSCNet / arXiv |
| `PRVG` *(CVPR 2022)* | Given-Video, `val_2` (FS) | C3D | 78.27% | 61.15% | 37.83% | 55.62% | arXiv:2204.03940 |
| `SVPTR` *(CVPR 2023)* | Given-Video, `val_2` (FS) | C3D | 78.07% | 61.70% | 38.36% | 55.91% | CVPR 2023 |
| `HSCNet` *(CVPR 2024 / arXiv)* | Given-Video, `val_2` (FS) | C3D + I3D / Multi-level | 81.89% | 66.57% | 44.03% | 59.71% | HSCNet paper |
| `DMR-JRG` *(tái hiện sạch 9.207 video)* | Given-Video, `Valid-Confirm 400q` | C3D + GloVe | — | 12.46% | — | — | `benchmark/dmr_jrg_vs_videntra_comparison_20261202.md` |
| **VIDENTRA Champion (`Valid-Confirm 400q`)** | Given-Video (400q / 1,702 events) | 3-BB (`SigLIP2+PE-bigG+PE-L`) | **75.91%** | **60.16%** | **39.01%** | **55.37%** | Đo trực tiếp |
| **VIDENTRA Champion (`Test 399q`)** | Given-Video (399q / 1,531 events) | 3-BB (`SigLIP2+PE-bigG+PE-L`) | **80.99%** | **65.45%** | **43.57%** | **59.24%** | Đo trực tiếp |
| **VIDENTRA Champion (`Full 1,199q` gộp)** | Given-Video (1,199q / 4,877 events) | 3-BB (`SigLIP2+PE-bigG+PE-L`) | **78.90%** | **63.38%** | **41.77%** | **57.62%** | Đo trực tiếp |

## 3. So Sánh Với Các Hệ Thống Paragraph-to-Video Retrieval Trên ActivityNet Captions

> Lưu ý kích thước kho (Gallery Size): Các bài báo công bố thường đo trên `val_1` (~4.917 video). VIDENTRA đo trên cả kho sạch từng phân vùng (`200`–`400` GT videos / `530`–`1,078` full store) và kho gộp toàn bộ 3 tập (`1,000` GT videos và `2,674` video mở rộng).

| Phương pháp | Backbone / Quy mô | Tập / Gallery | R@1 | R@5 | R@10 | MedR |
|---|---|---|---:|---:|---:|---:|
| `CLIP4Clip` *(mean / seqTransf, Fine-tuned)* | CLIP ViT-B/32 | `val_1` (~4,917 videos) | 40.5% – 43.1% | 70.5% – 73.4% | 81.2% | 2.0 |
| `UMT-B` *(Zero-shot 5M)* | ViT-B/16 | `val_1` (~4,917 videos) | 28.3% | — | — | — |
| `UMT-L` *(Zero-shot 25M)* | ViT-L/16 | `val_1` (~4,917 videos) | 41.9% – 42.8% | — | — | — |
| `UMT-L` *(Fine-tuned)* | ViT-L/16 | `val_1` (~4,917 videos) | 66.8% | — | — | — |
| `InternVideo2-1B` *(Zero-shot)* | 1.0B Video Encoder | `val_1` (~4,917 videos) | 60.4% | 83.9% | 90.8% | — |
| `InternVideo2-6B` *(Zero-shot)* | 6.0B Video Encoder | `val_1` (~4,917 videos) | 63.2% | 85.6% | 92.5% | — |
| `DMR-JRG` *(tái hiện sạch 9.207 video)* | C3D + GloVe | `Valid-Confirm` (400 videos) | 0.50% | 2.00% | — | — |
| **VIDENTRA Champion (`Valid-Confirm 400q`)** | SigLIP2+PE-bigG+PE-L + LGBM LambdaRank | 400 videos | **91.75%** | **99.50%** | **99.50%** | **1.0** |
| **VIDENTRA Champion (`Test 399q`)** | SigLIP2+PE-bigG+PE-L + LGBM LambdaRank | 200 videos | **92.23%** | **99.50%** | **99.75%** | **1.0** |
| **VIDENTRA Champion (`Full 1,199q` / 1,000 GT videos)** | SigLIP2+PE-bigG+PE-L + LGBM LambdaRank | 1000 videos | **84.65%** | **97.16%** | **98.50%** | **1.0** |
| **VIDENTRA Champion (`Full 1,199q` / 2,674 videos)** | SigLIP2+PE-bigG+PE-L + LGBM LambdaRank | 2674 videos | **79.65%** | **96.16%** | **97.83%** | **1.0** |
