# Báo cáo Thực nghiệm Kiểm soát (Phase 9 Ablations — Tune 200q)

- Seed: `20261213` | Bootstrap resamples: `10,000` (theo `source_group_id`)
- Nguồn truy vấn: Tập `Tune` 200 queries, gallery 220 videos.

| Phương pháp | Video Hit@1 | Full-Chain Hit@1 | Strict Hit@1 | PE tIoU>=0.5 | K>=6 Hit@1 | ΔFC@1 vs Baseline (CI95) | P50 (ms) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Chuỗi VPG 3-Backbone Chuẩn (Baseline Đông Cứng) | 90.50% | 29.00% | 8.00% | 55.81% | 0.00% | Baseline | 699.4 | 527.4 |
| Hiệu chỉnh độ dài đơn thuần trên 3-Backbone VPG | 90.50% | 24.50% | 9.00% | 52.70% | 0.00% | -4.50pp [-8.00, -1.50] | 719.0 | 527.4 |
| Tái định vị tâm sự kiện (Center Re-localization) | 91.00% | 22.50% | 8.00% | 53.85% | 0.00% | -6.50pp [-10.00, -3.50] | 723.6 | 528.5 |
| Tinh chỉnh biên bất đối xứng (Asymmetric Boundary Refinement) | 92.00% | 26.50% | 9.00% | 55.35% | 0.00% | -2.50pp [-5.00, +0.00] | 718.2 | 528.5 |
| Chọn lọc sự kiện theo độ bất định đã hiệu chuẩn | 90.50% | 15.50% | 3.00% | 50.75% | 0.00% | -13.50pp [-19.50, -8.00] | 795.8 | 528.5 |
| Tái định vị chọn lọc với bộ chấm điểm tIoU (LightGBM) | 91.50% | 28.50% | 8.00% | 56.73% | 3.03% | -0.50pp [-3.00, +2.00] | 799.8 | 528.5 |
| Giải mã chuỗi đa ứng viên DP (Multi-Candidate Chain DP) | 91.00% | 29.00% | 8.00% | 56.39% | 0.00% | +0.00pp [+0.00, +0.00] | 807.2 | 528.5 |
| VPG 3-Backbone huấn luyện bù tâm và sự kiện ngắn (train_clean) | 91.00% | 28.00% | 7.50% | 57.08% | 0.00% | -1.00pp [-3.50, +1.50] | 701.5 | 528.5 |
| Tổ hợp tốt nhất (Giải mã chuỗi đa ứng viên DP (Multi-Candidate Chain DP)) | 91.00% | 29.00% | 8.00% | 56.39% | 0.00% | +0.00pp [+0.00, +0.00] | 817.0 | 528.5 |
| Kiểm chứng mã hóa trực tuyến (Forced Online SigLIP2 + Tổ hợp tối ưu) | 89.50% | 28.00% | 7.50% | 50.86% | 3.03% | -1.00pp [-5.00, +3.00] | 1637.5 | 510.8 |
