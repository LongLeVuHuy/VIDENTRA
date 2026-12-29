# Kết quả Nghiên cứu & Tối ưu Định vị Thời gian Thích nghi (Phase 6)

- **Seed:** `20261213` · **Bootstrap:** `10,000` lần theo `source_group_id` · **Workload:** `Tune 200q` (`869` sự kiện, `220` video)
- **VPG v5 Checkpoint:** `work\experiments\phase6_vpg_v5_20261214\vpg_v5_strict_focal` (huấn luyện hoàn toàn trên `train_clean + train_clean_ext`, 0 overlap với Tune/Valid-Confirm/Test).

## Kết quả End-to-End trên Tune 200q

| Phương pháp | Video Hit@1 | Full-Chain Hit@1 | Strict Hit@1 | PE tIoU>=0.5 | E2E mIoU | K=3 | K>=4 | K>=6 | ΔFC@1 vs Chuẩn (CI95) | Cứu / Phá | P50 (ms) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| VPG 3-Backbone Chuẩn (Baseline Đông Cứng) | 91.00% | 29.00% | 8.00% | 55.70% | 51.77% | 48.8% | 14.2% | 0.0% | Baseline | — | 347.3 | 527.4 |
| VPG v5 (Strict Disjoint Order + Boundary Focal + K>=4 Boost) | 91.50% | 27.50% | 11.00% | 57.42% | 52.03% | 44.2% | 15.0% | 0.0% | -1.50pp [-4.00, +1.00] | +2 / -5 | 349.8 | 527.9 |
| VPG v5 + Tái định vị Đa giả thuyết Sinkhorn OT | 91.50% | 29.50% | 12.50% | 58.11% | 52.79% | 47.7% | 15.9% | 6.1% | +0.50pp [-3.50, +4.50] | +9 / -8 | 477.8 | 527.4 |
| VPG v5 Mã hóa Trực tuyến (Online SigLIP2 CPU) | 90.50% | 26.00% | 12.00% | 50.75% | 48.01% | 44.2% | 12.4% | 0.0% | -3.00pp [-7.50, +1.50] | +8 / -14 | 1205.0 | 510.7 |
