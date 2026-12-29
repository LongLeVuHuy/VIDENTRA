# Kết quả Hiệu chuẩn Độ tin cậy Bằng chứng & Từ chối Truy vấn Không đáp án (Phase 8)

- **Phân tách 2 tầng:** Tầng 1 xác minh exact literal (`6/6` = 100.0% phát hiện `unknown` tiền định); Tầng 2 đánh giá 5-fold CV OOF trên `80` truy vấn trả lời được vs `14` truy vấn không đáp án trực quan (khắc phục lỗi thiếu chuẩn hóa feature khiến AUROC cũ sụt `0.8411 -> 0.7146` và từ chối nhầm `48.3%`).

| Phương pháp | AUROC | AUPRC | Brier ↓ | ECE ↓ | NLL ↓ | Từ chối nhầm @90% NaRec ↓ | Từ chối nhầm @0.50 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Điểm cosine thô ban đầu (Baseline) | 0.9826 | 0.9975 | 0.0840 | 0.2099 | 0.4200 | 2.50% | 5.00% |
| Điểm năng lượng LogSumExp (OOD) | 0.9973 | 0.9995 | 0.0886 | 0.2321 | 0.3138 | 0.00% | 8.75% |
| Temperature Scaling (Chuẩn hóa Z) | 0.9812 | 0.9971 | 0.0340 | 0.0482 | 0.1340 | 2.50% | 2.50% |
| Platt chuẩn hóa Z + Bất định OOF (Đề xuất) | 0.9991 | 0.9998 | 0.0105 | 0.0398 | 0.0553 | 0.00% | 0.00% |
| Hồi quy Isotonic PAV + Bất định OOF | 0.9991 | 0.9998 | 0.0114 | 0.0174 | 0.0300 | 0.00% | 1.25% |
