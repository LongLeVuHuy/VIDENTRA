# Đánh giá Độ bền vững Đa ngôn ngữ & Bảo toàn Cấu trúc Truy vấn (Phase 7)

- **Bộ kiểm thử:** `320` truy vấn (`128` dev + `192` independent hoàn toàn tách biệt), `16` nhóm ngữ nghĩa, Opus-MT VI->EN + ViT5 khôi phục dấu.

| Phân tập & Phương pháp | Chính xác ngôn ngữ | Đúng số sự kiện (K) | Nhất quán Metamorphic K | Bảo toàn quan hệ | Bảo toàn Literal | Bảo toàn Phủ định | Top-5 Jaccard |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev (128q) — Dịch toàn câu + Phân tách Anh | 100.00% | 84.38% (108/128) | 16.67% (1/6) | 77.78% | 100.00% | 100.00% | 0.2791 |
| Dev (128q) — Phân tách Việt + Bảo vệ Literal + Tái lắp ghép (Đề xuất) | 100.00% | 99.22% (127/128) | 100.00% (6/6) | 100.00% | 100.00% | 100.00% | 0.2665 |
| Độc lập (192q) — Dịch toàn câu + Phân tách Anh | 100.00% | 83.85% (161/192) | 50.00% (4/8) | 78.57% | 100.00% | 100.00% | 0.2776 |
| Độc lập (192q) — Phân tách Việt + Bảo vệ Literal + Tái lắp ghép (Đề xuất) | 100.00% | 98.96% (190/192) | 87.50% (7/8) | 100.00% | 100.00% | 100.00% | 0.2806 |
