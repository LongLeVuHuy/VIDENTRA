# Cấu Hình Hệ Thống (`configs/`)

Thư mục `configs/` chứa các cấu hình mặc định cho quá trình ingestion và ánh xạ đường dẫn dữ liệu cục bộ.

| Tệp | Track trong Git | Mục đích |
| :--- | :--- | :--- |
| [`ingestion/default_ingestion_sampling.json`](ingestion/default_ingestion_sampling.json) | Có | Cấu hình chuẩn cho PyAV decode, timeline ledger và chiến lược lấy mẫu `hybrid_adaptive` (`recipe_id: "m1_default"`) |
| [`local/asset_roots.example.json`](local/asset_roots.example.json) | Có | Tệp mẫu khai báo đường dẫn thư mục chứa video/dataset cục bộ trên máy mới |
| `local/asset_roots.json` | Không (`.gitignore`) | Đường dẫn media thực tế trên máy đang chạy (tự động đồng bộ bởi `videntra dataset`) |
