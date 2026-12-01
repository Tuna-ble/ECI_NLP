Tệp được tạo bằng `python -m analysis.make_main_tables`. Không chỉnh sửa thủ công.

Manifest 1.0 · Bộ dữ liệu ESC v1.5.

## Tập con `llm_subset` (fold 1)

| Mô hình | Intra P/R/F1 | Inter P/R/F1 | Intra+Inter P/R/F1 | n_pairs (all) | n_gold (all) |
| --- | --- | --- | --- | --- | --- |
| DiffusECI-base | 45.23 / 33.68 / 38.61 | 35.52 / 8.50 / 13.71 | 41.42 / 16.86 / 23.96 | 12685 | 1145 |
| iLIF | 39.57 / 23.95 / 29.84 | 15.26 / 15.56 / 15.40 | 20.79 / 18.34 / 19.49 | 12685 | 1145 |
| RoBERTa-base | 41.27 / 27.37 / 32.91 | 37.08 / 8.63 / 14.00 | 39.53 / 14.85 / 21.59 | 12685 | 1145 |
| Dr.ECI | chưa có | chưa có | chưa có | chưa có | chưa có |
| Vanilla LLM | chưa có | chưa có | chưa có | chưa có | chưa có |
| CoT LLM | chưa có | chưa có | chưa có | chưa có | chưa có |
