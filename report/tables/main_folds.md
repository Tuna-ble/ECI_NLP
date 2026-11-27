Tệp được tạo bằng `python -m analysis.make_main_tables`. Không chỉnh sửa thủ công.

Manifest 1.0 · Bộ dữ liệu ESC v1.5.

## Bảng 1. Số chính — micro qua các fold (eval.py)

| Mô hình | Fold đã có | Intra P/R/F1 | Inter P/R/F1 | Intra+Inter P/R/F1 |
| --- | --- | --- | --- | --- |
| DiffusECI-base | 1, 2, 5 (thiếu 3, 4) | 46.52 / 45.04 / 45.77 | 24.91 / 22.73 / 23.77 | 32.65 / 30.42 / 31.50 |
| iLIF | 1, 2, 3, 4, 5 | 53.62 / 44.20 / 48.45 | 24.87 / 35.40 / 29.22 | 31.27 / 38.31 / 34.43 |
| RoBERTa-base | 1, 2, 3, 4, 5 | 52.23 / 46.91 / 49.43 | 40.12 / 30.95 / 34.94 | 44.54 / 36.23 / 39.96 |

DiffusECI-base chỉ có số micro trên các fold 1, 2, 5.

## Bảng 2. F1 Intra+Inter theo fold

| Mô hình | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Trung bình ± ĐLC |
| --- | --- | --- | --- | --- | --- | --- |
| DiffusECI-base | 23.96 | 36.56 | chưa có | chưa có | 32.45 | 30.99 ± 6.43 |
| iLIF | 19.49 | 29.66 | 45.67 | 53.98 | 26.92 | 35.14 ± 14.22 |
| RoBERTa-base | 21.59 | 31.17 | 48.55 | 57.10 | 34.87 | 38.66 ± 14.14 |

## Bảng 3. F1 Intra theo fold

| Mô hình | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Trung bình ± ĐLC |
| --- | --- | --- | --- | --- | --- | --- |
| DiffusECI-base | 38.61 | 46.88 | chưa có | chưa có | 50.00 | 45.16 ± 5.89 |
| iLIF | 29.84 | 36.92 | 53.37 | 64.62 | 53.41 | 47.63 ± 14.02 |
| RoBERTa-base | 32.91 | 43.77 | 53.51 | 64.31 | 51.25 | 49.15 ± 11.68 |

## Bảng 4. F1 Inter theo fold

| Mô hình | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Trung bình ± ĐLC |
| --- | --- | --- | --- | --- | --- | --- |
| DiffusECI-base | 13.71 | 30.47 | chưa có | chưa có | 24.66 | 22.95 ± 8.51 |
| iLIF | 15.40 | 26.89 | 42.36 | 49.49 | 19.18 | 30.66 ± 14.75 |
| RoBERTa-base | 14.00 | 23.61 | 46.00 | 54.04 | 26.48 | 32.83 ± 16.61 |

Số chính là micro (cộng TP/FP/FN qua các fold đã có). Trung bình ± độ lệch chuẩn mẫu (n−1) chỉ để thấy biến thiên giữa các fold.
