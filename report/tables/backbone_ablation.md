# Phân rã chênh lệch F1 theo encoder và phương pháp

## Bảng A. Kết quả micro trên 233 tài liệu test của 5 fold (%)

| Hệ thống | Encoder | Phương pháp | Intra P/R/F1 | Inter P/R/F1 | Intra+Inter P/R/F1 | F1 TB ± ĐLC theo fold (Intra+Inter) |
| --- | --- | --- | --- | --- | --- | --- |
| `ilif` | bert-base-uncased | iLIF | 53,62 / 44,20 / 48,45 | 24,87 / 35,40 / 29,22 | 31,27 / 38,31 / 34,43 | 35,14 ± 14,22 |
| `ilif_roberta` | roberta-base | iLIF | 54,37 / 46,20 / 49,96 | 26,34 / 40,11 / 31,80 | 32,40 / 42,13 / 36,63 | 36,74 ± 15,40 |
| `roberta_base` | roberta-base | Phân loại cặp | 52,23 / 46,91 / 49,43 | 40,12 / 30,95 / 34,94 | 44,54 / 36,23 / 39,96 | 38,66 ± 14,14 |
| `diffusECI` | roberta-base | DiffusECI-base | 49,36 / 52,28 / 50,78 | 34,58 / 35,37 / 34,97 | 39,58 / 40,96 / 40,26 | 39,48 ± 12,70 |

## Bảng B. F1 Intra+Inter theo fold (%)

| Hệ thống | Tập đánh giá | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
| --- | --- | --- | --- | --- | --- | --- |
| `ilif` | Test | 19,49 | 29,66 | 45,67 | 53,98 | 26,92 |
| `ilif_roberta` | Test | 18,46 | 33,46 | 44,64 | 58,53 | 28,61 |
| `roberta_base` | Test | 21,59 | 31,17 | 48,55 | 57,10 | 34,87 |
| `diffusECI` | Test | 23,96 | 36,56 | 48,87 | 55,54 | 32,45 |
| `ilif` | Dev tại epoch được chọn | 33,62 | 33,19 | 35,92 | 32,68 | 35,99 |
| `ilif_roberta` | Dev tại epoch được chọn | 35,75 | 36,37 | 37,68 | 38,26 | 37,85 |

## Bảng C. Chênh lệch F1 micro trên 5 fold (điểm phần trăm) và khoảng tin cậy 95%

| Thành phần | Hiệu F1 | Intra | Inter | Intra+Inter | Số fold có ΔF1 > 0 (Intra+Inter) |
| --- | --- | --- | --- | --- | --- |
| Đổi encoder trong iLIF | `ilif_roberta` − `ilif` | 1,50 [-0,53; 3,48] | 2,58 [0,73; 4,57] | 2,20 [0,61; 3,82] | 3/5 |
| Đổi phương pháp trên roberta-base | `roberta_base` − `ilif_roberta` | -0,53 [-2,58; 1,53] | 3,14 [0,36; 5,76] | 3,33 [1,06; 5,40] | 3/5 |
| Đổi phương pháp trên roberta-base | `diffusECI` − `ilif_roberta` | 0,82 [-1,36; 3,01] | 3,17 [0,69; 5,55] | 3,63 [1,72; 5,58] | 4/5 |
| Bật diffusion | `diffusECI` − `roberta_base` | 1,35 [-0,10; 2,74] | 0,03 [-1,47; 1,49] | 0,30 [-0,93; 1,50] | 3/5 |
| Chênh lệch ban đầu | `roberta_base` − `ilif` | 0,97 [-1,16; 3,18] | 5,73 [2,89; 8,72] | 5,52 [3,25; 7,96] | 5/5 |
| Chênh lệch ban đầu | `diffusECI` − `ilif` | 2,32 [0,15; 4,76] | 5,76 [3,02; 8,54] | 5,83 [3,62; 8,15] | 5/5 |

Tỷ lệ chênh lệch F1 Intra+Inter ứng với bước đổi encoder `(ilif_roberta − ilif) / (roberta_base − ilif)` = **39,76%**.

## Bảng D. Kết quả micro trên `llm_subset` (test fold 1, 52 tài liệu, %)

| Hệ thống | Backbone | Intra P/R/F1 | Inter P/R/F1 | Intra+Inter P/R/F1 |
| --- | --- | --- | --- | --- |
| `ilif` | bert-base-uncased | 39,57 / 23,95 / 29,84 | 15,26 / 15,56 / 15,40 | 20,79 / 18,34 / 19,49 |
| `ilif_roberta` | roberta-base | 52,31 / 17,89 / 26,67 | 22,19 / 11,11 / 14,81 | 29,82 / 13,36 / 18,46 |
| `roberta_base` | roberta-base | 41,27 / 27,37 / 32,91 | 37,08 / 8,63 / 14,00 | 39,53 / 14,85 / 21,59 |
| `diffusECI` | roberta-base | 45,23 / 33,68 / 38,61 | 35,52 / 8,50 / 13,71 | 41,42 / 16,86 / 23,96 |
| `dreci` | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 29,31 / 56,84 / 38,68 | 18,22 / 52,03 / 26,98 | 21,01 / 53,62 / 30,19 |
| `vanilla_llm` | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 30,20 / 55,79 / 39,19 | 22,98 / 45,75 / 30,59 | 25,26 / 49,08 / 33,35 |
| `cot_llm` | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 28,47 / 63,16 / 39,25 | 16,79 / 58,95 / 26,14 | 19,58 / 60,35 / 29,57 |

Chênh lệch F1 micro so với `dreci` (điểm phần trăm) và khoảng tin cậy 95% trên cùng tập con.

| Thành phần | Hiệu F1 | Intra | Inter | Intra+Inter |
| --- | --- | --- | --- | --- |
| Vanilla | `vanilla_llm` − `dreci` | 0,51 [-4,10; 5,23] | 3,61 [0,38; 7,40] | 3,16 [0,19; 6,58] |
| CoT | `cot_llm` − `dreci` | 0,57 [-2,23; 3,49] | -0,85 [-2,73; 0,86] | -0,63 [-2,08; 0,89] |

## Cách đọc

- ĐLC là độ lệch chuẩn mẫu giữa 5 fold. Chênh lệch và tỷ lệ được tính từ F1 chưa làm tròn.
- Bootstrap ghép cặp lấy mẫu có hoàn lại theo tài liệu, dùng cùng mẫu cho hai hệ thống (2000 lần, seed 42). Khoảng tin cậy lấy theo phân vị 2,5% và 97,5%.
- Khoảng tin cậy phản ánh biến thiên do lấy mẫu test, không đo biến thiên giữa các seed huấn luyện. Mỗi cấu hình chỉ dùng một seed.
- `ilif_roberta` thay encoder và tokenizer, giữ nguyên `t_lr = 2e-5` của iLIF.
- Tạo lại các số liệu bằng `python -m analysis.backbone_ablation --n-boot 2000 --seed 42`.
