Tệp được tạo bằng `python -m analysis.cross_model`. Không chỉnh sửa thủ công.

Manifest v1.0 · ESC v1.5

## 1. Phân nhóm đúng/sai

D = DiffusECI-base, I = iLIF, R = RoBERTa-base.

Bảng A dùng các fold có dự đoán hợp lệ của cả D, I và R. Fold đã dùng gồm 1, 2, 3, 4, 5.

Mỗi ô ghi số cặp và tỷ lệ trong cùng lớp gold và phạm vi câu. Dấu — biểu thị mẫu số bằng 0.

| Mô hình | fold1 | fold2 | fold3 | fold4 | fold5 | llm_subset |
| --- | --- | --- | --- | --- | --- | --- |
| DiffusECI-base | hợp lệ | hợp lệ | hợp lệ | hợp lệ | hợp lệ | hợp lệ |
| iLIF | hợp lệ | hợp lệ | hợp lệ | hợp lệ | hợp lệ | hợp lệ |
| RoBERTa-base | hợp lệ | hợp lệ | hợp lệ | hợp lệ | hợp lệ | hợp lệ |
| Dr.ECI | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Vanilla LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| CoT LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |

### Bảng A · 8 mẫu hình trên các fold

| Nhóm | Gold 1 · intra | Gold 1 · inter | Gold 1 · all | Gold 0 · intra | Gold 0 · inter | Gold 0 · all |
| --- | --- | --- | --- | --- | --- | --- |
| D✓ I✓ R✓ | 558 (30.26%) | 704 (18.86%) | 1262 (22.63%) | 5302 (79.87%) | 39939 (87.80%) | 45241 (86.79%) |
| D✓ I✓ R✗ | 66 (3.58%) | 126 (3.38%) | 192 (3.44%) | 78 (1.18%) | 164 (0.36%) | 242 (0.46%) |
| D✓ I✗ R✓ | 233 (12.64%) | 324 (8.68%) | 557 (9.99%) | 241 (3.63%) | 2758 (6.06%) | 2999 (5.75%) |
| D✓ I✗ R✗ | 107 (5.80%) | 166 (4.45%) | 273 (4.90%) | 28 (0.42%) | 130 (0.29%) | 158 (0.30%) |
| D✗ I✓ R✓ | 36 (1.95%) | 62 (1.66%) | 98 (1.76%) | 229 (3.45%) | 752 (1.65%) | 981 (1.88%) |
| D✗ I✓ R✗ | 155 (8.41%) | 429 (11.50%) | 584 (10.47%) | 324 (4.88%) | 643 (1.41%) | 967 (1.86%) |
| D✗ I✗ R✓ | 38 (2.06%) | 65 (1.74%) | 103 (1.85%) | 75 (1.13%) | 315 (0.69%) | 390 (0.75%) |
| D✗ I✗ R✗ | 651 (35.30%) | 1856 (49.73%) | 2507 (44.96%) | 361 (5.44%) | 787 (1.73%) | 1148 (2.20%) |
| Tổng | 1844 (100.00%) | 3732 (100.00%) | 5576 (100.00%) | 6638 (100.00%) | 45488 (100.00%) | 52126 (100.00%) |

### Bảng B · 8 mẫu hình trên llm_subset

| Nhóm | Gold 1 · intra | Gold 1 · inter | Gold 1 · all | Gold 0 · intra | Gold 0 · inter | Gold 0 · all |
| --- | --- | --- | --- | --- | --- | --- |
| D✓ I✓ R✓ | 43 (11.32%) | 20 (2.61%) | 63 (5.50%) | 1353 (83.73%) | 9154 (92.24%) | 10507 (91.05%) |
| D✓ I✓ R✗ | 9 (2.37%) | 13 (1.70%) | 22 (1.92%) | 26 (1.61%) | 31 (0.31%) | 57 (0.49%) |
| D✓ I✗ R✓ | 46 (12.11%) | 16 (2.09%) | 62 (5.41%) | 71 (4.39%) | 605 (6.10%) | 676 (5.86%) |
| D✓ I✗ R✗ | 30 (7.89%) | 16 (2.09%) | 46 (4.02%) | 11 (0.68%) | 16 (0.16%) | 27 (0.23%) |
| D✗ I✓ R✓ | 6 (1.58%) | 5 (0.65%) | 11 (0.96%) | 31 (1.92%) | 36 (0.36%) | 67 (0.58%) |
| D✗ I✓ R✗ | 33 (8.68%) | 81 (10.59%) | 114 (9.96%) | 67 (4.15%) | 42 (0.42%) | 109 (0.94%) |
| D✗ I✗ R✓ | 9 (2.37%) | 25 (3.27%) | 34 (2.97%) | 13 (0.80%) | 17 (0.17%) | 30 (0.26%) |
| D✗ I✗ R✗ | 204 (53.68%) | 589 (76.99%) | 793 (69.26%) | 44 (2.72%) | 23 (0.23%) | 67 (0.58%) |
| Tổng | 380 (100.00%) | 765 (100.00%) | 1145 (100.00%) | 1616 (100.00%) | 9924 (100.00%) | 11540 (100.00%) |

### Bảng B · Phân nhóm với Dr.ECI

| Nhóm | Gold 1 · intra | Gold 1 · inter | Gold 1 · all | Gold 0 · intra | Gold 0 · inter | Gold 0 · all |
| --- | --- | --- | --- | --- | --- | --- |
| Tất cả đúng | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Cả 3 mô hình paper cùng sai | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Chỉ LLM đúng | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Chỉ mô hình huấn luyện đúng | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| ↳ Chỉ D | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| ↳ Chỉ I | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| ↳ Chỉ R | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| ↳ D+I | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| ↳ D+R | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| ↳ I+R | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| ↳ D+I+R | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Khác | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Tổng cặp llm_subset | 380 (100.00%) | 765 (100.00%) | 1145 (100.00%) | 1616 (100.00%) | 9924 (100.00%) | 11540 (100.00%) |
| Dr.ECI đúng, cả Vanilla lẫn CoT đều sai | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |

Thứ tự ưu tiên là Tất cả đúng → Cả 3 mô hình paper cùng sai (D, I và Dr.ECI) → Chỉ LLM đúng → Chỉ mô hình huấn luyện đúng → Khác. Mỗi cặp vào nhóm đầu tiên thỏa điều kiện.

## 2. Cận trên oracle

Oracle dự đoán dương khi ít nhất một mô hình trong tập dự đoán dương. P, R và F1 tính theo %.

### Bảng A

| Mô hình | Phạm vi | TP | FP | FN | P (%) | R (%) | F1 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DiffusECI-base | intra | 964 | 989 | 880 | 49.36 | 52.28 | 50.78 |
| DiffusECI-base | inter | 1320 | 2497 | 2412 | 34.58 | 35.37 | 34.97 |
| DiffusECI-base | all | 2284 | 3486 | 3292 | 39.58 | 40.96 | 40.26 |
| iLIF | intra | 815 | 705 | 1029 | 53.62 | 44.20 | 48.45 |
| iLIF | inter | 1321 | 3990 | 2411 | 24.87 | 35.40 | 29.22 |
| iLIF | all | 2136 | 4695 | 3440 | 31.27 | 38.31 | 34.43 |
| RoBERTa-base | intra | 865 | 791 | 979 | 52.23 | 46.91 | 49.43 |
| RoBERTa-base | inter | 1155 | 1724 | 2577 | 40.12 | 30.95 | 34.94 |
| RoBERTa-base | all | 2020 | 2515 | 3556 | 44.54 | 36.23 | 39.96 |
| Dr.ECI | intra | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Dr.ECI | inter | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Dr.ECI | all | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Oracle D + I + R | intra | 1193 | 1336 | 651 | 47.17 | 64.70 | 54.56 |
| Oracle D + I + R | inter | 1876 | 5549 | 1856 | 25.27 | 50.27 | 33.63 |
| Oracle D + I + R | all | 3069 | 6885 | 2507 | 30.83 | 55.04 | 39.52 |
| Oracle D + I + R + Dr.ECI | intra | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Oracle D + I + R + Dr.ECI | inter | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Oracle D + I + R + Dr.ECI | all | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |

### Bảng B

| Mô hình | Phạm vi | TP | FP | FN | P (%) | R (%) | F1 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DiffusECI-base | intra | 128 | 155 | 252 | 45.23 | 33.68 | 38.61 |
| DiffusECI-base | inter | 65 | 118 | 700 | 35.52 | 8.50 | 13.71 |
| DiffusECI-base | all | 193 | 273 | 952 | 41.42 | 16.86 | 23.96 |
| iLIF | intra | 91 | 139 | 289 | 39.57 | 23.95 | 29.84 |
| iLIF | inter | 119 | 661 | 646 | 15.26 | 15.56 | 15.40 |
| iLIF | all | 210 | 800 | 935 | 20.79 | 18.34 | 19.49 |
| RoBERTa-base | intra | 104 | 148 | 276 | 41.27 | 27.37 | 32.91 |
| RoBERTa-base | inter | 66 | 112 | 699 | 37.08 | 8.63 | 14.00 |
| RoBERTa-base | all | 170 | 260 | 975 | 39.53 | 14.85 | 21.59 |
| Dr.ECI | intra | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Dr.ECI | inter | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Dr.ECI | all | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Oracle D + I + R | intra | 176 | 263 | 204 | 40.09 | 46.32 | 42.98 |
| Oracle D + I + R | inter | 176 | 770 | 589 | 18.60 | 23.01 | 20.57 |
| Oracle D + I + R | all | 352 | 1033 | 793 | 25.42 | 30.74 | 27.83 |
| Oracle D + I + R + Dr.ECI | intra | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Oracle D + I + R + Dr.ECI | inter | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Oracle D + I + R + Dr.ECI | all | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |

## 3. Chồng lấn lỗi theo cặp mô hình

Jaccard tính theo %. Dấu — biểu thị hợp hai tập lỗi rỗng.

### Bảng A

| Cặp mô hình | FN · intra | FN · inter | FN · all | FP · intra | FP · inter | FP · all |
| --- | --- | --- | --- | --- | --- | --- |
| DiffusECI-base / iLIF | 56.48% | 66.20% | 63.32% | 34.66% | 20.46% | 23.15% |
| DiffusECI-base / RoBERTa-base | 76.54% | 84.50% | 82.27% | 62.56% | 51.24% | 54.43% |
| iLIF / RoBERTa-base | 60.64% | 68.17% | 65.94% | 35.14% | 19.12% | 22.12% |

### Bảng B

| Cặp mô hình | FN · intra | FN · inter | FN · all | FP · intra | FP · inter | FP · all |
| --- | --- | --- | --- | --- | --- | --- |
| DiffusECI-base / iLIF | 64.94% | 83.88% | 78.02% | 24.05% | 5.41% | 9.94% |
| DiffusECI-base / RoBERTa-base | 81.44% | 91.91% | 88.92% | 57.81% | 39.39% | 49.30% |
| DiffusECI-base / Dr.ECI | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| DiffusECI-base / Vanilla LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| DiffusECI-base / CoT LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| iLIF / RoBERTa-base | 70.69% | 81.76% | 78.34% | 23.71% | 5.31% | 9.73% |
| iLIF / Dr.ECI | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| iLIF / Vanilla LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| iLIF / CoT LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| RoBERTa-base / Dr.ECI | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| RoBERTa-base / Vanilla LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| RoBERTa-base / CoT LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Dr.ECI / Vanilla LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Dr.ECI / CoT LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |
| Vanilla LLM / CoT LLM | chưa có | chưa có | chưa có | chưa có | chưa có | chưa có |

## 4. Ví dụ

Mẫu dùng seed 42 và ưu tiên cặp có trong CSV gán nhãn.

### Cả 3 cùng sai (FN), Bảng A

| split | doc_id | e1 | e2 | pair_type | sent_dist | gold | DiffusECI-base | iLIF | RoBERTa-base | error_types | Câu gốc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fold1 | 5_1ecbplus | e20 | e37 | inter | 37 | 1 | 0 | 0 | 0 | — | King said he decided on Saturday to fire O'Brien , and then checked with Cheeks to see if he'd be interested in the **job** .<br>But O'Brien is **gone** now . |
| fold1 | 1_4ecbplus | e17 | e18 | intra | 0 | 1 | 0 | 0 | 0 | — | According to the NYDN , LiLo **showed up** to Morningside at around noon , **spent** a couple of minutes there , got spooked by the paparazzi ( uh huh ) and then jumped back into her SUV . |
| fold1 | 1_14ecbplus | e2 | e3 | inter | 3 | 1 | 0 | 0 | 0 | — | Lindsay Lohan Checks Into Betty Ford Rehab – Where She **'Knows** Everyone'<br>Lindsay Lohan **checked into** the Betty Ford Clinic in Rancho Mirage , Calif . , on Thursday night , for what is to be a three - month stay , her rep confirms to PEOPLE . |

### Cả 3 cùng sai (FP), Bảng A

| split | doc_id | e1 | e2 | pair_type | sent_dist | gold | DiffusECI-base | iLIF | RoBERTa-base | error_types | Câu gốc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fold1 | 4_4ecbplus | e7 | e8 | intra | 0 | 0 | 1 | 1 | 1 | — | It has been confirmed by publicist Harlan Boll that the 1940s Hollywood actress and record - setting swimmer , Esther Williams , **died** on 6th June in her **sleep** . |
| fold1 | 1_8ecbplus | e7 | e11 | inter | 1 | 0 | 1 | 1 | 1 | — | The actress re - hired longtime **attorney** Shawn Holley to handle her case .<br>Heller told a judge during a **hearing** Thursday morning that Lohan had checked in to the Morningside Recovery rehab facility , but the starlet left it after a few minutes . |
| fold1 | 3_11ecbplus | e12 | e33 | inter | 3 | 0 | 1 | 1 | 1 | — | The Nov . 30 escape by Arcade Joseph Comeaux Jr . , a convicted rapist recaptured last month after eight days on the run in Baytown and Houston , has led to unprecedented **fallout** at the prison unit where he was housed , with the largest number of TDCJ employees ever facing termination or disciplinary action because of a single incident , said TDCJ Inspector General John Moriarty .<br>So far , 11 Estelle unit employees have been recommended for termination or faced **consequences** related to Comeaux's escape . |

### Chỉ LLM đúng, Bảng B

chưa có

### Chỉ mô hình huấn luyện đúng, Bảng B

chưa có

## 5. Nối với gán nhãn lỗi

chờ W5-TV*-01
