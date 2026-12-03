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
| Dr.ECI | chưa có | chưa có | chưa có | chưa có | chưa có | hợp lệ |
| Vanilla LLM | chưa có | chưa có | chưa có | chưa có | chưa có | hợp lệ |
| CoT LLM | chưa có | chưa có | chưa có | chưa có | chưa có | hợp lệ |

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
| Tất cả đúng | 26 (6.84%) | 15 (1.96%) | 41 (3.58%) | 945 (58.48%) | 7557 (76.15%) | 8502 (73.67%) |
| Cả 3 mô hình paper cùng sai | 92 (24.21%) | 302 (39.48%) | 394 (34.41%) | 26 (1.61%) | 18 (0.18%) | 44 (0.38%) |
| ↳ trong đó R đúng | 3 (0.79%) | 14 (1.83%) | 17 (1.48%) | 7 (0.43%) | 8 (0.08%) | 15 (0.13%) |
| Chỉ LLM đúng | 115 (30.26%) | 301 (39.35%) | 416 (36.33%) | 25 (1.55%) | 13 (0.13%) | 38 (0.33%) |
| Chỉ mô hình huấn luyện đúng | 72 (18.95%) | 65 (8.50%) | 137 (11.97%) | 495 (30.63%) | 1769 (17.83%) | 2264 (19.62%) |
| ↳ Chỉ D | 11 (2.89%) | 5 (0.65%) | 16 (1.40%) | 3 (0.19%) | 6 (0.06%) | 9 (0.08%) |
| ↳ Chỉ I | 13 (3.42%) | 41 (5.36%) | 54 (4.72%) | 30 (1.86%) | 15 (0.15%) | 45 (0.39%) |
| ↳ D+I | 6 (1.58%) | 2 (0.26%) | 8 (0.70%) | 8 (0.50%) | 11 (0.11%) | 19 (0.16%) |
| ↳ D+R | 21 (5.53%) | 9 (1.18%) | 30 (2.62%) | 32 (1.98%) | 127 (1.28%) | 159 (1.38%) |
| ↳ I+R | 4 (1.05%) | 3 (0.39%) | 7 (0.61%) | 14 (0.87%) | 13 (0.13%) | 27 (0.23%) |
| ↳ D+I+R | 17 (4.47%) | 5 (0.65%) | 22 (1.92%) | 408 (25.25%) | 1597 (16.09%) | 2005 (17.37%) |
| Khác | 75 (19.74%) | 82 (10.72%) | 157 (13.71%) | 125 (7.74%) | 567 (5.71%) | 692 (6.00%) |
| Tổng cặp llm_subset | 380 (100.00%) | 765 (100.00%) | 1145 (100.00%) | 1616 (100.00%) | 9924 (100.00%) | 11540 (100.00%) |
| Dr.ECI đúng, cả Vanilla lẫn CoT đều sai | 17 (4.47%) | 27 (3.53%) | 44 (3.84%) | 70 (4.33%) | 159 (1.60%) | 229 (1.98%) |

Thứ tự ưu tiên là Tất cả đúng → Cả 3 mô hình paper cùng sai (D, I và Dr.ECI) → Chỉ LLM đúng → Chỉ mô hình huấn luyện đúng → Khác. Mỗi cặp vào nhóm đầu tiên thỏa điều kiện. Vì vậy nhóm con "Chỉ R" không xuất hiện: các cặp chỉ RoBERTa-base đúng nằm ở dòng "↳ trong đó R đúng".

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
| Oracle D + I + R | intra | 1193 | 1336 | 651 | 47.17 | 64.70 | 54.56 |
| Oracle D + I + R | inter | 1876 | 5549 | 1856 | 25.27 | 50.27 | 33.63 |
| Oracle D + I + R | all | 3069 | 6885 | 2507 | 30.83 | 55.04 | 39.52 |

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
| Dr.ECI | intra | 216 | 521 | 164 | 29.31 | 56.84 | 38.68 |
| Dr.ECI | inter | 398 | 1787 | 367 | 18.22 | 52.03 | 26.98 |
| Dr.ECI | all | 614 | 2308 | 531 | 21.01 | 53.62 | 30.19 |
| Oracle D + I + R | intra | 176 | 263 | 204 | 40.09 | 46.32 | 42.98 |
| Oracle D + I + R | inter | 176 | 770 | 589 | 18.60 | 23.01 | 20.57 |
| Oracle D + I + R | all | 352 | 1033 | 793 | 25.42 | 30.74 | 27.83 |
| Oracle D + I + R + Dr.ECI | intra | 291 | 671 | 89 | 30.25 | 76.58 | 43.37 |
| Oracle D + I + R + Dr.ECI | inter | 477 | 2367 | 288 | 16.77 | 62.35 | 26.43 |
| Oracle D + I + R + Dr.ECI | all | 768 | 3038 | 377 | 20.18 | 67.07 | 31.02 |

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
| DiffusECI-base / Dr.ECI | 35.50% | 47.99% | 44.26% | 11.55% | 2.47% | 4.71% |
| DiffusECI-base / Vanilla LLM | 38.61% | 55.51% | 50.49% | 10.26% | 3.86% | 5.91% |
| DiffusECI-base / CoT LLM | 33.33% | 41.62% | 39.21% | 10.98% | 2.30% | 4.29% |
| iLIF / RoBERTa-base | 70.69% | 81.76% | 78.34% | 23.71% | 5.31% | 9.73% |
| iLIF / Dr.ECI | 37.69% | 45.34% | 42.88% | 10.18% | 6.57% | 7.32% |
| iLIF / Vanilla LLM | 39.33% | 50.92% | 47.24% | 9.01% | 7.25% | 7.70% |
| iLIF / CoT LLM | 30.00% | 39.13% | 36.18% | 10.42% | 6.90% | 7.60% |
| RoBERTa-base / Dr.ECI | 37.07% | 46.03% | 43.29% | 9.85% | 2.26% | 4.14% |
| RoBERTa-base / Vanilla LLM | 38.32% | 53.23% | 48.66% | 8.87% | 4.05% | 5.60% |
| RoBERTa-base / CoT LLM | 34.19% | 39.72% | 38.07% | 9.96% | 2.49% | 4.20% |
| Dr.ECI / Vanilla LLM | 48.88% | 57.66% | 54.94% | 43.61% | 30.51% | 33.61% |
| Dr.ECI / CoT LLM | 60.00% | 62.92% | 62.01% | 56.33% | 50.47% | 51.71% |
| Vanilla LLM / CoT LLM | 50.98% | 52.19% | 51.83% | 43.44% | 28.36% | 31.72% |

## 4. Ví dụ

Mẫu dùng seed 42 và ưu tiên cặp có trong CSV gán nhãn. CSV gán nhãn lấy mẫu trên llm_subset, tức các tài liệu test của fold 1, nên ví dụ Bảng A đều thuộc fold 1.

### Cả 3 cùng sai (FN), Bảng A

| split | doc_id | e1 | e2 | pair_type | sent_dist | gold | DiffusECI-base | iLIF | RoBERTa-base | error_types | Câu gốc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fold1 | 1_8ecbplus | e30 | e31 | intra | 0 | 1 | 0 | 0 | 0 | IMPLICIT | The **challenge** now is to **keep** her there for the 90 days , " the source told us . |
| fold1 | 1_14ecbplus | e2 | e9 | inter | 5 | 1 | 0 | 0 | 0 | COREF | Lindsay Lohan Checks Into Betty Ford Rehab – Where She **'Knows** Everyone'<br>She is interested in **going back** to Betty Ford because she knows everyone there . " |
| fold1 | 3_8ecbplus | e11 | e22 | inter | 3 | 1 | 0 | 0 | 0 | COREF | After facing serious questions about how 900 prohibited cell phones were smuggled into Texas prisons this year , along with drugs and weapons , the Texas Department of Criminal Justice found itself on the defensive again Tuesday while trying to **find** an inmate who escaped despite being shackled to a wheelchair .<br>Comeaux **escaped** Monday morning as transport officers tried to move him in a TDCJ van from the Estelle prison unit in Huntsville to the Stiles Unit in Beaumont . |

### Cả 3 cùng sai (FP), Bảng A

| split | doc_id | e1 | e2 | pair_type | sent_dist | gold | DiffusECI-base | iLIF | RoBERTa-base | error_types | Câu gốc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fold1 | 4_4ecbplus | e7 | e8 | intra | 0 | 0 | 1 | 1 | 1 | TEMPORAL | It has been confirmed by publicist Harlan Boll that the 1940s Hollywood actress and record - setting swimmer , Esther Williams , **died** on 6th June in her **sleep** . |
| fold1 | 1_5ecbplus | e7 | e10 | intra | 0 | 0 | 1 | 1 | 1 | INDIRECT | Lindsay Lohan ’ s attorney said Thursday the actress checked into a California rehab facility , but a state official said it is unlicensed to perform the type of restrictive in - patient **treatment** a judge required the actress to receive in a misdemeanor **driving** case . |
| fold1 | 3_2ecbplus | e9 | e11 | intra | 0 | 0 | 1 | 1 | 1 | INDIRECT | Arcade Joseph Comeaux Jr . , 49 , is serving a life **sentence** for several charges – including **indecency** with a child – and was en route from the Estelle Unit in Huntsville , Texas , to the Stiles Unit in Beaumont , Texas , when he escaped just after 9 a . m . |

### Chỉ LLM đúng, Bảng B

| split | doc_id | e1 | e2 | pair_type | sent_dist | gold | DiffusECI-base | iLIF | RoBERTa-base | Dr.ECI | Vanilla LLM | CoT LLM | error_types | Câu gốc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llm_subset | 5_1ecbplus | e1 | e4 | inter | 2 | 1 | 0 | 0 | 0 | 1 | 0 | 1 | COREF, IMPLICIT | Cheeks **returns** as Sixers' fixer Jim O'Brien was shown the door after a single tumultuous season .<br>Billy King spun the 76ers' head coach revolving door again yesterday , **pushing out** Jim O'Brien after just one season and bringing in Maurice Cheeks , the popular former Sixers player and assistant coach , as O'Brien's replacement . |
| llm_subset | 1_14ecbplus | e2 | e9 | inter | 5 | 1 | 0 | 0 | 0 | 1 | 1 | 1 | COREF | Lindsay Lohan Checks Into Betty Ford Rehab – Where She **'Knows** Everyone'<br>She is interested in **going back** to Betty Ford because she knows everyone there . " |
| llm_subset | 1_14ecbplus | e2 | e3 | inter | 3 | 1 | 0 | 0 | 0 | 1 | 0 | 1 | COREF, IMPLICIT | Lindsay Lohan Checks Into Betty Ford Rehab – Where She **'Knows** Everyone'<br>Lindsay Lohan **checked into** the Betty Ford Clinic in Rancho Mirage , Calif . , on Thursday night , for what is to be a three - month stay , her rep confirms to PEOPLE . |

### Chỉ mô hình huấn luyện đúng, Bảng B

| split | doc_id | e1 | e2 | pair_type | sent_dist | gold | DiffusECI-base | iLIF | RoBERTa-base | Dr.ECI | Vanilla LLM | CoT LLM | error_types | Câu gốc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llm_subset | 3_6ecbplus | e5 | e6 | intra | 0 | 1 | 0 | 1 | 1 | 0 | 0 | 1 | IMPLICIT | The Texas Department of Criminal Justice is searching for an escaped inmate who is considered **armed** and **dangerous** , MyFoxHouston . com reports . |
| llm_subset | 1_12ecbplus | e7 | e22 | inter | 3 | 0 | 0 | 0 | 0 | 1 | 0 | 1 | OTHER | “ The “ Mean Girls ” star fooled an L . A Superior Court judge , a Santa Monica prosecutor and apparently her own lawyer , by pretending to check into a rehabilitation facility , but **chickening out** when she got there .<br>Lohan reportedly pulled up to Morningside in an SUV but the vehicle left without the actress ever **getting out** . |
| llm_subset | 1_10ecbplus | e13 | e16 | intra | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | INDIRECT | Lohan was previously at Betty Ford from September 2010 to January 2011 after a probation **violation** in a prior drunk driving **case** . |

## 5. Nối với gán nhãn lỗi

Mỗi mã được đếm một lần cho mỗi cặp và mỗi mô hình gán nhãn.

| Mẫu hình Bảng A | Mô hình gán nhãn | Mã lỗi và số cặp |
| --- | --- | --- |
| D✓ I✓ R✓ | DiffusECI-base | — |
| D✓ I✓ R✓ | Dr.ECI | INDIRECT (2), LABEL_NOISE (5), OTHER (5), TEMPORAL (3) |
| D✓ I✓ R✓ | iLIF | — |
| D✓ I✓ R✗ | DiffusECI-base | — |
| D✓ I✓ R✗ | Dr.ECI | — |
| D✓ I✓ R✗ | iLIF | — |
| D✓ I✗ R✓ | DiffusECI-base | — |
| D✓ I✗ R✓ | Dr.ECI | COREF (1) |
| D✓ I✗ R✓ | iLIF | DIST (1), INDIRECT (4), OTHER (3), TEMPORAL (2) |
| D✓ I✗ R✗ | DiffusECI-base | — |
| D✓ I✗ R✗ | Dr.ECI | — |
| D✓ I✗ R✗ | iLIF | IMPLICIT (1), INDIRECT (1) |
| D✗ I✓ R✓ | DiffusECI-base | COREF (1), INDIRECT (1), OTHER (1) |
| D✗ I✓ R✓ | Dr.ECI | IMPLICIT (1) |
| D✗ I✓ R✓ | iLIF | — |
| D✗ I✓ R✗ | DiffusECI-base | COREF (3), DIST (1), IMPLICIT (1), INDIRECT (4), LABEL_NOISE (1), OTHER (2), TEMPORAL (1) |
| D✗ I✓ R✗ | Dr.ECI | COREF (1), OTHER (1) |
| D✗ I✓ R✗ | iLIF | — |
| D✗ I✗ R✓ | DiffusECI-base | OTHER (1), TEMPORAL (1) |
| D✗ I✗ R✓ | Dr.ECI | — |
| D✗ I✗ R✓ | iLIF | OTHER (2) |
| D✗ I✗ R✗ | DiffusECI-base | COREF (7), DIST (2), IMPLICIT (6), INDIRECT (1), LONG_DOC (2), OTHER (1), TEMPORAL (1) |
| D✗ I✗ R✗ | Dr.ECI | COREF (5), DIST (1), IMPLICIT (4), INDIRECT (1), LABEL_NOISE (1), LONG_DOC (1) |
| D✗ I✗ R✗ | iLIF | COREF (9), DIST (2), IMPLICIT (5), INDIRECT (3), LABEL_NOISE (1), LONG_DOC (2), OTHER (1) |
