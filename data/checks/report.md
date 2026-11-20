# Kiểm tra quy tắc tạo cặp (ESC v0.9)

Sinh bằng `python -m data.scripts.check_pairs --manifest data/checks/manifest_v0.9 --repo diffusECI=data/checks/diffusECI_pairs_fold1.jsonl --repo ilif=data/checks/ilif_pairs_fold1.jsonl --out data/checks/report.md`. Không sửa tay.

## Đầu vào

| Vai trò | File | Số dòng | SHA256 (12 ký tự đầu) |
|---|---|---|---|
| manifest pairs | `data/checks/manifest_v0.9/pairs.jsonl` | 70.579 | `10a0ec2f0bf2` |
| manifest documents | `data/checks/manifest_v0.9/documents.jsonl` | 258 | `2488224d728f` |
| repo DiffusECI | `data/checks/diffusECI_pairs_fold1.jsonl` | 70.634 | `e135b345805a` |
| repo iLIF | `data/checks/ilif_pairs_fold1.jsonl` | 70.579 | `b32dd1875033` |

Chỉ số span: `[sent_id, token_start, token_end]`, từ 0, `token_end` inclusive. Khóa cặp: `(doc_id, e_a, e_b)` với `e_a` đứng trước theo chỉ số event.

## Kết luận

- DiffusECI: **tập cặp KHỚP; nhãn KHỚP**
- iLIF: **tập cặp KHỚP; nhãn KHÔNG KHỚP (repo1_man0=67, repo0_man1=194)**

**Kết luận chung (tự động): tập cặp ứng viên: KHỚP với DiffusECI, iLIF; nhãn: KHỚP với DiffusECI; KHÔNG KHỚP với iLIF.** Script chỉ đếm; nguyên nhân và quyết định giữ hay sửa quy tắc nằm ở mục "Nguyên nhân chênh lệch" (phân tích tay).

## DiffusECI

Kết luận: **tập cặp KHỚP; nhãn KHỚP**

### Ánh xạ sự kiện (theo từng span)

| Phương pháp | Số span |
|---|---|
| exact | 141.268 |
| start | 0 |
| trigger | 0 |
| unmatched | 0 |
| ambiguous | 0 |

### Bộ đếm tổng

| Bộ đếm | Giá trị |
|---|---|
| rows | 70.634 |
| unknown_doc | 0 |
| dropped_rows | 0 |
| self_pair | 0 |
| duplicate_rows | 55 |
| duplicate_label_conflict | 50 |
| unmatched | 0 |
| ambiguous | 0 |
| n_repo | 70.579 |
| n_manifest | 70.579 |
| n_common | 70.579 |
| only_repo | 0 |
| only_manifest | 0 |
| label_agree | 70.579 |
| repo1_man0 | 0 |
| repo0_man1 | 0 |
| repo_pos_intra | 1.764 |
| repo_pos_inter | 3.841 |
| man_pos_intra | 1.764 |
| man_pos_inter | 3.841 |
| man_tab_pos | 3.362 |
| man_tab_repo1 | 3.362 |
| source_compared | 5.605 |
| source_agree | 5.605 |

### 20 tài liệu lệch nhiều nhất

Không có tài liệu nào lệch.

### Cách chia của repo (chỉ để giải thích)

| split | Số tài liệu (repo) | Topic (repo) | Số tài liệu (manifest fold 1) | Topic (manifest fold 1) |
|---|---|---|---|---|
| train | 186 | 1, 3, 4, 5, 7, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 33, 35 | 181 | 7, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 33, 35 |
| dev | 47 | 1, 4, 5, 7, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 35 | 25 | 37, 41 |
| test | 25 | 37, 41 | 52 | 1, 3, 4, 5 |

Manifest: dev = topic 37, 41; test fold 1 = topic 1, 3, 4, 5.

## iLIF

Kết luận: **tập cặp KHỚP; nhãn KHÔNG KHỚP (repo1_man0=67, repo0_man1=194)**

### Ánh xạ sự kiện (theo từng span)

| Phương pháp | Số span |
|---|---|
| exact | 141.158 |
| start | 0 |
| trigger | 0 |
| unmatched | 0 |
| ambiguous | 0 |

### Bộ đếm tổng

| Bộ đếm | Giá trị |
|---|---|
| rows | 70.579 |
| unknown_doc | 0 |
| dropped_rows | 0 |
| self_pair | 0 |
| duplicate_rows | 0 |
| duplicate_label_conflict | 0 |
| unmatched | 0 |
| ambiguous | 0 |
| n_repo | 70.579 |
| n_manifest | 70.579 |
| n_common | 70.579 |
| only_repo | 0 |
| only_manifest | 0 |
| label_agree | 70.318 |
| repo1_man0 | 67 |
| repo0_man1 | 194 |
| repo_pos_intra | 1.751 |
| repo_pos_inter | 3.727 |
| man_pos_intra | 1.764 |
| man_pos_inter | 3.841 |
| man_tab_pos | 3.362 |
| man_tab_repo1 | 3.213 |
| source_compared | 0 |
| source_agree | 0 |

### 20 tài liệu lệch nhiều nhất

| doc_id | n_repo | n_manifest | n_common | only_repo | only_manifest | repo1_man0 | repo0_man1 | tổng lệch |
|---|---|---|---|---|---|---|---|---|
| 18_4ecbplus | 55 | 55 | 55 | 0 | 0 | 49 | 0 | 49 |
| 8_3ecbplus | 780 | 780 | 780 | 0 | 0 | 0 | 45 | 45 |
| 8_4ecbplus | 325 | 325 | 325 | 0 | 0 | 0 | 28 | 28 |
| 3_8ecbplus | 378 | 378 | 378 | 0 | 0 | 0 | 15 | 15 |
| 18_10ecbplus | 406 | 406 | 406 | 0 | 0 | 0 | 10 | 10 |
| 30_1ecbplus | 210 | 210 | 210 | 0 | 0 | 0 | 10 | 10 |
| 3_4ecbplus | 496 | 496 | 496 | 0 | 0 | 0 | 10 | 10 |
| 8_9ecbplus | 210 | 210 | 210 | 0 | 0 | 0 | 10 | 10 |
| 3_6ecbplus | 300 | 300 | 300 | 0 | 0 | 0 | 8 | 8 |
| 19_2ecbplus | 276 | 276 | 276 | 0 | 0 | 0 | 6 | 6 |
| 32_11ecbplus | 55 | 55 | 55 | 0 | 0 | 0 | 6 | 6 |
| 33_11ecbplus | 105 | 105 | 105 | 0 | 0 | 0 | 6 | 6 |
| 3_7ecbplus | 153 | 153 | 153 | 0 | 0 | 0 | 6 | 6 |
| 41_4ecbplus | 153 | 153 | 153 | 0 | 0 | 0 | 6 | 6 |
| 7_5ecbplus | 561 | 561 | 561 | 0 | 0 | 0 | 6 | 6 |
| 16_5ecbplus | 253 | 253 | 253 | 0 | 0 | 0 | 3 | 3 |
| 1_18ecbplus | 136 | 136 | 136 | 0 | 0 | 0 | 3 | 3 |
| 33_10ecbplus | 528 | 528 | 528 | 0 | 0 | 0 | 3 | 3 |
| 37_2ecbplus | 861 | 861 | 861 | 0 | 0 | 3 | 0 | 3 |
| 3_10ecbplus | 630 | 630 | 630 | 0 | 0 | 0 | 3 | 3 |

Cặp lệch của 5 tài liệu đầu (tối đa 5 cặp mỗi tài liệu; hiển thị span và trigger hai bên, nhãn và `raw_label` phía repo, nhãn và `source` phía manifest):

**18_4ecbplus**

- `repo1_man0` 18_4ecbplus e1-e3 | repo: [1,5,5] 'Shot' / [3,3,3] 'news'; nhãn 1, raw_label=2 | manifest: [1,5,5] 'Shot' / [3,3,3] 'news'; nhãn 0, source=-
- `repo1_man0` 18_4ecbplus e1-e5 | repo: [1,5,5] 'Shot' / [4,17,17] 'searching'; nhãn 1, raw_label=2 | manifest: [1,5,5] 'Shot' / [4,17,17] 'searching'; nhãn 0, source=-
- `repo1_man0` 18_4ecbplus e1-e6 | repo: [1,5,5] 'Shot' / [4,23,23] 'said'; nhãn 1, raw_label=2 | manifest: [1,5,5] 'Shot' / [4,23,23] 'said'; nhãn 0, source=-
- `repo1_man0` 18_4ecbplus e1-e7 | repo: [1,5,5] 'Shot' / [7,1,1] 'told'; nhãn 1, raw_label=2 | manifest: [1,5,5] 'Shot' / [7,1,1] 'told'; nhãn 0, source=-
- `repo1_man0` 18_4ecbplus e1-e8 | repo: [1,5,5] 'Shot' / [10,9,9] 'houses'; nhãn 1, raw_label=2 | manifest: [1,5,5] 'Shot' / [10,9,9] 'houses'; nhãn 0, source=-

**8_3ecbplus**

- `repo0_man1` 8_3ecbplus e2-e3 | repo: [1,6,6] 'riots' / [3,0,0] 'Riots'; nhãn 0, raw_label=0 | manifest: [1,6,6] 'riots' / [3,0,0] 'Riots'; nhãn 1, source=tab
- `repo0_man1` 8_3ecbplus e2-e7 | repo: [1,6,6] 'riots' / [3,25,25] 'storm'; nhãn 0, raw_label=0 | manifest: [1,6,6] 'riots' / [3,25,25] 'storm'; nhãn 1, source=tab
- `repo0_man1` 8_3ecbplus e2-e8 | repo: [1,6,6] 'riots' / [3,28,28] 'hurled'; nhãn 0, raw_label=0 | manifest: [1,6,6] 'riots' / [3,28,28] 'hurled'; nhãn 1, source=tab
- `repo0_man1` 8_3ecbplus e2-e9 | repo: [1,6,6] 'riots' / [3,34,34] 'torched'; nhãn 0, raw_label=0 | manifest: [1,6,6] 'riots' / [3,34,34] 'torched'; nhãn 1, source=tab
- `repo0_man1` 8_3ecbplus e2-e13 | repo: [1,6,6] 'riots' / [5,12,12] 'strike'; nhãn 0, raw_label=0 | manifest: [1,6,6] 'riots' / [5,12,12] 'strike'; nhãn 1, source=tab

**8_4ecbplus**

- `repo0_man1` 8_4ecbplus e3-e7 | repo: [1,10,10] 'riots' / [2,20,20] 'battles'; nhãn 0, raw_label=0 | manifest: [1,10,10] 'riots' / [2,20,20] 'battles'; nhãn 1, source=tab
- `repo0_man1` 8_4ecbplus e3-e8 | repo: [1,10,10] 'riots' / [2,22,22] 'striking'; nhãn 0, raw_label=0 | manifest: [1,10,10] 'riots' / [2,22,22] 'striking'; nhãn 1, source=tab
- `repo0_man1` 8_4ecbplus e3-e14 | repo: [1,10,10] 'riots' / [3,2,2] 'hurled'; nhãn 0, raw_label=0 | manifest: [1,10,10] 'riots' / [3,2,2] 'hurled'; nhãn 1, source=tab
- `repo0_man1` 8_4ecbplus e3-e15 | repo: [1,10,10] 'riots' / [3,14,21] 'setting ablaze'; nhãn 0, raw_label=0 | manifest: [1,10,10] 'riots' / [3,14,21] 'setting ablaze'; nhãn 1, source=tab
- `repo0_man1` 8_4ecbplus e3-e17 | repo: [1,10,10] 'riots' / [4,4,4] 'storm'; nhãn 0, raw_label=0 | manifest: [1,10,10] 'riots' / [4,4,4] 'storm'; nhãn 1, source=tab

**3_8ecbplus**

- `repo0_man1` 3_8ecbplus e1-e12 | repo: [1,0,0] 'Escape' / [3,44,44] 'escaped'; nhãn 0, raw_label=0 | manifest: [1,0,0] 'Escape' / [3,44,44] 'escaped'; nhãn 1, source=tab
- `repo0_man1` 3_8ecbplus e1-e16 | repo: [1,0,0] 'Escape' / [4,18,18] 'escaped'; nhãn 0, raw_label=0 | manifest: [1,0,0] 'Escape' / [4,18,18] 'escaped'; nhãn 1, source=tab
- `repo0_man1` 3_8ecbplus e1-e20 | repo: [1,0,0] 'Escape' / [4,41,41] 'walking'; nhãn 0, raw_label=0 | manifest: [1,0,0] 'Escape' / [4,41,41] 'walking'; nhãn 1, source=tab
- `repo0_man1` 3_8ecbplus e1-e22 | repo: [1,0,0] 'Escape' / [6,1,1] 'escaped'; nhãn 0, raw_label=0 | manifest: [1,0,0] 'Escape' / [6,1,1] 'escaped'; nhãn 1, source=tab
- `repo0_man1` 3_8ecbplus e1-e27 | repo: [1,0,0] 'Escape' / [7,25,25] 'fleeing'; nhãn 0, raw_label=0 | manifest: [1,0,0] 'Escape' / [7,25,25] 'fleeing'; nhãn 1, source=tab

**18_10ecbplus**

- `repo0_man1` 18_10ecbplus e14-e16 | repo: [4,2,2] 'violence' / [4,15,15] 'shot'; nhãn 0, raw_label=0 | manifest: [4,2,2] 'violence' / [4,15,15] 'shot'; nhãn 1, source=xml
- `repo0_man1` 18_10ecbplus e14-e19 | repo: [4,2,2] 'violence' / [5,2,2] 'shot'; nhãn 0, raw_label=0 | manifest: [4,2,2] 'violence' / [5,2,2] 'shot'; nhãn 1, source=tab
- `repo0_man1` 18_10ecbplus e14-e21 | repo: [4,2,2] 'violence' / [5,13,13] 'attack'; nhãn 0, raw_label=0 | manifest: [4,2,2] 'violence' / [5,13,13] 'attack'; nhãn 1, source=tab
- `repo0_man1` 18_10ecbplus e14-e25 | repo: [4,2,2] 'violence' / [6,4,4] 'shooting'; nhãn 0, raw_label=0 | manifest: [4,2,2] 'violence' / [6,4,4] 'shooting'; nhãn 1, source=tab
- `repo0_man1` 18_10ecbplus e16-e19 | repo: [4,15,15] 'shot' / [5,2,2] 'shot'; nhãn 0, raw_label=0 | manifest: [4,15,15] 'shot' / [5,2,2] 'shot'; nhãn 1, source=tab

### Cách chia của repo (chỉ để giải thích)

| split | Số tài liệu (repo) | Topic (repo) | Số tài liệu (manifest fold 1) | Topic (manifest fold 1) |
|---|---|---|---|---|
| train | 186 | 1, 3, 4, 5, 7, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 33, 35 | 181 | 7, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 33, 35 |
| dev | 25 | 37, 41 | 25 | 37, 41 |
| test | 47 | 1, 3, 4, 5, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 33 | 52 | 1, 3, 4, 5 |

Manifest: dev = topic 37, 41; test fold 1 = topic 1, 3, 4, 5.

## So chéo DiffusECI và iLIF

|  | intra | inter |
|---|---|---|
| Cặp dương DiffusECI | 1764 | 3841 |
| Cặp dương iLIF | 1751 | 3727 |
| Chênh lệch (DiffusECI - iLIF) | 13 | 114 |

Số tài liệu có cặp dương khác nhau: 37.

| doc_id | DiffusECI intra | iLIF intra | DiffusECI inter | iLIF inter | chênh intra | chênh inter |
|---|---|---|---|---|---|---|
| 12_8ecbplus | 9 | 8 | 3 | 3 | 1 | 0 |
| 13_4ecbplus | 7 | 8 | 27 | 28 | -1 | -1 |
| 16_5ecbplus | 9 | 8 | 23 | 21 | 1 | 2 |
| 18_10ecbplus | 14 | 12 | 42 | 34 | 2 | 8 |
| 18_4ecbplus | 1 | 10 | 5 | 45 | -9 | -40 |
| 19_2ecbplus | 11 | 10 | 29 | 24 | 1 | 5 |
| 1_18ecbplus | 2 | 2 | 6 | 3 | 0 | 3 |
| 20_10ecbplus | 2 | 2 | 3 | 2 | 0 | 1 |
| 30_12ecbplus | 6 | 6 | 2 | 3 | 0 | -1 |
| 30_1ecbplus | 4 | 3 | 29 | 20 | 1 | 9 |
| 32_11ecbplus | 2 | 1 | 5 | 0 | 1 | 5 |
| 32_3ecbplus | 9 | 9 | 25 | 27 | 0 | -2 |
| 33_10ecbplus | 12 | 11 | 32 | 30 | 1 | 2 |
| 33_11ecbplus | 11 | 10 | 24 | 19 | 1 | 5 |
| 35_4ecbplus | 6 | 7 | 4 | 4 | -1 | 0 |
| 37_11ecbplus | 5 | 6 | 2 | 2 | -1 | 0 |
| 37_13ecbplus | 3 | 4 | 19 | 20 | -1 | -1 |
| 37_14ecbplus | 5 | 6 | 11 | 12 | -1 | -1 |
| 37_1ecbplus | 18 | 18 | 23 | 24 | 0 | -1 |
| 37_2ecbplus | 7 | 7 | 7 | 10 | 0 | -3 |
| 3_10ecbplus | 17 | 17 | 46 | 43 | 0 | 3 |
| 3_4ecbplus | 18 | 17 | 65 | 56 | 1 | 9 |
| 3_5ecbplus | 3 | 3 | 14 | 13 | 0 | 1 |
| 3_6ecbplus | 12 | 11 | 18 | 11 | 1 | 7 |
| 3_7ecbplus | 2 | 2 | 16 | 10 | 0 | 6 |
| 3_8ecbplus | 21 | 20 | 79 | 65 | 1 | 14 |
| 41_1ecbplus | 0 | 0 | 7 | 6 | 0 | 1 |
| 41_2ecbplus | 7 | 7 | 12 | 9 | 0 | 3 |
| 41_4ecbplus | 5 | 5 | 20 | 14 | 0 | 6 |
| 41_6ecbplus | 2 | 3 | 19 | 21 | -1 | -2 |

(còn 7 tài liệu nữa, không liệt kê)

Số cặp chỉ một mô hình gán nhãn 1: 261 (tối đa 20 ví dụ):

- 12_8ecbplus e11-e12: chỉ DiffusECI gán 1 | [8,4,4] 'action' / [8,12,12] 'operation'
- 13_4ecbplus e2-e19: chỉ iLIF gán 1 | [4,12,12] 'burned' / [32,10,11] 'foul play'
- 13_4ecbplus e17-e19: chỉ iLIF gán 1 | [32,3,3] 'fire' / [32,10,11] 'foul play'
- 16_5ecbplus e4-e7: chỉ DiffusECI gán 1 | [3,19,19] 'shot' / [3,38,38] 'fired'
- 16_5ecbplus e4-e20: chỉ DiffusECI gán 1 | [3,19,19] 'shot' / [18,1,1] 'shooting'
- 16_5ecbplus e7-e20: chỉ DiffusECI gán 1 | [3,38,38] 'fired' / [18,1,1] 'shooting'
- 18_10ecbplus e14-e16: chỉ DiffusECI gán 1 | [4,2,2] 'violence' / [4,15,15] 'shot'
- 18_10ecbplus e14-e19: chỉ DiffusECI gán 1 | [4,2,2] 'violence' / [5,2,2] 'shot'
- 18_10ecbplus e14-e21: chỉ DiffusECI gán 1 | [4,2,2] 'violence' / [5,13,13] 'attack'
- 18_10ecbplus e14-e25: chỉ DiffusECI gán 1 | [4,2,2] 'violence' / [6,4,4] 'shooting'
- 18_10ecbplus e16-e19: chỉ DiffusECI gán 1 | [4,15,15] 'shot' / [5,2,2] 'shot'
- 18_10ecbplus e16-e21: chỉ DiffusECI gán 1 | [4,15,15] 'shot' / [5,13,13] 'attack'
- 18_10ecbplus e16-e25: chỉ DiffusECI gán 1 | [4,15,15] 'shot' / [6,4,4] 'shooting'
- 18_10ecbplus e19-e21: chỉ DiffusECI gán 1 | [5,2,2] 'shot' / [5,13,13] 'attack'
- 18_10ecbplus e19-e25: chỉ DiffusECI gán 1 | [5,2,2] 'shot' / [6,4,4] 'shooting'
- 18_10ecbplus e21-e25: chỉ DiffusECI gán 1 | [5,13,13] 'attack' / [6,4,4] 'shooting'
- 18_4ecbplus e1-e3: chỉ iLIF gán 1 | [1,5,5] 'Shot' / [3,3,3] 'news'
- 18_4ecbplus e1-e5: chỉ iLIF gán 1 | [1,5,5] 'Shot' / [4,17,17] 'searching'
- 18_4ecbplus e1-e6: chỉ iLIF gán 1 | [1,5,5] 'Shot' / [4,23,23] 'said'
- 18_4ecbplus e1-e7: chỉ iLIF gán 1 | [1,5,5] 'Shot' / [7,1,1] 'told'

## Nguyên nhân chênh lệch (phân tích tay)

### Cặp hai chiều trong danh sách DiffusECI

Hai bộ đếm `duplicate_rows` và `duplicate_label_conflict` trong báo cáo được tính từ `data/checks/diffusECI_pairs_fold1.jsonl`.

#### Quan sát

- 70.634 dòng, gom theo `(doc_id, {span1, span2})` không phân biệt chiều còn 70.579 cặp: **55 cặp xuất hiện hai lần, theo hai chiều** (`duplicate_rows = 55`).
- **50 cặp** trong số đó có nhãn hai chiều khác nhau: một chiều là `PRECONDITION` (22 cặp) hoặc `FALLING_ACTION` (28 cặp) với `label = 1`, chiều kia là `NoRel` với `label = 0`; cả hai dòng nằm cùng một `split` (38 cặp ở train, 12 ở dev) và cùng một câu (`duplicate_label_conflict = 50`).
- 5 cặp còn lại có hai nhãn nhân quả (`FALLING_ACTION` và `PRECONDITION`), cùng `label = 1`, không mâu thuẫn.
- Ví dụ: `1_3ecbplus`, event "treatment" `[4, 26, 26]` và "gone" `[4, 56, 56]`: dòng (gone, treatment) là `NoRel`, dòng (treatment, gone) là `PRECONDITION`.

#### Vì sao repo có mẫu theo chiều

Mã DiffusECI lưu quan hệ theo khóa có hướng `"(head, tail)"` (`models/diffusECI/upstream/diffus_ie/data_modules/data_reader.py`). Khi chạy `--intra --inter`:

1. Khối intra gán `NoRel` cho mọi cặp cùng câu chưa có quan hệ trong XML (`data_reader.py:172-176`).
2. Khối inter ghi thêm các dòng `.tab` (đã mở rộng theo đồng tham chiếu) vào cùng `relation_dict` (`data_reader.py:195-197`) mà không xóa khóa `NoRel` đã có.
3. Nếu dòng `.tab` có chiều ngược với khóa `NoRel` đã tạo ở bước 1, từ điển giữ cả hai khóa, nên cặp thành hai mẫu: một dương, một âm.

Cả 50 cặp mâu thuẫn đều cùng câu, khớp với cơ chế trên. Mô tả này cũng có trong `models/diffusECI/NOTES.md` (mục 2, và mục 4 điểm 4; v1.5: 57 cặp, 45 mâu thuẫn). Chưa chạy lại mã gốc để xác nhận từng cặp: TODO(verify) rằng mọi cặp mâu thuẫn đúng do đường đi trên.

#### Kết luận cho DiffusECI

- Gộp hai chiều bằng OR (nhãn = 1 nếu chiều nào có quan hệ nhân quả) thì danh sách DiffusECI khớp manifest 100% (`n_common = 70.579`, `label_agree = 70.579`), nên **không đổi kết luận KHỚP**.
- Nhưng đây là **mẫu mâu thuẫn trong dữ liệu train/dev của DiffusECI**: 50 cặp dương bị nhân đôi thành 1 dương + 1 âm (0,07% số dòng). Khi giải thích chênh lệch lúc reproduce (số mẫu 70.634 so với 70.579 cặp của manifest, và F1 chấm theo mẫu có chiều so với theo cặp không chiều), ghi đây là một nguồn chênh lệch; ảnh hưởng ước tính nhỏ (tối đa khoảng 50 mẫu).

### Chênh nhãn giữa pickle iLIF và manifest v0.9

File iLIF chuẩn hóa có SHA256 `b32dd18750334e1028e779ef506afcf8231d32621df5e82ebae1134b7e3c573d`. Cả 70.579 cặp ứng viên đều khớp theo tài liệu và span. Có 261 cặp khác nhãn trên 37 tài liệu. Bảng dưới đếm các cặp khác nhãn theo `pair_type`, nhãn nhị phân iLIF và `source` của manifest.

| Loại cặp | Chỉ iLIF gán dương | Chỉ manifest gán dương, nguồn XML | Chỉ manifest gán dương, nguồn tab | Chênh số dương iLIF − manifest |
|---|---:|---:|---:|---:|
| Intra | 15 | 20 | 8 | −13 |
| Inter | 52 | 25 | 141 | −114 |
| Tổng | 67 | 45 | 149 | −127 |

Ví dụ, ở `8_3ecbplus`, cặp “riots”–“Riots” (e2–e3) có quan hệ từ file tab và mang nhãn 0 trong pickle. Theo chiều ngược lại, riêng `18_4ecbplus` có 49 cặp chỉ iLIF gán dương. Cặp “Shot”–“news” (e1–e3, token XML 35 và 49) có raw_label 2 trong iLIF. Danh sách tab v0.9 của tài liệu có 6 dòng, không dòng nào chứa token 49.

Mã tác giả đọc dữ liệu trung gian `XXX.npy` trong `models/ilif/upstream/features_pkl_process/process.py:54`. Hàm `process_node` đọc trường quan hệ từ từng cặp và mã hóa thành 0/1/2 (`process_event.py:88–96`). Bản xuất của TV2 giữ nhãn pickle khi chuẩn hóa span. Bằng chứng hiện có xác định chênh lệch nằm ở nhãn đầu vào. TODO(verify) cần dữ liệu hoặc quy trình tạo `XXX.npy` của tác giả để truy nguyên vì sao từng quan hệ được gán khác.

Hai dấu hiệu cho thấy chênh lệch nằm ở nhãn pickle chứ không ở quy tắc của manifest:

- 45 cặp chỉ manifest gán dương có PLOT_LINK nhân quả ngay trong file XML gốc (cột "nguồn XML" ở bảng trên), nhưng pickle iLIF gán 0.
- `18_4ecbplus` có 11 sự kiện, 55 cặp. Pickle iLIF gán dương **cả 55 cặp**, kể cả "Shot"–"said", "Shot"–"told". Manifest chỉ có 6 cặp dương, đều giữa các mention "Shot"/"Shooting"/"shot"/"shooting". 49 cặp chỉ iLIF gán dương nằm ở tài liệu này, chiếm 49/67.

### Kết luận về quy tắc tạo cặp (W2-TV4-03)

- **Tập cặp ứng viên: KHỚP** với cả DiffusECI và iLIF (70.579 cặp, không có cặp chỉ ở một bên).
- **Nhãn: KHỚP** 100% với DiffusECI. Trong hai repo, chỉ DiffusECI sinh nhãn từ dữ liệu gốc của ESC (XML và `.tab`) bằng mã công khai. iLIF đọc nhãn từ dữ liệu trung gian `XXX.npy` của tác giả, nên không tái tạo được từ ESC.
- **Kết luận: quy tắc của `build_manifest.py` đạt W2-TV4-03.** Không cần sửa `build_manifest.py` và không cần sinh lại manifest v1.5 trước khi đóng băng. 261 cặp khác nhãn của iLIF được ghi vào phần giải thích chênh lệch khi reproduce iLIF.

**Quyết định của TV4 ngày 19/11/2026.** Khi reproduce iLIF trên ESC v0.9, dùng nhãn từ pickle gốc của tác giả, kể cả ở 261 cặp khác nhãn. Khi so sánh các mô hình trên ESC v1.5, dùng nhãn của manifest chung (XML và `.tab`) để mọi mô hình được chấm trên cùng bộ nhãn.
