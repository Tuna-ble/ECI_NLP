# Kiểm tra quy tắc tạo cặp (ESC v0.9)

Sinh bằng `python -m data.scripts.check_pairs --manifest data/checks/manifest_v0.9 --repo diffusECI=data/checks/diffusECI_pairs_fold1.jsonl --out data/checks/report.md`. Không sửa tay.

## Đầu vào

| Vai trò | File | Số dòng | SHA256 (12 ký tự đầu) |
|---|---|---|---|
| manifest pairs | `data/checks/manifest_v0.9/pairs.jsonl` | 70.579 | `10a0ec2f0bf2` |
| manifest documents | `data/checks/manifest_v0.9/documents.jsonl` | 258 | `2488224d728f` |
| repo DiffusECI | `data/checks/diffusECI_pairs_fold1.jsonl` | 70.634 | `39808c7ad3dc` |

Chỉ số span: `[sent_id, token_start, token_end]`, từ 0, `token_end` inclusive. Khóa cặp: `(doc_id, e_a, e_b)` với `e_a` đứng trước theo chỉ số event.

## Kết luận

- DiffusECI: **KHỚP**
- iLIF: chưa có dữ liệu (chờ W2-TV2-05)

**Kết luận chung: KHỚP** (dựa trên: DiffusECI)

## DiffusECI

Kết luận: **KHỚP**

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

### 20 tài liệu lệch nhiều nhất

Không có tài liệu nào lệch.

### Cách chia của repo (chỉ để giải thích)

| split | Số tài liệu (repo) | Topic (repo) | Số tài liệu (manifest fold 1) | Topic (manifest fold 1) |
|---|---|---|---|---|
| train | 186 | 1, 3, 4, 5, 7, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 33, 35 | 181 | 7, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 33, 35 |
| dev | 47 | 1, 4, 5, 7, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 35 | 25 | 37, 41 |
| test | 25 | 37, 41 | 52 | 1, 3, 4, 5 |

Manifest: dev = topic 37, 41; test fold 1 = topic 1, 3, 4, 5.
