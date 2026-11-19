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

## Nguyên nhân chênh lệch (phân tích tay)

# Nguồn chênh lệch: cặp hai chiều trong danh sách DiffusECI

Ghi chú đi kèm `data/checks/report.md` (kết luận chung vẫn là **KHỚP**). Số liệu dưới đây tính lại bằng một lệnh Python trên `data/checks/diffusECI_pairs_fold1.jsonl`; hai bộ đếm tương ứng nằm trong report (`duplicate_rows`, `duplicate_label_conflict`).

## Quan sát

- 70.634 dòng, gom theo `(doc_id, {span1, span2})` không phân biệt chiều còn 70.579 cặp: **55 cặp xuất hiện hai lần, theo hai chiều** (`duplicate_rows = 55`).
- **50 cặp** trong số đó có nhãn hai chiều khác nhau: một chiều là `PRECONDITION` (22 cặp) hoặc `FALLING_ACTION` (28 cặp) với `label = 1`, chiều kia là `NoRel` với `label = 0`; cả hai dòng nằm cùng một `split` (38 cặp ở train, 12 ở dev) và cùng một câu (`duplicate_label_conflict = 50`).
- 5 cặp còn lại có hai nhãn nhân quả (`FALLING_ACTION` và `PRECONDITION`), cùng `label = 1`, không mâu thuẫn.
- Ví dụ: `1_3ecbplus`, event "treatment" `[4, 26, 26]` và "gone" `[4, 56, 56]`: dòng (gone, treatment) là `NoRel`, dòng (treatment, gone) là `PRECONDITION`.

## Vì sao repo có mẫu theo chiều

Mã DiffusECI lưu quan hệ theo khóa có hướng `"(head, tail)"` (`models/diffusECI/upstream/diffus_ie/data_modules/data_reader.py`). Khi chạy `--intra --inter`:

1. Khối intra gán `NoRel` cho mọi cặp cùng câu chưa có quan hệ trong XML (`data_reader.py:172-176`).
2. Khối inter ghi thêm các dòng `.tab` (đã mở rộng theo đồng tham chiếu) vào cùng `relation_dict` (`data_reader.py:195-197`) mà không xóa khóa `NoRel` đã có.
3. Nếu dòng `.tab` có chiều ngược với khóa `NoRel` đã tạo ở bước 1, từ điển giữ cả hai khóa, nên cặp thành hai mẫu: một dương, một âm.

Cả 50 cặp mâu thuẫn đều cùng câu, khớp với cơ chế trên. Mô tả này cũng có trong `models/diffusECI/NOTES.md` (mục 2, và mục 4 điểm 4; v1.5: 57 cặp, 45 mâu thuẫn). Chưa chạy lại mã gốc để xác nhận từng cặp: TODO(verify) rằng mọi cặp mâu thuẫn đúng do đường đi trên.

## Kết luận

- Gộp hai chiều bằng OR (nhãn = 1 nếu chiều nào có quan hệ nhân quả) thì danh sách DiffusECI khớp manifest 100% (`n_common = 70.579`, `label_agree = 70.579`), nên **không đổi kết luận KHỚP**.
- Nhưng đây là **mẫu mâu thuẫn trong dữ liệu train/dev của DiffusECI**: 50 cặp dương bị nhân đôi thành 1 dương + 1 âm (0,07% số dòng). Khi giải thích chênh lệch lúc reproduce (số mẫu 70.634 so với 70.579 cặp của manifest, và F1 chấm theo mẫu có chiều so với theo cặp không chiều), ghi đây là một nguồn chênh lệch; ảnh hưởng ước tính nhỏ (tối đa khoảng 50 mẫu).
