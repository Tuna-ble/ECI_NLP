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
