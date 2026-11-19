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
