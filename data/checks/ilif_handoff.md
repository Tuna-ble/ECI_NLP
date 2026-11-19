# W2-TV2-05 — Bàn giao danh sách cặp iLIF (18/11/2026)

Owner: TV2. Reviewer: TV1. Người nhận: TV4 để so quy tắc tạo cặp v0.9. Chỉ chuyển tọa độ/nhận diện sự kiện, giữ nguyên candidate set, raw_label, label, fold và split từ pickle. Không sửa upstream, không dùng nhãn manifest để thay nhãn pickle.

## Artifact thực đã truy cập

Thư mục kết quả hiện tại (upload bản chuẩn hóa vào đây): https://drive.google.com/drive/folders/1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M?usp=sharing

Thư mục nguồn lịch sử: https://drive.google.com/drive/folders/1vpdqia0oi1Lxe4YRknL_SjfYEaHUSEQ_?usp=sharing

Đã mở và tải trực tiếp cả hai file từ `ECI_NLP_shared/data/checks/ilif_export_20261117_172835`:

- Thư mục run: https://drive.google.com/drive/folders/1wQEH3-Mymad0QLQU2TCJF4KxM-VpK1Uc
- JSONL Colab: https://drive.google.com/file/d/1V-pp5WhZAzub5eUT68QxqilaeoAf8RKy/view
- Summary Colab: https://drive.google.com/file/d/1RuhCa2eR9Ud3tRpwvxYD-KMWdmdNQgkJ/view

JSONL Colab: 13.816.314 byte, SHA256 `5783daea93bd04a882def0ddc2b8d0b30cd775c62759a0e883ffd393cd48da88`. Đã tính lại hash/size khớp summary; đọc đủ 70.579 dòng. Đây là bản trước sửa sự kiện không liên tục, cần chuẩn hóa như dưới trước khi TV4 so theo span.

## Kết quả và sửa tọa độ

| Chỉ số | Đã kiểm thực tế |
| --- | ---: |
| Tài liệu | 258 |
| Sự kiện phân biệt | 5.334 |
| Tài liệu train / dev / test | 186 / 25 / 47 |
| Cặp tổng | 70.579 |
| Cặp nhân quả intra / inter | 1.751 / 3.727 |
| Trùng cặp không thứ tự | 0 |
| Sự kiện cần sửa từ biểu diễn span pickle sang XML | 30 |
| Lượt xuất hiện sự kiện được sửa trong các dòng cặp | 848 |

Phát hiện khi đối chiếu tất cả span: author process_event.py chèn marker tại vị trí token đầu và dùng số token annotation để đặt marker cuối; với trigger không liên tục, vị trí cuối này không phải token cuối thật trong XML. Ví dụ `3_1ecbplus`: pickle xuất “pulled a” `[3,9,10]`, XML sự kiện e6 là “pulled on”, bounding span `[3,9,12]`.

Quy tắc sửa: dùng câu đã căn chỉnh và token đầu để tìm một event XML duy nhất. Kiểm span pickle không vượt bounding span; khi end khác XML, số token span pickle phải bằng số token trigger annotation. Lấy token_end và trigger từ event XML. Trigger không liên tục chỉ gồm token annotation; không lấy toàn bộ văn bản trong bounding span vì có từ xen giữa. Thiếu/đa nghĩa event hoặc điều kiện không đạt thì báo lỗi. Đây là ánh xạ danh tính sự kiện, không thay nhãn/cặp của repo.

ID được đổi `1_1` → `1_1ecbplus`; số câu được khớp bằng chuỗi token từng câu, bỏ U+FFFD chỉ khi so chuỗi. Không giả định mọi câu đều lệch +1. WordPiece được đổi về token ESC trước khi ánh xạ event.

## Tái tạo bản bàn giao chuẩn hóa, không cần torch

Tải JSONL Colab ở trên thành `/path/to/colab/ilif_pairs_fold1.jsonl`, chạy tại root repo nhánh này:

```bash
python -m models.ilif.adapters.align_export \
  --input /path/to/colab/ilif_pairs_fold1.jsonl \
  --documents data/checks/manifest_v0.9/documents.jsonl \
  --seed 209 \
  --output /path/to/new/ilif_pairs_fold1.jsonl
```

Output phải là đường dẫn mới. Chạy lại exporter trực tiếp từ pickle bằng bản mới cũng áp dụng quy tắc này; cần env iLIF cho đường chạy pickle.

Cả hai script đọc/ghi văn bản bằng UTF-8 và ghi newline LF, kể cả trên Windows. `align_export` lấy fold từ dữ liệu; seed không thể suy ra từ JSONL nên cần truyền `--seed 209` cho artifact này (bỏ qua thì summary ghi null).

Bản chuẩn hóa đã tạo và kiểm trên máy làm việc: **13.815.350 byte**, SHA256 **`b32dd18750334e1028e779ef506afcf8231d32621df5e82ebae1134b7e3c573d`**. Summary được lưu nhỏ trong repo cùng tài liệu này. JSONL >5 MB không commit. Bản chuẩn hóa chưa upload Drive: dùng lệnh tái tạo trên hoặc upload bản chuẩn hóa thay vì bàn giao bản Colab cũ như bản cuối.

### File TV2 cần upload

- JSONL chuẩn hóa trên máy làm việc: `/home/tuan/NLP/artifacts/ilif_w2_tv2_05/ilif_pairs_fold1.jsonl`.
- Summary đi kèm: `/home/tuan/NLP/artifacts/ilif_w2_tv2_05/ilif_pairs_fold1.summary.json`.
- Đích đề xuất trong Drive hiện tại: `data/checks/ilif_normalized/`. Giữ tên `ilif_pairs_fold1.jsonl` và `.summary.json`; giữ bản Colab cũ làm nguồn lịch sử.
- Sau upload, bổ sung URL file chuẩn hóa vào tài liệu này và PR #11. Mục bàn giao bản cuối vẫn chờ URL đó; không đánh dấu hoàn thành chỉ vì file đã có cục bộ.

Manifest documents v0.9 dùng để căn chỉnh có SHA256 `2488224d728f3b150a7dc65619a3ce0952caada944afdb39a0e6575544b9c12c`. Hash pickle gốc được giữ trong `ilif_colab_export.summary.json`.

## Kiểm chứng đã thực hiện

- Đọc trực tiếp artifact Drive, tính lại size/SHA256, đối chiếu summary.
- Toàn bộ 70.579 dòng chuẩn hóa có span/trigger khớp duy nhất một event manifest v0.9; gồm đủ 5.334 sự kiện trong 258 tài liệu.
- Mỗi tài liệu đủ mọi tổ hợp hai event, không cặp tự nối/trùng lặp. Train/dev/test không giao nhau.
- So từng dòng trước/sau: doc_id, fold, split, gold nhị phân, raw_label và source không đổi. Tổng dương giữ 1.751/3.727.
- Kiểm tay tài liệu 1_1ecbplus: Leaves `[1,2,2]`, Checks Into `[1,6,7]`, left `[3,3,3]`, moving `[3,10,10]`; khớp mẫu DiffusECI về vị trí/trigger. Split test của iLIF được giữ, không đổi theo DiffusECI.
- Công cụ có AI hỗ trợ. Bằng chứng này xác nhận xuất cặp, không phải huấn luyện/reproduce W2-TV2-01.

## Trạng thái nghiệm thu

Code và bản chuẩn hóa đã được tạo/kiểm chứng; TV4 có link nguồn và lệnh tái tạo không cần môi trường iLIF. Còn chờ TV1 review và người có quyền merge PR. Không tự ghi task đã merge; không tự kết luận quy tắc nhãn manifest KHỚP với pickle (đó là nhiệm vụ check_pairs của TV4).
