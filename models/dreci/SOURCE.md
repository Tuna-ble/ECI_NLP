# Nguồn gốc của mã nguồn Dr.ECI

## Bài báo

- **Tiêu đề:** Dr.ECI: Tích hợp tri thức nhân quả vào các mô hình ngôn ngữ lớn để suy luận phân rã trong nhận diện quan hệ nhân quả giữa các sự kiện
- **Tác giả:** Ruichu Cai, Shengyin Yu, Jiahao Zhang, Wei Chen, Boyan Xu, Keli Zhang
- **Hội nghị:** Kỷ yếu Hội nghị Quốc tế lần thứ 31 về Ngôn ngữ học Tính toán (COLING 2025), trang 9346–9375
- **Bài báo:** https://aclanthology.org/2025.coling-main.628/
- **Kho mã nguồn chính thức:** https://github.com/DMIRLAB-Group/Dr.ECI

URL kho mã nguồn trong bài báo trùng khớp với URL kho mã nguồn được chỉ định trong tài liệu yêu cầu của dự án.

## Bản sao được nhập vào dự án

- **Ngày nhập:** 2026-11-14
- **Nhánh trên GitHub tại thời điểm ghi nhận:** `main`
- **Git commit của mã nguồn gốc:** `d7ac76a9719740228e712bfe07aba04981d87e5b` (SHA commit gồm 40 ký tự được cung cấp sau khi sao chép kho mã nguồn chính thức).
- **Tệp lưu trữ được cung cấp:** `Dr.ECI-main_original_ver.zip`
- **SHA-256 của tệp lưu trữ được cung cấp:** `22fc9822af656f34b69af6738b4a5599b3dd31f8e397f0c0f6d207a16b14777f`
- **Giấy phép:** Không có tệp `LICENSE`, `COPYING` hoặc tệp giấy phép tương đương trong bản sao kho mã nguồn được cung cấp; do đó, ghi nhận là **không được nêu trong mã nguồn được cung cấp**. Điều này không đồng nghĩa với việc được phép cấp lại giấy phép cho tác phẩm của các tác giả.

## Các tệp bị loại khỏi Git

Yêu cầu của dự án loại trừ các tệp riêng lẻ có dung lượng lớn hơn 5 MB. Vì vậy, các tệp dữ liệu gốc sau đây của kho mã nguồn không được đưa vào `models/dreci/upstream/`:

| Đường dẫn gốc | Dung lượng | URL nguồn |
|---|---:|---|
| `data/ESC/intra_sent_causality.json` | 9,659,804 bytes | https://github.com/DMIRLAB-Group/Dr.ECI/blob/main/data/ESC/intra_sent_causality.json |
| `data/MAVEN-ERE/all.with_neg.ECI.with_docname_sentid.train.json` | 40,375,438 bytes | https://github.com/DMIRLAB-Group/Dr.ECI/blob/main/data/MAVEN-ERE/all.with_neg.ECI.with_docname_sentid.train.json |
| `data/MAVEN-ERE/all.with_neg.ECI.with_docname_sentid.valid.json` | 9,173,025 bytes | https://github.com/DMIRLAB-Group/Dr.ECI/blob/main/data/MAVEN-ERE/all.with_neg.ECI.with_docname_sentid.valid.json |

Tất cả các tệp còn lại trong tệp lưu trữ mã nguồn được cung cấp đã được sao chép vào `models/dreci/upstream/` mà không chỉnh sửa nội dung. Bytecode Python được tạo tự động (`__pycache__`, `*.pyc`) không được nhập vào vì đây là đầu ra do trình thông dịch tạo ra, không phải mã nguồn. Không có tệp `LICENSE` của mã nguồn để sao chép.

## Commit nhập mã nguồn vào dự án này

- Mã nguồn Dr.ECI được đưa vào dự án cùng với code tích hợp, kiểm thử và báo cáo trong một commit tổng hợp của tuần 1, không tách thành commit vendor riêng.

- Do đó, lịch sử Git của dự án không có commit độc lập chỉ chứa mã nguồn upstream. Thông tin về nguồn gốc mã nguồn được ghi nhận tại tài liệu này thông qua repository chính thức và commit upstream tương ứng.

- Hash 06622a1 là thông tin commit được ghi nhận trước khi viết lại lịch sử Git; hash này không còn được xác định trong lịch sử Git hiện tại.
