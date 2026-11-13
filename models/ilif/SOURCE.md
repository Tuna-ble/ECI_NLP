# Nguồn iLIF — W1-TV2-01

- Paper: *Identifying while Learning for Document Event Causality Identification*, Cheng Liu, Wei Xiang, Bang Wang, ACL 2024, tr. 3815–3827.
- Paper chính thức: https://aclanthology.org/2024.acl-long.210/ ; PDF: https://aclanthology.org/2024.acl-long.210.pdf . Chú thích 1 trang đầu dẫn đúng repo dưới đây.
- Repo: https://github.com/LchengC/iLIF
- Commit cố định: `d89b0267051183da52d59ac5bb8d2b3fa775c8eb`.
- Ngày lấy mã tại máy: 13/11/2026. Nguồn là clone `iLIF/` người dùng cung cấp; đã đối chiếu byte của file với blob Git tại commit trên.
- License: **không ghi license** trong cây mã tại commit này; không tự gán MIT/Apache.
- `upstream/` giữ nguyên byte các file được nhập, không chứa `.git`. Danh sách SHA256 và hai ngoại lệ kích thước nằm trong `UPSTREAM_FILES.json`.

Hai file trên 5 MB không đưa vào upstream bàn giao/Git:

| Đường dẫn gốc | Dung lượng (byte) | Link tải tại commit cố định |
| --- | ---: | --- |
| `data/database/EventStoryLine_bert_intra_and_inter_train_features.pkl` | 12814618 | https://raw.githubusercontent.com/LchengC/iLIF/d89b0267051183da52d59ac5bb8d2b3fa775c8eb/data/database/EventStoryLine_bert_intra_and_inter_train_features.pkl |
| `data/database/exist/EventStoryLine_bert_intra_and_inter_train_features.pkl` | 12829680 | https://raw.githubusercontent.com/LchengC/iLIF/d89b0267051183da52d59ac5bb8d2b3fa775c8eb/data/database/exist/EventStoryLine_bert_intra_and_inter_train_features.pkl |

Hai file dev dưới 5 MB giữ nguyên theo cây gốc. Script `prepare_data.py` chép/tải và kiểm SHA256 bộ mặc định gồm train + dev vào thư mục dữ liệu riêng. Bản `exist/` chỉ được kiểm tra cấu trúc, chưa được chọn thay cho bộ mặc định.

Tài liệu tham khảo môi trường (tra 13/11/2026):

- https://pytorch-geometric.readthedocs.io/en/2.1.0/notes/installation.html
- https://pytorch.org/get-started/previous-versions/ (PyTorch 1.13.1 CUDA 11.7).
- https://data.pyg.org/whl/torch-1.13.0+cu117.html (wheel cp37 của scatter 2.0.9 và sparse 0.6.15).

Đã tạo commit vendor cục bộ `dcdefda0e755388ed25fd8465c759982d62a5278`, chỉ chứa `models/ilif/upstream/`. Remote đã trỏ repo nhóm nhưng chưa lấy được lịch sử main do lỗi DNS. Cần ghép các commit lên main thật trước khi push; xem HANDOFF.md.
