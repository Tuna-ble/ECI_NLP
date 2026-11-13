# Phần gốc và phần tự viết — TV2

| File | Loại | Mô tả | Lý do | Commit |
| --- | --- | --- | --- | --- |
| `upstream/**` | gốc | Copy nguyên byte 16 file từ commit trong SOURCE.md; bỏ hai train pickle >5 MB | W1-TV2-01, giữ nguồn và quy định kích thước | `dcdefda0e755388ed25fd8465c759982d62a5278` |
| `UPSTREAM_FILES.json`, `SOURCE.md`, `CHANGES.md` | tự viết | Nguồn, SHA256, danh sách loại trừ | Truy vết | Commit phần tự viết kế tiếp (xem git log) |
| `requirements.txt`, `scripts/install_env.sh`, `SETUP.md`, `colab_run.ipynb` | tự viết | Môi trường riêng Python 3.7, CUDA 11.7 | W1-TV2-02 | Commit phần tự viết kế tiếp (xem git log) |
| `scripts/prepare_data.py` | tự viết | Copy/tải hai pickle mặc định và kiểm hash | Dữ liệu gốc nằm ngoài Git | Commit phần tự viết kế tiếp (xem git log) |
| `scripts/run_fold.sh`, `scripts/run_original.py` | tự viết | Chọn một fold từ KFold gốc; chạy 1 epoch, đo tài nguyên, lưu checkpoint/log/run card | W1-TV2-03; upstream thiếu chọn fold và lưu checkpoint | Commit phần tự viết kế tiếp (xem git log) |
| `scripts/inspect_pickles.py`, `PICKLE_INSPECTION.json`, `NOTES.md` | tự viết | Đọc metadata không cần torch hoặc load thật trong env; giải thích pipeline | W1-TV2-04 | Commit phần tự viết kế tiếp (xem git log) |
| `HANDOFF.md`, `PR_DESCRIPTION.md`, `VALIDATION.md` | tự viết | Bàn giao, mẫu PR, bằng chứng kiểm tra | TV1 review, TV4 theo dõi | Commit phần tự viết kế tiếp (xem git log) |

Các phần tự viết/soạn trong lần bàn giao này có hỗ trợ AI; TV2 cần đọc hiểu, chạy trên GPU và chịu trách nhiệm khi mở PR. Không sửa file upstream nào. Môi trường đề xuất chưa được xác nhận cài thành công trên GPU; không coi là đã hoàn thành W1-TV2-02/03.

Giữ nguyên Python 3.7, torch 1.13.1, scatter 2.0.9, PyG 2.1.0.post1 và các phiên bản đã ghim trong requirements gốc. Bổ sung pin `torch_sparse==0.6.15` (gốc không ghim), `tokenizers==0.10.3`, `huggingface-hub==0.10.1` để giới hạn phụ thuộc của stack cũ; setuptools/wheel/pip ghim trong script. Đây chưa phải lockfile toàn bộ phụ thuộc bắc cầu. Sau khi cài thành công, lưu `pip freeze` cùng log trên Drive.

Wrapper không sửa phép tính loss, mô hình, nhãn hoặc metric của upstream. Tham số beta lấy từ lệnh README (`beta_intra=0.3`, `beta_inter=0.7`), khác mặc định parser. KFold vẫn là KFold theo **tài liệu** gốc; chỉ thực thi fold được yêu cầu. Khi chỉ có một fold, dòng tổng kết upstream vẫn mang nhãn “5-Fold Avg”; NOTES.md giải thích không được dùng nó như kết quả năm fold.

## Sửa bootstrap Colab theo log người dùng

Notebook chuyển sang upload ZIP cho repo private, tái dùng mã trong cùng phiên; script hỗ trợ clone offline Miniconda qua ILIF_CONDA_BASE, fallback Python 3.7.16, cài pip 23.1.2 bằng pip. Bổ sung nvidia-cusparse-cu11==11.7.5.86 và LD_LIBRARY_PATH cho kiểm tra import/tiến trình huấn luyện. Giữ bốn ô code, không lưu output. Người dùng xác nhận cách khắc phục hết lỗi import; chưa có xác nhận chạy hết epoch. Các sửa đổi này được ghi trong commit sửa bootstrap Colab và log trực tiếp (xem git log).

## Log trực tiếp của notebook

Tự viết `scripts/stream_command.py`: stream stdout/stderr theo chunk, flush ra notebook và file Drive; thông báo elapsed mỗi 30 giây, ghi exit code, truyền lỗi và dừng nhóm tiến trình khi ngắt. Notebook dùng helper cho các lệnh cài/chạy, giữ bốn ô code. Không sửa upstream. Thuộc commit sửa bootstrap Colab và log trực tiếp (xem git log).
