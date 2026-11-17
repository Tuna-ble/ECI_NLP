# Phần gốc và phần tự viết — TV2

## W2-TV2-05 — 17/11/2026

18/11: đọc trực tiếp artifact Drive và xác minh hash/counts. Thêm xml_event và align_export.py để ánh xạ 30 event không liên tục theo anchor câu/token đầu duy nhất, lấy bounding end/trigger XML; guard từ chối trường hợp không khớp. Nhãn/cặp/split pickle giữ nguyên. Tạo JSONL chuẩn hóa ngoài Git, bổ sung data/checks/ilif_handoff.md và hai summary nhỏ. Kiểm chứng đủ 70.579 dòng/5.334 event/258 tài liệu; chưa upload bản chuẩn hóa lên Drive, chưa merge PR.

Bổ sung ánh xạ doc_id và từng câu sang manifest v0.9, so chuỗi token có xử lý U+FFFD, trigger theo XML; kiểm ánh xạ 258/258 tài liệu cục bộ. Colab bản trước đã xác nhận tổng cặp/nhãn; bản sửa tọa độ chờ chạy lại. Không sửa split/nhãn pickle.

Thêm adapters/export_pairs.py (AI hỗ trợ): đọc pickle tác giả trong env iLIF, xuất raw_label/label, split fold 1, trigger và chuyển biên WordPiece về token câu pickle. Chưa kiểm chứng toàn bộ dữ liệu; ánh xạ doc_id/câu sang manifest cần kiểm tra trên Colab (NOTES.md). Chưa có JSONL được xác nhận. Không sửa upstream/.

| File | Loại | Mô tả | Lý do | Commit |
| --- | --- | --- | --- | --- |
| `upstream/**` | gốc | Copy nguyên byte 16 file từ commit trong SOURCE.md; bỏ hai train pickle >5 MB | W1-TV2-01, giữ nguồn và quy định kích thước | `5cce8e6fd009e79eb344582e39f04aadfc79392f` |
| `UPSTREAM_FILES.json`, `SOURCE.md`, `CHANGES.md` | tự viết | Nguồn, SHA256, danh sách loại trừ | Truy vết | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `requirements.txt`, `scripts/install_env.sh`, `SETUP.md`, `colab_run.ipynb` | tự viết | Môi trường riêng Python 3.7, CUDA 11.7 | W1-TV2-02 | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `scripts/prepare_data.py` | tự viết | Copy/tải hai pickle mặc định và kiểm hash | Dữ liệu gốc nằm ngoài Git | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `scripts/run_fold.sh`, `scripts/run_original.py` | tự viết | Chọn một fold từ KFold gốc; chạy 1 epoch, đo tài nguyên, lưu checkpoint/log/run card | W1-TV2-03; upstream thiếu chọn fold và lưu checkpoint | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `scripts/inspect_pickles.py`, `PICKLE_INSPECTION.json`, `NOTES.md` | tự viết | Đọc metadata không cần torch hoặc load thật trong env; giải thích pipeline | W1-TV2-04 | `d9fc5bb`; cập nhật môi trường/log: `c2fbd6c` |
| `scripts/import_smoke_evidence.py`, `runs/ilif_smoke*`, `runs/evidence/ilif_smoke/` | tự viết / bằng chứng gốc | Nhập bằng chứng Colab, kiểm log và sinh run card/bảng tóm tắt | Phản hồi review W1-TV2-03 | Commit phản hồi review (xem git log) |
| `VALIDATION.md` | tự viết | Bằng chứng kiểm tra và trạng thái kiểm chứng | TV1 review, TV4 theo dõi | `d9fc5bb`; cập nhật log: `c2fbd6c` |

Các phần tự viết/soạn trong lần bàn giao này có hỗ trợ AI; TV2 cần đọc hiểu, chạy trên GPU và chịu trách nhiệm khi mở PR. Không sửa file upstream nào. TV2 đã xác nhận khắc phục lỗi môi trường và cho biết đã chạy trên Colab. Đã nhập bằng chứng W1-TV2-03 từ ZIP Drive: `runs/ilif_smoke.yaml`, log nguyên bản và bản tóm tắt trong `runs/ilif_smoke_summary.md`; train/test/dev đủ epoch 1 fold 1, status=completed và exit code 0.

Giữ nguyên Python 3.7, torch 1.13.1, scatter 2.0.9, PyG 2.1.0.post1 và các phiên bản đã ghim trong requirements gốc. Bổ sung pin `torch_sparse==0.6.15` (gốc không ghim), `tokenizers==0.10.3`, `huggingface-hub==0.10.1` để giới hạn phụ thuộc của stack cũ; setuptools/wheel/pip ghim trong script. Đây chưa phải lockfile toàn bộ phụ thuộc bắc cầu. Sau khi cài thành công, lưu `pip freeze` cùng log trên Drive.

Wrapper không sửa phép tính loss, mô hình, nhãn hoặc metric của upstream. Tham số beta lấy từ lệnh README (`beta_intra=0.3`, `beta_inter=0.7`), khác mặc định parser. KFold vẫn là KFold theo **tài liệu** gốc; chỉ thực thi fold được yêu cầu. Khi chỉ có một fold, dòng tổng kết upstream vẫn mang nhãn “5-Fold Avg”; NOTES.md giải thích không được dùng nó như kết quả năm fold.

## Sửa bootstrap Colab theo log người dùng

Notebook chuyển sang upload ZIP cho repo private, tái dùng mã trong cùng phiên; script hỗ trợ clone offline Miniconda qua ILIF_CONDA_BASE, fallback Python 3.7.16, cài pip 23.1.2 bằng pip. Bổ sung nvidia-cusparse-cu11==11.7.5.86 và LD_LIBRARY_PATH cho kiểm tra import/tiến trình huấn luyện. Giữ bốn ô code, không lưu output. Đã đối chiếu log Colab: môi trường và GPU check exit code 0; train/test/dev hoàn thành. Số đo thực nằm trong `runs/ilif_smoke.yaml`. Các sửa đổi này được ghi trong commit sửa bootstrap Colab và log trực tiếp (xem git log).

## Log trực tiếp của notebook

Tự viết `scripts/stream_command.py`: stream stdout/stderr theo chunk, flush ra notebook và file Drive; thông báo elapsed mỗi 30 giây, ghi exit code, truyền lỗi và dừng nhóm tiến trình khi ngắt. Notebook dùng helper cho các lệnh cài/chạy, giữ bốn ô code. Không sửa upstream. Thuộc commit sửa bootstrap Colab và log trực tiếp (xem git log).

## Sửa tài liệu theo review TV1 — 14/11/2026

Sửa hash vendor sau rebase thành `5cce8e6`; bỏ trạng thái Git trước khi push. Xóa HANDOFF.md và PR_DESCRIPTION.md; nội dung quyết định G1 được tập trung trong NOTES.md, mô tả PR quản lý trực tiếp trên GitHub. Cập nhật VALIDATION.md phân biệt thông tin TV2 xác nhận với bằng chứng đã có trong repo. Bổ sung run card và log thực từ ZIP Drive, chuẩn hóa theo mẫu TV4 tại commit `e3c3f296`. `repo_commit=null` được giữ nguyên vì chạy từ ZIP không có Git HEAD; không suy đoán hash nguồn. Checkpoint được runner ghi đã lưu nhưng binary không nằm trong ZIP cung cấp.
