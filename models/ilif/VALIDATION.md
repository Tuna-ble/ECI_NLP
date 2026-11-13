# Kiểm chứng cục bộ — 13/11/2026

Các kiểm tra dưới đây đã thực thi trên Python 3.10.12 ở máy chuẩn bị. Đây là kiểm chứng offline, không phải xác nhận huấn luyện iLIF hay cài thành công Python 3.7.

| Kiểm tra thực thi | Kết quả |
| --- | --- |
| So 16 file upstream với `git show d89b026...:<path>` của clone gốc, đồng thời so SHA256 trong UPSTREAM_FILES.json | Đạt, nguyên byte |
| Kiểm mọi file bàn giao không vượt 5.000.000 byte | Đạt; hai train pickle lớn bị loại khỏi upstream bàn giao |
| Parse mọi script tự viết bằng `ast.parse(..., feature_version=(3,7))` | Đạt cú pháp Python 3.7; chưa kiểm runtime Python 3.7 |
| `bash -n` cả ba script shell | Đạt |
| Parse JSON notebook, kiểm 4 code cell, parse Python từng cell, output rỗng | Đạt |
| `python3 -m models.ilif.scripts.<prepare_data/inspect_pickles/run_original> --help` từ root bản chuẩn bị | Đạt, không cần torch |
| Copy hai pickle từ clone gốc bằng prepare_data vào thư mục tạm; chạy lại để kiểm hash | Đạt, chạy lại không đổi dữ liệu |
| Sửa bản tạm thành nội dung sai rồi chạy prepare_data | Đạt: thoát lỗi SHA256 mismatch |
| Duyệt đủ cả bốn pickle bằng metadata unpickler có whitelist, kiểm tập tổ hợp event ở từng tài liệu | Đạt: đủ cặp, không trùng; xem PICKLE_INSPECTION.json |
| Gọi run_fold.sh bằng đường dẫn tuyệt đối từ `/tmp`, OUTPUT_DIR có khoảng trắng, Python hệ thống thiếu torch | Đạt kiểm lỗi: wrapper tìm đúng root, tạo run.log/run card status=failed, checkpoint=null, train/infer=null, không tạo epoch1.pt |
| OUTPUT_DIR nằm ngoài ECI_DRIVE_DIR | Đạt: từ chối với exit code 2, không tạo thư mục đích |
| Thực thi riêng hàm thuần `transfor3to2` trích bằng AST từ upstream, gold=1/pred=2 | Kết quả `([1], [0])`, xác nhận điểm nhạy chiều trong NOTES.md |
| `git -C ../iLIF status --short` | Rỗng: clone gốc không bị sửa |

Không đưa dữ liệu test hỏng, log tạm hoặc run card thất bại vào `runs/` của nhóm. Không có số F1 reproduce, checkpoint hay số tài nguyên thành công trong lần bàn giao này.

## Chưa xác minh

- Cài phụ thuộc qua Internet; import torch/PyG/scatter/sparse trong Python 3.7; CUDA=True.
- Load giá trị/dtype tensor thật bằng `inspect_pickles --with-torch` (metadata-only đã đọc cấu trúc và shape, bỏ storage).
- Train/test/dev đủ 1 epoch fold 1; checkpoint và tài nguyên thực đo.
- Main/contracts/run-card template hiện tại của repo nhóm: `git ls-remote https://github.com/Tuna-ble/ECI_NLP.git` thất bại `Could not resolve host: github.com`.
- Push, PR, approve và merge. Đã có commit vendor riêng và commit phần tự viết trong repo Git cục bộ; chưa fetch được lịch sử main của nhóm.

Nguồn hướng dẫn cài đã tra chính thức trên PyTorch/PyG; tên installer Miniconda trong notebook có trong [archive chính thức](https://repo.anaconda.com/miniconda/). Bằng chứng nguồn không thay cho việc cài và chạy thực tế.

## Kiểm tra bổ sung: streaming log

Đã chạy subprocess thử nghiệm để xác nhận output chưa xuống dòng xuất hiện trước khi tiến trình kết thúc, carriage return được giữ, thông báo liveness xuất hiện, log lưu được với đường dẫn chứa khoảng trắng. Đã kiểm tra stderr/exit code 7 được giữ và báo lỗi; giả lập KeyboardInterrupt xác nhận tiến trình con bị dừng và thu hồi. Notebook qua nbformat.validate, mọi code cell parse được và không có output lưu sẵn; helper qua kiểm cú pháp Python 3.7. Đây là kiểm tra cơ chế log cục bộ, không thay cho chạy huấn luyện thực trên Colab.
