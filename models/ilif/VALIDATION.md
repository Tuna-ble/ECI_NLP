# Kiểm chứng iLIF

## W2 — artifact thực nghiệm kiểm ngày 19/11/2026

- Run GPU của TV2: đủ 30 epoch, Tesla T4, fold 1 seed 209; best epoch 22 chọn bằng dev.
- Tải snapshot 1.884.774.400 byte từ Drive; SHA256/MD5/size khớp receipt. 68 thành viên file phẳng được kiểm an toàn trước giải nén.
- Hai hash pickle tác giả và 12 hash source train khớp; dựng lại KFold seed 209 và đối chiếu đủ 186 train / 25 dev / 47 test tài liệu.
- Cả 30 tập dự đoán có đúng 10.319 cặp test: candidate, gold và intra/inter khớp từng cặp với pickle, không thiếu/thừa/trùng. Best predictions giống từng byte epoch 22; argmax dev F1 đúng epoch 22.
- Scorer CPU tính lại existence/upstream nhạy chiều khớp metrics và receipt. Existence F1 intra/inter/all = 64.00/39.76/46.79%; upstream = 61.67/38.09/44.90%.
- Sau review PR #19: đã chạy đủ **21 unit test** trên cả torch **1.13.1+cpu** và **2.6.0+cpu**, Python 3.10.12/NumPy 1.26.4, có Google client trong hai môi trường test riêng. Bao gồm metric 9 tổ hợp nhãn, guard run, Git/auth, fault-injection checkpoint, HTTP 308, resume RNG/optimizer và adapter cấp phát CPU. Không đổi môi trường train đã ghim.
- Checkout-index với `core.autocrlf=true` giữ checksum evidence nhờ `runs/evidence/** -text`; test đọc source/notebook bằng UTF-8, checkpoint test tự tạo nạp với `weights_only=False`.
- Dev bổ sung CPU từ best epoch 22: 25 tài liệu, 9.514 cặp, 545 dương, đúng candidate/gold pickle. Existence F1 48.87/29.06/33.36%; aggregate nhạy chiều khớp dev GPU gốc (tolerance 1e-12). Môi trường/config và raw dev predictions được lưu riêng, không thay evidence gốc.
- [Evidence và lệnh tái kiểm](../../runs/evidence/ilif_repro_fold1/README.md), [audit](../../runs/evidence/ilif_repro_fold1/audit.json), [báo cáo](../../report/sections/reproduce_ilif.md).
- Giới hạn: chưa chạy inference GPU độc lập từ best weights hoặc đối chứng GPU liên tục; snapshot trước ACK không chứa ended_at/exit cuối của worker. Không suy đoán các trường thiếu.

## Kiểm chứng cục bộ — 13/11/2026 (lịch sử)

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

## Bằng chứng Colab và review — đối chiếu 14/11/2026

Nguồn: `ECI_NLP_shared-20261114T125351Z-1-001.zip` do TV2 cung cấp. Chọn run mới nhất có console đầy đủ `smoke_20261113_165851`; run trước cũng completed nhưng không trộn số đo.

- TV1 xác nhận 16/16 file upstream nguyên trạng sau vendor `5cce8e6`.
- `environment.txt`: cài môi trường exit code 0; torch 1.13.1+cu117, PyG 2.1.0, CUDA=True; pip check không có dependency hỏng. Python 3.7.16 và Tesla T4 được ghi trong run card.
- `gpu_check.txt`: GPU=True, exit code 0.
- `inspect_data.txt`: train/dev load bằng torch thật, mode=real_torch; shape và trường tensor đúng khảo sát.
- `run_log.txt`: có Epoch1 Train, Test, Valid và Fold 1; `training_console.txt` kết thúc exit code 0. `split_indices.json`: 186 train / 47 test, không giao nhau, phủ đủ 233 tài liệu pool gốc.
- Run card gốc status=completed, ghi 115393539 tham số tổng/trainable; train 3.06885655195 phút, test 0.4234895219 phút, peak allocated VRAM 7.88250541687 GiB. F1 test 28.270677% được trích từ log.
- `runs/ilif_smoke.yaml` có đủ trường mẫu `runs/TEMPLATE.yaml` của TV4 ở commit `e3c3f296`; bản mẫu tham chiếu được lưu trong evidence, không sửa mẫu của TV4. JSON trong file .yaml là định dạng YAML hợp lệ.
- `runs/evidence/ilif_smoke/manifest.json` ghi SHA256 archive và từng artifact; các log/raw card được lưu nguyên byte, không trích sửa. `runs/ilif_smoke_summary.md` sinh bằng script từ run card/log và chứa đoạn cuối log để dán PR.

### Giới hạn được khai báo

`repo_commit=null` giữ đúng run card gốc vì lần chạy dùng ZIP không có Git HEAD; exact source revision của lần chạy không thể suy ra từ ZIP Drive (không chứa source). Không gán hash hiện tại thành hash nguồn đã chạy. Runner đặt completed sau torch.save thành công và ghi đường dẫn checkpoint; ZIP không chứa epoch1.pt nên chưa kiểm hash/load checkpoint độc lập. Không commit checkpoint lớn, dữ liệu raw hoặc cache. Đây là bằng chứng smoke test, không phải reproduce đủ 5 fold hoặc benchmark existence.

Nhánh đã rebase lên main nhóm và đã có PR/review TV1. Nội dung bàn giao trước push được loại bỏ; các quyết định G1 và số cặp chéo chuyển về NOTES.md. Title/đoạn phản hồi review và thông báo `.gitignore` cho TV4 cần được đăng trên PR khi kết nối GitHub hoạt động.

Nguồn hướng dẫn cài đã tra chính thức trên PyTorch/PyG; tên installer Miniconda trong notebook có trong [archive chính thức](https://repo.anaconda.com/miniconda/). Bằng chứng nguồn không thay cho việc cài và chạy thực tế.

## Kiểm tra bổ sung: streaming log

Đã chạy subprocess thử nghiệm để xác nhận output chưa xuống dòng xuất hiện trước khi tiến trình kết thúc, carriage return được giữ, thông báo liveness xuất hiện, log lưu được với đường dẫn chứa khoảng trắng. Đã kiểm tra stderr/exit code 7 được giữ và báo lỗi; giả lập KeyboardInterrupt xác nhận tiến trình con bị dừng và thu hồi. Notebook qua nbformat.validate, mọi code cell parse được và không có output lưu sẵn; helper qua kiểm cú pháp Python 3.7. Đây là kiểm tra cơ chế log cục bộ, không thay cho chạy huấn luyện thực trên Colab.

## Kiểm tra nhập bằng chứng review

Đã kiểm SHA256 toàn ZIP và tám file evidence so byte với đúng member archive; mọi trường bắt buộc trong mẫu TV4 hiện diện và các trường đo giữ nguyên raw card. Đã kiểm train/test phân hoạch đủ 233 chỉ số, ba metric train/test/dev có F1 khớp P/R, F1 test khớp `2*188/(480+850)`. Kiểm tra input giả status=failed bị importer từ chối trước khi thay evidence đã chấp nhận. Script qua kiểm cú pháp Python 3.7; upstream vẫn khớp 16 hash và không có diff sau vendor.
