# Dựng môi trường iLIF — W1-TV2-02/03

Trạng thái: đã đối chiếu bằng chứng Colab Tesla T4 trong ZIP Drive do TV2 cung cấp: môi trường/GPU check thành công, train/test/dev đủ 1 epoch fold 1, status=completed và exit code 0. Run card: `runs/ilif_smoke.yaml`; số đo và trích log: `runs/ilif_smoke_summary.md`.

Môi trường mục tiêu Linux x86_64: Python 3.7.16, PyTorch 1.13.1+cu117, PyG 2.1.0.post1, scatter 2.0.9, sparse 0.6.15. Tách khỏi môi trường chung của nhóm. Dùng GPU tương thích CUDA 11.7 như T4; chưa xác nhận hỗ trợ GPU kiến trúc mới. Không tự nâng phiên bản nếu cài lỗi.

Nguồn cài đặt chính thức: [PyG 2.1](https://pytorch-geometric.readthedocs.io/en/2.1.0/notes/installation.html), [PyTorch 1.13.1](https://pytorch.org/get-started/previous-versions/), [wheel PyG torch 1.13/cu117](https://data.pyg.org/whl/torch-1.13.0+cu117.html). Bảng wheel dùng nhãn torch 1.13.0 cho nhánh 1.13, có cp37 Linux scatter 2.0.9 và sparse 0.6.15. Script bắt buộc dùng binary, dừng nếu không có wheel phù hợp.

## Colab

Cập nhật 18/11/2026: notebook lấy source bằng Git token, thay cho upload ZIP trong các hướng dẫn cũ bên dưới. Dùng Colab Secrets `GITHUB_TOKEN` (bật quyền notebook) hoặc ô nhập kín; token chỉ cần quyền đọc Contents của repo. Không đưa token vào code/chat/URL remote. Ô 2 clone `tv2/w2-ilif-repro` và in commit; notebook reproduce nằm ở `colab_reproduce.ipynb`, xem REPRODUCE.md. Các đoạn ZIP cũ dưới đây được giữ như lịch sử của run smoke đã hoàn thành.

Mở `colab_run.ipynb` trên Colab, bật GPU T4 rồi chạy bốn ô theo thứ tự. Notebook dùng tiến trình Python riêng từ Miniconda; không thay kernel Python mặc định, không cần condacolab/restart. Repo private: tải ZIP nhánh `tv2/w1-ilif` và upload ở ô 2; không cần token. Notebook và script install_env.sh phải cùng phiên bản mới. Ô 3 đặt ILIF_CONDA_BASE để clone offline từ Miniconda đã cài, tránh solver Python/pip; cài pip 23.1.2 bằng pip thay vì ghim trong Conda. Bổ sung nvidia-cusparse-cu11==11.7.5.86 và truyền LD_LIBRARY_PATH cho cả kiểm tra import lẫn huấn luyện. Người dùng đã xác nhận cách khắc phục hết lỗi import trên Colab; bằng chứng hoàn thành epoch đã được nhập vào `runs/`.

## Chạy bằng lệnh trên Colab/Kaggle/máy có conda và GPU

Từ root clone thật `ECI_NLP` (các script tự tìm root, không hardcode đường dẫn máy):

```bash
export ECI_DRIVE_DIR="/content/drive/MyDrive/ECI_NLP_shared"
export ILIF_DATA_DIR="$ECI_DRIVE_DIR/data/ilif_original"
bash models/ilif/scripts/install_env.sh
export ILIF_PYTHON="$PWD/.ilif-env/bin/python"
"$ILIF_PYTHON" -m models.ilif.scripts.prepare_data --output-dir "$ILIF_DATA_DIR"
"$ILIF_PYTHON" -m models.ilif.scripts.inspect_pickles --with-torch "$ILIF_DATA_DIR"/*_features.pkl
"$ILIF_PYTHON" -m pip freeze > "$ECI_DRIVE_DIR/ilif_environment.txt"
bash models/ilif/scripts/run_fold.sh 1 209 "$ECI_DRIVE_DIR/checkpoints/ilif/fold1/smoke_$(date +%Y%m%d_%H%M%S)"
```

Kaggle: dùng thư mục lưu bền vững phù hợp làm `ECI_DRIVE_DIR`, xuất checkpoint/log trước khi kết thúc phiên. `install_env.sh` nhận đường dẫn prefix riêng nếu không dùng `.ilif-env`; đặt `ILIF_PYTHON` tương ứng.

Dữ liệu có sẵn trên máy: thay lệnh tải bằng `python -m models.ilif.scripts.prepare_data --local-upstream ../iLIF --output-dir "$ILIF_DATA_DIR"`. Script kiểm SHA256 train/dev từ commit cố định. Bộ mặc định có ba nhãn; không truyền thư mục `exist/` thay thế trong smoke test này.

`install_env.sh` kiểm import torch/PyG/scatter/sparse, in phiên bản và assert CUDA=True. Lưu output cài env và lệnh `nvidia-smi` trên Drive để làm bằng chứng. Gói không có version trong repo gốc (`torch_sparse`) được ghim, không có gói gốc nào được nâng phiên bản; xem CHANGES.md về phụ thuộc bổ sung. Stack này chưa lock toàn bộ phụ thuộc bắc cầu.

## Kết quả chạy thử cần thu

`run_fold.sh FOLD SEED OUTPUT_DIR` chạy **1 epoch**, batch_size=1, các tham số theo lệnh README (seed mặc định ví dụ 209). `run_original.py` bọc hàm upstream: giữ nguyên model/loss/data/metric, chọn đúng một fold từ KFold gốc, đo train và test bằng CUDA synchronize; lưu model state sau epoch, chưa có chức năng resume optimizer/scheduler. Các fold sau chạy riêng có RNG khác chạy liên tiếp cả năm fold; script này chỉ phục vụ smoke test Tuần 1.

OUTPUT_DIR phải là thư mục mới bên trong `ECI_DRIVE_DIR`, chứa:

- `run.log`: thông tin train/test/dev và lỗi nếu có.
- `split_indices.json`: chỉ số tài liệu train/test thực sự dùng.
- `epoch1.pt`: checkpoint sau khi chạy thành công (không commit).
- `ilif_smoke_fold1.yaml`: run card tự sinh, JSON hợp lệ theo YAML 1.2, có các trường theo đặc tả mục 5.6. `status=failed` nếu lỗi; giá trị chưa đo là null. `time.infer_min` chỉ đo test, không gồm dev; VRAM là peak allocated của torch, đơn vị GiB.

Chỉ sau khi status=completed, có log hết epoch 1 và CUDA=True mới đạt W1-TV2-03. Đối chiếu `runs/TEMPLATE.yaml` của TV4 rồi đưa run card thực vào `runs/ilif_smoke.yaml` để PR; không ghi đè bằng lần chạy fail hoặc bịa giá trị tài nguyên. Trước benchmark existence Tuần 2 phải chốt các khác biệt split/metric trong NOTES.md với TV4.

## Theo dõi log trực tiếp trên Colab

Các lệnh cài Miniconda, cài môi trường, kiểm GPU, chuẩn bị dữ liệu và train dùng helper `scripts/stream_command.py`. stdout/stderr được chuyển liên tục vào output notebook, không đợi lệnh kết thúc; giữ cả output chưa xuống dòng và thanh tqdm. Python con chạy unbuffered. Cứ 30 giây có trạng thái tiến trình còn chạy và elapsed time; đây không phải ước lượng phần trăm hoàn thành hay bằng chứng model vẫn tiến triển.

Log từng bước lưu vào `$ECI_DRIVE_DIR/logs/ilif/<timestamp>/`; log train có timestamp riêng mỗi lần chạy. Log model và run card vẫn ở output checkpoint như trước. Khi lỗi, notebook in exit code trước khi dừng; khi người dùng ngắt ô, helper dừng nhóm tiến trình con để tránh train tiếp ở nền. Notebook, script môi trường và helper cần cùng có trong ZIP mới.

## Smoke test đã kiểm chứng — 13/11/2026

Lần chọn `smoke_20261113_165851`, seed 209, BERT-base-uncased, batch size 1, train/test = 186/47 tài liệu. Train 3.06885655195 phút; test inference 0.4234895219 phút (không gồm dev); wall time 271.488208829 giây; peak allocated VRAM 7.88250541687 GiB; 115393539 tham số tổng và trainable. F1 test upstream 0.2827067669172933 (28.270677%), không phải số existence benchmark hay reproduce đầy đủ.

Run card gốc và log nguyên byte được giữ tại `runs/evidence/ilif_smoke/`; `manifest.json` ghi SHA256 và member ZIP. Run card chuẩn hóa theo mẫu TV4 đã lưu cùng evidence. Lần chạy upload ZIP không có Git HEAD nên `repo_commit` gốc là null, không gán lại commit hiện tại vào quá khứ. Runner đặt status=completed sau khi torch.save trả về; checkpoint ở đường dẫn Drive ghi trong run card, nhưng ZIP cung cấp không chứa binary nên chưa kiểm hash/nạp lại checkpoint.
