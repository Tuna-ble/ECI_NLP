# W2-TV2-01 — iLIF original ESC v0.9

Nhánh `tv2/w2-ilif-repro`. Dùng `colab_reproduce.ipynb`, không dùng ô training trong notebook smoke. Ba ô đầu cài env theo SETUP.md, ô thứ tư chuẩn bị dữ liệu và train đúng 30 epoch, fold 1, seed 209, batch 1, beta intra/inter 0.3/0.7 như README tác giả. Bộ pickle mặc định ba lớp được kiểm SHA256 trước mỗi run; KFold theo 233 tài liệu, dev riêng 25 tài liệu. Không phụ thuộc PR xuất cặp #11.

## Colab

1. Mở colab_reproduce.ipynb trên Colab, bật T4. Tạo GitHub fine-grained token chỉ cấp Contents: Read cho repo Tuna-ble/ECI_NLP; nếu tổ chức yêu cầu duyệt token, token phải được duyệt mới clone được.
2. Lưu token trong Colab Secrets (biểu tượng chìa khóa), tên `GITHUB_TOKEN`, bật quyền cho notebook; hoặc nhập token tại ô nhập kín của ô 2. Không gửi token qua chat, không dán vào code. Ô 2 clone nhánh này và in commit thật; lần chạy lại chỉ fast-forward source sạch, không ghi đè thay đổi. Thư mục source cũ từ ZIP thì bắt đầu runtime mới.
3. Ô 4 mặc định output cố định `$ECI_DRIVE_DIR/checkpoints/ilif/fold1/repro_w2_seed209`, `CHECK_RESUME_FIRST=True`: dừng sau epoch 1 với scheduler vẫn thiết lập cho 30 epoch. Run card `status=paused`, có last.pt.
4. Kiểm log hết Epoch 1, card completed_epoch=1 và status=paused. Đổi `CHECK_RESUME_FIRST=False`, chạy lại ô 4: tự thêm --resume nếu last.pt tồn tại, tiếp tục từ epoch 2 đến 30. Không đổi source/cấu hình giữa hai lần.
5. Nếu Colab ngắt: chạy lại ba ô đầu trong phiên mới với cùng source/commit, mount cùng Drive; đặt CHECK_RESUME_FIRST=False rồi chạy ô 4. Không cập nhật code giữa một run: nếu nhánh có commit sửa source mới, cần giữ commit đã chạy để resume (runner dừng nếu source hash khác). Chỉ tiếp tục từ epoch đã ghi checkpoint; phần epoch bị ngắt sẽ chạy lại.

Thư mục kết quả chung do người dùng cung cấp: https://drive.google.com/drive/folders/1vpdqia0oi1Lxe4YRknL_SjfYEaHUSEQ_?usp=sharing (ECI_NLP_shared). Notebook giữ nguyên ECI_DRIVE_DIR như Tuần 1; xác nhận đường dẫn mount của bạn trỏ đúng thư mục này.

## Artifact và diễn giải

- `last.pt`: trạng thái model/optimizer/scheduler và RNG Python/NumPy/torch/CUDA ở cuối epoch, thay bằng file tạm rồi rename. Không resume từ best weights.
- `best_epochN.pt`: trọng số tại epoch có dev F1 upstream cao nhất; hòa chọn epoch sau, như upstream. Best cũ chỉ được xóa sau khi last.pt mới được lưu thành công; giữ last và best hiện tại để hạn chế dung lượng Drive. Cần vài GB trống cho last, best và checkpoint tạm (dự kiến ít nhất 4 GB; kiểm thực tế).
- `test_epochN.jsonl` và `test_best.jsonl`: raw gold/pred 0/1/2, doc_id/node1/node2 trong pickle; chưa phải e1/e2 manifest của Tuần 3.
- `metrics_best.json`: cả existence độc lập lẫn metric nhạy chiều upstream của test, dev F1 chọn best. Không chọn best theo test hay đổi tiêu chí dev của tác giả.
- `split_documents.json`: ID và indices train/test thực tế, ID dev.
- `run.log`, `epochN.metrics.json`, `ilif_repro_fold1.yaml`: log, metric và run card. Thời gian train/infer/dev được tách; infer_min cộng mọi lượt test qua epoch, không phải chỉ một lượt best checkpoint. Status completed chỉ khi đủ 30 epoch.
- Git clone có .git nên run card ghi repo_commit thật; source_sha256/data_sha256 truy vết source và input thực. Những run ZIP cũ có repo_commit=null được giữ nguyên, không tự gán revision vào quá khứ. Resume kiểm source/hash dữ liệu/split/siêu tham số; thay đổi thì dừng lỗi. Session có timestamp/repo commit riêng.

Lệnh ngoài notebook:

```bash
bash models/ilif/scripts/run_reproduce.sh 1 209 "$ECI_DRIVE_DIR/checkpoints/ilif/fold1/repro_w2_seed209" --stop-after-epoch 1
bash models/ilif/scripts/run_reproduce.sh 1 209 "$ECI_DRIVE_DIR/checkpoints/ilif/fold1/repro_w2_seed209" --resume
```

W2-TV2-03 sẽ tính existence từ raw test_best.jsonl:

```bash
python -m models.ilif.adapters.merge_labels /path/to/test_best.jsonl --output /path/to/metrics_recomputed.json
```

Không sửa upstream. Runner gọi nguyên train_epoch/test_epoch/valid_epoch, giữ sáu nhóm optimizer và scheduler của upstream. Khác biệt có chủ đích: chạy một fold, capture raw trước transfor3to2, checkpoint và timing; fold >1 chạy độc lập khác RNG khi chạy CV tuần tự.

## Kiểm chứng và trạng thái

Đã kiểm cú pháp Python 3.7, --help, shell; CPU torch 1.13.1+cpu kiểm resume model/optimizer/scheduler và ba RNG bằng mạng nhỏ có dropout: kết quả sau resume bằng từng tensor với chạy liên tục. Đối chiếu sáu optimizer groups với expression AST gốc; kiểm gold/pred lệch chiều khi gộp existence. Đây là kiểm cơ chế CPU, chưa xác nhận runner iLIF/PyG GPU. W2-TV2-01 chưa Done cho tới khi Colab đủ 30 epoch và artifact/run card thật được kiểm.

Code và notebook có AI hỗ trợ. Không tạo số F1 hoặc run card completed giả. Phần smoke Tuần 1 và các thay đổi cũ ở workspace chính được giữ nguyên.

Theo yêu cầu người dùng ngày 18/11/2026: không mở PR (kể cả draft) cho task thực nghiệm khi thực nghiệm chưa hoàn thành/kiểm chứng. PR #12 mở sớm đã đóng; tiếp tục làm việc trên nhánh này và chỉ mở PR khi có kết quả thật đạt yêu cầu.
