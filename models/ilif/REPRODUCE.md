# W2-TV2-01 — iLIF original ESC v0.9

**Kết quả đã kiểm ngày 19/11/2026:** run T4 hoàn thành 30 epoch, fold 1, seed 209; best theo dev là epoch 22. Existence F1 intra/inter/all = **64.00/39.76/46.79%**. [Run card](../../runs/ilif_repro_fold1.yaml), [evidence và cách chấm lại](../../runs/evidence/ilif_repro_fold1/README.md), [báo cáo W2-TV2-04](../../report/sections/reproduce_ilif.md). Không cần khởi chạy thêm để nghiệm thu fold 1 này.

Theo review TV1, đã chạy thêm dev inference CPU từ best epoch 22: existence F1 **48.87/29.06/33.36%**; aggregate nhạy chiều khớp dev GPU gốc. Xem phương pháp, khác biệt môi trường và raw dev evidence trong báo cáo. Đây là phép đo bổ sung, không resume hoặc train lại.

**Checkpoint v2:** dùng notebook mới và [CHECKPOINTS_V2.md](CHECKPOINTS_V2.md): local staging + Drive API xác minh archive/receipt, giữ hai epoch đã xác nhận. Run mới `repro_w2_seed209_durable_v2`; giữ run cũ thiếu .pt để truy vết. Không resume run cũ bằng bản code mới. Direct DriveFS checkpoints đã bị vô hiệu hóa trong runner.

Nhánh `tv2/w2-ilif-repro`. Dùng `colab_reproduce.ipynb`, không dùng ô training trong notebook smoke. Ba ô đầu cài env theo SETUP.md, ô thứ tư chuẩn bị dữ liệu và train đúng 30 epoch, fold 1, seed 209, batch 1, beta intra/inter 0.3/0.7 như README tác giả. Bộ pickle mặc định ba lớp được kiểm SHA256 trước mỗi run; KFold theo 233 tài liệu, dev riêng 25 tài liệu. Không phụ thuộc PR xuất cặp #11.

## Colab

1. Mở colab_reproduce.ipynb trên Colab, bật T4. Tạo GitHub fine-grained token chỉ cấp Contents: Read cho repo Tuna-ble/ECI_NLP; nếu tổ chức yêu cầu duyệt token, token phải được duyệt mới clone được.
2. Lưu token trong Colab Secrets (biểu tượng chìa khóa), tên `GITHUB_TOKEN`, bật quyền cho notebook; hoặc nhập token tại ô nhập kín của ô 2. Không gửi token qua chat, không dán vào code. Ô 2 clone nhánh này và in commit thật; lần chạy lại chỉ fast-forward source sạch, không ghi đè thay đổi. Thư mục source cũ từ ZIP thì bắt đầu runtime mới.
3. Ô 4 dùng run Drive API `checkpoints/ilif/fold1/repro_w2_seed209_durable_v2`, `CHECK_RESUME_FIRST=True`: dừng sau epoch 1 với scheduler vẫn thiết lập cho 30 epoch. Chỉ xác nhận an toàn khi có thông báo DURABLE từ Drive API.
4. Chạy lại ô 4 để kiểm tải/restore từ receipt epoch 1; sau đó đổi CHECK_RESUME_FIRST=False để tiếp tục đến 30. Không đổi source/cấu hình giữa hai lần.
5. Nếu Colab ngắt: chạy lại ba ô đầu trong phiên mới với cùng source/commit, mount cùng Drive; đặt CHECK_RESUME_FIRST=False rồi chạy ô 4. Không cập nhật code giữa một run: nếu nhánh có commit sửa source mới, cần giữ commit đã chạy để resume (runner dừng nếu source hash khác). Chỉ tiếp tục từ epoch đã ghi checkpoint; phần epoch bị ngắt sẽ chạy lại.

Thư mục kết quả chung hiện tại do người dùng chốt: https://drive.google.com/drive/folders/1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M?usp=sharing (tài khoản Drive mới, cập nhật 18/11/2026). Drive API dùng ROOT_FOLDER_ID này; ECI_DRIVE_DIR là đường dẫn mount để đọc dữ liệu/log, không tự chọn tài khoản upload. Các link artifact cũ vẫn giữ để truy vết. Đổi root không di chuyển file hay thay đích của supervisor đang chạy; chỉ áp dụng cho lần gọi tiếp theo, sau khi kiểm snapshot/receipt đã có ở root mới.

## Artifact và diễn giải

Trên Drive là archive bất biến và receipt xác nhận; mỗi archive chứa các file dưới đây. Khi resume, API tải và kiểm hash archive trước giải nén vào ổ local. Không dùng last.pt trên Drive mount để quyết định resume.

- `last.pt`: trạng thái model/optimizer/scheduler và RNG Python/NumPy/torch/CUDA ở cuối epoch, ghi trên ổ local với flush/fsync. Không resume từ best weights.
- `best_epochN.pt`: trọng số tại epoch có dev F1 upstream cao nhất; hòa chọn epoch sau, như upstream. Local giữ best hiện tại; cloud giữ hai snapshot đã xác nhận, mỗi snapshot có đủ last và best tương ứng. Cần đủ dung lượng cho snapshot mới trước khi xóa snapshot cloud cũ hơn hai epoch; xem CHECKPOINTS_V2.md.
- `test_epochN.jsonl` và `test_best.jsonl`: raw gold/pred 0/1/2, doc_id/node1/node2 trong pickle; chưa phải e1/e2 manifest của Tuần 3.
- `metrics_best.json`: cả existence độc lập lẫn metric nhạy chiều upstream của test, dev F1 chọn best. Không chọn best theo test hay đổi tiêu chí dev của tác giả.
- `split_documents.json`: ID và indices train/test thực tế, ID dev.
- `run.log`, `epochN.metrics.json`, `ilif_repro_fold1.yaml`: log, metric và run card. Thời gian train/infer/dev được tách; infer_min cộng mọi lượt test qua epoch, không phải chỉ một lượt best checkpoint. Status completed chỉ khi đủ 30 epoch.
- Git clone có .git nên run card ghi repo_commit thật; source_sha256/data_sha256 truy vết source và input thực. Những run ZIP cũ có repo_commit=null được giữ nguyên, không tự gán revision vào quá khứ. Resume kiểm source/hash dữ liệu/split/siêu tham số; thay đổi thì dừng lỗi. Session có timestamp/repo commit riêng.

Chạy qua ô 4 của notebook để supervisor quản lý xác thực/upload/restore. Shell runner là worker nội bộ, không gọi trực tiếp với output trên Drive mount.

W2-TV2-03 sẽ tính existence từ raw test_best.jsonl:

```bash
python -m models.ilif.adapters.merge_labels /path/to/test_best.jsonl --output /path/to/metrics_recomputed.json
```

Không sửa upstream. Runner gọi nguyên train_epoch/test_epoch/valid_epoch, giữ sáu nhóm optimizer và scheduler của upstream. Khác biệt có chủ đích: chạy một fold, capture raw trước transfor3to2, checkpoint và timing; fold >1 chạy độc lập khác RNG khi chạy CV tuần tự.

## Kiểm chứng và trạng thái

Đã kiểm cú pháp Python 3.7, --help, shell; CPU torch 1.13.1+cpu kiểm resume model/optimizer/scheduler và ba RNG bằng mạng nhỏ có dropout: kết quả sau resume bằng từng tensor với chạy liên tục. Đối chiếu sáu optimizer groups với expression AST gốc; kiểm gold/pred lệch chiều khi gộp existence. Sau run T4 thực, đã tải snapshot epoch 30, kiểm hash, chấm lại raw best predictions và đối chiếu candidate/gold cả 30 epoch với hai pickle ghim. Kiểm thực nghiệm đã hoàn tất; còn review/merge. Không có đối chứng GPU liên tục hay lần inference GPU độc lập từ checkpoint trong audit này.

Code và notebook có AI hỗ trợ. Không tạo số F1 hoặc run card completed giả. Phần smoke Tuần 1 và các thay đổi cũ ở workspace chính được giữ nguyên.

Theo yêu cầu người dùng ngày 18/11/2026: không mở PR (kể cả draft) cho task thực nghiệm khi thực nghiệm chưa hoàn thành/kiểm chứng. PR #12 mở sớm đã đóng; tiếp tục làm việc trên nhánh này và chỉ mở PR khi có kết quả thật đạt yêu cầu.
