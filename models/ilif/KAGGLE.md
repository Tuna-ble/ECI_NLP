# Chạy iLIF manifest trên Kaggle

Dùng `models/ilif/kaggle_manifest.ipynb` của nhánh `tv2/w3-ilif-benchmark`.
Notebook mặc định tiếp tục epoch đã được Colab xác nhận trên Drive TV2 hiện tại:
https://drive.google.com/drive/folders/1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M

## 1. Chuẩn bị quyền Drive một lần trên máy cá nhân

Kaggle không có `google.colab.auth` hoặc Drive mount. Notebook dùng OAuth của tài
khoản Google có quyền ghi folder TV2; thông tin refresh nằm trong Kaggle Secrets.

1. Trong Google Cloud Console, tạo/chọn project, bật Google Drive API và cấu hình
   OAuth consent screen. Nếu ứng dụng External đang Testing, thêm tài khoản Google
   sẽ dùng vào Test users. Tạo OAuth client loại **Desktop app**, tải client JSON
   về máy cá nhân. Không commit file này.
2. Từ bản clone repo có nhánh benchmark trên máy cá nhân có trình duyệt, chạy:

   ```bash
   python3 -m models.ilif.scripts.authorize_kaggle_drive --client-json /duong/dan/desktop-client.json
   ```

   Trình duyệt mở trang Google. Chọn đúng tài khoản có quyền ghi Drive TV2 và cấp
   quyền Drive. Helper dùng localhost callback, PKCE và `state`; không in token.
   File kết quả mặc định là `~/.config/eci-nlp/kaggle-drive-oauth.json`, quyền `0600`.
   Nếu cần cấp lại, chỉ định `--output` là một đường dẫn riêng mới ngoài repo.
3. Trong Kaggle notebook, mở **Add-ons → Secrets** và tạo:
   - `GITHUB_TOKEN`: token GitHub chỉ cần quyền đọc nội dung repo private `Tuna-ble/ECI_NLP`.
   - `GOOGLE_DRIVE_OAUTH_JSON`: toàn bộ nội dung file JSON kết quả của helper,
     có `type: authorized_user` và `refresh_token`; không phải client JSON tải ban đầu.
   Bật quyền truy cập của notebook cho cả hai Secrets.

Không gửi token/JSON qua chat, không đưa vào code/output/dataset Kaggle. Secret
Drive cấp quyền truy cập Drive theo scope đã duyệt; chỉ bật cho notebook tin cậy.
OAuth External ở trạng thái Testing có thể hết refresh token sau 7 ngày khi dùng
scope Drive; nếu refresh thất bại, cấp lại bằng helper và thay giá trị Secret.
Không dùng service-account key thay cho OAuth của tài khoản cá nhân.

Tài liệu chính thức:
[Desktop OAuth, loopback, PKCE và offline access](https://developers.google.com/identity/protocols/oauth2/native-app),
[thời hạn refresh token](https://developers.google.com/identity/protocols/oauth2#expiration),
[Kaggle Secrets API](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

## 2. Chạy notebook

Import/upload **file notebook** `kaggle_manifest.ipynb` vào Kaggle (source chương
trình vẫn clone từ Git private, không upload ZIP). Bật Internet và GPU trong
Settings, sau đó chạy từ trên xuống:

1. Clone Git private bằng Secret; output in nhánh và commit đang dùng.
2. Cài Python 3.7 / torch 1.13.1+cu117 / PyG theo môi trường iLIF đã pin; kiểm CUDA.
3. Sinh features v0.9 và manifest hiện tại, kiểm gate 70.579 pairs và 261 khác biệt
   nhãn đã biết, rồi tự chạy các fold trong `FOLDS` lần lượt trên GPU 0.

**Dừng Colab trước khi chạy ô 3** để tránh hai runtime ghi vào cùng run/fold.
Mặc định:

```python
FOLDS = [1, 2, 3, 4, 5]
RUN_NAME = 'manifest_v10_seed209'  # cùng tên run Colab
CONTINUE_COLAB = True
```

Fold đầu phải có checkpoint đã xác nhận; nếu không tìm thấy folder, receipt hoặc
không restore được snapshot hợp lệ, luồng sẽ dừng thay vì âm thầm train từ epoch 0.
Fold đủ 30 epoch bỏ qua train; fold dở tiếp tục từ epoch đã ACK + 1. Sau đó các fold
chưa bắt đầu được chạy mới trong cùng run name. Chọn `FOLDS=[2]` nếu chỉ muốn tiếp
tục fold 2 đã có checkpoint.

Log khi tiếp tục cần có:

```text
Continue existing run: https://drive.google.com/drive/folders/...
Restored epoch: N | local run: ...
Continuing confirmed epoch N: Colab / ... -> Kaggle / ...
```

Worker gốc kiểm dữ liệu, semantic features, source train, split, hyperparameters
và môi trường giống checkpoint. Adapter chỉ chấp nhận thay đổi tên GPU trong
identity được load vào bộ nhớ; không sửa file checkpoint gốc. Trạng thái model,
optimizer, scheduler và cả Python/NumPy/torch/CUDA RNG được phục hồi. Yêu cầu đúng
một GPU visible (`CUDA_VISIBLE_DEVICES=0`) và một CUDA RNG state trong checkpoint.
Đổi GPU có thể dẫn đến sai khác số học so với tiếp tục trên Colab, không cam kết
kết quả trùng từng bit. Card/session ghi platform/GPU mới, epoch/platform/GPU
nguồn và hash adapter chuyển phiên. Nếu kiểm tra identity khác thất bại, luồng
dừng; không bỏ các kiểm tra đó.

Source/env/features tạm ở `/tmp`; log và local staging ở `/kaggle/working`.
Checkpoint tiếp tục ghi qua Drive API vào folder run Colab hiện có:

```text
TV2/checkpoints/ilif/manifest/fold<k>/manifest_v10_seed209/
```

Mỗi epoch upload archive + receipt, kiểm checksum/size/readback trước khi xác nhận
DURABLE; giữ hai epoch đã xác nhận gần nhất theo cơ chế run hiện tại. Epoch cuối
có dự đoán test và metrics. Code train, split, nhãn và evaluation giữ nguyên.
Folder `kaggle_manifest_v10_seed209` từ bản notebook trước không bị di chuyển/xóa
và không dùng để tiếp tục checkpoint Colab.

Lưu ý khi đổi OAuth client từ Colab sang Kaggle: Drive `appProperties` chỉ hiển
thị cho ứng dụng đã ghi chúng ([tài liệu Google](https://developers.google.com/workspace/drive/api/guides/properties)).
Adapter Kaggle tìm receipt theo đúng mẫu `epochNNNN-<32 hex>.receipt.json` trong
chính folder run, sau đó vẫn kiểm parent/kind/epoch, nội dung receipt và checksum
MD5/size/SHA256 của archive bằng verifier gốc. Không sửa metadata trên Drive.
Các snapshot Colab không có private tags của OAuth client hiện tại được giữ
nguyên khi prune; chỉ snapshot do OAuth client hiện tại ghi được dọn theo cơ chế
giữ hai epoch. Vì vậy run chuyển nền tảng có thể còn nhiều hơn hai snapshot.


Nếu chủ động chạy một thực nghiệm mới độc lập, dùng `CONTINUE_COLAB=False` và
`RUN_NAME='kaggle_manifest_v10_seed209'`. Chế độ này train/resume run Kaggle riêng,
không tiếp tục epoch Colab. Không dùng nó cho yêu cầu chuyển run đang dở.

## 3. Khi phiên Kaggle kết thúc

Mở phiên mới và chạy lại notebook với cùng cấu hình/run name. Fold đủ 30 epoch
được kiểm và bỏ qua train; fold dở tiếp tục từ epoch cuối đã ACK trên Drive.
Epoch đang chạy nhưng chưa ACK phải chạy lại. `CHECK_RESUME_FIRST=True` không
chặn ở epoch 1: preflight được xác nhận xong sẽ tự tiếp tục. Hàng đợi dừng khi một
fold lỗi hoặc chưa đủ 30 epoch, không tự mở runtime Kaggle mới.

Trong cùng phiên, nếu restore đã thành công nhưng bị tải lại/giới hạn Drive,
`VERIFIED_LOCAL_RUNS` cho phép dùng đúng local path đã in từ lần restore thành
công. Phiên mới để `{}`; không trỏ vào thư mục tải dở.

Ngày 25/11/2026 đã kiểm chứng artifact của đủ 5 fold: fold 1 Colab T4,
fold 2 chuyển Colab T4 sang Kaggle T4, fold 3–5 Kaggle T4. Mỗi fold đủ 30 epoch,
archive SHA256/MD5/size khớp receipt; raw probabilities/contract/metrics/split
được kiểm lại trên CPU. Kết quả và lệnh tái kiểm: `WEEK3.md` và
`report/tables/ilif_manifest.md`. Chuyển sang GPU khác T4 mới được kiểm bằng
mock/local tests, không tuyên bố có thực nghiệm trên GPU khác. Không mở PR thực
nghiệm mới trước khi đủ kết quả và validator pass.

## W3-TV2-07: reproduce original exist/ fold 1

Dùng `kaggle_reproduce_exist.ipynb` trong checkout `ECI_NLP-ilif-exist`.
Commit/push source task trước khi chạy; notebook mặc định clone nhánh
`tv2/w3-ilif-repro-exist` (đổi `SOURCE_BRANCH` nếu dùng nhánh khác).
Secrets giống phần 1 ở trên. Bật Internet và T4×2; notebook chỉ dùng GPU 0 để
không đổi thiết lập reproduce. Không dùng notebook manifest cho thí nghiệm này.

Chạy lần lượt các ô 1–4. Ô 3 tải riêng default và exist/ từ commit tác giả đã ghim,
kiểm hash, KFold seed 209 và tập cặp/nhãn. Split không trùng thì dừng báo TV4;
không ánh xạ lại chỉ số. Ô 4 mặc định dừng sau epoch 1 đã DURABLE; đổi
`CHECK_RESUME_FIRST=False` rồi chạy lại để train đủ 30 epoch. Khi mất phiên, chạy
lại cùng source và run name `repro_exist_fold1_seed209` để restore từ Drive TV2.

Ô 5 chấm bằng scorer độc lập, kiểm existence bằng metric upstream, xuất evidence
và card đúng tên vào `/kaggle/working/ilif_repro_exist_fold1/`. Snapshot Drive chứa
last/best checkpoint; tên card nội bộ vẫn là `ilif_repro_fold1.yaml` để tương thích
supervisor. Chỉ điền bảng báo cáo sau khi đủ 30 epoch và kiểm chứng kết quả.

## W3-TV2-06 — chạy liền fold 2–5, không dừng ở epoch 1

Source: nhánh `tv2/w3-ilif-repro-folds` (kế thừa code task 07 khi PR #37 chưa merge).
Hai notebook:

- `kaggle_reproduce_exist_folds2_5.ipynb`: bộ tác giả `data/database/exist/`,
  `--no_of_classes 2`, kết quả Existence chính của task 06. Ưu tiên chạy trước.
- `kaggle_reproduce_direction_folds2_5.ipynb`: bộ mặc định ba lớp, kết quả Direction;
  phần tùy chọn khi còn GPU. Existence gộp từ run này chỉ để tham khảo.

Bật Internet, T4×2 và hai Secrets giống task 07. Chạy tất cả ô từ trên xuống.
`FOLDS=[2,3,4,5]`; không có `CHECK_RESUME_FIRST`, không dừng ở epoch 1.
Mỗi fold chạy 30 epoch trên GPU 0 như mã gốc, chấm bằng scorer độc lập và xuất
text evidence ngay, rồi mới chạy fold tiếp theo. Không sửa upstream.

Vẫn có checkpoint/receipt Drive mỗi epoch, giữ hai snapshot đã xác nhận gần nhất.
Khi mất phiên: chạy lại **cùng source/nhánh**, giữ nguyên tên run; supervisor tự
restore và tiếp tục. Fold đủ 30 epoch được bỏ qua train, chấm/xuất lại rồi chuyển
fold kế. Không chạy hai runtime ghi cùng variant/fold. Các fold độc lập nên RNG
khác CV tuần tự của tác giả, như ghi chú reproduce fold 1; không sửa RNG để ép khớp.

Folder riêng trong Drive TV2:
`checkpoints/ilif/fold<k>/repro_exist_fold<k>_seed209/` hoặc
`checkpoints/ilif/fold<k>/repro_direction_fold<k>_seed209/`.
Không ghi vào run fold 1. Native KFold có 47 test ở fold 1–3, 46 ở fold 4–5;
train tương ứng 186 hoặc 187 tài liệu, dev luôn 25. Exist kiểm lại gate fold 1
và so split mỗi fold với bộ mặc định trước train, không ánh xạ lại tài liệu.

Ngưỡng 3 giờ/fold được kiểm bởi supervisor. Khi resume, thời gian train/dev/test
đã ghi được trừ khỏi hạn; thời gian phiên mới tính cả upload/checkpoint nên ngưỡng
này có thể dừng sớm hơn mốc 3 giờ thuần GPU. Khi vượt, dừng queue và báo TV4;
checkpoint đã xác nhận gần nhất vẫn có thể phục hồi, không tự bỏ qua hạn rồi chạy tiếp.

Kết quả tải từ `/kaggle/working/ilif_reproduce_results/<exist|default>/runs/`:
card đúng tên và `evidence/ilif_repro_exist_fold<k>/` (exist) hoặc
`evidence/ilif_repro_fold<k>/` (direction). Card local có thể là bản sau ACK;
card gốc trong archive/receipt Drive là nguồn cho full audit như task 07.
Có `epoch_metrics.json` và 30 file metric để phân tích checkpoint theo dev so với
best test (chỉ chẩn đoán). Không dùng epoch chọn trên test làm kết quả chính.
Chỉ tổng hợp trung bình ± độ lệch chuẩn 5 fold khi đã tải và kiểm chứng đủ artifact;
không gọi trung bình F1 từng fold là micro. Chưa có kết quả fold 2–5 trong Git.
PR task 06 chỉ mở sau khi task 07 merge và thực nghiệm 06 đủ kết quả kiểm chứng.
