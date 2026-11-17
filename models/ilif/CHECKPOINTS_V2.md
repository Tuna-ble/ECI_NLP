# Checkpoint v2 — xác minh bằng Drive API

## Vì sao sửa

Run cũ đã lưu xong epoch 2 theo log và bắt đầu epoch 3, sau đó helper ghi INTERRUPTED ở khoảng 55%. Checkpoint từng nạp được trong runtime cũ nhưng không còn trên Drive/runtime mới. Mã cũ ghi/rename qua Drive mount rồi coi là an toàn; chưa có bằng chứng server đã nhận dữ liệu lớn. Chưa có DriveFS log chứng minh nguyên nhân duy nhất, nên không khẳng định chắc chắn vì sao file cũ biến mất. Đây là sửa lỗ hổng durability đã xác định trong code.

## Luồng mới

1. Model/optimizer/scheduler/RNG và best weights được ghi trên ổ local runtime, flush/fsync, rồi đóng thành archive không ghi đè snapshot cloud cũ.
2. Supervisor trong kernel Colab upload archive bằng Drive API resumable. Gọi API GET mới, so size và MD5 do Drive server tính với file local. SHA256 cũng được lưu để kiểm dữ liệu tải về.
3. Sau khi archive xác minh thành công, upload một receipt JSON mới và xác minh size/MD5 của receipt. Receipt chứa epoch, ID archive, hash, run card và metrics_best để tra cứu mà không tải archive lớn.
4. Chỉ sau bước 3 worker mới in **Epoch N DURABLE**. Local card/last.pt không được dùng làm bằng chứng cloud đã lưu. Upload lỗi thì worker dừng; receipt trước vẫn là mốc resume.
5. Resume dùng Drive API tìm receipt mới nhất hợp lệ, tải archive và kiểm cả MD5/SHA256 trước giải nén. Nếu snapshot mới hỏng/mất, thử snapshot trước; API/auth/network lỗi không bị coi như một run trắng để train lại âm thầm.
6. Giữ hai epoch đã xác nhận gần nhất. Chỉ sau commit mới xóa vĩnh viễn receipt/archive cũ hơn hai epoch, trong đúng thư mục run v2 do công cụ tạo. Không xóa run cũ hoặc dữ liệu khác; dùng xóa vĩnh viễn vì đưa archive lớn vào Trash không giải phóng quota. Snapshot upload xong nhưng receipt lỗi có thể để lại archive chưa commit; không dùng archive đó để resume.

Không sửa model/loss/split/seed hay upstream. Drive SDK và xác thực Google ở kernel Colab; env training Python 3.7 không cần thêm Google packages. Worker chỉ giao tiếp với supervisor tại localhost bằng khóa ngẫu nhiên dùng cho phiên; không nhận Google token trong command line.

## Chạy lại trên Colab

Run cũ `repro_w2_seed209` thiếu checkpoint nên không resume được bằng bản sửa. Giữ nguyên thư mục đó để truy vết; dùng notebook mới và run riêng `repro_w2_seed209_durable_v2` dưới thư mục kết quả Drive đã chốt.

1. Dùng runtime mới và notebook `colab_reproduce.ipynb` của nhánh `tv2/w2-ilif-repro` sau bản sửa. Ô 2 vẫn Git clone bằng token kín, không ZIP. Không sửa source khi đã có snapshot của run v2.
2. Chạy ba ô đầu như trước. Ô 4 thêm xác thực Google/Drive API bằng tài khoản có quyền ghi thư mục ECI_NLP_shared. GitHub token không phải Google credential và không dùng để upload Drive.

   Nếu xác thực báo `gcloud config unset compute/gce_metadata_read_timeout_sec` exit 1: kiểm stderr gcloud trước khi quy lỗi quyền Drive. Notebook cài Miniconda 3.7 vào PATH, nên supervisor ghim CLOUDSDK_PYTHON=sys.executable (Python kernel Colab) và kiểm gcloud --version trước auth. Đây là xử lý nguy cơ chọn nhầm interpreter; ảnh traceback chưa cung cấp stderr để xác nhận đó là nguyên nhân duy nhất. Không bỏ qua lỗi auth hoặc tắt kiểm checksum.
3. Trước training có probe nhỏ: upload, kiểm server checksum, download đọc lại rồi xóa probe. Chỉ chạy train nếu in `Drive API preflight upload/checksum/download: PASS`. Auth/quota/API lỗi thì dừng và xử lý trước.

   Bổ sung sau lỗi thực `403 storageQuotaExceeded`: API storageQuota phải đủ ngân sách cho ba snapshot trước khi chạy train, trừ dung lượng của tối đa hai snapshot đã xác nhận còn giữ. Probe 128 byte chỉ kiểm quyền/đường truyền, không chứng minh đủ chỗ cho archive khoảng 1,9 GB. Drive usage tính cả dịch vụ khác và Trash theo API; công cụ không tự xóa file người dùng để lấy chỗ.
4. Mặc định `CHECK_RESUME_FIRST=True`: train epoch 1, upload archive/receipt; chờ `DURABLE epoch 1` và `Confirmed cloud epoch: 1`. Ô 4 in link thư mục Drive chính xác.
5. Chạy lại ô 4 với CHECK_RESUME_FIRST vẫn True: nó phải tải/kiểm snapshot qua API và in `Restored confirmed epoch: 1`, không train thêm. Đây là kiểm readback độc lập với local run trước.
6. Đặt CHECK_RESUME_FIRST=False và chạy ô 4 để tiếp tục từ epoch 2. Sau khi runtime mất, làm lại bước cài/clone cùng source; công cụ phục hồi từ receipt, không dựa vào last.pt trên mount.

Chỉ chạy **một phiên training cho một thư mục run**. Không có distributed lock cho nhiều notebook chạy cùng run. Cần đủ vài GB Drive/local cho ba archive trong lúc upload snapshot mới trước khi xóa bản cũ; mỗi archive dự kiến khoảng 1,9 GB với model iLIF, cộng thêm log/predictions. Thực tế phải kiểm dung lượng; upload chậm/quota lỗi sẽ làm train dừng nhưng không thăng epoch chưa được xác nhận.

## Artifact và chấm kết quả

Trên Drive là `epochNNNN-<uuid>.tar` và `epochNNNN-<uuid>.receipt.json`, không có last.pt mutable làm mốc resume. Receipt có `run_card` và `metrics_best` để theo dõi; raw card/last.pt/best weights/predictions/log/split nằm trong archive. Sau khi khôi phục, `result['local_run']` là thư mục local đầy đủ để chạy `score_reproduce.py`. Chỉ chấm kết quả cuối từ receipt epoch 30 và card completed.

Không tự coi mất mạng là mất model: epoch đang train/upload có thể phải chạy lại từ receipt trước. Nếu nhận ngắt đúng sau receipt đã được ghi nhưng trước HTTP ACK, lần mở sau vẫn tìm thấy receipt và khôi phục epoch đó.

## Cứu epoch local khi upload bị hết quota

Không reset runtime hoặc chạy lại ô 4 ngay: nếu chưa có receipt, ô 4 sẽ tạo staging mới và train lại epoch 1. Giữ local_run hiện tại. Giải phóng quota bằng cách tự chọn dữ liệu không cần trong đúng tài khoản Google; không xóa pickle/log/kết quả dự án để giải phóng vài MB mà bỏ qua nhu cầu vài GB.

Cập nhật Git bằng ô 2 (giữ runtime), reload module supervisor, rồi gọi `retry_local_upload(local_run, folder_id, python)`. Hàm kiểm checkpoint bằng torch của env train trên CPU, so progress/best epoch và metric raw, kiểm quota cho một lần cứu, upload lại snapshot/receipt mà không train lại. Run card giữ lỗi trước trong upload_recovery. Nếu có receipt cloud cùng epoch hoặc mới hơn thì không upload trùng; dùng restore thông thường.

```python
import importlib
from models.ilif.scripts import colab_durable
importlib.reload(colab_durable)
receipt = colab_durable.retry_local_upload(
    local_run='/content/ilif_local_runs/session-rn62jfwy',
    folder_id='1hR7RxFcqdQ6nH0ET_pP2t3Kw2g66eqJw',
    python=os.environ['ILIF_PYTHON'],
)
run_durable = colab_durable.run
```

Hai ID/đường dẫn ở ví dụ là của log lỗi người dùng gửi, chỉ dùng nếu checkpoint local vẫn tồn tại. Chỉ chạy sau khi có đủ dung lượng; các run khác cần thay đúng local_run/folder_id. Sau DURABLE recovered epoch 1, ô 4 đặt CHECK_RESUME_FIRST=False để restore và tiếp tục. Chưa xác minh live retry sau lỗi quota cho tới khi có artifact thật.

## Kiểm thử và giới hạn

Đã kiểm CPU: upload bị ngắt, receipt bị ngắt, server checksum sai, restore sang thư mục local mới, snapshot mới hỏng fallback, retention giữ hai epoch, worker chỉ nhận ACK sau commit và khôi phục optimizer/scheduler/RNG qua archive. Các test dùng store giả lập, không đại diện cho kết quả GPU hay việc đã upload thành công lên Drive thật. SDK/API/xác thực live cần nghiệm thu trên Colab tại bước preflight và epoch 1; chưa mở PR.

Nguồn thiết kế: [Drive resumable uploads](https://developers.google.com/workspace/drive/api/guides/manage-uploads), [File size/MD5 metadata](https://developers.google.com/workspace/drive/api/reference/rest/v3/files), [Google samples: downloads](https://developers.google.com/workspace/drive/api/guides/manage-downloads). API xác nhận nội dung đã được server nhận; không hứa chống mọi lỗi tài khoản, quyền truy cập hoặc việc file bị xóa bên ngoài sau đó.
