# Nhật ký thay đổi và nguồn gốc của Dr.ECI

Phần triển khai của các tác giả được lưu tại `models/dreci/upstream/`. Mã dành riêng cho dự án phải nằm bên ngoài thư mục đó để có thể phân biệt bản sao mã nguồn gốc với các phần điều chỉnh của dự án và so sánh chúng bằng `git diff`.

| Tệp | Loại | Mô tả | Lý do | Commit |
|---|---|---|---|---|
| `models/dreci/upstream/**` | Nhập mã nguồn bên thứ ba | Đã nhập bản sao mã nguồn Dr.ECI được cung cấp mà không chỉnh sửa nội dung các tệp mã nguồn. Ba tệp dữ liệu có dung lượng lớn hơn 5 MB và bytecode Python được tạo tự động đã bị loại trừ; xem `SOURCE.md`. | Giữ riêng phần triển khai của các tác giả với những điều chỉnh của dự án và tránh commit các tệp có dung lượng quá lớn. | `06622a1` |
| `models/dreci/scripts/agent1/explorer_ds.py` | Điều chỉnh cho dự án | Lớp bao bọc DeepSeek/API và bộ nhớ đệm cho giai đoạn Explorer. | Đặt cấu hình API và phần thực thi dành riêng cho dự án bên ngoài mã nguồn gốc. | Worktree hiện tại; không thuộc commit nhập mã nguồn bên thứ ba |
| `models/dreci/scripts/agent2/choose.py` | Điều chỉnh cho dự án | Bước lọc/lựa chọn ở phía dự án. | Đặt quy trình xử lý dành riêng cho dự án bên ngoài mã nguồn gốc. | Worktree hiện tại; không thuộc commit nhập mã nguồn bên thứ ba |
| `models/dreci/scripts/agent2/mediator_ds.py` | Điều chỉnh cho dự án | Lớp bao bọc DeepSeek/API và bộ nhớ đệm cho giai đoạn Mediator. | Đặt cấu hình API và phần thực thi dành riêng cho dự án bên ngoài mã nguồn gốc. | Worktree hiện tại; không thuộc commit nhập mã nguồn bên thứ ba |
| `models/dreci/scripts/agent3/get_mediator.py` | Điều chỉnh cho dự án | Bước trích xuất và định dạng mediator ở phía dự án. | Đặt quy trình xử lý dành riêng cho dự án bên ngoài mã nguồn gốc. | Worktree hiện tại; không thuộc commit nhập mã nguồn bên thứ ba |
| `models/dreci/scripts/agent3/reasoner_ds.py` | Điều chỉnh cho dự án | Lớp bao bọc DeepSeek/API và bộ nhớ đệm cho giai đoạn Reasoner. | Đặt cấu hình API và phần thực thi dành riêng cho dự án bên ngoài mã nguồn gốc. | Worktree hiện tại; không thuộc commit nhập mã nguồn bên thứ ba |
| `models/dreci/scripts/agent1/prompt.py` | Bản sao prompt ở phía dự án | Tệp prompt có trong thư mục scripts hiện tại của dự án; bản sao trong thư mục vendor tại `upstream/agent1/prompt.py` vẫn là bản có thẩm quyền. | Giữ nguyên cây thư mục mã nguồn gốc đã nhập; xem xét/xóa riêng các bản sao ở phía dự án nếu chúng không còn cần thiết. | Worktree hiện tại; không thuộc commit nhập mã nguồn bên thứ ba |
| `models/dreci/scripts/agent2/prompt.py` | Bản sao prompt ở phía dự án | Tệp prompt có trong thư mục scripts hiện tại của dự án; bản sao trong thư mục vendor tại `upstream/agent2/prompt.py` vẫn là bản có thẩm quyền. | Giữ nguyên cây thư mục mã nguồn gốc đã nhập; xem xét/xóa riêng các bản sao ở phía dự án nếu chúng không còn cần thiết. | Worktree hiện tại; không thuộc commit nhập mã nguồn bên thứ ba |
| `models/dreci/scripts/agent3/prompt.py` | Bản sao prompt ở phía dự án | Tệp prompt có trong thư mục scripts hiện tại của dự án; bản sao trong thư mục vendor tại `upstream/agent3/prompt.py` vẫn là bản có thẩm quyền. | Giữ nguyên cây thư mục mã nguồn gốc đã nhập; xem xét/xóa riêng các bản sao ở phía dự án nếu chúng không còn cần thiết. | Worktree hiện tại; không thuộc commit nhập mã nguồn bên thứ ba |

## Chính sách chỉnh sửa mã nguồn gốc

Không có tệp mã nguồn nào của các tác giả bị cố ý chỉnh sửa trong `models/dreci/upstream/`. Nếu cần điều chỉnh trong tương lai, hãy triển khai trong `models/dreci/scripts/` hoặc một thư mục khác do dự án quản lý, đồng thời ghi lại chính xác tệp, loại thay đổi, lý do và commit tại đây.
