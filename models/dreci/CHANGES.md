# Nhật ký thay đổi và nguồn gốc của Dr.ECI

## 1. Nguồn mã và nguyên tắc tổ chức

Mã nguồn Dr.ECI của tác giả được lưu tại `models/dreci/upstream/`. Các điều chỉnh phục vụ dự án được triển khai bên ngoài thư mục này, chủ yếu tại `models/dreci/scripts/`.

Việc tách riêng hai phần giúp giữ nguyên mã nguồn gốc, đồng thời cho phép đối chiếu các thay đổi của dự án với bản gốc.

## 2. Các thay đổi có khả năng ảnh hưởng kết quả thực nghiệm

Các thay đổi dưới đây cần được lưu ý khi so sánh kết quả của nhóm với kết quả trong paper Dr.ECI.

| Tệp | Loại | Mô tả thay đổi | Lý do và khả năng ảnh hưởng | Commit |
|---|---|---|---|---|
| `models/dreci/scripts/agent1/explorer_ds.py` | Điều chỉnh thuật toán và tích hợp LLM | Thay model `deepseek-chat` bằng Gemini thông qua cấu hình trong `.env`; thay `temperature=1` thành `temperature=0`; thay giới hạn chạy 2 mẫu của bản gốc bằng giới hạn mặc định 5 mẫu (`SMOKE_TEST_SIZE`); chuẩn hóa cú pháp đóng thẻ `<source event>` và `<target event>` trong văn bản đầu vào. | Model và temperature có thể làm thay đổi nội dung suy luận. Số mẫu làm thay đổi phạm vi thực nghiệm. Cú pháp thẻ sự kiện thay đổi nội dung prompt gửi đến LLM. | Worktree hiện tại; chưa commit |
| `models/dreci/scripts/agent2/mediator_ds.py` | Điều chỉnh thuật toán và tích hợp LLM | Thay model `deepseek-chat` bằng Gemini thông qua cấu hình trong `.env`; thay `temperature=1` thành `temperature=0`; thay giới hạn chạy 2 mẫu của bản gốc bằng giới hạn mặc định 5 mẫu (`SAMPLE_LIMIT`); nạp prompt từ `upstream/agent2/prompt.py`. | Model và temperature có thể làm thay đổi kết quả sinh mediator. Số mẫu làm thay đổi phạm vi thực nghiệm. Nội dung prompt được giữ nguyên so với bản gốc. | Worktree hiện tại; chưa commit |
| `models/dreci/scripts/agent3/reasoner_ds.py` | Điều chỉnh thuật toán và tích hợp LLM | Thay model `deepseek-chat` bằng Gemini thông qua cấu hình trong `.env`; thay `temperature=1` thành `temperature=0`; thay giới hạn chạy 2 mẫu của bản gốc bằng giới hạn mặc định 5 mẫu (`REASONER_LIMIT`); nạp prompt từ `upstream/agent3/prompt.py`; bổ sung kiểm tra cấu trúc dữ liệu và chỉ số sự kiện. | Model và temperature có thể làm thay đổi kết quả suy luận cuối cùng. Số mẫu làm thay đổi phạm vi thực nghiệm. Các kiểm tra bổ sung chủ yếu ảnh hưởng đến cách xử lý dữ liệu không hợp lệ. Nội dung prompt được giữ nguyên. | Worktree hiện tại; chưa commit |
| `models/dreci/scripts/agent2/choose.py` | Điều chỉnh logic lựa chọn | Thay cách nhận diện câu trả lời bằng so khớp chuỗi chính xác trong bản gốc bằng regex linh hoạt hơn. Regex mới chấp nhận khoảng trắng khác nhau, không phân biệt chữ hoa/chữ thường và lấy kết quả khớp cuối cùng trong phản hồi. Quy tắc lựa chọn vẫn dựa trên việc có ít nhất một câu trả lời `Yes`. | Có thể làm thay đổi số lượng mẫu được chọn nếu phản hồi của LLM không khớp chính xác định dạng mà bản gốc yêu cầu. | Worktree hiện tại; chưa commit |
| `models/dreci/scripts/agent3/get_mediator.py` | Sửa lỗi xử lý dữ liệu | Sửa cách kiểm tra marker khi trích xuất mediator. Bản gốc cộng độ dài marker vào kết quả `find()` trước khi kiểm tra, khiến điều kiện kiểm tra không phát hiện đúng trường hợp không tìm thấy marker. Bản sửa kiểm tra kết quả `find()` trước, bỏ qua khoảng trắng và xử lý trường hợp nội dung trích xuất rỗng hoặc không hợp lệ. | Có thể làm thay đổi kết quả trích xuất ở những mẫu mà bản gốc xử lý sai hoặc không tìm thấy mediator. Đây là sửa lỗi xử lý, không phải thay đổi chủ đích của phương pháp. | Worktree hiện tại; chưa commit |

## 3. Các thay đổi phục vụ tích hợp và vận hành

| Tệp | Loại | Mô tả thay đổi | Lý do | Commit |
|---|---|---|---|---|
| `models/dreci/scripts/agent1/explorer_ds.py` | Tích hợp hệ thống | Bổ sung đọc cấu hình API từ `.env`, sử dụng bộ nhớ đệm LLM, chuẩn hóa đường dẫn dữ liệu và kết quả theo thư mục dự án; bổ sung thống kê và xử lý lỗi. | Không phải thay đổi phương pháp Explorer; phục vụ cấu hình, tái sử dụng kết quả API và theo dõi quá trình chạy. | Worktree hiện tại; chưa commit |
| `models/dreci/scripts/agent2/mediator_ds.py` | Tích hợp hệ thống | Bổ sung đọc cấu hình API từ `.env`, sử dụng bộ nhớ đệm LLM, chuẩn hóa đường dẫn dữ liệu và kết quả; bổ sung thống kê và xử lý lỗi. | Giúp thống nhất cách cấu hình và vận hành Mediator với các agent còn lại. | Worktree hiện tại; chưa commit |
| `models/dreci/scripts/agent3/reasoner_ds.py` | Tích hợp hệ thống | Bổ sung đọc cấu hình API từ `.env`, sử dụng bộ nhớ đệm LLM, chuẩn hóa đường dẫn dữ liệu và kết quả; bổ sung thống kê và xử lý lỗi. | Giúp thống nhất cách cấu hình và vận hành Reasoner với các agent còn lại. | Worktree hiện tại; chưa commit |
| `common/llm_cache.py` | Module dùng chung | Bổ sung bộ nhớ đệm cho lời gọi LLM, lưu nội dung phản hồi, thông tin token và thời điểm gọi; sử dụng thư mục `api_cache/` bên trong `ECI_DRIVE_DIR`. | Tránh gọi API lặp lại với cùng đầu vào, giảm chi phí và hỗ trợ tái sử dụng kết quả khi chạy thử nghiệm. | Worktree hiện tại; chưa commit |
| `.env.example` | Cấu hình dự án | Bổ sung các biến cấu hình `LLM_API_KEY`, `LLM_MODEL_NAME`, `LLM_BASE_URL`, `LLM_PROVIDER` và `ECI_DRIVE_DIR`; để trống giá trị mẫu. | Hướng dẫn cấu hình môi trường mà không đưa thông tin xác thực vào mã nguồn. | Worktree hiện tại; chưa commit |

## 4. Quản lý prompt

Ba tệp prompt đặt trong thư mục dự án:

- `models/dreci/scripts/agent1/prompt.py`
- `models/dreci/scripts/agent2/prompt.py`
- `models/dreci/scripts/agent3/prompt.py`

Cập nhật 17/11/2026: 3 File prompt sẽ được chỉnh sửa với khung sườn không đổi, thay đổi về cách phản hồi để tránh LLM phản hồi không đúng định dạng. File prompt cũ không đáp ứng được yêu cầu đó, nội dung phản hồi không đồng nhất với nhau.
## 5. Chính sách chỉnh sửa mã nguồn gốc

Không chỉnh sửa trực tiếp mã nguồn của tác giả trong `models/dreci/upstream/`.

Mọi thay đổi phục vụ dự án phải được triển khai bên ngoài thư mục này. Các thay đổi có khả năng ảnh hưởng kết quả thực nghiệm cần được ghi rõ tệp, nội dung thay đổi và lý do để thuận tiện đối chiếu với phương pháp và kết quả trong paper.

Thông tin repository, commit nguồn và các dữ liệu bị loại khỏi Git được ghi trong `models/dreci/SOURCE.md`.

## 6. W2-TV3-04 — Vanilla and CoT prompts

| File | Baseline | Source | Modification |
|---|---|---|---|
| `models/baselines/llm_prompting/prompts/vanilla.txt` | Vanilla | `models/dreci/upstream/baseline/prompt_causal_baseline.py:3-5` | Copied verbatim |
| `models/baselines/llm_prompting/prompts/cot.txt` | CoT | `models/dreci/upstream/baseline/prompt_causal_baseline.py:8-10` | Copied verbatim |

Tạm thời không sửa gì các file prompt này. Nếu có thay đổi trong các tuần tiếp theo, sẽ được thông báo trong file này.