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

## 4. Quản lý prompt và điều chỉnh định dạng phản hồi của Dr.ECI

Ngày 17/11/2026, các prompt và thành phần xử lý phản hồi của Dr.ECI được điều chỉnh nhằm tăng tính nhất quán của đầu ra giữa các agent, đồng thời giúp hệ thống trích xuất và xử lý kết quả ổn định hơn. Các thay đổi được thực hiện ngoài thư mục `upstream/` để giữ nguyên mã nguồn gốc của tác giả và thuận tiện đối chiếu.

Các điều chỉnh được chia thành thay đổi nội dung prompt và thay đổi logic xử lý phản hồi. Việc thay đổi định dạng đầu ra có thể ảnh hưởng đến kết quả thực nghiệm do cách hệ thống diễn giải câu trả lời từ LLM thay đổi.

### 4.1. Explorer

| Nội dung | Chi tiết |
|---|---|
| Tệp | `models/dreci/scripts/agent1/prompt_explorer.py` |
| Thay đổi so với upstream | Điều chỉnh prompt `vanilla_formal` so với phiên bản gốc. |
| Lý do | Chuẩn hóa cách trình bày phản hồi để các bước xử lý tiếp theo có thể sử dụng kết quả nhất quán hơn. |
| Ảnh hưởng | Có thể ảnh hưởng đến cách Explorer biểu diễn thông tin và nội dung được sử dụng ở các bước tiếp theo. |
| Tỷ lệ lỗi định dạng trước/sau | Chưa có số liệu đo đối chứng. |
| Giữ nguyên prompt framing | Giữ phần lớn nhiệm vụ xác định các entities liên quan đến hai sự kiện. Subquestion 4 được viết lại để yêu cầu liệt kê entities ở câu trả lời cuối, đồng thời bổ sung final output format `{"Mediator": [...]}` hoặc `{"Mediator": []}`. Đây là thay đổi cả hướng dẫn nhiệm vụ ở Subquestion 4 và định dạng đầu ra, không chỉ thay đổi cách trình bày JSON. |

### 4.2. Mediator

| Nội dung | Chi tiết |
|---|---|
| Tệp | `models/dreci/scripts/agent2/prompt_mediator.py` |
| Thay đổi so với upstream | Điều chỉnh Subquestion 4 và `mediator_formal`; định dạng đầu ra được chuyển sang cấu trúc `{"Mediator": [...]}`. |
| Lý do | Chuẩn hóa đầu ra mediator thành cấu trúc rõ ràng, thuận tiện cho bước trích xuất và xử lý mediator ở các agent tiếp theo. |
| Ảnh hưởng | Có thể ảnh hưởng đến cách Mediator trình bày các mediator được xác định và cách chúng được trích xuất từ phản hồi. |
| Tỷ lệ lỗi định dạng trước/sau | Chưa có số liệu đo đối chứng. |
| Giữ nguyên prompt framing | Cần đối chiếu diff với upstream để xác nhận framing và nội dung nhiệm vụ có được giữ nguyên hay không; thay đổi định dạng không đồng nghĩa với việc toàn bộ nội dung prompt được giữ nguyên. |

### 4.3. Reasoner

| Nội dung | Chi tiết |
|---|---|
| Tệp | `models/dreci/scripts/agent3/prompt_resoner.py` |
| Thay đổi so với upstream | Điều chỉnh cách biểu diễn kết quả đánh giá rule theo `Met`/`Not met`; bổ sung JSON cuối cùng có cấu trúc `{"Answer": ..., "Rules": [...]}`. |
| Lý do | Giúp kết quả đánh giá các rule và câu trả lời cuối cùng được biểu diễn theo định dạng nhất quán, hỗ trợ các bước xử lý và đánh giá kết quả. |
| Ảnh hưởng | Thay đổi định dạng đầu ra của Reasoner; có thể ảnh hưởng đến cách trích xuất câu trả lời, đánh giá rule và cách các script downstream diễn giải kết quả. |
| Tỷ lệ lỗi định dạng trước/sau | Chưa có số liệu đo đối chứng. |
| Giữ nguyên prompt framing | Giữ nguyên 8 rule đánh giá quan hệ nhân quả và nội dung cốt lõi của các rule. Thay đổi hướng dẫn trả lời từng rule từ JSON/No sang `Met`/`Not met` kèm lý do ngắn; bổ sung cấu trúc final output JSON gồm `Answer` và `Rules`. |
### 4.4. Choose — xử lý câu trả lời

| Nội dung | Chi tiết |
|---|---|
| Tệp | `models/dreci/scripts/agent2/choose.py` |
| Thay đổi so với upstream | Mở rộng regex nhận diện câu trả lời, cho phép xử lý linh hoạt hơn các biến thể định dạng phản hồi thay vì phụ thuộc hoàn toàn vào chuỗi khớp chính xác. |
| Lý do | Giảm khả năng phản hồi của LLM không được nhận diện do khác biệt về khoảng trắng, cách trình bày hoặc định dạng câu trả lời. |
| Ảnh hưởng | Có thể làm thay đổi số mẫu được chọn khi các phản hồi trước đây không được nhận diện bởi logic cũ nhưng được nhận diện bởi logic mới. |
| Tỷ lệ lỗi định dạng trước/sau | Chưa có số liệu đo đối chứng. |
| Giữ nguyên prompt framing | Không thay đổi prompt framing trong tệp này; thay đổi nằm ở logic xử lý phản hồi. |

### 4.5. Get Mediator — trích xuất mediator

| Nội dung | Chi tiết |
|---|---|
| Tệp | `models/dreci/scripts/agent3/get_mediator.py` |
| Thay đổi so với upstream | Điều chỉnh cách xác định marker và trích xuất nội dung mediator từ phản hồi; kiểm tra trường hợp không tìm thấy marker, bỏ qua khoảng trắng và xử lý nội dung trích xuất rỗng hoặc không hợp lệ. |
| Lý do | Khắc phục lỗi xử lý khi xác định vị trí marker và tăng độ ổn định của quá trình trích xuất mediator. |
| Ảnh hưởng | Có thể thay đổi kết quả trích xuất ở các mẫu mà cách xử lý trước đó xác định sai marker hoặc không xử lý đúng nội dung phản hồi. |
| Tỷ lệ lỗi định dạng trước/sau | Chưa có số liệu đo đối chứng. |
| Giữ nguyên prompt framing | Không thay đổi prompt framing trong tệp này; thay đổi nằm ở logic xử lý và trích xuất dữ liệu. |

### 4.6. Đánh giá và giới hạn của các thay đổi

Các điều chỉnh trên nhằm cải thiện tính nhất quán của định dạng đầu ra và độ ổn định của quá trình xử lý phản hồi giữa các agent. Tuy nhiên, các thay đổi đối với prompt của Explorer, Mediator và Reasoner có khả năng ảnh hưởng đến nội dung đầu ra của LLM, do đó không được xem mặc định là các thay đổi thuần túy về định dạng hoặc không ảnh hưởng đến phương pháp.

Hiện tại, chưa có bộ đo đối chứng thống nhất để định lượng tỷ lệ lỗi định dạng trước và sau các thay đổi. Vì vậy, ảnh hưởng của các điều chỉnh được mô tả ở mức thay đổi trong prompt, định dạng đầu ra và logic xử lý; chưa đưa ra kết luận định lượng về mức cải thiện.

Các prompt đã điều chỉnh và logic xử lý tương ứng được lưu ngoài `models/dreci/upstream/`. Mã nguồn gốc được giữ lại để phục vụ đối chiếu và tái lập các thay đổi của dự án.
## 5. Chính sách chỉnh sửa mã nguồn gốc

Không chỉnh sửa trực tiếp mã nguồn của tác giả trong `models/dreci/upstream/`.

Mọi thay đổi phục vụ dự án phải được triển khai bên ngoài thư mục này. Các thay đổi có khả năng ảnh hưởng kết quả thực nghiệm cần được ghi rõ tệp, nội dung thay đổi và lý do để thuận tiện đối chiếu với phương pháp và kết quả trong paper.

Thông tin repository, commit nguồn và các dữ liệu bị loại khỏi Git được ghi trong `models/dreci/SOURCE.md`.

## 6. W2-TV3-04 — Vanilla and CoT prompts

| File | Baseline | Source | Modification |
|---|---|---|---|
| `models/baselines/llm_prompting/prompts/vanilla.txt` | Vanilla | `models/dreci/upstream/baseline/prompt_causal_baseline.py:3-5` | Copied verbatim |
| `models/baselines/llm_prompting/prompts/cot.txt` | CoT | `models/dreci/upstream/baseline/prompt_causal_baseline.py:8-10` | Copied verbatim |

Các prompt câu hỏi trong `vanilla.txt` và `cot.txt` được giữ nguyên văn
so với upstream. Tuy nhiên, đây chưa phải toàn bộ nội dung gửi đến model,
vì upstream còn thực hiện ghép ngữ cảnh và xử lý đầu ra như sau:

- **Vanilla:** Theo `models/dreci/upstream/baseline/palm2_baseline.py:72-84`,
  upstream ghép nội dung văn bản (`Text`), sự kiện nguồn (`Source`),
  sự kiện đích (`Target`) và câu hỏi từ prompt Vanilla thành đầu vào cho model.

- **CoT:** Sử dụng ngữ cảnh văn bản, Source, Target và câu hỏi CoT.
  Sau lời gọi API đầu tiên, upstream tiếp tục gọi API lần thứ hai với
  prompt `formal` để lấy câu trả lời cuối cùng.

- **Prompt formal:** Được định nghĩa tại
  `models/dreci/upstream/baseline/prompt_causal_baseline.py:119`.
  Prompt yêu cầu model trả lời theo định dạng JSON với trường `Answer`,
  nhận giá trị `Yes` hoặc `No`.

- **Ngân sách API:** Vanilla cần 1 lời gọi API cho mỗi cặp.
  CoT cần 2 lời gọi API cho mỗi cặp do có bước lấy câu trả lời cuối
  bằng prompt `formal`.

Khi tái lập Vanilla và CoT, cần giữ cả cách ghép ngữ cảnh và quy trình
gọi API của upstream, không chỉ sử dụng nội dung trong các file prompt.