# Ước tính ngân sách API — W1-TV3-04

**Ngày lập:** 14/11/2026  
**Phạm vi:** Dr.ECI, Vanilla và CoT  
**Đơn vị tiền tệ:** USD  
**Trạng thái:** Ước tính dựa trên lần chạy thực nghiệm 5 cặp; cần cập nhật khi có manifest ESC v1.5 của TV4.

## 1. Kết luận về nhà cung cấp thực nghiệm

**Dr.ECI trong lần chạy thực nghiệm của nhóm đang sử dụng Gemini API, không phải DeepSeek API.** Việc đổi nhà cung cấp đã được nhóm/TV4 chấp thuận ngày 16/11 với các điều kiện trên.  
**Dr.ECI trong lần chạy thực nghiệm của nhóm đang sử dụng Gemini API, không phải DeepSeek API.** Nhóm lựa chọn Gemini vì hiện tại có thể sử dụng miễn phí trong hạn mức Free Tier. Đây là lựa chọn nhằm hạn chế chi phí trong giai đoạn phát triển và thử nghiệm, chưa phải quyết định sử dụng lâu dài.

Nhóm chưa muốn chuyển sang model trả phí ở thời điểm hiện tại vì việc chạy thử, điều chỉnh prompt và thực nghiệm trên quy mô lớn có thể phát sinh chi phí API đáng kể.


Vì vậy:
- **Gemini** là nhà cung cấp đang dùng trong thực nghiệm, tận dụng hạn mức Free Tier để hạn chế chi phí.
- **DeepSeek** là phương án có thể cân nhắc thay thế nếu nhóm cần thay đổi nhà cung cấp hoặc tối ưu chi phí trong các lần chạy tiếp theo.
- Các ước tính chi phí Gemini trong tài liệu chỉ mang tính tham khảo theo đơn giá công khai, không đồng nghĩa với việc nhóm đã phát sinh khoản chi tương ứng.
- Không được ghi rằng lần chạy thực nghiệm Dr.ECI đã sử dụng DeepSeek.


## 2. Số liệu đầu vào từ W1-TV3-03

Sử dụng **lần chạy thứ nhất** (gọi API thật) trên 5 cặp. Không dùng lần chạy thứ hai để tính token trung bình vì lần hai đọc cache, không phát sinh API request/token mới.

| Chỉ số | Tổng 5 cặp | Trung bình mỗi cặp |
|---|---:|---:|
| API calls | 25 | 5 |
| Input tokens | 12.280 | 2.456 |
| Output tokens | 4.876 | 975,2 |
| Tổng tokens | 17.156 | 3.431,2 |

Số lời gọi trung bình là 5 request/cặp theo cách đếm request thực tế trong log: Explorer 3, Mediator 1 và Reasoner 1. Đây là **số request API**, không phải số agent. Choose và Get Mediator là các bước offline.

Lần chạy thứ hai:
- 25 cache hits;
- 0 API calls;
- 0 input/output tokens phát sinh từ API trong lần chạy đó.

## 3. Đơn giá dùng để ước tính

### 3.1 Gemini — nhà cung cấp thực nghiệm

Dùng **Gemini 3.5 Flash-Lite, Standard paid tier** làm mốc giá tham chiếu:

| Loại token | Đơn giá / 1 triệu tokens |
|---|---:|
| Input | $0,30 |
| Output | $2,50 |

Nguồn giá chính thức: https://ai.google.dev/gemini-api/docs/pricing

**Lưu ý về model:** bảng giá trên là mốc tham chiếu Gemini 3.5 Flash. Nếu model ID thực tế trong `.env`/log của nhóm khác (ví dụ Flash-Lite hoặc model preview), cần thay đơn giá theo đúng model ID trước khi chốt ngân sách. Không đưa API key vào tài liệu.  
**Lưu ý:** Giá Gemini là giá tham chiếu của Standard paid tier; lần chạy thực tế đang tận dụng Free Tier. Không lấy giá paid tier để khẳng định chi phí thực tế đã phát sinh.  
Giữ **DeepSeek** trong bảng so sánh như phương án thay thế tiềm năng, nhưng không ghi là provider đã được nhóm sử dụng.
**Cấu hình Thinking:** Pipeline hiện sử dụng lời gọi Gemini API thông thường thông qua OpenAI-compatible endpoint, chưa thiết lập tham số điều khiển Thinking riêng như `thinking_budget` hoặc `thinking_level`. Nhóm giữ cấu hình mặc định để tránh thay đổi hành vi và mức tiêu thụ token khi chưa có đánh giá thực nghiệm.  
**Theo dõi token Thinking:** Code hiện lấy `prompt_tokens` và `completion_tokens` từ trường `response.usage`. Chưa xác minh được cách Gemini tính và báo cáo thought tokens qua endpoint tương thích OpenAI. Vì vậy, số liệu token hiện tại được xem là số liệu usage do API trả về, chưa khẳng định đã phản ánh riêng toàn bộ token suy luận nội bộ.   
**Định hướng tiếp theo:** Nếu nhóm có nhu cầu sử dụng chế độ Thinking, cấu hình Thinking sẽ được bổ sung sau khi thống nhất model, mức độ suy luận và đánh giá tác động đến chất lượng cũng như chi phí API. 
### 3.2 DeepSeek — phương án đối chiếu, không phải nhà cung cấp thực nghiệm

Dùng **deepseek-flash**, giá off-peak:

| Loại token | Đơn giá / 1 triệu tokens |
|---|---:|
| Input, cache miss | $0,15 |
| Input, cache hit | $0,003 |
| Output | $0,60 |

Giá peak của deepseek-flash lần lượt là $0,30/1M input cache miss, $0,006/1M input cache hit và $1,20/1M output. Để so sánh công bằng, phép tính chính bên dưới giả định input là cache miss; không tính thêm cache storage hoặc Search/Fetch.

Nguồn giá chính thức: https://api-docs.deepseek.com/quick_start/pricing/

## 4. Công thức

Với giá tính theo USD/1 triệu tokens:

\[
C = \frac{N \times (T_{in}\times P_{in} + T_{out}\times P_{out})}{1.000.000}
\]

Trong đó:
- \(N\): số cặp cần xử lý;
- \(T_{in}\): input tokens trung bình/cặp;
- \(T_{out}\): output tokens trung bình/cặp;
- \(P_{in}, P_{out}\): đơn giá input/output trên 1 triệu tokens.

## 5. Chi phí Dr.ECI theo số liệu thực nghiệm

Token trung bình mỗi cặp: 2.456 input và 975,2 output.

### 5.1 Gemini 3.5 Flash-Lite — ước tính cho cấu hình thực nghiệm

\[
C_{Gemini/pair} =
\frac{2456\times0,30 + 975,2\times2,50}{1.000.000}
= \$0,0031748
\]

### 5.2 DeepSeek Flash — đối chiếu giả định

\[
C_{DeepSeek/pair} =
\frac{2456\times0,15 + 975,2\times0,60}{1.000.000}
= \$0,00095352
\]

### 5.3 Bảng so sánh quy mô

| Số cặp | Gemini 3.5 Flash-Lite | DeepSeek Flash off-peak |
|---:|---:|---:|
| 5 (đã chạy) | $0,015874 | $0,004768 |
| 100 | $0,317480 | $0,095352 |
| 1.000 | $3,174800 | $0,953520 |
| 10.000 | $31,748000 | $9,535200 |

Các con số trên là ước tính theo token trung bình của mẫu 5 cặp, không phải hóa đơn thực tế. Chi phí thực tế có thể thay đổi theo model ID, prompt, output, cache, retry và giá tại thời điểm gọi.

## 6. Vanilla và CoT — ước tính một request/cặp

Theo yêu cầu W1-TV3-04, Vanilla và CoT được giả định mỗi cặp có **1 lời gọi API**. Chưa có log chạy thực tế Vanilla/CoT trong số liệu được cung cấp.

Để có con số sơ bộ, tạm dùng token trung bình trên một request API của Dr.ECI làm proxy:

- Input/request = 12.280 / 25 = **491,2 tokens**.
- Output/request = 4.876 / 25 = **195,04 tokens**.

Đây chỉ là **ước tính proxy**, không khẳng định prompt Vanilla hoặc CoT có độ dài giống hệt request Dr.ECI. Khi có prompt mẫu Vanilla/CoT, cần đếm token riêng và cập nhật bảng.

| Phương pháp | Request/cặp | Input ước tính/request | Output ước tính/request |
|---|---:|---:|---:|
| Vanilla | 1 | 491,2 | 195,04 |
| CoT | 1 | 491,2 | 195,04 |

Với giả định proxy trên:

| Phương pháp | Gemini 3.5 Flash-Lite / cặp | DeepSeek Flash off-peak / cặp |
|---|---:|---:|
| Vanilla | $0,00063496 | $0,00019068 |
| CoT | $0,00063496 | $0,00019068 |

Không cộng chi phí Vanilla/CoT vào chi phí Dr.ECI nếu nhóm chỉ chọn một phương pháp cho cùng một tập cặp. Nếu chạy cả ba phương pháp trên cùng dữ liệu để so sánh, cộng chi phí của cả ba lượt chạy.

## 7. Đề xuất trần ngân sách

Chưa có tổng số cặp chính thức từ ESC v1.5/manifest v0.1 của TV4 trong dữ liệu hiện tại. Vì vậy chưa thể chốt ngân sách toàn nhóm.

Tạm thời đề xuất cách lập ngân sách:
1. Khi nhận manifest, lấy đúng số cặp \(N\) từ manifest và ghi phiên bản/ngày của manifest.
2. Tính chi phí Dr.ECI theo công thức ở mục 5 với đơn giá Gemini đúng model ID đang chạy.
3. Nếu nhóm chạy thêm Vanilla và CoT, cộng chi phí hai phương pháp theo số cặp thực sự chạy.
4. Dành **30% dự phòng** cho phát triển/thử prompt, retry và các lần chạy kiểm tra:
   \[
   Budget_{cap}=1,30\times Cost_{estimated}
   \]
5. Trong thời gian chưa có manifest, dùng các dòng 100/1.000/10.000 cặp ở mục 5.3 như kịch bản tham khảo, không coi đó là quy mô dữ liệu chính thức.

**Khuyến nghị:** quản lý ngân sách thực tế theo Gemini vì đây là provider được nhóm chấp thuận và đang dùng trong pipeline. Giữ cột DeepSeek như một phương án đối chiếu giá theo yêu cầu tài liệu gốc, không dùng nó để mô tả lịch sử chạy thử.

## 8. Giới hạn và việc cần cập nhật

- [ ] Xác nhận model ID Gemini chính xác từ cấu hình `.env` (chỉ ghi tên model, tuyệt đối không ghi API key).
- [ ] Nếu model không phải `gemini-2.5-flash`, cập nhật đơn giá Gemini tương ứng.
- [ ] Lấy tổng số cặp từ ESC v1.5/manifest v0.1 của TV4.
- [ ] Đếm token từ prompt mẫu Vanilla và CoT để thay proxy ở mục 6.
- [ ] Nếu cần báo cáo chi tiết hơn, xuất token input/output theo từng request thay vì chỉ tổng hợp theo agent.

## 9. Ngày tra cứu và nguồn

Ngày tra cứu giá: **16/11/2026**.

- Google Gemini API pricing: https://ai.google.dev/gemini-api/docs/pricing
- DeepSeek API pricing: https://api-docs.deepseek.com/quick_start/pricing/

Giá API có thể thay đổi; cần kiểm tra lại trang giá chính thức trước khi nạp ngân sách hoặc chạy trên quy mô lớn.
## 10. Gemini Free Tier — Rate Limits và Workload Estimation

### 10.1. Hạn mức API

Theo thông tin hiển thị trong Google AI Studio của project đang sử dụng:

| Metric | Free Tier Limit |
|---|---:|
| Requests per minute (RPM) | 15 |
| Requests per day (RPD) | 500 |

Model: `Gemini 3.5 Flash-Lite`.

Lưu ý: Quota được áp dụng theo Google Cloud Project, không phải riêng từng API key.

### 10.2. Tổng workload

Tổng workload dự kiến: **~9.500 API requests**, bao gồm:

- Dr.ECI
- Vanilla
- CoT

### 10.3. Ước tính thời gian chạy

**Theo giới hạn RPM:**

\[
T = \frac{9500}{15} \approx 633.33 \text{ phút}
\]

Tương đương khoảng **10 giờ 34 phút** nếu gửi request liên tục ở tốc độ tối đa.

**Theo giới hạn RPD:**

\[
D = \left\lceil\frac{9500}{500}\right\rceil = 19 \text{ ngày}
\]

RPD là giới hạn quyết định thời gian hoàn thành workload.

### 10.4. Đánh giá deadline

Deadline dự kiến: **30/11/2026**.

Giả sử bắt đầu chạy từ ngày 16/11/2026 và có khoảng 14 ngày:

| Metric | Value |
|---|---:|
| Available days | 14 |
| Free Tier quota | 500 requests/day |
| Maximum requests | 7.000 |
| Required requests | 9.500 |
| Remaining requests | 2.500 |
| Required daily throughput | ~679 requests/day |

**Kết luận:** Free Tier không đủ để hoàn thành toàn bộ workload trước deadline 30/11/2026 theo lịch chạy dự kiến.

### 10.5. Execution Strategy

1. Chia workload thành các batch nhỏ.
2. Lưu checkpoint sau mỗi batch để tránh chạy lại những request đã hoàn thành.
3. Theo dõi số request thành công, thất bại và retry.
4. Tận dụng Free Tier trong thời gian đầu.
5. Nếu tiến độ không đáp ứng deadline, xem xét chuyển sang Paid Tier.

### 10.6. Decision

- Current plan: Gemini Free Tier.
- RPM: 15 requests/minute.
- RPD: 500 requests/day.
- Estimated workload: ~9.500 requests.
- Estimated minimum execution time: 19 days.
- Deadline: 30/11/2026.
- Status: Free Tier alone is insufficient under the current schedule.

