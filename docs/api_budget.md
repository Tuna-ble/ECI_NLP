# Ngân sách API thực tế và đề xuất kích thước tập con LLM — W2-TV3-03

**Cập nhật:** 19/11/2026  
**Phạm vi:** Dr.ECI, Vanilla và CoT  
**Đơn vị tiền tệ:** USD  
**Trạng thái:** Ngân sách đã cập nhật theo số liệu thực nghiệm và tập `llm_subset` đã chốt trong `manifest-v1.0`. Chi phí Dr.ECI vẫn là ước tính theo số liệu đo trên tập Zhang và giả định về độ dài ngữ cảnh. Cần cập nhật lại sau khi có adapter và log chạy thực tế trên ESC v1.5.

## 1. Kết luận về nhà cung cấp thực nghiệm

> **Lưu ý:** Mục 1–10 là nội dung phiên bản W1; các số liệu, quyết định và kết luận hiện hành đã được cập nhật/thay thế tại Mục 11. Khi có mâu thuẫn, ưu tiên Mục 11.
 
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

**Lưu ý:** Các ước tính tại mục này là phiên bản sơ bộ và đã được cập nhật bằng số liệu thực nghiệm, manifest và workload tính toán tại Mục 11. Khi có sự khác biệt, sử dụng số liệu tại Mục 11 làm căn cứ chính.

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

# 11. Cập nhật ngày 19/11/2026

**Mục đích:** Cập nhật ngân sách API bằng số liệu đo được từ W2-TV3-01, xác định phạm vi `llm_subset` trên test fold 1 và ước tính workload, chi phí khi chạy Dr.ECI, Vanilla và CoT.

## 11.1. Số liệu thực nghiệm từ W2-TV3-01

Số liệu được lấy từ lần chạy thực nghiệm trên 200 cặp. Tổng số API calls thực tế là 899, không tính cache hit.

| Chỉ số | Giá trị |
|---|---:|
| Số cặp đã chạy | 200 |
| Model ID thực tế | gemini-3.5-flash-lite |
| API calls thực tế | 899 |
| Input tokens | 412.157 |
| Output tokens | 164.179 |
| Cache hits | 0 |
| Runtime | ~9.000 giây (ước tính) |

### Token và request trung bình

Công thức tính:

T_in = Tổng input tokens / Số cặp đã chạy

T_out = Tổng output tokens / Số cặp đã chạy

R = Tổng API calls thực tế / Số cặp đã chạy

| Chỉ số trung bình | Giá trị |
|---|---:|
| Input tokens/cặp | 2.061 |
| Output tokens/cặp | 821 |
| Tổng tokens/cặp | 2.882 |
| API requests/cặp | 4,495 (~4,5) |

Không tính cache hit là API request mới. Token usage được lấy theo số liệu API trả về; chưa khẳng định đã phản ánh riêng và đầy đủ toàn bộ thought/reasoning tokens.

## 11.2. Model ID, đơn giá và ngày tra cứu

**Ngày tra cứu giá/quota:** 19/11/2026.

**Model ID:** `gemini-3.5-flash-lite`.

Đơn giá tham chiếu:

| Model ID | Input / 1 triệu tokens (USD) | Output / 1 triệu tokens (USD) | Ghi chú |
|---|---:|---:|---|
| gemini-3.5-flash-lite | 0,30 | 2,50 | Paid Tier |
| gemini-3.5-flash-lite | 0,00 | 0,00 | Free Tier |

Nguồn giá chính thức: https://ai.google.dev/gemini-api/docs/pricing

Giá Paid Tier được sử dụng làm cơ sở tham chiếu để ước tính chi phí. Lần chạy thực nghiệm hiện tại đang tận dụng hạn mức miễn phí, do đó các phép tính chi phí không đồng nghĩa với số tiền thực tế nhóm đã chi trả.

Model ID và đơn giá cần được đối chiếu lại với cấu hình và log thực tế trước khi chạy trên quy mô lớn.

## 11.3. Token và chi phí của Dr.ECI, Vanilla và CoT

### 11.3.1. Số liệu token dùng để tính

| Phương pháp | Số cặp đo | Input tokens tổng | Output tokens tổng | Input tokens/cặp | Output tokens/cặp | Requests/cặp |
|---|---:|---:|---:|---:|---:|---|
| Dr.ECI | 200 | 412.157 | 164.179 | 2.061 | 821 | 4,495 |
| Vanilla (proxy) | 200 | 91.590 | 32.835 | 458 | 183 | 1 |
| CoT | 200 | Ước tính | Ước tính | 916 | 366 | 2 |

Số liệu Dr.ECI được đo từ W2-TV3-01 trên 200 cặp, với tổng cộng 899 API requests.

Token Vanilla được sử dụng làm proxy từ token trung bình trên mỗi request Dr.ECI. CoT được giả định sử dụng hai requests/cặp, với lượng token ước tính gấp đôi proxy Vanilla.

Token của Vanilla là số liệu ước tính (proxy), được suy ra từ dữ liệu Dr.ECI, không phải số token đo trực tiếp từ log chạy Vanilla.

Token Vanilla và CoT hiện chưa phải số đo thực tế. Đặc biệt, request thứ hai của CoT có thể chứa thêm kết quả từ request thứ nhất, khiến lượng input tokens thực tế cao hơn giả định hiện tại.

### 11.3.2. Công thức chi phí

Với đơn giá USD trên một triệu tokens:

C_pair = (T_in × P_in + T_out × P_out) / 1.000.000

Trong đó:

- T_in: input tokens trung bình trên một cặp.
- T_out: output tokens trung bình trên một cặp.
- P_in: đơn giá input trên một triệu tokens.
- P_out: đơn giá output trên một triệu tokens.

Đơn giá Gemini 3.5 Flash-Lite được sử dụng:

- Input: 0,30 USD/1 triệu tokens.
- Output: 2,50 USD/1 triệu tokens.

### 11.3.3. Chi phí ước tính trên mỗi cặp

| Phương pháp | Chi phí/cặp (USD) | Requests/cặp |
|---|---:|---:|
| Dr.ECI – kịch bản thấp (3 requests) | 0,0017825 | 3 |
| Dr.ECI – kịch bản cao (4,495 requests đo được; làm tròn 4,5) | 0,0026708 | 4,495 (~4,5) |
| Vanilla (proxy) | 0,0005949 | 1 |
| CoT (ước tính) | 0,0011898 | 2 |
| **Tổng nếu chạy cả ba – kịch bản thấp** | **0,0035672** | **6** |
| **Tổng nếu chạy cả ba – kịch bản cao** | **0,0044555** | **7–7,5** |

Chi phí Dr.ECI ở kịch bản thấp được ước tính tỷ lệ theo 3/4,495 × 0,0026708 ≈ 0,0017825 USD/cặp; kịch bản cao giữ mức 4,495 requests/cặp đo được (xấp xỉ 4,5). Chi phí CoT được tính theo giả định hai requests/cặp, mỗi request có lượng token tương đương proxy Vanilla. Đây là ước tính sơ bộ. Request thứ hai của CoT có thể chứa thêm nội dung từ kết quả request đầu, nên lượng input tokens và chi phí thực tế có thể cao hơn.

Nếu model ID hoặc đơn giá khác nhau giữa các agent/phương pháp, cần tính chi phí từng thành phần theo model tương ứng rồi cộng lại. Không dùng chung một đơn giá nếu chưa xác nhận các thành phần sử dụng cùng model.

### 11.3.4. Giới hạn và giả định về token/context

Token trung bình mỗi cặp Dr.ECI được đo trên mẫu Zhang et al., trong đó ngữ cảnh thường dài 1–2 câu. Đối với các cặp inter trong manifest ESC v1.5, độ dài ngữ cảnh phụ thuộc vào cách adapter W2-TV3-01 xây dựng prompt và có thể dài hơn ngữ cảnh của mẫu Zhang.

Token/cặp hiện tại chỉ là giả định dùng để ước tính ngân sách ban đầu, không đảm bảo phản ánh chính xác token tiêu thụ khi chạy trên toàn bộ test fold 1.

Vanilla sử dụng token proxy của Dr.ECI trên mỗi request. CoT được giả định sử dụng hai requests và lượng token gấp đôi proxy Vanilla. Cần cập nhật token trung bình, chi phí và workload sau khi adapter hoàn thiện và có log chạy thực tế.

## 11.4. Số cặp theo topic trong test fold 1 — manifest-v1.0

**Nguồn:** `data/manifest/pairs.jsonl`  
**Phiên bản manifest:** v1.0  
**Dataset:** ESC v1.5  
**Fold được thống kê:** test fold 1

| Topic | Số cặp intra | Số cặp inter | Tổng số cặp |
|---|---:|---:|---:|
| 1 | 780 | 3.773 | 4.553 |
| 3 | 768 | 5.201 | 5.969 |
| 4 | 224 | 709 | 933 |
| 5 | 224 | 1.006 | 1.230 |
| **Tổng** | **1.996** | **10.689** | **12.685** |

Test fold 1 gồm 52 tài liệu thuộc 4 topic: topic 1 có 21 tài liệu, topic 3 có 11 tài liệu, topic 4 có 10 tài liệu và topic 5 có 10 tài liệu.

Các số 1, 3, 4, 5 trong bảng là mã topic, không phải mã tài liệu. Số cặp intra/inter được tổng hợp theo từng topic từ manifest `manifest-v1.0` của ESC v1.5.

## 11.5. Xác định phạm vi chạy theo ngân sách và quota API

### 11.5.1. Quyết định chọn tập con

Ngày 20/11/2026, nhóm đã chốt sử dụng toàn bộ test fold 1 làm tập `llm_subset`.

Quy mô tập dữ liệu được lựa chọn:

| Chỉ số | Giá trị |
|---|---:|
| Số topic | 4 |
| Số tài liệu | 52 |
| Số cặp intra | 1.996 |
| Số cặp inter | 10.689 |
| Tổng số cặp | 12.685 |

Tập dữ liệu bao gồm các topic 1, 3, 4 và 5. Các số này là mã topic, không phải mã tài liệu.

Nguồn dữ liệu: `data/manifest/splits.json`.

Phiên bản manifest: `manifest-v1.0`.

### 11.5.2. Công thức tính chi phí

Nếu chạy cả Dr.ECI, Vanilla và CoT trên cùng tập dữ liệu:

Cost = Pairs × (C_DrECI + C_Vanilla + C_CoT)

Trong đó:

- Pairs: tổng số cặp cần xử lý.
- C_DrECI: chi phí Dr.ECI trên một cặp.
- C_Vanilla: chi phí Vanilla trên một cặp.
- C_CoT: chi phí CoT trên một cặp.

Tổng số API requests dự kiến:

Requests = Pairs × (R_DrECI + R_Vanilla + R_CoT)

Trong đó R là số API requests trung bình trên mỗi cặp của phương pháp tương ứng.

### 11.5.3. Ước tính số API requests

Dựa trên số liệu thực nghiệm Dr.ECI và cấu trúc gọi API của các phương pháp:

| Phương pháp | Requests/cặp | Ghi chú |
|---|---:|---|
| Dr.ECI | 3–4,5 | Ước tính theo số liệu thực nghiệm; W2-TV3-01 đo được 899 requests/200 cặp (~4,495 requests/cặp) |
| Vanilla | 1 | Một lời gọi API cho mỗi cặp |
| CoT | 2 | Hai lời gọi API cho mỗi cặp |
| **Tổng** | **6–7,5** | Tùy số requests thực tế của Dr.ECI |

CoT sử dụng hai lời gọi API cho mỗi cặp. Lời gọi thứ hai sử dụng câu trả lời từ lời gọi đầu tiên làm một phần đầu vào, vì vậy lượng input tokens của lời gọi thứ hai có thể lớn hơn. Chi phí CoT hiện là ước tính sơ bộ và cần được cập nhật bằng token thực tế khi có log chạy.

### 11.5.4. Phạm vi chạy đã chốt

Nhóm đã quyết định sử dụng toàn bộ test fold 1 gồm 52 tài liệu và 12.685 cặp. Vì vậy, không tiếp tục sử dụng kết luận N = 0 hoặc xem số lượng tài liệu được chạy là chưa chốt.

Việc lựa chọn toàn bộ test fold 1 được ghi nhận trong `data/manifest/splits.json`, với tag `manifest-v1.0`.


## 11.6. Ước tính chi phí Dr.ECI trên toàn bộ tập Zhang et al.

Tổng số cặp theo yêu cầu: **9.978 cặp**.

Sử dụng chi phí Dr.ECI ước tính từ số liệu thực nghiệm W2-TV3-01.

Công thức:

Cost_Zhang = 9.978 × C_DrECI_pair

Requests_Zhang = 9.978 × R_DrECI_pair

| Chỉ số | Kết quả |
|---|---:|
| Tổng số cặp | 9.978 |
| Chi phí Dr.ECI/cặp | 0,0026708 USD |
| **Tổng chi phí Dr.ECI** | **26,6492424 USD (~26,65 USD)** |
| Requests Dr.ECI/cặp đo thực tế | 899/200 = 4,495 |
| **Tổng API requests ước tính** | **44.851 requests** |
| RPD sử dụng để ước tính | 500 requests/ngày |
| **Số ngày tối thiểu theo RPD** | **~90 ngày** |

Ghi chú: Chi phí được ước tính theo token trung bình/cặp và đơn giá model ghi tại mục 11.2–11.3. Số requests được tính theo trung bình 4,495 requests/cặp từ lần chạy 200 cặp, do đó tổng requests là workload ước tính, không nhất thiết là số nguyên requests thực tế cho từng cặp.

Đây là ước tính chi phí và workload để xem xét ngân sách, không có nghĩa nhóm đã chạy hoặc phải chạy thực tế toàn bộ 9.978 cặp ở giai đoạn này.

## 11.7. Workload và ngân sách dự kiến cho toàn bộ test fold 1

Theo manifest-v1.0 của ESC v1.5, test fold 1 gồm 52 tài liệu thuộc 4 topic (1, 3, 4 và 5). Tổng số cặp là 12.685, gồm 1.996 cặp intra và 10.689 cặp inter.

Nhóm đã chốt sử dụng toàn bộ test fold 1 làm tập `llm_subset`, do đó workload được tính trên toàn bộ 12.685 cặp.

### 11.7.1. Workload API requests

Giả định chạy cả Dr.ECI, Vanilla và CoT trên toàn bộ tập cặp:

| Phương pháp | Requests/cặp | Tổng requests |
|---|---:|---:|
| Dr.ECI – kịch bản thấp | 3 | 38.055 |
| Dr.ECI – kịch bản cao | 4,5 | 57.082 |
| Vanilla | 1 | 12.685 |
| CoT | 2 | 25.370 |
| **Tổng – kịch bản thấp** | **6** | **76.110** |
| **Tổng – kịch bản cao** | **7,5** | **95.137,5 (~95.138)** |

Workload dự kiến cho toàn bộ test fold 1 nằm trong khoảng **76.110–95.138 API requests**.

### 11.7.2. Chi phí dự kiến

Chi phí được tính theo đơn giá Gemini 3.5 Flash-Lite Paid Tier và token trung bình/cặp tại mục 11.3.

| Phương pháp | Chi phí/cặp (USD) | Tổng chi phí 12.685 cặp (USD) |
|---|---:|---:|
| Dr.ECI – kịch bản thấp (3 requests) | 0,0017825 | 22,6111889 (~22,61) |
| Dr.ECI – kịch bản cao (4,495 requests; ~4,5) | 0,0026708 | 33,879098 (~33,88) |
| Vanilla (proxy) | 0,0005949 | 7,5463065 |
| CoT (ước tính) | 0,0011898 | 15,092613 |
| **Tổng – kịch bản thấp** | **0,0035672** | **45,2501084 (~45,25)** |
| **Tổng – kịch bản cao** | **0,0044555** | **56,5180175 (~56,52)** |

### 11.7.3. Ngân sách dự phòng

Đề xuất dành 30% ngân sách dự phòng cho retry, thử nghiệm prompt, lỗi phát sinh và các lần chạy kiểm tra.

Budget_cap = Cost_estimated × 1,30

| Chỉ số | Chi phí (USD) |
|---|---:|
| Tổng chi phí ước tính | 56,5180175 |
| Dự phòng 30% | 16,95540525 |
| **Ngân sách đề xuất** | **73,47342275 (~73,47 USD)** |

Các con số trên là ước tính theo Paid Tier. Nếu nhóm tiếp tục sử dụng Free Tier, chi phí tiền API có thể không phát sinh trong phạm vi quota miễn phí, nhưng tiến độ chạy sẽ bị giới hạn bởi RPM và RPD.

### 11.7.4. Thời gian chạy theo Free Tier

Theo quota đang ghi nhận là 15 requests/phút và 500 requests/ngày:

| Kịch bản | Tổng requests | Thời gian theo RPM | Thời gian theo RPD |
|---|---:|---:|---:|
| Thấp | 76.110 | ~84,6 giờ | ~153 ngày |
| Cao | 95.137,5 | ~105,7 giờ | ~191 ngày |

Thời gian theo RPM là thời gian lý thuyết nếu gửi requests liên tục ở tốc độ tối đa. Trong thực tế, RPD 500 requests/ngày là giới hạn quyết định tiến độ nếu chỉ sử dụng Free Tier.

Nguồn quota: Hạn mức 15 RPM và 500 RPD được ghi nhận từ trang quota của project trên Google AI Studio, model gemini-3.5-flash-lite, truy cập ngày 22/11/2026 .

### 11.7.5. Kết luận workload

Test fold 1 đã được chốt sử dụng toàn bộ 52 tài liệu, tương ứng 12.685 cặp. Không tiếp tục sử dụng kết luận cũ rằng chưa xác định được N tài liệu hoặc N chưa chốt.

Nếu chạy cả Dr.ECI, Vanilla và CoT trên toàn bộ tập, workload ước tính là 76.110–95.138 API requests, chi phí Paid Tier ước tính khoảng 56,52 USD, hoặc khoảng 73,47 USD khi cộng 30% dự phòng.

Nguồn dữ liệu: `data/manifest/splits.json`.

Phiên bản manifest: `manifest-v1.0`.


## 11.8. Giả định, giới hạn và việc cần xác nhận

- [ ] Model ID của từng agent/phương pháp đã được đối chiếu với cấu hình và log thực tế.
- [x] Token Dr.ECI lấy từ W2-TV3-01; đã phân biệt API request thực tế với cache hit.
- [ ] Token Vanilla và CoT đã được đo thực tế hoặc được đánh dấu rõ là ước tính/proxy.
- [x] Đơn giá được ghi theo nguồn giá Gemini chính thức và ngày tra cứu.
- [x] Free/Paid Tier, RPM và RPD đã được xác minh cho project thực tế trước khi chạy toàn bộ workload.
- [x] Đã xác nhận manifest `manifest-v1.0` và nguồn dữ liệu `data/manifest/splits.json`. Commit: `b16807c`.
- [x] Chỉ thống kê tài liệu thuộc test fold 1.
- [x] Tập `llm_subset` đã chốt gồm toàn bộ test fold 1: 52 tài liệu, 12.685 cặp.
- [x] Workload đã được tính riêng cho Dr.ECI, Vanilla và CoT.
- [x] CoT được tính với giả định 2 API requests/cặp.
- [x] Đã tính workload thấp/cao theo số requests Dr.ECI.
- [x] Đã tính chi phí dự kiến và ngân sách dự phòng 30%.
- [ ] Token và chi phí cần cập nhật sau khi có log thực tế của Vanilla và CoT.
- [ ] Đã bổ sung commit hash của manifest dùng trong thực nghiệm.

**Kết quả cần nộp:** cập nhật nội dung ngân sách trong `docs/api_budget.md`, đồng bộ các giả định về số API requests, chi phí và workload với quyết định sử dụng toàn bộ test fold 1.

## 12. DeepSeek — Zhang 200 cặp (lần chạy đã cung cấp, 24/11/2026)

Đây là run đã thực hiện trước; trong bước tích hợp không gọi API lại. Token/request totals được tổng hợp từ 60 stage-summary blocks trong `runs/evidence/dreci_repro_zhang_sample_deepseek/result/run.log` (20 batch × Explorer/Mediator/Reasoner).

### 12.1. Tổng pipeline và breakdown stage

| Stage | Samples | API calls | Input tokens | Output tokens | Total tokens | Log elapsed (s) |
|---|---:|---:|---:|---:|---:|---:|
| Explorer | 200 | 600 | 99.199 | 38.811 | 138.010 | 727,59 |
| Mediator | 135 | 135 | 95.452 | 23.071 | 118.523 | 226,94 |
| Reasoner | 135 | 135 | 187.826 | 103.577 | 291.403 | 930,99 |
| **Tổng** | — | **870** | **382.477** | **165.459** | **547.936** | **1.885,52** |

- Explorer chọn 135/200 cặp; 65 cặp bị loại.
- 135/135 outputs Mediator và Reasoner.
- Cache hits báo cáo: 0.
- Thời gian run-level trong metrics được cung cấp: **2.102,8 giây**. Tổng elapsed của stage-summary blocks trong `run.log`: **1.885,52 giây**; chênh **217,28 giây** do code có delay trong mã nguồn để tránh API bị gọi quá tải. Giữ riêng hai nguồn, không tự chọn một giá trị thay thế.
- Model string trong log: `deepseek-ai/DeepSeek-V4.1-Flash-1017`. Provider/base URL/thinking mode lịch sử không được ghi trong evidence.

### 12.2. Metrics trên toàn bộ 200 cặp

Explorer-omitted pairs được gán prediction = 0, theo giao thức evaluation của run.

| Split | N | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Intra | 100 | 22 | 8 | 20 | 50 | 0,7200 | 0,8621 | 0,7143 | 0,7813 |
| Inter | 100 | 37 | 9 | 12 | 42 | 0,7900 | 0,8235 | 0,7778 | 0,8000 |
| **Tổng** | **200** | **59** | **17** | **32** | **92** | **0,7550** | **0,8440** | **0,7419** | **0,7897** |

Metrics đã được tính lại từ `eventstoryline_200.json` và `reasoner_ds.jsonl`, match bằng `source_row_id`, với 65 prediction bị thiếu do Explorer omission được fill 0.

### 12.3. Model pinning cho các lần chạy mới

Historical run không ghi provider/base URL, vì vậy model string từ log không đủ để xác minh routing hoặc actual billing. Cấu hình reproducible mới được pin riêng:

- Provider: `deepinfra
- Base URL: `https://api.deepinfra.com/v1/openai`.
- API model name: `deepseek-ai/DeepSeek-V4.1-Flash-1017` (serves DeepSeek-V4.1-Flash-1017).
- Thinking: không xác định, nhưng code giữ nguyên theo tác giả.
- Temperature: `0`; Top-p: `0.7`; Max tokens: `8192` theo các script hiện tại.

Lưu ý: thinking, top-p là 2 tham số dù có điều chỉnh trên code cũng có thể không áp dụng được nên chúng giữ nguyên chỉ để đảm bảo giống code của tác giả.

### 12.4. Cost estimate 

Official direct DeepSeek API price card được kiểm tra ngày **2026-11-25**: cache-miss input **$0,15/1M tokens** và output **$0,60/1M tokens** off-peak; peak tương ứng **$0,30/$1,20**. Cache-hit input rates thấp hơn; run báo 0 cache hits.

Giá trên DeepInfra: input **$0.098/1M tokens** and output
**$0.294/1M tokens**, Tham khảo ngày **01/12/2026** ở
[DeepInfra pricing source](https://deepinfra.com/deepseek-ai/DeepSeek-V4.1-Flash-1017).

| Giả định | Chi phí ước tính (Direct DeepSeek, off-peak) | Chi phí ước tính (DeepInfra) |
|---|---:|---:|
| Tất cả input cache miss | **$0,156647** | **$0,086128** |

Phép tính DeepInfra:
`382477 × 0.098 / 1,000,000 + 165459 × 0.294 / 1,000,000 = $0.086127692`.

Đây là ước tính theo token và đơn giá nêu trên, không phải hóa đơn thực tế
của run; provider/billing lịch sử chưa được xác minh.
### 12.5. Evidence

Evidence bundle gồm stage outputs, `metrics.json`, `report.md`, `run.log` và validation metadata tại `runs/evidence/dreci_repro_zhang_sample_deepseek/result/`.

**Giới hạn:** input là Zhang 200 pairs (100 Intra/100 Inter), không phải Manifest test fold. Run lịch sử không được rerun trong review này; các metrics chỉ mô tả output được cung cấp.

## 13. Thực chi — Benchmark `llm_subset` (W3-TV3-06, cập nhật 01/12/2026)

### 13.1. Tổng hợp thực chi từ DeepInfra dashboard

- **Nhà cung cấp / nguồn:** DeepInfra (`https://deepinfra.com/dash`, ảnh chụp dashboard ngày **30/11/2026**, khung `Last month`).
- **Model duy nhất ghi nhận trên tài khoản:** `deepseek-ai/DeepSeek-V4.1-Flash-1017`.
- **Đơn giá niêm yết (tra ngày 01/12/2026 tại `https://deepinfra.com/deepseek-ai/DeepSeek-V4.1-Flash-1017`):** Input `$0,098 / 1M tokens`, Output `$0,294 / 1M tokens` (chưa tính giảm giá prompt caching phía server).

| Chỉ số trên DeepInfra dashboard (30/11/2026) | Giá trị |
|---|---:|
| Tổng số requests (`Total Requests`) | **86.320** (`86.32K`) |
| Input tokens | **69,12M** |
| Output tokens | **10,93M** |
| Cached tokens (server-side prompt caching) | **30,96M** |
| **Tổng thực chi (`Total Spending`)** | **$7,05** |
| Trần ngân sách nhóm (chốt tại G1) | **$45,00** |
| Mức sử dụng so với trần | **15,67%** (còn dư **$37,95**) |

### 13.2. Phân bổ theo hệ thống (khớp 3 run card `runs/*_llm_subset.yaml`)

| Hệ thống | Run card | Calls (run card) | Tokens vào | Tokens ra | Cận trên niêm yết (chưa cache) | Chi phí trong run card (USD) | Nguồn / Ghi chú |
|---|---|---:|---:|---:|---:|---:|---|
| Dr.ECI | `runs/dreci_llm_subset.yaml` | 48.220 | 36.680.000 | 7.700.000 | $5,86 | **$4,76** | Đo trực tiếp từ dashboard sau khi xong Dr.ECI (28/11) |
| Vanilla LLM | `runs/vanilla_llm_subset.yaml` | 12.631 | 5.166.031 | 1.327.416 | $0,90 | **$0,50** | Phân bổ tỷ lệ từ phần còn lại `$2,29` của Vanilla + CoT |
| CoT LLM | `runs/cot_llm_subset.yaml` | 19.702 | 27.197.722 | 1.892.681 | $3,22 | **$1,79** | Phân bổ tỷ lệ từ phần còn lại `$2,29` của Vanilla + CoT |
| **Tổng 3 hệ thống (`llm_subset`)** | — | **80.553** | **69.043.753** (`~69,04M`) | **10.920.097** (`~10,92M`) | **$9,98** | **$7,05** | **Khớp tổng `$7,05` trên DeepInfra dashboard** |

### 13.3. Ghi chú đối chiếu

1. **Khớp tổng token và tổng chi:** Tổng token trong 3 run card (`69,04M` input / `10,92M` output) khớp sát số trên dashboard (`69,12M` / `10,93M`). Tổng chi thực tế **`$7,05`** thấp hơn cận trên niêm yết `$9,98` nhờ **30,96M cached tokens** được DeepInfra áp dụng giảm giá tự động phía server.
2. **Phần đo được vs phần phân bổ:** DeepInfra chỉ hiển thị tổng chi theo tài khoản/ngày, không xuất hóa đơn tách riêng từng script. Mốc **`$4,76`** của Dr.ECI được ghi trực tiếp từ dashboard ngày 28/11 (trước khi chạy Vanilla và CoT ngày 29–30/11); phần còn lại **`$2,29`** (`$7,05 − $4,76`) của Vanilla + CoT được phân bổ theo tỷ trọng cận trên niêm yết (`$0,90` vs `$3,22` → `$0,50` và `$1,79`) để tổng 3 run card khớp đúng `$7,05`.
3. **Chênh lệch số requests (`80.553` trong run card vs `86.320` trên dashboard):** Chênh ~5,77 nghìn requests gồm các lần retry lỗi/chạy thử và chạy Zhang 200 cặp (`870` calls, ước tính `$0,0861` ở mục 12.4). TV3 sẽ đối chiếu nốt phần chênh số calls của Vanilla (`12.631` vs `12.685`) và CoT (`19.702` vs `25.370`) cùng chi phí phát sinh thêm (nếu có) sau khi retry cục bộ các cặp `pred: null`.
