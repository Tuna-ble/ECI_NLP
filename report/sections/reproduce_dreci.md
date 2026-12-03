# Reproduction Dr.ECI (zero-shot)

## 1. Mục tiêu và số liệu công bố

Phần này đối chiếu kết quả reproduce Dr.ECI zero-shot của nhóm với kết quả được công bố trong paper. Paper báo cáo F1 trên giao thức đánh giá của Zhang et al. (2023), sử dụng PaLM 2:

| Thiết lập | Intra F1 (%) | Inter F1 (%) | Intra + Inter F1 (%) |
|---|---:|---:|---:|
| Paper Dr.ECI zero-shot (PaLM 2) | 84.1 | 75.6 | 78.3 |
| Nhóm reproduce (Gemini; mẫu 200 cặp) | 88.44 | 82.46 | 85.82 |

Kết quả của nhóm được tính từ confusion matrix trên mẫu 200 cặp phân tầng (100 intra và 100 inter, seed 42):

| Nhóm | TN | FP | FN | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intra | 18 | 12 | 5 | 65 | 0.8442 | 0.9286 | 0.8844 |
| Inter | 33 | 13 | 7 | 47 | 0.7833 | 0.8704 | 0.8246 |
| Tổng | 51 | 25 | 12 | 112 | 0.8175 | 0.9032 | 0.8582 |

Các chỉ số reproduce ở bảng trên là kết quả trên mẫu 200 cặp, không phải kết quả chạy toàn bộ tập đánh giá. Vì vậy, đây là đối chiếu tham khảo với số công bố, không phải phép tái lập cùng quy mô mẫu.

### Quy trình đánh giá
Các metrics được tính trên toàn bộ 200 cặp dữ liệu đánh giá, bao gồm cả những cặp bị Choose loại (q = 0). Những cặp bị loại được gán nhãn dự đoán 0 (không có quan hệ nhân quả), trong khi nhãn thực tế được giữ nguyên.
Do đó, các cặp có nhãn thực tế 1 nhưng bị Choose loại sẽ được tính là False Negative (FN), còn các cặp có nhãn thực tế 0 và bị loại sẽ được tính là True Negative (TN). Cách tính này thống nhất với bảng metrics và confusion matrix được báo cáo.
### Metric gốc của Dr.ECI

Nhóm đã xem xét việc sử dụng `upstream/core.py` để tính metric trên dữ liệu `reasoner_ds.jsonl` của lần chạy 200 cặp. Tuy nhiên, file `upstream/core.py` sử dụng cấu trúc dữ liệu và cách nhận diện câu trả lời khác với định dạng đầu ra của pipeline hiện tại do TV3 triển khai. Cụ thể, regex `{"Answer":"No"}` được sử dụng để nhận diện câu trả lời phủ định không khớp với định dạng output mới.
Do không tương thích về cấu trúc dữ liệu và định dạng câu trả lời, `upstream/core.py` không thể xử lý dữ liệu của lần chạy hiện tại để đưa ra kết quả metric có ý nghĩa. Vì vậy, nhóm không báo cáo kết quả từ metric gốc. Các metrics trong báo cáo được tính bằng bộ đánh giá đã cập nhật, sử dụng toàn bộ 200 cặp dữ liệu và thống nhất với confusion matrix được trình bày ở trên.
## 2. Khác biệt giữa paper và lần reproduce của nhóm

1. **Mô hình ngôn ngữ:** Paper sử dụng PaLM 2. Nhóm sử dụng Gemini vì PaLM 2 đã ngừng cung cấp. Mã nguồn repository gốc gọi `deepseek-chat` qua dịch vụ DeepSeek gốc; lần chạy DeepSeek của nhóm gọi `deepseek-ai/DeepSeek-V4.1-Flash-1017` qua DeepInfra. Vì vậy, khác biệt so với paper là PaLM 2 được thay bằng Gemini; phép chạy DeepSeek bổ sung dùng model ID/provider khác với lời gọi upstream.

2. **Giao thức đánh giá:** Số công bố của Dr.ECI sử dụng giao thức đánh giá theo Zhang et al. (2023). Nhóm chọn tập `full_eventstoryline.csv` tương ứng với giao thức này để đánh giá cả Intra và Inter; không chỉ dùng tập `intra_sent_causality.json` vốn chỉ chứa cặp intra-sentence.

3. **Định dạng prompt Mediator và Reasoner:** Nhóm điều chỉnh prompt so với upstream để chuẩn hóa đầu ra. Mediator thay đổi Subquestion 4 và yêu cầu output cuối theo cấu trúc `{"Mediator": [...]}`. Reasoner thay cách biểu diễn kết quả từng rule sang `Met`/`Not met` kèm lý do ngắn, đồng thời bổ sung JSON cuối gồm `Answer` và `Rules`. Các điều chỉnh này thay đổi response framing và cách biểu diễn kết quả, nên reproduction không giữ nguyên hoàn toàn định dạng prompt/output của upstream.


4. **Cỡ mẫu và phân phối nhãn:** Do giới hạn ngân sách API, nhóm chạy mẫu phân tầng gồm 200 cặp: 100 Intra và 100 Inter, seed 42. Đây không phải toàn bộ tập đánh giá Zhang et al. Theo thống kê được đối chiếu, tỷ lệ positive của Zhang khoảng 57%, trong khi tỷ lệ positive của manifest hiện tại khoảng 9%. Sự khác biệt phân phối nhãn cần được lưu ý khi diễn giải các metrics trên mẫu reproduce; kết quả không đại diện trực tiếp cho phân phối của manifest.

5. **Xử lý các cặp bị Choose loại:** Trong pipeline Dr.ECI, Choose loại các cặp có `q = 0` trước khi chạy Mediator và Reasoner. Khi tính metric trên mẫu ban đầu, các cặp này vẫn được giữ trong tập đánh giá và được gán dự đoán âm (`predict = 0`); gold label không thay đổi. Do đó, các cặp bị loại vẫn nằm trong mẫu số Recall. Cách này tránh việc chỉ tính Recall trên những cặp đã vượt qua Choose và bỏ sót false negative ở bước lọc.

   Trong mẫu 200 cặp, có 50 cặp bị Choose loại (`q = 0`): 42 cặp có gold label 0 và 8 cặp có gold label 1. Các cặp này đóng góp 42 TN và 8 FN vào confusion matrix tổng.


### Bảng giả thuyết và trạng thái kiểm chứng

| Giả thuyết/yếu tố | Bằng chứng hoặc phép kiểm tra | Trạng thái | Kết quả, ghi chú |
|---|---|---|---|
| Khác model (Gemini / DeepSeek / PaLM 2 trong paper) | Model ID trong `run.log`; so sánh danh sách 200 cặp và gold giữa hai `explorer_ds.jsonl`; đối chiếu các điều kiện chạy đã ghi nhận | **Một phần** | Log ghi Gemini `gemini-3.5-flash-lite`, DeepSeek `deepseek-ai/DeepSeek-V4.1-Flash-1017` qua DeepInfra; mã upstream gọi `deepseek-chat` qua dịch vụ DeepSeek gốc; paper dùng PaLM 2. Hai `explorer_ds.jsonl` có cùng 200 `events_id` và gold labels (124 dương, 76 âm). Cả hai lần chạy dùng các prompt Mediator/Reasoner đã sửa như nhau theo xác nhận cấu hình của nhóm. Gemini được chia thành 4 file 50 cặp để chạy theo quota; DeepSeek chạy file 200 cặp theo batch 10. Chia batch là cách vận hành, không phải khác biệt dữ liệu. F1 quan sát được: Gemini 85,82%, DeepSeek 78,97%. Đây là chênh lệch giữa hai lần chạy trên cùng mẫu; chưa phải kết quả so sánh PaLM 2 với hai model này trên cùng điều kiện. |
| Prompt Mediator đã sửa so với upstream | Đối chiếu `models/dreci/upstream/agent2/prompt.py` với `models/dreci/scripts/agent2/prompt_mediator.py`; kiểm tra `mediator_ans` và `mediator_ans_formal` | **Đã kiểm chứng thay đổi; ảnh hưởng riêng của sửa prompt chưa đo** | Prompt đang dùng thay Subquestion 4 và yêu cầu JSON `{"Mediator": [...]}`. Cùng prompt đã sửa được dùng trong cả hai model run theo xác nhận của nhóm. Artifact hiện tại: Gemini trích xuất 150/150 câu trả lời, trong đó 2 danh sách rỗng hợp lệ (`None`); DeepSeek 135/135, không có giá trị null. Các số này mô tả output của prompt mới, không đo prompt mới so với upstream. |
| Prompt Reasoner đã sửa so với upstream | Đối chiếu `models/dreci/upstream/agent3/prompt.py` với `models/dreci/scripts/agent3/prompt_resoner.py`; đếm input và output theo cặp | **Đã kiểm chứng thay đổi; ảnh hưởng riêng của sửa prompt chưa đo** | Prompt đang dùng yêu cầu `Met`/`Not met` kèm lý do và JSON cuối `Answer`/`Rules`; upstream yêu cầu JSON ở từng rule. Cùng prompt đã sửa được dùng trong cả hai model run theo xác nhận của nhóm. Gemini có 149 record trong `reasoner_ds.jsonl` so với 150 cặp được Choose giữ lại. Với cặp `630_event1|630_event2` (gold 0), `all_reasoner_extracted.csv` ghi cả tám rule là `No` và `predicted_label = 0`; theo quy tắc tổng hợp, không rule nào được đánh dấu `Yes` thì nhãn dự đoán là 0. Đây là dự đoán âm đúng (TN). DeepSeek có 135 record Reasoner cho 135 cặp được chọn. Raw Reasoner JSONL Gemini không có record cặp này, nên kết luận 8 rule âm được lấy từ bảng tổng hợp, không từ văn bản phản hồi thô. |
| Cỡ mẫu 200 cặp | `models/dreci/scripts/sample_zhang.py`; đếm ID, nhãn, loại cặp trong hai file `explorer_ds.jsonl` | **Đã kiểm chứng** | Script dùng seed 42 và lấy 100 Intra + 100 Inter. Hai artifact Explorer có 200 ID duy nhất và cùng gold: 124 positive, 76 negative (62% positive trong mẫu reproduce). Gemini chia mẫu thành 4 phần 50 cặp do quota; DeepSeek xử lý file 200 cặp thành batch 10. Hai cách batching đều bao phủ cùng 200 ID/gold theo artifact. |
| Tỷ lệ positive Zhang ~57% so với manifest ~9% | Đếm `label = Cause-Effect` chia tổng dòng trong `models/dreci/upstream/data/zhang et/full_eventstoryline.csv`; tính manifest positive chia tổng cặp từ `data/manifest/stats.json` | **Đã kiểm chứng** | Zhang `full_eventstoryline.csv`: 5.684/9.978 cặp có nhãn `Cause-Effect` = **56,97%** (~57%); Intra 1.785/2.638 = 67,66%, Inter 3.899/7.340 = 53,12%. Manifest ESC v1.5: 6.284/66.649 = **9,43%**. Tỷ lệ Zhang 57% là trên toàn bộ CSV, còn mẫu reproduce 200 cặp có 124/200 = 62%. |
| Choose loại cặp và ảnh hưởng tới Recall | So sánh ID/gold trong `explorer_ds.jsonl` với ID trong `explorer_choose.jsonl`; xác nhận quy tắc ở `models/dreci/scripts/merge_reasoner.py` và `evaluate.py` | **Đã kiểm chứng phép đếm và quy tắc** | Gemini: Choose giữ 150/200, loại 50; 8 cặp bị loại có gold dương (42 âm). DeepSeek: giữ 135/200, loại 65; 16 gold dương (49 âm). Cặp bị loại được dự đoán 0, nên 8/124 và 16/124 positive tương ứng thành FN trước Reasoner. Recall sụt tối đa do riêng bước lọc lần lượt là 6,45 và 12,90 điểm phần trăm nếu không tính các lỗi Reasoner khác. |
## 3. Cách diễn giải kết quả

Trên mẫu 200 cặp, F1 của nhóm lần lượt là 88.44% (Intra), 82.46% (Inter) và 85.82% (Intra + Inter). Các con số này cao hơn các giá trị Dr.ECI zero-shot được paper báo cáo (84.1%, 75.6%, 78.3%). Tuy nhiên, không thể kết luận mô hình Gemini tốt hơn PaLM 2 chỉ từ chênh lệch này, vì model, quy mô mẫu và điều kiện chạy không hoàn toàn giống paper.

**Không đặt các số Dr.ECI trong bảng này cạnh DiffusECI hoặc iLIF như một phép so sánh trực tiếp.** Hai mô hình đó sử dụng thiết lập đánh giá khác; số Dr.ECI trong paper theo giao thức Zhang et al. (2023).

### Độ bất định của metrics

Các metrics hiện được báo cáo dưới dạng point estimates trên mẫu 200 cặp. Nhóm chưa tính bootstrap confidence intervals (CI) cho Precision, Recall hoặc F1. Vì vậy, báo cáo chưa định lượng độ bất định thống kê của các metrics; các giá trị F1 nên được hiểu là kết quả quan sát trên mẫu reproduce, không phải ước lượng kèm confidence interval cho toàn bộ tập đánh giá.

## 4. Giới hạn

- Kết quả reproduce hiện tại dựa trên mẫu 200 cặp, không đại diện cho toàn bộ tập Zhang et al.
- Model Gemini thay thế PaLM 2; khác biệt model có thể ảnh hưởng đầu ra zero-shot.
- Repo gốc gọi DeepSeek, do đó cấu hình chạy của nhóm cũng khác cấu hình model được gọi trong repo.
- So sánh với số paper cần được hiểu là đối chiếu có nêu rõ khác biệt giao thức và điều kiện thực nghiệm, không phải tái lập hoàn toàn cùng điều kiện.


## 5. DeepSeek reproduction — Zhang 200 pairs (provided run evidence)

| Split | N | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Intra | 100 | 22 | 8 | 20 | 50 | 72.00% | 86.21% | 71.43% | 78.13% |
| Inter | 100 | 37 | 9 | 12 | 42 | 79.00% | 82.35% | 77.78% | 80.00% |
| **Tổng** | **200** | **59** | **17** | **32** | **92** | **75.50%** | **84.40%** | **74.19%** | **78.97%** |

DeepSeek đã lựa chọn 135/200 cặp (bỏ qua 65 cặp); Reasoner tạo ra 135 dự đoán có thể phân tích được. Trong số 65 cặp bị bỏ qua, có 27 cặp Intra và 38 cặp Inter được gán dự đoán bằng 0.

| Model được tái thực hiện | Intra F1 | Inter F1 | Overall F1 |
|---|---:|---:|---:|
| Gemini (lần chạy 200 cặp hiện có) | 88.44% | 82.46% | 85.82% |
| DeepSeek (lần chạy 200 cặp được cung cấp) | 78.13% | 80.00% | 78.97% |

Recall tổng thể của DeepSeek (74.19%) thấp hơn kết quả Gemini đã được báo cáo trước đó (90.32%). Lần chạy này cũng bỏ qua 65 cặp tại Explorer, so với 50 cặp bị bỏ qua trong lần chạy Gemini; các cặp bị bỏ qua bao gồm cả những ví dụ có nhãn dương trong ground truth và trở thành false negative theo quy trình đánh giá trên toàn bộ mẫu. Đây là một yếu tố có thể góp phần giải thích sự khác biệt về Recall, nhưng bản thân điều này chưa đủ để xác định quan hệ nhân quả.



