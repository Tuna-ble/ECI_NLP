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

## 2. Khác biệt giữa paper và lần reproduce của nhóm

1. **Mô hình ngôn ngữ:** Paper sử dụng PaLM 2. Nhóm sử dụng Gemini vì PaLM 2 đã ngừng cung cấp. Trong khi đó, mã nguồn Dr.ECI trong repository gốc gọi `deepseek-chat`. Vì vậy, kết quả hiện tại không dùng cùng model với paper hoặc cấu hình model trong repo gốc.

2. **Giao thức đánh giá:** Số công bố của Dr.ECI sử dụng giao thức đánh giá theo Zhang et al. (2023). Nhóm chọn tập `full_eventstoryline.csv` tương ứng với giao thức này để đánh giá cả Intra và Inter; không chỉ dùng tập `intra_sent_causality.json` vốn chỉ chứa cặp intra-sentence.

3. **Cỡ mẫu:** Do giới hạn ngân sách API, nhóm chạy mẫu phân tầng gồm 200 cặp: 100 Intra và 100 Inter, seed 42. Đây không phải toàn bộ tập đánh giá Zhang et al.

4. **Xử lý các cặp bị Choose loại:** Trong pipeline Dr.ECI, Choose loại các cặp có `q = 0` trước khi chạy Mediator và Reasoner. Khi tính metric trên mẫu ban đầu, các cặp này vẫn được giữ trong tập đánh giá và được gán dự đoán âm (`predict = 0`); gold label không thay đổi. Do đó, các cặp bị loại vẫn nằm trong mẫu số Recall. Cách này tránh việc chỉ tính Recall trên những cặp đã vượt qua Choose và bỏ sót false negative ở bước lọc.

   Trong mẫu 200 cặp, có 51 cặp bị Choose loại (`q = 0`): 43 cặp có gold label 0 và 8 cặp có gold label 1. Các cặp này đóng góp 43 TN và 8 FN vào confusion matrix tổng.

## 3. Cách diễn giải kết quả

Trên mẫu 200 cặp, F1 của nhóm lần lượt là 88.44% (Intra), 82.46% (Inter) và 85.82% (Intra + Inter). Các con số này cao hơn các giá trị Dr.ECI zero-shot được paper báo cáo (84.1%, 75.6%, 78.3%). Tuy nhiên, không thể kết luận mô hình Gemini tốt hơn PaLM 2 chỉ từ chênh lệch này, vì model, quy mô mẫu và điều kiện chạy không hoàn toàn giống paper.

**Không đặt các số Dr.ECI trong bảng này cạnh DiffusECI hoặc iLIF như một phép so sánh trực tiếp.** Hai mô hình đó sử dụng thiết lập đánh giá khác; số Dr.ECI trong paper theo giao thức Zhang et al. (2023).

## 4. Giới hạn

- Kết quả reproduce hiện tại dựa trên mẫu 200 cặp, không đại diện cho toàn bộ tập Zhang et al.
- Model Gemini thay thế PaLM 2; khác biệt model có thể ảnh hưởng đầu ra zero-shot.
- Repo gốc gọi DeepSeek, do đó cấu hình chạy của nhóm cũng khác cấu hình model được gọi trong repo.
- So sánh với số paper cần được hiểu là đối chiếu có nêu rõ khác biệt giao thức và điều kiện thực nghiệm, không phải tái lập hoàn toàn cùng điều kiện.
