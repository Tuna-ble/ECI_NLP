# DiffusECI và baseline RoBERTa-base

## 1. Kiến trúc và đối chứng tắt diffusion

DiffusECI mã hóa ngữ cảnh của mỗi cặp sự kiện bằng RoBERTa và lấy biểu diễn tại vị trí hai trigger. Khi huấn luyện với diffusion, biểu diễn câu mô tả nhãn được thêm nhiễu. Mạng khử nhiễu dự đoán nhiễu dựa trên biểu diễn cặp sự kiện và bước khuếch tán. Khi suy luận, mô hình chạy DDIM từ nhiễu để sinh biểu diễn nhãn, ghép với biểu diễn cặp và đưa qua lớp chiếu cùng bộ phân loại. Baseline tắt diffusion trong cả huấn luyện, đánh giá dev và suy luận. Bộ phân loại nhận trực tiếp hai vector trigger đã nối. [Mã DiffusECI](../../models/diffusECI/upstream/diffus_ie/models/trainer.py) · [Baseline RoBERTa-base](../../models/baselines/roberta_pair/README.md)

Trên ESC v1.5, cả hai cấu hình dùng `roberta-base`, manifest v1.0, cùng cửa sổ ngữ cảnh, seed 1741, batch 16 và `encoder_lr=3e-6`. Lịch dự kiến là 35 epoch, trong đó DiffusECI dùng năm epoch đầu để warm-up encoder trước khi bật diffusion. Checkpoint được chọn theo F1 trên dev. Thiết lập này kiểm soát backbone và dữ liệu khi so sánh tác động của diffusion. [Run card DiffusECI](../../runs/diffusECI_fold1.yaml) · [Run card baseline](../../runs/roberta_base_fold1.yaml)

## 2. Tái lập trên ESC v0.9

Nhóm tái lập fold đầu của mã gốc bằng `roberta-large`, chạy Intra+Inter và lấy hai lát Intra, Inter từ cùng một lượt. Checkpoint epoch 17 đạt **63,16% F1 tổng trên dev** khi chấm từng cặp, gần **63,5%** của paper. Khi đánh giá trên topic 37 và 41, checkpoint đạt **40,41% F1 tổng**, gồm **40,80% Intra** và **40,28% Inter**. Cách chia KFold theo tài liệu cho phép train và dev có tài liệu cùng topic. Hai topic test được giữ riêng. Kết quả phù hợp với giả thuyết mô hình được lợi khi dev có topic đã gặp trong train, đồng thời độ khó của hai topic test và khác biệt giao thức công bố vẫn có thể góp phần. Lần tái lập một fold chưa tách được các nguyên nhân này. [Báo cáo tái lập](reproduce_diffusECI.md#2-kết-quả-f1-)

## 3. Benchmark 5 fold trên ESC v1.5

| Mô hình | Intra P / R / F1 (%) | Inter P / R / F1 (%) | Intra+Inter P / R / F1 (%) |
|---|---:|---:|---:|
| DiffusECI-base | 49,36 / 52,28 / 50,78 | 34,58 / 35,37 / 34,97 | 39,58 / 40,96 / **40,26** |
| RoBERTa-base | 52,23 / 46,91 / 49,43 | 40,12 / 30,95 / 34,94 | 44,54 / 36,23 / **39,96** |

Micro F1 gộp TP, FP và FN của năm fold. DiffusECI-base có recall tổng cao hơn **4,73 điểm** và precision thấp hơn **4,96 điểm**, cho chênh lệch F1 **+0,30 điểm**. DiffusECI đạt F1 cao hơn ở fold 1–3 và thấp hơn ở fold 4–5. Độ lệch chuẩn mẫu giữa các fold là **12,70 điểm** cho DiffusECI và **14,14 điểm** cho baseline. Tỉ lệ cặp dương trong tập test là **17,28%** ở fold 3 và **18,79%** ở fold 4, so với **5,03–10,47%** ở ba fold còn lại, và cả hai mô hình đều đạt F1 cao nhất ở hai fold này. F1 biến thiên cùng với tập topic test và mật độ cặp nhân quả. Hai yếu tố này có thể góp phần, nhưng mỗi fold còn đổi tập train và checkpoint, và chưa có đối chứng để xác định mức đóng góp của từng yếu tố. Kết quả một seed cho thấy lợi ích F1 nhỏ trong lần chạy này. DiffusECI fold 4 dừng sau 16 epoch và dùng checkpoint tốt nhất ở epoch 10 theo quyết định của TV4. [Bảng chính 5 fold](../tables/main_folds.md) · [So sánh theo fold](reproduce_diffusECI.md#31-benchmark-diffuseci-base-5-fold-trên-manifest-v10-cập-nhật-2026-11-27) · [Run card fold 4](../../runs/diffusECI_fold4.yaml)

Thử chọn ngưỡng riêng cho từng fold bằng F1 dev Intra+Inter rồi áp dụng lên test làm micro F1 DiffusECI giảm từ **40,26%** xuống **38,79%**. Chọn ngưỡng riêng cho Intra và Inter trên dev đạt **40,12%**. Nhóm giữ kết quả chính ở ngưỡng **0,5**. Kết quả trên `llm_subset` được trình bày riêng trong bảng so sánh chung. [Phân tích ngưỡng](reproduce_diffusECI.md#31-benchmark-diffuseci-base-5-fold-trên-manifest-v10-cập-nhật-2026-11-27) · [Bảng so sánh trên tập con](../tables/main_llm_subset.md)

## 4. Tài nguyên và phần nhóm triển khai

| Mô hình | Tham số thực dùng | Tổng thời gian các phiên 5 fold (phút) | Tổng suy luận từng cặp (phút) | Đỉnh VRAM ghi nhận (GiB) |
|---|---:|---:|---:|---:|
| DiffusECI-base | 168.527.618 | 3.409,8 | 50,27 | 8,98 |
| RoBERTa-base | 125.827.586 | 2.988,0 | 3,80 | 8,74 |

Tổng thời gian lấy từ `time.train_min` của năm run card mỗi mô hình, gồm dev và test upstream cuối lượt. Suy luận từng cặp lấy từ `time.infer_min`. GPU là Tesla T4. VRAM lấy từ `nvidia-smi`. Ở một số phiên có hai GPU hiện diện, số peak trong run card là đỉnh trên các GPU được ghi log. Baseline vẫn khởi tạo khối diffusion và lớp chiếu, nhưng số tham số trong bảng chỉ tính encoder và bộ phân loại thực dùng. [Run card và log](../../runs/) · [Bảng tài nguyên của nhóm](../tables/resources.md)

Nhóm tự viết adapter đọc manifest, bộ chuyển dự đoán sang JSONL, notebook và launcher, cùng wrapper tắt diffusion cho baseline. Các bản vá upstream phục vụ cài đặt, tái lập split, giải phóng bộ nhớ, resume và phân biệt dừng sớm với run đã hoàn tất. [Danh mục thay đổi](../../models/diffusECI/CHANGES.md)

## 5. Phân tích lỗi

Trên năm fold, F1 của DiffusECI giảm từ **50,78%** ở cặp cùng câu xuống **28,43%** ở cặp cách từ sáu câu. Baseline có cùng xu hướng, từ **49,43%** xuống **28,74%**. Recall của DiffusECI trên các cặp dương có nguồn XML là **48,52%**, so với **35,79%** ở nguồn `.tab`. Với baseline, hai mức là **42,65%** và **31,83%**. Các lát cắt mô tả kết quả theo nhóm. Cửa sổ ngữ cảnh quanh trigger có thể bỏ qua thông tin nối hai câu xa và là một giả thuyết cần kiểm tra riêng. [Notebook lát cắt](../../analysis/error_analysis.ipynb) · [Bảng lát cắt](reproduce_diffusECI.md#31-benchmark-diffuseci-base-5-fold-trên-manifest-v10-cập-nhật-2026-11-27)

Mẫu gán nhãn gồm **15 FP và 15 FN** của DiffusECI trên `llm_subset`. Có **25** mẫu cả hai mô hình cùng sai và **5** mẫu chỉ DiffusECI sai. Baseline cũng bỏ sót cả **15 FN** trong mẫu. Các mã xuất hiện nhiều nhất là **COREF (11)**, **IMPLICIT (7)**, **INDIRECT (6)** và **OTHER (5)**. Một mẫu có thể nhận nhiều mã. Các số này mô tả mẫu đã chọn, với FP và FN được lấy cân bằng. [CSV gán nhãn](../../analysis/annotations/diffusECI.csv)

| Cặp sự kiện | Nhãn lỗi và diễn giải |
|---|---|
| `1_1ecbplus e28–e32`, *plea–case* | **LABEL_NOISE, cả hai FP.** Văn bản viết *plea deal stemming from … case*. XML nối *deal* với *case*, nên cặp dùng *plea* có khả năng thiếu nhãn. |
| `1_19ecbplus e16–e28`, *stir–attacking* | **TEMPORAL, chỉ DiffusECI FP.** Hai câu nhắc vụ rời Morningside năm 2013 và cáo buộc tại Betty Ford năm 2010. |
| `3_10ecbplus e16–e27`, *escaped–ran* | **COREF, cả hai FN.** XML nối toàn bộ vụ vượt ngục với hành động rời đi nằm trong vụ đó. |
| `1_10ecbplus e4–e7`, *arrest–checked into* | **IMPLICIT, cả hai FN.** Nguy cơ bị bắt là một phần bối cảnh pháp lý giúp suy ra động cơ nhập viện. |
| `5_1ecbplus e20–e37`, *job–gone* | **DIST, LONG_DOC, COREF, cả hai FN.** Hai trigger cách 37 câu. *Gone* đồng tham chiếu với *fire O’Brien* ở câu 17, nơi XML nối *fire* với *job*, nên nhãn `.tab` mở rộng quan hệ qua chuỗi này. |
