# iLIF — từ reproduce đến benchmark và phân tích lỗi

Owner: TV2. Số liệu trong các khối đánh dấu được sinh bằng
`python3 -m models.ilif.scripts.make_report_section`; nguồn là predictions,
run card và evidence đã kiểm chứng trong repo. Phần gán taxonomy có AI hỗ trợ;
ngày 03/12/2026, TV2 xác nhận đã tự đọc đủ 30 dòng và chịu trách nhiệm nội dung.
Bản sửa theo góp ý #48 chờ TV4 review; không dùng nhận định từ văn bản làm
bằng chứng về trạng thái bên trong mô hình.

## 1. Phương pháp: nhận diện và cập nhật đồ thị sự kiện lặp

[iLIF (Liu, Xiang và Wang, ACL 2024)](https://aclanthology.org/2024.acl-long.210/)
luân phiên nhận diện quan hệ và cập nhật biểu diễn sự kiện. Các cạnh nhân quả
đủ tin cậy tạo thành đồ thị để bổ sung thông tin cấu trúc cho lượt nhận diện
kế tiếp. Hướng cạnh và cấu trúc đồ thị là phần khác với bộ phân loại chỉ đọc
biểu diễn cặp một lần.

Trong [mã tác giả được ghim](../../models/ilif/SOURCE.md), BERT-base mã hóa
từng câu; biểu diễn trigger được lấy trung bình trên các token của event.
MLP nhận hai biểu diễn ngữ cảnh và hiệu biểu diễn cấu trúc của cặp. Module
CGE cập nhật đồ thị với các loại cạnh intra/inter; dự đoán mới được dùng để
xây cạnh ở vòng sau. Vòng lặp dừng theo thay đổi dự đoán và giới hạn vòng lặp;
trần thực còn phụ thuộc số câu có event, không suy ra chỉ từ tên cờ cấu hình.
Xem [model.py](../../models/ilif/upstream/model/model.py) và
[CGE.py](../../models/ilif/upstream/model/CGE.py).

Kiến trúc tạo giả thuyết rằng cạnh sai có thể ảnh hưởng các cặp chung event.
Tuy nhiên, predictions cuối không đủ chứng minh lỗi lan truyền qua từng vòng;
phân tích dưới đây phân biệt dấu hiệu đó với kết luận đã được kiểm nghiệm.

## 2. Reproduce ESC v0.9: tách Existence và Direction

Nguồn đầy đủ là [báo cáo reproduce](reproduce_ilif.md). Existence dùng bộ
`exist/` gốc, train nhị phân; Direction dùng bộ mặc định ba lớp. Cả hai chạy
đủ năm fold, chọn checkpoint theo dev, không chọn lại bằng test. Split mã
nguồn là KFold theo tài liệu, seed 209, dev topic 37/41; khác split theo topic
của benchmark. Mỗi fold chạy riêng nên RNG không hoàn toàn tương đương CV
liên tục của upstream.

<!-- generated:reproduce:start -->
| Thiết lập / F1 (%) | Intra | Inter | All |
| --- | --- | --- | --- |
| Existence 2 lớp — công bố | 71.20 | 59.10 | 62.50 |
| Existence 2 lớp — nhóm, TB ± ĐLC | 71.82 ± 1.66 | 59.39 ± 4.40 | 62.94 ± 3.17 |
| Direction 3 lớp — công bố | 60.00 | 42.80 | 47.80 |
| Direction 3 lớp — nhóm, TB ± ĐLC | 55.89 ± 5.06 | 39.58 ± 3.12 | 44.30 ± 3.05 |

Trung bình số học F1 qua năm fold; ĐLC tổng thể (`ddof=0`), khác micro benchmark.
<!-- generated:reproduce:end -->

Existence bám sát số công bố khi dùng đúng thiết lập hai lớp. Train ba lớp rồi
gộp nhãn là phép đo khác; không lấy kết quả gộp đó thay cho reproduce Existence.
Các bảng chọn epoch trong báo cáo reproduce chỉ dùng test tốt nhất để chẩn
đoán, không lấy làm kết quả báo cáo. Chênh lệch còn lại có thể liên quan đến
seed, tiền xử lý, cấu hình và môi trường; chưa có ablation để chia mức ảnh
hưởng riêng cho từng nguyên nhân.

## 3. Benchmark ESC v1.5: split topic và metric chung

Benchmark dùng manifest đã đóng băng, huấn luyện nhị phân, dev topic 37/41 và
năm fold trên các topic còn lại. Số chính là micro từ tổng TP/FP/FN; trung bình
F1 từng fold chỉ mô tả biến thiên. Các bảng dưới tính bằng evaluator chung và
đối chiếu [main_folds.md](../tables/main_folds.md),
[ilif_manifest.json](../tables/ilif_manifest.json) và
[main_llm_subset.md](../tables/main_llm_subset.md).

<!-- generated:benchmark:start -->
| Phạm vi | Intra P/R/F1 (%) | Inter P/R/F1 (%) | All P/R/F1 (%) | Số cặp |
| --- | --- | --- | --- | --- |
| Micro 5 fold | 53.62 / 44.20 / 48.45 | 24.87 / 35.40 / 29.22 | 31.27 / 38.31 / 34.43 | 57702 |
| llm_subset | 39.57 / 23.95 / 29.84 | 15.26 / 15.56 / 15.40 | 20.79 / 18.34 / 19.49 | 12685 |

| Fold | 1 | 2 | 3 | 4 | 5 | TB ± ĐLC mẫu (n−1) |
| --- | --- | --- | --- | --- | --- | --- |
| All F1 (%) | 19.49 | 29.66 | 45.67 | 53.98 | 26.92 | 35.14 ± 14.22 |
<!-- generated:benchmark:end -->

Chênh lệch với reproduce không phải phép đo riêng ảnh hưởng phiên bản ESC:
hai thiết lập còn khác cách chia topic/tài liệu, tiền xử lý, nhãn và cách tổng
hợp F1. Không đặt số công bố v0.9 cạnh các hệ thống v1.5 để xếp hạng. Tập con
LLM chính là test fold đầu, không phải lần huấn luyện hoặc lấy mẫu test độc lập.
Biến thiên giữa fold cho thấy kết quả phụ thuộc tập topic; chưa đo nhiều seed
nên không suy ra ý nghĩa thống kê từ chênh lệch mô hình.

## 4. Tài nguyên và phần nhóm tự viết/sửa

Nguồn từng run nằm trong [bảng tài nguyên](../tables/resources.md),
[bảng iLIF benchmark](../tables/ilif_resources.md) và `runs/ilif_*.yaml`.
Bảng dưới đọc trực tiếp run card benchmark, không dùng thời gian smoke để
ước lượng full training.

<!-- generated:resources:start -->
| Phép đo benchmark, mỗi fold | Giá trị từ card |
| --- | --- |
| GPU | Tesla T4 |
| Tham số total / trainable | 115391234 / 115391234 |
| Train (phút) | 67.11–91.48 |
| Một lượt infer test (giây) | 14.58–69.53 |
| Peak VRAM (GiB) | 7.94–7.98 |
<!-- generated:resources:end -->

Đây là thời gian train và một lượt suy luận test sau huấn luyện của benchmark.
Reproduce lưu thời gian test tích lũy qua các epoch, vì vậy không so trực tiếp
cột infer của reproduce với latency một lượt. Peak VRAM là allocated-memory
peak; RAM trong card là dung lượng host, không phải peak RAM.

[CHANGES.md](../../models/ilif/CHANGES.md) phân biệt mã tác giả và phần nhóm:
adapter manifest/ánh xạ event, runner từng fold và chọn best theo dev,
checkpoint/resume kèm RNG và xác minh cloud snapshot, scorer Existence độc lập,
export predictions theo giao ước, kiểm candidate/gold/hash, sinh bảng tài nguyên
và các báo cáo. Các công cụ bao quanh mô hình không thay source upstream trong
đợt này. Khác biệt metric ba lớp/gộp hai lớp được kiểm bằng raw predictions,
không suy ngược từ số tổng hợp.

## 5. Phân tích lỗi: khoảng cách, đồng tham chiếu và giới hạn ITER_PROP

Nguồn gán nhãn là [ilif.csv](../../analysis/annotations/ilif.csv); đọc câu chứa
hai trigger và mọi câu giữa chúng trong manifest. Mẫu cân bằng FP/FN và
intra/inter được lấy bằng seed cố định để đọc lỗi, không đại diện tỷ lệ lỗi
thực tế. Một cặp có thể có nhiều mã nên tổng lượt mã có thể vượt số dòng.

<!-- generated:errors:start -->
Mẫu 30 dòng: 15 FP / 15 FN; 15 intra / 15 inter.

| Mã taxonomy | Số dòng chứa mã |
| --- | --- |
| DIST | 3 |
| IMPLICIT | 6 |
| INDIRECT | 8 |
| TEMPORAL | 2 |
| COREF | 9 |
| ITER_PROP | 0 |
| LONG_DOC | 2 |
| LABEL_NOISE | 1 |
| OTHER | 6 |

| sent_dist, toàn bộ 5 fold | Số cặp | P (%) | R (%) | F1 (%) |
| --- | --- | --- | --- | --- |
| 0 | 8482 | 53.62 | 44.20 | 48.45 |
| 1 | 10041 | 27.19 | 33.87 | 30.16 |
| 2 | 8430 | 30.74 | 34.04 | 32.31 |
| 3-5 | 15343 | 25.65 | 36.60 | 30.16 |
| >=6 | 15406 | 18.87 | 36.85 | 24.96 |

| Nguồn cặp dương, 5 fold | Số gold | Recall (%) |
| --- | --- | --- |
| xml | 2265 | 40.13 |
| tab | 3311 | 37.06 |
<!-- generated:errors:end -->

Lát cắt khoảng cách được tính trên toàn bộ benchmark bằng `analysis.slices`,
không từ mẫu gán nhãn. F1 ở khoảng cách xa thấp hơn intra nhưng không giảm đều
qua mọi bucket; phân bố topic, gold và độ khó cặp khác nhau. Cue chỉ là heuristic
có từ nối ở câu chứa event, không phải nhãn nhân quả tường minh của con người.
Nguồn XML/tab chỉ có trên cặp dương nên dùng recall, không diễn giải như precision.

<!-- generated:examples:start -->
- `3_10ecbplus` `e29/e30` (sentence / assault; gold=0, pred=1; INDIRECT): Manifest nối trực tiếp sentence–conviction; assault là hành vi dẫn tới việc kết tội. Mô hình nối tắt sentence–assault thành quan hệ trực tiếp, không xem đây là lỗi nhãn gold.

- `1_14ecbplus` `e2/e9` ('Knows / going back; gold=1, pred=0; COREF): “Knows” ở tiêu đề và “knows everyone” ở thân bài cùng nêu lý do muốn quay lại Betty Ford, nhưng going back cách tiêu đề 5 câu. Mô hình bỏ sót quan hệ nguyên nhân khi cần nối nhắc đến giữa tiêu đề và thân bài.

- `5_1ecbplus` `e2/e38` (shown door / in; gold=1, pred=0; DIST;LONG_DOC;COREF): Shown door ở tiêu đề chỉ việc O’Brien bị sa thải; 54 câu sau, “Cheeks is in” xác nhận người thay thế. Mô hình bỏ sót quan hệ thay thế trong tài liệu 59 câu với cách diễn đạt khác nhau.

- `1_10ecbplus` `e20/e22` (lied / driving; gold=1, pred=0; OTHER): Gold xml nối lied–driving trong câu kể Lohan nói dối cảnh sát rằng mình không lái xe. Nội dung driving nằm dưới phủ định và lời thuật lại, có thể khiến mô hình bỏ quan hệ dương mà XML ghi nhận.

- `4_5ecbplus` `e6/e7` (starring / musicals; gold=1, pred=0; LABEL_NOISE;COREF): Gold tab nối starring–musicals, trong khi XML chỉ nối showcased–musicals; mở rộng .tab nối vị từ starring với chính đối tượng musicals của nó, không phải quan hệ nhân quả. Đây là nhiễu nhãn do mở rộng đồng tham chiếu; giữ nguyên gold theo giao ước.
<!-- generated:examples:end -->

Đã xem các cặp chung event quanh treatment/stir/jail time và sentence/indecency
trong predictions. Cụm lỗi có thể phù hợp với giả thuyết lan truyền nhưng cũng
có thể do ngữ cảnh hoặc trigger khó. Chưa có trace dự đoán từng vòng nên không
gán ITER_PROP chỉ từ kiến trúc. Cần giữ giả thuyết này trong phần giới hạn;
không thay gold hoặc chạy lại GPU chỉ để ép một mã taxonomy xuất hiện.
TV4 đã chốt LABEL_NOISE;COREF cho starring–musicals ở review bổ sung #48:
mở rộng .tab nối vị từ với chính đối tượng của nó. Gold vẫn giữ nguyên;
việc sửa taxonomy không thay annotation nguồn hoặc kết quả benchmark.
