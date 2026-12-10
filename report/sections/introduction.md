# Giới thiệu

## 1. Bài toán

Báo cáo xét bài toán **Document-level Event Causality Identification (ECI)** theo thiết lập *existence*: với mỗi cặp sự
kiện trong một tài liệu, dự đoán có hay không có quan hệ nhân quả, không xét chiều. Kết quả báo riêng cho cặp cùng câu
(Intra), khác câu (Inter) và cả hai (Intra+Inter); độ đo là Precision/Recall/F1 của lớp nhân quả. Dữ liệu là
EventStoryLine (ESC): bản v0.9 (bản các paper dùng) chỉ để reproduce theo thiết lập gốc, bản v1.5 cho mọi so sánh
thống nhất ([Dữ liệu và giao thức](data_protocol.md)).

## 2. Ba phương pháp và các baseline

| Phương pháp | Công bố | Ý tưởng chính | Mã nguồn (commit nhóm dùng) | Số công bố Intra / Inter / Intra+Inter (F1 %, ESC v0.9) |
|---|---|---|---|---|
| DiffusECI | AAAI 2024 | RoBERTa + mô hình khuếch tán sinh biểu diễn nhãn | github.com/hieum98/DisfusECI (`0330e28`) | 71,4 / 60,9 / 63,5 |
| iLIF | ACL 2024 | BERT-base + đồ thị sự kiện cập nhật lặp ("identifying while learning") | github.com/LchengC/iLIF (`d89b026`) | 71,2 / 59,1 / 62,5 (Existence) |
| Dr.ECI | COLING 2025 | LLM nhiều agent, suy luận phân rã (Explorer, Mediator, Reasoner) | github.com/DMIRLAB-Group/Dr.ECI (`d7ac76a`) | 84,1 / 75,6 / 78,3 (PaLM 2, zero-shot, giao thức Zhang et al.) |

Ba phương pháp đại diện cho ba hướng: mô hình sinh (diffusion) trên PLM, mô hình đồ thị trên PLM, và LLM không huấn luyện.
Số của Dr.ECI đo theo giao thức khác nên không đặt cạnh hai mô hình kia. Ba baseline chạy cùng giao thức benchmark:
**RoBERTa-base** (mã DiffusECI tắt diffusion, đối chứng trực tiếp tác động của diffusion), **Vanilla LLM** (hỏi trực tiếp)
và **CoT LLM** (chain-of-thought); ba hệ thống LLM dùng chung một model DeepSeek. Nguồn và tác giả của từng paper ghi trong
`models/<m>/SOURCE.md`.

## 3. Yêu cầu của đề bài và vị trí trong báo cáo

| Yêu cầu | Đáp ứng ở |
|---|---|
| Chọn 2–3 paper SOTA có mã nguồn, nộp giảng viên duyệt | Mục 2 ở trên; danh sách paper đã nộp trước Tuần 1 |
| Reproduce trên dữ liệu paper đã dùng, so với số công bố và giải thích chênh lệch | Bảng tổng hợp ở mục 4; chi tiết ở [DiffusECI](diffusECI.md#2-tái-lập-trên-esc-v09), [iLIF](ilif.md#2-reproduce-esc-v09-tách-existence-và-direction), [Dr.ECI](dreci.md#3-reproduce-trên-esc-v09) và các phụ lục reproduce |
| So sánh trên cùng dữ liệu, cách chia, độ đo, gồm cả baseline | [Dữ liệu và giao thức](data_protocol.md), [Thực nghiệm](experiments.md#3-kết-quả-chính) |
| Thời gian huấn luyện, số tham số, phần cứng | [Thực nghiệm mục 2](experiments.md#2-phần-cứng-thời-gian-và-chi-phí), mục Tài nguyên của từng mô hình, [bảng tài nguyên](../tables/resources.md) |
| Phân tích lỗi và giải thích vì sao từng phương pháp sai | Mục Phân tích lỗi của từng mô hình và [Phân tích lỗi tổng hợp](error_analysis.md) |
| Ghi rõ nguồn và phần nhóm tự viết/sửa | Mục 5 ở dưới |
| Điểm cộng (demo hoặc cải tiến nhỏ) | Ngoài phạm vi đợt nộp này — nhóm chốt tập trung hoàn thiện Mốc 1, không triển khai Mốc 2 ([Thực nghiệm mục 6](experiments.md#6-trạng-thái-mốc-1-và-quyết-định-phạm-vi)) |

## 4. Tóm tắt kết quả reproduce (ESC v0.9)

| Phương pháp | Thiết lập của nhóm | Công bố (F1 %) | Nhóm (F1 %) | Chênh Intra+Inter (điểm) |
|---|---|---|---|---|
| DiffusECI | `roberta-large`, fold đầu, chọn epoch theo dev | 71,4 / 60,9 / 63,5 | Dev: 66,35 / 61,64 / 63,16. Test (topic 37, 41): 40,80 / 40,28 / 40,41 | −0,3 (dev); −23,1 (test) |
| iLIF Existence | 2 lớp trên bộ `exist/` gốc, 5 fold, TB ± ĐLC | 71,20 / 59,10 / 62,50 | 71,82 ± 1,66 / 59,39 ± 4,40 / 62,94 ± 3,17 | +0,44 |
| iLIF Direction | 3 lớp, 5 fold, TB ± ĐLC | 60,00 / 42,80 / 47,80 | 55,89 ± 5,06 / 39,58 ± 3,12 / 44,30 ± 3,05 | −3,50 |
| Dr.ECI | Mẫu 200 cặp giao thức Zhang (100 intra, 100 inter, seed 42); Gemini `gemini-3.5-flash-lite` | 84,10 / 75,60 / 78,30 (PaLM 2) | 88,44 / 82,46 / 85,82 | +7,52 |
| Dr.ECI | Như trên; DeepSeek `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 84,10 / 75,60 / 78,30 (PaLM 2) | 78,13 / 80,00 / 78,97 | +0,67 |

Số lấy từ [DiffusECI mục 2](diffusECI.md#2-tái-lập-trên-esc-v09), [iLIF mục 2](ilif.md#2-reproduce-esc-v09-tách-existence-và-direction)
và [Dr.ECI mục 3](dreci.md#3-reproduce-trên-esc-v09). Chênh lệch = số nhóm − số công bố; ba giá trị −3,50, +7,52 và +0,67
tính từ hai cột trước.

- **DiffusECI:** F1 dev gần số công bố, nhưng cùng checkpoint trên hai topic test giữ riêng thấp hơn khoảng 23 điểm. Giả
  thuyết chính: số công bố là F1 dev chia theo tài liệu, nơi dev có tài liệu cùng topic với train
  ([Phụ lục A, mục 3](reproduce_diffusECI.md#3-nguồn-chênh-lệch)).
- **iLIF:** Existence khớp số công bố khi dùng đúng thiết lập hai lớp; Direction thấp hơn 3,50 điểm, chưa tách được ảnh
  hưởng của seed, tiền xử lý, cấu hình và môi trường ([Phụ lục B](reproduce_ilif.md)).
- **Dr.ECI:** PaLM 2 đã ngừng cung cấp nên nhóm chạy bằng model khác, trên mẫu 200 cặp và với prompt Mediator/Reasoner đã
  sửa; chênh lệch không quy được cho riêng model ([Phụ lục C](reproduce_dreci.md)).

## 5. Phần nhóm tự viết và chỉnh sửa

Mã gốc của từng paper nằm nguyên trạng trong `models/<m>/upstream/` (commit `vendor(...)` riêng). Mọi chỉnh sửa trên mã gốc
được liệt kê kèm lý do trong `CHANGES.md` của từng mô hình; nguồn, commit và giấy phép ghi trong `SOURCE.md`:

| Mô hình | Nguồn | Chỉnh sửa mã gốc | Nhóm tự viết |
|---|---|---|---|
| DiffusECI | [SOURCE.md](../../models/diffusECI/SOURCE.md) | [CHANGES.md](../../models/diffusECI/CHANGES.md) | Adapter manifest, chuyển dự đoán sang giao ước, notebook/launcher, chọn ngưỡng trên dev; wrapper tắt diffusion cho baseline (`models/baselines/roberta_pair/`) |
| iLIF | [SOURCE.md](../../models/ilif/SOURCE.md) | [CHANGES.md](../../models/ilif/CHANGES.md) | Adapter manifest và ánh xạ sự kiện, runner từng fold chọn checkpoint theo dev, checkpoint/resume, scorer Existence độc lập, xuất dự đoán theo giao ước, tổng hợp reproduce 5 fold |
| Dr.ECI | [SOURCE.md](../../models/dreci/SOURCE.md) | [CHANGES.md](../../models/dreci/CHANGES.md) | Adapter manifest → prompt, tích hợp provider và cache, parser/Choose, chấm điểm; runner Vanilla/CoT (`models/baselines/llm_prompting/`) |

Ngoài ra nhóm tự viết toàn bộ phần dùng chung: tải dữ liệu và sinh manifest (`data/scripts/`), đọc/ghi manifest, dự đoán
và cache LLM (`common/`), chấm điểm và kiểm tra định dạng dự đoán (`eval/`), các script phân tích và sinh bảng
(`analysis/`). Mọi bảng số trong báo cáo được sinh bằng các script này từ `predictions/` và `runs/`; lệnh tái tạo ghi ở cuối
từng mục.
