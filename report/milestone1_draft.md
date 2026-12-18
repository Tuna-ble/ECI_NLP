# Báo cáo Mốc 1 — Document-level Event Causality Identification (bản nháp)

> Tệp được tạo bằng `python -m analysis.build_report`. Không chỉnh sửa thủ công: sửa trong các file nguồn (`report/sections/*.md`, `report/tables/resources.md`) rồi chạy lại lệnh.

## Mục lục

- [1. Giới thiệu](#1-giới-thiệu)
- [2. Dữ liệu và giao thức đánh giá](#2-dữ-liệu-và-giao-thức-đánh-giá)
- [3. DiffusECI và baseline RoBERTa-base](#3-diffuseci-và-baseline-roberta-base)
- [4. iLIF — từ reproduce đến benchmark và phân tích lỗi](#4-ilif--từ-reproduce-đến-benchmark-và-phân-tích-lỗi)
- [5. Dr.ECI và các baseline LLM](#5-dreci-và-các-baseline-llm)
- [6. Thực nghiệm](#6-thực-nghiệm)
- [7. Phân tích lỗi tổng hợp và so sánh chéo](#7-phân-tích-lỗi-tổng-hợp-và-so-sánh-chéo)
- [Phụ lục A. Reproduce DiffusECI trên ESC v0.9 (nháp, W2-TV1-03)](#phụ-lục-a-reproduce-diffuseci-trên-esc-v09-nháp-w2-tv1-03)
- [Phụ lục B. Reproduce iLIF trên ESC v0.9 — W2-TV2-04, W3-TV2-07/06](#phụ-lục-b-reproduce-ilif-trên-esc-v09--w2-tv2-04-w3-tv2-0706)
- [Phụ lục C. Reproduction Dr.ECI (zero-shot)](#phụ-lục-c-reproduction-dreci-zero-shot)
- [Phụ lục D. Tài nguyên — W3-TV2-08 đợt 2, bản đủ phạm vi G2 (03/12/2026)](#phụ-lục-d-tài-nguyên--w3-tv2-08-đợt-2-bản-đủ-phạm-vi-g2-03122026)

## 1. Giới thiệu

### 1.1. Bài toán

Báo cáo xét bài toán **Document-level Event Causality Identification (ECI)** theo thiết lập *existence*: với mỗi cặp sự
kiện trong một tài liệu, dự đoán có hay không có quan hệ nhân quả, không xét chiều. Kết quả báo riêng cho cặp cùng câu
(Intra), khác câu (Inter) và cả hai (Intra+Inter); độ đo là Precision/Recall/F1 của lớp nhân quả. Dữ liệu là
EventStoryLine (ESC): bản v0.9 (bản các paper dùng) chỉ để reproduce theo thiết lập gốc, bản v1.5 cho mọi so sánh
thống nhất ([Dữ liệu và giao thức](#2-dữ-liệu-và-giao-thức-đánh-giá)).

### 1.2. Ba phương pháp và các baseline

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

### 1.3. Yêu cầu của đề bài và vị trí trong báo cáo

| Yêu cầu | Đáp ứng ở |
|---|---|
| Chọn 2–3 paper SOTA có mã nguồn, nộp giảng viên duyệt | Mục 2 ở trên; danh sách paper đã nộp trước Tuần 1 |
| Reproduce trên dữ liệu paper đã dùng, so với số công bố và giải thích chênh lệch | Bảng tổng hợp ở mục 4; chi tiết ở [DiffusECI](#32-tái-lập-trên-esc-v09), [iLIF](#42-reproduce-esc-v09-tách-existence-và-direction), [Dr.ECI](#53-reproduce-trên-esc-v09) và các phụ lục reproduce |
| So sánh trên cùng dữ liệu, cách chia, độ đo, gồm cả baseline | [Dữ liệu và giao thức](#2-dữ-liệu-và-giao-thức-đánh-giá), [Thực nghiệm](#63-kết-quả-chính) |
| Thời gian huấn luyện, số tham số, phần cứng | [Thực nghiệm mục 2](#62-phần-cứng-thời-gian-và-chi-phí), mục Tài nguyên của từng mô hình, [bảng tài nguyên](#phụ-lục-d-tài-nguyên--w3-tv2-08-đợt-2-bản-đủ-phạm-vi-g2-03122026) |
| Phân tích lỗi và giải thích vì sao từng phương pháp sai | Mục Phân tích lỗi của từng mô hình và [Phân tích lỗi tổng hợp](#7-phân-tích-lỗi-tổng-hợp-và-so-sánh-chéo) |
| Ghi rõ nguồn và phần nhóm tự viết/sửa | Mục 5 ở dưới |
| Điểm cộng (demo hoặc cải tiến nhỏ) | Ngoài phạm vi đợt nộp này — nhóm chốt tập trung hoàn thiện Mốc 1, không triển khai Mốc 2 ([Thực nghiệm mục 6](#66-trạng-thái-mốc-1-và-quyết-định-phạm-vi)) |

### 1.4. Tóm tắt kết quả reproduce (ESC v0.9)

| Phương pháp | Thiết lập của nhóm | Công bố (F1 %) | Nhóm (F1 %) | Chênh Intra+Inter (điểm) |
|---|---|---|---|---|
| DiffusECI | `roberta-large`, fold đầu, chọn epoch theo dev | 71,4 / 60,9 / 63,5 | Dev: 66,35 / 61,64 / 63,16. Test (topic 37, 41): 40,80 / 40,28 / 40,41 | −0,3 (dev); −23,1 (test) |
| iLIF Existence | 2 lớp trên bộ `exist/` gốc, 5 fold, TB ± ĐLC | 71,20 / 59,10 / 62,50 | 71,82 ± 1,66 / 59,39 ± 4,40 / 62,94 ± 3,17 | +0,44 |
| iLIF Direction | 3 lớp, 5 fold, TB ± ĐLC | 60,00 / 42,80 / 47,80 | 55,89 ± 5,06 / 39,58 ± 3,12 / 44,30 ± 3,05 | −3,50 |
| Dr.ECI | Mẫu 200 cặp giao thức Zhang (100 intra, 100 inter, seed 42); Gemini `gemini-3.5-flash-lite` | 84,10 / 75,60 / 78,30 (PaLM 2) | 88,44 / 82,46 / 85,82 | +7,52 |
| Dr.ECI | Như trên; DeepSeek `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 84,10 / 75,60 / 78,30 (PaLM 2) | 78,13 / 80,00 / 78,97 | +0,67 |

Số lấy từ [DiffusECI mục 2](#32-tái-lập-trên-esc-v09), [iLIF mục 2](#42-reproduce-esc-v09-tách-existence-và-direction)
và [Dr.ECI mục 3](#53-reproduce-trên-esc-v09). Chênh lệch = số nhóm − số công bố; ba giá trị −3,50, +7,52 và +0,67
tính từ hai cột trước.

- **DiffusECI:** F1 dev gần số công bố, nhưng cùng checkpoint trên hai topic test giữ riêng thấp hơn khoảng 23 điểm. Giả
  thuyết chính: số công bố là F1 dev chia theo tài liệu, nơi dev có tài liệu cùng topic với train
  ([Phụ lục A, mục 3](#a3-nguồn-chênh-lệch)).
- **iLIF:** Existence khớp số công bố khi dùng đúng thiết lập hai lớp; Direction thấp hơn 3,50 điểm, chưa tách được ảnh
  hưởng của seed, tiền xử lý, cấu hình và môi trường ([Phụ lục B](#phụ-lục-b-reproduce-ilif-trên-esc-v09--w2-tv2-04-w3-tv2-0706)).
- **Dr.ECI:** PaLM 2 đã ngừng cung cấp nên nhóm chạy bằng model khác, trên mẫu 200 cặp và với prompt Mediator/Reasoner đã
  sửa; chênh lệch không quy được cho riêng model ([Phụ lục C](#phụ-lục-c-reproduction-dreci-zero-shot)).

### 1.5. Phần nhóm tự viết và chỉnh sửa

Mã gốc của từng paper nằm nguyên trạng trong `models/<m>/upstream/` (commit `vendor(...)` riêng). Mọi chỉnh sửa trên mã gốc
được liệt kê kèm lý do trong `CHANGES.md` của từng mô hình; nguồn, commit và giấy phép ghi trong `SOURCE.md`:

| Mô hình | Nguồn | Chỉnh sửa mã gốc | Nhóm tự viết |
|---|---|---|---|
| DiffusECI | [SOURCE.md](../models/diffusECI/SOURCE.md) | [CHANGES.md](../models/diffusECI/CHANGES.md) | Adapter manifest, chuyển dự đoán sang giao ước, notebook/launcher, chọn ngưỡng trên dev; wrapper tắt diffusion cho baseline (`models/baselines/roberta_pair/`) |
| iLIF | [SOURCE.md](../models/ilif/SOURCE.md) | [CHANGES.md](../models/ilif/CHANGES.md) | Adapter manifest và ánh xạ sự kiện, runner từng fold chọn checkpoint theo dev, checkpoint/resume, scorer Existence độc lập, xuất dự đoán theo giao ước, tổng hợp reproduce 5 fold |
| Dr.ECI | [SOURCE.md](../models/dreci/SOURCE.md) | [CHANGES.md](../models/dreci/CHANGES.md) | Adapter manifest → prompt, tích hợp provider và cache, parser/Choose, chấm điểm; runner Vanilla/CoT (`models/baselines/llm_prompting/`) |

Ngoài ra nhóm tự viết toàn bộ phần dùng chung: tải dữ liệu và sinh manifest (`data/scripts/`), đọc/ghi manifest, dự đoán
và cache LLM (`common/`), chấm điểm và kiểm tra định dạng dự đoán (`eval/`), các script phân tích và sinh bảng
(`analysis/`). Mọi bảng số trong báo cáo được sinh bằng các script này từ `predictions/` và `runs/`; lệnh tái tạo ghi ở cuối
từng mục.

## 2. Dữ liệu và giao thức đánh giá

> Mọi số trong mục này sinh từ script, lệnh tái tạo ở mục 8. Chi tiết đầy đủ và lịch sử quyết định: `data/README.md`, `data/checks/report.md`, `docs/contracts.md`.

### 2.1. Hai phiên bản EventStoryLine và vai trò của từng bản

Nhóm dùng EventStoryLine (ESC), repo `tommasoc80/EventStoryLine` ghim ở commit `46edefe`. Hai phiên bản có vai trò khác nhau:

| | ESC v0.9 | ESC v1.5 |
|---|---|---|
| Dùng cho | **Chỉ** reproduce bằng mã và setting gốc của từng repo; kiểm tra quy tắc tạo cặp | Manifest của nhóm: **mọi** so sánh, phân tích lỗi, demo |
| Vì sao | Thống kê trong các paper khớp v0.9 (DiffusECI, iLIF ghi dùng v0.9) | Bản mới nhất; nhãn gồm link của chuyên gia và của crowd |
| Số công bố đặt cạnh | Có (kết quả reproduce) | **Không** — khác dữ liệu, khác cách chia |

Cả hai bản có cùng 258 tài liệu, 22 topic và cùng token; khác nhau ở lớp chú thích (`data/README.md` mục 2):

| | v1.5 (manifest) | v0.9 | Paper (v0.9) |
|---|---:|---:|---:|
| Sự kiện | 5.188 | 5.334 | 5.334 |
| Cặp ứng viên intra / inter | 9.736 / 56.913 | 10.347 / 60.232 | — |
| Cặp nhân quả intra / inter | 2.089 / 4.195 | 1.764 / 3.841 | 1.770 / 3.855 |
| — trong đó chỉ có nhờ `.tab` (intra / inter) | 181 / 3.529 | 176 / 3.186 | — |

v1.5 ít sự kiện hơn (198 span bị bỏ, 52 span mới) nhưng nhiều cặp nhân quả hơn, chủ yếu do link `crowd` (chỉ gán cho sự
kiện cùng câu) và cặp `.tab`. Số cặp nhân quả v0.9 của nhóm thiếu 6 / 14 so với paper; mã DiffusECI trên cùng dữ liệu
cũng cho đúng 1.764 / 3.841, nên chênh lệch không do quy tắc của manifest (nguồn số của paper: chưa xác minh).

### 2.2. Sự kiện, cặp ứng viên và nhãn

- **Sự kiện:** markable `ACTION_*` / `NEG_ACTION_*` có ít nhất một `token_anchor`; span từ anchor đầu đến anchor cuối.
- **Cặp ứng viên:** **mọi** cặp sự kiện trong cùng tài liệu, không thứ tự (e1 đứng trước e2). `intra` khi cùng câu,
  ngược lại `inter`; `sent_dist` = khoảng cách câu.
- **Nhãn (thiết lập existence):** `label = 1` khi hai sự kiện được nối, theo chiều bất kỳ, bởi `PRECONDITION` hoặc
  `FALLING_ACTION` từ **một trong hai nguồn**, giống reader của DiffusECI:
  1. PLOT_LINK trong file XML (`source = "xml"`);
  2. dòng trong file `.tab` của `evaluation_format/full_corpus/<v>/event_mentions_extended/`, tức PLOT_LINK đã mở rộng
     theo đồng tham chiếu ECB+ (`source = "tab"` nếu chỉ có ở đây).
- Ở v1.5, link `experts` và `crowd` đều tính; `relType` rỗng không tính. 106 dòng `.tab` v1.5 trỏ tới span không còn là
  sự kiện bị bỏ qua (mã DiffusECI cũng bỏ).
- Nếu chỉ dùng XML, inter thiếu khoảng 80% cặp dương (v0.9: 655 thay vì 3.841). Vì vậy `source` là một chiều phân tích
  lỗi (`analysis/slices.py`); mô hình không được dùng nó làm đặc trưng.

**Kiểm tra quy tắc trên v0.9** (`data/checks/report.md`): sinh manifest trên v0.9 rồi so theo từng tài liệu với tập cặp
hai repo xuất ra.
- DiffusECI: tập cặp và nhãn **khớp hoàn toàn** (70.579 cặp; `source` trùng ở cả 5.605 cặp dương). 55 cặp mã gốc tạo
  theo hai chiều, 50 cặp trong đó có nhãn mâu thuẫn giữa hai chiều; gộp OR thì khớp.
- iLIF: tập cặp khớp; nhãn lệch 261 cặp, do pickle của tác giả (ví dụ `18_4ecbplus` gán dương 55/55 cặp; 45 cặp có
  PLOT_LINK nhân quả trong XML bị gán 0).
- Kết luận: quy tắc đạt và được áp dụng nguyên cho v1.5. Reproduce iLIF giữ nhãn pickle gốc; benchmark v1.5 dùng nhãn
  manifest chung cho mọi mô hình.

### 2.3. Chia dữ liệu

**Manifest (benchmark v1.5):** chia **theo topic**, tất định, không có seed.
- Dev: 2 topic cuối theo thứ tự số, **37 và 41**; dùng để chọn epoch / ngưỡng, không báo cáo như kết quả test.
- 5 fold trên 20 topic còn lại; mỗi fold test 4 topic liên tiếp, train 16 topic còn lại.

| Split | Topics | Docs | Events | Intra pairs | Inter pairs | Causal intra | Causal inter | Only .tab (intra / inter) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 37, 41 | 25 | 645 | 1254 | 7693 | 245 (19.5%) | 463 (6.0%) | 26 / 373 |
| fold 1 test | 1, 3, 4, 5 | 52 | 988 | 1996 | 10689 | 380 (19.0%) | 765 (7.2%) | 28 / 646 |
| fold 2 test | 7, 8, 12, 13 | 44 | 818 | 1591 | 8968 | 369 (23.2%) | 737 (8.2%) | 33 / 638 |
| fold 3 test | 14, 16, 18, 19 | 44 | 704 | 1550 | 5298 | 379 (24.5%) | 804 (15.2%) | 46 / 711 |
| fold 4 test | 20, 22, 23, 24 | 47 | 690 | 1103 | 4380 | 306 (27.7%) | 724 (16.5%) | 17 / 625 |
| fold 5 test | 30, 32, 33, 35 | 46 | 1343 | 2242 | 19885 | 410 (18.3%) | 702 (3.5%) | 31 / 536 |
| llm_subset | 1, 3, 4, 5 | 52 | 988 | 1996 | 10689 | 380 (19.0%) | 765 (7.2%) | 28 / 646 |

Bảng sinh bằng `python -m data.scripts.split_stats` (manifest v1.0). Tỉ lệ cặp dương inter khác nhau nhiều giữa các
fold: 3,5% ở fold 5 (topic dài, 19.885 cặp inter) so với 16,5% ở fold 4. Vì độ đo cộng dồn TP/FP/FN (mục 5), fold 5
chiếm 40% số cặp inter của 5 fold nhưng chỉ 19% số cặp dương inter; F1 inter micro chịu ảnh hưởng lớn của fold này.

**Repo gốc (chỉ để reproduce và giải thích chênh lệch)** — `data/README.md` mục 5:

| Repo | Test | Dev | Ghi chú |
|---|---|---|---|
| DiffusECI | topic 37, 41 (cố định) | KFold(5) theo **tài liệu** trên 20 topic còn lại, seed 1741 | Paper ghi ngược lại: 37, 41 là dev. Fold 0 của mã = fold 1 của nhóm |
| iLIF | KFold(5, shuffle) theo **tài liệu** trên 233 tài liệu, fold 1 seed 209: 47 tài liệu test | topic 37, 41 | Chọn epoch theo F1 dev |
| Dr.ECI | toàn bộ `full_eventstoryline.csv` theo giao thức Zhang et al. (zero-shot, không chia fold) | — | Reproduce chỉ chạy mẫu 200 cặp (Gemini; bản DeepSeek ở PR #32). Benchmark chạy DeepSeek trên `llm_subset` của manifest |

Benchmark v1.5 dùng split của manifest cho mọi mô hình thông qua adapter (không dùng split của repo).

### 2.4. Tập con LLM (`llm_subset`)

Toàn bộ test fold 1: 52 tài liệu, 12.685 cặp (intra 1.996 / 380 dương; inter 10.689 / 765 dương), thứ tự xáo bằng seed 42
trong `splits.json` (TV4 chốt 20/11/2026). Dr.ECI, Vanilla LLM, CoT LLM chỉ có kết quả trên tập này; các mô hình có huấn
luyện trích `llm_subset.jsonl` từ `fold1.jsonl`, nên mọi phương pháp so được trên cùng một tập. Nếu phần LLM bị cắt vì
trễ, phần đã chạy luôn là một tiền tố của danh sách và tập con được thu hẹp bằng contract-change (Khối B sprint 3).

### 2.5. Độ đo

`eval/eval.py` là script chấm chung duy nhất (`python -m eval.eval --pred predictions/<model_id> ...`):
- Precision / Recall / F1 của **lớp nhân quả**, tính riêng Intra, Inter và Intra+Inter.
- **Micro-average qua fold:** cộng TP/FP/FN của mọi fold rồi mới tính P/R/F1. Đây **không** phải trung bình F1 từng fold.
- Gold lấy từ manifest, không lấy trường `gold` của file dự đoán; mọi cặp manifest của `test_docs` đều được chấm, cặp
  thiếu trong file tính là `pred = 0` (có cảnh báo). File phải qua `eval/validate_predictions.py` (cặp lạ, trùng, sai
  `pair_type` là lỗi).
- Đơn vị là cặp sự kiện **không thứ tự**; giá trị phần trăm, làm tròn 2 chữ số.

Khác với cách chấm của repo gốc (đối chiếu trong `report/tables/eval_crosscheck.md`, W3-TV4-01):
- DiffusECI cộng 1 vào TP, số dự đoán dương và số gold dương trước khi tính P/R (+1 smoothing,
  `trainer.py:126-128`) và chấm theo mẫu của repo (có cặp xuất hiện hai chiều);
- iLIF upstream lấy trung bình số học F1 của từng fold (không phải micro). Reproduce Existence của nhóm train 2 lớp
  trên bộ `exist/` của tác giả như paper; với nhãn 0/1, metric upstream trùng existence. Run 3 lớp (bộ mặc định) chỉ
  dùng cho Direction; existence gộp từ run này (46,79 ở fold 1) chỉ để tham khảo (`reproduce_ilif.md`, PR #37, #39).

### 2.6. Chia theo tài liệu và chia theo topic

Reproduce cho thấy cùng một mô hình được F1 cao hơn hẳn khi dữ liệu đánh giá chia **theo tài liệu**:
- DiffusECI fold 0, cùng checkpoint epoch 17: dev (KFold theo tài liệu) Intra+Inter **63,16**, test topic 37/41 **40,41**
  (`reproduce_diffusECI.md` mục 2).
- iLIF Existence (2 lớp, bộ `exist/`), đủ 5 fold: F1 test (KFold theo tài liệu) **59,26 – 66,97**, trung bình
  **62,94** (công bố 62,5); F1 dev tốt nhất trên topic 37/41 chỉ **47,19 – 47,92** ở cả 5 fold (`best_dev_f1` trong
  `runs/ilif_repro_exist_fold<k>.yaml`, PR #39). Topic 37/41 là dev của iLIF, tức chính tập dùng để chọn epoch (số
  dev là giá trị cao nhất qua 30 epoch, nên đã lạc quan), mà vẫn thấp hơn test của cùng fold 12–20 điểm. Run 3 lớp cho cùng hướng:
  46,79 trên test, 33,36 trên topic 37/41.
- Cùng mô hình iLIF trên benchmark v1.5 chia theo topic: micro 5 fold **34,43** (`predictions/ilif`). Mức này khác
  reproduce cả ở cách chia lẫn dữ liệu (v1.5) và nhãn (manifest thay pickle), nên không quy hết cho cách chia.

Khi chia theo tài liệu, tài liệu đánh giá có thể cùng topic (cùng sự việc, nhiều bài báo về cùng một câu chuyện) với tài
liệu train. Đây có thể là một dạng **rò rỉ topic**. Tuy nhiên đây mới là **giả thuyết**: topic 37/41 có thể vốn khó hơn,
và với các lần chạy hiện có nhóm chưa tách được hai nguyên nhân. Manifest chia theo topic cho cả dev và test nên không có
vấn đề này, nhưng cũng không dùng được để tách hai nguyên nhân (topic 37/41 là dev cố định, và benchmark còn khác reproduce
ở dữ liệu và backbone). Hệ quả cho báo cáo: số trên benchmark v1.5 có thể thấp hơn số công bố; đây là **khác biệt giao
thức**, không đọc như mô hình kém đi.

### 2.7. Giới hạn

- Một seed cho mỗi mô hình; chưa đo phương sai giữa các seed.
- Dev cố định (2 topic, 25 tài liệu) nên chọn epoch / ngưỡng có độ nhiễu lớn. Với DiffusECI-base, mức `score` thay
  đổi theo topic: ngưỡng chọn trên dev 37/41 áp sang test làm micro F1 giảm từ 40,26 xuống 38,79, nên số chính giữ
  ngưỡng 0,5 (`reproduce_diffusECI.md` mục 3.1, `python -m models.diffusECI.scripts.score_threshold`).
- Nhãn `.tab` được mở rộng tự động theo đồng tham chiếu ECB+, có thể chứa nhiễu; slice `source` dùng để xem lỗi tập trung ở
  đâu, không dùng để loại cặp.
- LLM chỉ chấm trên fold 1, nên so sánh LLM với mô hình có huấn luyện chỉ dựa trên 1/5 dữ liệu.

### 2.8. Tái tạo

Chạy từ thư mục `ECI_NLP/`:

```bash
python -m data.scripts.download_esc --version all
python -m data.scripts.build_manifest --esc-version v0.9   # data/checks/manifest_v0.9/
python -m data.scripts.build_manifest --esc-version v1.5   # data/manifest/ (khớp data/manifest/SHA256SUMS)
python -m data.scripts.select_llm_subset --manifest data/manifest --fold 1 --seed 42 --max-requests 82390 --requests-per-pair 6.495 --write
python -m common.manifest_io data/manifest
python -m data.scripts.split_stats                         # bảng mục 3
python -m data.scripts.check_pairs --manifest data/checks/manifest_v0.9 --repo diffusECI=data/checks/diffusECI_pairs_fold1.jsonl --repo ilif=data/checks/ilif_pairs_fold1.jsonl --out data/checks/report.md
```

## 3. DiffusECI và baseline RoBERTa-base

### 3.1. Kiến trúc và đối chứng tắt diffusion

DiffusECI mã hóa ngữ cảnh của mỗi cặp sự kiện bằng RoBERTa và lấy biểu diễn tại vị trí hai trigger. Khi huấn luyện với diffusion, biểu diễn câu mô tả nhãn được thêm nhiễu. Mạng khử nhiễu dự đoán nhiễu dựa trên biểu diễn cặp sự kiện và bước khuếch tán. Khi suy luận, mô hình chạy DDIM từ nhiễu để sinh biểu diễn nhãn, ghép với biểu diễn cặp và đưa qua lớp chiếu cùng bộ phân loại. Baseline tắt diffusion trong cả huấn luyện, đánh giá dev và suy luận. Bộ phân loại nhận trực tiếp hai vector trigger đã nối. [Mã DiffusECI](../models/diffusECI/upstream/diffus_ie/models/trainer.py) · [Baseline RoBERTa-base](../models/baselines/roberta_pair/README.md)

Trên ESC v1.5, cả hai cấu hình dùng `roberta-base`, manifest v1.0, cùng cửa sổ ngữ cảnh, seed 1741, batch 16 và `encoder_lr=3e-6`. Lịch dự kiến là 35 epoch, trong đó DiffusECI dùng năm epoch đầu để warm-up encoder trước khi bật diffusion. Checkpoint được chọn theo F1 trên dev. Thiết lập này kiểm soát backbone và dữ liệu khi so sánh tác động của diffusion. [Run card DiffusECI](../runs/diffusECI_fold1.yaml) · [Run card baseline](../runs/roberta_base_fold1.yaml)

### 3.2. Tái lập trên ESC v0.9

Nhóm tái lập fold đầu của mã gốc bằng `roberta-large`, chạy Intra+Inter và lấy hai lát Intra, Inter từ cùng một lượt. Checkpoint epoch 17 đạt **63,16% F1 tổng trên dev** khi chấm từng cặp, gần **63,5%** của paper. Khi đánh giá trên topic 37 và 41, checkpoint đạt **40,41% F1 tổng**, gồm **40,80% Intra** và **40,28% Inter**. Cách chia KFold theo tài liệu cho phép train và dev có tài liệu cùng topic. Hai topic test được giữ riêng. Kết quả phù hợp với giả thuyết mô hình được lợi khi dev có topic đã gặp trong train, đồng thời độ khó của hai topic test và khác biệt giao thức công bố vẫn có thể góp phần. Lần tái lập một fold chưa tách được các nguyên nhân này. [Báo cáo tái lập](#a2-kết-quả-f1-)

### 3.3. Benchmark 5 fold trên ESC v1.5

| Mô hình | Intra P / R / F1 (%) | Inter P / R / F1 (%) | Intra+Inter P / R / F1 (%) |
|---|---:|---:|---:|
| DiffusECI-base | 49,36 / 52,28 / 50,78 | 34,58 / 35,37 / 34,97 | 39,58 / 40,96 / **40,26** |
| RoBERTa-base | 52,23 / 46,91 / 49,43 | 40,12 / 30,95 / 34,94 | 44,54 / 36,23 / **39,96** |

Micro F1 gộp TP, FP và FN của năm fold. DiffusECI-base có recall tổng cao hơn **4,73 điểm** và precision thấp hơn **4,96 điểm**, cho chênh lệch F1 **+0,30 điểm**. DiffusECI đạt F1 cao hơn ở fold 1–3 và thấp hơn ở fold 4–5. Độ lệch chuẩn mẫu giữa các fold là **12,70 điểm** cho DiffusECI và **14,14 điểm** cho baseline. Tỉ lệ cặp dương trong tập test là **17,28%** ở fold 3 và **18,79%** ở fold 4, so với **5,03–10,47%** ở ba fold còn lại, và cả hai mô hình đều đạt F1 cao nhất ở hai fold này. F1 biến thiên cùng với tập topic test và mật độ cặp nhân quả. Hai yếu tố này có thể góp phần, nhưng mỗi fold còn đổi tập train và checkpoint, và chưa có đối chứng để xác định mức đóng góp của từng yếu tố. Kết quả một seed cho thấy lợi ích F1 nhỏ trong lần chạy này. DiffusECI fold 4 dừng sau 16 epoch và dùng checkpoint tốt nhất ở epoch 10 theo quyết định của TV4. [Bảng chính 5 fold](tables/main_folds.md) · [So sánh theo fold](#a31-benchmark-diffuseci-base-5-fold-trên-manifest-v10-cập-nhật-2026-11-27) · [Run card fold 4](../runs/diffusECI_fold4.yaml)

Thử chọn ngưỡng riêng cho từng fold bằng F1 dev Intra+Inter rồi áp dụng lên test làm micro F1 DiffusECI giảm từ **40,26%** xuống **38,79%**. Chọn ngưỡng riêng cho Intra và Inter trên dev đạt **40,12%**. Nhóm giữ kết quả chính ở ngưỡng **0,5**. Kết quả trên `llm_subset` được trình bày riêng trong bảng so sánh chung. [Phân tích ngưỡng](#a31-benchmark-diffuseci-base-5-fold-trên-manifest-v10-cập-nhật-2026-11-27) · [Bảng so sánh trên tập con](tables/main_llm_subset.md)

### 3.4. Tài nguyên và phần nhóm triển khai

| Mô hình | Tham số thực dùng | Tổng thời gian các phiên 5 fold (phút) | Tổng suy luận từng cặp (phút) | Đỉnh VRAM ghi nhận (GiB) |
|---|---:|---:|---:|---:|
| DiffusECI-base | 168.527.618 | 3.409,8 | 50,27 | 8,98 |
| RoBERTa-base | 125.827.586 | 2.988,0 | 3,80 | 8,74 |

Tổng thời gian lấy từ `time.train_min` của năm run card mỗi mô hình, gồm dev và test upstream cuối lượt. Suy luận từng cặp lấy từ `time.infer_min`. GPU là Tesla T4. VRAM lấy từ `nvidia-smi`. Ở một số phiên có hai GPU hiện diện, số peak trong run card là đỉnh trên các GPU được ghi log. Baseline vẫn khởi tạo khối diffusion và lớp chiếu, nhưng số tham số trong bảng chỉ tính encoder và bộ phân loại thực dùng. [Run card và log](../runs/) · [Bảng tài nguyên của nhóm](#phụ-lục-d-tài-nguyên--w3-tv2-08-đợt-2-bản-đủ-phạm-vi-g2-03122026)

Nhóm tự viết adapter đọc manifest, bộ chuyển dự đoán sang JSONL, notebook và launcher, cùng wrapper tắt diffusion cho baseline. Các bản vá upstream phục vụ cài đặt, tái lập split, giải phóng bộ nhớ, resume và phân biệt dừng sớm với run đã hoàn tất. [Danh mục thay đổi](../models/diffusECI/CHANGES.md)

### 3.5. Phân tích lỗi

Trên năm fold, F1 của DiffusECI giảm từ **50,78%** ở cặp cùng câu xuống **28,43%** ở cặp cách từ sáu câu. Baseline có cùng xu hướng, từ **49,43%** xuống **28,74%**. Recall của DiffusECI trên các cặp dương có nguồn XML là **48,52%**, so với **35,79%** ở nguồn `.tab`. Với baseline, hai mức là **42,65%** và **31,83%**. Các lát cắt mô tả kết quả theo nhóm. Cửa sổ ngữ cảnh quanh trigger có thể bỏ qua thông tin nối hai câu xa và là một giả thuyết cần kiểm tra riêng. [Notebook lát cắt](../analysis/error_analysis.ipynb) · [Bảng lát cắt](#a31-benchmark-diffuseci-base-5-fold-trên-manifest-v10-cập-nhật-2026-11-27)

Mẫu gán nhãn gồm **15 FP và 15 FN** của DiffusECI trên `llm_subset`. Có **25** mẫu cả hai mô hình cùng sai và **5** mẫu chỉ DiffusECI sai. Baseline cũng bỏ sót cả **15 FN** trong mẫu. Các mã xuất hiện nhiều nhất là **COREF (11)**, **IMPLICIT (7)**, **INDIRECT (6)** và **OTHER (5)**. Một mẫu có thể nhận nhiều mã. Các số này mô tả mẫu đã chọn, với FP và FN được lấy cân bằng. [CSV gán nhãn](../analysis/annotations/diffusECI.csv)

| Cặp sự kiện | Nhãn lỗi và diễn giải |
|---|---|
| `1_1ecbplus e28–e32`, *plea–case* | **LABEL_NOISE, cả hai FP.** Văn bản viết *plea deal stemming from … case*. XML nối *deal* với *case*, nên cặp dùng *plea* có khả năng thiếu nhãn. |
| `1_19ecbplus e16–e28`, *stir–attacking* | **TEMPORAL, chỉ DiffusECI FP.** Hai câu nhắc vụ rời Morningside năm 2013 và cáo buộc tại Betty Ford năm 2010. |
| `3_10ecbplus e16–e27`, *escaped–ran* | **COREF, cả hai FN.** XML nối toàn bộ vụ vượt ngục với hành động rời đi nằm trong vụ đó. |
| `1_10ecbplus e4–e7`, *arrest–checked into* | **IMPLICIT, cả hai FN.** Nguy cơ bị bắt là một phần bối cảnh pháp lý giúp suy ra động cơ nhập viện. |
| `5_1ecbplus e20–e37`, *job–gone* | **DIST, LONG_DOC, COREF, cả hai FN.** Hai trigger cách 37 câu. *Gone* đồng tham chiếu với *fire O’Brien* ở câu 17, nơi XML nối *fire* với *job*, nên nhãn `.tab` mở rộng quan hệ qua chuỗi này. |

## 4. iLIF — từ reproduce đến benchmark và phân tích lỗi

Owner: TV2. Số liệu trong các khối đánh dấu được sinh bằng
`python3 -m models.ilif.scripts.make_report_section`; nguồn là predictions,
run card và evidence đã kiểm chứng trong repo. Phần gán taxonomy có AI hỗ trợ;
ngày 03/12/2026, TV2 xác nhận đã tự đọc đủ 30 dòng và chịu trách nhiệm nội dung.
Không dùng nhận định từ văn bản làm bằng chứng về trạng thái bên trong mô hình.

### 4.1. Phương pháp: nhận diện và cập nhật đồ thị sự kiện lặp

[iLIF (Liu, Xiang và Wang, ACL 2024)](https://aclanthology.org/2024.acl-long.210/)
luân phiên nhận diện quan hệ và cập nhật biểu diễn sự kiện. Các cạnh nhân quả
đủ tin cậy tạo thành đồ thị để bổ sung thông tin cấu trúc cho lượt nhận diện
kế tiếp. Hướng cạnh và cấu trúc đồ thị là phần khác với bộ phân loại chỉ đọc
biểu diễn cặp một lần.

Trong [mã tác giả được ghim](../models/ilif/SOURCE.md), BERT-base mã hóa
từng câu; biểu diễn trigger được lấy trung bình trên các token của event.
MLP nhận hai biểu diễn ngữ cảnh và hiệu biểu diễn cấu trúc của cặp. Module
CGE cập nhật đồ thị với các loại cạnh intra/inter; dự đoán mới được dùng để
xây cạnh ở vòng sau. Vòng lặp dừng theo thay đổi dự đoán và giới hạn vòng lặp;
trần thực còn phụ thuộc số câu có event, không suy ra chỉ từ tên cờ cấu hình.
Xem [model.py](../models/ilif/upstream/model/model.py) và
[CGE.py](../models/ilif/upstream/model/CGE.py).

Kiến trúc tạo giả thuyết rằng cạnh sai có thể ảnh hưởng các cặp chung event.
Tuy nhiên, predictions cuối không đủ chứng minh lỗi lan truyền qua từng vòng;
phân tích dưới đây phân biệt dấu hiệu đó với kết luận đã được kiểm nghiệm.

### 4.2. Reproduce ESC v0.9: tách Existence và Direction

Nguồn đầy đủ là [báo cáo reproduce](#phụ-lục-b-reproduce-ilif-trên-esc-v09--w2-tv2-04-w3-tv2-0706). Existence dùng bộ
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

### 4.3. Benchmark ESC v1.5: split topic và metric chung

Benchmark dùng manifest đã đóng băng, huấn luyện nhị phân, dev topic 37/41 và
năm fold trên các topic còn lại. Số chính là micro từ tổng TP/FP/FN; trung bình
F1 từng fold chỉ mô tả biến thiên. Các bảng dưới tính bằng evaluator chung và
đối chiếu [main_folds.md](tables/main_folds.md),
[ilif_manifest.json](tables/ilif_manifest.json) và
[main_llm_subset.md](tables/main_llm_subset.md).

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

### 4.4. Tài nguyên và phần nhóm tự viết/sửa

Nguồn từng run nằm trong [bảng tài nguyên](#phụ-lục-d-tài-nguyên--w3-tv2-08-đợt-2-bản-đủ-phạm-vi-g2-03122026),
[bảng iLIF benchmark](tables/ilif_resources.md) và `runs/ilif_*.yaml`.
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

[CHANGES.md](../models/ilif/CHANGES.md) phân biệt mã tác giả và phần nhóm:
adapter manifest/ánh xạ event, runner từng fold và chọn best theo dev,
checkpoint/resume kèm RNG và xác minh cloud snapshot, scorer Existence độc lập,
export predictions theo giao ước, kiểm candidate/gold/hash, sinh bảng tài nguyên
và các báo cáo. Các công cụ bao quanh mô hình không thay source upstream trong
đợt này. Khác biệt metric ba lớp/gộp hai lớp được kiểm bằng raw predictions,
không suy ngược từ số tổng hợp.

### 4.5. Phân tích lỗi: khoảng cách, đồng tham chiếu và giới hạn ITER_PROP

Nguồn gán nhãn là [ilif.csv](../analysis/annotations/ilif.csv); đọc câu chứa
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

- `1_14ecbplus` `e2/e9` ('Knows / going back; gold=1, pred=0; COREF): “Knows” ở tiêu đề đồng tham chiếu với “knows everyone” ở thân bài, nơi “because she knows everyone there” nêu trực tiếp lý do going back. Nhãn tab mở rộng qua chuỗi Knows ↔ knows everyone; mô hình bỏ sót liên kết đồng tham chiếu này.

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

## 5. Dr.ECI và các baseline LLM

### 5.1. Phương pháp

Dr.ECI nhận dạng quan hệ nhân quả giữa hai sự kiện trong tài liệu theo một pipeline nhiều agent. Bài toán của nhóm là **existence**: dự đoán có/không có quan hệ, không đánh giá chiều nguyên nhân/kết quả. Pipeline gồm:

- **Explorer và Choose:** Explorer hỏi về quan hệ giữa hai sự kiện qua ba cách diễn đạt. Choose đếm số câu trả lời `Yes` thành `q` và giữ cặp khi `q >= 1`. Cặp bị loại được gán `pred = 0` khi chấm trên toàn bộ tập ban đầu, nên có thể tạo FN trước khi tới Reasoner. Mã Choose hiện tại phân biệt phản hồi không phân tích được với phản hồi âm hợp lệ; không coi mọi lỗi định dạng là bằng chứng không có quan hệ. [Choose](../models/dreci/scripts/agent2/choose.py).
- **Mediator:** tìm sự kiện hoặc thực thể liên quan tới cả hai sự kiện đích; Get Mediator trích xuất chúng thành đầu vào trung gian cho Reasoner. Prompt nhóm yêu cầu JSON cuối dạng `{"Mediator": [...]}`, với danh sách rỗng nếu không tìm thấy. [Prompt Mediator](../models/dreci/scripts/agent2/prompt_mediator.py).
- **Reasoner:** xét tám quy tắc: từ ngữ nhân quả tường minh, tín hiệu nhân quả ngầm, thứ tự nhân quả theo tri thức thường thức, đồng tham chiếu của từng sự kiện, chain, collider và fork. Đây là các mẫu suy luận của Dr.ECI; thứ tự thời gian hoặc cùng liên quan một sự kiện chưa đủ để khẳng định nhân quả trong từng ví dụ. Prompt nhóm yêu cầu đánh giá từng rule bằng `Met`/`Not met`, rồi kết thúc bằng JSON `Answer`/`Rules`. [Prompt Reasoner](../models/dreci/scripts/agent3/prompt_resoner.py).

Hai baseline dùng cùng tài liệu, cặp sự kiện và model API:

- **Vanilla:** một lời gọi hỏi trực tiếp liệu hai sự kiện có quan hệ nhân quả, với ngữ cảnh văn bản, `Source` và `Target`. [Prompt câu hỏi](../models/baselines/llm_prompting/prompts/vanilla.txt).
- **CoT:** one-shot chain-of-thought, gồm lời gọi suy luận và lời gọi thứ hai yêu cầu chuẩn hóa câu trả lời cuối thành JSON `{"Answer": "Yes"}` hoặc `{"Answer": "No"}`. [Prompt câu hỏi](../models/baselines/llm_prompting/prompts/cot.txt) và [run card](../runs/cot_llm_subset.yaml).

Phần nhóm tự viết/sửa gồm adapter từ manifest, tích hợp provider/cache, Choose/parser và định dạng phản hồi. Đặc biệt, prompt Mediator đã sửa Subquestion 4; Reasoner đã sửa hướng dẫn trả lời theo rule. Chưa có ablation tách tác động của các thay đổi prompt, nên không xem chúng mặc định chỉ là thay đổi trình bày. Mã tác giả được giữ ở `upstream/`; lịch sử điều chỉnh nằm trong [CHANGES.md](../models/dreci/CHANGES.md#4-quản-lý-prompt-và-điều-chỉnh-định-dạng-phản-hồi-của-dreci).

### 5.2. Thiết lập thực nghiệm

Ba hệ thống LLM chạy trên `llm_subset` của manifest v1.0, ESC v1.5: toàn bộ test fold 1, gồm 52 tài liệu, 12.685 cặp (1.996 intra, 10.689 inter) và 1.145 cặp dương. Run card ghi `seed = 42`, `setting: manifest`, `data: esc_v1.5`, provider DeepInfra và cùng model `deepseek-ai/DeepSeek-V4.1-Flash-1017`. Cấu hình tích hợp dùng `https://api.deepinfra.com/v1/openai`, `temperature = 0`; mã hiện tại đặt thêm `top_p = 0.7`. Các tham số gửi lên API không chứng minh provider áp dụng chúng giống nhau ở mọi chế độ sinh. [Giao thức dữ liệu](#2-dữ-liệu-và-giao-thức-đánh-giá), [bảng G2](tables/main_llm_subset.md), [ngân sách mục 12.3](../docs/api_budget.md#123-model-pinning-cho-các-lần-chạy-mới).

Theo xác nhận của TV3, benchmark Vanilla và CoT trên test fold 1 được chạy bằng [run_experiment_vanilla.py](../models/baselines/llm_prompting/run_experiment_vanilla.py) và [run_experiment_cot.py](../models/baselines/llm_prompting/run_experiment_cot.py). Đối chiếu hai runner và các hàm tạo prompt cho thấy cả hai đánh dấu mention bằng `<source event>` và `<target event>` trong ngữ cảnh, đồng thời đưa hai trigger vào các trường `Source` và `Target`. Việc xác nhận cấu hình thực chạy dựa trên thông tin TV3 cung cấp kết hợp với mã nguồn; commit thực chạy vẫn chưa được ghi nhận trong run card.

Vanilla ghép `Text`, `Source`, `Target` và câu hỏi trực tiếp về quan hệ nhân quả qua [vanilla.build_prompt()](../models/baselines/llm_prompting/vanilla.py). CoT dùng lời gọi đầu gồm các ví dụ hướng dẫn, ngữ cảnh có marker và yêu cầu suy luận từng bước; lời gọi thứ hai đưa lại ngữ cảnh, câu hỏi và kết quả suy luận để yêu cầu câu trả lời JSON `{"Answer": "Yes"}` hoặc `{"Answer": "No"}` qua [các hàm tạo prompt CoT](../models/baselines/llm_prompting/cot.py). Trong output của Vanilla, trường `context` lưu văn bản chưa chèn marker; trường `prompt` mới chứa nội dung có marker được gửi tới API. CoT lưu hai prompt tương ứng tại `prompt_call_1` và `prompt_call_2`.

Cache cục bộ dùng [common/llm_cache.py](../common/llm_cache.py), khóa theo model, messages và tham số; cache hit tái dùng phản hồi thay vì gọi lại API. Cache này khác với **server-side prompt caching** của DeepInfra: dashboard ghi 30,96 triệu cached tokens và mức giảm chi phí phía nhà cung cấp, không phải số cache hit cục bộ. Cấu hình API đọc từ biến môi trường.

Ba prediction cuối đều bao phủ 12.685 cặp và đã qua validator theo run card; `score = null` vì chỉ xuất nhãn 0/1. Vanilla có 269 dòng ban đầu không parse được, sau xử lý lại cache/fallback thành 204 nhãn 0 và 65 nhãn 1. CoT có 4 dòng được xử lý lại từ cache, đều thành nhãn 0. Các số này mô tả hậu xử lý đã thực hiện, không phải phép đo tác động riêng của sửa parser. Nguồn: [Vanilla run card](../runs/vanilla_llm_subset.yaml), [CoT run card](../runs/cot_llm_subset.yaml).

Đây là suy luận API, không có giai đoạn huấn luyện; phần cứng, tham số và VRAM cục bộ được bảng tài nguyên ghi `n/a`. Thời gian benchmark và commit thực chạy chưa được ghi nhận (`unknown`/`null`), không được thay bằng 0 hoặc suy ra từ ước lượng giây/cặp. [Dr.ECI run card](../runs/dreci_llm_subset.yaml) và [bảng tài nguyên G2](#phụ-lục-d-tài-nguyên--w3-tv2-08-đợt-2-bản-đủ-phạm-vi-g2-03122026).

### 5.3. Reproduce trên ESC v0.9

Paper Dr.ECI báo cáo kết quả zero-shot bằng PaLM 2 theo giao thức Zhang et al. (2023). PaLM 2 đã ngừng cung cấp; mã upstream gọi `deepseek-chat`. Nhóm reproduce bằng Gemini `gemini-3.5-flash-lite` và bổ sung một lượt DeepSeek `deepseek-ai/DeepSeek-V4.1-Flash-1017`, trên cùng mẫu 200 cặp của giao thức Zhang, gồm 100 intra và 100 inter, seed 42. Bảng dưới chép từ [reproduce_dreci.md](#phụ-lục-c-reproduction-dreci-zero-shot), nơi có confusion matrix và bằng chứng đối chiếu ID/gold:

| Thiết lập | Intra F1 | Inter F1 | Intra + Inter F1 |
|---|---:|---:|---:|
| Paper, PaLM 2 | 84,10% | 75,60% | 78,30% |
| Gemini, 200 cặp | 88,44% | 82,46% | 85,82% |
| DeepSeek, 200 cặp | 78,13% | 80,00% | 78,97% |

Hai lượt Gemini và DeepSeek có cùng 200 ID, cùng 124 nhãn dương và 76 nhãn âm; cả hai dùng các prompt Mediator/Reasoner đã sửa như nhau theo đối chiếu trong tài liệu reproduce. Gemini chia thành bốn phần 50 cặp do quota, DeepSeek xử lý theo batch 10; đây là cách vận hành trên cùng mẫu. So sánh với PaLM 2 vẫn khác model, quy mô mẫu và prompt/output so với paper; không thể coi chênh lệch F1 là mức cải thiện riêng do thay model. Chưa có confidence interval cho mẫu này.

Base rate cần được tính theo đúng phạm vi: toàn bộ CSV Zhang có 5.684/9.978 cặp dương (56,97%, khoảng 57%); **mẫu reproduce có 124/200 = 62%**; toàn manifest ESC v1.5 có 6.284/66.649 = 9,43%. Riêng `llm_subset` có 1.145/12.685 = 9,03%. Những khác biệt này làm thay đổi precision ngay cả khi tỷ lệ báo nhầm trên cặp âm tương tự nhau; không dùng khoảng 57% thay cho tỷ lệ thực của mẫu 200 cặp.

**Ảnh hưởng của Choose:** Gemini giữ 150/200, lọc 50/200, trong đó có 8 cặp dương và 42 cặp âm; DeepSeek giữ 135/200, lọc 65/200, gồm 16 dương và 49 âm. Các cặp dương bị loại thành FN, đóng góp mức mất recall 8/124 = 6,45 và 16/124 = 12,90 điểm phần trăm trước các lỗi Reasoner khác. Gemini có 149 record Reasoner cho 150 cặp được giữ; tài liệu reproduce đã đối chiếu cặp gold 0 còn lại với bảng rule tổng hợp và xác định nó là TN, thay vì mặc định coi là FN. DeepSeek có đủ 135 record cho 135 cặp được giữ.

Chi tiết khác biệt evaluator với `upstream/core.py`, prompt và bằng chứng nằm ở [reproduce_dreci.md](#phụ-lục-c-reproduction-dreci-zero-shot). Đây là đối chiếu mẫu theo giao thức reproduce ESC v0.9; không đặt cạnh số benchmark v1.5 hoặc số reproduce DiffusECI/iLIF để xếp hạng trực tiếp.

### 5.4. Benchmark trên `llm_subset` và chi phí

Bảng dưới chép số từ **bảng G2 đã đủ sáu hệ thống**, [main_llm_subset.md](tables/main_llm_subset.md), sinh bằng `analysis.make_main_tables`. Tất cả được chấm trên cùng 12.685 cặp, bằng micro P/R/F1 của lớp nhân quả; Intra/Inter là F1 theo `pair_type`. Phân rã TP/FP/FN được đối chiếu với [slices_llm_subset.md](tables/slices_llm_subset.md), sinh bằng `analysis.slices`.

| Mô hình | Intra F1 | Inter F1 | All P | All R | All F1 |
|---|---:|---:|---:|---:|---:|
| DiffusECI-base | 38,61% | 13,71% | 41,42% | 16,86% | 23,96% |
| iLIF | 29,84% | 15,40% | 20,79% | 18,34% | 19,49% |
| RoBERTa-base | 32,91% | 14,00% | 39,53% | 14,85% | 21,59% |
| Dr.ECI | 38,68% | 26,98% | 21,01% | 53,62% | 30,19% |
| Vanilla LLM | 39,19% | 30,59% | 25,26% | 49,08% | 33,35% |
| CoT LLM | 39,25% | 26,14% | 19,58% | 60,35% | 29,57% |

Lệnh có thể dùng để đối chiếu prediction LLM, chỉ in kết quả khi không chỉ định `--out`:

```text
python -B -m analysis.slices --pred predictions/dreci --subset llm_subset
python -B -m analysis.slices --pred predictions/vanilla_llm --subset llm_subset
python -B -m analysis.slices --pred predictions/cot_llm --subset llm_subset
```

Vanilla có F1 tổng cao nhất trong ba LLM (33,35%); CoT có recall cao nhất (60,35%) nhưng precision thấp nhất (19,58%). Dr.ECI đạt 614 TP, 2.308 FP và 531 FN. Ở inter, Dr.ECI có 398 TP/1.787 FP, còn Vanilla có 350 TP/1.173 FP: phần recall tăng đi kèm nhiều FP hơn. Chưa có ablation để quy chênh lệch riêng cho Mediator, Choose hay từng rule.

Cả ba LLM có F1 tổng cao hơn ba mô hình huấn luyện **trên test fold 1 này**. Fold 1 cũng là fold có F1 thấp nhất của các mô hình huấn luyện; không khái quát thứ hạng này sang toàn bộ ESC v1.5 hoặc so với micro 5 fold như cùng phạm vi đánh giá. Xem [Thực nghiệm, mục 4.4](#644-mô-hình-huấn-luyện-so-với-llm-trên-llm_subset).

Chi phí/calls/token dưới đây chép từ [resources.md](#phụ-lục-d-tài-nguyên--w3-tv2-08-đợt-2-bản-đủ-phạm-vi-g2-03122026), ba run card và [api_budget.md, mục 13](../docs/api_budget.md#13-thực-chi--benchmark-llm_subset-w3-tv3-06-cập-nhật-01122026):

| Hệ thống | Calls trong run card | Input tokens | Output tokens | Chi phí (USD) | Nguồn chi phí |
|---|---:|---:|---:|---:|---|
| Dr.ECI | 48.220 | 36.680.000 | 7.700.000 | 4,76 | Dashboard sau lượt Dr.ECI |
| Vanilla LLM | 12.631 | 5.166.031 | 1.327.416 | 0,50 | Phân bổ từ tổng còn lại |
| CoT LLM | 19.702 | 27.197.722 | 1.892.681 | 1,79 | Phân bổ từ tổng còn lại |

Dashboard DeepInfra ngày 30/11 ghi tổng thực chi **7,05 USD**, so với trần nhóm 45 USD. Dr.ECI được ghi trực tiếp ở mốc 28/11; phần còn lại 2,29 USD được chia cho Vanilla/CoT theo tỷ trọng cận trên giá token niêm yết 0,90/3,22 USD. Do provider không tách hóa đơn theo phương pháp, 0,50 và 1,79 USD là khoản **phân bổ**, không phải phép đo độc lập. Tổng cận trên trước cache là 9,98 USD. Theo cách phân bổ này, Dr.ECI tốn khoảng 9,5 lần Vanilla (4,76/0,50), trong khi F1 thấp hơn; chưa có lợi ích chi phí/F1 của pipeline nhiều agent trên subset đã chạy.

Phạm vi kế toán vẫn có giới hạn: dashboard toàn tài khoản ghi 86.320 requests, còn ba run card cộng lại 80.553 calls. Mục 13.3 ngân sách nêu retry/chạy thử/lượt Zhang trong phần chênh và còn ghi việc đối soát chi tiết. Không suy ra số calls đúng bằng số cặp: có cache reuse và retry, nhất là CoT hai lời gọi. Không cộng lại chi phí Zhang ước tính vào tổng dashboard vốn đã bao phủ hoạt động tài khoản.

Mức giảm F1 từ reproduce DeepSeek 78,97% xuống benchmark 30,19% cũng cần đọc cùng phân phối nhãn: reproduce có 17 FP trên 76 cặp âm, trong khi `llm_subset` có 2.308 FP trên 11.540 cặp âm. Tỷ lệ báo nhầm trên cặp âm gần nhau; với nhiều cặp âm hơn, cùng tỷ lệ báo nhầm tạo ra nhiều FP hơn so với số TP. Base rate quan sát giảm từ 62% xuống 9,03%, đi kèm precision giảm từ 84,40% xuống 21,01% và recall giảm từ 74,19% xuống 53,62%. Đây là bằng chứng mô tả sự khác nhau giữa hai tập, chưa phải thí nghiệm kiểm soát để khẳng định một nguyên nhân duy nhất.

### 5.5. Phân tích lỗi

[analysis.slices](../analysis/slices.py) tính metric trên toàn bộ cặp của split, với gold từ manifest; cặp thiếu prediction được tính là dự đoán 0. Script cắt theo `pair_type`, khoảng cách câu (0, 1, 2, 3-5, từ 6 trở lên), tín hiệu từ vựng nhân quả (`cue`/`no_cue`) và nguồn nhãn (`xml`/`tab`). Lát cắt `source` chỉ có positive nên chỉ báo cáo recall; `cue` là heuristic trên câu chứa hai sự kiện, không phải nhãn tay về quan hệ tường minh. Các số dưới đây lấy từ [bảng slices G2](tables/slices_llm_subset.md).

Dr.ECI đạt F1 38,68% trên intra và 26,98% trên inter. Theo khoảng cách câu, F1 là 38,68% ở sent_dist 0, 25,90% ở 1, 32,13% ở 2, 25,22% ở 3-5 và 25,64% từ 6 câu trở lên. Ở nhóm cách ít nhất 6 câu, recall là 70,09% nhưng precision chỉ 15,69%, cho thấy nhiều dự đoán dương sai ở các cặp xa. F1 giữa cặp có cue và không cue gần nhau (30,93% và 30,07%). Recall theo nguồn nhãn là 56,48% với `xml` và 51,63% với `tab`.

Mẫu TV3 ở [dreci.csv](../analysis/annotations/dreci.csv), đã merge qua PR #47, gồm 30 cặp lỗi, chia đều 15 FP/15 FN và 15 intra/15 inter. Các mã theo [contracts.md, mục 7](../docs/contracts.md#7-file-gán-nhãn-lỗi); một cặp có thể mang nhiều mã. Ba FP mang mã **TEMPORAL** minh họa việc nhầm trình tự kể chuyện hoặc đồng hiện với nhân quả. Những FN gán `COREF`, `IMPLICIT` và `INDIRECT` đòi hỏi nối các lần nhắc hoặc suy ra quan hệ trung gian. Mẫu được cân bằng để phân tích định tính, không dùng tỷ lệ các mã để ước lượng tần suất lỗi trên toàn subset. Bảng nối nhãn với mẫu hình dự đoán được sinh tại [cross_errors.md, mục 5](tables/cross_errors.md#5-nối-với-gán-nhãn-lỗi).

Năm ví dụ dưới đây giữ đúng mã và nội dung giải thích của bản annotation đã merge. FP/FN được xác định theo gold hiện tại; `LABEL_NOISE` là nghi vấn của người gán nhãn, không phải gold đã được sửa:

| Cặp | Dự đoán | Mã lỗi | Giải thích |
|---|---|---|---|
| `1_12ecbplus` e6/e15 | FP | TEMPORAL | Việc vào cơ sở cai nghiện và chuyến bay về New York được kể nối tiếp nhau, nhưng văn bản không nói sự kiện đầu gây ra sự kiện sau. |
| `3_11ecbplus` e8/e14 | FP | LABEL_NOISE | Nhãn âm có thể bỏ sót việc cuộc trốn thoát dẫn đến hậu quả kỷ luật cho nhân viên; cần xem đây là ca nghi nhiễu nhãn thay vì khẳng định mô hình suy luận sai. |
| `3_11ecbplus` e8/e40 | FN | COREF | `escape` e8 và `escaped` e20/e41 nhắc cùng vụ trốn; `drove` e40 nhắc lại `driving` e22. XML nối e20-e22, còn `.tab` mở rộng quan hệ qua hai chuỗi đồng tham chiếu sang e8-e40. |
| `5_2ecbplus` e1/e27 | FN | DIST;LONG_DOC;COREF | `take over` e1 đồng tham chiếu với `return` e26; XML nối e26 với `surprise` e27. Nhãn `.tab` mở rộng qua chuỗi này, với hai sự kiện cách 28 câu trong tài liệu dài. |
| `1_10ecbplus` e13/e16 | FN | INDIRECT | Vụ án lái xe dẫn tới quản chế rồi mới tới vi phạm quản chế. Quan hệ giữa `case` và `violation` đi qua `probation`; không đủ căn cứ coi gold dương là nhiễu. |

**Giới hạn lưu trữ bằng chứng và quy lỗi theo stage:** raw stage output và API cache đầy đủ của benchmark được lưu ngoài repo do dung lượng lớn và giới hạn kích thước tệp, như ghi trong [run card Dr.ECI](../runs/dreci_llm_subset.yaml). Các artifact đưa vào repo chưa có thống kê số cặp được Choose giữ/loại trên toàn bộ `llm_subset`; prediction chuẩn chỉ chứa kết quả cuối. Vì vậy, báo cáo chưa định lượng tỷ lệ lọc Choose trên 12.685 cặp hoặc phân biệt FN phát sinh tại Choose với FN tại Reasoner. Các tỷ lệ 50/200 và 65/200 ở Mục 3 chỉ được diễn giải trong phạm vi mẫu reproduce 200 cặp; số calls và số `pred = 0` cũng không đủ để suy ra thống kê Choose benchmark. Đây là giới hạn bằng chứng có thể đối chiếu từ repo; các metric benchmark vẫn được tính trên prediction chuẩn của toàn bộ `llm_subset`.

**Nguồn đối chiếu:** [reproduce](#phụ-lục-c-reproduction-dreci-zero-shot), [benchmark G2](tables/main_llm_subset.md), [tài nguyên G2](#phụ-lục-d-tài-nguyên--w3-tv2-08-đợt-2-bản-đủ-phạm-vi-g2-03122026), [slices G2](tables/slices_llm_subset.md), [ngân sách](../docs/api_budget.md), [annotation TV3](../analysis/annotations/dreci.csv) và ba run card [Dr.ECI](../runs/dreci_llm_subset.yaml), [Vanilla](../runs/vanilla_llm_subset.yaml), [CoT](../runs/cot_llm_subset.yaml). Các bảng/nhãn nguồn được giữ nguyên; phần này tổng hợp kết quả và ghi rõ các giới hạn bằng chứng còn lại.

## 6. Thực nghiệm

Mục này so sánh sáu hệ thống trên cùng một giao thức: ba mô hình huấn luyện (DiffusECI-base, RoBERTa-base, iLIF) chạy
đủ 5 fold của manifest v1.0 trên ESC v1.5, và ba hệ thống LLM không huấn luyện (Dr.ECI, Vanilla LLM, CoT LLM) chạy trên
`llm_subset`, tức toàn bộ test fold 1. Dữ liệu, cách chia và độ đo ở [Dữ liệu và giao thức](#2-dữ-liệu-và-giao-thức-đánh-giá). Chi tiết
từng mô hình ở [DiffusECI](#3-diffuseci-và-baseline-roberta-base), [iLIF](#4-ilif--từ-reproduce-đến-benchmark-và-phân-tích-lỗi) và [Reproduce Dr.ECI](#phụ-lục-c-reproduction-dreci-zero-shot).

Mọi con số trong mục này chép từ bảng sinh bằng script hoặc từ run card, có link tới nguồn ở cuối mỗi đoạn:
[main_folds.md](tables/main_folds.md), [main_llm_subset.md](tables/main_llm_subset.md) (`analysis.make_main_tables`),
[slices_llm_subset.md](tables/slices_llm_subset.md) (`analysis.slices`) và `runs/*.yaml`. Phép tính thêm (hiệu,
tỉ số) ghi rõ cách tính.

### 6.1. Hệ thống và cấu hình

| Hệ thống | Mô hình nền | Cách chạy trên benchmark | Chọn checkpoint / ngưỡng | Run card |
|---|---|---|---|---|
| DiffusECI-base | `roberta-base` | Huấn luyện nhị phân, 35 epoch (5 epoch đầu warm-up encoder), batch 16, `encoder_lr` 3e-6, seed 1741 | F1 dev (topic 37, 41); ngưỡng 0,5. Fold 4 dừng sớm sau 16 epoch, dùng checkpoint epoch 10 theo quyết định của TV4 | `runs/diffusECI_fold{1..5}.yaml` |
| RoBERTa-base | `roberta-base` | Như DiffusECI-base nhưng tắt diffusion (đối chứng ablation) | Như trên | `runs/roberta_base_fold{1..5}.yaml` |
| iLIF | `bert-base-uncased` | Huấn luyện nhị phân, 30 epoch, batch 1, `lr` 1e-4, `t_lr` 2e-5 | F1 dev (topic 37, 41) | `runs/ilif_fold{1..5}.yaml` |
| Dr.ECI | DeepSeek-V4.1-Flash-1017 (DeepInfra) | Pipeline nhiều agent: Explorer → Choose → Mediator → Reasoner; cặp bị Choose loại tính `pred = 0` | Không có (zero-shot) | `runs/dreci_llm_subset.yaml` |
| Vanilla LLM | Như Dr.ECI | Một lời gọi hỏi trực tiếp mỗi cặp | Không có | `runs/vanilla_llm_subset.yaml` |
| CoT LLM | Như Dr.ECI | Chain-of-thought với 8 ví dụ minh họa (upstream gọi là one-shot), hai lời gọi mỗi cặp | Không có | `runs/cot_llm_subset.yaml` |

Ba hệ thống LLM dùng chung một model ID, gọi qua cache của nhóm với `temperature = 0` (quy tắc chung của nhóm, `docs/ai_rules.md`). DiffusECI-base và
RoBERTa-base giữ chung backbone, dữ liệu, cửa sổ ngữ cảnh và siêu tham số, nên chênh lệch giữa hai dòng này là tác động
của diffusion trong một seed. Ba mô hình huấn luyện xuất `score` cho mọi cặp; ba hệ thống LLM chỉ có nhãn 0/1
(`score = null`).

### 6.2. Phần cứng, thời gian và chi phí

| Hệ thống | Phần cứng | Tổng `train_min` 5 fold (phút) | Đỉnh VRAM (GiB) | Lời gọi API | Token vào / ra | Chi phí (USD) |
|---|---|---:|---:|---:|---:|---:|
| DiffusECI-base | Tesla T4 | 3.409,8 (fold 4 dừng sớm ở 16 epoch) | 7,57–8,98 | — | — | — |
| RoBERTa-base | Tesla T4 | 2.988,0 | 7,31–8,74 | — | — | — |
| iLIF | Tesla T4 | 411,8 | 7,94–7,98 | — | — | — |
| Dr.ECI | API | không ghi | — | 48.220 | 36,68 M / 7,70 M | 4,76 (đo trực tiếp) |
| Vanilla LLM | API | không ghi | — | 12.631 | 5,17 M / 1,33 M | 0,50 (phân bổ) |
| CoT LLM | API | không ghi | — | 19.702 | 27,20 M / 1,89 M | 1,79 (phân bổ) |

Thời gian huấn luyện là tổng `time.train_min` của 5 run card mỗi mô hình (gồm cả đánh giá dev/test cuối lượt của
upstream). DiffusECI-base tốn khoảng 8,3 lần thời gian iLIF (3.409,8 / 411,8). Tổng thực chi DeepInfra cho cả ba hệ thống
LLM là **7,05 USD**, dưới trần 45 USD đã duyệt ở G1. Chi phí Dr.ECI đọc trên dashboard ngay sau khi Dr.ECI chạy xong; DeepInfra
không tách hóa đơn theo phương pháp, nên phần còn lại (2,29 USD) được chia cho Vanilla và CoT theo tỉ lệ giá niêm yết của
token (ghi trong `notes` của hai run card). Thời gian chạy và `repo_commit` của ba lần chạy LLM không được ghi lại.
[Bảng tài nguyên](#phụ-lục-d-tài-nguyên--w3-tv2-08-đợt-2-bản-đủ-phạm-vi-g2-03122026) · [Run card](../runs/)

### 6.3. Kết quả chính

#### 6.3.1. Ba mô hình huấn luyện, 5 fold

| Mô hình | Intra P / R / F1 (%) | Inter P / R / F1 (%) | Intra+Inter P / R / F1 (%) | F1 TB ± ĐLC theo fold |
|---|---:|---:|---:|---:|
| DiffusECI-base | 49,36 / 52,28 / 50,78 | 34,58 / 35,37 / 34,97 | 39,58 / 40,96 / **40,26** | 39,48 ± 12,70 |
| RoBERTa-base | 52,23 / 46,91 / 49,43 | 40,12 / 30,95 / 34,94 | 44,54 / 36,23 / **39,96** | 38,66 ± 14,14 |
| iLIF | 53,62 / 44,20 / 48,45 | 24,87 / 35,40 / 29,22 | 31,27 / 38,31 / **34,43** | 35,14 ± 14,22 |

| F1 Intra+Inter (%) | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---:|---:|---:|---:|---:|
| DiffusECI-base | 23,96 | 36,56 | 48,87 | 55,54 | 32,45 |
| RoBERTa-base | 21,59 | 31,17 | 48,55 | 57,10 | 34,87 |
| iLIF | 19,49 | 29,66 | 45,67 | 53,98 | 26,92 |

Số chính là micro (cộng TP/FP/FN qua 5 fold). Trung bình ± độ lệch chuẩn mẫu của F1 từng fold chỉ để thấy biến thiên.
[main_folds.md](tables/main_folds.md)

![F1 Intra+Inter theo fold](figures/main_f1_by_fold.png)

#### 6.3.2. Sáu hệ thống trên `llm_subset` (test fold 1: 52 tài liệu, 12.685 cặp, 1.145 cặp dương)

| Hệ thống | Intra P / R / F1 (%) | Inter P / R / F1 (%) | Intra+Inter P / R / F1 (%) | Chi phí (USD) |
|---|---:|---:|---:|---:|
| DiffusECI-base | 45,23 / 33,68 / 38,61 | 35,52 / 8,50 / 13,71 | 41,42 / 16,86 / **23,96** | — |
| RoBERTa-base | 41,27 / 27,37 / 32,91 | 37,08 / 8,63 / 14,00 | 39,53 / 14,85 / **21,59** | — |
| iLIF | 39,57 / 23,95 / 29,84 | 15,26 / 15,56 / 15,40 | 20,79 / 18,34 / **19,49** | — |
| Dr.ECI | 29,31 / 56,84 / 38,68 | 18,22 / 52,03 / 26,98 | 21,01 / 53,62 / **30,19** | 4,76 |
| Vanilla LLM | 30,20 / 55,79 / 39,19 | 22,98 / 45,75 / 30,59 | 25,26 / 49,08 / **33,35** | 0,50 |
| CoT LLM | 28,47 / 63,16 / 39,25 | 16,79 / 58,95 / 26,14 | 19,58 / 60,35 / **29,57** | 1,79 |

[main_llm_subset.md](tables/main_llm_subset.md) · [slices_llm_subset.md](tables/slices_llm_subset.md)

![F1 Intra và Inter](figures/main_f1_intra_inter.png)

### 6.4. Nhận xét

#### 6.4.1. Tác động của diffusion (DiffusECI-base so với RoBERTa-base)

Trên 5 fold, DiffusECI-base hơn baseline **+0,30 điểm F1** (40,26 so với 39,96): recall cao hơn 4,73 điểm, precision thấp
hơn 4,96 điểm. DiffusECI thắng ở fold 1–3 và thua ở fold 4–5; trên `llm_subset` mức chênh là +2,37 điểm (23,96 so với
21,59). Cả hai mới chạy một seed và độ lệch chuẩn giữa các fold (12,70 và 14,14 điểm) lớn hơn nhiều so với mức chênh, nên
chỉ kết luận được: trong lần chạy này, diffusion đổi một phần precision lấy recall và cho lợi ích F1 nhỏ. Chi phí đi kèm là
thời gian huấn luyện gấp khoảng 1,31 lần (3.035,8 / 2.314,9 phút, tính trên fold 1, 2, 3, 5, nơi cả hai mô hình chạy đủ
35 epoch; fold 4 của DiffusECI dừng sớm ở 16 epoch nên không so tổng 5 fold) và thêm 42,7 triệu tham số. Phân tích chi tiết ở
[DiffusECI](#33-benchmark-5-fold-trên-esc-v15).

#### 6.4.2. Intra, Inter và biến thiên giữa các fold

Cả ba mô hình huấn luyện đều có F1 Inter thấp hơn Intra 14–19 điểm trên 5 fold (DiffusECI 50,78 → 34,97; RoBERTa 49,43 →
34,94; iLIF 48,45 → 29,22). F1 thay đổi mạnh theo fold: cả ba đạt cao nhất ở fold 3–4, nơi tỉ lệ cặp dương inter là 15,2% và
16,5%, và thấp nhất ở fold 1 (7,2% dương inter). Tuy vậy fold 5 có tỉ lệ dương inter thấp nhất (3,5%) mà F1 của cả ba
mô hình vẫn cao hơn fold 1, nên F1 không tăng đều theo mật độ cặp dương. Thứ hạng giữa ba mô hình không ổn định theo fold (RoBERTa-base cao nhất ở
fold 4–5), nên các kết luận so sánh dựa trên số micro 5 fold, không dựa trên một fold. Mỗi fold đổi cả tập topic test, tập
train và checkpoint, nên chưa tách được ảnh hưởng của mật độ nhãn với độ khó của topic. [Bảng chia dữ liệu](#23-chia-dữ-liệu)

#### 6.4.3. iLIF thấp hơn hai mô hình RoBERTa

iLIF kém RoBERTa-base 5,53 điểm F1 micro (34,43 so với 39,96), chủ yếu ở Inter: precision Inter 24,87% so với 40,12%. Trên
fold 1, iLIF có 661 FP inter so với 112 của RoBERTa-base và 118 của DiffusECI-base; recall inter vì thế cao nhất trong ba
mô hình huấn luyện (15,56%), nhưng precision tổng chỉ còn 20,79%. Ở Intra, nơi lan truyền liên câu ít tác động, iLIF vẫn thấp
hơn RoBERTa-base trên fold 1 (29,84 so với 32,91), nhưng cao hơn về precision Intra 5 fold (53,62% so với 52,23%). Hai giả
thuyết: (1) backbone khác (`bert-base-uncased` so với `roberta-base`); (2) cạnh sai trong đồ thị lặp ảnh hưởng tới các cặp
chung sự kiện. Dự đoán cuối không đủ để chứng minh (2) — xem [iLIF mục 5](#45-phân-tích-lỗi-khoảng-cách-đồng-tham-chiếu-và-giới-hạn-iter_prop).

**Kiểm chứng giả thuyết (1): iLIF với encoder `roberta-base`.** Nhóm huấn luyện lại iLIF trên cùng manifest, 5 fold, dev,
seed 209, 30 epoch và siêu tham số của iLIF (`t_lr` 2e-5), chỉ thay encoder và tokenizer (model ID `ilif_roberta`,
`runs/ilif_roberta_fold{1..5}.yaml`). Khoảng tin cậy 95% dưới đây là bootstrap ghép cặp theo tài liệu (233 tài liệu test,
2.000 lần); nó đo biến thiên do mẫu test, không đo biến thiên giữa các seed.

- Đổi encoder tăng F1 micro của iLIF từ 34,43 lên 36,63 (+2,20 [0,61; 3,82]; tăng ở 3/5 fold). F1 dev của epoch được chọn
  cao hơn ở cả 5 fold. Bước này giải thích 39,76% khoảng cách giữa iLIF và RoBERTa-base (tính trên F1 chưa làm tròn).
- Phần còn lại là khác biệt phương pháp trên cùng `roberta-base`: RoBERTa-base hơn iLIF-RoBERTa 3,33 điểm [1,06; 5,40],
  DiffusECI-base hơn 3,63 [1,72; 5,58]. Khác biệt nằm ở Inter: Intra của iLIF-RoBERTa (49,96) ngang RoBERTa-base (49,43;
  hiệu −0,53 [−2,58; 1,53]), còn Inter thấp hơn 3,14 điểm [0,36; 5,76], precision Inter 26,34% so với 40,12%.
- Số FP inter trên 5 fold gần như không đổi khi thay encoder (iLIF 3.990, iLIF-RoBERTa 4.186), so với 1.724 của RoBERTa-base
  và 2.497 của DiffusECI-base. Xu hướng báo dương nhiều ở cặp liên câu thuộc về iLIF chứ không thuộc về encoder; thí nghiệm
  này không tách được thành phần nào của iLIF gây ra nó (đồ thị lặp, focal loss, batch một tài liệu).

Trên fold 1 riêng lẻ, iLIF-RoBERTa thấp hơn iLIF (18,46 so với 19,49), nên kết luận chỉ dựa trên micro 5 fold.
[backbone_ablation.md](tables/backbone_ablation.md)

#### 6.4.4. Mô hình huấn luyện so với LLM trên `llm_subset`

Trên fold 1, ba hệ thống LLM đạt F1 29,57–33,35%, cao hơn ba mô hình huấn luyện (19,49–23,96%). Hai họ mô hình sai theo hai
kiểu ngược nhau:

| Họ | Precision tổng | Recall tổng | Recall Inter | Recall cặp dương nguồn `.tab` | Tỉ lệ đoán dương |
|---|---:|---:|---:|---:|---:|
| DiffusECI-base, RoBERTa-base | 39,53–41,42% | 14,85–16,86% | 8,50–8,63% | 8,90–9,50% | 3,39–3,67% |
| Dr.ECI, Vanilla, CoT | 19,58–25,26% | 49,08–60,35% | 45,75–58,95% | 45,55–57,86% | 17,54–27,82% |

Tỉ lệ đoán dương = (TP + FP) / 12.685, tính từ [slices_llm_subset.md](tables/slices_llm_subset.md); tỉ lệ dương thật là
9,03%. iLIF không có trong bảng vì nằm giữa hai nhóm (P 20,79%, R 18,34%). Hai mô hình RoBERTa đoán dương ít hơn tỉ lệ thật và gần như bỏ sót cặp inter cùng cặp có nhãn nhờ mở rộng đồng tham
chiếu (`.tab`, 674/1.145 cặp dương). LLM đoán dương gấp 2–3 lần tỉ lệ thật, bắt được khoảng một nửa số cặp này nhưng kéo
theo nhiều FP.

**Không khái quát kết quả này cho toàn ESC v1.5.** Fold 1 là fold thấp nhất của cả ba mô hình huấn luyện: thấp hơn micro 5 fold
của chính chúng 16,30 (DiffusECI-base), 18,37 (RoBERTa-base) và 14,94 điểm (iLIF). Ở fold 3–4, các mô hình này đạt 45,67–57,10%.
LLM không học từ train nên không bị ảnh hưởng bởi việc topic test chưa từng xuất hiện như mô hình huấn luyện. Muốn
biết LLM có hơn trên toàn tập hay không cần chạy LLM trên các fold khác, việc này nằm ngoài ngân sách và lịch của Mốc 1.

#### 6.4.5. Dr.ECI, Vanilla và CoT

Vanilla LLM có F1 cao nhất (33,35%) và rẻ nhất (0,50 USD). Dr.ECI đạt 30,19% với chi phí khoảng 9,5 lần (4,76 / 0,50) và
3,8 lần số lời gọi (48.220 / 12.631); CoT đạt 29,57%. Ở Intra ba hệ thống gần như ngang nhau (38,68 / 39,19 / 39,25%);
khác biệt nằm ở Inter. Dr.ECI đoán dương 2.185 cặp inter (398 TP, 1.787 FP), Vanilla 1.523 cặp (350 TP, 1.173 FP): Dr.ECI
thêm 48 TP nhưng cũng thêm 614 FP. Ở cặp cách nhau từ 6 câu trở lên, Dr.ECI và CoT có recall 70,09% và 71,03% so với 48,60%
của Vanilla, nhưng F1 cả ba gần bằng nhau (25,64 / 25,63 / 25,12%) vì precision chỉ 15–17%. Trên tập 91% cặp âm, các bước
tìm sự kiện trung gian và suy luận nhiều bước làm tăng recall nhưng không bù được số FP tăng thêm.

**Vì sao Dr.ECI thấp hơn nhiều so với lần reproduce.** Trên mẫu 200 cặp theo giao thức Zhang et al. (62% cặp dương), cùng
model DeepSeek đạt 78,97% F1 (paper: 78,3%), precision 84,40%, với 17 FP trên 76 cặp âm (22,37%). Trên `llm_subset`,
Dr.ECI có 2.308 FP trên 11.540 cặp âm (20,00%). Tỉ lệ báo nhầm trên cặp âm tương đương, nhưng tỉ lệ cặp dương giảm từ 62% xuống
9,03%, nên cùng một tỉ lệ báo nhầm sinh ra nhiều FP hơn hẳn so với TP và precision giảm xuống 21,01%. Recall cũng giảm (74,19% →
53,62%); trên `llm_subset`, recall với cặp dương nguồn `.tab` (51,63%) thấp hơn nguồn XML (56,48%). Hai tập cặp khác nhau
nên so sánh này chỉ mang tính chỉ dẫn; nó cho thấy pipeline được cài đặt đúng và mức giảm chủ yếu do giao thức đánh giá mọi cặp
trong tài liệu. [Reproduce Dr.ECI mục 5](#c5-deepseek-reproduction--zhang-200-pairs-provided-run-evidence)

#### 6.4.6. Tóm tắt

1. Điểm tuyệt đối thấp hơn các paper (63–78% → 20–40%). Cả ba paper đã được tái lập gần số công bố theo thiết lập gốc
   (DiffusECI 63,16% dev, iLIF 62,94%, Dr.ECI 78,97%). Khác biệt giao thức (tách topic giữa train và test, chấm mọi cặp
   trong tài liệu) là nguyên nhân chính được dự đoán. Cùng checkpoint DiffusECI giảm từ 63,16 (dev) xuống 40,41 trên topic
   37/41, nhưng chưa có đối chứng để tách khỏi độ khó của topic, phiên bản dữ liệu và backbone
   ([reproduce DiffusECI](#phụ-lục-a-reproduce-diffuseci-trên-esc-v09-nháp-w2-tv1-03), bảng nguyên nhân dòng 1).
2. Trên cùng giao thức và cùng encoder `roberta-base`, diffusion cho lợi ích F1 nhỏ (+0,30 điểm [−0,93; 1,50], một seed).
   iLIF thấp hơn RoBERTa-base khoảng 5,5 điểm; đổi iLIF sang `roberta-base` thu hẹp được 2,20 điểm (khoảng 40%), phần còn
   lại (3,33 điểm) là do phương pháp và nằm ở FP inter.
3. Trên fold 1, LLM hơn mô hình huấn luyện về F1 nhờ recall; mô hình huấn luyện có precision cao hơn khoảng 1,6–2,1 lần. Pipeline
   nhiều agent của Dr.ECI không hơn prompt trực tiếp trên tập mất cân bằng này, trong khi tốn gấp khoảng 9,5 lần.

### 6.5. Hạn chế

- **Một seed** cho mỗi mô hình huấn luyện. Chênh lệch ở mục 4.3 có khoảng tin cậy bootstrap theo tài liệu, nhưng khoảng này
  không bao gồm biến thiên giữa các seed. `ilif_roberta` giữ `t_lr` 2e-5 của iLIF, không dò lại siêu tham số cho `roberta-base`.
- **`llm_subset` chỉ là fold 1**, cũng là fold khó nhất với mô hình huấn luyện. Fold 1 được chốt ngày 20/11 trước khi có kết
  quả, có tỉ lệ dương (9,03%) gần tỉ lệ của 20 topic chia fold (9,66%) và giữ đúng thứ hạng của ba mô hình huấn luyện so với micro 5 fold, nhưng
  không đại diện cho mức chênh giữa LLM và mô hình huấn luyện. Nếu làm lại với cùng ngân sách, nên lấy mẫu tài liệu đều từ 5 fold.
- **Run card LLM** không ghi thời gian chạy và `repo_commit`; chi phí Vanilla/CoT là phân bổ ước tính. Vanilla có 269 dòng
  ban đầu không phân tích được câu trả lời, đã xử lý lại từ cache (65 thành `pred = 1`, 204 thành `pred = 0`); CoT có 4 dòng
  (đều `pred = 0`). Prompt Vanilla/CoT thực chạy có đánh dấu hai sự kiện trong ngữ cảnh
  ([Dr.ECI mục 2](#52-thiết-lập-thực-nghiệm), theo xác nhận của TV3 và mã runner).
- **Số reproduce (ESC v0.9) và benchmark (ESC v1.5) không đặt cạnh nhau để xếp hạng**: khác phiên bản dữ liệu, cách chia,
  tiền xử lý và cách tổng hợp F1 ([Dữ liệu và giao thức](#27-giới-hạn)).

### 6.6. Trạng thái Mốc 1 và quyết định phạm vi

Toàn bộ thí nghiệm và phân tích của **Mốc 1 (phần bắt buộc)** đã hoàn tất trên nhánh chính và được ghép thành bản nháp đầy đủ:

| Hạng mục Mốc 1 | Trạng thái (07/12/2026) |
|---|---|
| Dự đoán + run card 6 hệ thống, bảng chính, biểu đồ (G2) | Xong (#32, #33, #35, #38, #43, #45 đã merge) |
| Bảng tài nguyên bản đủ (36 run card, `--check` exit 0) | Xong (#49 đã merge) |
| Reproduce 3 paper trên ESC v0.9 và giải thích chênh lệch | Xong (#27, #28, #37, #39, #46 đã merge) |
| Gán nhãn lỗi 3 × 30 mẫu theo chuẩn chung, bảng chéo lỗi, notebook | Xong (#47, #51, #53, #55, #56 đã merge) |
| Bảng taxonomy lỗi và mục phân tích lỗi tổng hợp | Xong (#58 đã merge) |
| Các mục báo cáo (`data_protocol`, `diffusECI`, `ilif`, `dreci`, `experiments`, `error_analysis`) | Đã merge (#42, #50, #52, #54, #57, #58) |
| Giới thiệu (`introduction.md`), script ghép báo cáo và nháp Mốc 1 (`milestone1_draft.md`) | Đang review tại PR #59 |

**Quyết định phạm vi (TV4 chốt ngày 07/12/2026):** nhóm **không triển khai Mốc 2** (demo và mô hình lai), mà tập trung toàn bộ nguồn lực còn lại vào hoàn thiện chất lượng Mốc 1 và hồ sơ nộp bài cuối kỳ (G3 ngày 13/12 và G5 ngày 27/12): chuẩn hóa trình bày/thuật ngữ và dấu thập phân giữa các chương, đọc chéo và phản biện nội bộ, bổ sung chương Kết luận và danh mục tài liệu tham khảo, kiểm chứng lại toàn bộ số liệu từ `predictions/` và `SOURCE.md`/`CHANGES.md`, đồng thời chuẩn bị slide thuyết trình.

Các nhận định về khả năng kết hợp mô hình huấn luyện và LLM (dựa trên `score` đã lưu trong `runs/evidence/` và ngân sách API còn lại 37,95 USD) được giữ lại ở mức thảo luận hướng phát triển tiếp theo trong [Phân tích lỗi mục 4.2](#742-hàm-ý-cho-hướng-kết-hợp-mô-hình-lai-thảo-luận), không triển khai mã nguồn trong đợt nộp này.

### 6.7. Tái tạo

```bash
python -m analysis.make_main_tables                       # main_folds.md, main_llm_subset.md, figures
for m in diffusECI roberta_base ilif dreci vanilla_llm cot_llm; do
  python -m analysis.slices --pred predictions/$m --subset llm_subset; echo
done                                                      # slices_llm_subset.md
python -m analysis.make_resource_table --out report/tables/resources.md
python -m analysis.backbone_ablation --n-boot 2000 --seed 42   # backbone_ablation.md/.json (mục 4.3)
```

## 7. Phân tích lỗi tổng hợp và so sánh chéo

Mục này gộp phân tích lỗi của từng mô hình ([DiffusECI](#35-phân-tích-lỗi),
[iLIF](#45-phân-tích-lỗi-khoảng-cách-đồng-tham-chiếu-và-giới-hạn-iter_prop), [Dr.ECI](#55-phân-tích-lỗi))
để trả lời hai câu hỏi: mỗi họ mô hình sai ở đâu, và lỗi của chúng chồng lên nhau hay bổ trợ nhau. Mục 4 tổng hợp các ca
nghi vấn nhãn và thảo luận hàm ý cho hướng kết hợp mô hình lai (ngoài phạm vi triển khai đợt nộp này).

Mọi con số chép từ ba bảng sinh bằng script: [slices_llm_subset.md](tables/slices_llm_subset.md) (`analysis.slices`),
[error_taxonomy.md](tables/error_taxonomy.md) (`analysis.summarize_errors`) và
[cross_errors.md](tables/cross_errors.md) (`analysis.cross_model`). Phép tính thêm (tỉ số) ghi rõ cách tính. Ký hiệu:
D = DiffusECI-base, I = iLIF, R = RoBERTa-base.

### 7.1. Giao thức

#### 7.1.1. Lát cắt tự động

`analysis.slices` chấm mọi cặp của split với gold lấy từ manifest; cặp thiếu dự đoán tính `pred = 0`, giống `eval.py`. Các
lát cắt gồm: `pair_type` (intra/inter), khoảng cách câu `sent_dist` (0, 1, 2, 3–5, ≥ 6), tín hiệu từ vựng `cue`/`no_cue`
(heuristic: câu chứa hai sự kiện có từ nối nhân quả hay không, không phải nhãn tay) và nguồn nhãn `xml`/`tab` của cặp
dương. Lát cắt nguồn chỉ có cặp dương nên chỉ báo recall. Bảng dưới là sáu hệ thống trên `llm_subset` (test fold 1, 12.685
cặp); lát cắt 5 fold của từng mô hình huấn luyện nằm ở mục riêng của mô hình đó.

| Hệ thống | F1 sd 0 | F1 sd 1 | F1 sd 2 | F1 sd 3–5 | F1 sd ≥ 6 | P / R sd ≥ 6 | Recall `xml` / `tab` |
|---|---:|---:|---:|---:|---:|---:|---:|
| DiffusECI-base | 38,61 | 18,06 | 17,36 | 7,61 | 10,17 | 54,55 / 5,61 | 27,39 / 9,50 |
| RoBERTa-base | 32,91 | 14,97 | 17,57 | 12,24 | 8,62 | 55,56 / 4,67 | 23,35 / 8,90 |
| iLIF | 29,84 | 17,91 | 13,48 | 14,57 | 15,38 | 24,49 / 11,21 | 20,38 / 16,91 |
| Dr.ECI | 38,68 | 25,90 | 32,13 | 25,22 | 25,64 | 15,69 / 70,09 | 56,48 / 51,63 |
| Vanilla LLM | 39,19 | 32,83 | 35,74 | 28,38 | 25,12 | 16,94 / 48,60 | 54,14 / 45,55 |
| CoT LLM | 39,25 | 27,46 | 28,49 | 23,76 | 25,63 | 15,64 / 71,03 | 63,91 / 57,86 |

Đơn vị %. [slices_llm_subset.md](tables/slices_llm_subset.md)

- **Khoảng cách câu tách hai họ mô hình.** Ở cặp cùng câu (sd 0), sáu hệ thống gần nhau (29,84–39,25%). Từ 6 câu trở lên,
  hai mô hình RoBERTa gần như không đoán dương (recall 5,61% và 4,67%, precision trên 54%), còn ba LLM bắt được 48,60–71,03%
  cặp dương nhưng precision chỉ 15,64–16,94%. iLIF nằm giữa: F1 ít giảm theo khoảng cách hơn hai mô hình RoBERTa
  (29,84 → 15,38%).
- **Cặp có nhãn nhờ mở rộng đồng tham chiếu (`.tab`) khó hơn với mô hình huấn luyện.** Recall `tab` của DiffusECI-base và
  RoBERTa-base chỉ khoảng một phần ba recall `xml` (9,50 so với 27,39%; 8,90 so với 23,35%). Với iLIF và ba LLM, khoảng cách
  này nhỏ hơn nhiều.
- **Tín hiệu từ vựng không giải thích được độ khó.** F1 trên `cue` và `no_cue` chênh nhau dưới 2,5 điểm ở năm hệ thống;
  riêng Vanilla LLM có F1 `no_cue` cao hơn `cue` (34,30 so với 28,77%). Heuristic `cue` chỉ dựa trên từ nối nên không tách
  được quan hệ tường minh với quan hệ ngầm; phần này phải dựa vào gán nhãn tay (mục 2).

#### 7.1.2. Gán nhãn tay 90 lỗi

Mỗi mô hình paper có 30 lỗi trên `llm_subset` do thành viên phụ trách gán nhãn: DiffusECI-base (TV1), iLIF (TV2), Dr.ECI
(TV3). Mẫu lấy bằng `analysis.sample_errors` (seed 42): 15 FP và 15 FN, cân bằng thành 15 intra và 15 inter. Chạy lại lệnh
lấy mẫu cho ra đúng 7 cột đầu của cả ba file theo cùng thứ tự. Ba baseline (RoBERTa-base, Vanilla LLM, CoT LLM) không được
gán nhãn; TV1 ghi thêm dự đoán của RoBERTa-base trong phần giải thích của DiffusECI-base.

Mã lỗi theo [giao ước mục 7](../docs/contracts.md#7-file-gán-nhãn-lỗi). Ranh giới giữa các mã do TV4 chốt ngày 03/12
(review PR #51) và áp dụng cho cả ba file (sửa lại ở #51, #55, #47):

| Mã | Gán khi |
|---|---|
| `DIST` | `sent_dist` ≥ 6 (khớp nhóm `>=6` của `analysis.slices`) |
| `LONG_DOC` | tài liệu dài hơn 512 token của manifest; trong `llm_subset` là `5_1`, `5_2`, `5_4`, `5_6` |
| `COREF` | FP: hai trigger chỉ cùng một sự kiện. FN: nhãn có nhờ chuỗi đồng tham chiếu (`.tab`) hoặc XML nối sự kiện bao trùm với sự kiện con; giải thích phải nêu mention trong chuỗi |
| `INDIRECT` | quan hệ cần ít nhất một sự kiện trung gian |
| `IMPLICIT` | quan hệ trực tiếp nhưng không có từ nối nhân quả |
| `TEMPORAL` | FP do nhầm quan hệ trước/sau hoặc cùng lúc thành nhân quả |
| `LABEL_NOISE` | có bằng chứng trong văn bản cho thấy gold sai hoặc thiếu; giải thích phải nêu bằng chứng |
| `ITER_PROP` | lỗi do lan truyền qua các vòng cập nhật đồ thị của iLIF |
| `OTHER` | không mã nào ở trên phù hợp |

Một cặp có thể mang nhiều mã. `analysis.summarize_errors` kiểm cả ba file trước khi đếm (đủ cột, mã thuộc 9 mã, gold ≠ pred,
không trùng cặp) và đếm mỗi cặp một lần cho mỗi mã.

### 7.2. Phân bố lỗi theo taxonomy

| Mã lỗi | DiffusECI-base | iLIF | Dr.ECI | Tổng |
|---|---:|---:|---:|---:|
| DIST | 3 (10,00%) | 3 (10,00%) | 1 (3,33%) | 7 (7,78%) |
| IMPLICIT | 7 (23,33%) | 6 (20,00%) | 5 (16,67%) | 18 (20,00%) |
| INDIRECT | 6 (20,00%) | 8 (26,67%) | 3 (10,00%) | 17 (18,89%) |
| TEMPORAL | 3 (10,00%) | 2 (6,67%) | 3 (10,00%) | 8 (8,89%) |
| COREF | 11 (36,67%) | 9 (30,00%) | 7 (23,33%) | 27 (30,00%) |
| ITER_PROP | 0 | 0 | 0 | 0 |
| LONG_DOC | 2 (6,67%) | 2 (6,67%) | 1 (3,33%) | 5 (5,56%) |
| LABEL_NOISE | 1 (3,33%) | 1 (3,33%) | 6 (20,00%) | 8 (8,89%) |
| OTHER | 5 (16,67%) | 6 (20,00%) | 6 (20,00%) | 17 (18,89%) |
| Số cặp | 30 | 30 | 30 | 90 |

Tỷ lệ = số cặp mang mã / số cặp của cột; tổng một cột vượt 100% vì 12 cặp mang nhiều mã. Bảng tách FP/FN và intra/inter ở
[error_taxonomy.md](tables/error_taxonomy.md) mục 3–4.

1. **FN của cả ba mô hình có chung nguyên nhân: đồng tham chiếu và quan hệ ngầm.** `COREF` là mã nhiều nhất ở cả ba mô hình
   (27/90 cặp), trong đó 22 cặp là FN và 25 cặp là inter. `IMPLICIT` có 18 cặp, tất cả là FN, 14 cặp là intra. Trong 15 FN
   của mỗi mô hình, `COREF` chiếm 7 (D), 8 (I), 7 (Dr.ECI) và `IMPLICIT` chiếm 7, 6, 5. Như vậy các cặp bị bỏ sót chủ yếu là
   cặp có nhãn nhờ nối qua mention đồng tham chiếu (cặp `.tab`, hoặc cặp XML nối sự kiện bao trùm với sự kiện con), hoặc cặp
   cùng câu không có từ nối nhân quả. Với DiffusECI-base và RoBERTa-base, điều này khớp với recall `tab` thấp ở mục 1.1; với
   iLIF và Dr.ECI, recall `tab` và `xml` chênh nhau ít.
2. **FP khác nhau theo họ mô hình.** FP của DiffusECI-base có `COREF` 4 (hai trigger cùng chỉ một sự kiện, ví dụ cụm động từ
   nhẹ + danh từ). FP của iLIF có `INDIRECT` 7/15: mô hình nối tắt hai sự kiện đi qua một sự kiện trung gian. Điều này phù
   hợp với giả thuyết lan truyền qua đồ thị, nhưng không có vết dự đoán từng vòng nên không ai gán `ITER_PROP`
   ([iLIF mục 5](#45-phân-tích-lỗi-khoảng-cách-đồng-tham-chiếu-và-giới-hạn-iter_prop)). FP của Dr.ECI không có
   `COREF`; thay vào đó là `OTHER` 6, `LABEL_NOISE` 5 và `TEMPORAL` 3.
3. **`TEMPORAL` (8 cặp, đều là FP) xuất hiện ở cả ba mô hình**: mô hình đọc trình tự kể chuyện hoặc hai sự kiện đồng thời
   thành nhân quả (ví dụ *died – sleep* ở mục 3.4).
4. **`OTHER` gần như chỉ có ở FP (16/17 cặp).** Đọc phần giải thích, các ca này lặp lại vài mẫu: hai sự kiện là hai hậu quả
   của cùng một vụ việc, hai trigger thuộc cùng một cụm danh từ (*probation violation*), hoặc sự kiện nằm dưới phủ định. Bộ
   mã hiện tại mô tả FN tốt hơn FP; nếu làm lại nên thêm mã cho "cùng nguyên nhân/cùng hậu quả".
5. **`DIST` (7) và `LONG_DOC` (5) ít trong mẫu không có nghĩa khoảng cách không quan trọng.** Theo chuẩn, hai mã này chỉ gán
   cho cặp cách từ 6 câu và cho 4 tài liệu dài, trong khi một nửa mẫu là intra. Ảnh hưởng của khoảng cách đọc từ lát cắt ở
   mục 1.1.
6. **`LABEL_NOISE` dồn ở Dr.ECI** (6 so với 1 và 1), phân tích ở mục 4.1.

Người gán nhãn Dr.ECI dùng ít mã kép hơn (1 cặp nhiều mã, so với 6 của DiffusECI-base và 5 của iLIF), nên chênh lệch tỷ lệ
giữa các cột một phần do cách gán của từng người.

### 7.3. So sánh chéo giữa các mô hình

Bảng A xét ba mô hình huấn luyện trên đủ 5 fold. Bảng B xét thêm Dr.ECI trên `llm_subset`. Định nghĩa nhóm và ví dụ đầy đủ ở
[cross_errors.md](tables/cross_errors.md).

#### 7.3.1. Ba mô hình huấn luyện cùng sai nhiều cặp (Bảng A, 5 fold)

- **Gần một nửa cặp dương bị cả ba bỏ sót**: D✗ I✗ R✗ chiếm 2.507/5.576 cặp dương (44,96%), cao hơn ở inter (49,73%) so với
  intra (35,30%). Ngược lại, chỉ 2,20% cặp âm bị cả ba cùng báo nhầm.
- **D và R sai gần như trên cùng các cặp.** Jaccard tập FN của D/R là 82,27%, FP là 54,43%; hai cặp có iLIF thấp hơn hẳn (FN
  63,32% và 65,94%, FP 23,15% và 22,12%). Điều này khớp với việc D và R chung backbone, dữ liệu và siêu tham số, chỉ khác
  module diffusion.
- **Gộp OR ba mô hình không có lợi.** Đoán dương khi ít nhất một mô hình đoán dương cho recall 55,04% nhưng precision 30,83%,
  F1 39,52%, thấp hơn DiffusECI-base một mình (40,26%). Cách gộp này chỉ có lợi ở intra (54,56% so với 50,78%).

#### 7.3.2. Mô hình huấn luyện và Dr.ECI bổ trợ nhau (Bảng B, `llm_subset`)

Mỗi cặp vào nhóm đầu tiên thỏa theo thứ tự: tất cả đúng → cả ba mô hình paper (D, I, Dr.ECI) cùng sai → chỉ Dr.ECI đúng
(D, I, R đều sai) → chỉ mô hình huấn luyện đúng (Dr.ECI sai, ít nhất một trong D, I, R đúng) → khác.

| Nhóm | Gold 1 (1.145 cặp) | Gold 0 (11.540 cặp) |
|---|---:|---:|
| Tất cả đúng | 41 (3,58%) | 8.502 (73,67%) |
| Cả ba mô hình paper cùng sai | 394 (34,41%) | 44 (0,38%) |
| Chỉ Dr.ECI đúng | 416 (36,33%) | 38 (0,33%) |
| Chỉ mô hình huấn luyện đúng | 137 (11,97%) | 2.264 (19,62%) |
| ↳ trong đó cả D, I, R đều đúng | 22 (1,92%) | 2.005 (17,37%) |
| Khác | 157 (13,71%) | 692 (6,00%) |

- **Với cặp dương, Dr.ECI bắt được nhiều cặp mà mô hình huấn luyện bỏ sót**: 416 cặp chỉ Dr.ECI đúng, so với 137 cặp chỉ mô
  hình huấn luyện đúng. 416 cặp này chiếm 67,75% trong 614 TP của Dr.ECI (416 / 614), phần lớn là inter (301 cặp).
- **Với cặp âm, mô hình huấn luyện sửa được phần lớn FP của Dr.ECI**: Dr.ECI có 2.308 FP; 2.005 cặp trong số đó (86,87% =
  2.005 / 2.308) được cả D, I và R đoán đúng là âm.
- **Lỗi hai họ ít trùng nhau, nhất là FP.** Jaccard FP giữa một mô hình huấn luyện và Dr.ECI chỉ 4,14–7,32%; FN là
  42,88–44,26%. Trong khi đó các cặp mô hình huấn luyện trùng FN 78,02–88,92%, và ba LLM trùng FN 51,83–62,01%, FP
  31,72–51,71%.
- **Gộp OR với Dr.ECI cũng không đủ.** Gộp D + I + R + Dr.ECI cho recall 67,07% nhưng precision 20,18%, F1 31,02%, gần bằng
  Dr.ECI một mình (30,19%). Muốn tận dụng sự bổ trợ, mô hình huấn luyện phải được dùng để **lọc** dự đoán dương của Dr.ECI,
  không phải để cộng thêm dự đoán dương.
- **Phần riêng của pipeline nhiều agent nhỏ.** Cặp Dr.ECI đúng mà cả Vanilla lẫn CoT đều sai chỉ là 44 cặp dương (3,84%) và
  229 cặp âm (1,98%).

#### 7.3.3. Nối với nhãn lỗi

[cross_errors.md mục 5](tables/cross_errors.md#5-nối-với-gán-nhãn-lỗi) đặt 90 cặp gán nhãn vào mẫu hình D/I/R của
Bảng A (trên fold 1):

- Ở mẫu hình **D✗ I✗ R✗**, mã của cả ba file chủ yếu là `COREF` và `IMPLICIT` (DiffusECI-base 7 và 6, iLIF 9 và 5, Dr.ECI 5
  và 4). Lỗi chung của các mô hình huấn luyện vì thế chính là hai nguyên nhân FN ở mục 2.
- Các lỗi Dr.ECI nằm ở mẫu hình **D✓ I✓ R✓** (ba mô hình huấn luyện đều đúng) mang mã `OTHER` 5, `LABEL_NOISE` 5,
  `TEMPORAL` 3, `INDIRECT` 2. Đây là FP của Dr.ECI mà bộ lọc dựa trên mô hình huấn luyện có thể loại.

#### 7.3.4. Ví dụ điển hình

| Nhóm | Cặp | Câu (trigger in đậm) | Ghi chú |
|---|---|---|---|
| Cả ba mô hình huấn luyện cùng sai, FN; cả ba LLM đúng | `1_14ecbplus` e2–e9, inter, sd 5 | Lindsay Lohan Checks Into Betty Ford Rehab – Where She **'Knows** Everyone' … She is interested in **going back** to Betty Ford because she knows everyone there. | `COREF`: *'Knows* ở tiêu đề đồng tham chiếu với *knows everyone* ở thân bài, nơi có *because* |
| Cả ba mô hình huấn luyện cùng sai, FP | `4_4ecbplus` e7–e8, intra | … Esther Williams, **died** on 6th June in her **sleep**. | `TEMPORAL` |
| Chỉ Dr.ECI đúng | `5_1ecbplus` e1–e4, inter, sd 2 | Cheeks **returns** as Sixers' fixer … Billy King … **pushing out** Jim O'Brien … and bringing in Maurice Cheeks … | `COREF`, `IMPLICIT`; Vanilla sai, CoT đúng |
| Chỉ mô hình huấn luyện đúng, FN của LLM | `1_10ecbplus` e13–e16, intra | … after a probation **violation** in a prior drunk driving **case**. | `INDIRECT`: *case* → quản chế → *violation*; cả ba LLM sai |
| Chỉ mô hình huấn luyện đúng, FP của LLM | `1_12ecbplus` e7–e22, inter, sd 3 | … **chickening out** when she got there … the vehicle left without the actress ever **getting out**. | `OTHER`: hai hành động cùng một diễn biến, văn bản không nêu nhân quả; Dr.ECI và CoT đoán dương |

Câu và dự đoán lấy từ [cross_errors.md mục 4](tables/cross_errors.md#4-ví-dụ); mã lỗi từ các file
`analysis/annotations/*.csv`.

### 7.4. Nghi vấn nhãn và hàm ý cho mô hình lai

#### 7.4.1. Tám ca `LABEL_NOISE`

| Mô hình gán | Cặp | Loại | Bằng chứng người gán nêu |
|---|---|---|---|
| DiffusECI-base | `1_1ecbplus` e28–e32 (*plea – case*) | FP | *plea deal stemming from … case*; XML chỉ nối *deal* với *case* |
| iLIF | `4_5ecbplus` e6–e7 (*starring – musicals*), `LABEL_NOISE;COREF` | FN | Nhãn `.tab` nối vị từ *starring* với chính tân ngữ *musicals*; XML chỉ nối *showcased – musicals* |
| Dr.ECI | `1_1ecbplus` e30–e31 | FP | *stemming from* nối thỏa thuận nhận tội với vụ tai nạn |
| Dr.ECI | `1_3ecbplus` e6–e11 | FP | Từ nối *so* nối việc điều trị không đủ với quyết định rời đi |
| Dr.ECI | `3_11ecbplus` e8–e14 | FP | *has led to* nối vụ trốn với việc nhân viên bị kỷ luật |
| Dr.ECI | `3_11ecbplus` e16–e18 | FP | *disciplinary action because of a single incident* |
| Dr.ECI | `3_1ecbplus` e24–e26 | FP | Bị tuyên thêm án sau khi bị kết tội trong cùng vụ |
| Dr.ECI | `5_2ecbplus` e7–e8 | FN | Gold `xml` nối việc giới thiệu Cheeks với buổi họp báo, văn bản chỉ nêu bối cảnh |

Nguồn: cột `explanation` của [diffusECI.csv](../analysis/annotations/diffusECI.csv),
[ilif.csv](../analysis/annotations/ilif.csv), [dreci.csv](../analysis/annotations/dreci.csv).

- Cả 8 ca đều là cặp intra. 6 ca là FP mà người gán cho rằng gold âm bỏ sót quan hệ; 5 trong số đó có từ nối nhân quả
  tường minh trong câu (*stemming from*, *so*, *has led to*, *because of*), ca còn lại là quan hệ kết tội → tuyên án. 2 ca là
  FN mà gold dương bị nghi là thừa, một từ mở rộng `.tab`, một từ XML.
- Năm ca FP của Dr.ECI đều nằm trong mẫu hình D✓ I✓ R✓: ba mô hình huấn luyện đồng ý với gold âm. Có hai cách giải thích,
  chưa tách được: (a) LLM dùng khái niệm nhân quả chung, còn mô hình huấn luyện học theo cách gán nhãn của ESC; (b) người
  gán nhãn Dr.ECI chấp nhận `LABEL_NOISE` dễ hơn hai người còn lại. Nhóm chưa có bước gán nhãn chéo để đo độ đồng thuận.
- Ca của DiffusECI-base (*plea – case*) là phản ví dụ nhỏ cho cách giải thích (a): cả D lẫn R đều đoán dương, tức mô hình
  huấn luyện không đồng ý với gold âm. Ca này và ca Dr.ECI `1_1ecbplus` e30–e31 nằm trong cùng một câu (*a plea deal
  stemming from her June 2012 car accident case*) và được hai người gán nhãn độc lập cùng đánh `LABEL_NOISE`: một điểm
  đồng thuận, dù chưa phải gán nhãn chéo.
- Theo giao ước, gold không được sửa. Mọi số trong báo cáo vẫn tính trên gold gốc; các ca này chỉ là nghi vấn và được nêu
  trong phần hạn chế.

#### 7.4.2. Hàm ý cho hướng kết hợp mô hình lai (thảo luận)

Nhóm chốt không triển khai mô hình lai (Mốc 2) trong đợt nộp này để tập trung hoàn thiện Mốc 1
([Thực nghiệm mục 6](#66-trạng-thái-mốc-1-và-quyết-định-phạm-vi)). Tuy nhiên, nếu phát triển một hệ thống lai
theo ý tưởng dùng `score` của iLIF/DiffusECI-base để lọc cặp ứng viên và **chỉ gọi LLM cho cặp có `score` trong vùng không
chắc chắn** (ngưỡng chọn trên dev; cặp ngoài vùng lấy dự đoán của mô hình huấn luyện), kết quả phân tích lỗi ở trên cho thấy
năm hàm ý kỹ thuật:

1. **Có chỗ để giảm FP và số lời gọi cùng lúc.** Phần lớn FP của Dr.ECI bị cả ba mô hình huấn luyện đoán đúng là âm (2.005 /
   2.308), và FP của hai họ gần như không trùng (Jaccard ≤ 7,32%). Nếu các cặp này rơi vào vùng âm chắc chắn, chúng không
   được gửi cho Dr.ECI: FP giảm và số lời gọi giảm theo, vì 91% cặp của `llm_subset` là âm.
2. **Rủi ro lớn nhất là mất các TP riêng của Dr.ECI.** 416 TP của Dr.ECI (67,75%) là cặp mà cả ba mô hình huấn luyện đoán âm
   ở ngưỡng 0,5, phần lớn là inter, nơi recall của mô hình huấn luyện chỉ khoảng 8–16%. Nếu các cặp này rơi vào vùng âm chắc
   chắn, mô hình lai mất chúng và recall bị kéo về gần mức của mô hình huấn luyện. Ngưỡng dưới của vùng không chắc chắn
   phải thấp hơn nhiều so với 0,5: ở fold 1, trung vị `score` của cặp inter dương của DiffusECI-base chỉ 0,022.

   **Chọn ngưỡng `score` tuyệt đối trên dev không giải quyết được rủi ro này**, ít nhất với DiffusECI-base (đã kiểm ở
   [reproduce DiffusECI mục 3.1](#a31-benchmark-diffuseci-base-5-fold-trên-manifest-v10-cập-nhật-2026-11-27),
   điểm 4). Ngưỡng chọn trên dev (topic 37, 41) áp sang test làm micro F1 5 fold giảm từ 40,26 xuống 38,79; chọn ngưỡng riêng
   cho Intra và Inter được 40,12, vẫn thấp hơn ngưỡng 0,5. Riêng fold 1 (chính là `llm_subset`), checkpoint này không bị dồn
   `score` trên dev (trung vị `score` cặp inter dương 0,129) nhưng bị dồn trên test (0,022); ngưỡng chọn trên dev là 0,62 và
   F1 fold 1 giảm từ 23,96 xuống 18,17. Một vùng không chắc chắn chọn trên dev theo cách này sẽ quá cao so với phân bố
   `score` trên `llm_subset`, nên phần lớn 416 TP riêng của Dr.ECI vẫn rơi vào vùng âm chắc chắn. Mục 3.1 nêu giả thuyết
   (chưa kiểm) là độ hiệu chỉnh `score` thay đổi theo topic trong khi khả năng xếp hạng ổn định (AUC Inter trên test
   0,80–0,85 ở cả 5 fold).

   Hướng thay thế cho công việc tiếp theo, **chưa kiểm**: xác định vùng không chắc chắn theo thứ hạng `score`
   trong từng tài liệu (vd. gửi cho LLM top-k% cặp của mỗi tài liệu) thay vì ngưỡng tuyệt đối, hoặc dùng vùng rộng và chấp
   nhận tốn thêm lời gọi. Các kết quả trên mới kiểm cho DiffusECI-base, chưa kiểm cho iLIF.
3. **Mô hình lai không sửa được FN chung của hai họ.** Ở ngưỡng 0,5, có 394 cặp dương mà D, I và Dr.ECI cùng sai, và gộp OR
   cả bốn hệ thống cũng chỉ đạt recall 67,07%. Các FN do `COREF` và `IMPLICIT` mà cả hai họ cùng mắc vẫn còn nguyên.
4. **Một phần lợi ích của bộ lọc có thể đến từ việc khớp quy ước gán nhãn.** Năm ca `LABEL_NOISE` FP của Dr.ECI sẽ bị loại vì
   mô hình huấn luyện đồng ý với gold. Khi báo cáo mức tăng F1 của mô hình lai, cần nói rõ mức tăng đo trên gold ESC, không
   chứng minh suy luận nhân quả tốt hơn.
5. **Nhánh LLM có thể là Vanilla.** Dr.ECI chỉ đúng riêng 44 cặp dương và 229 cặp âm so với cả Vanilla lẫn CoT, trong khi tốn
   khoảng 9,5 lần chi phí của Vanilla. Bảng chéo hiện chỉ tính D/I/R với Dr.ECI; muốn so trực tiếp cần chạy lại
   `analysis.cross_model` với Vanilla làm hệ thống LLM.

### 7.5. Hạn chế

- **Mẫu nhỏ và cân bằng.** 30 lỗi mỗi mô hình, lấy cân bằng FP/FN và intra/inter; tỷ lệ mã mô tả mẫu, không phải tần suất
  lỗi trên toàn bộ dự đoán, và chưa có khoảng tin cậy.
- **Mỗi mô hình một người gán nhãn**, không có gán nhãn chéo hay độ đồng thuận. Người gán thấy gold, dự đoán và (với
  DiffusECI-base) dự đoán của RoBERTa-base. Chuẩn ranh giới mã được chốt sau lượt gán đầu và các file đã sửa lại theo chuẩn.
- **`ITER_PROP` không được gán** vì không có vết dự đoán từng vòng của iLIF.
- **Ba baseline không được gán nhãn**; so sánh LLM chỉ trên fold 1, so sánh ba mô hình huấn luyện (Bảng A) trên 5 fold.
- **Lát cắt chỉ mô tả.** Các nhóm khác nhau đồng thời về tài liệu, topic và mật độ nhãn; lát cắt không phải thí nghiệm có
  đối chứng.

### 7.6. Tái tạo

```bash
for m in diffusECI roberta_base ilif dreci vanilla_llm cot_llm; do
  python -m analysis.slices --pred predictions/$m --subset llm_subset; echo
done                                                       # slices_llm_subset.md
python -m analysis.sample_errors --pred predictions/<model_id> --subset llm_subset \
  --out <thư mục tạm>/<model_id>.csv                       # so 7 cột đầu với analysis/annotations/<model_id>.csv
python -m analysis.summarize_errors --out report/tables/error_taxonomy.md
python -m analysis.cross_model                             # cross_errors.md, cross_errors.json
```

## Phụ lục A. Reproduce DiffusECI trên ESC v0.9 (nháp, W2-TV1-03)

> Trạng thái: **bản đủ để review** (cập nhật 2026-11-23). Train fold 0 xong (4 phiên Kaggle); đã có F1 dev và F1 test cho Intra / Inter / Intra+Inter từ dự đoán từng cặp, và chi phí. Mục 3.0 (W3-TV1-04) tóm tắt các nguồn chênh lệch kèm trạng thái kiểm chứng. Cập nhật 2026-11-27, mục 3.1 đã có kết quả benchmark đủ 5 fold cho DiffusECI-base và RoBERTa-base.
> Mọi tham chiếu `file:dòng` tính trong `models/diffusECI/upstream/` (commit gốc `0330e28`), trừ khi ghi khác.

### A.1. Thiết lập

| Mục | Paper (Man et al., AAAI 2024) | Nhóm reproduce |
|---|---|---|
| Dữ liệu | ESC **v0.9** (paper ghi rõ ở mục Evaluation Datasets); **mã gốc đọc v1.5** (nguồn 9) | ESC v0.9, `tommasoc80/EventStoryLine@46edefe` (TV4 chốt reproduce trên v0.9, `NOTES.md` mục 11.6) |
| Mã | — | `hieum98/DisfusECI@0330e28` + patch P1–P4 (`models/diffusECI/CHANGES.md`) |
| Backbone | **RoBERTa-base** (12 lớp, 12 head; mục Hyperparameters). Mã và `params.log` dùng `roberta-large` (nguồn 11) | `roberta-large` (`arguments.py:24`, `params.log:13`), theo mã |
| Siêu tham số | Mục Hyperparameters: ε_θ là transformer K = 8 lớp, 8 head; AdamW lr 5e-5; T = 1000, L = 100 bước lấy mẫu; β tuyến tính 1e-4 → 0,02. Không nêu số epoch | khối Intra+Inter trong `params.log:28-35` (`scripts/run_fold.sh`): `diff_depth` 2, lr encoder / diffusion / head = 3e-6 / 5e-5 / 5e-5, 30 epoch + 5 epoch warm-up encoder, T = 1000, L = 100 |
| Batch | 32 (paper); 16 (`params.log:13`) | 8 × tích luỹ gradient 2 = 16 hiệu dụng (batch 16 hết VRAM trên T4) |
| Chia dữ liệu | Paper: 2 topic cuối làm **dev**, 5-fold CV trên 20 topic còn lại. Mã: 2 topic cuối (37, 41) làm **test**, dev là KFold(5) theo tài liệu, seed 1741 (nguồn 2) | như mã, sau P3 (thứ tự file đã sắp xếp) |
| Số fold | `params.log`: `n_fold=5` | chỉ fold 0 (TV4 chốt 2026-11-14: không chạy fold 1–4 trên v0.9) |
| Phần cứng | Không nêu trong bài (paper dẫn tới reproducibility checklist ở Appendix, không có trong bản proceedings) | 1 × T4 16 GB trên Kaggle, fp16 mixed precision, 4 phiên resume (`runs/diffusECI_repro_fold1.yaml`) |
| Độ đo | F1 lớp nhân quả | (a) số repo tự in, chỉ để đối chiếu; (b) P/R/F1 không smoothing từ file dự đoán từng cặp bằng `eval/eval.py` chung qua `models/diffusECI/scripts/score_repro.py`; trùng từng chữ số với `scripts/score_contract.py` |

### A.2. Kết quả (F1, %)

| Cấu hình | Paper (lần chạy riêng) | `params.log` | Nhóm — fold 0, dev | Nhóm — fold 0, test (37/41) | Chênh lệch |
|---|---:|---:|---:|---:|---:|
| Intra | 71.4 | 71.41 (`:23`) | **66.35** (P 66.88, R 65.82) | **40.80** (P 48.03, R 35.47) | −5.1 (dev) / **−30.6** (test) |
| Inter | 60.9 | 60.79 (`:14`) | **61.64** (P 58.27, R 65.43) | **40.28** (P 35.21, R 47.04) | +0.7 (dev) / **−20.6** (test) |
| Intra+Inter | 63.5 | 63.57 (`:32`) | **63.16** (P 60.93, R 65.56); 63.25* trong log train | **40.41** (P 37.82, R 43.38) | −0.3 (dev) / **−23.1** (test) |

P / R của paper (Table 1): Intra 65.3 / 78.3, Inter 61.9 / 59.9, Intra+Inter 63.0 / 64.1. Ablation "RoBERTa" (bỏ diffusion, Table 3, Intra+Inter): 39.3 / 45.5 / 42.2. Trên benchmark v1.5, nhóm chạy DiffusECI và baseline RoBERTa cùng dùng base, nên so sánh đó là bật/tắt diffusion (nguồn 11).

Cột test: dự đoán từng cặp của checkpoint tốt nhất (epoch 17/35) trên topic 37/41, không smoothing, đơn vị là cặp sự kiện không thứ tự (9.514 cặp: 1.348 intra, 8.166 inter; 544 cặp dương). Chạy bằng `scripts/predict_fold.sh` (notebook mục 7, Kaggle T4, suy luận 9,8 phút), chấm bằng `eval/eval.py` chung qua `models/diffusECI/scripts/score_repro.py` (`--manifest data/checks/manifest_v0.9 --expect dev_topics`): `validate_predictions` báo 0 lỗi, 0 cảnh báo trên 9.514 dòng của 25 tài liệu, và P/R/F1 trùng từng chữ số với `scripts/score_contract.py` dùng trước đó. File: `runs/evidence/diffusECI_repro_fold1/` (`diffusECI_repro_test.jsonl` theo giao ước mục 4, `.eval.json`, `.score.json`, `.summary.json`).
- **Kiểm chứng:** tính lại theo độ đo của repo (+1 smoothing) trên cùng dự đoán ra 0,4051282051282052, **trùng từng chữ số** với dòng `RESULT IN FOLD 0` của `main.py` lúc train. Như vậy `predict_pairs.py` tái lập đúng bước test của mã gốc. `dev_md5` trùng lần train (`0373a1c920`).
- **Nhãn gold:** dùng nhãn của repo (`--gold input`); trên cả 9.514 cặp, nhãn này trùng nhãn manifest v0.2 (`data/checks/manifest_v0.9`).
- Ở topic 37/41 không có cặp nào mã gốc tạo theo hai chiều, nên mẫu của repo và cặp không thứ tự là một.

\* Số repo tự in (+1 smoothing, nguồn 5). Dev: epoch tốt nhất 17/35; epoch 18–34 không tốt hơn. Cùng độ đo đó, test là 40.51 (P 37.92, R 43.49).

Cột dev: dự đoán từng cặp của cùng checkpoint (epoch 17) trên 47 tài liệu dev của fold 0 (KFold theo tài liệu, không trùng tài liệu nào với test). 10.876 mẫu của repo gộp thành 10.864 cặp (12 cặp mã gốc tạo theo hai chiều); 935 cặp dương; nhãn gold trùng manifest v0.2 trên mọi cặp. Chạy bằng notebook `TASK = 'predict'`, `SPLITS = 'dev'` trên Kaggle T4 (TV4, 19/11), suy luận 10,3 phút. Tính lại theo độ đo repo (+1 smoothing) trên dự đoán này được 62,97, so với 63,25 trong log train: lệch 0,28 điểm, do DDIM lấy mẫu từ `torch.rand` nên dự đoán phụ thuộc trạng thái RNG (nguồn 13). File: `runs/evidence/diffusECI_repro_fold1/diffusECI_repro_dev.*`, `pairs_dev.jsonl.summary.json`.

**F1 test thấp hơn F1 dev khoảng 23 điểm.** Cùng một checkpoint, dev (KFold trên 20 topic) được 63,25, còn hai topic 37/41 chỉ được 40,41 (40,51 theo độ đo repo). Khoảng cách có ở cả Intra (dev 66,35, test 40,80) lẫn Inter (dev 61,64, test 40,28). Số của paper (63,5) gần như trùng F1 dev của nhóm. Điều này củng cố nguồn 1: số công bố nhiều khả năng là F1 dev từ nhật ký tuning, không phải F1 trên tập test giữ riêng.

Ghi chú:
- Paper và `params.log` có **ba lần chạy riêng** (`--intra`, `--inter`, `--intra --inter`), mỗi lần một bộ siêu tham số. Vì giới hạn GPU, TV4 chốt nhóm chỉ chạy **một lần Intra+Inter** (bộ siêu tham số `params.log:28-35`). Hai dòng Intra và Inter của nhóm tính bằng cách lọc dự đoán từng cặp của lần chạy đó theo `pair_type`, rồi tính bằng `eval/eval.py`. Đây là **khác giao thức gốc** (nguồn 10).
- Smoke test 1 epoch (`runs/diffusECI_smoke.yaml`) có F1 test 30,5 (số của repo). Chỉ dùng để kiểm tra pipeline, không đưa vào bảng.

#### Chi phí huấn luyện (fold 0, Intra+Inter, 35 epoch)

| Phiên (Kaggle) | Người chạy | Epoch | Thời gian | Đỉnh VRAM | Đỉnh RAM | F1 dev tốt nhất đến lúc đó |
|---|---|---|---:|---:|---:|---:|
| 1 | TV1 | 0–9 | 589 phút | 14.687 MiB | 10,0 GB | 60.9 (epoch 4) |
| 2 | TV1 | 10–17 | 533 phút | 14.877 MiB | 19,7 GB | 63.25 (epoch 17) |
| 3 | TV1 | 18–26 | 545 phút | 14.877 MiB | 19,5 GB | 63.25 (không cải thiện) |
| 4 | TV4 | 27–34 + test | 506 phút | 14.877 MiB | 19,5 GB | 63.25 (không cải thiện) |
| **Tổng** | | 35 epoch + test | **2.173 phút (36,2 giờ)** | | | |

- Một epoch (6.281 bước, batch 8 × tích luỹ 2) mất khoảng 62–65 phút trên T4, gồm cả đánh giá dev (DDIM 100 bước). Cả fold khoảng 36–38 giờ GPU, tức 4 phiên Kaggle 12 giờ. Hạn mức GPU Kaggle là 30 giờ/tuần/tài khoản, nên phải dùng hai tài khoản.
- Đỉnh RAM 19,7 GB vượt mức 12,7 GB của Colab miễn phí, nên run này không chạy được trên Colab miễn phí.
- Mô hình có 433 triệu tham số, đều huấn luyện được (`runs/diffusECI_smoke.yaml`). 5 fold đầy đủ trên cả v0.9 và v1.5 cần khoảng 370 giờ T4, vượt xa tài nguyên của nhóm (nguồn 8).

### A.3. Nguồn chênh lệch

Ký hiệu: **[bằng chứng]** đã xác nhận trong mã hoặc dữ liệu; **[giả thuyết]** chưa kiểm chứng.

#### A.3.0. Tóm tắt (W3-TV1-04, 2026-11-23)

Mỗi dòng ứng với nguồn cùng số (1–13) bên dưới, chi tiết và trích dẫn mã ở đó. "Đã kiểm" nghĩa là đã xác nhận trong mã, dữ liệu hoặc lần chạy của nhóm. Số liệu chỉ lấy từ run card và file đã merge (`runs/diffusECI_repro_fold1.yaml`, `runs/evidence/diffusECI_repro_fold1/`, `report/sections/reproduce_ilif.md`). F1 tính theo %. Ảnh hưởng là so với số công bố, hoặc giữa các số của nhóm khi có ghi rõ.

| # | Nguồn | Kiểm chứng | Ảnh hưởng ước tính |
|---|---|---|---|
| 1 | **Dev chia theo tài liệu, test chia theo topic** (dev 63, test 40); số công bố trùng nhật ký tuning `params.log` | Hiện tượng: **đã kiểm** (cùng checkpoint epoch 17: dev 63,25, test 40,51, độ đo repo). Nguyên nhân (topic có trong train hay topic 37/41 vốn khó): **giả thuyết**, chưa tách được. iLIF cũng thấp hơn khi chia theo topic: 33,36 trên topic 37/41, 46,79 trên KFold theo tài liệu (`reproduce_ilif.md`). Số công bố là F1 dev: **giả thuyết** (log Inter có `testing=False`) | **Lớn nhất:** test thấp hơn dev **22,7–22,8 điểm** (63,16 → 40,41 không smoothing). Số công bố 63,5 gần F1 dev của nhóm (63,16 / 63,25). Chưa xác định mức đóng góp của từng nguyên nhân. Benchmark manifest **không tách được** hai nguyên nhân này: topic 37/41 là dev cố định, không thuộc test của fold nào, và benchmark còn đổi dữ liệu (v1.5) và backbone (base). Muốn tách cần thí nghiệm đối chứng, giữ nguyên dữ liệu, backbone và checkpoint, chỉ đổi cách chia (vd. chấm cùng mô hình trên một tập test chia theo tài liệu và một tập chia theo topic, có cùng số tài liệu) |
| 2 | Mã dùng topic 37/41 làm test; paper dùng chúng làm dev | **Đã kiểm** (`data_preparer.py:126-154`, TODO của tác giả ở `:127`) | Quyết định số công bố đo trên tập nào (xem dòng 1); bản thân nó không phải một sai số |
| 3 | Cách chia fold theo `os.listdir` không tái lập được | **Đã kiểm** (6.161 và 6.086 bước/epoch trên hai máy, cùng seed) | Chưa đo. Dev của nhóm khác dev của tác giả; cùng loại dao động với dòng 8 |
| 4 | Không gian tuning trong mã không chứa giá trị của `params.log` | **Đã kiểm** (`main.py:37-45`) | Chưa đo. Có thể có siêu tham số không được ghi lại |
| 5 | **+1 smoothing** của độ đo repo | **Đã kiểm** (`trainer.py:121-136`) | **+0,10** trên test (40,51 có smoothing so với 40,41 không smoothing). Không đáng kể |
| 6 | **55 cặp hai chiều** (50 cặp có nhãn mâu thuẫn giữa hai chiều) | **Đã kiểm** (NOTES.md mục 11.4) | Test topic 37/41: **0** (không có cặp hai chiều). Dev: 12 cặp hai chiều; chấm theo mẫu của repo (10.876 dòng) được 62,94, gộp thành cặp (10.864) được 63,16, tức **+0,22** (`pairs_dev.jsonl.summary.json`, `diffusECI_repro_dev.score.json`). Toàn tập v0.9: tối đa 50 cặp |
| 7 | Tích luỹ gradient 8 × 2, resume qua 4 phiên (Lightning không lưu trạng thái RNG) | **Giả thuyết**, chưa đo | Dự kiến nhỏ (cùng số bước optimizer và lịch lr) |
| 8 | Chỉ chạy fold 0 (paper trung bình 5 fold) | **Đã kiểm** (quyết định của TV4) | Chưa đo độ lệch giữa các fold, nên chênh dưới khoảng ±2 điểm chưa đủ để kết luận |
| 9 | **Mã đọc ESC v1.5, thống kê trong paper khớp v0.9** | Mã cứng v1.5 và số cặp dương của paper khớp v0.9 (1.770 / 3.855 so với 1.764 / 3.841): **đã kiểm**. Số công bố đo trên v1.5: **giả thuyết** | Chưa đo, và không tách được bằng các lần chạy đã có: benchmark v1.5 còn khác ở cách chia (theo topic) và backbone (base) |
| 10 | Intra / Inter lọc theo `pair_type` từ một lần chạy Intra+Inter (paper chạy ba lần riêng, mỗi lần một bộ siêu tham số) | **Đã kiểm** (`params.log:10-26`) | Chưa đo. Chỉ áp dụng cho hai dòng Intra / Inter: dev Intra 66,35 so với 71,4, dev Inter 61,64 so với 60,9 |
| 11 | **Paper ghi RoBERTa-base / batch 32; mã dùng large / 16** (nhóm chạy 8 × 2) | **Đã kiểm** (mục Hyperparameters của paper; `arguments.py:24`, `params.log:13`) | Không giải thích được khoảng cách tới số công bố: `params.log` (large, batch 16) khớp số công bố tới 0,1 điểm, và nhóm chạy đúng cấu hình đó. Chênh lệch nằm ở mô tả trong paper, không ở lần chạy |
| 12 | Cửa sổ ngữ cảnh lệch (2 câu trước / 1 câu sau) và không giữ thứ tự câu | **Đã kiểm** (`data_modules.py:36-93`; 4,5% cặp v0.9 sai thứ tự) | **0** đối với chênh lệch so với số công bố (cùng mã); chỉ là mô tả trong paper không khớp mã |
| 13 | Phiên bản thư viện, GPU, seed, DDIM bắt đầu từ `torch.rand` | Thư viện theo `env.yaml`: **đã kiểm**. GPU và phương sai giữa các seed: **giả thuyết**. Nhiễu lúc suy luận: **đã đo** | Nhiễu suy luận: **0,28** trên dev (62,97 tính lại so với 63,25 lúc train); **0** trên test (trùng từng chữ số). Phương sai giữa các seed chưa đo |

**Kết luận tạm.** Trên dev, nhóm gần như tái lập số công bố (Intra+Inter 63,16 so với 63,5). Chênh lệch lớn chỉ xuất hiện trên test topic 37/41 (40,41). Chênh lệch này phù hợp với giả thuyết về ảnh hưởng của cách chia dữ liệu và/hoặc độ khó của topic 37/41 (dòng 1, 2), nhưng chưa xác định được mức đóng góp của từng nguyên nhân. Các nguồn đã đo được (5, 6, 13) đều dưới 0,3 điểm. Các nguồn còn lại hoặc không đổi kết quả (11, 12), hoặc chưa đo được bằng các lần chạy hiện có (3, 4, 7, 8, 9, 10).

1. **Số công bố trùng với nhật ký tuning, có thể là F1 dev chứ không phải test.** [bằng chứng + giả thuyết]
   Ba số của paper gần như trùng các dòng `F1:` trong `params.log` (`:14`, `:23`, `:32`). Khối Inter có `testing=False` trong Namespace (`params.log:13`), tức là trung bình F1 dev tốt nhất qua các fold. Hai khối còn lại là `trial.params` của optuna (`main.py:174`), nên nhiều khả năng cũng là F1 dev. Vì vậy nhóm báo cả F1 dev (để so với paper) và F1 test trên topic 37/41.
   - **Kết quả fold 0 [bằng chứng]:** cùng checkpoint epoch 17, F1 dev 63,25 (gần như bằng 63,5 của paper) nhưng F1 test 40,51 (số repo, +1 smoothing).
   - **Hai cách giải thích khoảng cách dev–test, chưa tách được [giả thuyết]:**
     - dev của mã chia KFold **theo tài liệu** (nguồn 2), nên tài liệu dev cùng topic với tài liệu train; topic 37/41 thì mô hình chưa thấy. Tức là dev dễ hơn test;
     - hai topic 37/41 chỉ có 25 tài liệu, nên F1 test dao động lớn theo topic.

     Cả hai đều cho thấy 63,5 không phải độ đo trên dữ liệu chưa thấy. Benchmark manifest chia theo topic cho cả dev và test, nên tránh được vấn đề này. Tuy vậy số DiffusECI trên manifest (Tuần 3) không dùng để tách hai cách giải thích trên được: topic 37/41 là dev cố định, không nằm trong test của fold nào, và benchmark còn khác reproduce ở dữ liệu (v1.5) và backbone (base).

2. **Giao thức chia dữ liệu trong mã khác với mô tả.** [bằng chứng]
   Mã dùng topic 37/41 làm test và KFold theo tài liệu trên phần còn lại để lấy dev (`data_preparer.py:126-154`). Tác giả để lại `# TODO: Fix the data split to public (val: 2 last topic, train-test: 5 folds)` (`data_preparer.py:127`). Paper (mục Evaluation Datasets) lại ghi giao thức của Liu et al. 2020 / Phu & Nguyen 2021: "reserve the last two topics as development data and perform 5-fold cross-validation evaluation on the remaining 20 topics". Như vậy cùng hai topic 37/41, paper dùng làm **dev**, còn mã dùng làm **test**. Giao thức của paper chưa có trong mã công bố.

3. **Cách chia fold của tác giả không tái lập được.** [bằng chứng]
   Thứ tự tài liệu trước `random.shuffle` + `KFold` lấy theo `os.listdir` nên khác nhau giữa các máy. Hai smoke test cùng seed trên hai máy Colab cho 6.161 và 6.086 bước/epoch. Nhóm sắp xếp lại danh sách (P3) để mọi lần chạy cùng một cách chia (`dev_md5` fold 0 = `0373a1c920`), nhưng cách chia này khác cách chia trên máy tác giả.

4. **Siêu tham số trong `params.log` không nằm trong không gian tuning của mã.** [bằng chứng]
   Không gian tuning ở `main.py:37-45` (vd. `diff_lr` ≤ 1e-5) không chứa các giá trị trong `params.log` (`diff_lr` 5e-5, 8e-5). Mã tuning đã bị sửa sau khi tác giả chạy, nên không chắc các giá trị khác không ghi lại (vd. weight decay, warm-up của scheduler) còn giống lúc chạy.

5. **Độ đo của repo cộng thêm 1.** [bằng chứng]
   `trainer.py:121-136` cộng 1 vào TP, số dự đoán dương và số gold dương. Với vài trăm cặp dương, F1 bị đẩy lên một chút. Đo trên test fold 0: 40,51 (repo) so với 40,41 (không smoothing), tức **+0,1 điểm**. Ảnh hưởng không đáng kể, nhưng bảng chính của nhóm vẫn dùng số không smoothing.

6. **Cặp có nhãn mâu thuẫn do PLOT_LINK hai chiều.** [bằng chứng]
   Ở chế độ Intra+Inter, 55 cặp xuất hiện hai lần (mỗi chiều một mẫu); 50 cặp trong số đó có một chiều `NoRel`, một chiều nhân quả (NOTES.md mục 11.4). Mỗi cặp như vậy chắc chắn có một mẫu sai, ảnh hưởng tối đa khoảng 50 FP/FN trên toàn tập.

7. **Khác biệt khi chạy trên T4 qua nhiều phiên.** [giả thuyết, ảnh hưởng nhỏ]
   - Batch 8 × tích luỹ 2 cho cùng số bước optimizer và cùng lịch learning rate như batch 16, nhưng sai số làm tròn fp16 khác.
   - Resume qua nhiều phiên (P4) giữ đúng optimizer, scheduler và epoch, nhưng Lightning không lưu trạng thái RNG. Vì vậy thứ tự xáo dữ liệu và dropout sau mỗi lần resume khác với khi chạy liền một mạch. Số phiên ghi trong run card.

8. **Chỉ chạy fold 0.** [bằng chứng]
   Paper báo trung bình 5 fold; nhóm chỉ chạy fold 0 (đề bài cho phép chạy một phần khi tài nguyên hạn chế; TV4 chốt không chạy fold 1–4). Độ lệch giữa các fold chưa biết, nên chênh lệch dưới khoảng ±2 F1 chưa đủ để kết luận.

9. **Mã gốc đọc ESC v1.5, nhóm reproduce trên v0.9.** [bằng chứng + giả thuyết]
   `data_preparer.py:131` và `data_reader.py:154-155` cứng đường dẫn `annotated_data/v1.5/` và `.tab` của v1.5. Số công bố trùng `params.log` (nguồn 1), mà log đó do chính mã này sinh ra, nên nhiều khả năng số công bố được đo trên v1.5 [giả thuyết]. Ngược lại, paper ghi rõ "ESL (version 0.9) comprises 258 annotated documents spanning 22 topics", và thống kê cặp nhân quả trong paper (1.770 / 3.855) khớp v0.9 (mã cho 1.764 / 3.841 cặp không thứ tự trên v0.9; 2.090 / 4.206 trên v1.5). Số cặp ứng viên thì không khớp: paper ghi 7.805 cặp cùng câu và 46.521 cặp khác câu, mã tạo 10.347 / 60.232 (mọi cặp sự kiện trong tài liệu, `data/checks/diffusECI_pairs_fold1.jsonl`). Nhiều khả năng paper chép thống kê từ công trình trước, nên đây chưa phải bằng chứng về dữ liệu tác giả thực sự dùng. Nhóm reproduce trên v0.9 theo tài liệu; DiffusECI trên v1.5 có trong benchmark manifest. So hai kết quả này sẽ cho thấy phiên bản dữ liệu ảnh hưởng bao nhiêu (lưu ý hai bên còn khác cách chia dữ liệu).

10. **Intra và Inter lấy từ lần chạy Intra+Inter.** [bằng chứng]
   Lần chạy `--intra` của mã dùng bộ siêu tham số riêng (`params.log:19-26`: 50 epoch, adaLN-Zero, depth 4) và tập mẫu riêng: có 655 cặp dương khác câu, không có cặp âm khác câu (NOTES.md mục 11.3). Lần chạy `--inter` cũng vậy (`params.log:10-17`, `num_labels=3`). Lọc theo `pair_type` từ lần chạy Intra+Inter cho mô hình học trên cả hai loại cặp cùng lúc, với một bộ siêu tham số. Vì vậy số Intra/Inter của nhóm không so trực tiếp được với 71.4 / 60.9.

11. **Mô tả trong paper khác mã và `params.log`.** [bằng chứng]
   | | Paper (mục Hyperparameters) | Mã / `params.log` (Intra+Inter) |
   |---|---|---|
   | Encoder | RoBERTa-**base**, 12 lớp ("d = 728", nhiều khả năng là lỗi in của 768) | `roberta-large` (24 lớp, d = 1024) |
   | Mạng ε_θ | transformer K = 8 lớp, 8 head, 768 chiều | `diff_depth` 2, `block_type` in-context |
   | Batch | 32 | 16 (nhóm chạy 8 × tích luỹ gradient 2 = 16 hiệu dụng) |
   | Learning rate | 5e-5 (AdamW) | tách theo nhóm tham số: encoder 3e-6, diffusion 5e-5, head 5e-5 |

   Bảng tuning `params.log` khớp số công bố tới 0,1 F1 (nguồn 1), nên nhóm reproduce theo **mã** (NOTES.md mục 11.1). Như vậy cấu hình nhóm chạy là cấu hình trong mã, không phải cấu hình mô tả trong paper. So với paper, lần chạy của nhóm khác **hai điểm chính**:
   - **Backbone:** base → large (`roberta-large`, 433.267.714 tham số, `runs/diffusECI_repro_fold1.yaml`).
   - **Batch:** 32 → 16 hiệu dụng (8 × tích luỹ gradient 2, vì batch 16 hết VRAM trên T4).

   Backbone chỉ dùng large cho lần reproduce này. Trên benchmark ESC v1.5, TV4 chốt (2026-11-18) chạy **cả DiffusECI và baseline RoBERTa với `roberta-base`**, mỗi mô hình 5 fold, để vừa ngân sách GPU (NOTES.md mục 11.1 và 12). Hai mô hình cùng backbone và cùng siêu tham số nền, nên so sánh trên benchmark là **bật/tắt diffusion**, gần với ablation "RoBERTa" 42,2 F1 trong paper (Table 3, nhiều khả năng cũng base). Lưu ý:
   - số benchmark của DiffusECI-base **không so trực tiếp** với số reproduce ở đây (large, v0.9, cách chia của mã);
   - **cấu hình DiffusECI-base trên benchmark** (TV4 chốt 2026-11-19, áp dụng nếu G1 chọn base): DiffusECI-base = cấu hình `params.log`, backbone `roberta-base`, `encoder_lr` 5e-5 theo paper. Không dùng ε_θ 8 lớp / batch 32 vì không có log đối chiếu và vì ngân sách. Mã tách learning rate theo 3 nhóm; hai nhóm còn lại đã là 5e-5, nên cả mô hình dùng một lr 5e-5 như paper ghi. Baseline RoBERTa dùng cùng cấu hình, cùng lr. **Đổi ngày 2026-11-23:** với `encoder_lr` 5e-5, DiffusECI-base fold 1 (manifest v1.0) đoán toàn NoRel ngay sau epoch 0 (dev F1 0,0028, cả epoch 1 cũng vậy) và luật dừng sớm F1 < 0,1 của mã gốc dừng train; TV4 chốt dùng lại `encoder_lr` 3e-6 của `params.log` cho cả DiffusECI-base và baseline, theo nguyên tắc "theo mã khi mã và paper khác nhau" như khi chọn backbone (bằng chứng: `runs/evidence/diffusECI_fold1_lr5e-5/`). Đây là một khác biệt nữa so với paper (lr 5e-5). Trên benchmark dùng batch 16 không tích luỹ, còn lần reproduce này dùng 8 × 2 (NOTES.md mục 12). Nếu G1 chọn large thì giữ nguyên `params.log`.

12. **Ngữ cảnh đưa vào mô hình khác mô tả trong paper.** [bằng chứng; ảnh hưởng tới chênh lệch số: không đáng kể]
   Paper viết đầu vào là "a window of five sentences ... two previous and following sentences" quanh mỗi sự kiện, và "the order of the sentences in the input text D will be preserved". Mã (`EREDataModule.transfrom`, `data_modules.py:36-93`) làm khác ở hai điểm (NOTES.md mục 5):
   - **Cửa sổ lệch:** lấy câu có id trong `range(sid-2, sid+2)`, tức 2 câu trước và chỉ **1** câu sau mỗi sự kiện (4 câu, không phải 5). Với cặp khác câu ở xa nhau, ngữ cảnh là hợp hai cửa sổ, phần giữa bị bỏ.
   - **Thứ tự câu không được giữ:** hợp hai cửa sổ lưu trong `set` của Python. Đo trên v0.9 (70.579 cặp): 3.163 cặp (4,5%) có ngữ cảnh sai thứ tự câu; 83 cặp cho ngữ cảnh khác nhau tuỳ chiều cặp (A→B hay B→A). Trên v1.5: 76 cặp phụ thuộc chiều (NOTES.md mục 10.1).

   Số công bố được sinh từ chính mã này (nguồn 1), và nhóm chạy mã nguyên trạng, nên điểm này **không** giải thích chênh lệch giữa số của nhóm và số công bố. Nó chỉ cho thấy mô tả trong paper không khớp với cái mô hình thật sự nhận vào. Adapter manifest (Tuần 3) giữ nguyên hành vi này để số benchmark so được với reproduce. Sửa (giữ thứ tự, cửa sổ ±2) là một thay đổi mô hình, nếu làm thì phải ghi là biến thể riêng.

13. **Phiên bản thư viện, phần cứng và seed.** [phiên bản: bằng chứng, không phải nguồn; GPU và seed: giả thuyết, chưa đo]
   - **Thư viện:** nhóm cài đúng phần pip của `upstream/env.yaml` do tác giả để lại (Python 3.10, torch 2.0.1 với CUDA 11.7, transformers 4.30.2, pytorch-lightning 2.0.4, diffusers 0.18.2, datasets 2.13.1), không nâng hay hạ gói nào (`scripts/requirements-colab.txt`, SETUP.md). Phiên bản thư viện vì vậy không phải nguồn chênh lệch, trừ khi `env.yaml` khác môi trường tác giả thật sự dùng để chạy `params.log`.
   - **Phần cứng:** paper không nêu GPU (mục 1). Nhóm chạy trên T4 với `16-mixed` như mã; GPU khác có thể cho sai số làm tròn fp16 khác (cùng loại với nguồn 7).
   - **Seed:** nhóm chạy **một seed** (1741, `main.py:59`), chưa đo phương sai giữa các seed, nên không biết 23 điểm chênh ở test có bao nhiêu phần là dao động. Suy luận của DiffusECI cũng có yếu tố ngẫu nhiên: DDIM bắt đầu từ `torch.rand` (`trainer.py:114`). Trên test, dù test loader của mã có xáo (`data_modules.py:209`) còn `predict_pairs.py` thì không, F1 của hai bên trùng từng chữ số (mục 2). Trên dev, F1 theo độ đo repo tính lại là 62,97, còn lúc train là 63,25 (lệch 0,28 điểm). Vậy yếu tố ngẫu nhiên lúc suy luận chỉ đổi kết quả cỡ vài phần mười điểm, rất nhỏ so với khoảng cách dev–test.

#### A.3.1. Benchmark DiffusECI-base 5 fold trên manifest v1.0 (cập nhật 2026-11-27)

Phần này không thuộc lần reproduce v0.9 ở trên. Benchmark dùng manifest v1.0 (ESC v1.5), backbone `roberta-base`, `encoder_lr` 3e-6, batch 16 với gradient accumulation 1 và seed 1741. Lịch huấn luyện dự kiến gồm 35 epoch, trong đó 5 epoch đầu dành cho encoder warm-up. Checkpoint được chọn theo F1 dev trên hai topic cố định 37/41. DiffusECI-base resume ở phiên thứ hai từ epoch 24 cho fold 3 và từ epoch 32 cho fold 5. Fold 4 dừng ở epoch 15 khi F1 dev giảm xuống 0,0910 (exit 4). Theo quyết định của TV4 ngày 2026-11-26, kết quả test của fold này dùng checkpoint tốt nhất, ở epoch 10. Chi tiết nằm trong run card của [fold 3](../runs/diffusECI_fold3.yaml), [fold 4](../runs/diffusECI_fold4.yaml) và [fold 5](../runs/diffusECI_fold5.yaml).

**Bảng 1. Kết quả test của DiffusECI-base và checkpoint được chọn.** P/R/F1 test (%) lấy từ `python -m eval.eval --pred predictions/diffusECI` cho từng fold và cả 5 fold. Các số dev ở thang 0–1 theo độ đo của repo, lấy từ `dev_f1_best_repo_metric` và chú thích trong `runs/diffusECI_fold{1..5}.yaml`.

| Fold | Intra P / R / F1 | Inter P / R / F1 | Intra+Inter P / R / F1 | Best epoch (F1 dev, P, R) |
|---|---:|---:|---:|---|
| 1 | 45,23 / 33,68 / 38,61 | 35,52 / 8,50 / 13,71 | 41,42 / 16,86 / 23,96 | 17 (0,3838, P 0,3286, R 0,4612) |
| 2 | 51,80 / 42,82 / 46,88 | 42,96 / 23,61 / 30,47 | 46,76 / 30,02 / 36,56 | 10 (0,4547, P 0,3765, R 0,5740) |
| 3 | 48,25 / 62,01 / 54,27 | 43,58 / 49,00 / 46,14 | 45,22 / 53,17 / 48,87 | 6 (0,4497, P 0,3673, R 0,5797) |
| 4 | 60,17 / 67,65 / 63,69 | 47,12 / 58,70 / 52,28 | 50,72 / 61,36 / 55,54 | 10 (0,3716, P 0,3910, R 0,3540) |
| 5 | 44,19 / 57,56 / 50,00 | 18,41 / 37,32 / 24,66 | 25,45 / 44,78 / 32,45 | 26 (0,4299, P 0,3577, R 0,5388) |
| **Micro 5 fold** | **49,36 / 52,28 / 50,78** | **34,58 / 35,37 / 34,97** | **39,58 / 40,96 / 40,26** | — |
| Trung bình ± độ lệch chuẩn (chỉ F1) | 50,69 ± 9,26 | 33,45 ± 15,74 | 39,48 ± 12,70 | — |

**Bảng 2. So sánh F1 test (%) với baseline RoBERTa-base.** Baseline là DiffusECI bỏ module diffusion, dùng cùng dữ liệu, siêu tham số nền, seed 1741 và lịch 35 epoch dự kiến. F1 dev của các epoch 0–4 trùng nhau giữa hai mô hình ở từng fold vì DiffusECI chưa dùng diffusion trong 5 epoch encoder warm-up. Theo `runs/roberta_base_fold{1..5}.yaml`, checkpoint của baseline lần lượt ở epoch 19, 13, 6, 20 và 13, với F1 dev tương ứng 0,3878, 0,4536, 0,3957, 0,3759 và 0,4206.

| Fold | DiffusECI-base F1 Intra / Inter / Intra+Inter | RoBERTa-base F1 Intra / Inter / Intra+Inter | Chênh lệch F1 Intra+Inter (điểm %) | Gold / cặp test |
|---|---:|---:|---:|---:|
| 1 | 38,61 / 13,71 / 23,96 | 32,91 / 14,00 / 21,59 | +2,37 | 1.145 / 12.685 (9,03%) |
| 2 | 46,88 / 30,47 / 36,56 | 43,77 / 23,61 / 31,17 | +5,39 | 1.106 / 10.559 (10,47%) |
| 3 | 54,27 / 46,14 / 48,87 | 53,51 / 46,00 / 48,55 | +0,32 | 1.183 / 6.848 (17,28%) |
| 4 | 63,69 / 52,28 / 55,54 | 64,31 / 54,04 / 57,10 | −1,56 | 1.030 / 5.483 (18,79%) |
| 5 | 50,00 / 24,66 / 32,45 | 51,25 / 26,48 / 34,87 | −2,42 | 1.112 / 22.127 (5,03%) |
| **Micro 5 fold** | **50,78 / 34,97 / 40,26** | **49,43 / 34,94 / 39,96** | **+0,30** | 5.576 / 57.702 (9,66%) |
| Trung bình ± độ lệch chuẩn | 50,69 ± 9,26 / 33,45 ± 15,74 / 39,48 ± 12,70 | 49,15 ± 11,68 / 32,83 ± 16,61 / 38,66 ± 14,14 | +0,82 ± 3,15 | — |

Số test của baseline lấy từ `python -m eval.eval --pred predictions/roberta_base`. Tỉ lệ gold tính từ `n_gold` và `n_pairs` trong JSON của evaluator. Chênh lệch là F1 của DiffusECI-base trừ F1 của RoBERTa-base. Trung bình theo fold cho mỗi fold trọng số như nhau. Chênh lệch, trung bình và độ lệch chuẩn mẫu (n − 1) được tính từ F1 mà evaluator xuất ở hai chữ số thập phân. Dòng micro tính P/R/F1 sau khi gộp các cặp từ 5 fold.

DiffusECI-base có micro F1 Intra+Inter cao hơn 0,30 điểm, với P/R là 39,58% / 40,96% so với 44,54% / 36,23% của RoBERTa-base. Chênh lệch F1 dương ở fold 1–3 và âm ở fold 4–5. Mỗi mô hình chỉ chạy một seed, và chênh lệch micro nhỏ hơn nhiều so với độ lệch chuẩn giữa các fold của cả hai mô hình (12,70 và 14,14 điểm).

1. **Overfit sớm.** [đã kiểm] F1 dev tốt nhất của DiffusECI-base rơi vào epoch 17, 10, 6, 10 và 26 theo thứ tự fold. `dev_f1_per_epoch` cho thấy F1 dev đã đạt 0,374 ở epoch 2 của fold 1 và 0,408 ở epoch 3 của fold 2, trong khi run card ghi `task_loss` giảm về khoảng 1e-5. Ở fold 3, F1 dev sau đỉnh epoch 6 nằm trong khoảng 0,366–0,415. Fold 4 giảm từ mức tốt nhất 0,3716 xuống 0,0910 khi dừng. Fold 5 đạt đỉnh muộn ở epoch 26 và kết thúc ở 0,426. [giả thuyết] Việc loss train tiếp tục giảm trong khi F1 dev cải thiện ít ở fold 1–2 phù hợp với khả năng overfit. Thời điểm đạt đỉnh thay đổi theo fold và chưa có thí nghiệm đối chứng để xác định nguyên nhân.
2. **Tương quan precision và recall thay đổi theo fold.** [đã kiểm] Trên test của DiffusECI-base, R thấp hơn P ở fold 1–2, lần lượt là 16,86% so với 41,42% và 30,02% so với 46,76%. Quan hệ đảo chiều ở fold 3–5, với R/P lần lượt là 53,17% / 45,22%, 61,36% / 50,72% và 44,78% / 25,45%. R thấp hơn P vì vậy không còn là xu hướng chung. Ở baseline, test R vượt P ở fold 3 và 5, còn fold 4 có R 55,24% và P 59,09%. Trên dev của DiffusECI-base, checkpoint được chọn cũng có R thấp hơn P ở fold 4 (0,3540 so với 0,3910). [giả thuyết] Khác biệt giữa hai topic dev cố định và từng tập test có thể ảnh hưởng đến mức độ phù hợp của ngưỡng quyết định.
3. **F1 Inter thấp hơn F1 Intra.** [đã kiểm] Điều này xảy ra ở cả 5 fold của cả hai mô hình. Trên micro 5 fold, DiffusECI-base đạt 34,97% Inter và 50,78% Intra, còn RoBERTa-base đạt 34,94% và 49,43%. Với cả hai mô hình, nhóm cách nhau ít nhất 6 câu có F1 thấp nhất trong các lát cắt khoảng cách câu bên dưới. [giả thuyết] Cửa sổ ngữ cảnh của mã (nguồn 12) có thể bỏ qua tín hiệu giữa hai sự kiện ở xa nhau.
4. **Dao động giữa các fold.** [đã kiểm] F1 Intra+Inter của hai mô hình tăng từ fold 1 đến fold 4 rồi giảm ở fold 5. Fold 3 và 4 có F1 cao nhất ở cả hai mô hình, đồng thời có tỉ lệ gold cao nhất (17,28% và 18,79%, so với 5,03–10,47% ở ba fold còn lại). Độ lệch chuẩn mẫu của F1 Intra+Inter lần lượt là 12,70 và 14,14 điểm. [giả thuyết] Độ khó của các topic test và mật độ cặp nhân quả có thể góp phần tạo ra dao động này. Các fold hiện có chưa cho phép xác định mức đóng góp của từng yếu tố.

**Lát cắt lỗi trên 5 fold.** Kết quả micro từ `analysis.slices` dưới đây ghi theo thứ tự DiffusECI-base / RoBERTa-base. Với `sent_dist` bằng 0, 1, 2, 3–5 và ≥6, F1 (%) lần lượt là 50,78 / 49,43, 37,02 / 37,18, 38,99 / 39,24, 34,74 / 33,97 và 28,43 / 28,74. Với `signal`, nhóm `cue` có F1 33,72% / 33,98%, còn nhóm `no_cue` có F1 40,86% / 40,49%. Trường `source` chỉ có ở cặp gold dương, nên lát cắt này báo recall. Recall của nhóm `xml` là 48,52% / 42,65%, còn của nhóm `tab` là 35,79% / 31,83%. Chi tiết nằm trong [notebook phân tích lỗi](../analysis/error_analysis.ipynb).

Trong các trường hợp được TV4 rà soát trên `llm_subset` (PR #36), chỉ cặp *plea–case* trong `1_1ecbplus` là nhiễu nhãn, còn hai FN kia là COREF theo quy ước sự kiện bao trùm (*umbrella event*) của ESC. Mẫu lỗi nằm trong [tệp CSV](../analysis/annotations/diffusECI.csv) và [notebook phân tích lỗi](../analysis/error_analysis.ipynb).

**Phân bố `score` của cặp Inter (2026-11-27).** Phần này trả lời câu hỏi recall Inter thấp ở fold 1–2 là do ngưỡng 0,5 hay do mô hình không phân biệt được cặp nhân quả. Mọi số trong bảng dưới đây và trong các điểm 2–5 được sinh bằng `python -m models.diffusECI.scripts.score_threshold` từ trường `score` của `predictions/<model>/fold<k>.jsonl` (chỉ cặp `pair_type = inter`) và từ dự đoán dev trong `runs/evidence/diffusECI_dev_preds/`. Ngưỡng được quét từ 0,01 đến 0,99 với bước 0,01. Trên mọi dòng của cả hai mô hình, `pred` đúng bằng `score ≥ 0,5`. AUC là xác suất một cặp gold dương ngẫu nhiên có `score` cao hơn một cặp gold âm ngẫu nhiên (hoà tính một nửa).

| Fold | AUC DiffusECI / RoBERTa | Trung vị `score` cặp gold dương, DiffusECI / RoBERTa | DiffusECI: FN tại ngưỡng 0,5 (số có `score` < 0,1) | F1 Inter DiffusECI tại 0,5 → ngưỡng tốt nhất trên test |
|---|---:|---:|---:|---:|
| 1 | 0,805 / 0,793 | 0,022 / 0,009 | 700 (489) | 13,71 → 33,47 (ngưỡng 0,03) |
| 2 | 0,804 / 0,784 | 0,026 / 0,009 | 563 (452) | 30,47 → 34,79 (0,06) |
| 3 | 0,824 / 0,834 | 0,492 / 0,413 | 410 (194) | 46,14 → 48,33 (0,29) |
| 4 | 0,849 / 0,855 | 0,792 / 0,634 | 299 (214) | 52,28 → 52,30 (0,49) |
| 5 | 0,838 / 0,864 | 0,082 / 0,130 | 440 (360) | 24,66 → 25,73 (0,26) |

1. **Khả năng xếp hạng gần như như nhau giữa các fold.** [đã kiểm] AUC Inter của DiffusECI-base nằm trong khoảng 0,80–0,85 ở cả 5 fold (RoBERTa-base 0,78–0,86), trong khi F1 Inter tại ngưỡng 0,5 dao động từ 13,71 đến 52,28. Như vậy recall Inter rất thấp ở fold 1 không phải vì mô hình mất khả năng phân biệt cặp nhân quả.
2. **`score` bị dồn về 0 ở fold 1–2.** [đã kiểm] `score` có dạng hai đỉnh, gần 0 hoặc gần 1: gộp 5 fold, 1.709 trên 3.732 cặp Inter gold dương và 40.631 trên 45.488 cặp gold âm của DiffusECI-base có `score` < 0,1. Ở fold 1–2, trung vị `score` của cặp gold dương chỉ khoảng 0,02, nên phần lớn FN nằm xa ngưỡng (fold 1: 489 trên 700 FN có `score` < 0,1), không phải sát ngưỡng. Ở fold 3–4 trung vị là 0,49 và 0,79.
3. **Recall Inter thấp ở fold 1–2 do `score` của cặp dương bị dồn dưới 0,5 (vấn đề hiệu chỉnh), không do khả năng xếp hạng.** [đã kiểm trên test, chỉ để chẩn đoán] Hạ ngưỡng xuống 0,03 đưa F1 Inter fold 1 từ 13,71 lên 33,47 (P 25,66, R 48,10), gần mức của các fold khác; ở fold 3–5 ngưỡng tốt nhất chỉ thêm 0,02–2,19 điểm. Gộp 5 fold, ngưỡng tốt nhất là 0,11 với F1 Inter 38,16 so với 34,97 tại 0,5; RoBERTa-base có cùng hiện tượng (ngưỡng 0,09, 37,72 so với 34,94). Các ngưỡng này **chọn trên chính tập test** nên không phải kết quả báo cáo; cách chọn hợp lệ là chọn trên dev (điểm 4).
4. **Chọn ngưỡng trên dev không sửa được.** [đã kiểm, DiffusECI-base] Nhóm chạy lại checkpoint best của 5 fold trên dev (topic 37/41, 8.947 mẫu, bằng chứng ở `runs/evidence/diffusECI_dev_preds/`), chọn ngưỡng cho F1 dev Intra+Inter cao nhất rồi áp sang test. Ngưỡng chọn được là 0,62 / 0,49 / 0,50 / 0,17 / 0,01 cho fold 1–5. Micro F1 test giảm từ 40,26 xuống 38,79 (P 33,69, R 45,70); chọn ngưỡng riêng cho Intra và Inter cho 40,12. Fold 1 còn tệ hơn (F1 23,96 → 18,17, recall Inter 4,71%), vì trên dev checkpoint này không hề bị dồn `score`: ở ngưỡng 0,5, recall Inter trên dev là 42,98% và trung vị `score` cặp Inter gold dương là 0,129, so với 8,50% và 0,022 trên test. Fold 4 thì ngược lại: trên dev trung vị là 0,120 (recall Inter 28,73%), trên test là 0,792, nên ngưỡng 0,17 chọn trên dev làm precision test giảm (F1 55,54 → 54,91). Như vậy cùng một checkpoint cho `score` cao trên topic này và thấp trên topic khác; dev hai topic cố định không đại diện được mức `score` của tập test từng fold. DDIM lấy mẫu từ nhiễu ngẫu nhiên, nên `score` dev (lần chạy ngày 2026-11-27) và `score` test (lúc train) không đến từ cùng một lần lấy mẫu; ngưỡng dev áp sang test vì vậy có thêm nhiễu này, dù nhỏ so với chênh lệch theo topic (F1 dev fold 1: 0,3804 ở lần chạy lại, 0,3838 lúc train).
5. [giả thuyết] Độ hiệu chỉnh của `score` thay đổi theo **topic**, còn thứ hạng trong một topic thì ổn định (AUC Inter trên dev 0,86–0,90, trên test 0,80–0,85). Điều này khớp với giả thuyết 2 và 4 ở trên: chênh lệch giữa các fold chủ yếu đến từ việc topic test khác topic dev, và không sửa được bằng một ngưỡng chung chọn trên dev. Cách kiểm cần thí nghiệm đối chứng, ví dụ chia dev theo nhiều topic hơn hoặc hiệu chỉnh `score` theo từng tài liệu; nhóm chưa làm.

Nhóm chưa đánh giá qua nhiều seed, chưa chạy dự đoán dev cho RoBERTa-base (checkpoint nằm trên tài khoản Kaggle khác) và chưa thực hiện thí nghiệm đối chứng về cách chia dữ liệu.

### A.4. Việc còn lại
- [x] Hoàn thành benchmark 5 fold của DiffusECI-base và RoBERTa-base trên manifest v1.0 (mục 3.1, run card fold 1–5 của hai mô hình, PR #35 và #38).
- [x] TV4 xác nhận chọn v0.9 cho reproduce (NOTES.md mục 11.6).
- [x] Script xuất dự đoán từng cặp (kèm `pair_type`): `models/diffusECI/scripts/predict_pairs.py` (PR #5).
- [x] Điền F1 test và phiên 4 từ `train.log` (`RESULT IN FOLD 0`) và `runs/diffusECI_repro_fold1.yaml`.
- [x] Chạy `predict_pairs.py` trên test của fold 0 bằng checkpoint tốt nhất, điền Intra / Inter (2026-11-17, notebook `TASK = 'predict'`, `scripts/predict_fold.sh`, nhánh `tv1/w3-predict-notebook`).
- [x] Dự đoán từng cặp trên dev của fold 0 (`SPLITS = 'dev'`) để có F1 dev Intra / Inter (2026-11-19, TV4 chạy trên Kaggle).
- [x] Chấm lại bằng `eval/eval.py` chung (2026-11-27): file reproduce phủ topic 37/41 chứ không phải `test_docs` của một fold manifest, nên chấm qua `models/diffusECI/scripts/score_repro.py` (PR #16, W3-TV1-01). Test (`--expect dev_topics`) và dev (`--expect dev_md5:0373a1c920`) đều qua `validate_predictions` với 0 lỗi; P/R/F1 trùng từng chữ số với số trong mục 2, nên không đổi số nào.
- [x] Bảng tóm tắt nguồn chênh lệch kèm trạng thái kiểm chứng (mục 3.0, W3-TV1-04).
- [x] Đối chiếu backbone, siêu tham số, phần cứng và phiên bản ESC với PDF paper (AAAI-24, tr. 18760–18768): paper ghi base / v0.9, mã dùng large / v1.5 (nguồn 9, 11).

## Phụ lục B. Reproduce iLIF trên ESC v0.9 — W2-TV2-04, W3-TV2-07/06

Cập nhật 27/11/2026 — W3-TV2-06: **Existence 2 lớp và Direction 3 lớp đều đủ 5 fold × 30 epoch**, checkpoint chọn theo dev. Owner TV2, reviewer TV1. Kết quả và phân tích chọn epoch sinh từ evidence đã kiểm chứng ở mục 3; bằng chứng fold 1 lịch sử được giữ nguyên.

### B.1. Mốc công bố và phạm vi đối chiếu

[Paper iLIF, ACL 2024](https://aclanthology.org/2024.acl-long.210.pdf) đã được đối chiếu trực tiếp: Table 1 báo hai thiết lập riêng: **Causality Direction 60,0 / 42,8 / 47,8%** và **Causality Existence 71,2 / 59,1 / 62,5%** (F1 Intra/Inter/Intra+Inter); §4.1 mô tả dev là hai topic cuối, CV trên 20 topic còn lại, phân biệt direction ba lớp với existence hai lớp trên ESC. Table 4 ghi dữ liệu sau tiền xử lý có **1.751/3.727** cặp dương intra/inter, khác số trước tiền xử lý **1.770/3.855**. Appendix A mô tả xử lý xung đột/chu trình; Appendix B đặt β=0.7, MLP dùng LeakyReLU và mọi mẫu dương ESC existence cùng hướng CAUSE. Các điểm này là mốc đối chiếu, không chứng minh mức ảnh hưởng lên F1 của từng thay đổi.

Run Direction dùng **bộ pickle mặc định ba lớp** và mã tác giả tại `d89b0267051183da52d59ac5bb8d2b3fa775c8eb`, sau đó gộp dự đoán độc lập theo quyết định sprint. Vì vậy đây là reproduce theo mã/dữ liệu gốc đã chọn, có khác biệt với cấu hình existence trong mô tả paper. Không mô tả kết quả này là tái lập nguyên vẹn mọi chi tiết Table 1.

W3-TV2-07 bổ sung đối chứng train nhị phân bằng bộ `exist/` gốc; kết quả đã đo và bảng cùng fold 1 nằm ở mục 5, nguồn 2. Các mục mô tả run ba lớp trước đó vẫn chỉ áp dụng cho run ba lớp.

### B.2. Thiết lập của nhóm và nguồn kiểm chứng

| Hạng mục | Thiết lập / bằng chứng |
| --- | --- |
| Dữ liệu | ESC v0.9: mặc định 3 lớp cho Direction; bộ `exist/` gốc 2 lớp cho Existence |
| Hash input | [prepare_data.py](../models/ilif/scripts/prepare_data.py), [PICKLE_INSPECTION.json](../models/ilif/PICKLE_INSPECTION.json) |
| Kích thước | Pool 233 tài liệu, dev 25 tài liệu; tổng 258 tài liệu, 5.334 event |
| Nhãn | 0=NONE, 1=PRECONDITION, 2=nhãn khác trong code tạo pickle; giữ nguyên khi train |
| Dev | Topic 37 và 41; [process.py](../models/ilif/upstream/features_pkl_process/process.py), dòng 74–77 |
| Fold | `KFold(5, shuffle=True, random_state=209)` trên 233 tài liệu; **không GroupKFold theo topic** |
| Fold 1 | 186 train / 47 test / 25 dev; xác nhận ID thực bằng `split_documents.json` của run |
| Encoder | `bert-base-uncased`; BERT chạy từng câu, không phải cắt toàn tài liệu còn 512 token |
| Training | 30 epoch theo README, seed 209, batch=1, AdamW, t_lr=2e-5, lr=1e-4, warm_up_ratio=0.1 |
| Graph / MLP | beta_intra=0.3, beta_inter=0.7 theo lệnh README; heads=4, threshold=2, w=0.6, max_iteration=9, min_iteration=2, dropout=0.4 |
| Loss | Focal loss, gamma=2.0; cấu hình/giá trị thực lưu trong run card |
| Chọn checkpoint | Dev F1 upstream cao nhất; hòa chọn epoch sau như `main.py:224`; không chọn bằng test |
| Resume | Last state model/optimizer/scheduler và RNG; giữ last và best weights; xem [REPRODUCE.md](../models/ilif/REPRODUCE.md) |
| Môi trường đã ghi | Python 3.7.16, torch 1.13.1+cu117, PyG 2.1.0, CUDA 11.7; transformers 4.15.0 là pin của setup, không có pip freeze đầy đủ trong snapshot |
| Phạm vi | Sprint 3 bản 1.2 thay quyết định G1: Existence đủ 5 fold bắt buộc; Direction fold 2–5 tùy chọn, đã chạy |

Đếm nhãn đã có bằng chứng từ pickle: pool intra/inter dương 1.575/3.358, dev 176/369; tổng 1.751/3.727. Không đổi nhãn để ép khớp manifest XML; so candidate set/nhãn với manifest thuộc kiểm tra G1 của TV4. Việc số tổng khớp Table 4 không chứng minh từng cặp đều khớp XML hoặc bộ `exist/` tương đương với đổi nhãn của bộ mặc định.

### B.3. Kết quả reproduce (F1, %)

#### Causality Direction — train 3 lớp

| Nguồn / thiết lập | Intra | Inter | Intra+Inter |
| --- | ---: | ---: | ---: |
| Công bố, trung bình 5 fold | 60.00 | 42.80 | 47.80 |
| Fold 1 | 61.67 | 38.09 | 44.90 |
| Fold 2 | 46.62 | 35.74 | 39.04 |
| Fold 3 | 58.84 | 41.38 | 46.22 |
| Fold 4 | 56.10 | 37.99 | 43.32 |
| Fold 5 | 56.20 | 44.68 | 48.01 |
| Trung bình ± độ lệch chuẩn | 55.89 ± 5.06 | 39.58 ± 3.12 | 44.30 ± 3.05 |
| Trung bình − công bố (điểm F1) | -4.11 | -3.22 | -3.50 |

Lệnh sinh bảng: `python3 -m models.ilif.scripts.summarize_reproduce_folds`. Trung bình số học F1 từng fold như upstream `main.py:233–247`; độ lệch chuẩn tổng thể (`ddof=0`), không phải micro qua fold.

Nguồn: `runs/ilif_repro_fold<k>.yaml` và `runs/evidence/ilif_repro_fold<k>/`. Fold 2–5 là phần tùy chọn của W3-TV2-06, đã chạy đủ và kiểm chứng.

#### Causality Existence — train 2 lớp trên bộ exist/

| Nguồn / thiết lập | Intra | Inter | Intra+Inter |
| --- | ---: | ---: | ---: |
| Công bố, trung bình 5 fold | 71.20 | 59.10 | 62.50 |
| Fold 1 | 72.88 | 53.86 | 59.26 |
| Fold 2 | 70.82 | 65.49 | 66.97 |
| Fold 3 | 71.45 | 63.27 | 65.71 |
| Fold 4 | 74.37 | 58.57 | 63.33 |
| Fold 5 | 69.59 | 55.74 | 59.40 |
| Trung bình ± độ lệch chuẩn | 71.82 ± 1.66 | 59.39 ± 4.40 | 62.94 ± 3.17 |
| Trung bình − công bố (điểm F1) | +0.62 | +0.29 | +0.44 |

Lệnh sinh bảng: `python3 -m models.ilif.scripts.summarize_reproduce_folds`. Trung bình số học F1 từng fold như upstream `main.py:233–247`; độ lệch chuẩn tổng thể (`ddof=0`), không phải micro qua fold.

Nguồn: `runs/ilif_repro_exist_fold<k>.yaml` và `runs/evidence/ilif_repro_exist_fold<k>/`. Cả 5 fold đủ 30 epoch, chọn theo dev; existence trùng metric upstream ở cả ba phạm vi. Run 3 lớp rồi gộp fold 1 (46.79% all) khác thiết lập, chỉ tham khảo.

#### Chọn epoch — phân tích chẩn đoán

| Thiết lập | Fold | Epoch theo dev | Test all F1 tại epoch dev (%) | Epoch test tốt nhất | Test all F1 cao nhất (%) | Chênh (điểm F1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existence 2 lớp | 1 | 23 | 59.26 | 27 | 60.17 | +0.91 |
| Existence 2 lớp | 2 | 18 | 66.97 | 25 | 68.10 | +1.13 |
| Existence 2 lớp | 3 | 28 | 65.71 | 26 | 65.92 | +0.21 |
| Existence 2 lớp | 4 | 19 | 63.33 | 28 | 64.56 | +1.23 |
| Existence 2 lớp | 5 | 8 | 59.40 | 11 | 62.28 | +2.88 |
| Direction 3 lớp | 1 | 22 | 44.90 | 15 | 45.71 | +0.82 |
| Direction 3 lớp | 2 | 6 | 39.04 | 21 | 48.53 | +9.49 |
| Direction 3 lớp | 3 | 8 | 46.22 | 28 | 50.77 | +4.56 |
| Direction 3 lớp | 4 | 5 | 43.32 | 28 | 47.81 | +4.49 |
| Direction 3 lớp | 5 | 18 | 48.01 | 18 | 48.01 | +0.00 |
| 3 lớp gộp — chỉ tham khảo | 1 | 22 | 46.79 | 16 | 47.57 | +0.78 |
| 3 lớp gộp — chỉ tham khảo | 2 | 6 | 39.77 | 16 | 50.51 | +10.74 |
| 3 lớp gộp — chỉ tham khảo | 3 | 8 | 48.71 | 28 | 53.11 | +4.40 |
| 3 lớp gộp — chỉ tham khảo | 4 | 5 | 47.18 | 28 | 51.89 | +4.72 |
| 3 lớp gộp — chỉ tham khảo | 5 | 18 | 48.85 | 9 | 48.88 | +0.04 |

Lệnh sinh bảng: `python3 -m models.ilif.scripts.summarize_reproduce_folds`. Nguồn: `epoch_metrics.json` nếu có, đối chiếu với từng `epochN.metrics.json` còn lưu; Direction fold 1 giữ file gộp lịch sử. Epoch test cao nhất chỉ để chẩn đoán; không chọn lại checkpoint hoặc dùng số này làm kết quả reproduce. Nếu hòa test, liệt kê epoch đầu tiên.

#### Dev existence bổ sung cho G1 (epoch 22)

Log GPU chỉ lưu dev metric đã gộp theo chiều, không có raw dev predictions để suy ngược existence. Vì vậy đã nạp **best_epoch22.pt** và chạy dev bổ sung trên CPU, không train lại hoặc chọn checkpoint mới.

| Tập / nguồn, cùng checkpoint epoch 22 | Tài liệu / cặp / cặp dương | Intra F1 (%) | Inter F1 (%) | All P / R / F1 (%) |
| --- | --- | ---: | ---: | --- |
| Dev topic 37/41 — suy luận bổ sung CPU | 25 / 9.514 / 545 | **48.87** | **29.06** | 26.91 / 43.85 / **33.36** |
| Test KFold tài liệu — dự đoán gốc GPU | 47 / 10.319 / 850 | **64.00** | **39.76** | 48.67 / 45.06 / **46.79** |

Dev existence TP/FP/FN intra = **76/59/100**, inter = **163/590/206**, tổng = **239/649/306**. Metric nhạy chiều dev tính lại trên CPU là P/R/F1 **26.832018/43.669725/33.240223%**, khớp aggregate GPU gốc tới sai số float <1e-12; có một dự đoán dương sai chiều trên dev. Không có raw dev GPU để khẳng định hai thiết bị trùng từng cặp.

Môi trường bổ sung: Python 3.10.12, torch 1.13.1+cpu, transformers 4.30.2, PyG 2.1.0, 2 CPU threads. BERT-base dựng từ config lưu trong score, nạp strict toàn bộ weights, eval/no_grad. Hai lệnh cấp phát `.cuda()` trong `CGE.group` được chuyển sang input device **trong bộ nhớ**, giữ nguyên phép tính; test đối chiếu với hàm upstream đạt. Hash checkpoint khớp snapshot, cả 9.514 candidate/gold khớp pickle dev ghim; 12 hash source train không đổi. Đây là phép đo CPU bổ sung với khác biệt môi trường được ghi rõ, không phải raw dev GPU gốc.

[Raw dev predictions](../runs/evidence/ilif_repro_fold1/dev_epoch22_cpu.jsonl), [score và cấu hình](../runs/evidence/ilif_repro_fold1/dev_epoch22_cpu.score.json), [audit bổ sung](../runs/evidence/ilif_repro_fold1/dev_epoch22_cpu.audit.json); lệnh tái tạo có trong README evidence.

Quan sát cho G1: existence all trên dev tách topic thấp hơn test KFold tài liệu khoảng **13.44 điểm F1** ở phép đo này. DiffusECI có hướng chia ngược lại: dev KFold khoảng 63.25% theo metric upstream, test topic 37/41 khoảng 40.41% existence ([báo cáo DiffusECI, nguồn 1](#phụ-lục-a-reproduce-diffuseci-trên-esc-v09-nháp-w2-tv1-03)). Hai run gợi ý cần kiểm soát topic leakage khi chốt split benchmark; chúng không phải ablation có kiểm soát. Khác dữ liệu/nhãn, độ đo và môi trường không cho phép quy toàn bộ chênh lệch cho split hoặc xếp hạng hai mô hình từ các số này.

Gộp độc lập `gold_bin=int(gold!=0)`, `pred_bin=int(pred!=0)`. Với lớp nhân quả, P=TP/(TP+FP), R=TP/(TP+FN), F1=2TP/(2TP+FP+FN); mẫu số 0 trả 0. Ví dụ gold=1,pred=2 là TP existence, còn `transfor3to2` đổi pred thành 0 và tạo FN. Cả hai số phải tính từ cùng raw predictions, không suy existence từ log P/R/F1 tổng hợp. Xem [EXISTENCE.md](../models/ilif/EXISTENCE.md).

### B.4. Bằng chứng cũ và giới hạn suy luận

[Smoke Tuần 1](../runs/ilif_smoke_summary.md) xác nhận pipeline 1 epoch trên T4, test F1 upstream 28.270677%, train khoảng 3,07 phút, test khoảng 0,42 phút. Đây là run riêng, không điền vào bảng 30 epoch và không dùng để ngoại suy thời gian/VRAM/F1 của run mới. Run smoke dùng ZIP nên repo_commit=null; không gán commit hiện tại vào quá khứ.

Run Direction fold 1 lịch sử dùng **Tesla T4**, RAM khả dụng **12.67 GiB** (không phải peak RAM), **115.393.539 tham số** đều trainable, peak VRAM **7.88 GiB**. Bộ đếm thời gian được giữ qua resume: train **98.47 phút**, dev **14.72 phút**, test **15.63 phút**. `infer_min` là tổng mọi lượt test qua epoch, không phải latency một lượt best checkpoint; không so trực tiếp với thời gian suy luận một lượt của mô hình khác. Các số này không bao gồm toàn bộ upload/restore/gián đoạn và không phải tổng giờ Colab tiêu thụ.

Snapshot giữ hai session trong run card: epoch 1 tại `20643d3`, sau đó resume bằng `5dc08db` tới epoch 30. Card trong archive được chụp trước ACK/finally của worker nên session cuối chưa có ended_at/wall_seconds; không suy diễn tổng wall time hoặc exit code cuối từ trường còn thiếu này. Receipt epoch 30 xác nhận snapshot cuối đã được commit trên Drive.

### B.5. Nguồn chênh lệch: bằng chứng và giả thuyết

1. **Số fold và seed. [Đã đo — W3-TV2-06]** Đủ 5 fold native KFold seed 209. Fold 1 Existence trừ trung bình 5 fold (Intra/Inter/All): +1.05 / -5.53 / -3.68 điểm F1. Đã đo biến thiên qua fold bằng bảng mục 3; chưa đo nhiều seed. Mỗi fold chạy riêng nên RNG khác CV tuần tự upstream; giữ nguyên giao thức, không sửa split.

2. **Thiết lập 3 lớp so với 2 lớp. [Đã đo — W3-TV2-07]** Đối chứng dùng nguyên pickle tác giả `data/database/exist/` (nhãn 0/1), `--no_of_classes 2`, giữ seed, fold, cấu hình README và chọn checkpoint theo dev.

| Thiết lập | Epoch chọn theo dev | Intra F1 (%) | Inter F1 (%) | Intra+Inter F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| Công bố Existence, trung bình 5 fold | — | 71.20 | 59.10 | 62.50 |
| 3 lớp rồi gộp, fold 1 | 22 | 64.00 | 39.76 | 46.79 |
| 2 lớp, bộ exist/, fold 1 | 23 | 72.88 | 53.86 | 59.26 |
| Chênh 2 lớp − 3 lớp (điểm F1) | — | +8.88 | +14.10 | +12.47 |
| Chênh 2 lớp − công bố (điểm F1) | — | +1.68 | -5.24 | -3.24 |

Split native KFold seed 209 trùng tài liệu và thứ tự fold 1 mặc định: 186 train / 47 test / 25 dev. So 70579 cặp không thứ tự: thêm 0, thiếu 0, khác nhãn nhị phân 0, khác loại cặp 0; 2867 cặp đảo thứ tự. Bộ exist/ giữ nguyên thứ tự cặp của tác giả, không sắp xếp lại đầu vào.

Đã kiểm đủ 30 epoch, 10319 cặp test mỗi epoch; gold/pred chỉ thuộc 0/1. Existence và metric upstream trùng trên cả ba phạm vi. Best dev F1 = 47.47%, test all P/R/F1 = 59.22/59.29/59.26%. Kết quả cho thấy khác thiết lập train 3 lớp rồi gộp và train trực tiếp bộ exist/ giải thích một phần chênh lệch trên fold 1. Đây là một fold, không phải trung bình 5 fold; khác số lớp và thứ tự đầu cặp thay đổi đồng thời, hai run chạy trên hai phiên/môi trường GPU, nên không quy toàn bộ mức tăng riêng cho số lớp.

Nguồn: [run card](../runs/ilif_repro_exist_fold1.yaml), [scorer độc lập](../runs/evidence/ilif_repro_exist_fold1/existence_verified.json), [audit](../runs/evidence/ilif_repro_exist_fold1/audit.json), [split/cặp/nhãn](../runs/evidence/ilif_repro_exist_fold1/preflight.json). Bảng và số trong mục này sinh bởi `models.ilif.scripts.summarize_reproduce_exist`; lệnh tái sinh nằm trong README evidence.

3. **Metric upstream phụ thuộc gold/chiều. [Đã kiểm code, unit test và raw test]** `utils.py:56–73` không gộp gold/pred độc lập. Unit test đối chiếu đủ 9 tổ hợp lớp. Trên checkpoint epoch 22, 20 cặp đúng existence nhưng sai chiều làm F1 all thay đổi từ 44.90% thành 46.79% khi gộp độc lập. Đây là khác cách tính, không phải bằng chứng mô hình học tốt hơn.

4. **Tiền xử lý. [Đã kiểm số tổng và 261 nhãn khác manifest tại G1/Sprint 3; tác động train chưa đo]** Thống kê pickle khớp số sau tiền xử lý, nên không lấy chênh 1.770→1.751 hoặc 3.855→3.727 làm bằng chứng nhóm dùng sai phiên bản dữ liệu. Pipeline XML→NPY không có trong snapshot. Đối chiếu toàn bộ cặp với manifest xác nhận 261 nhãn lệch (67 repo1/man0, 194 repo0/man1), không khác candidate set; danh sách từng cặp trong evidence Sprint 3 ở mục 7. Không kết luận coreference/DAG giải thích mọi cặp lệch chỉ từ số tổng.

5. **Cấu hình README so với mô tả phương pháp. [Đã kiểm khác biệt; ảnh hưởng chưa đo]** Lệnh README chọn beta_intra/inter=0.3/0.7; `CGE.py` truyền hai trọng số vào phép gộp, cần giữ đúng như run card. MLP trong `model.py` là ReLU. Các khác biệt với mốc nguồn ở mục 1 cần nêu khi giải thích; muốn đo ảnh hưởng phải có run đối chứng riêng, không sửa giữa run.

6. **Số vòng lặp và span. [Đã kiểm code; ảnh hưởng chưa đo]** `model.py` đặt `max_iteration=args.max_iteration+1`, rồi giới hạn theo số câu có event; không suy số vòng thực bằng tên cờ. Event span lấy từ pickle và BERT input từng câu được tiền xử lý max_length=105. Các trigger không liên tục có thể được biểu diễn khác XML; việc đổi tọa độ khi export cặp không sửa input train của reproduce. Chưa đo tác động tới lỗi/F1.

7. **Phiên bản thư viện/phần cứng. [Đã xác nhận môi trường được ghi; độ nhạy chưa đo]** Run card ghi Python 3.7.16, torch 1.13.1+cu117, PyG 2.1.0, CUDA 11.7 và T4. Snapshot không có pip freeze toàn bộ phụ thuộc. Chưa chạy đối chứng nhiều GPU/phiên bản nên không quy một mức chênh cụ thể cho phần cứng hoặc khẳng định toàn bộ môi trường giống máy tác giả.

8. **Checkpoint và resume. [Đã kiểm cơ chế CPU; có artifact GPU sau resume]** CPU test có dropout khớp từng tensor khi khôi phục model/optimizer/scheduler/RNG. Run T4 tiếp tục từ epoch 1 và có dự đoán/metrics đủ epoch 1–30; snapshot cuối chứa last và best. Không khẳng định run GPU resume trùng bit với một run liên tục khi chưa có đối chứng. Best weights đã được nạp strict để suy luận dev bổ sung trên CPU; chưa có lần inference GPU độc lập trong audit này.

Run ba lớp có hai cách chấm Direction và existence gộp; existence gộp chỉ là số tham khảo khác thiết lập, không dùng chênh lệch của nó với Existence công bố làm kết luận reproduce. W3-TV2-07 đã đo đối chứng bộ exist/ hai lớp trên cùng fold ở nguồn 2. Các nguyên nhân khác vẫn chưa có ablation để phân bổ phần chênh với paper; giữ các giả thuyết tách khỏi kết luận thực nghiệm.

### B.6. Artifact đã nghiệm thu và tái kiểm

W3-TV2-06: run card `runs/ilif_repro_exist_fold<k>.yaml` và `runs/ilif_repro_fold<k>.yaml` (k=2..5); evidence tại `runs/evidence/` cùng stem. Mỗi thư mục có README với link snapshot/receipt, raw card, scorer, audit toàn bộ epoch, `epoch_metrics.json` và `SHA256SUMS`. Sinh lại bảng 5 fold và phân tích chọn epoch bằng `python3 -m models.ilif.scripts.summarize_reproduce_folds`. Phần dưới giữ bằng chứng Direction fold 1 lịch sử.

Thư mục chung hiện tại: [Drive tài khoản mới của TV2](https://drive.google.com/drive/folders/1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M?usp=sharing). [Run Direction fold 1 đã hoàn thành](https://drive.google.com/drive/folders/1tI9yBvOBjVsKNgOLnpxwuBupKDLAA0YW) dùng checkpoint v2 tại `checkpoints/ilif/fold1/repro_w2_seed209_durable_v2/`. Run cũ `repro_w2_seed209` chỉ là evidence gián đoạn.

- [Snapshot epoch 30](https://drive.google.com/file/d/1YYTHdxi1_hFd-3xL2uMecNWpwl1A47fH/view): **1.884.774.400 byte**, SHA256 `f57d0e84f23215f6cd64678af705b83d8ae612ce1fece2ebe54d8011b0639e79`; đã tải đủ, kiểm SHA256/MD5/size trước giải nén.
- [Receipt gốc](https://drive.google.com/file/d/12ntO3mGLn86FeyEcjZU4oe5YL6cZ0G2-/view), commit snapshot lúc `2026-11-18T06:41:13Z` (13:41 ngày 18/11, giờ Việt Nam).
- [Run card bàn giao](../runs/ilif_repro_fold1.yaml); [dự đoán best](../runs/evidence/ilif_repro_fold1/test_best.jsonl); [kết quả scorer](../runs/evidence/ilif_repro_fold1/existence_verified.json); [audit độc lập](../runs/evidence/ilif_repro_fold1/audit.json).
- [Evidence và lệnh tái kiểm](../runs/evidence/ilif_repro_fold1/README.md): raw run card, split, 30 bảng metric, log nguyên bản và hash từng thành viên snapshot. Checkpoint binary giữ trên Drive.

Scorer CPU có thể chạy trực tiếp từ evidence trong Git:

   ```bash
   python -m models.ilif.scripts.score_reproduce runs/evidence/ilif_repro_fold1 \
     --output /tmp/ilif_existence_verified.json
   ```

Audit bổ sung đã đối chiếu cả 30 tập dự đoán với pickle mặc định được kiểm hash: không thiếu/thừa cặp, nhãn và loại intra/inter đúng từng cặp. Đã dựng lại split bằng đúng KFold seed 209, kiểm 12 hash source train, và xác nhận `test_best.jsonl` giống từng byte `test_epoch22.jsonl`. Epoch 22 là argmax dev F1 trên đủ 30 epoch, hòa chọn sau. Scorer độc lập khớp `metrics_best.json`, receipt và metric upstream ghi trong run.

Nhánh bàn giao `tv2/w2-ilif-report` đã tích hợp công cụ từ nhánh reproduce và main. Script audit chỉ đọc artifact trên CPU; không đổi source model/train hoặc scorer dùng trong run. Có AI hỗ trợ code, kiểm dữ liệu và báo cáo; TV2 thực thi run GPU. Điều kiện hoàn tất thực nghiệm đã được kiểm trước khi mở PR; việc review/merge vẫn thuộc reviewer.

### B.7. Sprint 3 — bảng giả thuyết và đối chiếu giao ước (24/11/2026)

Bảng này giữ đối chiếu giao ước Sprint 3. Quyết định G1 về số fold đã được Sprint 3 bản 1.2 thay thế: reproduce v0.9 hiện đủ 5 fold cho cả hai thiết lập (mục 3); benchmark v1.5 và split topic báo riêng.

| Nguồn chênh lệch | Trạng thái kiểm chứng | Điều có thể kết luận |
| --- | --- | --- |
| Nhãn pickle so với XML ∪ .tab | Đã kiểm toàn bộ tập cặp | 70579 cặp khớp; 261 nhãn khác (repo1/man0=67, repo0/man1=194). Chưa đo tác động của sửa nhãn khi train. |
| KFold theo tài liệu so với split theo topic | Đã kiểm code và split; topic leakage là giả thuyết | Test KFold và dev topic là hai tập khác nhau; chưa có ablation kiểm soát độ khó topic. Không quy toàn bộ khoảng cách cho rò rỉ topic. |
| Existence độc lập so với transfor3to2 | Đã kiểm raw predictions và scorer | Cùng epoch 22: existence 46,79%, metric nhạy chiều 44,90%. Đây là đổi cách chấm, không phải train mới. |
| Số fold reproduce | Đã đo 5 fold — W3-TV2-06 | Trung bình ± độ lệch chuẩn và fold 1 so với trung bình ở mục 3/5; chưa đo biến thiên nhiều seed. |
| Seed 209 và resume | Đã kiểm cấu hình và checkpoint/RNG; độ nhạy chưa đo | Không có run đối chứng nhiều seed hoặc GPU chạy liền để định lượng ảnh hưởng. |
| Phần cứng và thư viện | Đã ghi T4, Python/torch/PyG trong run card; thiếu pip freeze đầy đủ | Chưa chứng minh môi trường giống toàn bộ máy tác giả và chưa đo ảnh hưởng của thiết bị/phiên bản. |

Nguồn: `runs/evidence/ilif_manifest_preflight/v09_check.json` được sinh bởi `check_manifest.py` từ features mới và bản export pickle W2 đã kiểm hash; `data/checks/report.md`; raw/metrics/split của reproduce ở mục 6. Bảng giả thuyết không bổ sung số đo GPU mới.

#### Adapter đầu ra W3-TV2-01

`predictions/ilif/fold1.jsonl` trong evidence reproduce (không phải benchmark) có đủ 10319 cặp / 47 tài liệu theo split gốc. `pred = int(raw_pred != 0)`, score=null vì raw W2 không lưu xác suất. Ánh xạ node → XML event dùng WordPiece/token spans của pickle đã kiểm hash và cùng quy tắc W2; không đoán ID.

Gold pickle khác gold manifest v0.9 ở 110 cặp test. Vì vậy validator/scorer chung chạy trên **bản sao tạm** lấy test docs từ split gốc và nhãn từ export pickle độc lập; không sửa manifest đóng băng hoặc eval/. File qua validate với 0 lỗi, 0 cảnh báo. F1 intra/inter/all bằng gold pickle: **64.0 / 39.76 / 46.79%**, khớp merge_labels.py; cùng dự đoán nếu dùng gold manifest là **64.71 / 41.47 / 48.2%**, chỉ là đối chiếu nhãn, không thay kết quả reproduce.

Lệnh tái kiểm: `python -m models.ilif.scripts.score_contract_reproduce --predictions runs/evidence/ilif_repro_fold1/predictions/ilif/fold1.jsonl --out /tmp/ilif_contract_eval.json`. Báo cáo đầy đủ: `runs/evidence/ilif_repro_fold1/predictions/contract_eval.json`. TV4 đã chạy lại scorer và xác nhận khớp từng trường tại review PR #30. Kiểm bổ sung exact key/gold xác nhận đúng 110 cặp test thuộc tập 261 cặp đã biết: `runs/evidence/ilif_manifest_preflight/repro_gold_crosscheck.json`. Báo cáo eval_crosscheck.md chung vẫn do TV4 phụ trách.

### B.8. Benchmark v1.5 đã nghiệm thu — 25/11/2026

Đủ 5 fold, seed 209 / 30 epoch, split topic cố định, dev 37/41, head existence
hai lớp. F1 micro intra/inter/all = **48.45/29.22/34.43%** trên 57702 cặp test;
không thiếu cặp, score không null, validator 0 lỗi/0 cảnh báo. Best epoch theo
fold là 14/15/18/10/15. Số từng fold, TP/FP/FN, thời gian và tài nguyên:
[ilif_manifest.md](tables/ilif_manifest.md),
[ilif_resources.md](tables/ilif_resources.md).

Đã xác minh SHA256/MD5/size toàn bộ archive epoch 30, source hashes tại commit
thực tế, provenance/split, raw dev/test metrics, raw probabilities → contract và
subset trích từ fold 1. Card nguyên byte và logs: `runs/evidence/ilif_manifest/`;
run card ở `runs/ilif_fold*.yaml` có link checkpoint Drive. Fold 2 chuyển nền tảng
Colab → Kaggle trên cùng tên GPU T4; không có ablation liên tục/khác GPU/nhiều seed.

Đây là benchmark ESC v1.5/topic split/head hai lớp, không phải lần reproduce
v0.9/KFold theo tài liệu/head ba lớp. Không lấy chênh lệch giữa hai kết quả làm
ước lượng riêng tác động của nhãn, split, số lớp hay môi trường. Các giả thuyết
ở mục 7 giữ trạng thái chưa định lượng khi chưa có đối chứng kiểm soát.

## Phụ lục C. Reproduction Dr.ECI (zero-shot)

### C.1. Mục tiêu và số liệu công bố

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

#### Quy trình đánh giá
Các metrics được tính trên toàn bộ 200 cặp dữ liệu đánh giá, bao gồm cả những cặp bị Choose loại (q = 0). Những cặp bị loại được gán nhãn dự đoán 0 (không có quan hệ nhân quả), trong khi nhãn thực tế được giữ nguyên.
Do đó, các cặp có nhãn thực tế 1 nhưng bị Choose loại sẽ được tính là False Negative (FN), còn các cặp có nhãn thực tế 0 và bị loại sẽ được tính là True Negative (TN). Cách tính này thống nhất với bảng metrics và confusion matrix được báo cáo.
#### Metric gốc của Dr.ECI

Nhóm đã xem xét việc sử dụng `upstream/core.py` để tính metric trên dữ liệu `reasoner_ds.jsonl` của lần chạy 200 cặp. Tuy nhiên, file `upstream/core.py` sử dụng cấu trúc dữ liệu và cách nhận diện câu trả lời khác với định dạng đầu ra của pipeline hiện tại do TV3 triển khai. Cụ thể, regex `{"Answer":"No"}` được sử dụng để nhận diện câu trả lời phủ định không khớp với định dạng output mới.
Do không tương thích về cấu trúc dữ liệu và định dạng câu trả lời, `upstream/core.py` không thể xử lý dữ liệu của lần chạy hiện tại để đưa ra kết quả metric có ý nghĩa. Vì vậy, nhóm không báo cáo kết quả từ metric gốc. Các metrics trong báo cáo được tính bằng bộ đánh giá đã cập nhật, sử dụng toàn bộ 200 cặp dữ liệu và thống nhất với confusion matrix được trình bày ở trên.
### C.2. Khác biệt giữa paper và lần reproduce của nhóm

1. **Mô hình ngôn ngữ:** Paper sử dụng PaLM 2. Nhóm sử dụng Gemini vì PaLM 2 đã ngừng cung cấp. Mã nguồn repository gốc gọi `deepseek-chat` qua dịch vụ DeepSeek gốc; lần chạy DeepSeek của nhóm gọi `deepseek-ai/DeepSeek-V4.1-Flash-1017` qua DeepInfra. Vì vậy, khác biệt so với paper là PaLM 2 được thay bằng Gemini; phép chạy DeepSeek bổ sung dùng model ID/provider khác với lời gọi upstream.

2. **Giao thức đánh giá:** Số công bố của Dr.ECI sử dụng giao thức đánh giá theo Zhang et al. (2023). Nhóm chọn tập `full_eventstoryline.csv` tương ứng với giao thức này để đánh giá cả Intra và Inter; không chỉ dùng tập `intra_sent_causality.json` vốn chỉ chứa cặp intra-sentence.

3. **Định dạng prompt Mediator và Reasoner:** Nhóm điều chỉnh prompt so với upstream để chuẩn hóa đầu ra. Mediator thay đổi Subquestion 4 và yêu cầu output cuối theo cấu trúc `{"Mediator": [...]}`. Reasoner thay cách biểu diễn kết quả từng rule sang `Met`/`Not met` kèm lý do ngắn, đồng thời bổ sung JSON cuối gồm `Answer` và `Rules`. Các điều chỉnh này thay đổi response framing và cách biểu diễn kết quả, nên reproduction không giữ nguyên hoàn toàn định dạng prompt/output của upstream.


4. **Cỡ mẫu và phân phối nhãn:** Do giới hạn ngân sách API, nhóm chạy mẫu phân tầng gồm 200 cặp: 100 Intra và 100 Inter, seed 42. Đây không phải toàn bộ tập đánh giá Zhang et al. Theo thống kê được đối chiếu, tỷ lệ positive của Zhang khoảng 57%, trong khi tỷ lệ positive của manifest hiện tại khoảng 9%. Sự khác biệt phân phối nhãn cần được lưu ý khi diễn giải các metrics trên mẫu reproduce; kết quả không đại diện trực tiếp cho phân phối của manifest.

5. **Xử lý các cặp bị Choose loại:** Trong pipeline Dr.ECI, Choose loại các cặp có `q = 0` trước khi chạy Mediator và Reasoner. Khi tính metric trên mẫu ban đầu, các cặp này vẫn được giữ trong tập đánh giá và được gán dự đoán âm (`predict = 0`); gold label không thay đổi. Do đó, các cặp bị loại vẫn nằm trong mẫu số Recall. Cách này tránh việc chỉ tính Recall trên những cặp đã vượt qua Choose và bỏ sót false negative ở bước lọc.

   Trong mẫu 200 cặp, có 50 cặp bị Choose loại (`q = 0`): 42 cặp có gold label 0 và 8 cặp có gold label 1. Các cặp này đóng góp 42 TN và 8 FN vào confusion matrix tổng.


#### Bảng giả thuyết và trạng thái kiểm chứng

| Giả thuyết/yếu tố | Bằng chứng hoặc phép kiểm tra | Trạng thái | Kết quả, ghi chú |
|---|---|---|---|
| Khác model (Gemini / DeepSeek / PaLM 2 trong paper) | Model ID trong `run.log`; so sánh danh sách 200 cặp và gold giữa hai `explorer_ds.jsonl`; đối chiếu các điều kiện chạy đã ghi nhận | **Một phần** | Log ghi Gemini `gemini-3.5-flash-lite`, DeepSeek `deepseek-ai/DeepSeek-V4.1-Flash-1017` qua DeepInfra; mã upstream gọi `deepseek-chat` qua dịch vụ DeepSeek gốc; paper dùng PaLM 2. Hai `explorer_ds.jsonl` có cùng 200 `events_id` và gold labels (124 dương, 76 âm). Cả hai lần chạy dùng các prompt Mediator/Reasoner đã sửa như nhau theo xác nhận cấu hình của nhóm. Gemini được chia thành 4 file 50 cặp để chạy theo quota; DeepSeek chạy file 200 cặp theo batch 10. Chia batch là cách vận hành, không phải khác biệt dữ liệu. F1 quan sát được: Gemini 85,82%, DeepSeek 78,97%. Đây là chênh lệch giữa hai lần chạy trên cùng mẫu; chưa phải kết quả so sánh PaLM 2 với hai model này trên cùng điều kiện. |
| Prompt Mediator đã sửa so với upstream | Đối chiếu `models/dreci/upstream/agent2/prompt.py` với `models/dreci/scripts/agent2/prompt_mediator.py`; kiểm tra `mediator_ans` và `mediator_ans_formal` | **Đã kiểm chứng thay đổi; ảnh hưởng riêng của sửa prompt chưa đo** | Prompt đang dùng thay Subquestion 4 và yêu cầu JSON `{"Mediator": [...]}`. Cùng prompt đã sửa được dùng trong cả hai model run theo xác nhận của nhóm. Artifact hiện tại: Gemini trích xuất 150/150 câu trả lời, trong đó 2 danh sách rỗng hợp lệ (`None`); DeepSeek 135/135, không có giá trị null. Các số này mô tả output của prompt mới, không đo prompt mới so với upstream. |
| Prompt Reasoner đã sửa so với upstream | Đối chiếu `models/dreci/upstream/agent3/prompt.py` với `models/dreci/scripts/agent3/prompt_resoner.py`; đếm input và output theo cặp | **Đã kiểm chứng thay đổi; ảnh hưởng riêng của sửa prompt chưa đo** | Prompt đang dùng yêu cầu `Met`/`Not met` kèm lý do và JSON cuối `Answer`/`Rules`; upstream yêu cầu JSON ở từng rule. Cùng prompt đã sửa được dùng trong cả hai model run theo xác nhận của nhóm. Gemini có 149 record trong `reasoner_ds.jsonl` so với 150 cặp được Choose giữ lại. Với cặp `630_event1|630_event2` (gold 0), `all_reasoner_extracted.csv` ghi cả tám rule là `No` và `predicted_label = 0`; theo quy tắc tổng hợp, không rule nào được đánh dấu `Yes` thì nhãn dự đoán là 0. Đây là dự đoán âm đúng (TN). DeepSeek có 135 record Reasoner cho 135 cặp được chọn. Raw Reasoner JSONL Gemini không có record cặp này, nên kết luận 8 rule âm được lấy từ bảng tổng hợp, không từ văn bản phản hồi thô. |
| Cỡ mẫu 200 cặp | `models/dreci/scripts/sample_zhang.py`; đếm ID, nhãn, loại cặp trong hai file `explorer_ds.jsonl` | **Đã kiểm chứng** | Script dùng seed 42 và lấy 100 Intra + 100 Inter. Hai artifact Explorer có 200 ID duy nhất và cùng gold: 124 positive, 76 negative (62% positive trong mẫu reproduce). Gemini chia mẫu thành 4 phần 50 cặp do quota; DeepSeek xử lý file 200 cặp thành batch 10. Hai cách batching đều bao phủ cùng 200 ID/gold theo artifact. |
| Tỷ lệ positive Zhang ~57% so với manifest ~9% | Đếm `label = Cause-Effect` chia tổng dòng trong `models/dreci/upstream/data/zhang et/full_eventstoryline.csv`; tính manifest positive chia tổng cặp từ `data/manifest/stats.json` | **Đã kiểm chứng** | Zhang `full_eventstoryline.csv`: 5.684/9.978 cặp có nhãn `Cause-Effect` = **56,97%** (~57%); Intra 1.785/2.638 = 67,66%, Inter 3.899/7.340 = 53,12%. Manifest ESC v1.5: 6.284/66.649 = **9,43%**. Tỷ lệ Zhang 57% là trên toàn bộ CSV, còn mẫu reproduce 200 cặp có 124/200 = 62%. |
| Choose loại cặp và ảnh hưởng tới Recall | So sánh ID/gold trong `explorer_ds.jsonl` với ID trong `explorer_choose.jsonl`; xác nhận quy tắc ở `models/dreci/scripts/merge_reasoner.py` và `evaluate.py` | **Đã kiểm chứng phép đếm và quy tắc** | Gemini: Choose giữ 150/200, loại 50; 8 cặp bị loại có gold dương (42 âm). DeepSeek: giữ 135/200, loại 65; 16 gold dương (49 âm). Cặp bị loại được dự đoán 0, nên 8/124 và 16/124 positive tương ứng thành FN trước Reasoner. Recall sụt tối đa do riêng bước lọc lần lượt là 6,45 và 12,90 điểm phần trăm nếu không tính các lỗi Reasoner khác. |
### C.3. Cách diễn giải kết quả

Trên mẫu 200 cặp, F1 của nhóm lần lượt là 88.44% (Intra), 82.46% (Inter) và 85.82% (Intra + Inter). Các con số này cao hơn các giá trị Dr.ECI zero-shot được paper báo cáo (84.1%, 75.6%, 78.3%). Tuy nhiên, không thể kết luận mô hình Gemini tốt hơn PaLM 2 chỉ từ chênh lệch này, vì model, quy mô mẫu và điều kiện chạy không hoàn toàn giống paper.

**Không đặt các số Dr.ECI trong bảng này cạnh DiffusECI hoặc iLIF như một phép so sánh trực tiếp.** Hai mô hình đó sử dụng thiết lập đánh giá khác; số Dr.ECI trong paper theo giao thức Zhang et al. (2023).

#### Độ bất định của metrics

Các metrics hiện được báo cáo dưới dạng point estimates trên mẫu 200 cặp. Nhóm chưa tính bootstrap confidence intervals (CI) cho Precision, Recall hoặc F1. Vì vậy, báo cáo chưa định lượng độ bất định thống kê của các metrics; các giá trị F1 nên được hiểu là kết quả quan sát trên mẫu reproduce, không phải ước lượng kèm confidence interval cho toàn bộ tập đánh giá.

### C.4. Giới hạn

- Kết quả reproduce hiện tại dựa trên mẫu 200 cặp, không đại diện cho toàn bộ tập Zhang et al.
- Model Gemini thay thế PaLM 2; khác biệt model có thể ảnh hưởng đầu ra zero-shot.
- Repo gốc gọi DeepSeek, do đó cấu hình chạy của nhóm cũng khác cấu hình model được gọi trong repo.
- So sánh với số paper cần được hiểu là đối chiếu có nêu rõ khác biệt giao thức và điều kiện thực nghiệm, không phải tái lập hoàn toàn cùng điều kiện.


### C.5. DeepSeek reproduction — Zhang 200 pairs (provided run evidence)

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

## Phụ lục D. Tài nguyên — W3-TV2-08 đợt 2, bản đủ phạm vi G2 (03/12/2026)

Nguồn: toàn bộ **36 run card** `runs/*.yaml` đã merge tại `origin/main`
`25c1d5b`, không tính `TEMPLATE.yaml`. Đã gồm PR #32, #37, #39, #43 và #44.
Ba mô hình train (DiffusECI-base, RoBERTa-base, iLIF) đều có đủ benchmark
fold 1–5; bảng cũng gồm reproduce v0.9, các run smoke/timing lịch sử,
iLIF Existence và Direction đủ 5 fold, ba hệ thống LLM trên `llm_subset`
và hai run reproduce Dr.ECI trên mẫu Zhang.

`python3 -m analysis.make_resource_table --check` trả **exit 0** cho toàn bộ
run card, kể cả `dreci_smoke.yaml` đã được TV3 chuẩn hóa ở PR #32.
“Bản đủ” chỉ phạm vi card đã nộp: trường chưa đo vẫn là `unknown`,
đặc biệt thời gian benchmark LLM; không coi schema OK là đủ mọi số đo.
Giữ nguyên các card nguồn, không điền ước lượng hoặc thay `unknown` bằng 0.

| Run card | Model | Setting | Data | Fold | GPU | Train h | Infer h | Params total | Trainable | Peak VRAM GiB | LLM | Calls | Tokens in | Tokens out | USD | Validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cot_llm_subset.yaml | cot_llm | manifest | esc_v1.5 | 1 | n/a | unknown | unknown | n/a | n/a | n/a | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 19702 | 27197722 | 1892681 | 1.79 | schema OK |
| diffusECI_fold1.yaml | diffusECI | manifest | esc_v1.5 | 1 | Tesla T4 15360 MiB (machine has 2 x T4; fold 1 on GPU 0, fold 2 in parallel on GPU 1) | 12.2933 | 0.1817 | 168527618 | 168527618 | 8.34 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold2.yaml | diffusECI | manifest | esc_v1.5 | 2 | Tesla T4 15360 MiB (machine has 2 x T4; fold 2 on GPU 1, fold 1 in parallel on GPU 0) | 13.235 | 0.1517 | 168527618 | 168527618 | 7.57 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold3.yaml | diffusECI | manifest | esc_v1.5 | 3 | Tesla T4 15360 MiB (machine has 2 x T4; session 1 on GPU 0 with fold 4 on GPU 1; session 2 alone on GPU 0, Lightning devices=[0]) | 14.2167 | 0.104 | 168527618 | 168527618 | 8.98 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold4.yaml | diffusECI | manifest | esc_v1.5 | 4 | Tesla T4 15360 MiB (machine has 2 x T4; fold 4 on GPU 1, fold 3 in parallel on GPU 0; Lightning devices=[0]) | 6.2333 | 0.0922 | 168527618 | 168527618 | 8.41 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_fold5.yaml | diffusECI | manifest | esc_v1.5 | 5 | Tesla T4 15360 MiB (machine has 2 x T4; fold 5 alone, devices=[0]) | 10.8517 | 0.3083 | 168527618 | 168527618 | 8.62 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_repro_fold1.yaml | diffusECI | original | esc_v0.9 | 1 | Tesla T4 15360 MiB (machine has 2 x T4, --devices 0 uses one) | 36.2167 | 0.1633 | 433267714 | 433267714 | 14.53 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_smoke.yaml | diffusECI | original | esc_v0.9 | 0 | Tesla T4 15360 MiB, driver 580.82.07 | 0.8833 | 0.45 | 433267714 | 433267714 | 12.86 | n/a | n/a | n/a | n/a | n/a | schema OK |
| diffusECI_w2_base_timing.yaml | diffusECI | manifest | esc_v1.5 | 1 | 1 x Tesla T4 (15360 MiB) | 0.4406 | 0.1903 | 168527618 | 168527618 | 4.99 | n/a | n/a | n/a | n/a | n/a | schema OK |
| dreci_llm_subset.yaml | dreci | manifest | esc_v1.5 | 1 | n/a | unknown | unknown | n/a | n/a | n/a | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 48220 | 36680000 | 7700000 | 4.76 | schema OK |
| dreci_repro_zhang_sample.yaml | dreci | original | zhang_200_sample_seed42 | unknown | n/a | unknown | 2.831 | n/a | n/a | n/a | gemini-3.5-flash-lite | 899 | 412157 | 164179 | 0 | schema OK |
| dreci_repro_zhang_sample_deepseek.yaml | dreci | original | zhang_200_sample_seed42 | unknown | n/a | unknown | 0.5841 | unknown | unknown | n/a | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 870 | 382477 | 165459 | 0.0861 | schema OK |
| dreci_smoke.yaml | dreci | original | esc_v0.9 | unknown | n/a | unknown | 0.0475 | n/a | n/a | n/a | gemini-3.5-flash-lite | 25 | 12280 | 4876 | unknown | schema OK |
| ilif_fold1.yaml | ilif | manifest | esc_v1.5 | 1 | Tesla T4 | 1.5247 | 0.0101 | 115391234 | 115391234 | 7.96 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold2.yaml | ilif | manifest | esc_v1.5 | 2 | Tesla T4 | 1.4079 | 0.0082 | 115391234 | 115391234 | 7.98 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold3.yaml | ilif | manifest | esc_v1.5 | 3 | Tesla T4 | 1.3757 | 0.0062 | 115391234 | 115391234 | 7.94 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold4.yaml | ilif | manifest | esc_v1.5 | 4 | Tesla T4 | 1.4372 | 0.004 | 115391234 | 115391234 | 7.97 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_fold5.yaml | ilif | manifest | esc_v1.5 | 5 | Tesla T4 | 1.1185 | 0.0193 | 115391234 | 115391234 | 7.97 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold1.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 1.2466 | 0.2102 | 115391234 | 115391234 | 7.89 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold2.yaml | ilif | original | esc_v0.9 | 2 | Tesla T4 | 1.1882 | 0.2812 | 115391234 | 115391234 | 7.90 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold3.yaml | ilif | original | esc_v0.9 | 3 | Tesla T4 | 1.204 | 0.2372 | 115391234 | 115391234 | 7.93 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold4.yaml | ilif | original | esc_v0.9 | 4 | Tesla T4 | 1.1725 | 0.2576 | 115391234 | 115391234 | 7.89 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_exist_fold5.yaml | ilif | original | esc_v0.9 | 5 | Tesla T4 | 1.1388 | 0.2706 | 115391234 | 115391234 | 7.21 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold1.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 1.6412 | 0.2606 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold2.yaml | ilif | original | esc_v0.9 | 2 | Tesla T4 | 1.4131 | 0.3426 | 115393539 | 115393539 | 7.89 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold3.yaml | ilif | original | esc_v0.9 | 3 | Tesla T4 | 1.4409 | 0.299 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold4.yaml | ilif | original | esc_v0.9 | 4 | Tesla T4 | 1.3798 | 0.2909 | 115393539 | 115393539 | 7.89 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_repro_fold5.yaml | ilif | original | esc_v0.9 | 5 | Tesla T4 | 1.3767 | 0.3165 | 115393539 | 115393539 | 7.21 | n/a | n/a | n/a | n/a | n/a | schema OK |
| ilif_smoke.yaml | ilif | original | esc_v0.9 | 1 | Tesla T4 | 0.0511 | 0.0071 | 115393539 | 115393539 | 7.88 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold1.yaml | roberta_base | manifest | esc_v1.5 | 1 | Tesla T4 15360 MiB | 9.275 | 0.0133 | 125827586 | 125827586 | 7.70 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold2.yaml | roberta_base | manifest | esc_v1.5 | 2 | Tesla T4 15360 MiB (cuda_visible_devices 1 of a 2 x T4 machine) | 10.0633 | 0.0133 | 125827586 | 125827586 | 7.31 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold3.yaml | roberta_base | manifest | esc_v1.5 | 3 | Tesla T4 15360 MiB (cuda_visible_devices 0 of a 2 x T4 machine; fold 4 ran in parallel on GPU 1) | 11.18 | 0.0083 | 125827586 | 125827586 | 8.69 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold4.yaml | roberta_base | manifest | esc_v1.5 | 4 | Tesla T4 15360 MiB (cuda_visible_devices 1 of a 2 x T4 machine; fold 3 ran in parallel on GPU 0) | 11.2183 | 0.005 | 125827586 | 125827586 | 8.74 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_fold5.yaml | roberta_base | manifest | esc_v1.5 | 5 | Tesla T4 15360 MiB (cuda_visible_devices all on a 2 x T4 machine, training on device 0) | 8.0633 | 0.0233 | 125827586 | 125827586 | 7.69 | n/a | n/a | n/a | n/a | n/a | schema OK |
| roberta_base_w2_timing.yaml | roberta_base | manifest | esc_v1.5 | 1 | 1 x Tesla T4 (15360 MiB) | 0.2633 | 0.0222 | 125827586 | 125827586 | 4.79 | n/a | n/a | n/a | n/a | n/a | schema OK |
| vanilla_llm_subset.yaml | vanilla_llm | manifest | esc_v1.5 | 1 | n/a | unknown | unknown | n/a | n/a | n/a | deepseek-ai/DeepSeek-V4.1-Flash-1017 | 12631 | 5166031 | 1327416 | 0.5 | schema OK |

Explicit null hardware/time/params/llm blocks are n/a; missing fields and null measurements inside a block are unknown. Unknown/TODO values are unmeasured, not zero. Infer time follows each run card; cumulative test time and one-pass latency are not interchangeable. Schema OK checks required fields, not experimental completion.

Lệnh sinh phần bảng: `python3 -m analysis.make_resource_table --out report/tables/resources.md` (từ repo root). Sau khi sinh, giữ/cập nhật ghi chú phạm vi ở đầu và lệnh này dưới bảng.
