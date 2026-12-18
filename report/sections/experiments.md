# Thực nghiệm

Mục này so sánh sáu hệ thống trên cùng một giao thức: ba mô hình huấn luyện (DiffusECI-base, RoBERTa-base, iLIF) chạy
đủ 5 fold của manifest v1.0 trên ESC v1.5, và ba hệ thống LLM không huấn luyện (Dr.ECI, Vanilla LLM, CoT LLM) chạy trên
`llm_subset`, tức toàn bộ test fold 1. Dữ liệu, cách chia và độ đo ở [Dữ liệu và giao thức](data_protocol.md). Chi tiết
từng mô hình ở [DiffusECI](diffusECI.md), [iLIF](ilif.md) và [Reproduce Dr.ECI](reproduce_dreci.md).

Mọi con số trong mục này chép từ bảng sinh bằng script hoặc từ run card, có link tới nguồn ở cuối mỗi đoạn:
[main_folds.md](../tables/main_folds.md), [main_llm_subset.md](../tables/main_llm_subset.md) (`analysis.make_main_tables`),
[slices_llm_subset.md](../tables/slices_llm_subset.md) (`analysis.slices`) và `runs/*.yaml`. Phép tính thêm (hiệu,
tỉ số) ghi rõ cách tính.

## 1. Hệ thống và cấu hình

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

## 2. Phần cứng, thời gian và chi phí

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
[Bảng tài nguyên](../tables/resources.md) · [Run card](../../runs/)

## 3. Kết quả chính

### 3.1. Ba mô hình huấn luyện, 5 fold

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
[main_folds.md](../tables/main_folds.md)

![F1 Intra+Inter theo fold](../figures/main_f1_by_fold.png)

### 3.2. Sáu hệ thống trên `llm_subset` (test fold 1: 52 tài liệu, 12.685 cặp, 1.145 cặp dương)

| Hệ thống | Intra P / R / F1 (%) | Inter P / R / F1 (%) | Intra+Inter P / R / F1 (%) | Chi phí (USD) |
|---|---:|---:|---:|---:|
| DiffusECI-base | 45,23 / 33,68 / 38,61 | 35,52 / 8,50 / 13,71 | 41,42 / 16,86 / **23,96** | — |
| RoBERTa-base | 41,27 / 27,37 / 32,91 | 37,08 / 8,63 / 14,00 | 39,53 / 14,85 / **21,59** | — |
| iLIF | 39,57 / 23,95 / 29,84 | 15,26 / 15,56 / 15,40 | 20,79 / 18,34 / **19,49** | — |
| Dr.ECI | 29,31 / 56,84 / 38,68 | 18,22 / 52,03 / 26,98 | 21,01 / 53,62 / **30,19** | 4,76 |
| Vanilla LLM | 30,20 / 55,79 / 39,19 | 22,98 / 45,75 / 30,59 | 25,26 / 49,08 / **33,35** | 0,50 |
| CoT LLM | 28,47 / 63,16 / 39,25 | 16,79 / 58,95 / 26,14 | 19,58 / 60,35 / **29,57** | 1,79 |

[main_llm_subset.md](../tables/main_llm_subset.md) · [slices_llm_subset.md](../tables/slices_llm_subset.md)

![F1 Intra và Inter](../figures/main_f1_intra_inter.png)

## 4. Nhận xét

### 4.1. Tác động của diffusion (DiffusECI-base so với RoBERTa-base)

Trên 5 fold, DiffusECI-base hơn baseline **+0,30 điểm F1** (40,26 so với 39,96): recall cao hơn 4,73 điểm, precision thấp
hơn 4,96 điểm. DiffusECI thắng ở fold 1–3 và thua ở fold 4–5; trên `llm_subset` mức chênh là +2,37 điểm (23,96 so với
21,59). Cả hai mới chạy một seed và độ lệch chuẩn giữa các fold (12,70 và 14,14 điểm) lớn hơn nhiều so với mức chênh, nên
chỉ kết luận được: trong lần chạy này, diffusion đổi một phần precision lấy recall và cho lợi ích F1 nhỏ. Chi phí đi kèm là
thời gian huấn luyện gấp khoảng 1,31 lần (3.035,8 / 2.314,9 phút, tính trên fold 1, 2, 3, 5, nơi cả hai mô hình chạy đủ
35 epoch; fold 4 của DiffusECI dừng sớm ở 16 epoch nên không so tổng 5 fold) và thêm 42,7 triệu tham số. Phân tích chi tiết ở
[DiffusECI](diffusECI.md#3-benchmark-5-fold-trên-esc-v15).

### 4.2. Intra, Inter và biến thiên giữa các fold

Cả ba mô hình huấn luyện đều có F1 Inter thấp hơn Intra 14–19 điểm trên 5 fold (DiffusECI 50,78 → 34,97; RoBERTa 49,43 →
34,94; iLIF 48,45 → 29,22). F1 thay đổi mạnh theo fold: cả ba đạt cao nhất ở fold 3–4, nơi tỉ lệ cặp dương inter là 15,2% và
16,5%, và thấp nhất ở fold 1 (7,2% dương inter). Tuy vậy fold 5 có tỉ lệ dương inter thấp nhất (3,5%) mà F1 của cả ba
mô hình vẫn cao hơn fold 1, nên F1 không tăng đều theo mật độ cặp dương. Thứ hạng giữa ba mô hình không ổn định theo fold (RoBERTa-base cao nhất ở
fold 4–5), nên các kết luận so sánh dựa trên số micro 5 fold, không dựa trên một fold. Mỗi fold đổi cả tập topic test, tập
train và checkpoint, nên chưa tách được ảnh hưởng của mật độ nhãn với độ khó của topic. [Bảng chia dữ liệu](data_protocol.md#3-chia-dữ-liệu)

### 4.3. iLIF thấp hơn hai mô hình RoBERTa

iLIF kém RoBERTa-base 5,53 điểm F1 micro (34,43 so với 39,96), chủ yếu ở Inter: precision Inter 24,87% so với 40,12%. Trên
fold 1, iLIF có 661 FP inter so với 112 của RoBERTa-base và 118 của DiffusECI-base; recall inter vì thế cao nhất trong ba
mô hình huấn luyện (15,56%), nhưng precision tổng chỉ còn 20,79%. Ở Intra, nơi lan truyền liên câu ít tác động, iLIF vẫn thấp
hơn RoBERTa-base trên fold 1 (29,84 so với 32,91), nhưng cao hơn về precision Intra 5 fold (53,62% so với 52,23%). Hai giả
thuyết: (1) backbone khác (`bert-base-uncased` so với `roberta-base`); (2) cạnh sai trong đồ thị lặp ảnh hưởng tới các cặp
chung sự kiện. Dự đoán cuối không đủ để chứng minh (2) — xem [iLIF mục 5](ilif.md#5-phân-tích-lỗi-khoảng-cách-đồng-tham-chiếu-và-giới-hạn-iter_prop).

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
[backbone_ablation.md](../tables/backbone_ablation.md)

### 4.4. Mô hình huấn luyện so với LLM trên `llm_subset`

Trên fold 1, ba hệ thống LLM đạt F1 29,57–33,35%, cao hơn ba mô hình huấn luyện (19,49–23,96%). Hai họ mô hình sai theo hai
kiểu ngược nhau:

| Họ | Precision tổng | Recall tổng | Recall Inter | Recall cặp dương nguồn `.tab` | Tỉ lệ đoán dương |
|---|---:|---:|---:|---:|---:|
| DiffusECI-base, RoBERTa-base | 39,53–41,42% | 14,85–16,86% | 8,50–8,63% | 8,90–9,50% | 3,39–3,67% |
| Dr.ECI, Vanilla, CoT | 19,58–25,26% | 49,08–60,35% | 45,75–58,95% | 45,55–57,86% | 17,54–27,82% |

Tỉ lệ đoán dương = (TP + FP) / 12.685, tính từ [slices_llm_subset.md](../tables/slices_llm_subset.md); tỉ lệ dương thật là
9,03%. iLIF không có trong bảng vì nằm giữa hai nhóm (P 20,79%, R 18,34%). Hai mô hình RoBERTa đoán dương ít hơn tỉ lệ thật và gần như bỏ sót cặp inter cùng cặp có nhãn nhờ mở rộng đồng tham
chiếu (`.tab`, 674/1.145 cặp dương). LLM đoán dương gấp 2–3 lần tỉ lệ thật, bắt được khoảng một nửa số cặp này nhưng kéo
theo nhiều FP.

**Không khái quát kết quả này cho toàn ESC v1.5.** Fold 1 là fold thấp nhất của cả ba mô hình huấn luyện: thấp hơn micro 5 fold
của chính chúng 16,30 (DiffusECI-base), 18,37 (RoBERTa-base) và 14,94 điểm (iLIF). Ở fold 3–4, các mô hình này đạt 45,67–57,10%.
LLM không học từ train nên không bị ảnh hưởng bởi việc topic test chưa từng xuất hiện như mô hình huấn luyện. Muốn
biết LLM có hơn trên toàn tập hay không cần chạy LLM trên các fold khác, việc này nằm ngoài ngân sách và lịch của Mốc 1.

### 4.5. Dr.ECI, Vanilla và CoT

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
trong tài liệu. [Reproduce Dr.ECI mục 5](reproduce_dreci.md#5-deepseek-reproduction--zhang-200-pairs-provided-run-evidence)

### 4.6. Tóm tắt

1. Điểm tuyệt đối thấp hơn các paper (63–78% → 20–40%). Cả ba paper đã được tái lập gần số công bố theo thiết lập gốc
   (DiffusECI 63,16% dev, iLIF 62,94%, Dr.ECI 78,97%). Khác biệt giao thức (tách topic giữa train và test, chấm mọi cặp
   trong tài liệu) là nguyên nhân chính được dự đoán. Cùng checkpoint DiffusECI giảm từ 63,16 (dev) xuống 40,41 trên topic
   37/41, nhưng chưa có đối chứng để tách khỏi độ khó của topic, phiên bản dữ liệu và backbone
   ([reproduce DiffusECI](reproduce_diffusECI.md), bảng nguyên nhân dòng 1).
2. Trên cùng giao thức và cùng encoder `roberta-base`, diffusion cho lợi ích F1 nhỏ (+0,30 điểm [−0,93; 1,50], một seed).
   iLIF thấp hơn RoBERTa-base khoảng 5,5 điểm; đổi iLIF sang `roberta-base` thu hẹp được 2,20 điểm (khoảng 40%), phần còn
   lại (3,33 điểm) là do phương pháp và nằm ở FP inter.
3. Trên fold 1, LLM hơn mô hình huấn luyện về F1 nhờ recall; mô hình huấn luyện có precision cao hơn khoảng 1,6–2,1 lần. Pipeline
   nhiều agent của Dr.ECI không hơn prompt trực tiếp trên tập mất cân bằng này, trong khi tốn gấp khoảng 9,5 lần.

## 5. Hạn chế

- **Một seed** cho mỗi mô hình huấn luyện. Chênh lệch ở mục 4.3 có khoảng tin cậy bootstrap theo tài liệu, nhưng khoảng này
  không bao gồm biến thiên giữa các seed. `ilif_roberta` giữ `t_lr` 2e-5 của iLIF, không dò lại siêu tham số cho `roberta-base`.
- **`llm_subset` chỉ là fold 1**, cũng là fold khó nhất với mô hình huấn luyện. Fold 1 được chốt ngày 20/11 trước khi có kết
  quả, có tỉ lệ dương (9,03%) gần tỉ lệ của 20 topic chia fold (9,66%) và giữ đúng thứ hạng của ba mô hình huấn luyện so với micro 5 fold, nhưng
  không đại diện cho mức chênh giữa LLM và mô hình huấn luyện. Nếu làm lại với cùng ngân sách, nên lấy mẫu tài liệu đều từ 5 fold.
- **Run card LLM** không ghi thời gian chạy và `repo_commit`; chi phí Vanilla/CoT là phân bổ ước tính. Vanilla có 269 dòng
  ban đầu không phân tích được câu trả lời, đã xử lý lại từ cache (65 thành `pred = 1`, 204 thành `pred = 0`); CoT có 4 dòng
  (đều `pred = 0`). Prompt Vanilla/CoT thực chạy có đánh dấu hai sự kiện trong ngữ cảnh
  ([Dr.ECI mục 2](dreci.md#2-thiết-lập-thực-nghiệm), theo xác nhận của TV3 và mã runner).
- **Số reproduce (ESC v0.9) và benchmark (ESC v1.5) không đặt cạnh nhau để xếp hạng**: khác phiên bản dữ liệu, cách chia,
  tiền xử lý và cách tổng hợp F1 ([Dữ liệu và giao thức](data_protocol.md#7-giới-hạn)).

## 6. Trạng thái Mốc 1 và quyết định phạm vi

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

Các nhận định về khả năng kết hợp mô hình huấn luyện và LLM (dựa trên `score` đã lưu trong `runs/evidence/` và ngân sách API còn lại 37,95 USD) được giữ lại ở mức thảo luận hướng phát triển tiếp theo trong [Phân tích lỗi mục 4.2](error_analysis.md#42-hàm-ý-cho-hướng-kết-hợp-mô-hình-lai-thảo-luận), không triển khai mã nguồn trong đợt nộp này.

## 7. Tái tạo

```bash
python -m analysis.make_main_tables                       # main_folds.md, main_llm_subset.md, figures
for m in diffusECI roberta_base ilif dreci vanilla_llm cot_llm; do
  python -m analysis.slices --pred predictions/$m --subset llm_subset; echo
done                                                      # slices_llm_subset.md
python -m analysis.make_resource_table --out report/tables/resources.md
python -m analysis.backbone_ablation --n-boot 2000 --seed 42   # backbone_ablation.md/.json (mục 4.3)
```
