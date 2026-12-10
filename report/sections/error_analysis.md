# Phân tích lỗi tổng hợp và so sánh chéo

Mục này gộp phân tích lỗi của từng mô hình ([DiffusECI](diffusECI.md#5-phân-tích-lỗi),
[iLIF](ilif.md#5-phân-tích-lỗi-khoảng-cách-đồng-tham-chiếu-và-giới-hạn-iter_prop), [Dr.ECI](dreci.md#5-phân-tích-lỗi))
để trả lời hai câu hỏi: mỗi họ mô hình sai ở đâu, và lỗi của chúng chồng lên nhau hay bổ trợ nhau. Mục 4 tổng hợp các ca
nghi vấn nhãn và thảo luận hàm ý cho hướng kết hợp mô hình lai (ngoài phạm vi triển khai đợt nộp này).

Mọi con số chép từ ba bảng sinh bằng script: [slices_llm_subset.md](../tables/slices_llm_subset.md) (`analysis.slices`),
[error_taxonomy.md](../tables/error_taxonomy.md) (`analysis.summarize_errors`) và
[cross_errors.md](../tables/cross_errors.md) (`analysis.cross_model`). Phép tính thêm (tỉ số) ghi rõ cách tính. Ký hiệu:
D = DiffusECI-base, I = iLIF, R = RoBERTa-base.

## 1. Giao thức

### 1.1. Lát cắt tự động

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

Đơn vị %. [slices_llm_subset.md](../tables/slices_llm_subset.md)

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

### 1.2. Gán nhãn tay 90 lỗi

Mỗi mô hình paper có 30 lỗi trên `llm_subset` do thành viên phụ trách gán nhãn: DiffusECI-base (TV1), iLIF (TV2), Dr.ECI
(TV3). Mẫu lấy bằng `analysis.sample_errors` (seed 42): 15 FP và 15 FN, cân bằng thành 15 intra và 15 inter. Chạy lại lệnh
lấy mẫu cho ra đúng 7 cột đầu của cả ba file theo cùng thứ tự. Ba baseline (RoBERTa-base, Vanilla LLM, CoT LLM) không được
gán nhãn; TV1 ghi thêm dự đoán của RoBERTa-base trong phần giải thích của DiffusECI-base.

Mã lỗi theo [giao ước mục 7](../../docs/contracts.md#7-file-gán-nhãn-lỗi). Ranh giới giữa các mã do TV4 chốt ngày 03/12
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

## 2. Phân bố lỗi theo taxonomy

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
[error_taxonomy.md](../tables/error_taxonomy.md) mục 3–4.

1. **FN của cả ba mô hình có chung nguyên nhân: đồng tham chiếu và quan hệ ngầm.** `COREF` là mã nhiều nhất ở cả ba mô hình
   (27/90 cặp), trong đó 22 cặp là FN và 25 cặp là inter. `IMPLICIT` có 18 cặp, tất cả là FN, 14 cặp là intra. Trong 15 FN
   của mỗi mô hình, `COREF` chiếm 7 (D), 8 (I), 7 (Dr.ECI) và `IMPLICIT` chiếm 7, 6, 5. Như vậy các cặp bị bỏ sót chủ yếu là
   cặp có nhãn nhờ nối qua mention đồng tham chiếu (cặp `.tab`, hoặc cặp XML nối sự kiện bao trùm với sự kiện con), hoặc cặp
   cùng câu không có từ nối nhân quả. Với DiffusECI-base và RoBERTa-base, điều này khớp với recall `tab` thấp ở mục 1.1; với
   iLIF và Dr.ECI, recall `tab` và `xml` chênh nhau ít.
2. **FP khác nhau theo họ mô hình.** FP của DiffusECI-base có `COREF` 4 (hai trigger cùng chỉ một sự kiện, ví dụ cụm động từ
   nhẹ + danh từ). FP của iLIF có `INDIRECT` 7/15: mô hình nối tắt hai sự kiện đi qua một sự kiện trung gian. Điều này phù
   hợp với giả thuyết lan truyền qua đồ thị, nhưng không có vết dự đoán từng vòng nên không ai gán `ITER_PROP`
   ([iLIF mục 5](ilif.md#5-phân-tích-lỗi-khoảng-cách-đồng-tham-chiếu-và-giới-hạn-iter_prop)). FP của Dr.ECI không có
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

## 3. So sánh chéo giữa các mô hình

Bảng A xét ba mô hình huấn luyện trên đủ 5 fold. Bảng B xét thêm Dr.ECI trên `llm_subset`. Định nghĩa nhóm và ví dụ đầy đủ ở
[cross_errors.md](../tables/cross_errors.md).

### 3.1. Ba mô hình huấn luyện cùng sai nhiều cặp (Bảng A, 5 fold)

- **Gần một nửa cặp dương bị cả ba bỏ sót**: D✗ I✗ R✗ chiếm 2.507/5.576 cặp dương (44,96%), cao hơn ở inter (49,73%) so với
  intra (35,30%). Ngược lại, chỉ 2,20% cặp âm bị cả ba cùng báo nhầm.
- **D và R sai gần như trên cùng các cặp.** Jaccard tập FN của D/R là 82,27%, FP là 54,43%; hai cặp có iLIF thấp hơn hẳn (FN
  63,32% và 65,94%, FP 23,15% và 22,12%). Điều này khớp với việc D và R chung backbone, dữ liệu và siêu tham số, chỉ khác
  module diffusion.
- **Gộp OR ba mô hình không có lợi.** Đoán dương khi ít nhất một mô hình đoán dương cho recall 55,04% nhưng precision 30,83%,
  F1 39,52%, thấp hơn DiffusECI-base một mình (40,26%). Cách gộp này chỉ có lợi ở intra (54,56% so với 50,78%).

### 3.2. Mô hình huấn luyện và Dr.ECI bổ trợ nhau (Bảng B, `llm_subset`)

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

### 3.3. Nối với nhãn lỗi

[cross_errors.md mục 5](../tables/cross_errors.md#5-nối-với-gán-nhãn-lỗi) đặt 90 cặp gán nhãn vào mẫu hình D/I/R của
Bảng A (trên fold 1):

- Ở mẫu hình **D✗ I✗ R✗**, mã của cả ba file chủ yếu là `COREF` và `IMPLICIT` (DiffusECI-base 7 và 6, iLIF 9 và 5, Dr.ECI 5
  và 4). Lỗi chung của các mô hình huấn luyện vì thế chính là hai nguyên nhân FN ở mục 2.
- Các lỗi Dr.ECI nằm ở mẫu hình **D✓ I✓ R✓** (ba mô hình huấn luyện đều đúng) mang mã `OTHER` 5, `LABEL_NOISE` 5,
  `TEMPORAL` 3, `INDIRECT` 2. Đây là FP của Dr.ECI mà bộ lọc dựa trên mô hình huấn luyện có thể loại.

### 3.4. Ví dụ điển hình

| Nhóm | Cặp | Câu (trigger in đậm) | Ghi chú |
|---|---|---|---|
| Cả ba mô hình huấn luyện cùng sai, FN; cả ba LLM đúng | `1_14ecbplus` e2–e9, inter, sd 5 | Lindsay Lohan Checks Into Betty Ford Rehab – Where She **'Knows** Everyone' … She is interested in **going back** to Betty Ford because she knows everyone there. | `COREF`: *'Knows* ở tiêu đề đồng tham chiếu với *knows everyone* ở thân bài, nơi có *because* |
| Cả ba mô hình huấn luyện cùng sai, FP | `4_4ecbplus` e7–e8, intra | … Esther Williams, **died** on 6th June in her **sleep**. | `TEMPORAL` |
| Chỉ Dr.ECI đúng | `5_1ecbplus` e1–e4, inter, sd 2 | Cheeks **returns** as Sixers' fixer … Billy King … **pushing out** Jim O'Brien … and bringing in Maurice Cheeks … | `COREF`, `IMPLICIT`; Vanilla sai, CoT đúng |
| Chỉ mô hình huấn luyện đúng, FN của LLM | `1_10ecbplus` e13–e16, intra | … after a probation **violation** in a prior drunk driving **case**. | `INDIRECT`: *case* → quản chế → *violation*; cả ba LLM sai |
| Chỉ mô hình huấn luyện đúng, FP của LLM | `1_12ecbplus` e7–e22, inter, sd 3 | … **chickening out** when she got there … the vehicle left without the actress ever **getting out**. | `OTHER`: hai hành động cùng một diễn biến, văn bản không nêu nhân quả; Dr.ECI và CoT đoán dương |

Câu và dự đoán lấy từ [cross_errors.md mục 4](../tables/cross_errors.md#4-ví-dụ); mã lỗi từ các file
`analysis/annotations/*.csv`.

## 4. Nghi vấn nhãn và hàm ý cho mô hình lai

### 4.1. Tám ca `LABEL_NOISE`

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

Nguồn: cột `explanation` của [diffusECI.csv](../../analysis/annotations/diffusECI.csv),
[ilif.csv](../../analysis/annotations/ilif.csv), [dreci.csv](../../analysis/annotations/dreci.csv).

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

### 4.2. Hàm ý cho hướng kết hợp mô hình lai (thảo luận)

Nhóm chốt không triển khai mô hình lai (Mốc 2) trong đợt nộp này để tập trung hoàn thiện Mốc 1
([Thực nghiệm mục 6](experiments.md#6-trạng-thái-mốc-1-và-quyết-định-phạm-vi)). Tuy nhiên, nếu phát triển một hệ thống lai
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
   [reproduce DiffusECI mục 3.1](reproduce_diffusECI.md#31-benchmark-diffuseci-base-5-fold-trên-manifest-v10-cập-nhật-2026-11-27),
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

## 5. Hạn chế

- **Mẫu nhỏ và cân bằng.** 30 lỗi mỗi mô hình, lấy cân bằng FP/FN và intra/inter; tỷ lệ mã mô tả mẫu, không phải tần suất
  lỗi trên toàn bộ dự đoán, và chưa có khoảng tin cậy.
- **Mỗi mô hình một người gán nhãn**, không có gán nhãn chéo hay độ đồng thuận. Người gán thấy gold, dự đoán và (với
  DiffusECI-base) dự đoán của RoBERTa-base. Chuẩn ranh giới mã được chốt sau lượt gán đầu và các file đã sửa lại theo chuẩn.
- **`ITER_PROP` không được gán** vì không có vết dự đoán từng vòng của iLIF.
- **Ba baseline không được gán nhãn**; so sánh LLM chỉ trên fold 1, so sánh ba mô hình huấn luyện (Bảng A) trên 5 fold.
- **Lát cắt chỉ mô tả.** Các nhóm khác nhau đồng thời về tài liệu, topic và mật độ nhãn; lát cắt không phải thí nghiệm có
  đối chứng.

## 6. Tái tạo

```bash
for m in diffusECI roberta_base ilif dreci vanilla_llm cot_llm; do
  python -m analysis.slices --pred predictions/$m --subset llm_subset; echo
done                                                       # slices_llm_subset.md
python -m analysis.sample_errors --pred predictions/<model_id> --subset llm_subset \
  --out <thư mục tạm>/<model_id>.csv                       # so 7 cột đầu với analysis/annotations/<model_id>.csv
python -m analysis.summarize_errors --out report/tables/error_taxonomy.md
python -m analysis.cross_model                             # cross_errors.md, cross_errors.json
```
