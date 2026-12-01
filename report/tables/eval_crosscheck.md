# Đối chiếu `eval/eval.py` với cách chấm của repo gốc

> W3-TV4-01, TV4, 24/11/2026 (cập nhật 27/11/2026: đối chiếu của TV1 ở #38, reproduce iLIF `exist/`). Mục đích: xác nhận script chấm chung cho cùng kết quả với script của từng repo trên dự
> đoán reproduce (ESC v0.9, setting original), để số trên bảng chính (tính bằng `eval.py`) so được với số reproduce.
> Ngưỡng chấp nhận: chênh ≤ 0,1 điểm F1, hoặc nguyên nhân đã xác định.

## Cách làm

`eval.py` chỉ chấm `test_docs` của một fold manifest, còn dự đoán reproduce phủ test của split riêng của repo. Script
`eval/crosscheck_repro.py` sao manifest kiểm tra v0.9 (`data/checks/manifest_v0.9`) ra thư mục tạm, đặt `test_docs` của
fold 1 = các tài liệu trong file dự đoán, rồi chạy `validate_predictions` và `eval.py` **không sửa**. Script viết độc lập
với `models/diffusECI/scripts/score_repro.py` (TV1) và `models/ilif/scripts/score_contract_reproduce.py` (TV2). Nó báo:

- `eval.py`: gold lấy từ manifest v0.9;
- gold của file: TP/FP/FN đếm thẳng từ trường `gold`/`pred` (nhãn của repo);
- DiffusECI: độ đo của repo, cộng 1 vào TP, số dự đoán dương và số gold dương (`trainer.py:126-128`);
- iLIF: existence (gold ≠ 0, pred ≠ 0) đếm thẳng từ output upstream `test_best.jsonl`, so với file giao ước theo từng
  (tài liệu, loại cặp, gold, pred), không cần ánh xạ ID sự kiện.

## Kết quả (F1 %, Intra / Inter / Intra+Inter)

| Mô hình, tập | `eval.py` (gold manifest) | Gold của file | Số của repo | Chênh `eval.py` − repo | Kết luận |
|---|---|---|---|---|---|
| DiffusECI fold 0, test topic 37/41 (25 tài liệu, 9.514 cặp) | 40.80 / 40.28 / **40.41** | 40.80 / 40.28 / 40.41 | `RESULT IN FOLD 0` = **0.4051282051282052** (+1 smoothing) | Tính lại +1 smoothing từ TP/FP/FN của `eval.py`: **0.4051282051282052**, trùng từng chữ số. Chênh chỉ do smoothing: −0,10 (all) | **Khớp** |
| DiffusECI fold 0, dev KFold (47 tài liệu, 10.864 cặp) | 66.35 / 61.64 / **63.16** | như cột trước | Log train 63,25 (+1 smoothing, theo mẫu của repo) | +1 smoothing trên cùng dự đoán: 63,20 → chênh do smoothing −0,04. Còn 0,05 so với log: dự đoán lại bằng DDIM bắt đầu từ `torch.rand` (0,28 theo mẫu, `reproduce_diffusECI.md` nguồn 13) và 12 cặp hai chiều (nguồn 6) | **Khớp** (≤ 0,1 trên cùng dự đoán) |
| iLIF fold 1 seed 209, run 3 lớp gộp existence, test KFold (47 tài liệu, 10.319 cặp) | 64.71 / 41.47 / **48.20** | 64.00 / 39.76 / **46.79** | `merge_labels.py` existence: 64.00 / 39.76 / **46.79** | Gold của file = repo: **0,00**. `eval.py` +1,41 (all), vì 110 cặp (19 intra, 91 inter) có nhãn pickle của tác giả khác nhãn manifest v0.9 | **Khớp** trên nhãn của repo; chênh với gold manifest đã rõ nguyên nhân |

Chi tiết TP/FP/FN (all): DiffusECI test 236 / 388 / 308; dev 613 / 393 / 322. iLIF gold của file 383 / 404 / 467 (trùng
`runs/evidence/ilif_repro_fold1/existence_verified.json`); iLIF gold manifest 396 / 391 / 460.

**Kiểm tra thêm cho iLIF.** Output upstream `test_best.jsonl` (epoch 22) đếm existence trực tiếp cũng ra 383 / 404 / 467,
và khớp file giao ước ở cả 297 ô (tài liệu × loại cặp × gold/pred), 0 ô lệch. Như vậy adapter `to_predictions.py` của
TV2 (PR #30) không làm mất hay đổi dự đoán nào, và số 48,20 của TV2 cho gold manifest cũng được tái lập độc lập.

**Nguyên nhân chênh iLIF với gold manifest.** Nhãn pickle của tác giả lệch nhãn XML ∪ `.tab` 261 cặp trên toàn v0.9
(`data/checks/report.md`, `data/checks/report_causes.md`); trong 47 tài liệu test fold 1 có 110 cặp lệch (đếm bằng script
trên, so trường `gold` của file với manifest v0.9). Theo quyết định
19/11/2026, reproduce iLIF báo số trên **nhãn pickle gốc**; benchmark v1.5 dùng nhãn manifest cho mọi mô hình.

**DiffusECI, đối chiếu độc lập thứ hai.** `models/diffusECI/scripts/score_repro.py` của TV1 (PR #38) chấm cùng hai file
reproduce qua `eval.py`: 0 lỗi validate, 40,80 / 40,28 / 40,41 (test) và 66,35 / 61,64 / 63,16 (dev), trùng bảng trên.
Hai script viết độc lập cho cùng kết quả.

**iLIF Existence 2 lớp (bộ `exist/`).** Sau 26/11/2026, reproduce Existence của iLIF là run train 2 lớp trên bộ
`exist/` của tác giả (PR #37 fold 1, PR #39 fold 2–5), không còn là run 3 lớp ở bảng trên. Run 2 lớp chưa có file dự
đoán theo giao ước nên chưa có dòng `eval.py`. Với nhãn 0/1, metric upstream chính là existence, và TV2 đã kiểm bằng
scorer độc lập trên cả 30 epoch (`runs/evidence/ilif_repro_exist_fold<k>/existence_verified.json`). Kết luận về `eval.py`
ở dưới dựa trên run 3 lớp và không phụ thuộc run nào được chọn làm số reproduce.

## Kết luận

- `eval.py` cho đúng số của repo trên cả hai mô hình khi dùng cùng nhãn; chênh còn lại chỉ do quy ước (+1 smoothing của
  DiffusECI, tối đa 0,10 điểm) hoặc do nhãn (iLIF, 110 cặp). Không cần sửa `eval.py`.
- Số reproduce đưa vào báo cáo: DiffusECI 40,41 (test, không smoothing) và 63,16 (dev). iLIF Existence lấy từ run 2 lớp
  `exist/`, trung bình 5 fold 62,94 theo cách tổng hợp của upstream (`reproduce_ilif.md`, PR #39); 46,79 của run 3 lớp
  chỉ để tham khảo. Khi đặt cạnh số công bố, ghi rõ DiffusECI bỏ smoothing (−0,10) và iLIF chấm trên nhãn pickle.

## Tái tạo

Chạy từ `ECI_NLP/`:

```bash
python -m eval.crosscheck_repro --pred runs/evidence/diffusECI_repro_fold1/diffusECI_repro_test.jsonl --expect-docs 25
python -m eval.crosscheck_repro --pred runs/evidence/diffusECI_repro_fold1/diffusECI_repro_dev.jsonl --expect-docs 47
python -m eval.crosscheck_repro --pred runs/evidence/ilif_repro_fold1/predictions/ilif/fold1.jsonl --expect-docs 47 \
    --ilif-raw runs/evidence/ilif_repro_fold1/test_best.jsonl
python -m unittest eval.tests.test_crosscheck_repro -v
```

Thêm `--out <file>.json` để lưu đủ TP/FP/FN, P, R của mọi cột.
