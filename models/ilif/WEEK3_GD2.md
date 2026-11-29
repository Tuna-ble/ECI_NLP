# TV2 — Sprint tuần 3, giai đoạn 2

Đối chiếu ngày 29/11/2026 với `sprint_tuan_3_gd2.docx` bản 1.2 và main
`e764d64`. Đã xét cả PR đã merge và đang mở; thực nghiệm hoàn thành được
phân biệt với nghiệm thu qua merge.

| Task | Kết quả thực tế / PR | Phần còn lại |
| --- | --- | --- |
| W3-TV2-01 | [#30](https://github.com/Tuna-ble/ECI_NLP/pull/30) đã merge; chạy lại scorer giao ước khớp original-gold 64.00 / 39.76 / 46.79 và frozen-gold 64.71 / 41.47 / 48.20. | Không còn trong phạm vi task. |
| W3-TV2-02, 04 | [#33](https://github.com/Tuna-ble/ECI_NLP/pull/33) đã merge; benchmark đủ 5 fold, 57.702 cặp; validator sáu file đạt, 0 lỗi / 0 cảnh báo. F1 micro Intra/Inter/All 48.45 / 29.22 / 34.43; subset 29.84 / 15.40 / 19.49. Báo cáo có giả thuyết và giới hạn suy luận. | Không cần chạy lại GPU. |
| W3-TV2-03 | [#31](https://github.com/Tuna-ble/ECI_NLP/pull/31) đã merge; 4 test tool tài nguyên đạt. Góp ý null blocks, parse-error row, VRAM và LF đã sửa. | Bảng cũ cần sinh lại: xử lý trong 08. |
| W3-TV2-05 | Review approve của TV2 (`tuanngthuet`) hiện diện trên [#17](https://github.com/Tuna-ble/ECI_NLP/pull/17) và [#18](https://github.com/Tuna-ble/ECI_NLP/pull/18), cả hai đã merge. | Không còn. Review CPU/pipeline không thay kiểm chứng benchmark GPU. |
| W3-TV2-07 | [#37](https://github.com/Tuna-ble/ECI_NLP/pull/37) đang mở, TV1 đã approve head `de267b0`; exist/ fold 1 đủ 30 epoch, best epoch 23, F1 72.88 / 53.86 / 59.26. | Chờ merge; không tính là chưa chạy thực nghiệm. |
| W3-TV2-06 | [#39](https://github.com/Tuna-ble/ECI_NLP/pull/39) đang mở, TV1 đã approve head `0d990b4`; exist/ và Direction đều đủ 5 fold × 30 epoch, có bảng và phân tích chọn epoch. | Sau #37, đổi base #39 từ nhánh exist/ sang main, kiểm lại rồi merge. |
| W3-TV2-08 | Sinh lại `report/tables/resources.md` từ toàn bộ 23 run card đã merge, không tính TEMPLATE; đủ 5 fold benchmark của cả ba mô hình train. | Bản tạm chờ review/merge. Sinh lại sau khi #37/#39 và các run LLM merge; bản đủ hạn 02/12. |
| W3-TV2-09 | `analysis/annotations/ilif.csv`: 30 dòng, 15 FP / 15 FN, 15 intra / 15 inter; seed 42, subset fold 1; ba cột gán nhãn để trống. | Chờ review/merge. |

## Kiểm chứng reproduce trên PR chưa merge

Tại head #39, chạy lại scorer độc lập cho cả 10 run (5 exist/, 5 Direction),
so toàn bộ JSON với `existence_verified.json` đã commit: khớp. Kiểm SHA256
mọi file liệt kê trong `SHA256SUMS`: khớp. Sinh lại
`summarize_reproduce_folds`: không đổi báo cáo. Bộ test reproduce/exist/summary/
durable chạy 18 test, 3 skip do môi trường; không coi các test skip là đã kiểm
runtime GPU. Không tải lại checkpoint hoặc train mới trong đợt đối chiếu này.

Existence trung bình Intra/Inter/All: **71.82 / 59.39 / 62.94%**, là trung bình
F1 từng fold. Báo cáo #39 ghi rõ độ lệch chuẩn tổng thể `ddof=0`; review đề nghị
thống nhất với độ lệch chuẩn mẫu của bảng chính hoặc giữ chú thích rõ ràng.
Không thay số trung bình hay chuyển sang micro. Run binary có metric existence
trùng metric upstream ở cả ba phạm vi. Preflight đã lưu xác nhận fold 1 trùng
186 train / 47 test / 25 dev, 70.579 cặp không thêm/thiếu/khác nhãn nhị phân.

Góp ý không chặn còn trên #37/#39: UTF-8 khi đọc notebook trên Windows, skip
test `os.killpg` nếu hệ điều hành không hỗ trợ; phần đầu báo cáo #37 còn mốc cũ
nhưng bản tổng hợp #39 đã cập nhật. Các góp ý này không làm mất kết quả đã đo.

## Giới hạn bảng tài nguyên

`dreci_smoke.yaml` lịch sử vẫn thiếu trường schema: tool báo exit 1 và giữ
dòng lỗi trong bảng. Việc chuyển card sang TEMPLATE hoặc dời về evidence thuộc
TV3 (W3-TV3-00); không tự sửa card hoặc suy ra số đo còn thiếu.

Các run iLIF reproduce trên #37/#39 đã hoàn thành nhưng chưa merge, nên chưa
đưa vào bảng từ main. Dr.ECI subset đã được nộp ở #43 nhưng PR vẫn mở và mô tả
ghi không merge; không coi là chưa có thực nghiệm và không đưa card chưa merge
vào bảng. Vanilla/CoT subset chưa có card trên main. Bản đủ phải sinh lại từ
trạng thái đã merge ở thời điểm nghiệm thu.

## Đọc lướt mẫu lỗi

Đã đọc câu chứa trigger của cả 30 cặp, chưa gán taxonomy hoặc kết luận nhãn
gold sai. Các cặp nên kiểm ngữ cảnh đầy đủ ở sprint 4:

- `3_10ecbplus e29/e30` (FP): sentence/assault; cùng câu nói án tù vì bản án
  sexual assault, cần kiểm phạm vi trigger và liên kết annotation.
- `3_2ecbplus e9/e11` (FP): sentence/indecency; câu liệt kê cáo buộc dẫn tới án.
- `1_10ecbplus e20/e22` (FN): lied/driving; câu có phủ định "not driving".
- `4_5ecbplus e6/e7` (FN): starring/musicals; cần kiểm cách gán sự kiện và
  quan hệ với danh từ musicals.

Đây là nghi vấn để reviewer xem xét, không sửa gold hoặc điền cột annotation.

## Lệnh tái tạo

Từ repo root trên nhánh `tv2/w3-resources-md`:

```bash
python3 -m analysis.make_resource_table --out report/tables/resources.md
python3 -m analysis.make_resource_table --check
python3 -m analysis.sample_errors --pred predictions/ilif --subset llm_subset --out /tmp/ilif-sample.csv
cmp analysis/annotations/ilif.csv /tmp/ilif-sample.csv
python3 -m eval.validate_predictions predictions/ilif/*.jsonl --manifest data/manifest
python3 -m eval.eval --pred predictions/ilif --folds 1,2,3,4,5
python3 -m eval.eval --pred predictions/ilif --subset llm_subset
python3 -m unittest analysis.test_make_resource_table models.ilif.tests.test_manifest_adapters
```

Hai lệnh resource hiện exit 1 vì card lịch sử nêu trên. Lệnh `--out` sinh
phần bảng; giữ/cập nhật phần ghi chú trạng thái ở đầu và lệnh dưới bảng khi
chuẩn bị báo cáo. Chạy scorer và summary reproduce trên nhánh #39 bằng các
lệnh trong README evidence; main chưa có công cụ mới của #37/#39.

AI hỗ trợ đối chiếu PR, chạy kiểm chứng CPU, sinh bảng/CSV và tài liệu;
không có run GPU/API mới. Việc review/merge và card TV3 còn thiếu được ghi
rõ để không báo hoàn tất toàn bộ sprint khi chưa đủ điều kiện nghiệm thu.
