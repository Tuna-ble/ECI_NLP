# TV2 — bàn giao G2, cập nhật 03/12/2026

## Phạm vi đã merge

- W3-TV2-01/02/04: predictions và benchmark iLIF đủ 5 fold cùng
  `llm_subset` đã merge qua #30/#33; review #17/#18 đã xong.
- W3-TV2-07: reproduce Existence fold 1 đã merge ở #37.
- W3-TV2-06: Existence và Direction đủ 5 fold × 30 epoch đã merge ở #39.
  Kết quả, chọn epoch theo dev và giới hạn đối chiếu nằm trong
  [reproduce_ilif.md](../../report/sections/reproduce_ilif.md).
- W3-TV2-09: mẫu 30 lỗi iLIF (15 FP/15 FN, 15 intra/15 inter; seed 42)
  đã merge ở #44. Gán taxonomy thuộc W5-TV2-01 trên nhánh riêng
  `tv2/w4-error-labeling`, không sửa CSV ở nhánh bảng tài nguyên.
- Card Dr.ECI đã merge ở #32; benchmark Dr.ECI/Vanilla/CoT đã merge ở #43.
  Bảng chính đủ sáu hệ thống thuộc TV4 (#45), không sửa trong task này.

## W3-TV2-08 đợt 2 — bảng tài nguyên bản đủ phạm vi G2

[resources.md](../../report/tables/resources.md) được sinh lại từ toàn bộ
36 card ở `origin/main@25c1d5b`, không tính `TEMPLATE.yaml`:
8 DiffusECI, 6 RoBERTa-base, 16 iLIF, 4 Dr.ECI, 1 Vanilla và 1 CoT.
Ba mô hình train đều đủ benchmark fold 1–5; có cả reproduce và các run
smoke/timing lịch sử. iLIF reproduce có cả Existence và Direction đủ 5 fold.

`make_resource_table --check` đã exit 0; `dreci_smoke.yaml` đã được TV3
chuẩn hóa trong #32. Không còn dùng lý do card smoke lỗi để treo nghiệm thu.
Các số chưa đo vẫn giữ `unknown`, gồm thời gian benchmark LLM. Schema OK
không chứng minh đầy đủ phép đo; thời gian test tích lũy reproduce và suy luận
một lượt benchmark phải đọc theo notes từng card, không so trực tiếp.

## Kiểm tra và tái tạo

Từ repo root trên nhánh `tv2/w3-resources-md`:

```bash
python3 -m analysis.make_resource_table --check
python3 -m analysis.make_resource_table --out /tmp/resources-g2.md
python3 -m unittest analysis.test_make_resource_table
```

Phần bảng và chú thích tự động trong `report/tables/resources.md` phải khớp
`/tmp/resources-g2.md`; giữ ghi chú phạm vi/ngày/source commit ở đầu và lệnh
sinh bảng ở cuối. Không tự sửa card của thành viên khác hoặc gán số đo còn thiếu.

AI hỗ trợ sinh bảng, rà soát phạm vi và cập nhật tài liệu. Đợt này chỉ đánh giá
lại dữ liệu đã có; không có run GPU/API mới. Review/merge bản đợt 2 do TV4 chốt.
