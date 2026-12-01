# W3-TV2-03 — Bảng tài nguyên từ run card

Từ thư mục gốc repo:

```bash
python -m analysis.make_resource_table --check
python -m analysis.make_resource_table --out report/tables/resources.md
python -m unittest analysis.test_make_resource_table -v
```

Script chỉ dùng thư viện chuẩn, cú pháp tương thích Python 3.7. Đọc JSON và các
cấu trúc YAML đang dùng trong `runs/*.yaml`: mapping theo thụt dòng, flow
mapping/list, list flow trong block, chuỗi quote và block `|`/`>-`. Không chạy
tag/anchor/alias; cú pháp ngoài phạm vi bị từ chối. Không thêm thư viện vào
requirements. Kiểm thử đã chạy bằng Python 3.10; đã kiểm grammar Python 3.7.

`TEMPLATE.yaml` là schema tham chiếu, không phải một run. Thiếu trường bắt buộc
hoặc thiếu subfield hardware/time/params/llm được ghi lỗi theo tên card. Các block hardware/time/params/llm bằng null được chấp nhận và hiển thị n/a;
trường thiếu hoặc phép đo null bên trong một block hiển thị unknown. TODO giữ
nguyên, không biến thành 0. Schema OK không đồng nghĩa run
đã hoàn thành. Giờ train/infer được đổi từ phút trong card; không gộp các run
khác setting/dữ liệu và không coi inference tích luỹ mọi epoch là latency một
lượt. Ghi chú cuối bảng nhắc giới hạn này.

`--check` chỉ kiểm, không sinh bảng; exit 0 khi hợp lệ, 1 khi có lỗi. Chế độ
`--out` vẫn sinh bảng kèm cột lỗi cho tất cả card, kể cả card không parse được và trả exit 1 nếu có
card thiếu/sai schema. Không bỏ im lặng các card thiếu dữ liệu. Bảng đã được sinh lại sau khi đồng bộ main `362ecc3` (gồm #27).
`dreci_repro_zhang_sample.yaml` có hardware/params null được chấp nhận;
`dreci_smoke.yaml` còn thiếu trường so với TEMPLATE; diagnostics ở stderr là kết quả kiểm tra thực, không phải
script crash. Không tự sửa hoặc bịa dữ liệu vào run card của TV3.

Test có hai card giả YAML/JSON, kiểm đổi phút→giờ và trường LLM, trường bắt
buộc thiếu, và duplicate key. Bảng `report/tables/resources.md` được sinh bằng
script từ run card trên nhánh này; chạy lại sau khi merge card mới.

Code và phép kiểm có AI hỗ trợ. Đây là công cụ tổng hợp dữ liệu đã có, không
chạy thực nghiệm hoặc gọi API/GPU.

Giới hạn block scalar: reader hiện dùng strip() cho từng dòng nội dung nên
không giữ thụt dòng nội bộ của `|`/`>`. Chỉ dùng cho ghi chú văn xuôi; dùng JSON
nếu cần bảo toàn code/thụt dòng. File bảng xuất UTF-8 với LF trên mọi nền tảng.
