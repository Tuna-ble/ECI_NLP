W1-TV2-01, W1-TV2-02, W1-TV2-03, W1-TV2-04: chuẩn bị iLIF Tuần 1

## Mục tiêu

Đưa mã gốc iLIF vào cấu trúc nhóm và chuẩn bị môi trường/chạy thử 1 epoch fold 1 bằng dữ liệu tác giả ESC v0.9; ghi rõ cấu trúc feature để chuẩn bị kiểm tra dữ liệu Tuần 2.

## Thay đổi

- Vendor snapshot d89b0267051183da52d59ac5bb8d2b3fa775c8eb nguyên byte, loại hai train pickle >5 MB; SOURCE.md và SHA256 ghi nguồn/tải lại.
- Script môi trường Python 3.7 + torch 1.13.1 CUDA 11.7 + PyG 2.1, notebook bốn ô và SETUP.md.
- Wrapper ngoài upstream chọn một fold, giữ model/loss/metric gốc; lưu checkpoint, log, thời gian train/test, peak VRAM và run card.
- NOTES.md và thống kê metadata của cả bốn pickle; chỉ ra khác biệt split/metric cần TV4 chốt trước benchmark.

## Kiểm tra

Xem VALIDATION.md: kiểm tra byte upstream, cú pháp Python 3.7/shell, cấu trúc notebook, copy/hash dữ liệu, đủ cặp trên từng tài liệu, chặn dữ liệu sai và ghi nhận preflight thất bại.

- [ ] Cài env trên GPU, import PyG và CUDA=True.
- [ ] Load tensor thật bằng --with-torch.
- [ ] Hoàn thành epoch 1 fold 1, đính kèm log Drive và run card thực.
- [ ] Đối chiếu contracts/main hiện có của nhóm.
- [ ] TV1 review; TV4 xác nhận hướng xử lý split/metric cho Tuần 2.

## Nguồn và AI

Upstream không sửa. Script/tài liệu ngoài upstream có hỗ trợ AI, TV2 chịu trách nhiệm kiểm tra và giải thích. Commit vendor phải tách riêng; không squash. Chưa có kết quả reproduce hay số tài nguyên thành công; không dùng số metadata như F1/thành tích thí nghiệm.

## Phụ thuộc/rủi ro

Chưa truy cập được repo nhóm từ máy chuẩn bị. PR đang ở mức bản nháp nội dung, chưa được mở. Stack CUDA cũ cần kiểm chứng trên T4; environment freeze sẽ lưu sau cài thật. Upstream metric nhạy với chiều và KFold theo tài liệu; không tự đổi giao ước để xử lý khác biệt.
