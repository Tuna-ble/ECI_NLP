# Bàn giao TV2 — Sprint Tuần 1

Đã đọc `dac_ta_cong_viec.docx`, `phan_cong.docx`, `sprint_tuan_1 (1).docx`. Phạm vi triển khai là W1-TV2-01…04; các việc bảng tài nguyên, adapter v1.5, bảng chéo lỗi và demo nằm ở tuần sau. Không tự đổi giao ước/split/metric.

Theo yêu cầu người dùng, `ECI_NLP/` đã có repo Git cục bộ, nhánh `tv2/w1-ilif`, remote `origin=https://github.com/Tuna-ble/ECI_NLP.git`. Commit vendor riêng là `dcdefda0e755388ed25fd8465c759982d62a5278`; commit tiếp theo chứa phần tự viết. Tên tác giả cục bộ là TV2, email lấy từ cấu hình Git đã có trên máy. Clone `../iLIF/` ban đầu vẫn giữ nguyên.

**Chưa push**: DNS GitHub lỗi, chưa fetch main. Nhánh cục bộ có lịch sử độc lập, cần ghép hai commit lên main thật trước khi push. Không force-push hoặc thay lịch sử main. Xem commit bằng `git log --oneline --stat` từ root ECI_NLP.

| Task | Sản phẩm đã chuẩn bị | Phần chưa đạt tiêu chí xong |
| --- | --- | --- |
| W1-TV2-01 | 16 file upstream nguyên byte, SOURCE.md, CHANGES.md, manifest hash | Ghép commit vendor lên main thật, review/merge |
| W1-TV2-02 | requirements ghim, script cài env, SETUP.md, notebook 4 ô | Cài thực tế Python 3.7/PyG, CUDA=True và log trên GPU |
| W1-TV2-03 | run_fold.sh, wrapper chọn fold, ghi log/checkpoint/run card | Chạy đủ epoch 1 fold 1 trên GPU, nộp run card thực |
| W1-TV2-04 | NOTES.md trả lời 6 câu có file:dòng; kiểm tra metadata 4 pickle | Load tensor thật bằng --with-torch trong env iLIF; TV1 review/merge |

## Đồng bộ khi kết nối GitHub hoạt động

Fetch trước để kiểm tra main và xem nhánh `tv2/w1-ilif` đã có trên remote chưa. Nếu nhánh đã có, xem nội dung trước khi ghép; không ghi đè nhánh của người khác. Nếu chưa có nhánh remote, replay hai commit cục bộ lên main:

```bash
git fetch origin
git rebase --onto origin/main --root tv2/w1-ilif
```

Giải quyết xung đột nếu có, giữ contracts và các file chung của nhóm; cập nhật hash vendor trong SOURCE.md/CHANGES.md sau rebase. Đối chiếu mẫu run card TV4 và kiểm tra diff trước khi push nhánh, mở PR cho TV1. Không merge trực tiếp main; merge PR bằng **Create a merge commit**, không squash vendor.

Dùng PR_DESCRIPTION.md làm bản nháp nội dung PR. Nếu quá khoảng 400 dòng tự viết tính cả tài liệu, tách PR theo quy định sprint. Chạy GPU theo SETUP.md để hoàn thành các tiêu chí còn thiếu.

## Điểm cần TV4 quyết định trước Tuần 2

- Upstream KFold chia theo tài liệu; tài liệu dự án mô tả cross-validation trên topic. Reproduce giữ nguyên setting tác giả; benchmark v1.5 phải dùng splits manifest của TV4. Không tự sửa bên nào.
- Hàm `transfor3to2` không phải gộp độc lập CAUSE/EFFECT thành existence; sai chiều bị phạt. Bộ `exist/` còn đảo thứ tự một số cặp. Cần chốt giao thức existence trước khi so với 71.2/59.1/62.5.
- Pickle có 1751 causal intra và 3727 inter; khác số tham chiếu 1770/~3855 trong tài liệu. Chưa kết luận nguyên nhân, cần đối chiếu nhãn/coreference trên XML v0.9.
- Thiếu XML→NPY trong upstream; `features_pkl_process` bắt đầu từ `XXX.npy`. Tuần 3 cần adapter từ manifest tạo đủ feature và ánh xạ event, không thể chỉ đổi đường dẫn sang XML v1.5.

Các mục trên đã có bằng chứng tại NOTES.md, không phải kết luận thay đổi giao ước. Chưa gửi thông báo cho thành viên khác.
