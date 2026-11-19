# W2-TV2-03 — gộp nhãn độc lập

Code có thể chuẩn bị/kiểm thử trong khi W2-TV2-01 train. Kết quả thật chỉ hoàn tất khi có test_best.jsonl và run card cuối. Không mở PR khi thực nghiệm chưa xong.

Nhãn gốc: 0=NONE, 1=PRECONDITION, 2=nhãn nhân quả khác. gold_bin=int(gold!=0), pred_bin=int(pred!=0), tính P/R/F1 lớp 1 riêng intra/inter/all. Mẫu số 0 trả 0. gold=1,pred=2 hoặc gold=2,pred=1 là TP existence; upstream transfor3to2 dùng gold để biến pred thành 0, nên coi đó là FN. File kết quả có cả hai cách tính, không thay tiêu chí dev chọn checkpoint.

Sau khi run đủ 30 epoch, tại root repo chạy bằng Python hệ thống, không cần torch/GPU:

```bash
python -m models.ilif.scripts.score_reproduce \
  /content/drive/MyDrive/ECI_NLP_shared/checkpoints/ilif/fold1/repro_w2_seed209 \
  --output /content/drive/MyDrive/ECI_NLP_shared/checkpoints/ilif/fold1/repro_w2_seed209/existence_verified.json
```

Script đối chiếu best_epoch với từng dòng, split test và metric đã ghi; từ chối trùng cặp hoặc run chưa completed. --allow-partial chỉ để xem tiến độ, kết quả có complete=false, không dùng làm số cuối trong báo cáo. Kiểm độ phủ từng cặp từ pickle gốc vẫn cần khi nghiệm thu artifact; script không tự suy đoán tập cặp chỉ từ danh sách tài liệu.

Nếu chỉ có file raw, dùng `python -m models.ilif.adapters.merge_labels test_best.jsonl --output metrics.json`; lệnh này không xác minh run đã hoàn thành hoặc nguồn checkpoint.

Số công bố để đối chiếu theo sprint/Bảng 1 paper: existence F1 Intra=71.2%, Inter=59.1%, All=62.5%, trung bình 5 fold. Nhóm bắt buộc fold 1, không gọi là kết quả 5 fold. Hiện chưa có F1 thật để điền chênh lệch.

Kiểm thử: mọi tổ hợp 3x3 gold/pred được so với transfor3to2/compute_f1 trích từ AST upstream; test toàn 0/từng tổ hợp và bộ hỗn hợp. Dữ liệu test giả chỉ dùng unit test, không phải evidence thực nghiệm.

Trong lúc training đang chạy, không git pull hoặc thay file source đã dùng. Những bổ sung score_reproduce.py/tests/docs này không đổi train runner hay merge_labels.py đã nằm trong source hash của checkpoint. Có thể chấm offline sau khi lấy artifact; giữ nguyên source chạy train để resume.
