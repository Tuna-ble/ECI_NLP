# W3-TV2-06 — Direction 3 lớp mặc định, fold 4, đã kiểm chứng

Nguồn: [run Drive](https://drive.google.com/drive/folders/1qLOB-Cp8yznW_18-6J3PoBnNx85qvKM4),
[snapshot epoch 30](https://drive.google.com/file/d/1h4V3tjT_qX4KqeuKy9ZWZ0w3lAMBgfCU/view),
[receipt](https://drive.google.com/file/d/1uM0cO2Z9cpdIy_XZlX9H29xKIlVG7tF0/view).

Đã tải đủ 1892802560 byte, kiểm server MD5/size và SHA256 `351a3d5aa81dac0ac7db04e9cc2afdd9d168062ac595daeb59fc44a0fd91071f` khớp receipt.
Snapshot có `last.pt` và `best_epoch5.pt`; không deserialize checkpoint hoặc chạy lại GPU.
Source run commit `f4a25a29ee221d8e1926ff1c5a391ad1f49a6ae3`.

- Raw card `ilif_repro_fold4.yaml` giữ nguyên byte từ snapshot; card bàn giao ở `runs/ilif_repro_fold4.yaml` cập nhật link và ACK epoch 30.
- `audit.json`: kiểm 12 hash source, hai pickle ghim, native KFold seed 209, đủ candidate/gold/pred và tính lại metric cả 30 epoch. Checkpoint chọn theo dev F1, hòa chọn sau; test_best trùng byte epoch đã chọn.
- `existence_verified.json`: scorer độc lập trên best predictions. Direction giữ metric upstream nhạy chiều; existence gộp chỉ tham khảo khác thiết lập.
- `epoch_metrics.json`: gộp đủ 30 `epochN.metrics.json`, đầu vào phân tích chọn epoch; không dùng test để chọn kết quả chính.
- `verified_snapshot.json`: metadata Drive, checksum và SHA256 từng text artifact; `SHA256SUMS` kiểm các file evidence trong Git.
- Dự đoán các epoch khác và checkpoint binary giữ trong snapshot Drive. Đây là raw reproduce theo node index của pickle, không phải predictions manifest v1.5.

Mỗi fold chạy riêng nên RNG khác CV tuần tự upstream. Raw card chụp trước ACK có thể còn durable_epoch=29; receipt 30 xác nhận snapshot cuối. Không suy diễn session wall time/exit code chưa ghi. Thời gian infer/dev cộng dồn mọi epoch, RAM là dung lượng khả dụng. Drive chỉ được đọc, không sửa/di chuyển/xóa dữ liệu.

## Tái kiểm

Từ repo root, không cần GPU:

```bash
python3 -m models.ilif.scripts.score_reproduce runs/evidence/ilif_repro_fold4 --output /tmp/ilif_repro_fold4_score.json
python3 -m models.ilif.scripts.summarize_reproduce_folds
```

Để audit toàn bộ 30 epoch: tải snapshot/receipt ở link trên, kiểm size/MD5/SHA256,
giải nén các file phẳng không symlink (bỏ checkpoint `.pt`), rồi chạy:

```bash
python3 -m models.ilif.scripts.prepare_data --data-variant default --output-dir /path/to/default
python3 -m models.ilif.scripts.verify_reproduce_evidence /path/to/extracted \
  --receipt runs/evidence/ilif_repro_fold4/epoch0030.receipt.json \
  --archive /path/to/snapshot.tar --pickle-dir /path/to/default --output /tmp/ilif_repro_fold4_audit.json
```

Audit đầy đủ cần NumPy đã có trong môi trường reproduce. AI hỗ trợ thu thập/audit và sinh báo cáo; TV2 thực thi run Kaggle.
