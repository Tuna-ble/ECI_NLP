# W3-TV2-06 — Existence 2 lớp exist/, fold 5, đã kiểm chứng

Nguồn: [run Drive](https://drive.google.com/drive/folders/1dcKxARoWK8FpRIGqyf1XB00q1JRQq8vf),
[snapshot epoch 30](https://drive.google.com/file/d/1dwzbZzS9YksWmdCCoTPUnhJJukxIcT5M/view),
[receipt](https://drive.google.com/file/d/1dvzbOI1NlIU4eoEqR6LEZ01XyBRTs7Ew/view).

Đã tải đủ 1891584000 byte, kiểm server MD5/size và SHA256 `e6b103f29484aa6b0c691ac6b4f621fcbaafd82b31f6c6d897caeffbe1028b74` khớp receipt.
Snapshot có `last.pt` và `best_epoch8.pt`; không deserialize checkpoint hoặc chạy lại GPU.
Source run commit `f4a25a29ee221d8e1926ff1c5a391ad1f49a6ae3`.

- Raw card `ilif_repro_fold5.yaml` giữ nguyên byte từ snapshot; card bàn giao ở `runs/ilif_repro_exist_fold5.yaml` cập nhật link và ACK epoch 30.
- `audit.json`: kiểm 12 hash source, hai pickle ghim, native KFold seed 209, đủ candidate/gold/pred và tính lại metric cả 30 epoch. Checkpoint chọn theo dev F1, hòa chọn sau; test_best trùng byte epoch đã chọn.
- `existence_verified.json`: scorer độc lập trên best predictions. Existence bằng metric upstream cả intra/inter/all.
- `epoch_metrics.json`: gộp đủ 30 `epochN.metrics.json`, đầu vào phân tích chọn epoch; không dùng test để chọn kết quả chính.
- `verified_snapshot.json`: metadata Drive, checksum và SHA256 từng text artifact; `SHA256SUMS` kiểm các file evidence trong Git.
- Dự đoán các epoch khác và checkpoint binary giữ trong snapshot Drive. Đây là raw reproduce theo node index của pickle, không phải predictions manifest v1.5.

Mỗi fold chạy riêng nên RNG khác CV tuần tự upstream. Raw card chụp trước ACK có thể còn durable_epoch=29; receipt 30 xác nhận snapshot cuối. Không suy diễn session wall time/exit code chưa ghi. Thời gian infer/dev cộng dồn mọi epoch, RAM là dung lượng khả dụng. Drive chỉ được đọc, không sửa/di chuyển/xóa dữ liệu.

## Tái kiểm

Từ repo root, không cần GPU:

```bash
python3 -m models.ilif.scripts.score_reproduce runs/evidence/ilif_repro_exist_fold5 --output /tmp/ilif_repro_exist_fold5_score.json
python3 -m models.ilif.scripts.summarize_reproduce_folds
```

Để audit toàn bộ 30 epoch: tải snapshot/receipt ở link trên, kiểm size/MD5/SHA256,
giải nén các file phẳng không symlink (bỏ checkpoint `.pt`), rồi chạy:

```bash
python3 -m models.ilif.scripts.prepare_data --data-variant exist --output-dir /path/to/exist
python3 -m models.ilif.scripts.verify_reproduce_evidence /path/to/extracted \
  --receipt runs/evidence/ilif_repro_exist_fold5/epoch0030.receipt.json \
  --archive /path/to/snapshot.tar --pickle-dir /path/to/exist --output /tmp/ilif_repro_exist_fold5_audit.json
```

Audit đầy đủ cần NumPy đã có trong môi trường reproduce. AI hỗ trợ thu thập/audit và sinh báo cáo; TV2 thực thi run Kaggle.
