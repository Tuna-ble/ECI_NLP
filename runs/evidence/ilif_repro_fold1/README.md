# iLIF fold 1 — evidence kiểm ngày 19/11/2026

Nguồn: [run trên Drive](https://drive.google.com/drive/folders/1tI9yBvOBjVsKNgOLnpxwuBupKDLAA0YW), [snapshot epoch 30](https://drive.google.com/file/d/1YYTHdxi1_hFd-3xL2uMecNWpwl1A47fH/view), [receipt](https://drive.google.com/file/d/12ntO3mGLn86FeyEcjZU4oe5YL6cZ0G2-/view).

Đã kiểm snapshot 1.884.774.400 byte, SHA256 `f57d0e84f23215f6cd64678af705b83d8ae612ce1fece2ebe54d8011b0639e79`, MD5 `67ca7ce7e9c4eee6ceed3fde7ac0db86` trước giải nén các thành viên file phẳng. Binary `last.pt` và `best_epoch22.pt` giữ trong snapshot Drive; không commit binary.

- `ilif_repro_fold1.yaml`, `metrics_best.json`, `split_documents.json`, `test_best.jsonl`, `run.log`: nguyên byte từ snapshot (tên `.yaml` của card chứa JSON hợp lệ).
- `epoch0030.receipt.json`: nội dung receipt tải từ Drive, được định dạng JSON lại khi lưu; không coi hash bản định dạng lại là hash raw HTTP.
- `epoch_metrics.json`: ghép nội dung 30 file `epochN.metrics.json`, thêm trường `epoch`.
- `snapshot_members.json`: kích thước/SHA256 từng file gốc trong archive, bao gồm binary và dự đoán mỗi epoch.
- `existence_verified.json`: scorer CPU tính lại từ `test_best.jsonl`.
- `audit.json`: kiểm archive, source, pickle, split, candidate/gold cả 30 epoch và best epoch; confusion matrix 3×3 theo raw class, hàng gold/cột pred.
- `SHA256SUMS`: checksum của các file evidence trong Git, không bao gồm chính nó và README.

Tái chấm từ checkout, không cần torch/GPU:

```bash
python -m models.ilif.scripts.score_reproduce runs/evidence/ilif_repro_fold1 \
  --output /tmp/ilif_existence_verified.json
```

Tái kiểm đầy đủ (cần NumPy, hai pickle ghim và archive đã giải nén):

```bash
python -m models.ilif.scripts.prepare_data --output-dir /path/to/pickles
python -m models.ilif.scripts.verify_reproduce_evidence /path/to/extracted \
  --receipt runs/evidence/ilif_repro_fold1/epoch0030.receipt.json \
  --archive /path/to/epoch0030.tar --pickle-dir /path/to/pickles \
  --output /tmp/ilif_audit.json
```

Đã xác nhận 30 epoch, 186 train / 25 dev / 47 test tài liệu, 10.319 cặp test mỗi epoch, best epoch 22 theo dev (ties latest). F1 existence intra/inter/all = 64.00/39.76/46.79%; upstream nhạy chiều = 61.67/38.09/44.90%. Không chọn checkpoint bằng test.

Snapshot được tạo trước ACK/finally nên không có dòng DURABLE epoch 30 và ended_at của session cuối trong log/card gốc. Receipt 30 cùng archive hợp lệ xác nhận dữ liệu cuối đã được publish; không tự bổ sung exit code hay wall time còn thiếu. Chưa chạy lại inference GPU từ best weights hoặc đối chứng GPU liên tục; đây là audit dữ liệu/dự đoán thực của run đã hoàn tất, không phải lần train mới. Raw predictions dùng doc_id/node index của pickle, không phải giao ước manifest Tuần 3.
