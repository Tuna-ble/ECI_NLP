# W3-TV2-07 — author exist/ fold 1, đã kiểm chứng

Nguồn: [run Drive](https://drive.google.com/drive/folders/1hFPu8BjfYZRMbPmTC2ssRL2MjsNdqn0A),
[snapshot epoch 30](https://drive.google.com/file/d/14pUdYkIZRbXEC-DfPFLg0F9mpAm7X66L/view),
[receipt](https://drive.google.com/file/d/1YJO_9BzcT14sbIJmkWMs3OMlf8d9kaaV/view).

Đã tải đủ 1884723200 byte; kiểm size, server MD5 và SHA256
`0467f4e00783bd78fb27a1043495d9c3035a5f56e62dbd40307234f5f601ce3c` trước khi giải nén các thành viên file phẳng.
Không thay đổi/xóa dữ liệu Drive. `last.pt` và `best_epoch23.pt` giữ trên Drive,
không commit binary. Source run: `5b26b1fa4fd414132040a6f1644261d202c25fce`; upstream giữ nguyên commit tác giả.

- `ilif_repro_fold1.yaml`: raw card nguyên byte từ snapshot. Tên nội bộ được giữ để tái chấm bằng scorer cũ.
- `epoch0030.receipt.json`, `metrics_best.json`, `split_documents.json`, `preflight.json`,
  `test_best.jsonl`, `run.log`, `epochN.metrics.json`: bằng chứng gốc.
- `verified_snapshot.json`: metadata/checksum snapshot, receipt và SHA256 các artifact text;
  xác nhận archive có last/best checkpoint. Không deserialize checkpoint trong audit.
- `audit.json`: kiểm hash source/pickle, native KFold, candidate/gold/pred của toàn bộ epoch,
  tính lại metric từng epoch và kiểm checkpoint chọn theo dev (hòa chọn sau).
- `existence_verified.json`: scorer độc lập trên best predictions; existence bằng metric upstream
  trên cả intra/inter/all, mọi gold/pred đều là 0/1.
- `comparison.md`: bảng cùng fold sinh bằng script, cũng được chèn vào mục 5 nguồn 2 của báo cáo.
- `SHA256SUMS`: checksum các file evidence trong Git, trừ README và chính checksum manifest.

Run card bàn giao: `runs/ilif_repro_exist_fold1.yaml`. Card bàn giao cập nhật link artifact,
results và durable epoch theo receipt. Raw pre-ACK card có thể còn durable_epoch=29;
receipt 30 là bằng chứng epoch cuối đã được xác nhận. Session cuối chưa có ended_at/wall_seconds
trong snapshot; không tự suy diễn tổng wall time hoặc exit code. Không chạy lại inference GPU.

Tài nguyên từ raw card: 115391234 tham số trainable, GPU Tesla T4, peak VRAM 7.89 GiB;
train 74.79 phút, dev 10.64 phút, test 12.61 phút.
Thời gian dev/test là tổng các lượt qua epoch, không phải một lượt checkpoint best;
RAM 31.35 GiB là RAM khả dụng của máy, không phải peak. Kaggle chỉ cho model thấy GPU 0.

## Tái chấm và sinh bảng từ Git (không cần GPU/torch)

```bash
python3 -m models.ilif.scripts.score_reproduce runs/evidence/ilif_repro_exist_fold1 \
  --output /tmp/ilif_exist_score.json
python3 -m models.ilif.scripts.summarize_reproduce_exist
```

## Tái kiểm đầy đủ từ archive (cần NumPy)

Tải snapshot qua Drive API và kiểm hash ở trên. Chỉ giải nén file phẳng, không symlink;
giữ raw card và toàn bộ `test_epochN.jsonl`, `epochN.metrics.json`.

```bash
python3 -m models.ilif.scripts.prepare_data --data-variant exist --output-dir /path/to/exist
python3 -m models.ilif.scripts.verify_reproduce_evidence /path/to/extracted \
  --receipt runs/evidence/ilif_repro_exist_fold1/epoch0030.receipt.json \
  --archive /path/to/snapshot.tar --pickle-dir /path/to/exist --output /tmp/ilif_exist_audit.json
python3 -m models.ilif.scripts.audit_reproduce_exist \
  --default-dir /path/to/default --exist-dir /path/to/exist --output /tmp/ilif_exist_preflight.json
```

Dự đoán các epoch không chọn giữ trong archive Drive; Git chỉ giữ best predictions và đủ metric
mỗi epoch để tránh nhân bản dữ liệu. SHA256 artifact đã trích nằm trong verified_snapshot.json.
Split so với default phải trùng trực tiếp, không ánh xạ lại KFold. Đây là kết quả một fold;
không coi là trung bình 5 fold hay cô lập riêng hiệu ứng số lớp.

AI hỗ trợ script, audit và báo cáo; TV2 thực thi run Kaggle. Task 07 đã đủ kết quả kiểm chứng;
theo sprint phải merge trước PR W3-TV2-06. Người dùng cho phép mở PR 06 phụ thuộc #37 trước khi #37 merge; thứ tự merge vẫn giữ 07 → 06.
