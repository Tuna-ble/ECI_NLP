# iLIF — ESC v1.5, 5 fold (verified 25/11/2026)

Manifest v1.0; split theo topic, dev 37/41; seed 209, 30 epoch; best theo dev existence F1 (hòa chọn sau).
Đánh giá bằng `eval.eval`, cộng TP/FP/FN rồi tính micro; không lấy trung bình F1 từng fold.

| Fold | Best epoch | Test pairs | F1 intra % | F1 inter % | F1 all % | Train min | Dev min | Test infer min | Peak VRAM GiB | Platform cuối |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 14 | 12685 | 29.84 | 15.40 | 19.49 | 91.48 | 13.63 | 0.60 | 7.96 | Colab |
| 2 | 15 | 10559 | 36.92 | 26.89 | 29.66 | 84.47 | 12.89 | 0.49 | 7.98 | Kaggle |
| 3 | 18 | 6848 | 53.37 | 42.36 | 45.67 | 82.54 | 11.81 | 0.37 | 7.94 | Kaggle |
| 4 | 10 | 5483 | 64.62 | 49.49 | 53.98 | 86.23 | 10.61 | 0.24 | 7.97 | Kaggle |
| 5 | 15 | 22127 | 53.41 | 19.18 | 26.92 | 67.11 | 11.80 | 1.16 | 7.97 | Kaggle |

| Micro 5 fold | P % | R % | F1 % | TP | FP | FN | Pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| intra | 53.62 | 44.20 | 48.45 | 815 | 705 | 1029 | 8482 |
| inter | 24.87 | 35.40 | 29.22 | 1321 | 3990 | 2411 | 49220 |
| all | 31.27 | 38.31 | 34.43 | 2136 | 4695 | 3440 | 57702 |

## Kiểm chứng và tài nguyên

- Đã tải đủ năm archive epoch 30; SHA256/MD5/size khớp receipt và metadata server. Không load/unpickle checkpoint tensors.
- Dự đoán raw được đổi lại bằng adapter rồi so từng dòng với contract đã lưu; gold/cặp/split/event map đúng manifest. Score là `1-P(NONE)`, không null.
- Cả năm file fold và `llm_subset.jsonl` qua validator: 0 lỗi, 0 cảnh báo; không thiếu cặp. Subset trích đúng từ fold 1.
- Metrics dev/test được tính lại từ raw; TP/FP/FN khớp scorer chung và evaluation trong archive. Source hashes được kiểm tại commit thực tế của từng run.
- Card chuẩn hóa chỉ thay đường dẫn checkpoint/log thành nơi truy cập được và ghi ACK epoch 30; card nguyên byte trước ACK vẫn được giữ trong evidence.
- Tất cả run dùng Tesla T4. Fold 1 chạy Colab; fold 2 bắt đầu trên Colab và tiếp tục Kaggle; fold 3–5 chạy Kaggle. Card/session lưu lịch sử và môi trường thực tế.
- `train_min` và `dev_min` là thời gian tích lũy qua các phiên; `infer_min` chỉ lần suy luận test cuối. Không suy diễn tổng wall time hoặc gán toàn bộ fold 2 cho Kaggle.
- Cấu hình phần cứng/params trong `runs/ilif_fold*.yaml`; bảng riêng ở `ilif_resources.md`. Không trộn số benchmark v1.5 với reproduce v0.9.

## Tái kiểm

```bash
python3 -m models.ilif.scripts.import_manifest_results --input-dir /tmp/ilif-w3-completed
python3 -m eval.validate_predictions predictions/ilif/*.jsonl --manifest data/manifest
python3 -m eval.eval --pred predictions/ilif --manifest data/manifest --folds 1,2,3,4,5 --out /tmp/ilif_eval.json
python3 -m eval.eval --pred predictions/ilif --manifest data/manifest --subset llm_subset --out /tmp/ilif_subset_eval.json
python3 -m models.ilif.scripts.summarize_manifest_results
```

Để lấy lại evidence từ Drive, dùng `collect_manifest_results --oauth-file <file-riêng-ngoài-repo> --output-dir /tmp/ilif-w3-completed` trong môi trường có Google client đã dùng bởi notebook. Thư mục output phải trống; importer cần bản clone có đủ các commit thực tế của run để kiểm source hashes. Không đưa credential JSON vào repo/log/chat.

Evidence: `runs/evidence/ilif_manifest/fold1..5/` giữ raw predictions, run log, card, receipt và bảng hash từng artifact. Binary last/best giữ trên Drive theo link trong card; việc thu thập chỉ đọc, không di chuyển/xóa dữ liệu Drive.

Có AI hỗ trợ code, kiểm chứng CPU và báo cáo; TV2 thực thi 5 fold GPU trên Colab/Kaggle. Không chạy train mới khi thu thập kết quả.
