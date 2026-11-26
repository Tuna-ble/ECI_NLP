# iLIF manifest v1.5 — evidence đã kiểm 25/11/2026

Đủ năm fold, 30 epoch, seed 209. Từng archive đã được tải toàn bộ và kiểm SHA256/MD5/size với receipt và metadata Drive trước khi trích text. Không load/unpickle tensors hoặc sửa/xóa dữ liệu Drive.

| Fold | Receipt | Archive SHA256 | Bytes |
| --- | --- | --- | --- |
| 1 | [1NIwadxWsoIlN-p0N3pj3Z_mCPH7iKLnf](https://drive.google.com/file/d/1NIwadxWsoIlN-p0N3pj3Z_mCPH7iKLnf/view) | `ccdfcc5b76043d160d2cbe5efc7ccda1bf524ac669e3dc3abb110a81e67336eb` | 1851770880 |
| 2 | [1yx-X30d00bFMsLgSyfZAuyQvu3y58lRC](https://drive.google.com/file/d/1yx-X30d00bFMsLgSyfZAuyQvu3y58lRC/view) | `57f2b41bfa2681059eb5ec59be40697ab7bffd5c2f9293187ea5917a66bb4d27` | 1848893440 |
| 3 | [1asDtkM1dDWxtoLubndcVU8yYoVRD_UTT](https://drive.google.com/file/d/1asDtkM1dDWxtoLubndcVU8yYoVRD_UTT/view) | `0ae3834819fee654d96c75ba76ee7c5335e3396ea5e7cc98aac5906ebb7475c8` | 1847541760 |
| 4 | [1P481NvZ-uAjOsMVDUtZD0zAF4lzeWzBy](https://drive.google.com/file/d/1P481NvZ-uAjOsMVDUtZD0zAF4lzeWzBy/view) | `f05ef79ddf56286f66d15605f07e7e32ab2aa01798d35c2b7986b780fc289efb` | 1847019520 |
| 5 | [18qmrxUGDQo2svCfAU4mfQYP6hsJJSd33](https://drive.google.com/file/d/18qmrxUGDQo2svCfAU4mfQYP6hsJJSd33/view) | `e56616c6ee347512d7793253252b836c196d80fe9a7170d0ca8dc6eb804ffbc6` | 1853132800 |

Mỗi fold giữ `receipt.json`, card `ilif_fold<k>.yaml` nguyên byte, raw `test_best.jsonl`/`dev_best.jsonl`, `metrics_best.json`, `evaluation.json`, split và run log. `verified_snapshot.json` ghi receipt ID, folder ID, full archive fingerprints và SHA256/size của từng text artifact. Fold 1 có llm_subset.jsonl; cùng byte với phần được trích từ contract fold 1.

Card được đưa vào archive **trước ACK**, nên completed_epoch=30/status=completed nhưng durable_epoch trong card nguyên bản có thể vẫn là 29. Receipt epoch 30 xác nhận archive cuối đã được commit. Card chuẩn hóa ở `runs/ilif_fold<k>.yaml` lấy durable_epoch=30/receipt ID từ xác minh đó, giữ runtime_paths cũ và đổi checkpoint/log thành link/path truy cập được. Không sửa card trong evidence.

Binary last.pt và best_epoch*.pt không đưa vào Git; xem archive Drive qua link checkpoint của run card. Việc xác minh archive bằng hash không phải một lần thử load tensors trên GPU.

Importer kiểm source hashes tại commit thực tế và adapter hash của session cuối (nếu có), provenance khớp preprocessing đã kiểm, event map/split/gold/cặp, raw class probabilities và best epoch, metrics dev/test, contract đã lưu và subset. Năm fold và subset qua shared validator 0 lỗi/0 cảnh báo. Metrics micro tại `report/tables/ilif_manifest.json`; báo cáo đọc được tại `report/tables/ilif_manifest.md`.

Tái lấy và kiểm evidence từ clone có đủ lịch sử Git:

```bash
python3 -m models.ilif.scripts.collect_manifest_results --oauth-file ~/.config/eci-nlp/kaggle-drive-oauth.json --output-dir /tmp/ilif-w3-completed
python3 -m models.ilif.scripts.import_manifest_results --input-dir /tmp/ilif-w3-completed
python3 -m models.ilif.scripts.summarize_manifest_results
```

Google client dùng các thư viện host đã có trong notebook. Giữ credential file ngoài Git, không ghi token ra log/chat. Collector chỉ nhận thư mục đích trống; importer chỉ ghi deliverables sau khi đủ năm fold pass và không ghi đè evidence lịch sử có byte khác.
