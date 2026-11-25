# Sprint 3 — TV2 (nghiệm thu 25/11/2026)

| Task | Trạng thái | Bàn giao |
| --- | --- | --- |
| W3-TV2-01 | Done; [PR #30](https://github.com/Tuna-ble/ECI_NLP/pull/30) đã sửa góp ý | Adapter reproduce, scorer và contract đã kiểm; TV4 chạy lại scorer và xác nhận khớp merge_labels.py tại review #30. |
| W3-TV2-02 | Done; [PR #33](https://github.com/Tuna-ble/ECI_NLP/pull/33): 5/5 fold, 30 epoch, đã kiểm archive và dự đoán | `runs/ilif_fold1..5.yaml`, `predictions/ilif/fold1..5.jsonl`, `llm_subset.jsonl`; kết quả ở `report/tables/ilif_manifest.md`. |
| W3-TV2-03 | Done code; [PR #31](https://github.com/Tuna-ble/ECI_NLP/pull/31) đã sửa góp ý, chờ TV4 review lại | Tool stdlib nhận null blocks cho LLM, n/a/unknown đúng nghĩa; 4 tests pass. Bảng 5 run mới: `report/tables/ilif_resources.md`. |
| W3-TV2-04 | Done | `report/sections/reproduce_ilif.md` mục 7–8: giả thuyết có trạng thái; xác nhận chính xác 110 cặp test nằm trong 261 cặp lệch đã biết. |
| W3-TV2-05 | Done | [Review #17](https://github.com/Tuna-ble/ECI_NLP/pull/17), [review #18](https://github.com/Tuna-ble/ECI_NLP/pull/18); hai PR đã merge. |

## Kết quả đã kiểm

F1 micro intra/inter/all: **48.45/29.22/34.43%**. Cộng TP/FP/FN của năm fold trước khi tính, không lấy trung bình F1 từng fold. Score của mọi cặp là xác suất nhân quả, không null. Không thiếu cặp; năm file fold và subset qua validator với 0 lỗi/0 cảnh báo.

Manifest v1.0 từ ESC v1.5; 258 tài liệu / 66.649 cặp, dev topic 37/41. Seed 209, 30 epoch, nhãn NONE=0/causal=1 với head hai lớp; chọn best bằng dev existence F1, hòa chọn sau. Test chỉ suy luận sau khi train xong. Gate v0.9: 70.579 cặp, không thiếu/thừa, đúng 261 nhãn khác (67/194).

Best epoch theo fold: 14 / 15 / 18 / 10 / 15. Tất cả dùng Tesla T4. Fold 1 ở Colab, fold 2 chuyển Colab → Kaggle, fold 3–5 ở Kaggle. Giữ lịch sử trong sessions; không coi toàn bộ thời gian fold 2 là chạy trên Kaggle. Thời gian train/dev là tích lũy các phiên; infer là lần test cuối. Không suy diễn tổng wall time từ trường chưa ghi.

Root Drive TV2 giữ nguyên `1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M`; checkpoint trong `checkpoints/ilif/manifest/fold<k>/manifest_v10_seed209`. Link archive, checkpoint member và log truy cập được nằm trong run card chuẩn hóa. Card/receipt nguyên byte, raw predictions và hash các artifact nằm trong `runs/evidence/ilif_manifest/fold<k>/`. Không load/unpickle tensors, không di chuyển/xóa dữ liệu Drive khi thu thập.

## Tái tạo kiểm chứng

Chạy từ clone có đủ lịch sử Git để đọc các commit thực tế của run. Google client dùng môi trường host của notebook; credential JSON nằm ngoài repo và không đưa vào chat/log.

```bash
python3 -m models.ilif.scripts.collect_manifest_results \
  --oauth-file ~/.config/eci-nlp/kaggle-drive-oauth.json \
  --output-dir /tmp/ilif-w3-completed
python3 -m models.ilif.scripts.import_manifest_results --input-dir /tmp/ilif-w3-completed
python3 -m eval.validate_predictions predictions/ilif/*.jsonl --manifest data/manifest
python3 -m eval.eval --pred predictions/ilif --manifest data/manifest --folds 1,2,3,4,5
python3 -m eval.eval --pred predictions/ilif --manifest data/manifest --subset llm_subset
python3 -m models.ilif.scripts.summarize_manifest_results
```

Collector cần output trống và xác minh toàn bộ archive SHA256/MD5/size với receipt/server metadata. Importer đối chiếu từng raw probability/cặp/gold với manifest, source hashes tại commit run, event map và split, provenance với preprocessing đã kiểm, metrics dev/test, contract và subset. Chỉ sau khi đủ năm fold pass mới ghi deliverables; có test chống artifact đổi byte và archive hỏng.

## Review và giới hạn

- PR #30: dùng assertRaisesRegex cho lỗi thiếu nguyên tài liệu, math ở đầu module; không đổi công thức score. Reproduce original-gold vẫn 64.00/39.76/46.79; không thay bằng frozen-gold 48.20.
- PR #31: hardware/time/params/llm null chấp nhận và render n/a; phép đo thiếu trong block vẫn unknown. Card parse lỗi có dòng trong bảng, VRAM hai chữ số, xuất LF, giới hạn block scalar ghi rõ. Bảng chung sinh lại sau main `362ecc3`/#27; chỉ còn card lịch sử dreci_smoke thiếu schema, không tự điền số của TV3.
- Kiểm code: 45 tests iLIF (adapter/queue/auth/checkpoint/import), 41 tests eval, 4 tests resource; grammar các script tương thích Python 3.7. Không chạy train GPU mới khi thu thập/kiểm kết quả.
- Benchmark v1.5 khác dữ liệu/split/head với reproduce v0.9; không dùng chênh F1 để quy nguyên nhân khi chưa có ablation. 110 nhãn test reproduce là đúng phần của 261 nhãn đã biết, không phát hiện lệch ngoài tập đó.
- Không thay frozen manifest, upstream model hoặc shared eval. TV4 vẫn sở hữu báo cáo đối chiếu chung/so sánh mô hình; code và kết quả chờ reviewer duyệt, không tự merge.

Nhánh bàn giao: [tv2/w3-ilif-benchmark](https://github.com/Tuna-ble/ECI_NLP/tree/tv2/w3-ilif-benchmark), [tv2/w3-ilif-predictions](https://github.com/Tuna-ble/ECI_NLP/tree/tv2/w3-ilif-predictions), [tv2/w3-resource-table](https://github.com/Tuna-ble/ECI_NLP/tree/tv2/w3-resource-table). Có AI hỗ trợ code, kiểm CPU và tài liệu; TV2 chạy GPU và cung cấp quyền đọc Drive.
