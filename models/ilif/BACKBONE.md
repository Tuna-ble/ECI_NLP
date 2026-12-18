# iLIF với RoBERTa-base trên ESC v1.5

Thí nghiệm đo mức thay đổi F1 khi thay encoder và tokenizer của iLIF từ
`bert-base-uncased` sang `roberta-base`. So sánh `ilif_roberta` với `ilif` để đo ảnh hưởng
của backbone, rồi đối chiếu với DiffusECI-base trên cùng encoder.

Giữ manifest v1.0, năm fold theo topic, dev 37 và 41, seed 209, batch 1 và 30 epoch như
`runs/ilif_fold<k>.yaml`. Encoder dùng `t_lr=2e-5` của iLIF, các lớp còn lại dùng `lr=1e-4`.
DiffusECI dùng `3e-6` cho encoder. Chọn epoch có F1 existence trên dev cao nhất, hòa thì
lấy epoch sau cùng. Chỉ suy luận test một lần.

## Chạy trên Kaggle

Mở [kaggle_backbone.ipynb](kaggle_backbone.ipynb), bật GPU và Internet, cấp Secret
`GITHUB_TOKEN`. Chạy hai phiên với `FOLDS = [1, 2, 3]` rồi `[4, 5]`. Các lệnh tương đương
cho fold 1 từ thư mục gốc trong môi trường GPU Python 3.7 của iLIF là

```bash
features=/tmp/ilif_features_roberta-base
out=/kaggle/working/ilif_backbone_runs/fold1
python -m models.ilif.adapters.from_manifest --manifest data/manifest \
  --output-dir "$features" --tokenizer roberta-base
args=(--manifest data/manifest --features-dir "$features" --output-dir "$out"
      --fold 1 --backbone roberta-base --model-id ilif_roberta --account TV4)
python -m models.ilif.scripts.run_backbone "${args[@]}" --preflight
python -m models.ilif.scripts.run_backbone "${args[@]}"
```

Dùng chung đặc trưng cho các fold. Nếu bị ngắt giữa phiên, thêm `--resume` vào lệnh
huấn luyện để đọc `last.pt` trong cùng thư mục. Checkpoint chỉ lưu cục bộ.

## Nhập kết quả

Tải và giải nén từng `ilif_roberta_fold<k>.zip` vào thư mục riêng. ZIP chứa `run.log`,
`split_documents.json`, `dev_best.jsonl`, `test_best.jsonl`, `metrics_best.json`,
`evaluation.json`, run card và dự đoán, không chứa `.pt`.

Kiểm tra card có `status=completed`, `completed_epoch=30` và đúng fold. Chép
`predictions/ilif_roberta/fold<k>.jsonl` vào cùng đường dẫn trong repo, thêm
`predictions/ilif_roberta/llm_subset.jsonl` từ fold 1. Chép card ở gốc mỗi ZIP vào
`runs/ilif_roberta_fold<k>.yaml`. Sau khi nhập đủ năm fold, chạy

```bash
python -m eval.validate_predictions predictions/ilif_roberta/*.jsonl --manifest data/manifest
python -m eval.eval --pred predictions/ilif_roberta --manifest data/manifest
python -m analysis.make_resource_table --check
```
