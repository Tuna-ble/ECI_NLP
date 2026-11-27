# DiffusECI-base: dự đoán từng cặp trên dev (topic 37/41) của checkpoint best 5 fold (2026-11-27)

Bằng chứng cho phần "chọn ngưỡng trên dev" trong `report/sections/reproduce_diffusECI.md` mục 3.1. Không train lại:
chỉ chạy `models/diffusECI/scripts/predict_pairs.py --manifest data/manifest --fold <k> --split dev` trên checkpoint
best của mỗi fold.

| | |
|---|---|
| Notebook | `vinhtri/notebook08e0c35a79` (Kaggle, 2 × Tesla T4), repo bundle `a8cc94e`, 1.673 giây |
| Checkpoint | fold 1, 2, 5: output `vinhtri/notebookebe2970d43`; fold 3 (epoch 6), fold 4 (epoch 10): dataset private `vinhtri/eci-dev-ckpt`, tải nguyên byte từ output `nguynthintun/diffuseci-base-fold-3-v-4` (674.219.273 byte mỗi file, khớp run card) |
| Dev | 25 tài liệu topic 37/41, 8.947 mẫu của mã gốc, `dev_md5` `ca8efc91c2` (giống mọi fold) |
| Epoch | 17 / 10 / 6 / 10 / 26 cho fold 1–5, khớp `runs/diffusECI_fold<k>.yaml` |

`fold<k>.pairs_dev.summary.json` là bản nguyên của `pairs_dev.jsonl.summary.json` (checkpoint, thời gian, P/R/F1 theo
mẫu của mã gốc). `fold<k>.pairs_dev.jsonl` (khoảng 2,2 MB mỗi fold) là bản nguyên của
`dev_preds/diffusECI_fold<k>/pairs_dev.jsonl` trong output notebook, đối chiếu được bằng SHA256 bên dưới.
DDIM lấy mẫu từ nhiễu ngẫu nhiên, nên `score` của lần chạy này khác chút ít so với lúc chọn checkpoint khi train
(ví dụ F1 dev fold 1: 0,3804 ở đây, 0,3838 trong `train.log`).

SHA256 của `dev_preds/diffusECI_fold<k>/pairs_dev.jsonl` trong output notebook:

```
d7666f6954e3f64ced9975ce0907bcddf8f60c98f520a0621bae915cf5c5a00f *diffusECI_fold1/pairs_dev.jsonl
097111871ee03d1b3687ea3c5be11bb5f07b7192d8865f6011ea1c5bf5b5552c *diffusECI_fold2/pairs_dev.jsonl
ca5cab76bd0f35c8536b2dceddc90cdd9a883165cb181481425a3b44f809f127 *diffusECI_fold3/pairs_dev.jsonl
0eb2881de775742fb3def02d2ca2e36ea78eafb474c02f5d711bf369dd80ffa1 *diffusECI_fold4/pairs_dev.jsonl
ea33d4fb4b3a0520b81226235e82dce6eeab85e397f374f0bc9f8e9d98147fe6 *diffusECI_fold5/pairs_dev.jsonl
```

Cách chọn ngưỡng: gộp hai chiều của cùng một cặp bằng `max(score)` như `adapters/to_predictions.py`, quét ngưỡng
0,01–0,99 bước 0,01, lấy ngưỡng cho F1 dev Intra+Inter cao nhất (hoà thì chọn ngưỡng gần 0,5), rồi đặt
`pred = score ≥ ngưỡng` trên `predictions/diffusECI/fold<k>.jsonl` và tính micro P/R/F1 qua 5 fold. Toàn bộ các bước
này nằm trong `models/diffusECI/scripts/score_threshold.py`; chạy từ thư mục gốc repo:

```
python -m models.diffusECI.scripts.score_threshold --dev-dir runs/evidence/diffusECI_dev_preds
```
