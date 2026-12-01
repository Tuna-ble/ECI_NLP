# RoBERTa-base (DiffusECI bỏ diffusion), manifest v1.0 fold 3 (2026-11-26)

Bằng chứng cho `runs/roberta_base_fold3.yaml`. Lượt chạy do TV4 thực hiện trên Kaggle (`colab_run.ipynb` mục 5 và
mục 7, `SETTING='manifest'`, `MANIFEST_FOLD=[3,4]`, `BASELINE='roberta'`; fold 3 và fold 4 chạy song song trên máy
T4 x2, fold 3 ở GPU 0). Output được gửi lại dưới dạng file zip.

| | |
|---|---|
| Repo | `8ae6379` ở cả hai phiên (code mô hình và siêu tham số giống `f12eaf3` của fold 1–2) |
| Cấu hình | `roberta-base`, cùng siêu tham số với DiffusECI-base (`params.log:28-35` + `--encoder_lr 3e-6`), batch 16 × 1, seed 1741, `intra_inter`, 35 epoch, `use_diff = False` ở train, dev và test |
| Máy | Kaggle, Tesla T4 15.360 MiB, `CUDA_VISIBLE_DEVICES=0` |
| Phiên 1 | 16:32 UTC 25/11 – 02:28 UTC 26/11, 596 phút: epoch 0–30, `exit_status: 3` (PAUSED) |
| Phiên 2 | 02:57–04:11 UTC 26/11, 74 phút: resume từ `last.ckpt`, epoch 31–34, rồi test, `exit_status: 0` |

**Kết quả:** checkpoint tốt nhất theo `hp_metric` là epoch 6, dev F1 0,3957. Test (`eval/eval.py` trên
`predictions/roberta_base/fold3.jsonl`, đơn vị là cặp không thứ tự, không làm trơn): P 46,41 / R 50,89 / F1 48,55 (Intra 53,51, Inter 46,00). Chạy lại
`python -m eval.eval --pred predictions/roberta_base --folds 3` trên máy cục bộ cho đúng các số này.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | nguyên bản, hai phiên |
| `train_noprogress.txt` | `train.log` đã bỏ thanh tiến độ theo cùng quy tắc với `runs/evidence/roberta_base_fold2/` và `runs/evidence/roberta_base_fold5/`: mỗi dòng chỉ giữ đoạn sau `\r` cuối cùng, bỏ mã điều khiển ANSI, bỏ các dòng tiến độ train/dev/test chưa tới 100%. Nội dung còn lại (dòng `[roberta_pair] ... use_diff = False`, Namespace, `[resume]`, confusion matrix, `Best result is updated`, `f1_val`, kết quả test) giữ nguyên |
| `gpu_mem_s1.csv`, `ram_mem_s1.csv` | nguyên bản, chỉ phiên 1. Zip gửi về không có `gpu_mem_s2.csv` và `ram_mem_s2.csv`; đỉnh bộ nhớ của phiên 2 lấy từ `run_meta.txt`. `gpu_mem_s1.csv` chỉ đo GPU được ghim; `ram_mem_s1.csv` đo RAM của cả máy, nên bao gồm cả lượt chạy của fold còn lại |
| `fold3.eval.json` | nguyên bản, `eval/eval.py` chạy trên Kaggle ở mục 7 |
| `pairs_test.jsonl.summary.json` | nguyên bản, tóm tắt của `predict_pairs.py` (checkpoint, thời gian inference). Trường `esc_dir` chỉ là biến môi trường còn lại từ notebook; ở chế độ manifest dữ liệu đọc từ `manifest` |

Zip gửi về không có file `result_ESL_intra_True_inter_True.log` của mã gốc; kết quả test theo metric của mã gốc
(F1 0,4857, P 0,4642, R 0,5093) có trong `train_noprogress.txt` (dòng `RESULT IN FOLD 0`).

File dự đoán theo giao ước nằm ở `predictions/roberta_base/fold3.jsonl` (giống hệt file trong zip gửi về).
SHA256 của file gốc trong zip gửi về (đường dẫn theo cấu trúc của zip; `train.log` và checkpoint không đưa vào
repo):

```
58dd25cf63a824e9f75448bc15301386eae65f163db8365355c51dcf74e219cb *train.log
9d3a7bf201a287e6e9e06c344dc01cf46d74b4aae0b14461d7c96efc42317e88 *run_meta.txt
2d87138350f22ac71fc502584e25283d6eedd5f00c21953939fd8af542fbdb4a *gpu_mem_s1.csv
8da46dd94e306cf7ca4497b0c0518457b35db4b796cec2316fbce1e5c9556379 *ram_mem_s1.csv
1d52a0c460729988f75fe53dffc1c246bb23362137e12b71e98b1d82c66d3961 *predictions/fold3.jsonl
f1229f9cf286ea01b6d0cf7fd41294d480f36aa90d9ca3b14ccd08c59b45d98e *predictions/fold3.eval.json
a36b3e2c392dc7c4dc1870ab7f6f3bc10548d49fea0be81b84cec0d32ef469f3 *predictions/pairs_test.jsonl.summary.json
```
