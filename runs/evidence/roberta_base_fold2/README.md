# RoBERTa-base (DiffusECI bỏ diffusion), manifest v1.0 fold 2 (2026-11-25)

Bằng chứng cho `runs/roberta_base_fold2.yaml`. Lượt chạy do TV4 thực hiện trên Kaggle (`colab_run.ipynb` mục 5 và
mục 7, `SETTING='manifest'`, `MANIFEST_FOLD=2`, `BASELINE='roberta'`, GPU 1 của máy T4 x2). Output được gửi lại dưới
dạng file zip.

| | |
|---|---|
| Repo | `f12eaf3` ở cả hai phiên |
| Cấu hình | `roberta-base`, cùng siêu tham số với DiffusECI-base (`params.log:28-35` + `--encoder_lr 3e-6`), batch 16 × 1, seed 1741, `intra_inter`, 35 epoch, `use_diff = False` ở train, dev và test |
| Máy | Kaggle, Tesla T4 15.360 MiB, `CUDA_VISIBLE_DEVICES=1` |
| Phiên 1 | 02:16–12:01 UTC 25/11, 585 phút: epoch 0–33, `exit_status: 3` (PAUSED) |
| Phiên 2 | 14:03–14:22 UTC 25/11, 18 phút: resume từ `last.ckpt`, epoch 34, rồi test, `exit_status: 0` |

**Kết quả:** checkpoint tốt nhất theo `hp_metric` là epoch 13, dev F1 0,4536. Test (`eval/eval.py` trên
`predictions/roberta_base/fold2.jsonl`, đơn vị là cặp không thứ tự, không làm trơn): P 51,57 / R 22,33 / F1 31,17
(Intra 43,77, Inter 23,61). Chạy lại `python -m eval.eval --pred predictions/roberta_base --folds 2` trên máy cục bộ
cho đúng các số này.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | nguyên bản, hai phiên |
| `train_noprogress.txt` | `train.log` đã bỏ thanh tiến độ theo cùng quy tắc với `runs/evidence/diffusECI_fold1/`: mỗi dòng chỉ giữ đoạn sau `\r` cuối cùng, bỏ mã điều khiển ANSI, bỏ các dòng tiến độ train/dev/test chưa tới 100%. Nội dung còn lại (dòng `[roberta_pair] ... use_diff = False`, Namespace, `[resume]`, confusion matrix, `Best result is updated`, `f1_val`, kết quả test) giữ nguyên |
| `gpu_mem_s1.csv`, `ram_mem_s1.csv` | nguyên bản, chỉ phiên 1. Zip gửi về không có `gpu_mem_s2.csv` và `ram_mem_s2.csv`; đỉnh bộ nhớ của phiên 2 lấy từ `run_meta.txt` |
| `fold2.eval.json` | nguyên bản, `eval/eval.py` chạy trên Kaggle ở mục 7 |
| `pairs_test.jsonl.summary.json` | nguyên bản, tóm tắt của `predict_pairs.py` (checkpoint, thời gian inference). Trường `esc_dir` chỉ là biến môi trường còn lại từ notebook; ở chế độ manifest dữ liệu đọc từ `manifest` |

Zip gửi về cũng không có file `result_ESL_intra_True_inter_True.log` của mã gốc; kết quả test theo metric của mã gốc
(F1 0,3127, P 0,5177, R 0,2240) có trong `train_noprogress.txt` (dòng `RESULT IN FOLD 0`).

File dự đoán theo giao ước nằm ở `predictions/roberta_base/fold2.jsonl`. Trong zip file này có tên
`predictions/fold2.txt.jsonl`; nội dung giữ nguyên, chỉ đổi tên. SHA256 của file gốc trong zip gửi về (đường dẫn theo
cấu trúc của zip; `train.log` và checkpoint không đưa vào repo):

```
447466b7e689f0b97bed44123ab94405aef59c9ebe40cdd25db3934f28fed310 *train.log
3b5aa1db1fd60e5e5c11e81ac5f637397ce07c0e171da0569e1bf6660726f252 *run_meta.txt
b0c9c469913218aa1a87e9f1b938962fb80ba922a5fdc50273fbd11d3b8ce1ce *gpu_mem_s1.csv
f488841d33eedde4bbebe2b609dce24761fabede34a9394f2936e183ff939465 *ram_mem_s1.csv
24496d258aa5da1beab74856249218f9cb4596f5d119b9e8c4404be1aec9dbb8 *predictions/fold2.txt.jsonl
0ded3f9b6158682cfb915022be2f28fab9a65c3d6303a7e93e9919f0bf7a036a *predictions/fold2.eval.json
6ee86d31c1f32a7ec5ef5e07f212e436865dea161db32062a6562e01c54c99cf *predictions/pairs_test.jsonl.summary.json
```
