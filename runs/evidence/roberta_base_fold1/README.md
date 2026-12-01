# RoBERTa-base (DiffusECI bỏ diffusion), manifest v1.0 fold 1 (2026-11-25)

Bằng chứng cho `runs/roberta_base_fold1.yaml`. Lượt chạy do Thắng thực hiện trên Kaggle (`colab_run.ipynb` mục 5 và
mục 7, `SETTING='manifest'`, `MANIFEST_FOLD=1`, `BASELINE='roberta'`). Output được gửi lại dưới dạng file zip.

| | |
|---|---|
| Repo | `f12eaf3` |
| Cấu hình | `roberta-base`, cùng siêu tham số với DiffusECI-base (`params.log:28-35` + `--encoder_lr 3e-6`), batch 16 × 1, seed 1741, `intra_inter`, 35 epoch, `use_diff = False` ở train, dev và test |
| Máy | Kaggle, Tesla T4 15.360 MiB, `CUDA_VISIBLE_DEVICES=0` |
| Phiên 1 | 02:13–11:30 UTC 25/11, 556 phút: epoch 0–34 rồi test, `exit_status: 0` (một phiên, không resume) |

**Kết quả:** checkpoint tốt nhất theo `hp_metric` là epoch 19, dev F1 0,3878. Test (`eval/eval.py` trên
`predictions/roberta_base/fold1.jsonl`, đơn vị là cặp không thứ tự, không làm trơn): P 39,53 / R 14,85 / F1 21,59
(Intra 32,91, Inter 14,00). Chạy lại `python -m eval.eval --pred predictions/roberta_base --folds 1` trên máy cục bộ
cho đúng các số này.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | nguyên bản, một phiên |
| `train_noprogress.txt` | `train.log` đã bỏ thanh tiến độ theo cùng quy tắc với `runs/evidence/diffusECI_fold1/`: mỗi dòng chỉ giữ đoạn sau `\r` cuối cùng, bỏ mã điều khiển ANSI, bỏ các dòng tiến độ train/dev/test chưa tới 100%. Nội dung còn lại (dòng `[roberta_pair] ... use_diff = False`, Namespace, confusion matrix, `Best result is updated`, `f1_val`, kết quả test) giữ nguyên |
| `gpu_mem_s1.csv`, `ram_mem_s1.csv` | nguyên bản |
| `fold1.eval.json` | nguyên bản, `eval/eval.py` chạy trên Kaggle ở mục 7 |
| `pairs_test.jsonl.summary.json` | nguyên bản, tóm tắt của `predict_pairs.py` (checkpoint, thời gian inference). Trường `esc_dir` chỉ là biến môi trường còn lại từ notebook; ở chế độ manifest dữ liệu đọc từ `manifest` |

Output gửi về không có file `result_ESL_intra_True_inter_True.log` của mã gốc; kết quả test theo metric của mã gốc
(F1 0,2169, P 0,3968, R 0,1492) có trong `train_noprogress.txt` (dòng `RESULT IN FOLD 0`).

File dự đoán theo giao ước nằm ở `predictions/roberta_base/fold1.jsonl` (giống hệt file trong output Kaggle).
SHA256 của file gốc trong zip gửi về (đường dẫn theo cấu trúc của zip; `train.log` và checkpoint không đưa vào
repo):

```
d34e1d8cb87b0964cfc6bae301d4787e2cb47041538db63b09e7f87d0de653bd *train.log
d807ec6d96e451dd1af396103648b88a08c50400818116b4391894a176dbeca2 *run_meta.txt
311c8d3557dda76d99299db08f3824f16bd9bf320fd954c999cb07572ca6e7fb *gpu_mem_s1.csv
a8fbdae9b71b79fd86deffbadccf2a4d10ea8d528bb9a653fd5482ae6e417238 *ram_mem_s1.csv
37739b9c18a3a38804c9cb79de1fde6cbbfa3ef388e1ddee098e84bb44666daa *predictions/fold1.jsonl
e496c9c42cbc4b0ca77a373afd2832697e53774373b2ff4bef14a08707f1d88e *predictions/fold1.eval.json
48fc7281b4bb233e186309cc6e8f7955cbcf23a33108e1a459a9d6a96159ef6b *predictions/pairs_test.jsonl.summary.json
```
