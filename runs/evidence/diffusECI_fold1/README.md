# DiffusECI-base, manifest v1.0 fold 1, `encoder_lr` 3e-6 (2026-11-23 – 2026-11-24)

Bằng chứng cho `runs/diffusECI_fold1.yaml`. Fold 1 và fold 2 chạy song song trên hai T4 của cùng một máy Kaggle
(notebook `vinhtri/notebookebe2970d43`, `colab_run.ipynb` mục 5 và mục 7, `MANIFEST_FOLD = [1, 2]`).

| | |
|---|---|
| Repo | phiên 1 `c1a8881`, phiên 2 `fdd6778` (chỉ thêm `scripts/run_card_values.py` và test, không dùng trong lượt chạy) |
| Cấu hình | `roberta-base`, `params.log:28-35` + `--encoder_lr 3e-6` (TV4, 23/11), batch 16 × 1, seed 1741, `intra_inter`, 35 epoch |
| Máy | Kaggle, Tesla T4 15.360 MiB, `CUDA_VISIBLE_DEVICES=0` |
| Phiên 1 | 13:36–23:16 UTC 23/11, 579 phút: epoch 0–27, `exit_status: 3` (PAUSED) |
| Phiên 2 | 02:57–05:35 UTC 24/11, 158 phút: resume từ `last.ckpt`, epoch 28–34, rồi test, `exit_status: 0` |

**Kết quả:** checkpoint tốt nhất theo `hp_metric` là epoch 17, dev F1 0,3838. Test (`eval/eval.py` trên
`predictions/diffusECI/fold1.jsonl`, đơn vị là cặp không thứ tự, không làm trơn): P 41,42 / R 16,86 / F1 23,96 (Intra 38,61, Inter 13,71). Chạy lại
`python -m eval.eval --pred predictions/diffusECI --folds 1` trên máy cục bộ cho đúng các số này.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | nguyên bản, hai phiên |
| `train_noprogress.txt` | `train.log` đã bỏ thanh tiến độ: mỗi dòng chỉ giữ đoạn sau `\r` cuối cùng, bỏ mã điều khiển ANSI, bỏ các dòng tiến độ train/dev chưa tới 100%. Nội dung còn lại (Namespace, `[resume]`, confusion matrix, `Best result is updated`, `f1_val`, kết quả test) giữ nguyên |
| `gpu_mem_s1.csv`, `gpu_mem_s2.csv`, `ram_mem_s1.csv`, `ram_mem_s2.csv` | nguyên bản |
| `fold1.eval.json` | nguyên bản, `eval/eval.py` chạy trên Kaggle ở mục 7 |
| `pairs_test.jsonl.summary.json` | nguyên bản, tóm tắt của `predict_pairs.py` (checkpoint, thời gian inference). Trường `esc_dir` chỉ là biến môi trường còn lại từ notebook; ở chế độ manifest dữ liệu đọc từ `manifest` |
| `result_ESL_intra_True_inter_True.txt` | nguyên bản (tên gốc `.log`, đổi đuôi vì `*.log` bị `.gitignore`): kết quả test theo metric của mã gốc |

File dự đoán theo giao ước nằm ở `predictions/diffusECI/fold1.jsonl` (giống hệt file trong output Kaggle).
SHA256 của file gốc tải từ output Kaggle (`train.log` và checkpoint không đưa vào repo):

```
927226409cb7baa7fd45bd8dd348a48abe567991d67bc0857be31b45a0d75ec2 *train.log
b13e97c6b4007c09fe10200056adb64c7e2f8242cf4b7199ce0daca49fe77a2a *run_meta.txt
e018683fe277b7ad985c921f8173a61d61c170b717089000dacee46f7ce21c87 *gpu_mem_s1.csv
ffd73a23db4de1178396876e62a715edc5bd8f17ce4962dcdf8ecbe6fcb99db3 *gpu_mem_s2.csv
ffe18e59276cc0045a39d95eebf2bdea4ec62695a706fe006ad3b293dcada90e *ram_mem_s1.csv
6ceccd215fa70a168fa291758458e98f858383efc3fd40f868ae381ba7f3bda4 *ram_mem_s2.csv
de92462348c727f159040dbf1a979b6669a750fc7efd009ad74bb27f83292e46 *predictions/diffusECI/fold1.jsonl
eba1f69b467040be0501d18c17668477cb28fe6b0264da91c7e74eceb9409809 *predictions/diffusECI/fold1.eval.json
7733c51e2b666be8d6bf9e0674ffe599973d04701e755df245ad6cbbfbbff9ec *predictions/pairs_test.jsonl.summary.json
4b2e3eaab3a35c27c1e5729d875293ab61ba0d9d35ebb51d667b660bcc84fe78 *result_ESL_intra_True_inter_True.log
```
