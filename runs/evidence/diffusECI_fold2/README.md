# DiffusECI-base, manifest v1.0 fold 2, `encoder_lr` 3e-6 (2026-11-23 – 2026-11-24)

Bằng chứng cho `runs/diffusECI_fold2.yaml`. Fold 1 và fold 2 chạy song song trên hai T4 của cùng một máy Kaggle
(notebook `vinhtri/notebookebe2970d43`, `colab_run.ipynb` mục 5 và mục 7, `MANIFEST_FOLD = [1, 2]`).

| | |
|---|---|
| Repo | phiên 1 `c1a8881`, phiên 2 `fdd6778` (chỉ thêm `scripts/run_card_values.py` và test, không dùng trong lượt chạy) |
| Cấu hình | `roberta-base`, `params.log:28-35` + `--encoder_lr 3e-6` (TV4, 23/11), batch 16 × 1, seed 1741, `intra_inter`, 35 epoch |
| Máy | Kaggle, Tesla T4 15.360 MiB, `CUDA_VISIBLE_DEVICES=1` |
| Phiên 1 | 13:39–23:25 UTC 23/11, 585 phút: epoch 0–25, `exit_status: 3` (PAUSED) |
| Phiên 2 | 03:00–06:29 UTC 24/11, 208 phút: resume từ `last.ckpt`, epoch 26–34, rồi test, `exit_status: 0` |

**Kết quả:** checkpoint tốt nhất theo `hp_metric` là epoch 10, dev F1 0,4547. Test (`eval/eval.py` trên
`predictions/diffusECI/fold2.jsonl`, đơn vị là cặp không thứ tự, không làm trơn): P 46,76 / R 30,02 / F1 36,56 (Intra 46,88, Inter 30,47). Chạy lại
`python -m eval.eval --pred predictions/diffusECI --folds 2` trên máy cục bộ cho đúng các số này.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | nguyên bản, hai phiên |
| `train_noprogress.txt` | `train.log` đã bỏ thanh tiến độ: mỗi dòng chỉ giữ đoạn sau `\r` cuối cùng, bỏ mã điều khiển ANSI, bỏ các dòng tiến độ train/dev chưa tới 100%. Nội dung còn lại (Namespace, `[resume]`, confusion matrix, `Best result is updated`, `f1_val`, kết quả test) giữ nguyên |
| `gpu_mem_s1.csv`, `gpu_mem_s2.csv`, `ram_mem_s1.csv`, `ram_mem_s2.csv` | nguyên bản |
| `fold2.eval.json` | nguyên bản, `eval/eval.py` chạy trên Kaggle ở mục 7 |
| `pairs_test.jsonl.summary.json` | nguyên bản, tóm tắt của `predict_pairs.py` (checkpoint, thời gian inference). Trường `esc_dir` chỉ là biến môi trường còn lại từ notebook; ở chế độ manifest dữ liệu đọc từ `manifest` |
| `result_ESL_intra_True_inter_True.txt` | nguyên bản (tên gốc `.log`, đổi đuôi vì `*.log` bị `.gitignore`): kết quả test theo metric của mã gốc |

File dự đoán theo giao ước nằm ở `predictions/diffusECI/fold2.jsonl` (giống hệt file trong output Kaggle).
SHA256 của file gốc tải từ output Kaggle (`train.log` và checkpoint không đưa vào repo):

```
5363f5dbca63662563e62ac2c77e409f907550a82fe701eb7f225614ba59f0ca *train.log
1d3614a54f274243b5b1a422bbb2b062f254896f33c444d6cd366093cb87cffd *run_meta.txt
34db7d3edcea49fe1df8a914787807f02d77b369f74cf1db83ed752311a2d4ff *gpu_mem_s1.csv
9f6f2ab6e5df05eb2ca8c3df6fac1dff4292552122c031b76ce5ddc4bcf7ecbd *gpu_mem_s2.csv
2ce137b57e7d7ea4b8603f794c9afc2622ffb023038fd16d6bfc53451df3bd11 *ram_mem_s1.csv
0b46bfff21efd88016fa5c9cc90cf3799a927cb1c9d5f7751678ae26078299d5 *ram_mem_s2.csv
cbad6e800c9f1756959672f0f667b7024622b5da2fa69f94648e55c2eb8dd8cf *predictions/diffusECI/fold2.jsonl
2f44adc602cd991949c68ef7aaa9bab312c2c2d50d2726ee459b613b345ccfd8 *predictions/diffusECI/fold2.eval.json
f41bb9cb1ca9b0bb02f762972bccfeca866e6b18a9aca86f7429555b7a318d69 *predictions/pairs_test.jsonl.summary.json
d3ef4850cac71c593d4fbd21de4998bb84226ec4b2054a24a0b0edc44305cdfa *result_ESL_intra_True_inter_True.log
```
