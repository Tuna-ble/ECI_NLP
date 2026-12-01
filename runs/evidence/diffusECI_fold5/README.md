# DiffusECI-base, manifest v1.0 fold 5, `encoder_lr` 3e-6 (2026-11-24 – 2026-11-25)

Bằng chứng cho `runs/diffusECI_fold5.yaml`. Fold 5 chạy một mình trên máy Kaggle T4 x2, train trên GPU 0
(notebook `vinhtri/notebookebe2970d43`, `colab_run.ipynb` mục 5 và mục 7, `MANIFEST_FOLD = 5`).

| | |
|---|---|
| Repo | `f12eaf3` ở cả hai phiên |
| Cấu hình | `roberta-base`, `params.log:28-35` + `--encoder_lr 3e-6` (TV4, 23/11), batch 16 × 1, seed 1741, `intra_inter`, 35 epoch |
| Máy | Kaggle, 2 × Tesla T4 15.360 MiB, `devices=[0]` |
| Phiên 1 | 18:16–03:59 UTC 24–25/11, 583 phút: epoch 0–31, `exit_status: 3` (PAUSED) |
| Phiên 2 | 09:23–10:31 UTC 25/11, 68 phút: resume từ `last.ckpt`, epoch 32–34, rồi test, `exit_status: 0` |

**Kết quả:** checkpoint tốt nhất theo `hp_metric` là epoch 26, dev F1 0,4299. Test (`eval/eval.py` trên
`predictions/diffusECI/fold5.jsonl`, đơn vị là cặp không thứ tự, không làm trơn): P 25,45 / R 44,78 / F1 32,45
(Intra 50,00, Inter 24,66). Chạy lại `python -m eval.eval --pred predictions/diffusECI --folds 5` trên máy cục bộ cho
đúng các số này.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | nguyên bản, hai phiên |
| `train_noprogress.txt` | `train.log` đã bỏ thanh tiến độ: mỗi dòng chỉ giữ đoạn sau `\r` cuối cùng, bỏ mã điều khiển ANSI, bỏ các dòng tiến độ train/dev/test chưa tới 100%. Nội dung còn lại (Namespace, `[resume]`, confusion matrix, `Best result is updated`, `f1_val`, kết quả test) giữ nguyên |
| `gpu_mem_s1.csv`, `gpu_mem_s2.csv`, `ram_mem_s1.csv`, `ram_mem_s2.csv` | nguyên bản (máy có 2 GPU nên mỗi mốc thời gian có hai dòng GPU) |
| `fold5.eval.json` | nguyên bản, `eval/eval.py` chạy trên Kaggle ở mục 7 |
| `pairs_test.jsonl.summary.json` | nguyên bản, tóm tắt của `predict_pairs.py` (checkpoint, thời gian inference). Trường `esc_dir` chỉ là biến môi trường còn lại từ notebook; ở chế độ manifest dữ liệu đọc từ `manifest` |
| `result_ESL_intra_True_inter_True.txt` | nguyên bản (tên gốc `.log`, đổi đuôi vì `*.log` bị `.gitignore`): kết quả test theo metric của mã gốc |

File dự đoán theo giao ước nằm ở `predictions/diffusECI/fold5.jsonl` (giống hệt file trong output Kaggle).
SHA256 của file gốc tải từ output Kaggle (`train.log` và checkpoint không đưa vào repo):

```
f92f1234b085cd1c0f562f23292e3fc6f4a551523f1b227382c9dcf71e0ef6f8 *train.log
f9a15ffdaf447b9ca3dcf7afe9762369eb6c14e32bbfab056c9f9033681a1338 *run_meta.txt
0ffc63d26b61227710acb6f9b3e68578d26688354bc70d8715d5bd8ac32c75da *gpu_mem_s1.csv
31bf7a48d8b1ecdff666519e995f2fc367e17a5fd616f528a627022ccf162f5c *gpu_mem_s2.csv
a3fc3545c886b12aef26d34dd2b0c3e1d31e01086f8480b44681e86e01eb35ab *ram_mem_s1.csv
c13bdfc7a9c8b93b3c6c2d5827f66a7cc51ef2457c778bba341d197af9a5d1cd *ram_mem_s2.csv
3f7f0642f0b95978b72fda682e6adb8f37e372ac2bf831ca78e98dfbefc8dee5 *predictions/diffusECI/fold5.jsonl
081880ce049f0ff05af83528e60f19891c766f604e326bc04f456256ca2a66f9 *predictions/diffusECI/fold5.eval.json
e364c5ea451c13ce0c66fbe0c7f4f49d046e04f6f366df9b94361c9ac08ed6b1 *predictions/pairs_test.jsonl.summary.json
b2e3000851d252ae1b6e53ee0e423a5c9238f586129a2ebd28672bf29bc5387e *result_ESL_intra_True_inter_True.log
```
