# RoBERTa-base (DiffusECI bỏ diffusion), manifest v1.0 fold 4 (2026-11-26)

Bằng chứng cho `runs/roberta_base_fold4.yaml`. Lượt chạy do TV4 thực hiện trên Kaggle (`colab_run.ipynb` mục 5 và
mục 7, `SETTING='manifest'`, `MANIFEST_FOLD=[3,4]`, `BASELINE='roberta'`; fold 3 và fold 4 chạy song song trên máy
T4 x2, fold 4 ở GPU 1). Output được gửi lại dưới dạng file zip.

| | |
|---|---|
| Repo | `8ae6379` ở cả hai phiên (code mô hình và siêu tham số giống `f12eaf3` của fold 1–2) |
| Cấu hình | `roberta-base`, cùng siêu tham số với DiffusECI-base (`params.log:28-35` + `--encoder_lr 3e-6`), batch 16 × 1, seed 1741, `intra_inter`, 35 epoch, `use_diff = False` ở train, dev và test |
| Máy | Kaggle, Tesla T4 15.360 MiB, `CUDA_VISIBLE_DEVICES=1` |
| Phiên 1 | 16:35 UTC 25/11 – 02:27 UTC 26/11, 592 phút: epoch 0–30, `exit_status: 3` (PAUSED) |
| Phiên 2 | 03:00–04:20 UTC 26/11, 80 phút: resume từ `last.ckpt`, epoch 31–34, rồi test, `exit_status: 0` |

**Kết quả:** checkpoint tốt nhất theo `hp_metric` là epoch 20, dev F1 0,3759. Test (`eval/eval.py` trên
`predictions/roberta_base/fold4.jsonl`, đơn vị là cặp không thứ tự, không làm trơn): P 59,09 / R 55,24 / F1 57,10 (Intra 64,31, Inter 54,04). Chạy lại
`python -m eval.eval --pred predictions/roberta_base --folds 4` trên máy cục bộ cho đúng các số này.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | nguyên bản, hai phiên |
| `train_noprogress.txt` | `train.log` đã bỏ thanh tiến độ theo cùng quy tắc với `runs/evidence/roberta_base_fold2/` và `runs/evidence/roberta_base_fold5/`: mỗi dòng chỉ giữ đoạn sau `\r` cuối cùng, bỏ mã điều khiển ANSI, bỏ các dòng tiến độ train/dev/test chưa tới 100%. Nội dung còn lại (dòng `[roberta_pair] ... use_diff = False`, Namespace, `[resume]`, confusion matrix, `Best result is updated`, `f1_val`, kết quả test) giữ nguyên |
| `gpu_mem_s1.csv`, `ram_mem_s1.csv` | nguyên bản, chỉ phiên 1. Zip gửi về không có `gpu_mem_s2.csv` và `ram_mem_s2.csv`; đỉnh bộ nhớ của phiên 2 lấy từ `run_meta.txt`. `gpu_mem_s1.csv` chỉ đo GPU được ghim; `ram_mem_s1.csv` đo RAM của cả máy, nên bao gồm cả lượt chạy của fold còn lại |
| `fold4.eval.json` | nguyên bản, `eval/eval.py` chạy trên Kaggle ở mục 7 |
| `pairs_test.jsonl.summary.json` | nguyên bản, tóm tắt của `predict_pairs.py` (checkpoint, thời gian inference). Trường `esc_dir` chỉ là biến môi trường còn lại từ notebook; ở chế độ manifest dữ liệu đọc từ `manifest` |

Zip gửi về không có file `result_ESL_intra_True_inter_True.log` của mã gốc; kết quả test theo metric của mã gốc
(F1 0,5714, P 0,5913, R 0,5529) có trong `train_noprogress.txt` (dòng `RESULT IN FOLD 0`).

File dự đoán theo giao ước nằm ở `predictions/roberta_base/fold4.jsonl` (giống hệt file trong zip gửi về).
SHA256 của file gốc trong zip gửi về (đường dẫn theo cấu trúc của zip; `train.log` và checkpoint không đưa vào
repo):

```
40f69d222804d881ba99c6888bb4517394a6444f524f323366b535994b849215 *train.log
faca756ebe5dfb422afe9d1d389c4251138fb1b6fb238d934621e761913627cc *run_meta.txt
ffca7465c2925a89640c73b5ad7d6d190417b5777c061ad837e6bde9f2703fa0 *gpu_mem_s1.csv
66c39726a316292404f2b9977ae93891d0aef3178320184e3fe0e2cc4fa10137 *ram_mem_s1.csv
f2dc104db8eb0ef86ea0aa846ccd5ff342491337a5a1126d3240c0680cb7b750 *predictions/fold4.jsonl
d227060451063ca915043be365cb83afa8bc0a6c1440927171254e28d59b7968 *predictions/fold4.eval.json
759538f6bdabec258bdb5f37cc4d752ab77cddfe4db94af5376cdd8945bb05ec *predictions/pairs_test.jsonl.summary.json
```
