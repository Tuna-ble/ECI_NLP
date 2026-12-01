# RoBERTa-base (DiffusECI bỏ diffusion), manifest v1.0 fold 5 (2026-11-25)

Bằng chứng cho `runs/roberta_base_fold5.yaml`. Lượt chạy do TV4 thực hiện trên Kaggle (`colab_run.ipynb` mục 5 và
mục 7, `SETTING='manifest'`, `MANIFEST_FOLD=5`, `BASELINE='roberta'`). Output được gửi lại dưới dạng file zip.

| | |
|---|---|
| Repo | `8ae6379` (so với `f12eaf3` của fold 1–2 chỉ khác run card, evidence và file dự đoán của fold 1, nội dung báo cáo và bản sửa utf-8 của `run_card_values.py`; code mô hình và siêu tham số không đổi) |
| Cấu hình | `roberta-base`, cùng siêu tham số với DiffusECI-base (`params.log:28-35` + `--encoder_lr 3e-6`), batch 16 × 1, seed 1741, `intra_inter`, 35 epoch, `use_diff = False` ở train, dev và test |
| Máy | Kaggle, 2 × Tesla T4 15.360 MiB, `cuda_visible_devices: all` (train trên device 0) |
| Phiên 1 | 16:39 UTC 25/11 – 00:43 UTC 26/11, 483 phút: epoch 0–34 rồi test, `exit_status: 0` (một phiên, không resume) |

**Kết quả:** checkpoint tốt nhất theo `hp_metric` là epoch 13, dev F1 0,4206. Test (`eval/eval.py` trên
`predictions/roberta_base/fold5.jsonl`, đơn vị là cặp không thứ tự, không làm trơn): P 31,63 / R 38,85 / F1 34,87
(Intra 51,25, Inter 26,48). Chạy lại `python -m eval.eval --pred predictions/roberta_base --folds 5` trên máy cục bộ
cho đúng các số này.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | nguyên bản, một phiên |
| `train_noprogress.txt` | `train.log` đã bỏ thanh tiến độ theo cùng quy tắc với `runs/evidence/roberta_base_fold2/`: mỗi dòng chỉ giữ đoạn sau `\r` cuối cùng, bỏ mã điều khiển ANSI, bỏ các dòng tiến độ train/dev/test chưa tới 100%. Quy tắc này được kiểm tra lại bằng cách áp dụng lên `train.log` của fold 2 và cho ra đúng từng byte `runs/evidence/roberta_base_fold2/train_noprogress.txt`. Nội dung còn lại (dòng `[roberta_pair] ... use_diff = False`, Namespace, confusion matrix, `Best result is updated`, `f1_val`, kết quả test) giữ nguyên |
| `gpu_mem_s1.csv`, `ram_mem_s1.csv` | nguyên bản. Vì cả hai GPU đều hiển thị với tiến trình, `gpu_mem_s1.csv` có hai dòng cho mỗi lần đo (một dòng mỗi GPU); đỉnh VRAM là giá trị lớn nhất trên cả hai |
| `fold5.eval.json` | nguyên bản, `eval/eval.py` chạy trên Kaggle ở mục 7 |
| `pairs_test.jsonl.summary.json` | nguyên bản, tóm tắt của `predict_pairs.py` (checkpoint, thời gian inference). Trường `esc_dir` chỉ là biến môi trường còn lại từ notebook; ở chế độ manifest dữ liệu đọc từ `manifest` |

Output gửi về không có file `result_ESL_intra_True_inter_True.log` của mã gốc; kết quả test theo metric của mã gốc
(F1 0,3492, P 0,3168, R 0,3890) có trong `train_noprogress.txt` (dòng `RESULT IN FOLD 0`).

File dự đoán theo giao ước nằm ở `predictions/roberta_base/fold5.jsonl` (giống hệt file trong zip gửi về).
SHA256 của file gốc trong zip gửi về (đường dẫn theo cấu trúc của zip; `train.log` và checkpoint không đưa vào
repo):

```
95ba28217e3e38443d0b79169d9334f38a831b3f1e238d8d9fd858e6a18afd51 *train.log
a4331e9effd9911f68bc1cb74ca0c8f076c76d8ae258b9f1232970856d6ce447 *run_meta.txt
aac90b5182577cb3168ac52db7cc19889c17c4ff949beca846c1436ad1230d79 *gpu_mem_s1.csv
2d2509f98c56a38e736ea87534f81512a8a176f2708899b6f806fd676eadd20e *ram_mem_s1.csv
d87acc02d900e71c3ff525e603f50444827e7974bc503eb27f2b97f37cb43e71 *predictions/fold5.jsonl
63f21fbbc39af3669ca31ee7938584297003bfbd867c0746751f593fdcd2cff2 *predictions/fold5.eval.json
6a8b5845b19d606bbbb3d3c2ae93f5a495e5faf33f5cc0686f19befeb8fd9855 *predictions/pairs_test.jsonl.summary.json
```
