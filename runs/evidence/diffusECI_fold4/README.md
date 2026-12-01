# DiffusECI-base, manifest v1.0 fold 4, `encoder_lr` 3e-6 (2026-11-26)

Bằng chứng cho `runs/diffusECI_fold4.yaml`. Fold 4 chạy trên máy Kaggle T4 x2 bằng tài khoản mượn `nguynthintun`,
trong notebook `nguynthintun/diffuseci-base-fold-3-v-4` (tiêu đề “DiffusECI-base fold 3 và 4”). Fold 4 dùng GPU 1
trong khi fold 3 chạy song song trên GPU 0.

| | |
|---|---|
| Repo | Bundle `a8cc94e` trong `run_meta.txt`. |
| Cấu hình | `roberta-base`, `intra_inter`, `encoder_lr` 3e-6, batch 16 × 1, seed 1741. Cấu hình dự kiến chạy 35 epoch, gồm 5 epoch encoder warm-up và 30 epoch có diffusion. |
| Máy | Kaggle, 2 × Tesla T4 15.360 MiB. Fold 4 dùng `cuda_visible_devices: 1`, nên Lightning thấy `devices=[0]`. VRAM đỉnh của GPU 1 là 8.611 MiB và RAM đã dùng đạt đỉnh 8.628 MiB theo hai CSV của phiên. |
| Phiên 1 | 03:55:09–10:09:11 UTC ngày 26/11, 374 phút theo `run_meta.txt`. Phiên chạy 16 epoch (0–15), gồm dev validation và test của mã gốc, rồi kết thúc với `exit_status: 4`. |

**Kết quả.** Checkpoint tốt nhất theo `hp_metric` là epoch 10, với dev F1 0,3716. Tại epoch 15, dev F1 giảm xuống
0,0910, thấp hơn ngưỡng 0,1, nên luật gốc dừng train. Patch P5 ghi `[early_stop]` và `run_fold.sh` trả mã thoát 4.
`main.py` vẫn chạy test trên `best_model_path` và `predict_pairs.py` cũng dùng checkpoint epoch 10. Theo quyết định
của TV4 ngày 26/11/2026, run có mã thoát 4 được dùng khi dev F1 của checkpoint tốt nhất đạt ít nhất 0,1. Checkpoint
epoch 10 đạt điều kiện này. Dòng cuối “the result above is not usable” trong `train_noprogress.txt` là thông báo cũ
của patch P5, được viết trước quyết định của TV4.

Test có 47 tài liệu, 5.483 cặp và 1.030 cặp nhân quả gold. `eval/eval.py` chấm các cặp không thứ tự, không làm trơn,
cho P 50,72 / R 61,36 / F1 55,54 (F1 Intra 63,69 và Inter 52,28). Chạy lại `python -m eval.eval --pred predictions/diffusECI --folds 4`
trên file `predictions/diffusECI/fold4.jsonl` cho cùng kết quả với `fold4.eval.json`.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | File nguyên bản ghi thông tin của phiên duy nhất, gồm thời gian, mã thoát và kích thước checkpoint. |
| `train_noprogress.txt` | Bản rút gọn của `train.log`. Mỗi dòng chỉ giữ đoạn sau ký tự `\r` cuối cùng. Quy tắc lọc bỏ mã điều khiển ANSI và các dòng tiến độ train, dev và test chưa tới 100%. Các dòng còn lại giữ nguyên, gồm cấu hình, confusion matrix, `Best result is updated`, `f1_val`, `[early_stop]` và kết quả test. |
| `gpu_mem_s1.csv`, `ram_mem_s1.csv` | File nguyên bản ghi VRAM và RAM đã dùng. CSV VRAM không có cột `index` vì `run_fold.sh` chỉ lấy timestamp và `memory.used` từ GPU 1 được chọn bằng `nvidia-smi -i`. |
| `fold4.eval.json` | File nguyên bản do `eval/eval.py` xuất trên Kaggle. |
| `pairs_test.jsonl.summary.json` | File nguyên bản do `predict_pairs.py` xuất, ghi checkpoint, quy mô test và thời gian inference. `esc_dir` là biến môi trường còn lại từ notebook. Chế độ manifest đọc dữ liệu từ đường dẫn trong trường `manifest`. |
| `result_ESL_intra_True_inter_True.txt` | File nguyên bản chứa kết quả test theo metric của mã gốc. Đuôi `.log` được đổi sang `.txt` vì `.gitignore` bỏ qua `*.log`. |

Fold 4 chỉ có phiên 1, vì vậy không có `gpu_mem_s2.csv` và `ram_mem_s2.csv`.

File `predictions/diffusECI/fold4.jsonl` tuân theo giao ước và trùng với file trong output Kaggle. Dưới đây là SHA256
của các file gốc tải từ Kaggle. `train.log` và các checkpoint được lưu trong output Kaggle.

```
619274dbefc9329ec735837bcfe793021ef28bedf6f6d1f67f430ba9c54bb743 *train.log
88b1dbb8614583ffa108235b26e251b29d84ed5e54d2f8e269becdea2ba3ae62 *run_meta.txt
3c38d7a3a7382aa111e63ef1c8b6f50ecbd58ae9b92fd81aa3a52dd9e8fd90a1 *gpu_mem_s1.csv
5695e9fefe3a0aaaa3bdefdd73ca3bfb49153f71f343a3b5ebf959b50b7cabd6 *ram_mem_s1.csv
d44033ecab1b473dfaf06a00b410f5f7b61f205b1ac6eeb885f07fde5e2ff4dc *predictions/diffusECI/fold4.jsonl
14f2e74a75fd5ac86b69830349f180f667b90eaea2c5eff7b152e3221c24baef *predictions/diffusECI/fold4.eval.json
f961f08c87104b14df6b40d4b6ee5c1180c90d018acd5d68bde5ae58fe4d33b2 *predictions/pairs_test.jsonl.summary.json
9ca7fec3a94670f37f2a3afd7721e0482875bc9b1e7f320750e0e3a58951ee78 *result_ESL_intra_True_inter_True.log
```
