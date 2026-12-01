# DiffusECI-base, manifest v1.0 fold 3, `encoder_lr` 3e-6 (2026-11-26)

Bằng chứng cho [run card fold 3](../../diffusECI_fold3.yaml). Phiên 1 chạy bằng tài khoản Kaggle mượn
`nguynthintun` trong notebook `nguynthintun/diffuseci-base-fold-3-v-4`, cùng notebook với fold 4.
Phiên 2 chạy bằng tài khoản Kaggle mượn `tgnguyen` trong notebook `tgnguyen/diffuceci-fold-3`
(tiêu đề “DiffucECI fold 3”). Notebook gắn output của phiên 1 làm Input, khôi phục thư mục run
và chạy lại cùng lệnh để tiếp tục từ `last.ckpt` theo patch P4. Việc resume làm thay đổi thứ tự shuffle
và trạng thái dropout so với khi chạy liền mạch vì Lightning không lưu trạng thái RNG.

| | |
|---|---|
| Repo | Bundle `a8cc94e` ở cả hai phiên, theo `run_meta.txt`. |
| Cấu hình | Cả hai phiên dùng `roberta-base`, `intra_inter`, `encoder_lr` 3e-6, batch 16 × 1 và seed 1741. Tổng cộng chạy 35 epoch, gồm 5 epoch encoder warm-up và 30 epoch có diffusion. |
| Máy | Kaggle, 2 × Tesla T4 15.360 MiB mỗi phiên. Phiên 1 dùng GPU 0 (`cuda_visible_devices: 0`), song song với fold 4 trên GPU 1. Phiên 2 chạy riêng fold 3, thấy cả hai GPU (`cuda_visible_devices: all`) và train trên GPU 0 (`devices=[0]`). |
| Phiên 1 | 03:52:09–13:31:01 UTC ngày 26/11, `wall_time_min: 578` trong `run_meta.txt`. Phiên hoàn tất epoch 0–23 và ghi `[resume] PAUSED at epoch 24/35` theo ngân sách 600 phút, với `exit_status: 3`. |
| Phiên 2 | 17:50:34–22:24:40 UTC ngày 26/11, `wall_time_min: 274` trong `run_meta.txt`. Phiên tiếp tục từ `last.ckpt`, chạy epoch 24–34, chạy test của mã gốc và kết thúc với `exit_status: 0`. Sau đó, mục 7 của notebook chạy `predict_pairs.py` và `eval/eval.py`. |

Run card tính tổng thời gian hai phiên từ mốc bắt đầu và kết thúc như fold 5, được 853,0 phút.
`predict_pairs.py` ghi thời gian inference 6,24 phút và tổng thời gian gồm tải mô hình 6,39 phút.
VRAM đỉnh là 8.713 MiB ở phiên 1 và 9.199 MiB ở phiên 2. Hai giá trị trong CSV khớp với
`peak_vram_mib` trong `run_meta.txt`. CSV phiên 1 chỉ ghi GPU 0 do `run_fold.sh` gọi
`nvidia-smi -i 0`. CSV phiên 2 ghi cả hai GPU, nên lấy mẫu lớn nhất trong toàn bộ file.
RAM đã dùng trên máy đạt đỉnh 8.646 MiB ở phiên 1 khi hai fold chạy song song và 8.142 MiB ở phiên 2.

**Kết quả.** Checkpoint tốt nhất theo `hp_metric` là `epoch=6-hp_metric=0.45.ckpt`, với dev F1
0,4497. Log không ghi thêm lần cập nhật tốt nhất nào từ epoch 7 đến epoch 34.
`pairs_test.jsonl.summary.json` xác nhận `predict_pairs.py` dùng checkpoint epoch 6.
Test có 44 tài liệu, 6.848 cặp và 1.183 cặp nhân quả gold. `eval/eval.py` chấm các cặp không thứ tự,
không làm trơn, cho P 45,22 / R 53,17 / F1 48,87 (F1 Intra 54,27 và Inter 46,14).
Chạy lại `python -m eval.eval --pred predictions/diffusECI --folds 3` trên file dự đoán trong repo
cho cùng kết quả với `fold3.eval.json`. Test F1 của fold 3 cao hơn folds 1, 2 và 5.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | File nguyên bản ghi cấu hình, thời gian, mã thoát, bộ nhớ đỉnh và kích thước checkpoint của hai phiên. |
| `train_noprogress.txt` | Bản rút gọn của `train.log` gốc chứa cả hai phiên. Phiên 2 ghi nối tiếp vào cùng file log trong thư mục run đã khôi phục. Quy tắc lọc của fold 5 giữ phần sau ký tự `\r` cuối cùng trên mỗi dòng, bỏ mã điều khiển ANSI và bỏ các dòng tiến độ train, dev và test chưa tới 100%. Các dòng cấu hình, `[resume]`, confusion matrix, `Best result is updated`, `f1_val` và kết quả test được giữ nguyên. |
| `gpu_mem_s1.csv`, `gpu_mem_s2.csv`, `ram_mem_s1.csv`, `ram_mem_s2.csv` | Các file nguyên bản ghi mức dùng VRAM và RAM. Hai CSV VRAM có timestamp và `memory.used`. Phiên 1 có một dòng cho mỗi mốc lấy mẫu vì truy vấn chỉ chọn GPU 0. Phiên 2 có hai dòng cho mỗi mốc. |
| `fold3.eval.json` | File nguyên bản do `eval/eval.py` xuất ở mục 7 của notebook trên Kaggle. |
| `pairs_test.jsonl.summary.json` | File nguyên bản do `predict_pairs.py` xuất, ghi checkpoint, quy mô test và thời gian inference. `esc_dir` là biến môi trường còn lại từ notebook. Chế độ manifest đọc dữ liệu từ đường dẫn trong trường `manifest`. |
| `result_ESL_intra_True_inter_True.txt` | File nguyên bản ghi kết quả test theo metric của mã gốc. Đuôi `.log` được đổi sang `.txt` vì `.gitignore` bỏ qua `*.log`. |

File `predictions/diffusECI/fold3.jsonl` tuân theo giao ước và trùng từng byte với file trong output Kaggle.
SHA256 dưới đây lấy từ các file gốc tải từ output `tgnguyen/diffuceci-fold-3`. Bản đầy đủ của
`train.log` và các checkpoint được lưu trong output Kaggle.

```
a238ce75e1cb370565fcb3fb3fb2c433625956e855d47abdbe7ff19fbe329b9e *train.log
e0ee2ad4f830db74a0f9508eca60ecc36efcb40fceca3d3afba870c637e49b7c *run_meta.txt
391be744d4da565184a1fab09db5a7de29c920228ba60b2e8db721b44472b491 *gpu_mem_s1.csv
3b114df302f64aec15b90bd466ee9df784c7835171ba1a4c0c5ada83ff070a0c *gpu_mem_s2.csv
f533de8d4ba77d6f5acff176e925cbd75082733e79099522f8f5a4619c8847c2 *ram_mem_s1.csv
3a106ccb086c784ae04668bec8c56b691b640f76d3ee91d0dc4102be7f5c73e7 *ram_mem_s2.csv
77216028196753dfdf0d3253e7fdf9efebdbd0e22f8a4b2fd5bcbb58e3005112 *predictions/diffusECI/fold3.jsonl
7e9d2bbbcd33d2c8bbb9f47a0dc39e6138b90fde47a2b379ba007636efbb87a3 *predictions/diffusECI/fold3.eval.json
1c927cbb13195794d126b3a68392668ed7992db2ec0a5bd3f02fa29624f3a38d *predictions/pairs_test.jsonl.summary.json
61d2aca3e8bbbab6272237c2e69c7f63b59c058ed91f51fb417882009fab57e0 *result_ESL_intra_True_inter_True.log
```
