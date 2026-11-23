# DiffusECI-base, manifest v1.0 fold 1, `encoder_lr` 5e-5: sập sau epoch 0 (2026-11-23)

Run không dùng được. Giữ lại làm bằng chứng cho quyết định đổi `encoder_lr` về 3e-6 (TV4, 23/11; NOTES.md mục 12)
và cho phần chênh lệch so với paper (paper dùng lr 5e-5 cho RoBERTa-base).

| | |
|---|---|
| Repo | `d11699f` (main), notebook `colab_run.ipynb` mục 5, `MANIFEST_FOLD = [1, 2]` (fold 1 trên GPU 0) |
| Cấu hình | `roberta-base`, `params.log:28-35` + `--encoder_lr 5e-5` (quyết định 19/11), batch 16 × 1, seed 1741, `intra_inter` |
| Máy | Kaggle, Tesla T4 15.360 MiB, `CUDA_VISIBLE_DEVICES=0` |
| Phiên 1 | 05:52–06:16 UTC, 23 phút: epoch 0, rồi test, `exit_status: 0` |
| Phiên 2 | 12:03–12:26 UTC, 23 phút: resume từ `last.ckpt`, epoch 1, rồi test, `exit_status: 0` |

**Kết quả:** sau epoch 0 và sau epoch 1, dev F1 đều là 0,00282, confusion `[[0 708] [0 8239]]` (hàng = nhãn thật,
cột = dự đoán; nhãn 0 = có nhân quả, 1 = NoRel): mô hình đoán toàn bộ là NoRel. Luật của mã gốc
`if F1 < 0.1: trainer.should_stop = True` (`trainer.py` `on_validation_epoch_end`) dừng train sau mỗi epoch, nhưng
`main.py` vẫn test và thoát mã 0, nên Kaggle báo "Successfully ran". Test (metric upstream) F1 0,0017. Mục 7 vẫn chạy
vì `exit_status` = 0: `fold1.eval.json` (`eval/eval.py`) cho tp = 0, F1 0 ở intra / inter / all. Patch P5 (CHANGES.md)
từ nay biến trường hợp này thành mã thoát 4.

Mốc so sánh: lượt đo thời gian 18/11 (`../w2_roberta_timing/`), `roberta-base`, `encoder_lr` 3e-6, batch 8 × 2,
warm-up 0, manifest v0.2, sau 1 epoch đạt dev F1 0,31. Hai lượt khác nhau ở nhiều điểm (lr, batch, warm-up, phiên bản
manifest), nên đây không phải so sánh sạch.

## File

| File | Nội dung |
|---|---|
| `run_meta.txt` | nguyên bản, hai phiên |
| `train_noprogress.log` | `train.log` đã bỏ thanh tiến độ: mỗi dòng chỉ giữ đoạn sau `\r` cuối cùng, bỏ các dòng tiến độ dev chưa tới 100%. Nội dung còn lại (Namespace, `[resume]`, confusion matrix, `f1_val`, kết quả test) giữ nguyên |
| `gpu_mem_s1.csv`, `gpu_mem_s2.csv`, `ram_mem_s1.csv`, `ram_mem_s2.csv` | nguyên bản |
| `fold1.eval.json` | nguyên bản (tải về dưới tên `fold1.eval.jsonl`) |

SHA256 của file gốc tải từ output Kaggle (`train.log` và `fold1.jsonl` không đưa vào repo):

```
9ba963c6597adde5ec5c4972eb76be7858ec89e00da676be5c999b15dcc8f53e  train.log
59ba07d4cd521acbed7e869dcaf2f6be2aab848d5a361776257393dd479c9361  run_meta.txt
dae27212273bdc095bd34c69166cf0ece451fb07363c8cd9243961175a6a4780  gpu_mem_s1.csv
559c27a49ced97334f0283a5c41ecdb55c42012f23e4c4145585a2022f2c9379  gpu_mem_s2.csv
aa2529c448890dc47ffaf86c676d7597938dd1a654b0da0c16d3cb24983ee17f  ram_mem_s1.csv
08a6766c67c058e0146ce76666f86a49f5b9899ae5fe20182e575bcce13e4d37  ram_mem_s2.csv
83f297326bdf4815fdab120b8f602277186c40a358ae65a5dce0b9b202bf97ae  fold1.jsonl
7ef85803590321aa9512a80885fadee9de0d6495a9ee2e72b5628a93c28d2d2b  fold1.eval.jsonl
```

Fold 2 chạy song song trên GPU 1 cùng cấu hình; file của fold 2 chưa được tải về nên chưa có ở đây.
