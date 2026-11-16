# Reproduce DiffusECI trên ESC v0.9 (nháp, W2-TV1-03)

> Trạng thái: **nháp**. Phần khung, các nguồn chênh lệch, F1 dev và chi phí của 3/4 phiên train đã có. Còn thiếu (TODO): F1 test (phiên 4, TV4 đang chạy) và Intra/Inter (cần chạy `predict_pairs.py`).
> Mọi tham chiếu `file:dòng` tính trong `models/diffusECI/upstream/` (commit gốc `0330e28`), trừ khi ghi khác.

## 1. Thiết lập

| Mục | Paper (Man et al., AAAI 2024) | Nhóm reproduce |
|---|---|---|
| Dữ liệu | ESC v0.9 theo tài liệu nhóm; **mã gốc đọc v1.5** (nguồn 9) | ESC v0.9, `tommasoc80/EventStoryLine@46edefe` (TV4 chốt reproduce trên v0.9, `NOTES.md` mục 11.6) |
| Mã | — | `hieum98/DisfusECI@0330e28` + patch P1–P4 (`models/diffusECI/CHANGES.md`) |
| Backbone | TODO(verify): đọc mục implementation details của paper | `roberta-large` (`arguments.py:24`, `params.log:13`) |
| Siêu tham số | — | khối tương ứng trong `params.log` (`scripts/run_fold.sh`) |
| Batch | 16 (`params.log:13`) | 8 × tích luỹ gradient 2 = 16 hiệu dụng (batch 16 hết VRAM trên T4) |
| Chia dữ liệu | theo mã: test là topic 37/41, dev là KFold(5) theo tài liệu, seed 1741 | như mã, sau P3 (thứ tự file đã sắp xếp) |
| Số fold | `params.log`: `n_fold=5` | chỉ fold 0 (TV4 chốt 2026-11-14: không chạy fold 1–4 trên v0.9) |
| Phần cứng | TODO(verify) | 1 × T4 16 GB trên Kaggle, fp16 mixed precision, 4 phiên resume (`runs/diffusECI_repro_fold1.yaml`) |
| Độ đo | F1 lớp nhân quả | (a) số repo tự in, chỉ để đối chiếu; (b) `eval/eval.py` từ file dự đoán |

## 2. Kết quả (F1, %)

| Cấu hình | Paper (lần chạy riêng) | `params.log` | Nhóm — fold 0, dev | Nhóm — fold 0, test (37/41) | Chênh lệch |
|---|---:|---:|---:|---:|---:|
| Intra | 71.4 | 71.41 (`:23`) | TODO | TODO | TODO |
| Inter | 60.9 | 60.79 (`:14`) | TODO | TODO | TODO |
| Intra+Inter | 63.5 | 63.57 (`:32`) | 63.25* | TODO | −0.3* (dev, so với paper) |

\* Số repo tự in (+1 smoothing, nguồn 5), epoch tốt nhất 17/35 (P 60.7, R 66.0) sau 27 epoch. Thay bằng số `eval/eval.py` từ dự đoán từng cặp khi có; cập nhật nếu phiên 4 (epoch 27–34) có epoch tốt hơn.

Ghi chú:
- Paper và `params.log` có **ba lần chạy riêng** (`--intra`, `--inter`, `--intra --inter`), mỗi lần một bộ siêu tham số. Vì giới hạn GPU, TV4 chốt nhóm chỉ chạy **một lần Intra+Inter** (bộ siêu tham số `params.log:28-35`). Hai dòng Intra và Inter của nhóm tính bằng cách lọc dự đoán từng cặp của lần chạy đó theo `pair_type`, rồi tính bằng `eval/eval.py`. Đây là **khác giao thức gốc** (nguồn 10).
- Smoke test 1 epoch (`runs/diffusECI_smoke.yaml`) có F1 test 30,5 (số của repo). Chỉ dùng để kiểm tra pipeline, không đưa vào bảng.

### Chi phí huấn luyện (fold 0, Intra+Inter, 35 epoch)

| Phiên (Kaggle) | Người chạy | Epoch | Thời gian | Đỉnh VRAM | Đỉnh RAM | F1 dev tốt nhất đến lúc đó |
|---|---|---|---:|---:|---:|---:|
| 1 | TV1 | 0–9 | 589 phút | 14.687 MiB | 10,0 GB | 60.9 (epoch 4) |
| 2 | TV1 | 10–17 | 533 phút | 14.877 MiB | 19,7 GB | 63.25 (epoch 17) |
| 3 | TV1 | 18–26 | 545 phút | — | 19,5 GB | 63.25 (không cải thiện) |
| 4 | TV4 | 27–34 + test | TODO | TODO | TODO | TODO |

- Một epoch (6.281 bước, batch 8 × tích luỹ 2) mất khoảng 62–65 phút trên T4, gồm cả đánh giá dev (DDIM 100 bước). Cả fold khoảng 36–38 giờ GPU, tức 4 phiên Kaggle 12 giờ. Hạn mức GPU Kaggle là 30 giờ/tuần/tài khoản, nên phải dùng hai tài khoản.
- Đỉnh RAM 19,7 GB vượt mức 12,7 GB của Colab miễn phí, nên run này không chạy được trên Colab miễn phí.
- Mô hình có 433 triệu tham số, đều huấn luyện được (`runs/diffusECI_smoke.yaml`). 5 fold đầy đủ trên cả v0.9 và v1.5 cần khoảng 370 giờ T4, vượt xa tài nguyên của nhóm (nguồn 8).

## 3. Nguồn chênh lệch

Ký hiệu: **[bằng chứng]** đã xác nhận trong mã hoặc dữ liệu; **[giả thuyết]** chưa kiểm chứng.

1. **Số công bố trùng với nhật ký tuning, có thể là F1 dev chứ không phải test.** [bằng chứng + giả thuyết]
   Ba số của paper gần như trùng các dòng `F1:` trong `params.log` (`:14`, `:23`, `:32`). Khối Inter có `testing=False` trong Namespace (`params.log:13`), tức là trung bình F1 dev tốt nhất qua các fold. Hai khối còn lại là `trial.params` của optuna (`main.py:174`), nên nhiều khả năng cũng là F1 dev. Vì vậy nhóm báo cả F1 dev (để so với paper) và F1 test trên topic 37/41.

2. **Giao thức chia dữ liệu trong mã khác với mô tả.** [bằng chứng]
   Mã dùng topic 37/41 làm test và KFold theo tài liệu trên phần còn lại để lấy dev (`data_preparer.py:126-154`). Tác giả để lại `# TODO: Fix the data split to public (val: 2 last topic, train-test: 5 folds)` (`data_preparer.py:127`). Như vậy giao thức "2 topic cuối làm dev, 5 fold trên 20 topic" (Phu & Nguyen 2021) chưa có trong mã công bố.

3. **Cách chia fold của tác giả không tái lập được.** [bằng chứng]
   Thứ tự tài liệu trước `random.shuffle` + `KFold` lấy theo `os.listdir` nên khác nhau giữa các máy. Hai smoke test cùng seed trên hai máy Colab cho 6.161 và 6.086 bước/epoch. Nhóm sắp xếp lại danh sách (P3) để mọi lần chạy cùng một cách chia (`dev_md5` fold 0 = `0373a1c920`), nhưng cách chia này khác cách chia trên máy tác giả.

4. **Siêu tham số trong `params.log` không nằm trong không gian tuning của mã.** [bằng chứng]
   Không gian tuning ở `main.py:37-45` (vd. `diff_lr` ≤ 1e-5) không chứa các giá trị trong `params.log` (`diff_lr` 5e-5, 8e-5). Mã tuning đã bị sửa sau khi tác giả chạy, nên không chắc các giá trị khác không ghi lại (vd. weight decay, warm-up của scheduler) còn giống lúc chạy.

5. **Độ đo của repo cộng thêm 1.** [bằng chứng]
   `trainer.py:121-136` cộng 1 vào TP, số dự đoán dương và số gold dương. Với vài trăm cặp dương, F1 bị đẩy lên một chút. Bảng chính của nhóm tính lại bằng `eval/eval.py` không làm mượt.

6. **Cặp có nhãn mâu thuẫn do PLOT_LINK hai chiều.** [bằng chứng]
   Ở chế độ Intra+Inter, 55 cặp xuất hiện hai lần (mỗi chiều một mẫu); 50 cặp trong số đó có một chiều `NoRel`, một chiều nhân quả (NOTES.md mục 11.4). Mỗi cặp như vậy chắc chắn có một mẫu sai, ảnh hưởng tối đa khoảng 50 FP/FN trên toàn tập.

7. **Khác biệt khi chạy trên T4 qua nhiều phiên.** [giả thuyết, ảnh hưởng nhỏ]
   - Batch 8 × tích luỹ 2 cho cùng số bước optimizer và cùng lịch learning rate như batch 16, nhưng sai số làm tròn fp16 khác.
   - Resume qua nhiều phiên (P4) giữ đúng optimizer, scheduler và epoch, nhưng Lightning không lưu trạng thái RNG. Vì vậy thứ tự xáo dữ liệu và dropout sau mỗi lần resume khác với khi chạy liền một mạch. Số phiên ghi trong run card.

8. **Chỉ chạy fold 0.** [bằng chứng]
   Paper báo trung bình 5 fold; nhóm chỉ chạy fold 0 (đề bài cho phép chạy một phần khi tài nguyên hạn chế; TV4 chốt không chạy fold 1–4). Độ lệch giữa các fold chưa biết, nên chênh lệch dưới khoảng ±2 F1 chưa đủ để kết luận.

9. **Mã gốc đọc ESC v1.5, nhóm reproduce trên v0.9.** [bằng chứng + giả thuyết]
   `data_preparer.py:131` và `data_reader.py:154-155` cứng đường dẫn `annotated_data/v1.5/` và `.tab` của v1.5. Số công bố trùng `params.log` (nguồn 1), mà log đó do chính mã này sinh ra, nên nhiều khả năng số công bố được đo trên v1.5 [giả thuyết]. Tuy vậy, thống kê cặp nhân quả trong paper (1.770 / 3.855) khớp v0.9 (mã cho 1.765 / 3.845 trên v0.9; 2.090 / 4.206 trên v1.5). Nhóm reproduce trên v0.9 theo tài liệu; DiffusECI trên v1.5 có trong benchmark manifest. So hai kết quả này sẽ cho thấy phiên bản dữ liệu ảnh hưởng bao nhiêu (lưu ý hai bên còn khác cách chia dữ liệu).

10. **Intra và Inter lấy từ lần chạy Intra+Inter.** [bằng chứng]
   Lần chạy `--intra` của mã dùng bộ siêu tham số riêng (`params.log:19-26`: 50 epoch, adaLN-Zero, depth 4) và tập mẫu riêng: có 655 cặp dương khác câu, không có cặp âm khác câu (NOTES.md mục 11.3). Lần chạy `--inter` cũng vậy (`params.log:10-17`, `num_labels=3`). Lọc theo `pair_type` từ lần chạy Intra+Inter cho mô hình học trên cả hai loại cặp cùng lúc, với một bộ siêu tham số. Vì vậy số Intra/Inter của nhóm không so trực tiếp được với 71.4 / 60.9.

## 4. Việc còn lại
- [x] TV4 xác nhận chọn v0.9 cho reproduce (NOTES.md mục 11.6).
- [x] Script xuất dự đoán từng cặp (kèm `pair_type`): `models/diffusECI/scripts/predict_pairs.py` (PR #5).
- [ ] Điền F1 test và phiên 4 từ `train.log` (`RESULT IN FOLD 0`) và `runs/diffusECI_repro_fold1.yaml`.
- [ ] Chạy `predict_pairs.py` trên test và dev của fold 0 bằng checkpoint tốt nhất, điền Intra / Inter và số `eval/eval.py`.
- [ ] Xác nhận backbone, phần cứng và **phiên bản ESC** trong paper (cần PDF; trang AAAI và bản trên NSF PAR đều không tải tự động được).
