# Reproduce DiffusECI trên ESC v0.9 (nháp, W2-TV1-03)

> Trạng thái: **nháp**. Phần khung và các nguồn chênh lệch đã có bằng chứng trong mã. Số của nhóm (TODO) điền khi chạy xong fold 0 (W2-TV1-01).
> Mọi tham chiếu `file:dòng` tính trong `models/diffusECI/upstream/` (commit gốc `0330e28`), trừ khi ghi khác.

## 1. Thiết lập

| Mục | Paper (Man et al., AAAI 2024) | Nhóm reproduce |
|---|---|---|
| Dữ liệu | ESC v0.9 theo tài liệu nhóm; **mã gốc đọc v1.5** (nguồn 9) | ESC v0.9, `tommasoc80/EventStoryLine@46edefe` (đề xuất của TV1, chờ TV4 xác nhận) |
| Mã | — | `hieum98/DisfusECI@0330e28` + patch P1–P4 (`models/diffusECI/CHANGES.md`) |
| Backbone | TODO(verify): đọc mục implementation details của paper | `roberta-large` (`arguments.py:24`, `params.log:13`) |
| Siêu tham số | — | khối tương ứng trong `params.log` (`scripts/run_fold.sh`) |
| Batch | 16 (`params.log:13`) | 8 × tích luỹ gradient 2 = 16 hiệu dụng (batch 16 hết VRAM trên T4) |
| Chia dữ liệu | theo mã: test là topic 37/41, dev là KFold(5) theo tài liệu, seed 1741 | như mã, sau P3 (thứ tự file đã sắp xếp) |
| Số fold | `params.log`: `n_fold=5` | fold 0 (bắt buộc); fold 1–4 chạy khi có GPU |
| Phần cứng | TODO(verify) | 1 × T4 16 GB (Kaggle/Colab), fp16 mixed precision |
| Độ đo | F1 lớp nhân quả | (a) số repo tự in, chỉ để đối chiếu; (b) `eval/eval.py` từ file dự đoán |

## 2. Kết quả (F1, %)

| Cấu hình | Paper | `params.log` | Nhóm — fold 0, dev | Nhóm — fold 0, test (37/41) | Chênh lệch |
|---|---:|---:|---:|---:|---:|
| Intra | 71.4 | 71.41 (`:23`) | TODO | TODO | TODO |
| Inter | 60.9 | 60.79 (`:14`) | TODO | TODO | TODO |
| Intra+Inter | 63.5 | 63.57 (`:32`) | TODO | TODO | TODO |

Ghi chú:
- Intra, Inter, Intra+Inter là **ba lần chạy riêng** (`--intra`, `--inter`, `--intra --inter`), mỗi lần một khối siêu tham số. Số liệu không tách ra từ một lần chạy. Nếu TV4 chốt chỉ chạy Intra+Inter vì giới hạn GPU, hai dòng còn lại sẽ tính bằng `eval/eval.py` theo `pair_type` trên dự đoán của lần chạy đó, và bảng sẽ ghi rõ điều này.
- Smoke test 1 epoch (`runs/diffusECI_smoke.yaml`) có F1 test 30,5 (số của repo). Chỉ dùng để kiểm tra pipeline, không đưa vào bảng.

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
   Paper báo trung bình 5 fold; nhóm bắt buộc chạy fold 0 (đề bài cho phép chạy một phần khi tài nguyên hạn chế). Độ lệch giữa các fold chưa biết, nên chênh lệch dưới khoảng ±2 F1 chưa đủ để kết luận.

9. **Mã gốc đọc ESC v1.5, nhóm reproduce trên v0.9.** [bằng chứng + giả thuyết]
   `data_preparer.py:131` và `data_reader.py:154-155` cứng đường dẫn `annotated_data/v1.5/` và `.tab` của v1.5. Số công bố trùng `params.log` (nguồn 1), mà log đó do chính mã này sinh ra, nên nhiều khả năng số công bố được đo trên v1.5 [giả thuyết]. Tuy vậy, thống kê cặp nhân quả trong paper (1.770 / 3.855) khớp v0.9 (mã cho 1.765 / 3.845 trên v0.9; 2.090 / 4.206 trên v1.5). Nhóm reproduce trên v0.9 theo tài liệu; DiffusECI trên v1.5 có trong benchmark manifest. So hai kết quả này sẽ cho thấy phiên bản dữ liệu ảnh hưởng bao nhiêu (lưu ý hai bên còn khác cách chia dữ liệu).

## 4. Việc còn lại
- [ ] Điền bảng mục 2 từ `runs/diffusECI_repro_fold1.yaml` và `train.log` của fold 0.
- [ ] Xác nhận backbone, phần cứng và **phiên bản ESC** trong paper (cần PDF; trang AAAI chặn tải tự động).
- [ ] TV4 xác nhận chọn v0.9 cho reproduce (NOTES.md mục 11.5).
- [ ] Nếu chạy thêm fold 1–4: thêm cột trung bình 5 fold, ghi rõ fold 0 so với trung bình.
