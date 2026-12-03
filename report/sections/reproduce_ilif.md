# Reproduce iLIF trên ESC v0.9 — W2-TV2-04, W3-TV2-07/06

Cập nhật 27/11/2026 — W3-TV2-06: **Existence 2 lớp và Direction 3 lớp đều đủ 5 fold × 30 epoch**, checkpoint chọn theo dev. Owner TV2, reviewer TV1. Kết quả và phân tích chọn epoch sinh từ evidence đã kiểm chứng ở mục 3; bằng chứng fold 1 lịch sử được giữ nguyên.

## 1. Mốc công bố và phạm vi đối chiếu

[Paper iLIF, ACL 2024](https://aclanthology.org/2024.acl-long.210.pdf) đã được đối chiếu trực tiếp: Table 1 báo hai thiết lập riêng: **Causality Direction 60,0 / 42,8 / 47,8%** và **Causality Existence 71,2 / 59,1 / 62,5%** (F1 Intra/Inter/Intra+Inter); §4.1 mô tả dev là hai topic cuối, CV trên 20 topic còn lại, phân biệt direction ba lớp với existence hai lớp trên ESC. Table 4 ghi dữ liệu sau tiền xử lý có **1.751/3.727** cặp dương intra/inter, khác số trước tiền xử lý **1.770/3.855**. Appendix A mô tả xử lý xung đột/chu trình; Appendix B đặt β=0.7, MLP dùng LeakyReLU và mọi mẫu dương ESC existence cùng hướng CAUSE. Các điểm này là mốc đối chiếu, không chứng minh mức ảnh hưởng lên F1 của từng thay đổi.

Run Direction dùng **bộ pickle mặc định ba lớp** và mã tác giả tại `d89b0267051183da52d59ac5bb8d2b3fa775c8eb`, sau đó gộp dự đoán độc lập theo quyết định sprint. Vì vậy đây là reproduce theo mã/dữ liệu gốc đã chọn, có khác biệt với cấu hình existence trong mô tả paper. Không mô tả kết quả này là tái lập nguyên vẹn mọi chi tiết Table 1.

W3-TV2-07 bổ sung đối chứng train nhị phân bằng bộ `exist/` gốc; kết quả đã đo và bảng cùng fold 1 nằm ở mục 5, nguồn 2. Các mục mô tả run ba lớp trước đó vẫn chỉ áp dụng cho run ba lớp.

## 2. Thiết lập của nhóm và nguồn kiểm chứng

| Hạng mục | Thiết lập / bằng chứng |
| --- | --- |
| Dữ liệu | ESC v0.9: mặc định 3 lớp cho Direction; bộ `exist/` gốc 2 lớp cho Existence |
| Hash input | [prepare_data.py](../../models/ilif/scripts/prepare_data.py), [PICKLE_INSPECTION.json](../../models/ilif/PICKLE_INSPECTION.json) |
| Kích thước | Pool 233 tài liệu, dev 25 tài liệu; tổng 258 tài liệu, 5.334 event |
| Nhãn | 0=NONE, 1=PRECONDITION, 2=nhãn khác trong code tạo pickle; giữ nguyên khi train |
| Dev | Topic 37 và 41; [process.py](../../models/ilif/upstream/features_pkl_process/process.py), dòng 74–77 |
| Fold | `KFold(5, shuffle=True, random_state=209)` trên 233 tài liệu; **không GroupKFold theo topic** |
| Fold 1 | 186 train / 47 test / 25 dev; xác nhận ID thực bằng `split_documents.json` của run |
| Encoder | `bert-base-uncased`; BERT chạy từng câu, không phải cắt toàn tài liệu còn 512 token |
| Training | 30 epoch theo README, seed 209, batch=1, AdamW, t_lr=2e-5, lr=1e-4, warm_up_ratio=0.1 |
| Graph / MLP | beta_intra=0.3, beta_inter=0.7 theo lệnh README; heads=4, threshold=2, w=0.6, max_iteration=9, min_iteration=2, dropout=0.4 |
| Loss | Focal loss, gamma=2.0; cấu hình/giá trị thực lưu trong run card |
| Chọn checkpoint | Dev F1 upstream cao nhất; hòa chọn epoch sau như `main.py:224`; không chọn bằng test |
| Resume | Last state model/optimizer/scheduler và RNG; giữ last và best weights; xem [REPRODUCE.md](../../models/ilif/REPRODUCE.md) |
| Môi trường đã ghi | Python 3.7.16, torch 1.13.1+cu117, PyG 2.1.0, CUDA 11.7; transformers 4.15.0 là pin của setup, không có pip freeze đầy đủ trong snapshot |
| Phạm vi | Sprint 3 bản 1.2 thay quyết định G1: Existence đủ 5 fold bắt buộc; Direction fold 2–5 tùy chọn, đã chạy |

Đếm nhãn đã có bằng chứng từ pickle: pool intra/inter dương 1.575/3.358, dev 176/369; tổng 1.751/3.727. Không đổi nhãn để ép khớp manifest XML; so candidate set/nhãn với manifest thuộc kiểm tra G1 của TV4. Việc số tổng khớp Table 4 không chứng minh từng cặp đều khớp XML hoặc bộ `exist/` tương đương với đổi nhãn của bộ mặc định.

## 3. Kết quả reproduce (F1, %)

### Causality Direction — train 3 lớp

| Nguồn / thiết lập | Intra | Inter | Intra+Inter |
| --- | ---: | ---: | ---: |
| Công bố, trung bình 5 fold | 60.00 | 42.80 | 47.80 |
| Fold 1 | 61.67 | 38.09 | 44.90 |
| Fold 2 | 46.62 | 35.74 | 39.04 |
| Fold 3 | 58.84 | 41.38 | 46.22 |
| Fold 4 | 56.10 | 37.99 | 43.32 |
| Fold 5 | 56.20 | 44.68 | 48.01 |
| Trung bình ± độ lệch chuẩn | 55.89 ± 5.06 | 39.58 ± 3.12 | 44.30 ± 3.05 |
| Trung bình − công bố (điểm F1) | -4.11 | -3.22 | -3.50 |

Lệnh sinh bảng: `python3 -m models.ilif.scripts.summarize_reproduce_folds`. Trung bình số học F1 từng fold như upstream `main.py:233–247`; độ lệch chuẩn tổng thể (`ddof=0`), không phải micro qua fold.

Nguồn: `runs/ilif_repro_fold<k>.yaml` và `runs/evidence/ilif_repro_fold<k>/`. Fold 2–5 là phần tùy chọn của W3-TV2-06, đã chạy đủ và kiểm chứng.

### Causality Existence — train 2 lớp trên bộ exist/

| Nguồn / thiết lập | Intra | Inter | Intra+Inter |
| --- | ---: | ---: | ---: |
| Công bố, trung bình 5 fold | 71.20 | 59.10 | 62.50 |
| Fold 1 | 72.88 | 53.86 | 59.26 |
| Fold 2 | 70.82 | 65.49 | 66.97 |
| Fold 3 | 71.45 | 63.27 | 65.71 |
| Fold 4 | 74.37 | 58.57 | 63.33 |
| Fold 5 | 69.59 | 55.74 | 59.40 |
| Trung bình ± độ lệch chuẩn | 71.82 ± 1.66 | 59.39 ± 4.40 | 62.94 ± 3.17 |
| Trung bình − công bố (điểm F1) | +0.62 | +0.29 | +0.44 |

Lệnh sinh bảng: `python3 -m models.ilif.scripts.summarize_reproduce_folds`. Trung bình số học F1 từng fold như upstream `main.py:233–247`; độ lệch chuẩn tổng thể (`ddof=0`), không phải micro qua fold.

Nguồn: `runs/ilif_repro_exist_fold<k>.yaml` và `runs/evidence/ilif_repro_exist_fold<k>/`. Cả 5 fold đủ 30 epoch, chọn theo dev; existence trùng metric upstream ở cả ba phạm vi. Run 3 lớp rồi gộp fold 1 (46.79% all) khác thiết lập, chỉ tham khảo.

### Chọn epoch — phân tích chẩn đoán

| Thiết lập | Fold | Epoch theo dev | Test all F1 tại epoch dev (%) | Epoch test tốt nhất | Test all F1 cao nhất (%) | Chênh (điểm F1) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existence 2 lớp | 1 | 23 | 59.26 | 27 | 60.17 | +0.91 |
| Existence 2 lớp | 2 | 18 | 66.97 | 25 | 68.10 | +1.13 |
| Existence 2 lớp | 3 | 28 | 65.71 | 26 | 65.92 | +0.21 |
| Existence 2 lớp | 4 | 19 | 63.33 | 28 | 64.56 | +1.23 |
| Existence 2 lớp | 5 | 8 | 59.40 | 11 | 62.28 | +2.88 |
| Direction 3 lớp | 1 | 22 | 44.90 | 15 | 45.71 | +0.82 |
| Direction 3 lớp | 2 | 6 | 39.04 | 21 | 48.53 | +9.49 |
| Direction 3 lớp | 3 | 8 | 46.22 | 28 | 50.77 | +4.56 |
| Direction 3 lớp | 4 | 5 | 43.32 | 28 | 47.81 | +4.49 |
| Direction 3 lớp | 5 | 18 | 48.01 | 18 | 48.01 | +0.00 |
| 3 lớp gộp — chỉ tham khảo | 1 | 22 | 46.79 | 16 | 47.57 | +0.78 |
| 3 lớp gộp — chỉ tham khảo | 2 | 6 | 39.77 | 16 | 50.51 | +10.74 |
| 3 lớp gộp — chỉ tham khảo | 3 | 8 | 48.71 | 28 | 53.11 | +4.40 |
| 3 lớp gộp — chỉ tham khảo | 4 | 5 | 47.18 | 28 | 51.89 | +4.72 |
| 3 lớp gộp — chỉ tham khảo | 5 | 18 | 48.85 | 9 | 48.88 | +0.04 |

Lệnh sinh bảng: `python3 -m models.ilif.scripts.summarize_reproduce_folds`. Nguồn: `epoch_metrics.json` nếu có, đối chiếu với từng `epochN.metrics.json` còn lưu; Direction fold 1 giữ file gộp lịch sử. Epoch test cao nhất chỉ để chẩn đoán; không chọn lại checkpoint hoặc dùng số này làm kết quả reproduce. Nếu hòa test, liệt kê epoch đầu tiên.

### Dev existence bổ sung cho G1 (epoch 22)

Log GPU chỉ lưu dev metric đã gộp theo chiều, không có raw dev predictions để suy ngược existence. Vì vậy đã nạp **best_epoch22.pt** và chạy dev bổ sung trên CPU, không train lại hoặc chọn checkpoint mới.

| Tập / nguồn, cùng checkpoint epoch 22 | Tài liệu / cặp / cặp dương | Intra F1 (%) | Inter F1 (%) | All P / R / F1 (%) |
| --- | --- | ---: | ---: | --- |
| Dev topic 37/41 — suy luận bổ sung CPU | 25 / 9.514 / 545 | **48.87** | **29.06** | 26.91 / 43.85 / **33.36** |
| Test KFold tài liệu — dự đoán gốc GPU | 47 / 10.319 / 850 | **64.00** | **39.76** | 48.67 / 45.06 / **46.79** |

Dev existence TP/FP/FN intra = **76/59/100**, inter = **163/590/206**, tổng = **239/649/306**. Metric nhạy chiều dev tính lại trên CPU là P/R/F1 **26.832018/43.669725/33.240223%**, khớp aggregate GPU gốc tới sai số float <1e-12; có một dự đoán dương sai chiều trên dev. Không có raw dev GPU để khẳng định hai thiết bị trùng từng cặp.

Môi trường bổ sung: Python 3.10.12, torch 1.13.1+cpu, transformers 4.30.2, PyG 2.1.0, 2 CPU threads. BERT-base dựng từ config lưu trong score, nạp strict toàn bộ weights, eval/no_grad. Hai lệnh cấp phát `.cuda()` trong `CGE.group` được chuyển sang input device **trong bộ nhớ**, giữ nguyên phép tính; test đối chiếu với hàm upstream đạt. Hash checkpoint khớp snapshot, cả 9.514 candidate/gold khớp pickle dev ghim; 12 hash source train không đổi. Đây là phép đo CPU bổ sung với khác biệt môi trường được ghi rõ, không phải raw dev GPU gốc.

[Raw dev predictions](../../runs/evidence/ilif_repro_fold1/dev_epoch22_cpu.jsonl), [score và cấu hình](../../runs/evidence/ilif_repro_fold1/dev_epoch22_cpu.score.json), [audit bổ sung](../../runs/evidence/ilif_repro_fold1/dev_epoch22_cpu.audit.json); lệnh tái tạo có trong README evidence.

Quan sát cho G1: existence all trên dev tách topic thấp hơn test KFold tài liệu khoảng **13.44 điểm F1** ở phép đo này. DiffusECI có hướng chia ngược lại: dev KFold khoảng 63.25% theo metric upstream, test topic 37/41 khoảng 40.41% existence ([báo cáo DiffusECI, nguồn 1](reproduce_diffusECI.md)). Hai run gợi ý cần kiểm soát topic leakage khi chốt split benchmark; chúng không phải ablation có kiểm soát. Khác dữ liệu/nhãn, độ đo và môi trường không cho phép quy toàn bộ chênh lệch cho split hoặc xếp hạng hai mô hình từ các số này.

Gộp độc lập `gold_bin=int(gold!=0)`, `pred_bin=int(pred!=0)`. Với lớp nhân quả, P=TP/(TP+FP), R=TP/(TP+FN), F1=2TP/(2TP+FP+FN); mẫu số 0 trả 0. Ví dụ gold=1,pred=2 là TP existence, còn `transfor3to2` đổi pred thành 0 và tạo FN. Cả hai số phải tính từ cùng raw predictions, không suy existence từ log P/R/F1 tổng hợp. Xem [EXISTENCE.md](../../models/ilif/EXISTENCE.md).

## 4. Bằng chứng cũ và giới hạn suy luận

[Smoke Tuần 1](../../runs/ilif_smoke_summary.md) xác nhận pipeline 1 epoch trên T4, test F1 upstream 28.270677%, train khoảng 3,07 phút, test khoảng 0,42 phút. Đây là run riêng, không điền vào bảng 30 epoch và không dùng để ngoại suy thời gian/VRAM/F1 của run mới. Run smoke dùng ZIP nên repo_commit=null; không gán commit hiện tại vào quá khứ.

Run Direction fold 1 lịch sử dùng **Tesla T4**, RAM khả dụng **12.67 GiB** (không phải peak RAM), **115.393.539 tham số** đều trainable, peak VRAM **7.88 GiB**. Bộ đếm thời gian được giữ qua resume: train **98.47 phút**, dev **14.72 phút**, test **15.63 phút**. `infer_min` là tổng mọi lượt test qua epoch, không phải latency một lượt best checkpoint; không so trực tiếp với thời gian suy luận một lượt của mô hình khác. Các số này không bao gồm toàn bộ upload/restore/gián đoạn và không phải tổng giờ Colab tiêu thụ.

Snapshot giữ hai session trong run card: epoch 1 tại `20643d3`, sau đó resume bằng `5dc08db` tới epoch 30. Card trong archive được chụp trước ACK/finally của worker nên session cuối chưa có ended_at/wall_seconds; không suy diễn tổng wall time hoặc exit code cuối từ trường còn thiếu này. Receipt epoch 30 xác nhận snapshot cuối đã được commit trên Drive.

## 5. Nguồn chênh lệch: bằng chứng và giả thuyết

1. **Số fold và seed. [Đã đo — W3-TV2-06]** Đủ 5 fold native KFold seed 209. Fold 1 Existence trừ trung bình 5 fold (Intra/Inter/All): +1.05 / -5.53 / -3.68 điểm F1. Đã đo biến thiên qua fold bằng bảng mục 3; chưa đo nhiều seed. Mỗi fold chạy riêng nên RNG khác CV tuần tự upstream; giữ nguyên giao thức, không sửa split.

2. **Thiết lập 3 lớp so với 2 lớp. [Đã đo — W3-TV2-07]** Đối chứng dùng nguyên pickle tác giả `data/database/exist/` (nhãn 0/1), `--no_of_classes 2`, giữ seed, fold, cấu hình README và chọn checkpoint theo dev.

| Thiết lập | Epoch chọn theo dev | Intra F1 (%) | Inter F1 (%) | Intra+Inter F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| Công bố Existence, trung bình 5 fold | — | 71.20 | 59.10 | 62.50 |
| 3 lớp rồi gộp, fold 1 | 22 | 64.00 | 39.76 | 46.79 |
| 2 lớp, bộ exist/, fold 1 | 23 | 72.88 | 53.86 | 59.26 |
| Chênh 2 lớp − 3 lớp (điểm F1) | — | +8.88 | +14.10 | +12.47 |
| Chênh 2 lớp − công bố (điểm F1) | — | +1.68 | -5.24 | -3.24 |

Split native KFold seed 209 trùng tài liệu và thứ tự fold 1 mặc định: 186 train / 47 test / 25 dev. So 70579 cặp không thứ tự: thêm 0, thiếu 0, khác nhãn nhị phân 0, khác loại cặp 0; 2867 cặp đảo thứ tự. Bộ exist/ giữ nguyên thứ tự cặp của tác giả, không sắp xếp lại đầu vào.

Đã kiểm đủ 30 epoch, 10319 cặp test mỗi epoch; gold/pred chỉ thuộc 0/1. Existence và metric upstream trùng trên cả ba phạm vi. Best dev F1 = 47.47%, test all P/R/F1 = 59.22/59.29/59.26%. Kết quả cho thấy khác thiết lập train 3 lớp rồi gộp và train trực tiếp bộ exist/ giải thích một phần chênh lệch trên fold 1. Đây là một fold, không phải trung bình 5 fold; khác số lớp và thứ tự đầu cặp thay đổi đồng thời, hai run chạy trên hai phiên/môi trường GPU, nên không quy toàn bộ mức tăng riêng cho số lớp.

Nguồn: [run card](../../runs/ilif_repro_exist_fold1.yaml), [scorer độc lập](../../runs/evidence/ilif_repro_exist_fold1/existence_verified.json), [audit](../../runs/evidence/ilif_repro_exist_fold1/audit.json), [split/cặp/nhãn](../../runs/evidence/ilif_repro_exist_fold1/preflight.json). Bảng và số trong mục này sinh bởi `models.ilif.scripts.summarize_reproduce_exist`; lệnh tái sinh nằm trong README evidence.

3. **Metric upstream phụ thuộc gold/chiều. [Đã kiểm code, unit test và raw test]** `utils.py:56–73` không gộp gold/pred độc lập. Unit test đối chiếu đủ 9 tổ hợp lớp. Trên checkpoint epoch 22, 20 cặp đúng existence nhưng sai chiều làm F1 all thay đổi từ 44.90% thành 46.79% khi gộp độc lập. Đây là khác cách tính, không phải bằng chứng mô hình học tốt hơn.

4. **Tiền xử lý. [Đã kiểm số tổng và 261 nhãn khác manifest tại G1/Sprint 3; tác động train chưa đo]** Thống kê pickle khớp số sau tiền xử lý, nên không lấy chênh 1.770→1.751 hoặc 3.855→3.727 làm bằng chứng nhóm dùng sai phiên bản dữ liệu. Pipeline XML→NPY không có trong snapshot. Đối chiếu toàn bộ cặp với manifest xác nhận 261 nhãn lệch (67 repo1/man0, 194 repo0/man1), không khác candidate set; danh sách từng cặp trong evidence Sprint 3 ở mục 7. Không kết luận coreference/DAG giải thích mọi cặp lệch chỉ từ số tổng.

5. **Cấu hình README so với mô tả phương pháp. [Đã kiểm khác biệt; ảnh hưởng chưa đo]** Lệnh README chọn beta_intra/inter=0.3/0.7; `CGE.py` truyền hai trọng số vào phép gộp, cần giữ đúng như run card. MLP trong `model.py` là ReLU. Các khác biệt với mốc nguồn ở mục 1 cần nêu khi giải thích; muốn đo ảnh hưởng phải có run đối chứng riêng, không sửa giữa run.

6. **Số vòng lặp và span. [Đã kiểm code; ảnh hưởng chưa đo]** `model.py` đặt `max_iteration=args.max_iteration+1`, rồi giới hạn theo số câu có event; không suy số vòng thực bằng tên cờ. Event span lấy từ pickle và BERT input từng câu được tiền xử lý max_length=105. Các trigger không liên tục có thể được biểu diễn khác XML; việc đổi tọa độ khi export cặp không sửa input train của reproduce. Chưa đo tác động tới lỗi/F1.

7. **Phiên bản thư viện/phần cứng. [Đã xác nhận môi trường được ghi; độ nhạy chưa đo]** Run card ghi Python 3.7.16, torch 1.13.1+cu117, PyG 2.1.0, CUDA 11.7 và T4. Snapshot không có pip freeze toàn bộ phụ thuộc. Chưa chạy đối chứng nhiều GPU/phiên bản nên không quy một mức chênh cụ thể cho phần cứng hoặc khẳng định toàn bộ môi trường giống máy tác giả.

8. **Checkpoint và resume. [Đã kiểm cơ chế CPU; có artifact GPU sau resume]** CPU test có dropout khớp từng tensor khi khôi phục model/optimizer/scheduler/RNG. Run T4 tiếp tục từ epoch 1 và có dự đoán/metrics đủ epoch 1–30; snapshot cuối chứa last và best. Không khẳng định run GPU resume trùng bit với một run liên tục khi chưa có đối chứng. Best weights đã được nạp strict để suy luận dev bổ sung trên CPU; chưa có lần inference GPU độc lập trong audit này.

Run ba lớp có hai cách chấm Direction và existence gộp; existence gộp chỉ là số tham khảo khác thiết lập, không dùng chênh lệch của nó với Existence công bố làm kết luận reproduce. W3-TV2-07 đã đo đối chứng bộ exist/ hai lớp trên cùng fold ở nguồn 2. Các nguyên nhân khác vẫn chưa có ablation để phân bổ phần chênh với paper; giữ các giả thuyết tách khỏi kết luận thực nghiệm.

## 6. Artifact đã nghiệm thu và tái kiểm

W3-TV2-06: run card `runs/ilif_repro_exist_fold<k>.yaml` và `runs/ilif_repro_fold<k>.yaml` (k=2..5); evidence tại `runs/evidence/` cùng stem. Mỗi thư mục có README với link snapshot/receipt, raw card, scorer, audit toàn bộ epoch, `epoch_metrics.json` và `SHA256SUMS`. Sinh lại bảng 5 fold và phân tích chọn epoch bằng `python3 -m models.ilif.scripts.summarize_reproduce_folds`. Phần dưới giữ bằng chứng Direction fold 1 lịch sử.

Thư mục chung hiện tại: [Drive tài khoản mới của TV2](https://drive.google.com/drive/folders/1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M?usp=sharing). [Run Direction fold 1 đã hoàn thành](https://drive.google.com/drive/folders/1tI9yBvOBjVsKNgOLnpxwuBupKDLAA0YW) dùng checkpoint v2 tại `checkpoints/ilif/fold1/repro_w2_seed209_durable_v2/`. Run cũ `repro_w2_seed209` chỉ là evidence gián đoạn.

- [Snapshot epoch 30](https://drive.google.com/file/d/1YYTHdxi1_hFd-3xL2uMecNWpwl1A47fH/view): **1.884.774.400 byte**, SHA256 `f57d0e84f23215f6cd64678af705b83d8ae612ce1fece2ebe54d8011b0639e79`; đã tải đủ, kiểm SHA256/MD5/size trước giải nén.
- [Receipt gốc](https://drive.google.com/file/d/12ntO3mGLn86FeyEcjZU4oe5YL6cZ0G2-/view), commit snapshot lúc `2026-11-18T06:41:13Z` (13:41 ngày 18/11, giờ Việt Nam).
- [Run card bàn giao](../../runs/ilif_repro_fold1.yaml); [dự đoán best](../../runs/evidence/ilif_repro_fold1/test_best.jsonl); [kết quả scorer](../../runs/evidence/ilif_repro_fold1/existence_verified.json); [audit độc lập](../../runs/evidence/ilif_repro_fold1/audit.json).
- [Evidence và lệnh tái kiểm](../../runs/evidence/ilif_repro_fold1/README.md): raw run card, split, 30 bảng metric, log nguyên bản và hash từng thành viên snapshot. Checkpoint binary giữ trên Drive.

Scorer CPU có thể chạy trực tiếp từ evidence trong Git:

   ```bash
   python -m models.ilif.scripts.score_reproduce runs/evidence/ilif_repro_fold1 \
     --output /tmp/ilif_existence_verified.json
   ```

Audit bổ sung đã đối chiếu cả 30 tập dự đoán với pickle mặc định được kiểm hash: không thiếu/thừa cặp, nhãn và loại intra/inter đúng từng cặp. Đã dựng lại split bằng đúng KFold seed 209, kiểm 12 hash source train, và xác nhận `test_best.jsonl` giống từng byte `test_epoch22.jsonl`. Epoch 22 là argmax dev F1 trên đủ 30 epoch, hòa chọn sau. Scorer độc lập khớp `metrics_best.json`, receipt và metric upstream ghi trong run.

Nhánh bàn giao `tv2/w2-ilif-report` đã tích hợp công cụ từ nhánh reproduce và main. Script audit chỉ đọc artifact trên CPU; không đổi source model/train hoặc scorer dùng trong run. Có AI hỗ trợ code, kiểm dữ liệu và báo cáo; TV2 thực thi run GPU. Điều kiện hoàn tất thực nghiệm đã được kiểm trước khi mở PR; việc review/merge vẫn thuộc reviewer.

## 7. Sprint 3 — bảng giả thuyết và đối chiếu giao ước (24/11/2026)

Bảng này giữ đối chiếu giao ước Sprint 3. Quyết định G1 về số fold đã được Sprint 3 bản 1.2 thay thế: reproduce v0.9 hiện đủ 5 fold cho cả hai thiết lập (mục 3); benchmark v1.5 và split topic báo riêng.

| Nguồn chênh lệch | Trạng thái kiểm chứng | Điều có thể kết luận |
| --- | --- | --- |
| Nhãn pickle so với XML ∪ .tab | Đã kiểm toàn bộ tập cặp | 70579 cặp khớp; 261 nhãn khác (repo1/man0=67, repo0/man1=194). Chưa đo tác động của sửa nhãn khi train. |
| KFold theo tài liệu so với split theo topic | Đã kiểm code và split; topic leakage là giả thuyết | Test KFold và dev topic là hai tập khác nhau; chưa có ablation kiểm soát độ khó topic. Không quy toàn bộ khoảng cách cho rò rỉ topic. |
| Existence độc lập so với transfor3to2 | Đã kiểm raw predictions và scorer | Cùng epoch 22: existence 46,79%, metric nhạy chiều 44,90%. Đây là đổi cách chấm, không phải train mới. |
| Số fold reproduce | Đã đo 5 fold — W3-TV2-06 | Trung bình ± độ lệch chuẩn và fold 1 so với trung bình ở mục 3/5; chưa đo biến thiên nhiều seed. |
| Seed 209 và resume | Đã kiểm cấu hình và checkpoint/RNG; độ nhạy chưa đo | Không có run đối chứng nhiều seed hoặc GPU chạy liền để định lượng ảnh hưởng. |
| Phần cứng và thư viện | Đã ghi T4, Python/torch/PyG trong run card; thiếu pip freeze đầy đủ | Chưa chứng minh môi trường giống toàn bộ máy tác giả và chưa đo ảnh hưởng của thiết bị/phiên bản. |

Nguồn: `runs/evidence/ilif_manifest_preflight/v09_check.json` được sinh bởi `check_manifest.py` từ features mới và bản export pickle W2 đã kiểm hash; `data/checks/report.md`; raw/metrics/split của reproduce ở mục 6. Bảng giả thuyết không bổ sung số đo GPU mới.

### Adapter đầu ra W3-TV2-01

`predictions/ilif/fold1.jsonl` trong evidence reproduce (không phải benchmark) có đủ 10319 cặp / 47 tài liệu theo split gốc. `pred = int(raw_pred != 0)`, score=null vì raw W2 không lưu xác suất. Ánh xạ node → XML event dùng WordPiece/token spans của pickle đã kiểm hash và cùng quy tắc W2; không đoán ID.

Gold pickle khác gold manifest v0.9 ở 110 cặp test. Vì vậy validator/scorer chung chạy trên **bản sao tạm** lấy test docs từ split gốc và nhãn từ export pickle độc lập; không sửa manifest đóng băng hoặc eval/. File qua validate với 0 lỗi, 0 cảnh báo. F1 intra/inter/all bằng gold pickle: **64.0 / 39.76 / 46.79%**, khớp merge_labels.py; cùng dự đoán nếu dùng gold manifest là **64.71 / 41.47 / 48.2%**, chỉ là đối chiếu nhãn, không thay kết quả reproduce.

Lệnh tái kiểm: `python -m models.ilif.scripts.score_contract_reproduce --predictions runs/evidence/ilif_repro_fold1/predictions/ilif/fold1.jsonl --out /tmp/ilif_contract_eval.json`. Báo cáo đầy đủ: `runs/evidence/ilif_repro_fold1/predictions/contract_eval.json`. TV4 đã chạy lại scorer và xác nhận khớp từng trường tại review PR #30. Kiểm bổ sung exact key/gold xác nhận đúng 110 cặp test thuộc tập 261 cặp đã biết: `runs/evidence/ilif_manifest_preflight/repro_gold_crosscheck.json`. Báo cáo eval_crosscheck.md chung vẫn do TV4 phụ trách.

## 8. Benchmark v1.5 đã nghiệm thu — 25/11/2026

Đủ 5 fold, seed 209 / 30 epoch, split topic cố định, dev 37/41, head existence
hai lớp. F1 micro intra/inter/all = **48.45/29.22/34.43%** trên 57702 cặp test;
không thiếu cặp, score không null, validator 0 lỗi/0 cảnh báo. Best epoch theo
fold là 14/15/18/10/15. Số từng fold, TP/FP/FN, thời gian và tài nguyên:
[ilif_manifest.md](../tables/ilif_manifest.md),
[ilif_resources.md](../tables/ilif_resources.md).

Đã xác minh SHA256/MD5/size toàn bộ archive epoch 30, source hashes tại commit
thực tế, provenance/split, raw dev/test metrics, raw probabilities → contract và
subset trích từ fold 1. Card nguyên byte và logs: `runs/evidence/ilif_manifest/`;
run card ở `runs/ilif_fold*.yaml` có link checkpoint Drive. Fold 2 chuyển nền tảng
Colab → Kaggle trên cùng tên GPU T4; không có ablation liên tục/khác GPU/nhiều seed.

Đây là benchmark ESC v1.5/topic split/head hai lớp, không phải lần reproduce
v0.9/KFold theo tài liệu/head ba lớp. Không lấy chênh lệch giữa hai kết quả làm
ước lượng riêng tác động của nhãn, split, số lớp hay môi trường. Các giả thuyết
ở mục 7 giữ trạng thái chưa định lượng khi chưa có đối chứng kiểm soát.
