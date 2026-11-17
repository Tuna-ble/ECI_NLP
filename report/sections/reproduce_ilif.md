# Reproduce iLIF trên ESC v0.9 — W2-TV2-04

Trạng thái ngày 18/11/2026: **nháp phần giao thức và giải thích; chờ kết quả W2-TV2-01/03**. Chưa nhận artifact xác nhận fold 1 đủ 30 epoch; dấu “—” là chưa có số được nghiệm thu, không phải F1=0. Không mở PR cho tới khi thực nghiệm hoàn thành và kiểm chứng. Owner TV2, reviewer TV1.

## 1. Mốc công bố và phạm vi đối chiếu

[Paper iLIF, ACL 2024](https://aclanthology.org/2024.acl-long.210.pdf) đã được đối chiếu trực tiếp: Table 1 báo existence F1 Intra/Inter/All **71.2/59.1/62.5%**; §4.1 mô tả dev là hai topic cuối, CV trên 20 topic còn lại, phân biệt direction ba lớp với existence hai lớp trên ESC. Table 4 ghi dữ liệu sau tiền xử lý có **1.751/3.727** cặp dương intra/inter, khác số trước tiền xử lý **1.770/3.855**. Appendix A mô tả xử lý xung đột/chu trình; Appendix B đặt β=0.7, MLP dùng LeakyReLU và mọi mẫu dương ESC existence cùng hướng CAUSE. Các điểm này là mốc đối chiếu, không chứng minh mức ảnh hưởng lên F1 của từng thay đổi.

Nhóm chạy **bộ pickle mặc định ba lớp** và mã tác giả tại `d89b0267051183da52d59ac5bb8d2b3fa775c8eb`, sau đó gộp dự đoán độc lập theo quyết định sprint. Vì vậy đây là reproduce theo mã/dữ liệu gốc đã chọn, có khác biệt với cấu hình existence trong mô tả paper. Không mô tả kết quả này là tái lập nguyên vẹn mọi chi tiết Table 1.

## 2. Thiết lập của nhóm và nguồn kiểm chứng

| Hạng mục | Thiết lập / bằng chứng |
| --- | --- |
| Dữ liệu | ESC v0.9, pickle mặc định tác giả; không dùng `exist/` thay thế |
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
| Môi trường mục tiêu | Python 3.7, torch 1.13.1+cu117, transformers 4.15.0, PyG 2.1.0; môi trường thực lấy từ run card/log |
| Phạm vi | Fold 1 bắt buộc; fold 2–5 chỉ chạy nếu GPU rảnh, không mặc định đã chạy |

Đếm nhãn đã có bằng chứng từ pickle: pool intra/inter dương 1.575/3.358, dev 176/369; tổng 1.751/3.727. Không đổi nhãn để ép khớp manifest XML; so candidate set/nhãn với manifest thuộc kiểm tra G1 của TV4. Việc số tổng khớp Table 4 không chứng minh từng cặp đều khớp XML hoặc bộ `exist/` tương đương với đổi nhãn của bộ mặc định.

## 3. Kết quả reproduce (F1, %)

| Nguồn / thiết lập | Intra | Inter | Intra+Inter |
| --- | ---: | ---: | ---: |
| Công bố, existence, 5-fold CV | 71.2 | 59.1 | 62.5 |
| Nhóm, existence hậu kiểm, fold 1 | — | — | — |
| Nhóm trừ công bố, điểm F1 | — | — | — |

Số nhóm phải lấy từ **test của checkpoint chọn trên dev**, sau khi run đủ 30 epoch. Chênh lệch tính bằng `100 * F1_test_nhóm - F1_paper`, không dùng F1 dev hoặc số upstream nhạy chiều thay vào dòng existence. Công bố là 5 fold; kết quả một fold không đủ đo độ biến thiên giữa fold hay kết luận mô hình tốt/kém hơn từ một chênh lệch nhỏ. Cách tổng hợp upstream là trung bình metric từng fold (`main.py:233–257`); không gọi một fold là micro-average qua 5 fold.

| Cùng checkpoint fold 1 | Intra P/R/F1 (%) | Inter P/R/F1 (%) | All P/R/F1 (%) |
| --- | --- | --- | --- |
| Existence độc lập — số chính | — / — / — | — / — / — | — / — / — |
| Upstream nhạy chiều — số đối chiếu | — / — / — | — / — / — | — / — / — |

Gộp độc lập `gold_bin=int(gold!=0)`, `pred_bin=int(pred!=0)`. Với lớp nhân quả, P=TP/(TP+FP), R=TP/(TP+FN), F1=2TP/(2TP+FP+FN); mẫu số 0 trả 0. Ví dụ gold=1,pred=2 là TP existence, còn `transfor3to2` đổi pred thành 0 và tạo FN. Cả hai số phải tính từ cùng raw predictions, không suy existence từ log P/R/F1 tổng hợp. Xem [EXISTENCE.md](../../models/ilif/EXISTENCE.md).

## 4. Bằng chứng cũ và giới hạn suy luận

[Smoke Tuần 1](../../runs/ilif_smoke_summary.md) xác nhận pipeline 1 epoch trên T4, test F1 upstream 28.270677%, train khoảng 3,07 phút, test khoảng 0,42 phút. Đây là run riêng, không điền vào bảng 30 epoch và không dùng để ngoại suy thời gian/VRAM/F1 của run mới. Run smoke dùng ZIP nên repo_commit=null; không gán commit hiện tại vào quá khứ.

Kết quả tài nguyên reproduce (GPU, RAM, params, peak VRAM, train/test/dev time, số phiên resume) đang chờ run card thật. `infer_min` của runner mới là tổng mọi lượt test qua epoch, không phải latency của một lượt best checkpoint. Không so trực tiếp tổng này với thời gian suy luận một lượt của mô hình khác.

## 5. Nguồn chênh lệch: bằng chứng và giả thuyết

1. **Số fold và seed. [Đã kiểm giao thức; ảnh hưởng chưa đo]** Mã gốc chia KFold theo tài liệu và nhóm chọn seed 209 như README. Nhóm chỉ bắt buộc một fold; chưa có nhiều seed/fold để định lượng bất định. Không tự đổi split sang theo topic cho bước reproduce.

2. **Ba lớp khi train rồi gộp existence. [Đã kiểm khác thiết lập; ảnh hưởng chưa đo]** Nhóm giữ bộ mặc định ba lớp theo sprint. Kết quả hậu kiểm không tự động tương đương một lần train nhị phân. Không dùng việc phát hiện khác biệt để thay cấu hình của run đang chạy; ghi rõ khi đặt cạnh mốc công bố.

3. **Metric upstream phụ thuộc gold/chiều. [Đã kiểm code và unit test; chênh thực chưa đo]** `utils.py:56–73` không gộp gold/pred độc lập. Unit test đối chiếu đủ 9 tổ hợp lớp. Nếu có dự đoán đúng existence nhưng sai chiều, số chính và số upstream sẽ khác; mức chênh phải đợi raw test. Đây là khác cách tính, không phải bằng chứng mô hình học tốt hơn.

4. **Tiền xử lý. [Đã kiểm số tổng; khác biệt từng cặp chưa kiểm hết]** Thống kê pickle khớp số sau tiền xử lý, nên không lấy chênh 1.770→1.751 hoặc 3.855→3.727 làm bằng chứng nhóm dùng sai phiên bản dữ liệu. Pipeline XML→NPY không có trong snapshot; nguyên nhân một cặp cụ thể khác manifest cần kiểm từng tài liệu. Không kết luận coreference/DAG giải thích mọi cặp lệch chỉ từ số tổng.

5. **Cấu hình README so với mô tả phương pháp. [Đã kiểm khác biệt; ảnh hưởng chưa đo]** Lệnh README chọn beta_intra/inter=0.3/0.7; `CGE.py` truyền hai trọng số vào phép gộp, cần giữ đúng như run card. MLP trong `model.py` là ReLU. Các khác biệt với mốc nguồn ở mục 1 cần nêu khi giải thích; muốn đo ảnh hưởng phải có run đối chứng riêng, không sửa giữa run.

6. **Số vòng lặp và span. [Đã kiểm code; ảnh hưởng chưa đo]** `model.py` đặt `max_iteration=args.max_iteration+1`, rồi giới hạn theo số câu có event; không suy số vòng thực bằng tên cờ. Event span lấy từ pickle và BERT input từng câu được tiền xử lý max_length=105. Các trigger không liên tục có thể được biểu diễn khác XML; việc đổi tọa độ khi export cặp không sửa input train của reproduce. Chưa đo tác động tới lỗi/F1.

7. **Phiên bản thư viện/phần cứng. [Mục tiêu đã ghi; độ nhạy chưa đo]** Dùng env ghim và T4, nhưng môi trường thực của run mới vẫn phải xác nhận từ artifact. Smoke thành công không chứng minh mọi kernel, thứ tự float hoặc F1 giống máy tác giả. Chưa chạy đối chứng nhiều GPU/phiên bản nên không quy một mức chênh cụ thể cho phần cứng.

8. **Checkpoint và resume. [Đã kiểm cơ chế CPU; GPU cần nghiệm thu]** CPU test có dropout khớp từng tensor khi khôi phục model/optimizer/scheduler/RNG. Còn cần log run T4 chứng minh tiếp tục đúng epoch; epoch bị ngắt trước checkpoint sẽ chạy lại. Không khẳng định run GPU resume trùng bit với một run liên tục khi chưa có đối chứng.

Chưa có chênh lệch F1 thực để phân bổ cho các nguyên nhân trên. Giữ các giả thuyết tách khỏi kết luận thực nghiệm, kể cả khi số nhóm sau này gần số công bố.

## 6. Hoàn tất khi nhận kết quả Drive

Thư mục chung hiện tại: [Drive tài khoản mới của TV2](https://drive.google.com/drive/folders/1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M?usp=sharing), theo người dùng cập nhật 18/11/2026. Run hiện dùng checkpoint v2: `checkpoints/ilif/fold1/repro_w2_seed209_durable_v2/`; snapshot/receipt cần được xác minh trước khi nhập số cuối. Run cũ `repro_w2_seed209` chỉ là evidence gián đoạn, không thay link artifact lịch sử bằng root mới.

1. Tải `ilif_repro_fold1.yaml`, `split_documents.json`, `test_best.jsonl`, `metrics_best.json`, log và thông tin checkpoint. Kiểm status=completed, completed_epoch=epochs=30; hash source/data, ID fold/split và best epoch nhất quán.
2. Chạy scorer CPU tại root repo:

   ```bash
   python -m models.ilif.scripts.score_reproduce /path/to/run \
     --output /path/to/run/existence_verified.json
   ```

3. Kiểm độ phủ cặp từ pickle, đối chiếu hai metric cùng epoch; ghi SHA256 và link run/file cụ thể. Scorer kiểm trùng cặp/epoch/split nhưng không tự chứng minh độ phủ từng cặp chỉ bằng danh sách tài liệu.
4. Điền cả hai bảng và chênh lệch; nhập run card thật vào `runs/ilif_repro_fold1.yaml`, lưu evidence nhỏ trong Git, checkpoint/dữ liệu lớn ở Drive. Mọi số % lấy từ metric chưa làm tròn rồi hiển thị hai chữ số thập phân.
5. Cập nhật các giả thuyết đã/chưa kiểm chứng và giới hạn một fold; chỉ khi có số existence thật mới đạt điều kiện W2-TV2-04. Khi đó mới mở PR theo quy tắc người dùng.

Nhánh báo cáo `tv2/w2-ilif-report` tạo từ `tv2/w2-ilif-repro@02c6987` vì phụ thuộc công cụ chưa merge. Chỉ bổ sung tài liệu, không đổi source train đang chạy. Có AI hỗ trợ soạn nháp và đối chiếu nguồn; người phụ trách cần xác nhận bản cuối từ artifact thật.
