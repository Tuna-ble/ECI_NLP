2. **Ba lớp khi train rồi gộp existence. [Đã đo — W3-TV2-07]** Đối chứng dùng nguyên pickle tác giả `data/database/exist/` (nhãn 0/1), `--no_of_classes 2`, giữ seed, fold, cấu hình README và chọn checkpoint theo dev.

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
