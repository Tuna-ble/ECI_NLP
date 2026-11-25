# Baseline RoBERTa (`roberta_base`, W3-TV1-03)

Baseline PLM-base dùng **`roberta-base` và tắt diffusion**. Trong benchmark ESC v1.5, TV4 chốt cả DiffusECI và baseline cùng dùng `roberta-base`, chạy riêng đủ 5 fold trên manifest v1.0. Hai cấu hình dùng chung dữ liệu, cửa sổ ngữ cảnh, siêu tham số nền và độ đo để đối chiếu bật/tắt diffusion. Theo quyết định của TV4 ngày 19/11 và 23/11 (`models/diffusECI/NOTES.md` mục 11.1, 12): cấu hình `params.log` giữ nguyên, kể cả `encoder_lr` 3e-6 (ngày 19/11 chọn 5e-5 theo paper, nhưng DiffusECI-base fold 1 sập sau epoch 0 nên ngày 23/11 đổi về 3e-6, áp chung cho cả hai mô hình), batch 16 không tích luỹ, không dò lr riêng; baseline giữ nguyên batch, số epoch (35) và cách chọn checkpoint theo F1 dev của DiffusECI. Nếu G1 chọn base, baseline được trình bày là **ablation "RoBERTa" ở Table 3** của paper (P 39.3 / R 45.5 / F1 42.2, Intra+Inter, ESC v0.9); nếu G1 chọn large, trình bày là baseline PLM-base. Lần reproduce DiffusECI trên ESC v0.9 dùng `roberta-large`. Baseline lấy vector hai trigger từ lớp cuối encoder, nối lại và đưa qua MLP 2 lớp (`predictor`), dùng nhánh có sẵn trong `trainer.py` (train 200–202, val 231–233, test 292–294).

## Vì sao cần wrapper, không sửa upstream

- `trainer.py:33` gán cứng `self.use_diff = True`, nên `--use_diffusion` không có tác dụng.
- `on_train_epoch_start` (`trainer.py:138-142`) bật diffusion sau `--encoder_warm_up` epoch.
- `load_from_checkpoint` gọi lại `__init__`, nên bước test luôn đi nhánh diffusion.
- **Không thể chỉ xoá dòng 33:** `--use_diffusion` là `store_true`, mặc định `False` (`arguments.py:31`). Xoá dòng đó thì mọi lệnh DiffusECI hiện có (kể cả `run_fold.sh`) sẽ âm thầm thành baseline.

[no_diffusion.py](no_diffusion.py) vá `DiffusIEModel` trong bộ nhớ: giữ `use_diff = False` trong `__init__` (nên cả sau `load_from_checkpoint`) và ở mọi epoch, rồi chạy script được chỉ định trong cùng tiến trình. `upstream/` không đổi.

## Chạy

```
# setting manifest (benchmark) sau khi manifest v1.0 được đóng băng, một fold mỗi lần
BASELINE=roberta MANIFEST_DIR=data/manifest MANIFEST_FOLD=1 bash models/diffusECI/scripts/run_fold.sh intra_inter
# dự đoán từng cặp rồi sang giao ước mục 4
python models/diffusECI/scripts/predict_pairs.py --no-diffusion --manifest data/manifest --fold 1 --ckpt ... --out ...
python models/diffusECI/adapters/to_predictions.py --model-id roberta_base --manifest data/manifest --fold 1 \
    --input ... --out predictions/roberta_base/fold1.jsonl
```

Thư mục run có tiền tố `roberta_`. Khi `BASELINE=roberta`, `run_fold.sh` mặc định `MODEL=roberta-base` (đặt `MODEL` để đổi). Run card: `runs/roberta_base_fold<k>.yaml`.

## Kiểm tra

[test_no_diffusion.py](test_no_diffusion.py) chạy trên CPU với **`trainer.py` / `model.py` gốc** và một encoder RoBERTa 1 lớp (không tải mô hình). Cần các phiên bản pip của upstream: `pytorch-lightning 2.0.4`, `transformers 4.30.2`, `diffusers 0.18.2`, `einops`, `scikit-learn`.

| Lần chạy (3 epoch, `encoder_warm_up` 1) | Mạng diffusion được gọi | `use_diff` lúc train / val / test | Sau `load_from_checkpoint` |
|---|---:|---|---|
| Mã gốc (đối chứng) | 48 lần | False, True / False, True / True | True |
| Có `no_diffusion.install()` | **0** | False / False / False | False |

Test này bắt được một lỗi trong bản đầu của wrapper. Lightning lưu tham số khởi tạo theo chữ ký `__init__`, nên `__init__` thay thế phải nhận `params` như bản gốc; nếu không, checkpoint không nạp lại được.

## Tham số và chi phí

- **Số tham số** (đếm bằng cách dựng `DiffusIEModel` với cấu hình `roberta-base`): tổng 168.527.618 (Lightning sẽ báo số này), nhưng **thực dùng 125.827.586** = encoder 124.645.632 + `predictor` 1.181.954. Mạng diffusion (39,2 M) và `proj` (3,5 M) vẫn được khởi tạo nhưng không dùng và không có gradient. Run card ghi số thực dùng và ghi chú số của Lightning.
- **Chi phí GPU:** phép đo W2-TV1-02 trên Kaggle T4, manifest v0.2 fold 1, cho **15 phút 48 giây train + dev** trong một epoch và **1 phút 20 giây test**. Ngoại suy 35 epoch theo fold này tương đương **9,24 giờ/fold**. Mục 12 của [NOTES.md](../../diffusECI/NOTES.md#12-thời-gian-huấn-luyện-và-ngân-sách-gpu-cho-g1-w2-tv1-02) ghi nguồn và cách tính.
