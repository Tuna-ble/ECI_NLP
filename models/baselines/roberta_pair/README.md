# Baseline RoBERTa (`roberta_base`, W3-TV1-03)

Baseline này là **DiffusECI bỏ diffusion**, backbone **`roberta-base`** (TV4 chốt 2026-11-16). Báo cáo trình bày nó là **baseline PLM-base, không gọi là ablation** của DiffusECI, vì lần chạy DiffusECI dùng `roberta-large`. Mốc tham khảo gần nhất là ablation "RoBERTa" của paper (Table 3: P 39.3 / R 45.5 / F1 42.2, Intra+Inter, ESC v0.9), nhiều khả năng cũng dùng base. Mô hình lấy vector của hai trigger ở lớp cuối encoder, nối lại, rồi cho qua MLP 2 lớp (`predictor`) như DiffusECI. Nó dùng **chính nhánh không diffusion có sẵn trong mã gốc** (`trainer.py:200-202` train, `231-233` val, `292-294` test). Dữ liệu, cửa sổ ngữ cảnh, siêu tham số và độ đo đều giống DiffusECI; khác biệt là khối diffusion và backbone (base so với large).

## Vì sao cần wrapper, không sửa upstream

- `trainer.py:33` gán cứng `self.use_diff = True`, nên `--use_diffusion` không có tác dụng.
- `on_train_epoch_start` (`trainer.py:138-142`) bật diffusion sau `--encoder_warm_up` epoch.
- `load_from_checkpoint` gọi lại `__init__`, nên bước test luôn đi nhánh diffusion.
- **Không thể chỉ xoá dòng 33:** `--use_diffusion` là `store_true`, mặc định `False` (`arguments.py:31`). Xoá dòng đó thì mọi lệnh DiffusECI hiện có (kể cả `run_fold.sh`) sẽ âm thầm thành baseline.

[no_diffusion.py](no_diffusion.py) vá `DiffusIEModel` trong bộ nhớ: giữ `use_diff = False` trong `__init__` (nên cả sau `load_from_checkpoint`) và ở mọi epoch, rồi chạy script được chỉ định trong cùng tiến trình. `upstream/` không đổi.

## Chạy

```
# setting manifest (benchmark), một fold mỗi lần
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
- **Chi phí GPU:** chưa đo. Mỗi bước train bỏ được encoder cho câu nhãn và mạng diffusion, và val/test không còn lấy mẫu DDIM 100 bước (khoảng 13 phút/epoch với DiffusECI). Encoder base cũng nhỏ hơn large khoảng 3 lần. Vì vậy baseline sẽ nhanh hơn nhiều so với DiffusECI (khoảng 62 phút/epoch trên T4); cần đo ở lần chạy đầu để TV4 lập ngân sách 5 fold.
