# Thay đổi so với upstream

Mỗi thay đổi trong `upstream/` là một commit riêng `patch(diffusECI): ...`. Gốc: `0330e28` (xem `SOURCE.md`).

## P1 — Đường dẫn ESC và trankit lấy từ biến môi trường

**File:** `diffus_ie/data_modules/data_reader.py`, `diffus_ie/data_modules/data_preparer.py`

| Trước | Sau |
|---|---|
| `corpus_dir` cứng `/home/daclai/.../annotated_data/v1.5/` (`data_preparer.py:131`, `data_reader.py:154`) | `_esc_dir()`: đọc `ESC_DIR`, mặc định giữ đường dẫn cũ, tự thêm `/` cuối |
| Tạo trankit `Pipeline` khi import, tải 5 ngôn ngữ, `cache_dir` cứng (`data_reader.py:12-16`) | `_get_pipeline(lang)`: tạo khi cần lần đầu, chỉ tải ngôn ngữ được dùng, `cache_dir` = `TRANKIT_CACHE` (mặc định `./cache/trankit`) |
| `p.posdep(...)` cho ESL và Causal-TB | `_posdep_tokens(...)`: nếu `DIFFUSECI_SKIP_TRANKIT=1` thì trả token giả (`upos='_'`, `head=0`, `deprel='_'`) |
| MECI: `p.set_active(lang)` | `p = _get_pipeline(lang)` (hành vi như cũ) |

**Lý do:** chạy được trên Colab với ESC v0.9 hoặc v1.5 mà không sửa code; tránh lỗi trankit (issue hieum98/DisfusECI#2) và tránh tải 4 ngôn ngữ không dùng.

**Ảnh hưởng tới kết quả:** không có.
- `heads/deps/pos` không được đọc ở bất kỳ đâu sau bước parse (grep, xem `NOTES.md` mục 10).
- Đã kiểm: reader sau patch (`DIFFUSECI_SKIP_TRANKIT=1`) trên ESC v0.9 cho đúng số cặp như script mô phỏng độc lập `scripts/esc_pair_stats.py`, ở cả 3 chế độ:

| Chế độ | Ví dụ | Dương cùng câu | Dương khác câu | Âm |
|---|---|---|---|---|
| `--intra --inter` | 70.634 | 1.765 | 3.845 | 65.024 |
| `--intra` | 11.002 | 1.588 | 655 | 8.759 |
| `--inter` | 61.995 | 1.763 | 3.839 | 56.393 |

**Lưu ý:** cache JSON (`<ESC_DIR>/cache/{inter}_{intra}/`) tạo ra khi bỏ trankit sẽ có POS/dep giả. Không trộn cache này với cache tạo bằng trankit thật (không ảnh hưởng huấn luyện, chỉ để file nhất quán).

## P2 — Giải phóng RAM trước khi test

**File:** `main.py` (nhánh `--training --testing`)

| Trước | Sau |
|---|---|
| `ModelCheckpoint` lưu cả trạng thái optimizer (khoảng 5 GB/file) | `save_weights_only=True` (chỉ trọng số) |
| Sau `trainer.fit`, nạp ngay checkpoint tốt nhất lên CPU rồi test bằng `trainer` cũ | `del trainer, model` + `gc.collect()` + `torch.cuda.empty_cache()`, rồi nạp checkpoint và test bằng một `Trainer` mới (cùng `devices`, `precision`, logger) |

**Lý do:** smoke test 2026-11-13 (Colab T4, RAM 12,7 GB) train xong epoch 0 nhưng bị kill (`exit_status 137`) ngay khi chuyển sang test. Hết `fit`, Lightning chuyển mô hình (433M tham số) và trạng thái Adam về RAM CPU; nạp thêm checkpoint đầy đủ và dựng mô hình mới thì vượt RAM.

**Bản sửa lần 2 (sau smoke test thứ hai, vẫn `Killed`):** `del` không giải phóng gì vì `dm.trainer` vẫn trỏ tới trainer (và trainer giữ mô hình + optimizer). Thêm: xoá `opt.state` của mọi optimizer, đặt `dm.trainer = None`, `model.cpu()`, rồi mới `del`. `run_esl.sh` ghi RAM mỗi 10 giây (`ram_mem.csv`, `peak_ram_mib`) để kiểm tra.

**Ảnh hưởng tới kết quả:** không có. Vẫn test đúng checkpoint có F1 dev tốt nhất, cùng dữ liệu và cùng cách tính metric. Checkpoint không còn trạng thái optimizer nên không dùng để train tiếp được (resume sẽ dùng file riêng).

## P3 — Chia fold cố định trên mọi máy

**File:** `diffus_ie/data_modules/data_preparer.py`

| Trước | Sau |
|---|---|
| Thứ tự tài liệu = thứ tự `os.listdir` (topic, rồi file) | `sorted(...)` cho cả hai |
| Không in gì về cách chia | In `[ESL split] fold k: train N docs, dev M docs, dev_md5 ...` (md5 của danh sách doc_id dev) |

**Lý do:** `random.shuffle(_train)` + `KFold` chạy trên danh sách theo thứ tự `os.listdir`. Thứ tự này không cố định (ext4 trả theo hash, khác giữa các máy). Hai lần smoke test trên hai máy Colab, cùng seed 1741, cho 6.161 và 6.086 bước/epoch, tức tập train khác nhau. Không sửa thì resume qua phiên, chạy 5 fold trên nhiều tài khoản, hay so sánh giữa các lần chạy đều sai.

**Ảnh hưởng tới kết quả:** cách chia fold khác cách chia trên máy tác giả, nhưng cách chia đó vốn không tái lập được. Tập test (topic 37/41), số fold, seed, quy tắc chia không đổi. Ghi trong run card và phần giải thích chênh lệch.

**Kiểm tra:** mọi lần chạy cùng phiên bản ESC phải in cùng `dev_md5` cho cùng fold. Cache token hoá đổi tên thành `<data>_<model>_splitP3` để không dùng lại cache của cách chia cũ.

## P4 — Resume qua nhiều phiên

**File:** `main.py`, `diffus_ie/models/trainer.py`

| Thêm | Tác dụng |
|---|---|
| `ModelCheckpoint(save_last=True, save_top_k=0)` | sau mỗi epoch lưu `fold_<k>/last.ckpt` đầy đủ (trọng số, optimizer, scheduler, epoch) — khoảng 5 GB |
| `trainer.fit(..., ckpt_path=last.ckpt nếu có)` | chạy lại cùng thư mục run thì train tiếp từ epoch đã xong; nếu đã đủ epoch thì chỉ test |
| Callback `EpochTimeBudget` + env `DIFFUSECI_TIME_BUDGET_MIN` | dừng ở ranh giới epoch khi epoch kế tiếp không kịp trong ngân sách; bỏ test, thoát mã `3` |
| `on_save_checkpoint` / `on_load_checkpoint` trong `DiffusIEModel` | giữ `val_result` (P/R/F1 dev tốt nhất) qua các phiên |

**Lý do:** 1 fold intra_inter khoảng 35–38 giờ trên T4; một phiên Colab/Kaggle tối đa 12 giờ.

**Ảnh hưởng tới kết quả:** lịch learning rate, epoch, warm-up, checkpoint tốt nhất được khôi phục đúng. Lightning không lưu trạng thái RNG, nên thứ tự xáo dữ liệu và dropout ở các epoch sau khi resume khác với khi chạy liền một mạch (cùng phân phối, khác mẫu). Ghi số phiên trong run card.

**Kiểm tra:** `scripts/test_resume_toy.py` chạy `main.py` đã vá với mô hình đồ chơi trên Lightning 2.0.4 (CPU): phiên 1 có ngân sách → dừng sau epoch 2, mã 3; phiên 2 → tiếp từ epoch 3, giữ F1 dev tốt nhất 0,9 của epoch 1, test nạp đúng trọng số epoch 1; phiên 3 (đã xong) → chỉ test. Cũng xác nhận đoạn giải phóng RAM của P2 chạy không lỗi.
