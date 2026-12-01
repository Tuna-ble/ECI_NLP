# Thay đổi so với upstream

Mỗi thay đổi trong `upstream/` là một commit riêng `patch(diffusECI): ...`. Gốc: `0330e28` (xem `SOURCE.md`).

## Bảng tổng hợp (mẫu Phụ lục B, `dac_ta_cong_viec.docx`)

Đường dẫn tính từ `models/diffusECI/`. Mọi file khác trong `upstream/` là **gốc**, không sửa (commit `7cd9706`).

| File | Loại (tự viết / sửa / gốc) | Mô tả | Lý do | Commit |
|------|----------------------------|-------|-------|--------|
| `upstream/diffus_ie/data_modules/data_reader.py` | sửa | P1: đường dẫn ESC và cache trankit đọc từ env, trankit tạo khi cần, có thể bỏ qua | chạy trên Colab/Kaggle, tránh lỗi trankit | `c832ff1` |
| `upstream/diffus_ie/data_modules/data_preparer.py` | sửa | P1: đường dẫn ESC từ env; P3: `sorted()` danh sách file, in `dev_md5` | P3: fold giống nhau trên mọi máy | `c832ff1`, `4e41131` |
| `upstream/main.py` | sửa | P2: giải phóng RAM trước test, checkpoint tốt nhất chỉ lưu trọng số; P4: `last.ckpt` mỗi epoch, tự resume, dừng theo `DIFFUSECI_TIME_BUDGET_MIN`; P5: dừng sớm vì dev F1 < 0,1 thoát mã 4, dòng `[early_stop]` báo kết quả dùng được khi checkpoint tốt nhất có dev F1 ≥ 0,1 (26/11) | P2: hết RAM (exit 137) khi chuyển sang test; P4: 1 fold dài hơn một phiên 12 giờ; P5: run sập vẫn báo thành công; 26/11: TV4 chốt dùng checkpoint trước khi sập (fold 4) | `24ec37a`, `7dc700c`, `6537e07`, `52c49fa` |
| `upstream/diffus_ie/models/trainer.py` | sửa | P4: lưu/nạp `val_result` trong checkpoint; P5: ghi `low_f1_stop` khi luật F1 < 0,1 dừng train | P4: giữ F1 dev tốt nhất qua các phiên; P5: phân biệt dừng sớm với PAUSED | `6537e07`, `52c49fa` |
| `SOURCE.md`, `CHANGES.md`, `NOTES.md`, `SETUP.md` | tự viết | nguồn mã, danh sách sửa, ghi chú đọc code, hướng dẫn dựng env | W1-TV1-01/02/04 | `52584bb`, `c832ff1`, `cf60d1f`, `18bae24` |
| `colab_run.ipynb` | tự viết | notebook: mount Drive, clone, cài env, gọi script | W1-TV1-02 | `18bae24` |
| `scripts/run_fold.sh` | tự viết | lệnh chạy dựng từ `params.log`, ghi `run_meta.txt`, VRAM/RAM; từ chối resume run đã dừng sớm (mã 4) hoặc khác siêu tham số (mã 5); `roberta-base` giữ `encoder_lr` 3e-6 (TV4 23/11) | W1-TV1-03 | `18bae24`, `e2109bf` |
| `scripts/setup_env.sh`, `scripts/requirements-colab.txt` | tự viết | dựng env Python 3.10 đúng phiên bản pip của `env.yaml` | W1-TV1-02 | `18bae24` |
| `scripts/esc_pair_stats.py` | tự viết | mô phỏng độc lập logic tạo cặp để kiểm số cặp | W1-TV1-04, kiểm P1 | `cf60d1f` |
| `scripts/export_pairs.py` | tự viết | xuất tập cặp mà repo dùng trên v0.9 (gọi `load()` gốc), theo định dạng `contracts.md` mục 9 | W2-TV1-04: TV4 so với manifest v0.9 ở G1 | `ff0f577` |
| `scripts/test_resume_toy.py` | tự viết | chạy `main.py` đã vá với mô hình đồ chơi trên CPU để kiểm resume và dừng sớm | kiểm P4 (W2-TV1-02), P5 | `6537e07`, `52c49fa` |
| `scripts/predict_pairs.py` | tự viết | xuất dự đoán từng cặp (doc_id, id sự kiện, pair_type, score) từ checkpoint, tính P/R/F1 chung / intra / inter | repo chỉ in F1 tổng, test loader xáo, cache bỏ id cặp; TV4 chốt lấy Intra/Inter bằng cách lọc theo pair_type | `34697e2`, `60e5391` (`--manifest`) |
| `adapters/from_manifest.py` | tự viết | dựng tài liệu / cặp / chia fold từ manifest theo đúng cấu trúc `load()` trả về, thay `load` trong `data_modules` rồi chạy `main.py`; `run_fold.sh` dùng khi có `MANIFEST_DIR` | setting manifest (Tuần 3), không sửa upstream | `3bc3f8e`, `99af8ec` |
| `scripts/check_from_manifest.py` | tự viết | so input mô hình (ngữ cảnh, vị trí trigger, nhãn) từ manifest với từ reader gốc, dùng chính `transfrom` của upstream | kiểm adapter trên manifest v0.9 | `db04cb3` |
| `adapters/to_predictions.py` | tự viết | chuyển đầu ra `predict_pairs.py` sang file dự đoán `contracts.md` mục 4: đổi `m_id` → `event_id` qua span XML, gộp cặp hai chiều, kiểm đủ cặp; cắt `llm_subset.jsonl` | giao ước dự đoán (Tuần 3) | `37e4f52` |
| `scripts/test_to_predictions.py` | tự viết | test CPU với dự đoán giả cho cả setting manifest và original | kiểm `to_predictions.py` | `82bd9e8` |
| `scripts/score_repro.py` | tự viết | chạy `eval/validate_predictions.py` và `eval/eval.py` (không sửa) trên file dự đoán reproduce, qua bản sao tạm của manifest có `test_docs` của fold = tập tài liệu kỳ vọng lấy từ nguồn độc lập với file (`--expect dev_topics` hoặc `dev_md5:<hash>` của log train) | W3-TV1-01: file reproduce phủ topic 37/41 hoặc dev KFold, không phải `test_docs` của fold manifest | PR #16 (`b9134a3`) |
| `scripts/test_score_repro.py` | tự viết | test hồi quy CPU trên hai file reproduce đã commit: đủ file qua, thiếu một tài liệu / chỉ một tài liệu / thừa tài liệu bị từ chối | review PR #16 của TV2 | PR #16 (`b9134a3`) |
| `scripts/predict_fold.sh` | tự viết | sau khi train: checkpoint tốt nhất → `predict_pairs.py` → `to_predictions.py` → `validate_predictions` → P/R/F1, cho setting reproduce và manifest, DiffusECI và baseline | một lệnh (và mục 7 notebook) thay bốn bước tay trên GPU | PR #18 (`d11699f`) |
| `scripts/score_contract.py` | tự viết | P/R/F1 intra / inter / all trên file giao ước mục 4 | công cụ tạm, chỉ còn dùng cho reproduce (setting original): `eval/eval.py` lấy gold từ manifest và chỉ chấm `test_docs` của fold; setting manifest chấm bằng `python -m eval.eval` (W3-TV1-00) | PR #18 (`d11699f`) |
| `colab_run.ipynb` mục 5, 7 | sửa | `TASK` train/predict, `SETTING` reproduce/manifest, `MANIFEST_FOLD` (một fold, hoặc hai fold song song trên 2 GPU), `BASELINE`; mục 7 dự đoán + chấm điểm | chạy được các lần chạy Tuần 3 từ cùng notebook | PR #18 (`d11699f`) |
| `colab_run.ipynb` mục 5, 5b, 7 | sửa | in ý nghĩa mã thoát 0 / 3 / 4 / 5, mục 7 báo lỗi ở cuối khi run dừng sớm hoặc lỗi; mục 5b thử nhanh `encoder_lr` 1e-5 / 5e-6 (1 epoch, chỉ khi TV4 yêu cầu) | quyết định TV4 23/11 (NOTES.md mục 12) | `e2109bf` |
| `../baselines/roberta_pair/no_diffusion.py`, `test_no_diffusion.py` | tự viết | baseline RoBERTa: vá `DiffusIEModel` trong bộ nhớ để `use_diff = False` ở train / val / test; `run_fold.sh` (`BASELINE=roberta`), `predict_pairs.py --no-diffusion`, `to_predictions.py --model-id` | W3-TV1-03; `trainer.py:33` làm `--use_diffusion` vô tác dụng, sửa thẳng thì DiffusECI mặc định thành baseline | `b7d8cf9`, `69cdb84`, `05a1415` |

Chi tiết từng patch ở các mục dưới.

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

**Bản sửa lần 2 (sau smoke test thứ hai, vẫn `Killed`):** `del` không giải phóng gì vì `dm.trainer` vẫn trỏ tới trainer (và trainer giữ mô hình + optimizer). Thêm: xoá `opt.state` của mọi optimizer, đặt `dm.trainer = None`, `model.cpu()`, rồi mới `del`. `run_fold.sh` ghi RAM mỗi 10 giây (`ram_mem.csv`, `peak_ram_mib`) để kiểm tra.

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

## P5 — Dừng sớm vì dev F1 < 0,1 thành lỗi (mã thoát 4)

**File:** `main.py`, `diffus_ie/models/trainer.py`

| Thêm | Tác dụng |
|---|---|
| `trainer.py` `on_validation_epoch_end`: khi luật gốc `if F1 < 0.1: trainer.should_stop = True` chạy, lưu `self.low_f1_stop = (epoch, F1)` và in `[early_stop] dev F1 ... < 0.1 at epoch ...` | biết vì sao train dừng |
| `main.py`: sau `trainer.fit`, fold nào có `low_f1_stop` thì ghi lại; trường hợp này **không** coi là PAUSED (kể cả khi ngân sách thời gian cũng dừng cùng epoch) | không resume một run đã sập |
| `main.py`: cuối `run()`, sau test và sau khi ghi `result_*.log` như mã gốc, có fold dừng sớm thì in lại `[early_stop]` và `sys.exit(4)` | `run_fold.sh` ghi `exit_status: 4`, notebook bỏ qua mục 7 và báo lỗi |

**Lý do:** run DiffusECI-base fold 1 ngày 23/11 (`encoder_lr` 5e-5) đoán toàn NoRel, luật gốc dừng train sau mỗi epoch nhưng `main.py` vẫn test rồi thoát mã 0, nên Kaggle báo "Successfully ran" và notebook còn chạy mục 7 trên mô hình đã sập (`runs/evidence/diffusECI_fold1_lr5e-5/`). TV4 (23/11) yêu cầu phân biệt PAUSED do hết thời gian phiên (mã 3, bình thường) với dừng sớm do F1 < 0,1 (lỗi).

**Ảnh hưởng tới kết quả:** không. Luật dừng, việc chọn checkpoint, test và `result_*.log` giữ nguyên như mã gốc; chỉ khác mã thoát và một dòng log. (Tên P5 trước đây dự phòng cho biến môi trường `num_workers`; phép đo song song 21/11 cho thấy không cần, NOTES.md mục 12.)

**Kiểm tra:** `scripts/test_resume_toy.py` với `TOY_F1_SEQ=0.30,0.05`: mô hình đồ chơi áp cùng luật, epoch 1 có F1 0,05 → dừng, test vẫn chạy, mã thoát 4; có thêm `DIFFUSECI_TIME_BUDGET_MIN` dừng cùng epoch thì vẫn là 4, không phải 3. Chuỗi mặc định (không có epoch < 0,1) vẫn cho kết quả P4 như cũ.

**Sửa đổi 26/11 (TV4 chốt sau DiffusECI-base fold 4):** mã 4 chỉ có nghĩa là run **không dùng được** khi không có checkpoint nào đạt dev F1 ≥ 0,1, tức là run sập ngay từ đầu. Mã gốc không bỏ run bị dừng sớm: sau `trainer.fit` nó vẫn nạp `checkpoint_callback.best_model_path` rồi test (`main.py`, đoạn `if args.testing`). Vì vậy, nếu trước khi sập đã có checkpoint tốt, run dùng checkpoint đó như mã gốc sẽ báo, và run card ghi rõ epoch dừng, epoch tốt nhất và số epoch thực train (ít hơn 35). Luật này áp dụng chung cho DiffusECI và RoBERTa-base.

| Sửa | Tác dụng |
|---|---|
| `main.py`: `early_stops` lưu thêm dev F1 tốt nhất (`model.val_result`) và epoch của `best_model_path`; dòng `[early_stop]` cuối run in `stopped early, result = best checkpoint (epoch N, dev F1 ...)` khi dev F1 tốt nhất ≥ 0,1, ngược lại in `the result above is not usable`. Mã thoát vẫn là 4 | log nói đúng trạng thái run; `run_fold.sh` vẫn từ chối resume |
| `scripts/run_fold.sh`: chú thích mã thoát và dòng báo exit 4 theo luật mới | |
| `colab_run.ipynb`: mục 5 và `EXIT_MEANING` mô tả lại mã 4; mục 7 có `usable_after_early_stop()` đọc dòng `Best result is updated` cuối cùng của `train.log`, chạy dự đoán trên checkpoint tốt nhất khi dev F1 ≥ 0,1 và chỉ có một checkpoint không phải `last.ckpt`; ô cuối chỉ báo lỗi phiên khi mã 4 không có checkpoint dùng được | fold 4 dự đoán trong cùng phiên với session 2 của fold 3: `run_fold.sh` từ chối train lại (mã 4, không ghi gì vào run dir), mục 7 dự đoán trên `epoch=10` |

**Ảnh hưởng tới kết quả:** không đổi cách chọn checkpoint hay cách test; chỉ đổi cách diễn giải mã 4 và việc mục 7 có chạy hay không. Trường hợp áp dụng đầu tiên: DiffusECI-base fold 4 (session 1 ngày 25/11, commit `a8cc94e`), dừng ở epoch 15 (dev F1 0,0910), checkpoint tốt nhất epoch 10 (dev F1 0,3716).
