# DiffusECI — ghi chú đọc code (W1-TV1-04)

Code tại `models/diffusECI/upstream/`, commit `0330e28` (xem `SOURCE.md`). Mọi đường dẫn file:dòng dưới đây tính từ `upstream/`.
Số thống kê ở mục 8 do `scripts/esc_pair_stats.py` mô phỏng lại logic của code tính ra (chưa chạy code gốc), dữ liệu ESC repo `tommasoc80/EventStoryLine@46edefe`.

Ký hiệu: **[ĐÃ KIỂM]** = đã xác nhận bằng chạy thử/đếm; **[CẦN KIỂM]** = mới đọc code, chưa chạy.

---

## 0. Tóm tắt những điểm ảnh hưởng tới cả nhóm

1. **Code mặc định đọc ESC v1.5, không phải v0.9** — đường dẫn cứng `.../annotated_data/v1.5/` ở `diffus_ie/data_modules/data_preparer.py:131` và `diffus_ie/data_modules/data_reader.py:154`. Muốn reproduce v0.9 phải đổi 2 chỗ này. Cần đối chiếu với mục thí nghiệm trong paper xem tác giả báo cáo trên bản nào.
2. **Chia dữ liệu không theo giao thức chuẩn ESC.** Topic 37 và 41 là *test cố định*; 20 topic còn lại trộn ngẫu nhiên **theo tài liệu** (không theo topic) rồi KFold 5 → train/dev (`data_preparer.py:128-152`). Giao thức chuẩn thường dùng là: 2 topic cuối làm dev, 20 topic còn lại 5-fold CV theo topic. Chính tác giả ghi TODO về việc này ở `data_preparer.py:127`. Nhóm vẫn reproduce đúng mã (mục 11.2).
3. **Số in ra mặc định là F1 tốt nhất trên dev qua các epoch**, không phải test: `main.py:126` lấy `model.val_result`, mà `val_result` giữ max F1 qua mọi epoch (`diffus_ie/models/trainer.py:252-256`). Chỉ khi thêm `--testing` mới chạy test trên topic 37/41 (`main.py:128-132`).
4. **Cờ `--use_diffusion` không có tác dụng**: `trainer.py:27` đọc cờ nhưng `trainer.py:33` ghi đè `self.use_diff = True`. Baseline RoBERTa **không** làm được bằng cách bỏ cờ (xem mục 9).
5. **Lúc test luôn đi nhánh diffusion**: `load_from_checkpoint` gọi lại `__init__` → `use_diff=True` (`trainer.py:33`), trong khi checkpoint tốt nhất có thể rơi vào epoch warm-up (khi đó val chạy nhánh không diffusion). [CẦN KIỂM] xem epoch của checkpoint tốt nhất.
6. **`config.ini` ghi đè tham số dòng lệnh**: `main.py:62-71` `args.update(job_config)`. `n_fold` không có trên CLI, chỉ lấy từ `config.ini` → mặc định ESL chỉ chạy **1 fold** (`config.ini`: `n_fold = 1`), trong khi `params.log` ghi `n_fold=5`. Cách xử lý: dùng `config.ini` riêng của nhóm qua `--config_file` (không sửa upstream).
7. Mô hình nền mặc định `roberta-large` (`arguments.py:24`); khối ESL Inter trong `params.log:13` cũng ghi `roberta-large`. Nhóm đã chốt dùng large (mục 11.1). Hai khối ESL còn lại (`params.log:22`, `params.log:31`) là kết quả **tuning bằng optuna** (dạng `dict_items` của `trial.params`, xem `main.py:174`), không ghi model_name, n_fold hay có `--testing` hay không.

---

## 1. Code đọc ESC ở đâu, parse thế nào

| Bước | Vị trí | Ghi chú |
|---|---|---|
| Điểm vào | `data_preparer.py:125` `load(dataset='ESL', intra, inter)` | gọi từ `data_modules.py:112` |
| Duyệt topic/file | `data_preparer.py:35-52` | lấy mọi thư mục con của `corpus_dir` làm topic, mọi file `.xml` làm tài liệu |
| Cache JSON | `data_preparer.py:43` | ghi vào `<corpus_dir>/cache/{inter}_{intra}/<topic>/<file>.json` — **ghi vào trong thư mục dữ liệu**; lưu ý thứ tự `{inter}_{intra}` |
| Parse XML | `data_reader.py:22` `cat_xml_reader` | BeautifulSoup + `lxml` (tag bị hạ chữ thường) |
| Token, câu | `data_reader.py:41-57`, `61-94` | `t_id` bắt đầu từ 1, `sentence` bắt đầu từ 0 [ĐÃ KIỂM: cả 258 tài liệu có sent_id nhỏ nhất = 0]. Văn bản tài liệu = token nối bằng 1 dấu cách |
| Sự kiện | `data_reader.py:100-124` | mọi markable có `'action'` trong tên tag → gồm `ACTION_*` **và** `NEG_ACTION_*`. Mention = token đầu..token cuối của span |
| Trankit | `data_reader.py:12-16`, `80` | tạo Pipeline tiếng Anh + 4 ngôn ngữ khác ngay khi import, `cache_dir` cứng `/home/daclai/...`. Chỉ dùng để lấy POS/dependency, mà các trường này **không được dùng** ở `data_modules.transfrom`. Liên quan issue #2 |
| Đồng tham chiếu đi kèm | `data_reader.py:155` | đọc `evaluation_format/full_corpus/<ver>/event_mentions_extended/<topic>/<file>.tab` |
| Khớp span `.tab` → sự kiện | `utils/reader_utils.py:86-92` `find_m_id` | so khớp **chính xác** danh sách t_id; không khớp thì in ra và bỏ qua (`data_reader.py:172-173`) |

## 2. Cặp ứng viên được tạo ra sao

Hàm `cat_xml_reader`, kết quả là `relation_dict` khoá `"(head, tail)"`:

- **`--intra`** (`data_reader.py:128-150`):
  - Dương: mọi `PLOT_LINK` trong XML có `relType` khác rỗng, giữ chiều source→target (`:142-143`). **Không lọc theo câu** → gồm cả PLOT_LINK khác câu.
  - Âm (`NoRel`): mọi cặp `combinations` **cùng câu** chưa có quan hệ theo cả hai chiều (`:146-150`).
  - Không mở rộng theo đồng tham chiếu.
- **`--inter`** (`data_reader.py:153-180`):
  - Dương: mọi dòng trong file `.tab` *event_mentions_extended* có nhãn khác `null` (`:170-171`). File này **đã mở rộng theo đồng tham chiếu** và chứa **cả cặp cùng câu lẫn khác câu**.
  - Âm: mọi cặp **khác câu** chưa có quan hệ (`:176-180`).
- **`--intra --inter`**: chạy cả hai khối trên lên cùng một `relation_dict`; khối inter ghi đè/thêm khoá.
- Không có cửa sổ câu khi tạo cặp: mọi cặp khác câu trong tài liệu đều là ứng viên.
- Thứ tự e1/e2 của cặp âm theo `itertools.combinations` của `m_id` trong XML; cặp dương giữ chiều chú thích.

**Hệ quả [ĐÃ KIỂM bằng mô phỏng, mục 8]:**
- Chế độ Intra-only có thêm 655 cặp dương **khác câu** (v0.9) mà không có cặp âm khác câu tương ứng.
- Chế độ Inter-only có thêm 1.763 cặp dương **cùng câu** (v0.9) mà không có cặp âm cùng câu → mô hình có thể học mẹo “cùng câu ⇒ nhân quả”, làm số Inter khó so sánh.
- Chế độ Intra+Inter: 55 cặp xuất hiện **hai lần theo hai chiều**, trong đó 50 lần một chiều mang `NoRel` và chiều kia mang nhãn nhân quả (nhãn mâu thuẫn).

## 3. Nhãn

- `diffus_ie/data_modules/constants.py:1-3`: `PRECONDITION → 0`, `FALLING_ACTION → 0`, `NoRel → 1`. Tức là **phân loại 2 lớp, không xét chiều**, lớp 0 là “có nhân quả”.
- Mỗi nhãn đi kèm một câu mẫu (vd. `"'{e1}' causes '{e2}'"`) dùng làm đích cho diffusion (`data_modules.py:158-159`).
- `num_labels`: `config.ini` ghi 2; khối ESL Inter trong `params.log:13` ghi 3. Với 3, đầu ra có một lớp thừa không bao giờ có nhãn gold; nếu mô hình có lúc đoán lớp 2 thì hàm F1 tính sai (mục 6).

## 4. Chia fold và chọn dev/test

`data_preparer.py:126-154`:
- Test = mọi tài liệu có `'37/'` hoặc `'41/'` trong `doc_id` (`:140-141`), **giống nhau cho mọi fold**.
- 20 topic còn lại: `random.shuffle` (`:145`) rồi `KFold(n_splits=5)` (không shuffle) **theo tài liệu** (`:147-151`) → fold *k* có `train` (4/5) và `dev` (1/5). Tài liệu cùng topic có thể nằm ở cả train và dev.
- Seed cứng `seed_everything(1741)` ở `main.py:29`, gọi một lần đầu `run()`.
- **Đã sửa (P3, `CHANGES.md`):** thứ tự tài liệu trước khi xáo lấy theo `os.listdir`, khác giữa các máy → cùng seed mà mỗi máy Colab chia khác nhau (smoke test: 6.161 vs 6.086 bước/epoch). Nay sắp xếp trước khi xáo; mỗi lần chạy in `dev_md5` từng fold (bảng trong `SETUP.md`). Cách chia vẫn khác máy tác giả (không tái lập được).
- [CẦN KIỂM] Mỗi fold gọi lại `load()` (`data_modules.py:112`, khi cache `datasets` chưa có) nên `random.shuffle` chạy lại với trạng thái RNG đã khác (sau khi train fold trước) → 5 fold có thể **không** phải 5 phần rời nhau của cùng một cách xáo. Kiểm bằng cách in danh sách doc_id dev của từng fold.
- Cache dữ liệu đã token hoá theo fold: `<--cache>/ESL_intra_<b>_inter_<b>_fold_<k>` (`data_modules.py:106`). Đổi phiên bản dữ liệu/mô hình nền thì **phải xoá cache này** và cache JSON ở mục 1.

## 5. Ngữ cảnh đưa vào encoder và văn bản dài

`data_modules.py:58-79`:
- Không đưa cả tài liệu. Với mỗi cặp, lấy các câu có id trong `range(sid-2, sid+2)` của **mỗi** sự kiện, tức `sid-2 … sid+1` (lệch: 2 câu trước, 1 câu sau), lấy hợp hai tập, nối bằng dấu cách.
- Hợp được lưu trong `set` của Python → **thứ tự câu không đảm bảo tăng dần** [ĐÃ KIỂM: ví dụ câu (10, 40) cho thứ tự `[38, 39, 8, 9, 10, 11, 40, 41]`]. Với cặp khác câu ở xa nhau, ngữ cảnh có thể bị đảo thứ tự và bỏ trống phần giữa.
  - [ĐÃ ĐO 2026-11-16, v0.9, 70.579 cặp] 3.163 cặp (4,5%) có ngữ cảnh sai thứ tự câu khi e1 đứng trước e2; đảo chiều cặp thì 3.242. Thứ tự phụ thuộc cả **chiều cặp**: 83 cặp cho ngữ cảnh khác nhau giữa A→B và B→A (mục 10.1).
  - Paper viết "a window of five sentences ... two previous and following sentences" và "the order of the sentences in the input text D will be preserved"; mã chỉ lấy `sid-2 … sid+1` và không giữ thứ tự. Adapter manifest giữ nguyên hành vi của mã.
- Token hoá không có `truncation`/`max_length` (`data_modules.py:96`). Nếu ngữ cảnh > 512 subword thì RoBERTa sẽ lỗi index position embedding [CẦN KIỂM có cặp nào vượt 512 không].
- Vị trí sự kiện = subword đầu tiên của token đầu của mention (`data_modules.py:77-79`, `98-99`).
- Biểu diễn cặp = ghép vector của 2 vị trí đó (`trainer.py:93-107`).

⇒ Giả thuyết LONG_DOC trong kế hoạch nên đổi thành: **lỗi do ngữ cảnh chỉ gồm cửa sổ câu quanh hai sự kiện (mất phần giữa, sai thứ tự câu)**, không phải do cắt ở 512.

## 6. Hàm tính F1

`diffus_ie/models/trainer.py:121-136` `metric()`:
```
CM = confusion_matrix(labels, predicts)
tp      = CM[0,0] + 1
n_preds = CM[0,:-1].sum() + CM[1,:-1].sum() + 1   # = số dự đoán lớp 0 khi CM là 2x2
t_golds = CM[0].sum() + 1
```
- F1 của lớp dương (0) với **làm mượt +1** ở cả tử và mẫu → số hơi cao hơn F1 chuẩn (nhỏ khi tập lớn).
- Nếu CM không phải 2×2 (có dự đoán lớp 2 khi `num_labels=3`, hoặc thiếu hẳn một lớp) thì công thức sai.
- Gọi ở `on_validation_epoch_end` (`:241-260`) và `on_test_epoch_end` (`:293-303`). Dừng sớm nếu F1 val < 0.1 (`:257-258`).
- Không có F1 tách Intra/Inter: mỗi lần chạy chỉ báo một số trên toàn bộ cặp của chế độ đó.

⇒ Bảng của nhóm phải tính bằng `eval/eval.py` chung từ file predictions, **không** dùng số in ra của repo.

## 7. Lệnh chạy (đã đối chiếu `arguments.py`, `main.py`)

Siêu tham số khối ESL Intra+Inter (`params.log:28-35`, F1 0.6357):

```bash
python main.py --data_name ESL --intra --inter --training --testing \
  --model_name roberta-large \
  --num_epochs 30 --encoder_warm_up 5 \
  --block_type in-context --diff_depth 2 \
  --diff_lr 5e-5 --encoder_lr 3e-6 --head_lr 5e-5 \
  --diffusion_train_step 1000 --diffusion_inference_step 100 \
  --batch_size 16 --devices 0 \
  --config_file <ECI>/models/diffusECI/scripts/config.ini \
  --output_dir <DRIVE>/diffusECI/experiments \
  --hf_cache <DRIVE>/hf_cache --cache <DRIVE>/diffusECI/cache
```
- `--use_diffusion` có hay không đều như nhau (mục 0.4).
- Tổng số epoch thực = `num_epochs + encoder_warm_up` = 35 (`main.py:113`); 5 epoch đầu không dùng diffusion (`trainer.py:138-142`).
- `precision='16-mixed'` (`main.py:115`), `num_workers=8` (`data_modules.py:186`; Colab chỉ có 2 CPU → cảnh báo, nên giảm nếu chậm).
- Checkpoint lưu theo `hp_metric` (F1 dev), giữ 1 bản tốt nhất (`main.py:93-100`) tại `<output_dir>/ESL-intra_True-inter_True-block_type_in-context/fold_<k>/`.
- File kết quả `result_ESL_intra_True_inter_True.log` ghi vào **thư mục hiện tại** (`main.py:169-170`).
- Các khối khác: Intra-only `params.log:19-26` (50 epoch, warm-up 1, adaLN-Zero, depth 4, inference 200 bước, diff_lr 8e-5, encoder_lr 8e-6, head_lr 1e-4); Inter-only `params.log:10-17` (20 epoch, warm-up 5, in-context, depth 6, diff_lr 8e-5, encoder_lr 3e-6, head_lr 1e-5, num_labels 3, n_fold 5).
- Lưu ý: không gian tuning trong `main.py:37-45` (vd. `diff_lr` ≤ 1e-5) không chứa các giá trị trong `params.log` (`diff_lr` 5e-5, 8e-5) → code tuning đã bị sửa sau khi chạy.

## 8. Thống kê (mô phỏng logic tạo cặp)

Sinh bằng: `python models/diffusECI/scripts/esc_pair_stats.py <thư_mục_EventStoryLine> v0.9` (đổi `v1.5`). Script không cần trankit/GPU.

| | v0.9 | v1.5 |
|---|---|---|
| Tài liệu / topic | 258 / 22 | 258 / 22 |
| Sự kiện (`*ACTION*`) | 5.334 | 5.188 |
| Tài liệu thiếu file `.tab` | 5 | 4 |
| Dòng `.tab` không khớp span sự kiện | 0 | 106 |
| Cặp dương `.tab` cùng câu (không chiều) | 1.763 | 2.086 |
| Cặp dương `.tab` khác câu (không chiều) | 3.839 | 4.193 |
| PLOT_LINK trong XML (tổng / khác câu) | 2.243 / 655 | 2.574 / 666 |
| Cặp ứng viên cùng câu / khác câu | 10.338 / 60.210 | 9.734 / 56.909 |

Số ví dụ code sinh ra theo chế độ:

| Chế độ | v0.9 | v1.5 |
|---|---|---|
| Intra-only | 11.002 (dương cùng câu 1.588, dương khác câu 655, âm 8.759) | 10.402 (1.908 / 666 / 7.828) |
| Inter-only | 61.995 (dương khác câu 3.839, dương cùng câu 1.763, âm 56.393) | 58.999 (4.193 / 2.086 / 52.720) |
| Intra+Inter | 70.634 (dương cùng câu 1.765, khác câu 3.845, âm 65.024; 55 cặp trùng hai chiều) | 66.706 (2.090 / 4.206 / 60.410; 57 cặp trùng) |

So với checklist manifest (khoảng 1.770 intra, 3.855 inter trên v0.9): lệch dưới 1%, có thể do 5 tài liệu thiếu `.tab`. TV4 nên đối chiếu khi viết manifest.

### 8.1 Danh sách cặp xuất cho kiểm tra G1 (W2-TV1-04, 2026-11-15)

`scripts/export_pairs.py` (`ff0f577`) ghi `data/checks/diffusECI_pairs_fold<k>.jsonl` theo định dạng xuất cặp tạm của Tuần 2 (sprint 2, Khối B; `docs/contracts.md` mục 9 là cùng định dạng nhưng chưa có trường `source`). Script không mô phỏng lại mà gọi thẳng mã gốc: `load('ESL', intra=True, inter=True)` sau `random.seed(1741)`. Như vậy tập cặp, nhãn và cách chia giống hệt lần chạy fold 0 trên Kaggle. Mỗi dòng ứng với một mục của `doc['relations']`, tức một mẫu train/test của repo.

- **Span:** `[sentence, min number, max number]` của các `token_anchor` trong XML, cùng quy ước với `build_manifest.py` (nhánh `tv4/w1-data`). Reader gốc đọc đúng hai thuộc tính này (`data_reader.py:68-82`), nên không phải quy đổi offset; script kiểm tra `sentence` trong XML trùng `sent_id` của repo. Trigger là chuỗi `mention` của repo, gồm các token từ anchor đầu đến anchor cuối.
- **`doc_id`:** `1/1_1ecbplus` của repo được đổi thành `1_1ecbplus` như manifest. Fold k (1..5) là fold k-1 của mã. `split = test` là topic 37 và 41.
- **Kết quả trên v0.9** (CPU, khoảng 1 phút): `dev_md5` của cả 5 fold trùng bảng trong `SETUP.md`; 258 tài liệu (25 tài liệu test, 9.514 mẫu test, đúng số của smoke test); 70.634 mẫu = 70.579 cặp không thứ tự + 55 cặp hai chiều; nhãn thô PRECONDITION 2.717, FALLING_ACTION 2.893, NoRel 65.024; cặp nhân quả không chiều 1.764 cùng câu, 3.841 khác câu. Các số này trùng với bảng mô phỏng ở trên.
- **Đối chiếu nhanh với manifest v0.9 của TV4 (bản v0.1, fold 1):** mọi span đều khớp một sự kiện của manifest, và mọi cặp manifest (70.579) đều có mặt. Nhãn trùng ở 67.272 mẫu. 3.362 mẫu repo gán 1 nhưng manifest gán 0, vì manifest chỉ lấy PLOT_LINK trong XML, chưa lấy `.tab` (đã nêu khi review manifest). Không có mẫu nào repo gán 0 mà manifest gán 1. Kết luận chính thức thuộc W2-TV4-03.
- **Trường `source` (2026-11-19, theo định dạng xuất cặp của sprint 2: "DiffusECI phải ghi trường này"):** với mẫu `label = 1`, `"xml"` nếu file CAT-XML có PLOT_LINK nhân quả nối hai mention (bất kỳ chiều nào), ngược lại `"tab"` (nhãn chỉ có nhờ file `.tab` mở rộng đồng tham chiếu mà reader cũng đọc); `null` khi `label = 0`. Cùng quy tắc với `source` của manifest. Kết quả v0.9 (cặp không thứ tự): cùng câu 1.588 xml / 176 tab, khác câu 655 xml / 3.186 tab; v1.5: 1.908 / 181 và 666 / 3.529. Cả bốn số trùng `STATS.md` của manifest v0.2, và cả 5.610 mẫu dương của file v0.9 có `source` trùng cặp tương ứng trong `data/checks/manifest_v0.9/pairs.jsonl`. File chỉ thêm trường này, các trường khác giữ nguyên từng dòng.
- **Trên Windows:** mã gốc dựng `doc_id` bằng `os.path.join` rồi tìm topic test bằng `'37/' in doc_id`. Trên Windows, phép join cho ra `\`, nên không có tài liệu test và cách chia sai. Script thay phép join của `data_preparer` bằng `posixpath.join`; trên Linux không đổi gì. Nếu từng chạy mã gốc trên Windows, phải xóa cache `annotated_data/<v>/cache/`, vì `doc_id` sai đã nằm trong cache.

## 9. Baseline RoBERTa (W3-TV1-03)

Nhánh không diffusion có sẵn trong code: `predictor(concat(h_e1, h_e2))` (`trainer.py:200-207`, `232-233`, `284-285`) — đúng là “RoBERTa + đầu phân loại MLP”. Nhưng vì mục 0.4 và 0.5, cần một wrapper **bên ngoài upstream** (`models/diffusECI/scripts/`) để:
1. cố định `use_diff = False` cả lúc train, val, test (vd. lớp con của `DiffusIEModel` ghi đè `on_train_epoch_start` và đặt lại cờ sau `load_from_checkpoint`), hoặc
2. dùng `--encoder_warm_up` ≥ tổng epoch **và** đặt `use_diff=False` trước khi test.
Phương án 1 rõ ràng hơn. Lưu ý mô-đun diffusion vẫn được khởi tạo (tốn VRAM, không ảnh hưởng kết quả).

**Đã làm (2026-11-16):** `models/baselines/roberta_pair/no_diffusion.py` theo phương án 1 (vá lớp trong bộ nhớ, không sửa upstream), chạy bằng `BASELINE=roberta bash scripts/run_fold.sh ...`; dự đoán bằng `predict_pairs.py --no-diffusion`, model ID `roberta_base`. Test CPU trên `trainer.py` gốc (`test_no_diffusion.py`): mã gốc gọi mạng diffusion 48 lần và `use_diff = True` sau `load_from_checkpoint` (**xác nhận mục 0.5**); có wrapper thì 0 lần. Backbone **`roberta-base`**. Trên benchmark v1.5, DiffusECI cũng dùng base (TV4 chốt 2026-11-18, mục 11.1 và 12), nên baseline là chính DiffusECI tắt diffusion, cùng backbone: so sánh bật/tắt diffusion. `run_fold.sh` mặc định base ở setting manifest và khi `BASELINE=roberta`. Chi tiết: `models/baselines/roberta_pair/README.md`.

## 10. Chạy trên v0.9 / v1.5 / manifest của nhóm cần gì

Không sửa upstream thì không đổi được, vì đường dẫn bị viết cứng. Đề xuất patch tối thiểu (commit `patch(diffusECI): ...`, ghi vào `CHANGES.md`):
1. `data_preparer.py:131` và `data_reader.py:154`: đọc gốc dữ liệu từ biến môi trường (vd. `ESC_DIR`, mặc định giữ nguyên).
2. `data_reader.py:12-16`: bỏ tải 4 ngôn ngữ không dùng, `cache_dir` lấy từ biến môi trường (hoặc bỏ hẳn trankit vì POS/dep không được dùng — [ĐÃ KIỂM bằng grep: `heads/deps/pos` chỉ được tạo ở `data_reader.py` và copy ở `data_preparer.py:63-65`, không nơi nào đọc lại]).
3. (Cho benchmark v1.5) chia fold theo manifest thay vì `data_preparer.py:126-154` — nên làm trong adapter `from_manifest.py` (sinh trực tiếp list dict tài liệu như `Preprocessor.load_dataset` trả về, rồi cache dưới dạng `datasets`), không sửa upstream. **Đã làm, xem mục 10.1.**
4. Xuất dự đoán từng cặp: hiện code chỉ giữ danh sách nhãn dự đoán, không giữ id cặp (`trainer.py:289-290`), và test loader `shuffle=True` (`data_modules.py:209`) → `to_predictions.py` cần tự chạy suy luận với loader không xáo và mang theo id cặp.

Phần phụ thuộc định dạng ESC: tên file `*.xml.xml` ↔ `*.tab` (`data_reader.py:156`), tag `PLOT_LINK`/`source`/`target`/`token_anchor`, thuộc tính `t_id`, `sentence`, `m_id`, `relType`. Cả v0.9 và v1.5 đều có cấu trúc này [ĐÃ KIỂM].

### 10.1 Adapter manifest `adapters/from_manifest.py` (Tuần 3, 2026-11-16)

**Cách làm:** không sửa upstream. Adapter đọc `documents.jsonl`, `pairs.jsonl`, `splits.json`, dựng đúng cấu trúc mà `data_preparer.load()` trả về, rồi thay hàm `load` trong `data_modules` trước khi chạy `main.py`. Token hoá, cửa sổ ngữ cảnh và huấn luyện vẫn là mã gốc.

| Mục | Mã gốc (setting original) | Adapter (setting manifest) |
|---|---|---|
| Văn bản câu, tài liệu | token nối bằng một dấu cách | như mã gốc |
| Mention | token từ anchor đầu tới anchor cuối | token `token_start..token_end` (cùng chuỗi) |
| Cặp | khoá `m_id1-m_id2` theo chiều chú thích; 55 cặp có cả hai chiều | mỗi cặp manifest một mẫu, e1 đứng trước e2 |
| Nhãn | `PRECONDITION` / `FALLING_ACTION` / `NoRel` | `label` 1 → `PRECONDITION`, 0 → `NoRel` (cùng lớp 0 / 1). Câu nhãn luôn dùng mẫu "'{e1}' causes '{e2}'" vì manifest không có chiều |
| Chia | test = topic 37/41, dev = KFold trên phần còn lại | train / test theo `splits.folds[k]`, dev = `dev_topics` |
| `--intra` / `--inter` | đổi cách tạo cặp (mục 2) | chỉ lọc cặp manifest theo `pair_type` |

**Chạy:** `MANIFEST_DIR=data/manifest MANIFEST_FOLD=1 bash scripts/run_fold.sh intra_inter`. Mỗi lần chạy một fold manifest, gọi là fold 0 trong mã (`N_FOLD` bị ép bằng 1). Thư mục run và cache có tên `manifest<VERSION>_fold<k>`. Dự đoán của checkpoint dùng chung với `predict_pairs.py` cần thêm `--manifest` (Tuần 3).

**Kiểm tra** (`scripts/check_from_manifest.py`, CPU, khoảng 25 giây). Script chạy chính `EREDataModule.transfrom` của mã gốc trên hai nguồn (reader gốc trên ESC, và adapter trên manifest cùng phiên bản) rồi so từng cặp. Manifest v0.1: nhánh `tv4/w1-data` cũ; manifest v0.2 (nhãn XML + `.tab`): PR #7, đã merge, `data/checks/manifest_v0.9/` và `data/manifest/` (v1.5).

| | v0.9, manifest v0.1 | v0.9, manifest v0.2 | **v1.5, manifest v0.2** |
|---|---:|---:|---:|
| Mẫu từ mã gốc / từ manifest (chênh = số cặp hai chiều) | 70.634 / 70.579 | 70.634 / 70.579 | 66.706 / 66.649 |
| Input giống hệt (ngữ cảnh, vị trí trigger, mention) | 70.496 | 70.496 | 66.573 |
| Giống hệt nếu xét đúng chiều của mã gốc (thứ tự câu ngữ cảnh đổi theo chiều cặp, mục 5) | 83 | 83 | 76 |
| Khác input | **0** | **0** | **0** |
| Cặp manifest không có trong mã gốc | 0 | 0 | 0 |
| Nhãn: gốc 1 / manifest 1 · gốc 0 / manifest 0 | 2.243 · 65.024 | 5.555 · 64.974 | 6.239 · 60.365 |
| Nhãn: gốc 1 / manifest 0 (v0.1 chưa đọc `.tab`, mục 11.4) | 3.312 | **0** | **0** |
| Nhãn: gốc 0 / manifest 1 | 0 | 50 | 45 |

Dòng cuối là các cặp mã gốc tạo theo cả hai chiều, một chiều `NoRel`, một chiều nhân quả (mục 11.4: 50 cặp v0.9, 45 cặp v1.5). Script so chiều mã gốc gặp trước, còn manifest gộp hai chiều thành nhãn 1. Gộp hai chiều như `to_predictions.py` thì nhãn khớp 100% trên cả hai phiên bản (review PR #7).

⇒ Với cùng phiên bản ESC, adapter đưa vào mô hình đúng input như mã gốc. Từ manifest v0.2, nhãn cũng khớp mã gốc.

**[W3-TV1-02 bước 1, chạy lại 2026-11-23]** trên main `496a2ab` (đã merge vào nhánh), ESC tải bằng `data/scripts/download_esc.py` (checksum `RAW_SHA256SUMS` khớp cả 4 thư mục), fold 1, máy Windows CPU khoảng 50 giây mỗi lần: `data/checks/manifest_v0.9` cho đúng các số của cột "v0.9, manifest v0.2" (70.496 + 83, 0 khác input, 0 cặp manifest thiếu, nhãn 5.555 · 64.974 · 0 · 50); `data/manifest` (v1.0, ESC v1.5) cho đúng cột v1.5 (66.573 + 76, 0 khác, nhãn 6.239 · 60.365 · 0 · 45). Adapter sẵn sàng cho benchmark.

### 10.2 Từ checkpoint tới file dự đoán `predictions/diffusECI/fold<k>.jsonl` (Tuần 3, 2026-11-16)

```
# 1. dự đoán từng cặp (GPU), cùng tài liệu / cặp / chia như lúc train
python scripts/predict_pairs.py --manifest data/manifest --fold 3 --ckpt <run>/experiments/.../epoch=*.ckpt \
    --split test --out <run>/predictions/test.jsonl
# 2. sang giao ước mục 4 (CPU)
python adapters/to_predictions.py --manifest data/manifest --fold 3 \
    --input <run>/predictions/test.jsonl --out predictions/diffusECI/fold3.jsonl
# 3. llm_subset: cắt từ fold1.jsonl, không chạy riêng (contracts.md mục 4)
python adapters/to_predictions.py --manifest data/manifest --fold 1 --llm-subset \
    --input predictions/diffusECI/fold1.jsonl --out predictions/diffusECI/llm_subset.jsonl
```

- `gold` lấy từ manifest. Mỗi cặp manifest của `test_docs` đúng một dòng, e1 đứng trước e2. Thiếu cặp, hoặc có cặp không thuộc manifest, thì script báo lỗi.
- Cặp mã gốc tạo theo cả hai chiều được gộp: `pred` = 1 nếu một chiều dự đoán nhân quả, `score` = max (cùng quy tắc với nhãn manifest).
- **Reproduce v0.9 (setting original):** `predict_pairs.py` không có `--manifest` cho `doc_id` dạng `37/37_1ecbplus` và id là `m_id`. `to_predictions.py --cover dev_topics` (cần `ESC_DIR`) đổi sang id của `data/checks/manifest_v0.9` qua span XML.
  - **Chú ý gold:** trên manifest v0.1, một mô hình đoán đúng 100% nhãn của mã gốc cho topic 37/41 chỉ đạt **F1 0,62** khi chấm bằng nhãn manifest (298 cặp gốc = 1 nhưng manifest = 0). Manifest v0.2 (PR #7, nhãn XML + `.tab`) cho **F1 1,0000**. Reproduce vẫn chấm bằng `--gold input` (nhãn của mã gốc, TV4 chốt 2026-11-16: setting original dùng nhãn repo); với v0.2 hai nguồn nhãn đã trùng nhau.
- Đã kiểm trên CPU (`scripts/test_to_predictions.py`, dự đoán giả): setting manifest 12.977 cặp test fold 1 (v0.9), 12.685 (v1.5), gộp hai chiều đúng; setting original 9.514 mẫu → 9.514 cặp của topic 37/41 (không có cặp hai chiều nào trong hai topic này); `llm_subset` (3 tài liệu thử, vì `splits.json` chưa có) cắt đúng, đầu vào thô của `predict_pairs.py` bị từ chối.
- **Khớp giao ước (PR #8, `tv4/w1-contracts`):** 10 file `fold1..5` (`diffusECI`, `roberta_base`) và một `llm_subset.jsonl` do `to_predictions.py` sinh trên `data/manifest` (v1.5) đều qua `eval/validate_predictions.py`, 0 lỗi, 0 cảnh báo; 23 unit test của TV4 pass trên cùng nhánh.
- **[ĐÃ CHẠY 2026-11-17] trên checkpoint thật, setting original:** checkpoint `epoch=17` của run reproduce fold 0, Kaggle T4, test 9.514 cặp trong 9,8 phút. Độ đo repo (+1 smoothing) tính lại trên dự đoán = 0,4051282051282052, trùng từng chữ số với `RESULT IN FOLD 0` của `main.py`, nên dự đoán từng cặp khớp đúng bước test gốc (cùng seed, không xáo). Kết quả: `report/sections/reproduce_diffusECI.md`, `runs/evidence/diffusECI_repro_fold1/` (PR #10). Setting manifest và `--no-diffusion` chưa chạy trên GPU.
- **[W3-TV1-01, 2026-11-23] file reproduce qua `eval/`:** `validate_predictions` và `eval.py` chỉ nhận cặp thuộc `test_docs` của một fold manifest, còn `diffusECI_repro_test.jsonl` phủ topic 37/41 (25 tài liệu) và `diffusECI_repro_dev.jsonl` phủ dev KFold fold 0 (47 tài liệu), nên chạy thẳng thì báo lỗi "not a test doc of fold 1". `scripts/score_repro.py` chạy hai công cụ đó, không sửa, trên bản sao tạm của `data/checks/manifest_v0.9` có `test_docs` của fold 1 = các tài liệu của file. Kết quả: cả hai file 0 lỗi, 0 cảnh báo (đủ cặp, `gold` = nhãn manifest v0.9 ở mọi dòng); `eval.py` cho test 40,80 / 40,28 / 40,41 và dev 66,35 / 61,64 / 63,16 (intra / inter / all), trùng với `score_contract.py` và báo cáo. Báo cáo của `eval.py`: `runs/evidence/diffusECI_repro_fold1/diffusECI_repro_{test,dev}.eval.json`. TV4 dùng cho W3-TV4-01 (so với số repo, bỏ +1 smoothing).
- **[Review PR #16 của TV2, 2026-11-23] hai lỗ hổng kiểm tra, đã sửa:** (1) `score_repro.py` từng lấy `test_docs` từ chính file dự đoán, nên file mất trọn một tài liệu vẫn qua validate và F1 đổi (TV2 tái hiện: bỏ 703 dòng của một tài liệu test, F1 40,41 → 40,54, 0 lỗi). Nay `--expect` là bắt buộc: `dev_topics` (test = 25 tài liệu topic 37/41 của manifest) hoặc `dev_md5:<hash>` (dev KFold: md5 của danh sách `<topic>/<doc_id>` phải bằng `dev_md5` in trong log train, fold 0 = `0373a1c920`). (2) `to_predictions.py` gộp mọi dòng trùng cặp không thứ tự, kể cả hai dòng cùng chiều có `pred` mâu thuẫn; nay chỉ gộp A→B với B→A, dòng cùng chiều lặp lại thì báo lỗi. Test hồi quy: `scripts/test_score_repro.py`, `scripts/test_to_predictions.py` phần [1]. Số liệu không đổi (test 40,41, dev 63,16).

### 10.3 Một lệnh sau khi train: `scripts/predict_fold.sh` và mục 7 của notebook (Tuần 3, 2026-11-16)

`bash scripts/predict_fold.sh <run dir>` với cùng biến môi trường như `run_fold.sh` (`ESC_DIR`, hoặc `MANIFEST_DIR` + `MANIFEST_FOLD`; `BASELINE=roberta`): tìm checkpoint tốt nhất (file `.ckpt` duy nhất không phải `last.ckpt`) → `predict_pairs.py` → `to_predictions.py` → P/R/F1 intra / inter / all (đơn vị là cặp manifest không thứ tự, không smoothing). Setting manifest: `python -m eval.validate_predictions` rồi `python -m eval.eval --folds <k>` (script chấm chung, ghi `fold<k>.eval.json`). Setting original: `scripts/score_contract.py`, công cụ tạm chỉ giữ cho reproduce, vì `eval.py` lấy gold từ manifest và chỉ chấm `test_docs` của một fold manifest, còn reproduce chấm topic 37/41 (hoặc dev KFold) bằng nhãn repo. Trên cùng một file fold manifest hai script cho cùng P/R/F1 (kiểm 2026-11-23, mục 10.4).

| Setting | Dự đoán | File giao ước | Gold |
|---|---|---|---|
| reproduce (`ESC_DIR=.../v0.9`) | test (topic 37/41) và dev (KFold fold 0) | `<run>/predictions/<model>_repro_{test,dev}.jsonl` trên `data/checks/manifest_v0.9` | nhãn repo (`--gold input`) |
| manifest | test_docs của fold | `<run>/predictions/<model>/fold<k>.jsonl` | nhãn manifest |

`QUICK=1` chỉ lấy 2 tài liệu mỗi tập để thử cả chuỗi trong vài phút. Notebook (`colab_run.ipynb`, mục 5 và 7): `TASK = 'predict'` chỉ chạy dự đoán trên run đã có (Add Input output phiên train cuối); `TASK = 'train'` tự chạy mục 7 khi run train xong hẳn (`exit_status: 0`). Mục 7 chạy `QUICK` trước rồi mới chạy đầy đủ. `SETTING` / `MANIFEST_FOLD` / `BASELINE` chọn setting như trên.

Đã kiểm trên CPU bằng `predict_pairs.py` giả (sinh dòng từ reader gốc hoặc manifest), các bước còn lại chạy thật: reproduce QUICK và đầy đủ (9.514 cặp test, 10.876 mẫu dev → 10.864 cặp), manifest fold 2 và 3 cho cả `diffusECI` và `roberta_base` (file qua `validate_predictions`); chạy chính code của ô 5 và mục 7 của notebook với `get_ipython` giả cho `TASK = 'predict'` (manifest + baseline, reproduce) và `TASK = 'train'` với `exit_status` 3 (bỏ qua mục 7) và 0 (chạy mục 7).

**[ĐÃ CHẠY 2026-11-17] trên Kaggle:** notebook `TASK = 'predict'`, `SETTING = 'reproduce'`, `SPLITS = 'test'`, `BRANCH = 'tv1/w3-predict-notebook'` (`316dfac`), Add Input output phiên 4 (`restore ... (4 sessions)`). QUICK rồi chạy đầy đủ không lỗi, cả phiên khoảng 15 phút GPU (mục 7: 846 giây). Ra `diffusECI_repro_test.jsonl` 9.514 cặp, P/R/F1 all 0,3782 / 0,4338 / 0,4041.

### 10.4 Chấm điểm bằng `eval/eval.py` (W3-TV1-00, 2026-11-23)

Sprint 3 yêu cầu `predict_fold.sh` chấm bằng script chung. Setting manifest giờ chạy `python -m eval.validate_predictions` rồi `python -m eval.eval --pred <run>/predictions/<model_id> --folds <k>` (từ thư mục gốc repo, ghi `<run>/predictions/<model_id>/fold<k>.eval.json`). `scripts/score_contract.py` chỉ còn dùng cho reproduce (lý do ở mục 10.3).

Kiểm trên CPU, manifest v1.0: `predict_fold.sh` chạy thật với `predict_pairs.py` giả (dự đoán ngẫu nhiên trên các cặp manifest của fold), fold 1 và 3, `diffusECI` và `roberta_base`. Cả 4 file qua `validate_predictions` (0 lỗi, 0 cảnh báo), và P/R/F1 intra / inter / all của `eval.py` trùng với `score_contract.py` ở cả 4 file (vd. fold 1 `diffusECI`: all 52,53 / 67,07 / 58,92 ở cả hai bên). `QUICK=1` (fold 2) chạy hết chuỗi: `eval.py` cảnh báo 8.710 / 10.559 cặp thiếu được tính là pred = 0, như dự kiến với 2 tài liệu.

## 11. Quyết định đã chốt với TV4 (2026-11-13)

**1. Backbone** (mã dùng `roberta-large`: `arguments.py:24`, `params.log:13`). Tài liệu nhóm (phân công 3.2, đặc tả 1.2, `ai_rules.md`) ghi large từ 2026-11-14; chỉ sprint 1 cũ còn ghi base (TV4, 2026-11-16).
- [ĐÃ KIỂM 2026-11-16] Paper (mục Hyperparameters) ghi **RoBERTa-base**, 12 lớp, batch 32, ε_θ 8 lớp, lr 5e-5, khác `params.log` (large, batch 16, `diff_depth` 2). Vì `params.log` khớp số công bố, **reproduce v0.9 giữ large theo mã**; báo cáo ghi khác biệt này (reproduce_diffusECI.md, nguồn 11). Ablation "RoBERTa" của paper (Table 3: 42,2 F1 Intra+Inter) nhiều khả năng là bản base.
- [TV4 CHỐT 2026-11-18, thay quyết định 2026-11-16] **Benchmark v1.5 dùng `roberta-base` cho cả DiffusECI và baseline RoBERTa** (DiffusECI tắt diffusion), mỗi mô hình 5 fold (mục 12). Hai mô hình cùng backbone và cùng siêu tham số nền, nên so sánh trên benchmark là **bật/tắt diffusion**; chỉ khi so với lần reproduce (large) mới khác backbone.
- [TV4 CHỐT 2026-11-19, phương án (a)] Nếu G1 chọn base: **DiffusECI-base = cấu hình `params.log:28-35`, chỉ đổi `encoder_lr` 3e-6 → 5e-5 theo paper**, giữ `diff_depth` 2 và batch 16. Mã tách 3 nhóm lr (`trainer.py:64-77`: encoder / mạng diffusion / `proj` + `predictor`); `diff_lr` và `head_lr` đã là 5e-5, nên cả mô hình dùng một lr 5e-5, khớp câu "5e-5 for the learning rate" của paper (mục Hyperparameters). Không dùng ε_θ 8 lớp / batch 32 của paper vì không có log đối chiếu và vì ngân sách. Baseline `roberta_base` dùng cùng lr 5e-5, không dò lr. Nếu G1 chọn large: giữ nguyên `params.log`.
- Bảng tài nguyên ghi rõ: DiffusECI reproduce dùng large; DiffusECI và baseline trên benchmark dùng base; iLIF dùng BERT-base.
- [ĐÃ KIỂM] Batch 16 hết VRAM trên T4 với large; dùng batch 8 × tích luỹ 2 (đỉnh 14,9 GB VRAM, `runs/diffusECI_repro_fold1.yaml`). Với base, đỉnh khoảng 5 GB (mục 12).

**2. Reproduce theo đúng mã gốc**: test = topic 37/41, dev = KFold(5) trên tài liệu còn lại, seed 1741. Benchmark v1.5 chạy theo manifest.
- Chính tác giả để lại `# TODO: Fix the data split to public (val: 2 last topic, train-test: 5 folds)` (`data_preparer.py:127`) → số trong paper có thể đến từ cách chia khác với mã. Đây là một nguồn chênh lệch, đưa vào mục giải thích chênh lệch (D7).
- `config.ini` để `n_fold = 1`, `params.log` dùng `n_fold=5`. **Bắt buộc: n_fold=1 (fold 0). Còn GPU thì chạy đủ 5.**
- Siêu tham số lấy từ `params.log`, không lấy từ `config.ini` (config riêng của nhóm chỉ đặt `datasets/seed/n_fold/num_labels`).

**3. Báo cả F1 dev và F1 test, ghi nhãn rõ.**
- Repo mặc định in **trung bình F1 dev tốt nhất** qua các fold. Số Inter 60.8 trong `params.log:13-14` là F1 dev với `testing=False` → đặt số dev của nhóm cạnh số này để kiểm tra chạy đúng.
- F1 test trên topic 37/41 chỉ có khi chạy `--testing`.
- Intra và Inter là **hai lần chạy riêng** (`--intra` / `--inter`), không tách từ một lần chạy. Mỗi cột trong bảng ghi rõ đến từ lần chạy nào (3 cấu hình: Intra-only, Inter-only, Intra+Inter, mỗi cấu hình một khối siêu tham số trong `params.log`).
  - Lưu ý khi đọc số: theo mục 2, lần chạy “Intra-only” có 655 cặp dương khác câu và lần chạy “Inter-only” có 1.763 cặp dương cùng câu (v0.9). Ghi điều này cạnh bảng reproduce.
- Metric của repo cộng thêm 1 (+1 smoothing, `trainer.py:127-129`). Số trên bảng so sánh chính tính bằng `eval/eval.py` chung, không lấy số repo tự in.

**4. Cặp chỉ có trong `.tab` và 55 cặp hai chiều** (quyết định cuối cùng tại G1, W2-TV4-03):
- Ý kiến TV4: **nên tính** các cặp chỉ có trong `.tab` (gồm cả cặp cùng câu), nếu G1 xác nhận các repo đều dùng `.tab` (DiffusECI có dùng; iLIF thì TV2 kiểm). Manifest v0.1 thiếu nhiều cặp inter so với paper (655 so với 3.855); giả thuyết là phần thiếu là phần mở rộng theo đồng tham chiếu.
  - **Bằng chứng từ mục 8 (v0.9):** PLOT_LINK khác câu trong XML = **655**, đúng bằng số của manifest v0.1; cặp dương khác câu trong `.tab` = **3.839**. Như vậy phần chênh 655 → khoảng 3.855 đến từ `.tab` (đồng tham chiếu đã mở rộng). Tương tự cặp cùng câu: XML 1.588, `.tab` 1.763.
- 55 cặp hai chiều: manifest (thiết lập existence) gộp A→B và B→A thành một cặp, nhãn = 1 nếu chiều nào có quan hệ nhân quả (`build_manifest.py` đã làm vậy). **Khi reproduce không sửa mã gốc**: mã tạo hai mẫu riêng, mỗi chiều một mẫu.
  - Ảnh hưởng (v0.9, Intra+Inter): 55 cặp xuất hiện hai lần trên 70.634 mẫu (0,08%); trong đó 50 cặp có một chiều `NoRel`, một chiều nhân quả → nhãn mâu thuẫn, đều là cặp dương bị nhân đôi thành 1 dương + 1 âm. Ảnh hưởng tới F1 không đáng kể (tối đa khoảng 50 FP/FN trên toàn tập), nhưng giải thích vì sao số cặp của mã lớn hơn manifest đúng 55. v1.5: 57 cặp, 45 mâu thuẫn.

**5. Phiên bản ESC khi reproduce (2026-11-14, chờ TV4 xác nhận)**
- Mã gốc đọc **v1.5**: `data_preparer.py:131` và `data_reader.py:154` cứng đường dẫn `annotated_data/v1.5/`; `.tab` lấy từ `evaluation_format/full_corpus/v1.5/event_mentions_extended/` (`data_reader.py:155`). P1 chỉ đổi đường dẫn này sang biến `ESC_DIR`.
- Ba số công bố gần như trùng các dòng F1 trong `params.log` (`:14`, `:23`, `:32`), là log do chính mã này sinh ra, nên [giả thuyết] số công bố được đo trên v1.5. PDF paper (mục Evaluation Datasets) ghi **"ESL (version 0.9)"**, 258 tài liệu, 22 topic.
- Ngược lại, thống kê cặp nhân quả của paper (1.770 intra / 3.855 inter) khớp v0.9 (mã cho 1.765 / 3.845), không khớp v1.5 (2.090 / 4.206).
- **Đề xuất của TV1:** reproduce fold 0 trên **v0.9**, theo tài liệu nhóm và thống kê dữ liệu của paper; số trên v1.5 có từ benchmark manifest (Tuần 3). Việc mã đọc v1.5 được ghi là một nguồn chênh lệch trong `report/sections/reproduce_diffusECI.md`. Chạy v1.5 theo mã gốc: `ESC_DIR=.../annotated_data/v1.5` (thư mục run và cache tự tách theo phiên bản).

**6. Phạm vi GPU cho reproduce (TV4 chốt 2026-11-14)**
- Reproduce v0.9 chỉ chạy **một lần** `--intra --inter` cho fold đầu (mã gọi là fold 0, tài liệu gọi fold 1), resume qua nhiều phiên Kaggle. Không chạy hai lần `--intra`, `--inter` riêng và không chạy fold 2–5 trên v0.9. W2-TV1-02 chuyển sang đo thời gian để chốt benchmark v1.5 (mục 12).
- Hết quota GPU của TV1 thì TV3 chạy tiếp bằng tài khoản Kaggle của TV3 (SETUP.md, mục chuyển run).
- Số Intra / Inter lấy bằng cách **lọc dự đoán từng cặp theo `pair_type`** trên lần chạy Intra+Inter. Báo cáo phải ghi rõ đây là khác giao thức gốc (paper dùng ba lần chạy riêng, mỗi lần một bộ siêu tham số). Cần script xuất dự đoán từng cặp từ checkpoint tốt nhất (repo không lưu, mục 10.4).

**7. Xuất dự đoán từng cặp và cờ tắt diffusion (2026-11-15)**
- `scripts/predict_pairs.py` (`34697e2`) dựng lại mẫu bằng chính mã gốc: cùng `load()` (seed 1741 như `main.py:59`), gọi `EREDataModule.transfrom` cho từng tài liệu, nên mẫu thứ k của tài liệu ứng với khoá quan hệ thứ k. Suy luận lặp lại `test_step` (`trainer.py:271-296`) dưới fp16 autocast, không xáo, giữ xác suất lớp nhân quả. Kiểm tra cách chia: script in `dev_md5`, phải trùng log train (fold 0: `0373a1c920`).
- **Dự đoán có yếu tố ngẫu nhiên:** DDIM bắt đầu từ `torch.rand` (`trainer.py:114`), nên cùng checkpoint mà khác seed hoặc khác thứ tự batch sẽ cho dự đoán hơi khác. Script đặt seed cố định (mặc định 1741) và ghi vào summary. F1 test do `main.py` in ra (test loader xáo, `data_modules.py:209`) có thể lệch nhẹ so với số của script.
- **`--use_diffusion False` không có tác dụng:** `trainer.py:27` đọc `params.use_diffusion`, nhưng `trainer.py:33` đặt lại `self.use_diff = True`. Baseline RoBERTa (W3-TV1-03) cần một patch riêng bỏ dòng này (hoặc tương đương), ghi vào CHANGES.md.

## 12. Thời gian huấn luyện và ngân sách GPU cho G1 (W2-TV1-02)

Mốc đã đo là DiffusECI `intra_inter` trên ESC v0.9, fold 1 (upstream fold 0), seed 1741.
Lần chạy Kaggle dùng **một** Tesla T4 15.360 MiB (`--devices 0`), `16-mixed`, batch 8 và tích lũy gradient 2.
Qua bốn phiên resume, 35 epoch mất **2.173 phút (36,2 giờ/fold)**, tương đương **62,1 phút/epoch** theo thời gian thực.
Số trung bình gồm cả warm-up, đánh giá dev mỗi epoch, chi phí khởi động/resume và lần test cuối.
Đỉnh VRAM là **14.877 MiB** và đỉnh RAM máy là **19,7 GB**. Suy luận từng cặp từ checkpoint tốt nhất chạy riêng,
mất **9,8 phút** trên 9.514 cặp test, chưa tính thời gian nạp checkpoint.
Nguồn: [run card và số theo từng phiên](https://github.com/Tuna-ble/ECI_NLP/blob/d8aed2d712d81a786369c55b449f33a90b96dadb/runs/diffusECI_repro_fold1.yaml).

| Cấu hình | Giờ/epoch | Giờ/fold | Bằng chứng hoặc điều kiện để đo |
|---|---:|---:|---|
| DiffusECI `roberta-large`, 1×T4, fp16 | 1,03 | 36,2 | Đo đủ 35 epoch trên v0.9. Batch 16 trên một T4 đã gặp OOM trong smoke test, nên lần chạy chính dùng batch 8 × tích lũy 2. |
| DiffusECI `roberta-large`, 1×T4, fp32 | — | — | Không đo theo quyết định của TV4. Mã gốc dùng `16-mixed`. |
| DiffusECI `roberta-large`, 2×T4, fp16 | — | — | Không đo theo quyết định của TV4. Ưu tiên quota cho reproduce và benchmark. |
| DiffusECI `roberta-base`, 1×T4, fp16 | 0,441 | ~15,61 | Đo một epoch trên manifest v0.2 fold 1, có diffusion ngay từ đầu. Ước tính ~46,8 giờ cho 3 fold hoặc ~78,0 giờ cho 5 fold. |
| Baseline `roberta_base`, 1×T4, fp16 | 0,263 | ~9,24 | Đo một epoch trên cùng manifest và T4, tắt diffusion cả train/dev/test. Ước tính ~27,7 giờ cho 3 fold hoặc ~46,2 giờ cho 5 fold. |

Nếu lấy lần chạy v0.9 làm mốc lập ngân sách tạm, DiffusECI `large` trên một T4 cần khoảng **109 giờ GPU cho 3 fold**
hoặc **181 giờ GPU cho 5 fold**. Đây là phép nhân từ 2.173 phút/fold.

### Quyết định của TV4 cho G1 (18/11/2026)

- **W2-TV1-02:** Hai phép đo RoBERTa-base bên dưới hoàn tất phạm vi đo đã chốt. Bỏ thử `large` fp32 và 2×T4.
- **Reproduce ESC v0.9:** Dùng `roberta-large` theo cấu hình mã gốc.
- **Benchmark ESC v1.5:** Chạy riêng **DiffusECI (RoBERTa-base)** giữ diffusion và **RoBERTa-base** tắt diffusion, mỗi mô hình **5 fold**. Chỉ khởi chạy benchmark chính thức sau khi `manifest-v1.0` được đóng băng. Cập nhật dự toán theo dữ liệu cuối cùng.
- **Ngân sách tạm:** Khoảng **124,2 giờ GPU** cho cả hai mô hình, gồm **123,18 giờ train + dev** và **1,06 giờ test upstream**. Phân theo mô hình, khoảng **78,0 giờ** cho DiffusECI-base và **46,2 giờ** cho baseline. Cần dành thêm thời gian cho xuất dự đoán từng cặp, lưu checkpoint và gián đoạn hoặc resume phiên.
- **Báo cáo:** Ghi rõ `DiffusECI (RoBERTa-base)` trong bảng v1.5 và ghi backbone trong run card. Việc đổi backbone nhằm đáp ứng ngân sách và giữ đủ 5 fold. Số đo thời gian chưa xác định chênh lệch F1 với `roberta-large`. Khi hai mô hình cùng dùng base, giữ các thiết lập nền tương ứng để so sánh bật và tắt diffusion.

### Quyết định của TV4 ngày 19/11/2026 (áp dụng nếu G1 chọn base)

- **Learning rate (phương án a; `encoder_lr` đã đổi về 3e-6 ngày 23/11, xem mục dưới):** DiffusECI-base = `params.log:28-35`, backbone `roberta-base`, `encoder_lr` 5e-5 theo paper; không dùng ε_θ 8 lớp / batch 32 vì không có log đối chiếu và vì ngân sách (mục 11.1). Ghi vào phần giải thích chênh lệch (D7). Nếu G1 chọn large thì giữ nguyên `params.log`.
- **Baseline `roberta_base`:** lr 5e-5 như DiffusECI-base. Baseline chạy **cùng mã DiffusECI**, chỉ bỏ phần diffusion (`models/baselines/roberta_pair/no_diffusion.py`), giữ batch, số epoch (35) và cách chọn checkpoint theo F1 dev (`hp_metric`, `main.py:123-131`). Khác biệt duy nhất ở đầu phân loại là nhánh không diffusion của mã gốc (`trainer.py:200-203`): `predictor` nhận thẳng hai vector trigger, không qua `proj` (`proj` chỉ dùng để ghép latent của diffusion). Nếu G1 chọn base, baseline được trình bày là **ablation "RoBERTa" (Table 3 của paper)**; nếu G1 chọn large, vẫn trình bày là baseline PLM-base như trước.
- **Batch 16, không tích luỹ** cho mọi fold của cùng một mô hình trên v1.5; run card ghi `batch: 16, grad_accum: 1`; reproduce v0.9 vẫn là 8 × 2. Đã kiểm trên mã: loss là `CrossEntropyLoss` trung bình theo batch; Lightning 2.0.4 chia loss mỗi micro-batch cho `accumulate_grad_batches` (`loops/optimization/automatic.py:81`) và scheduler cosine (warmup 100 bước) lấy tổng bước từ `trainer.estimated_stepping_batches`, tính theo bước optimizer. Hai cách có cùng số lần cập nhật. **Phần dư cuối epoch với 8 × 2:** Lightning vẫn bước optimizer ở micro-batch cuối của epoch ("Lightning steps on the final batch", `loops/training_epoch_loop.py:290`), không bỏ và không dồn sang epoch sau; vì loss vẫn chia 2 nên bước đó chỉ có nửa trọng số gradient. Ở reproduce v0.9 fold 0 (50.244 mẫu train, 6.281 micro-batch, micro-batch cuối có 4 mẫu) điều này xảy ra 1 lần trên 3.141 bước mỗi epoch; với batch 16 không còn vấn đề này. Nếu G1 chọn large thì đo lại VRAM trước khi dùng batch 16 (large batch 16 đã OOM trên T4).
- **Chạy 2 fold song song trên máy Kaggle 2 × T4:** đo thử khoảng 1 giờ trước. Mỗi tiến trình ghim GPU bằng `CUDA_VISIBLE_DEVICES=0` / `=1` (bên trong tiến trình, GPU đó là chỉ số 0, nên `--devices 0` của `run_fold.sh` vẫn đúng), có thư mục output, log, checkpoint riêng, giữ seed. Đo với `num_workers` 8 của mã gốc (`data_modules.py:186, 197, 208`); chỉ khi mỗi tiến trình chậm hơn 30% so với chạy một mình mới thêm patch P5 (một biến môi trường, mặc định 8, ghi `CHANGES.md`; không ảnh hưởng kết quả nên không ghi vào D7). Nếu chậm hơn mức đó và P5 không giúp thì chạy tuần tự.

### Quyết định của TV4 ngày 23/11/2026: `encoder_lr` 5e-5 sập sau epoch 0, đổi về 3e-6

**Chuyện đã xảy ra.** Run DiffusECI-base fold 1 đầu tiên trên manifest v1.0 (repo `d11699f`, notebook mục 5 với `MANIFEST_FOLD = [1, 2]`, fold 1 trên GPU 0, `encoder_lr` 5e-5, batch 16 × 1) có dev F1 **0,0028** sau epoch 0, confusion `[[0 708] [0 8239]]`: mô hình đoán toàn bộ là NoRel. Luật của mã gốc `if F1 < 0.1: trainer.should_stop = True` (`trainer.py`, `on_validation_epoch_end`) dừng train; `main.py` vẫn test rồi thoát mã 0. Phiên 2 resume, train epoch 1, ra đúng dev F1 0,0028 và dừng lại. Test F1 0,0017 (metric upstream), `eval/eval.py` cho tp = 0. Mỗi phiên 23 phút. Kaggle báo "Successfully ran" cả hai lần. Bằng chứng: `runs/evidence/diffusECI_fold1_lr5e-5/`. Fold 2 chạy song song trên GPU 1 cùng cấu hình; file của fold 2 chưa được tải về để kiểm.

**Mốc so sánh.** Lượt đo thời gian 18/11 (bảng dưới, `encoder_lr` 3e-6, batch 8 × 2, warm-up 0, manifest v0.2) đạt dev F1 0,31 sau một epoch (`epoch=0-hp_metric=0.31.ckpt`). Hai lượt khác nhau cả về batch, warm-up và phiên bản manifest, nên đây chưa phải so sánh sạch.

**Quyết định:**
1. **`encoder_lr` 3e-6** (giá trị trong `params.log`); `diff_lr` và `head_lr` giữ 5e-5. Không thử trước nhiều mức lr. Theo nguyên tắc "theo mã khi mã và paper khác nhau", giống lúc chọn backbone. Run thật tự dừng sau epoch 0 nếu dev F1 < 0,1, nên epoch đầu của run thật đóng vai trò chạy thử.
2. Không chọn lr theo dev F1 của epoch 0: chỉ một epoch, một seed, lr gần như chưa giảm, nên không nói được kết quả cuối.
3. Áp chung cho **DiffusECI-base và baseline `roberta_base`**. `run_fold.sh` bỏ dòng đặt 5e-5 cho `roberta-base`, nên cả hai nhận đúng `params.log`.
4. Thêm kiểm tra cách run kết thúc, phân biệt PAUSED do hết thời gian phiên (mã 3, bình thường) với dừng sớm do F1 < 0,1 (lỗi, mã 4, patch P5 trong `CHANGES.md`). `run_fold.sh` cũng từ chối resume một run đã dừng sớm, hoặc một thư mục run có `last.ckpt` được train với siêu tham số khác (mã 5). Notebook in ý nghĩa mã thoát và báo lỗi ở cuối mục 7, để phiên Kaggle hiện lỗi.
5. Nếu epoch 0 với 3e-6 vẫn có dev F1 < 0,1 thì dừng và báo TV4; khi đó mới thử 1e-5 / 5e-6 bằng mục 5b của notebook (1 epoch mỗi giá trị, giữ nguyên lịch lr của run thật, chỉ đọc dev F1).
6. Báo TV4 dev F1 sau epoch 0 và sau epoch 5 (lúc bật diffusion; luật 0,1 cũng áp ở đó).

Log run 5e-5 được giữ làm bằng chứng cho phần chênh lệch so với paper (paper ghi lr 5e-5 cho RoBERTa-base).

### Quyết định của TV4: giữ 35 epoch cho cả 5 fold

23/11: giữ 35 epoch; best epoch 10–17, overfit được xử lý bằng chọn checkpoint theo dev.

- Áp dụng cho cả DiffusECI-base và baseline `roberta_base`. Fold 3–5 chạy đúng cấu hình của fold 1–2.
- Ở fold 1–2, checkpoint tốt nhất theo dev F1 rơi vào epoch 17 (fold 1) và epoch 10 (fold 2). Sau đó dev F1 đi ngang, còn `task_loss` giảm gần 0, tức mô hình overfit. Test dùng checkpoint tốt nhất theo dev, nên các epoch sau chỉ tốn thời gian chứ không đổi kết quả.
- Không giảm số epoch giữa chừng. Lý do thứ nhất: nếu đổi thì 5 fold không còn đồng nhất, muốn đồng nhất lại phải chạy lại fold 1–2 (khoảng 26 giờ quota). Lý do thứ hai: chọn số epoch theo đường dev của fold 1–2 cũng là một kiểu dò siêu tham số, mà nhóm đã chốt không dò.
- Kết quả test sẽ báo cáo dạng trung bình ± độ lệch chuẩn qua 5 fold, vì fold 1 và fold 2 chênh nhau nhiều (test F1 23,96 và 36,56). Recall inter thấp ở fold 1 và chênh lệch dev/test để dành cho phần phân tích lỗi.

### Đo hai cấu hình RoBERTa-base theo yêu cầu của TV4

Ngày 18/11/2026, cả hai lượt hoàn thành với `exit_status: 0` trên Kaggle, cùng GPU Tesla T4 (`--devices 0`) và
manifest ESC v1.5 v0.2 fold 1. Mỗi lượt dùng `16-mixed`, batch 8 × tích lũy 2, seed 1741 và `intra_inter`.
Hai log đều ghi 5.628 batch train, 1.119 batch dev và 1.586 batch test. Lượt giữ diffusion chạy trước và ghi `diff_loss`.
Lượt baseline chạy sau qua `no_diffusion.py`, dùng lại cache và chỉ ghi `task_loss`.

| Cấu hình | Train | Dev | Train + dev | Test upstream | Cả lượt | Đỉnh VRAM |
|---|---:|---:|---:|---:|---:|---:|
| DiffusECI `roberta-base`, giữ diffusion | 17:37 | 08:48 | 26:26 | 11:25 | 39:04 | 5.111 MiB |
| Baseline `roberta_base`, tắt diffusion | 15:03 | 00:45 | 15:48 | 01:20 | 17:37 | 4.901 MiB |

Train, dev và test lấy từ thanh tiến độ. Cột train + dev lấy tại lúc hoàn tất epoch, bao gồm phần chuyển giữa hai giai đoạn.
Cột cả lượt tính từ `start` đến `end` trong `run_meta.txt`, gồm khởi động và test. Dự toán mỗi fold lấy
`35 × thời gian train/dev mỗi epoch + thời gian test`; với DiffusECI-base, phép ngoại suy tính cả năm epoch warm-up
theo tốc độ epoch có diffusion vì chưa đo warm-up riêng. Các fold khác có số cặp khác fold 1, nên tổng giờ là dự toán
theo fold 1. Số `large` ở trên dùng giao thức v0.9 và chỉ làm mốc ngân sách. Điểm smoke test thuộc metric upstream sau một epoch.

Nguồn: [log trích và SHA256 của bốn file gốc](../../runs/evidence/w2_roberta_timing/timing_excerpts.txt),
[run card DiffusECI-base](../../runs/diffusECI_w2_base_timing.yaml), [run card baseline](../../runs/roberta_base_w2_timing.yaml).

Trên Kaggle, chọn T4, đặt `BRANCH = 'tv1/w3-predict-notebook'` (lúc đo, 19/11; nhánh đã merge vào main qua PR #18 và đã xoá, nay dùng `'main'`) ở mục 3 của `colab_run.ipynb`, chạy mục 1–4,
rồi chạy cell dưới đây thay cho mục 5. Hai lượt dùng chung môi trường và cache.

```python
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

repo = Path(REPO_DIR)
manifest = repo / 'data' / 'manifest'
env = dict(os.environ, PYTHON=str(Path(ENV_DIR) / 'bin' / 'python'),
           MANIFEST_DIR=str(manifest), MANIFEST_FOLD='1', MODEL='roberta-base')
env.pop('LOAD_CKPT', None)
print('Manifest:', (manifest / 'VERSION').read_text().strip())
stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
for name, baseline in (('diffus-base', ''), ('roberta-no-diffusion', 'roberta')):
    run_env = dict(env, BASELINE=baseline, RUN_TAG=f'w2-timing-{name}-{stamp}')
    subprocess.run(
        ['bash', str(repo / 'models/diffusECI/scripts/run_fold.sh'), 'intra_inter',
         '--num_epochs', '1', '--encoder_warm_up', '0', '--batch_size', '8',
         '--gradient_accumulation_steps', '2'],
        env=run_env, check=True,
    )
```

Đường dẫn tới `train.log` và `run_meta.txt` của mỗi lượt được in ở dòng `[run_fold] run dir:`.

### Đo thử 2 fold song song trên Kaggle 2 × T4 (W3-TV1-02 bước 2, 2026-11-21)

Notebook `pilot_parallel.ipynb` (ngoài repo), repo `bc56890`, manifest v1.0, DiffusECI `roberta-base`, seed 1741, `num_workers` 8 của mã gốc, mỗi tiến trình một `CUDA_VISIBLE_DEVICES` và một thư mục run riêng. Bằng chứng: `runs/evidence/w3_pilot_parallel/` (`pilot_summary.json` của notebook, `console_excerpts.txt` có SHA256 của 5 log console gốc và bản ghi tiến độ cuối của mỗi tiến trình).

| Pha | Fold, GPU | Batch | it/s | mẫu/s | VRAM (nvidia-smi) |
|---|---|---|---:|---:|---:|
| A: một mình | 1, GPU 0 | 8 × 2 | 5,57 | 44,6 | 4.943 MiB |
| B: một mình | 1, GPU 0 | 16 × 1 | 2,62 | 41,9 | 7.747 MiB |
| P: một mình (chuẩn bị cache fold 2) | 2, GPU 1 | 16 × 1 | 2,83 | 45,3 | 7.819 MiB |
| C: song song | 1, GPU 0 | 16 × 1 | 2,62 | 41,9 | 7.747 MiB |
| C: song song | 2, GPU 1 | 16 × 1 | 2,87 | 45,9 | 7.825 MiB |

- **Song song không chậm hơn:** fold 1 2,62 it/s ở cả B và C (chậm 0%), fold 2 2,87 so với 2,83 khi chạy một mình. RAM khi chạy song song 5,5 / 32 GB. Ngưỡng của TV4 là chậm hơn 30%, nên **chạy song song, không cần patch P5**.
- **Giới hạn của phép đo:** mỗi pha chỉ đo khoảng 2 phút train ổn định (A 399 bước, B 361, C 356 / 391), không phải 1 giờ liên tục; tốc độ một mình của fold 2 chỉ có 35 bước (pha P chủ yếu để tạo cache trước pha C). Không đo bước dev / test. Kết luận cần kiểm lại bằng thời gian epoch thật của fold 1–2 trong benchmark.
- **Notebook (2026-11-23):** `colab_run.ipynb` mục 5 nhận `MANIFEST_FOLD = [1, 2]` (setting manifest): hai tiến trình `run_fold.sh`, `CUDA_VISIBLE_DEVICES` 0 / 1, thư mục run, cache và log console riêng (`$ECI_DRIVE_DIR/diffusECI/console_<run>_<giờ>.out`), fold thứ hai khởi động sau 3 phút để hai tiến trình không cùng tải `roberta-base` vào một HF cache; ô in tiến độ mỗi 10 phút và exit code của từng fold. Mục 6 và 7 lặp qua từng run; mục 7 chỉ dự đoán fold đã train xong (exit 0), lần lượt trên GPU 0. Cần máy 2 GPU (kiểm `nvidia-smi -L`). Đã kiểm trên CPU bằng chính code của ô 5, 6, 7 với `get_ipython`, `nvidia-smi`, `run_fold.sh`, `predict_fold.sh` giả: 2 fold song song (DiffusECI và `BASELINE = 'roberta'`), 1 fold, reproduce, `TASK = 'predict'` cho 2 fold, fold trùng (báo lỗi), một fold PAUSED (mục 7 bỏ qua fold đó).
- **16 × 1 chậm hơn 8 × 2 khoảng 6%** (41,9 so với 44,6 mẫu/s; một epoch train fold 1: 2.814 / 2,62 ≈ 17,9 phút so với 5.628 / 5,57 ≈ 16,8 phút). Vẫn dùng 16 × 1 theo quyết định G1 (cùng batch cho mọi fold v1.5).
