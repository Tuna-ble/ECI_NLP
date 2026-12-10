# Reproduce DiffusECI trên ESC v0.9 (nháp, W2-TV1-03)

> Trạng thái: **bản đủ để review** (cập nhật 2026-11-23). Train fold 0 xong (4 phiên Kaggle); đã có F1 dev và F1 test cho Intra / Inter / Intra+Inter từ dự đoán từng cặp, và chi phí. Mục 3.0 (W3-TV1-04) tóm tắt các nguồn chênh lệch kèm trạng thái kiểm chứng. Cập nhật 2026-11-27, mục 3.1 đã có kết quả benchmark đủ 5 fold cho DiffusECI-base và RoBERTa-base.
> Mọi tham chiếu `file:dòng` tính trong `models/diffusECI/upstream/` (commit gốc `0330e28`), trừ khi ghi khác.

## 1. Thiết lập

| Mục | Paper (Man et al., AAAI 2024) | Nhóm reproduce |
|---|---|---|
| Dữ liệu | ESC **v0.9** (paper ghi rõ ở mục Evaluation Datasets); **mã gốc đọc v1.5** (nguồn 9) | ESC v0.9, `tommasoc80/EventStoryLine@46edefe` (TV4 chốt reproduce trên v0.9, `NOTES.md` mục 11.6) |
| Mã | — | `hieum98/DisfusECI@0330e28` + patch P1–P4 (`models/diffusECI/CHANGES.md`) |
| Backbone | **RoBERTa-base** (12 lớp, 12 head; mục Hyperparameters). Mã và `params.log` dùng `roberta-large` (nguồn 11) | `roberta-large` (`arguments.py:24`, `params.log:13`), theo mã |
| Siêu tham số | Mục Hyperparameters: ε_θ là transformer K = 8 lớp, 8 head; AdamW lr 5e-5; T = 1000, L = 100 bước lấy mẫu; β tuyến tính 1e-4 → 0,02. Không nêu số epoch | khối Intra+Inter trong `params.log:28-35` (`scripts/run_fold.sh`): `diff_depth` 2, lr encoder / diffusion / head = 3e-6 / 5e-5 / 5e-5, 30 epoch + 5 epoch warm-up encoder, T = 1000, L = 100 |
| Batch | 32 (paper); 16 (`params.log:13`) | 8 × tích luỹ gradient 2 = 16 hiệu dụng (batch 16 hết VRAM trên T4) |
| Chia dữ liệu | Paper: 2 topic cuối làm **dev**, 5-fold CV trên 20 topic còn lại. Mã: 2 topic cuối (37, 41) làm **test**, dev là KFold(5) theo tài liệu, seed 1741 (nguồn 2) | như mã, sau P3 (thứ tự file đã sắp xếp) |
| Số fold | `params.log`: `n_fold=5` | chỉ fold 0 (TV4 chốt 2026-11-14: không chạy fold 1–4 trên v0.9) |
| Phần cứng | Không nêu trong bài (paper dẫn tới reproducibility checklist ở Appendix, không có trong bản proceedings) | 1 × T4 16 GB trên Kaggle, fp16 mixed precision, 4 phiên resume (`runs/diffusECI_repro_fold1.yaml`) |
| Độ đo | F1 lớp nhân quả | (a) số repo tự in, chỉ để đối chiếu; (b) P/R/F1 không smoothing từ file dự đoán từng cặp bằng `eval/eval.py` chung qua `models/diffusECI/scripts/score_repro.py`; trùng từng chữ số với `scripts/score_contract.py` |

## 2. Kết quả (F1, %)

| Cấu hình | Paper (lần chạy riêng) | `params.log` | Nhóm — fold 0, dev | Nhóm — fold 0, test (37/41) | Chênh lệch |
|---|---:|---:|---:|---:|---:|
| Intra | 71,4 | 71,41 (`:23`) | **66,35** (P 66,88, R 65,82) | **40,80** (P 48,03, R 35,47) | −5,1 (dev) / **−30,6** (test) |
| Inter | 60,9 | 60,79 (`:14`) | **61,64** (P 58,27, R 65,43) | **40,28** (P 35,21, R 47,04) | +0,7 (dev) / **−20,6** (test) |
| Intra+Inter | 63,5 | 63,57 (`:32`) | **63,16** (P 60,93, R 65,56); 63,25* trong log train | **40,41** (P 37,82, R 43,38) | −0,3 (dev) / **−23,1** (test) |

P / R của paper (Table 1): Intra 65,3 / 78,3, Inter 61,9 / 59,9, Intra+Inter 63,0 / 64,1. Ablation "RoBERTa" (bỏ diffusion, Table 3, Intra+Inter): 39,3 / 45,5 / 42,2. Trên benchmark v1.5, nhóm chạy DiffusECI và baseline RoBERTa cùng dùng base, nên so sánh đó là bật/tắt diffusion (nguồn 11).

Cột test: dự đoán từng cặp của checkpoint tốt nhất (epoch 17/35) trên topic 37/41, không smoothing, đơn vị là cặp sự kiện không thứ tự (9.514 cặp: 1.348 intra, 8.166 inter; 544 cặp dương). Chạy bằng `scripts/predict_fold.sh` (notebook mục 7, Kaggle T4, suy luận 9,8 phút), chấm bằng `eval/eval.py` chung qua `models/diffusECI/scripts/score_repro.py` (`--manifest data/checks/manifest_v0.9 --expect dev_topics`): `validate_predictions` báo 0 lỗi, 0 cảnh báo trên 9.514 dòng của 25 tài liệu, và P/R/F1 trùng từng chữ số với `scripts/score_contract.py` dùng trước đó. File: `runs/evidence/diffusECI_repro_fold1/` (`diffusECI_repro_test.jsonl` theo giao ước mục 4, `.eval.json`, `.score.json`, `.summary.json`).
- **Kiểm chứng:** tính lại theo độ đo của repo (+1 smoothing) trên cùng dự đoán ra 0,4051282051282052, **trùng từng chữ số** với dòng `RESULT IN FOLD 0` của `main.py` lúc train. Như vậy `predict_pairs.py` tái lập đúng bước test của mã gốc. `dev_md5` trùng lần train (`0373a1c920`).
- **Nhãn gold:** dùng nhãn của repo (`--gold input`); trên cả 9.514 cặp, nhãn này trùng nhãn manifest v0.2 (`data/checks/manifest_v0.9`).
- Ở topic 37/41 không có cặp nào mã gốc tạo theo hai chiều, nên mẫu của repo và cặp không thứ tự là một.

\* Số repo tự in (+1 smoothing, nguồn 5). Dev: epoch tốt nhất 17/35; epoch 18–34 không tốt hơn. Cùng độ đo đó, test là 40,51 (P 37,92, R 43,49).

Cột dev: dự đoán từng cặp của cùng checkpoint (epoch 17) trên 47 tài liệu dev của fold 0 (KFold theo tài liệu, không trùng tài liệu nào với test). 10.876 mẫu của repo gộp thành 10.864 cặp (12 cặp mã gốc tạo theo hai chiều); 935 cặp dương; nhãn gold trùng manifest v0.2 trên mọi cặp. Chạy bằng notebook `TASK = 'predict'`, `SPLITS = 'dev'` trên Kaggle T4 (TV4, 19/11), suy luận 10,3 phút. Tính lại theo độ đo repo (+1 smoothing) trên dự đoán này được 62,97, so với 63,25 trong log train: lệch 0,28 điểm, do DDIM lấy mẫu từ `torch.rand` nên dự đoán phụ thuộc trạng thái RNG (nguồn 13). File: `runs/evidence/diffusECI_repro_fold1/diffusECI_repro_dev.*`, `pairs_dev.jsonl.summary.json`.

**F1 test thấp hơn F1 dev khoảng 23 điểm.** Cùng một checkpoint, dev (KFold trên 20 topic) được 63,25, còn hai topic 37/41 chỉ được 40,41 (40,51 theo độ đo repo). Khoảng cách có ở cả Intra (dev 66,35, test 40,80) lẫn Inter (dev 61,64, test 40,28). Số của paper (63,5) gần như trùng F1 dev của nhóm. Điều này củng cố nguồn 1: số công bố nhiều khả năng là F1 dev từ nhật ký tuning, không phải F1 trên tập test giữ riêng.

Ghi chú:
- Paper và `params.log` có **ba lần chạy riêng** (`--intra`, `--inter`, `--intra --inter`), mỗi lần một bộ siêu tham số. Vì giới hạn GPU, TV4 chốt nhóm chỉ chạy **một lần Intra+Inter** (bộ siêu tham số `params.log:28-35`). Hai dòng Intra và Inter của nhóm tính bằng cách lọc dự đoán từng cặp của lần chạy đó theo `pair_type`, rồi tính bằng `eval/eval.py`. Đây là **khác giao thức gốc** (nguồn 10).
- Smoke test 1 epoch (`runs/diffusECI_smoke.yaml`) có F1 test 30,5 (số của repo). Chỉ dùng để kiểm tra pipeline, không đưa vào bảng.

### Chi phí huấn luyện (fold 0, Intra+Inter, 35 epoch)

| Phiên (Kaggle) | Người chạy | Epoch | Thời gian | Đỉnh VRAM | Đỉnh RAM | F1 dev tốt nhất đến lúc đó |
|---|---|---|---:|---:|---:|---:|
| 1 | TV1 | 0–9 | 589 phút | 14.687 MiB | 10,0 GB | 60,9 (epoch 4) |
| 2 | TV1 | 10–17 | 533 phút | 14.877 MiB | 19,7 GB | 63,25 (epoch 17) |
| 3 | TV1 | 18–26 | 545 phút | 14.877 MiB | 19,5 GB | 63,25 (không cải thiện) |
| 4 | TV4 | 27–34 + test | 506 phút | 14.877 MiB | 19,5 GB | 63,25 (không cải thiện) |
| **Tổng** | | 35 epoch + test | **2.173 phút (36,2 giờ)** | | | |

- Một epoch (6.281 bước, batch 8 × tích luỹ 2) mất khoảng 62–65 phút trên T4, gồm cả đánh giá dev (DDIM 100 bước). Cả fold khoảng 36–38 giờ GPU, tức 4 phiên Kaggle 12 giờ. Hạn mức GPU Kaggle là 30 giờ/tuần/tài khoản, nên phải dùng hai tài khoản.
- Đỉnh RAM 19,7 GB vượt mức 12,7 GB của Colab miễn phí, nên run này không chạy được trên Colab miễn phí.
- Mô hình có 433 triệu tham số, đều huấn luyện được (`runs/diffusECI_smoke.yaml`). 5 fold đầy đủ trên cả v0.9 và v1.5 cần khoảng 370 giờ T4, vượt xa tài nguyên của nhóm (nguồn 8).

## 3. Nguồn chênh lệch

Ký hiệu: **[bằng chứng]** đã xác nhận trong mã hoặc dữ liệu; **[giả thuyết]** chưa kiểm chứng.

### 3.0 Tóm tắt (W3-TV1-04, 2026-11-23)

Mỗi dòng ứng với nguồn cùng số (1–13) bên dưới, chi tiết và trích dẫn mã ở đó. "Đã kiểm" nghĩa là đã xác nhận trong mã, dữ liệu hoặc lần chạy của nhóm. Số liệu chỉ lấy từ run card và file đã merge (`runs/diffusECI_repro_fold1.yaml`, `runs/evidence/diffusECI_repro_fold1/`, `report/sections/reproduce_ilif.md`). F1 tính theo %. Ảnh hưởng là so với số công bố, hoặc giữa các số của nhóm khi có ghi rõ.

| # | Nguồn | Kiểm chứng | Ảnh hưởng ước tính |
|---|---|---|---|
| 1 | **Dev chia theo tài liệu, test chia theo topic** (dev 63, test 40); số công bố trùng nhật ký tuning `params.log` | Hiện tượng: **đã kiểm** (cùng checkpoint epoch 17: dev 63,25, test 40,51, độ đo repo). Nguyên nhân (topic có trong train hay topic 37/41 vốn khó): **giả thuyết**, chưa tách được. iLIF cũng thấp hơn khi chia theo topic: 33,36 trên topic 37/41, 46,79 trên KFold theo tài liệu (`reproduce_ilif.md`). Số công bố là F1 dev: **giả thuyết** (log Inter có `testing=False`) | **Lớn nhất:** test thấp hơn dev **22,7–22,8 điểm** (63,16 → 40,41 không smoothing). Số công bố 63,5 gần F1 dev của nhóm (63,16 / 63,25). Chưa xác định mức đóng góp của từng nguyên nhân. Benchmark manifest **không tách được** hai nguyên nhân này: topic 37/41 là dev cố định, không thuộc test của fold nào, và benchmark còn đổi dữ liệu (v1.5) và backbone (base). Muốn tách cần thí nghiệm đối chứng, giữ nguyên dữ liệu, backbone và checkpoint, chỉ đổi cách chia (vd. chấm cùng mô hình trên một tập test chia theo tài liệu và một tập chia theo topic, có cùng số tài liệu) |
| 2 | Mã dùng topic 37/41 làm test; paper dùng chúng làm dev | **Đã kiểm** (`data_preparer.py:126-154`, TODO của tác giả ở `:127`) | Quyết định số công bố đo trên tập nào (xem dòng 1); bản thân nó không phải một sai số |
| 3 | Cách chia fold theo `os.listdir` không tái lập được | **Đã kiểm** (6.161 và 6.086 bước/epoch trên hai máy, cùng seed) | Chưa đo. Dev của nhóm khác dev của tác giả; cùng loại dao động với dòng 8 |
| 4 | Không gian tuning trong mã không chứa giá trị của `params.log` | **Đã kiểm** (`main.py:37-45`) | Chưa đo. Có thể có siêu tham số không được ghi lại |
| 5 | **+1 smoothing** của độ đo repo | **Đã kiểm** (`trainer.py:121-136`) | **+0,10** trên test (40,51 có smoothing so với 40,41 không smoothing). Không đáng kể |
| 6 | **55 cặp hai chiều** (50 cặp có nhãn mâu thuẫn giữa hai chiều) | **Đã kiểm** (NOTES.md mục 11.4) | Test topic 37/41: **0** (không có cặp hai chiều). Dev: 12 cặp hai chiều; chấm theo mẫu của repo (10.876 dòng) được 62,94, gộp thành cặp (10.864) được 63,16, tức **+0,22** (`pairs_dev.jsonl.summary.json`, `diffusECI_repro_dev.score.json`). Toàn tập v0.9: tối đa 50 cặp |
| 7 | Tích luỹ gradient 8 × 2, resume qua 4 phiên (Lightning không lưu trạng thái RNG) | **Giả thuyết**, chưa đo | Dự kiến nhỏ (cùng số bước optimizer và lịch lr) |
| 8 | Chỉ chạy fold 0 (paper trung bình 5 fold) | **Đã kiểm** (quyết định của TV4) | Chưa đo độ lệch giữa các fold, nên chênh dưới khoảng ±2 điểm chưa đủ để kết luận |
| 9 | **Mã đọc ESC v1.5, thống kê trong paper khớp v0.9** | Mã cứng v1.5 và số cặp dương của paper khớp v0.9 (1.770 / 3.855 so với 1.764 / 3.841): **đã kiểm**. Số công bố đo trên v1.5: **giả thuyết** | Chưa đo, và không tách được bằng các lần chạy đã có: benchmark v1.5 còn khác ở cách chia (theo topic) và backbone (base) |
| 10 | Intra / Inter lọc theo `pair_type` từ một lần chạy Intra+Inter (paper chạy ba lần riêng, mỗi lần một bộ siêu tham số) | **Đã kiểm** (`params.log:10-26`) | Chưa đo. Chỉ áp dụng cho hai dòng Intra / Inter: dev Intra 66,35 so với 71,4, dev Inter 61,64 so với 60,9 |
| 11 | **Paper ghi RoBERTa-base / batch 32; mã dùng large / 16** (nhóm chạy 8 × 2) | **Đã kiểm** (mục Hyperparameters của paper; `arguments.py:24`, `params.log:13`) | Không giải thích được khoảng cách tới số công bố: `params.log` (large, batch 16) khớp số công bố tới 0,1 điểm, và nhóm chạy đúng cấu hình đó. Chênh lệch nằm ở mô tả trong paper, không ở lần chạy |
| 12 | Cửa sổ ngữ cảnh lệch (2 câu trước / 1 câu sau) và không giữ thứ tự câu | **Đã kiểm** (`data_modules.py:36-93`; 4,5% cặp v0.9 sai thứ tự) | **0** đối với chênh lệch so với số công bố (cùng mã); chỉ là mô tả trong paper không khớp mã |
| 13 | Phiên bản thư viện, GPU, seed, DDIM bắt đầu từ `torch.rand` | Thư viện theo `env.yaml`: **đã kiểm**. GPU và phương sai giữa các seed: **giả thuyết**. Nhiễu lúc suy luận: **đã đo** | Nhiễu suy luận: **0,28** trên dev (62,97 tính lại so với 63,25 lúc train); **0** trên test (trùng từng chữ số). Phương sai giữa các seed chưa đo |

**Kết luận tạm.** Trên dev, nhóm gần như tái lập số công bố (Intra+Inter 63,16 so với 63,5). Chênh lệch lớn chỉ xuất hiện trên test topic 37/41 (40,41). Chênh lệch này phù hợp với giả thuyết về ảnh hưởng của cách chia dữ liệu và/hoặc độ khó của topic 37/41 (dòng 1, 2), nhưng chưa xác định được mức đóng góp của từng nguyên nhân. Các nguồn đã đo được (5, 6, 13) đều dưới 0,3 điểm. Các nguồn còn lại hoặc không đổi kết quả (11, 12), hoặc chưa đo được bằng các lần chạy hiện có (3, 4, 7, 8, 9, 10).

1. **Số công bố trùng với nhật ký tuning, có thể là F1 dev chứ không phải test.** [bằng chứng + giả thuyết]
   Ba số của paper gần như trùng các dòng `F1:` trong `params.log` (`:14`, `:23`, `:32`). Khối Inter có `testing=False` trong Namespace (`params.log:13`), tức là trung bình F1 dev tốt nhất qua các fold. Hai khối còn lại là `trial.params` của optuna (`main.py:174`), nên nhiều khả năng cũng là F1 dev. Vì vậy nhóm báo cả F1 dev (để so với paper) và F1 test trên topic 37/41.
   - **Kết quả fold 0 [bằng chứng]:** cùng checkpoint epoch 17, F1 dev 63,25 (gần như bằng 63,5 của paper) nhưng F1 test 40,51 (số repo, +1 smoothing).
   - **Hai cách giải thích khoảng cách dev–test, chưa tách được [giả thuyết]:**
     - dev của mã chia KFold **theo tài liệu** (nguồn 2), nên tài liệu dev cùng topic với tài liệu train; topic 37/41 thì mô hình chưa thấy. Tức là dev dễ hơn test;
     - hai topic 37/41 chỉ có 25 tài liệu, nên F1 test dao động lớn theo topic.

     Cả hai đều cho thấy 63,5 không phải độ đo trên dữ liệu chưa thấy. Benchmark manifest chia theo topic cho cả dev và test, nên tránh được vấn đề này. Tuy vậy số DiffusECI trên manifest (Tuần 3) không dùng để tách hai cách giải thích trên được: topic 37/41 là dev cố định, không nằm trong test của fold nào, và benchmark còn khác reproduce ở dữ liệu (v1.5) và backbone (base).

2. **Giao thức chia dữ liệu trong mã khác với mô tả.** [bằng chứng]
   Mã dùng topic 37/41 làm test và KFold theo tài liệu trên phần còn lại để lấy dev (`data_preparer.py:126-154`). Tác giả để lại `# TODO: Fix the data split to public (val: 2 last topic, train-test: 5 folds)` (`data_preparer.py:127`). Paper (mục Evaluation Datasets) lại ghi giao thức của Liu et al. 2020 / Phu & Nguyen 2021: "reserve the last two topics as development data and perform 5-fold cross-validation evaluation on the remaining 20 topics". Như vậy cùng hai topic 37/41, paper dùng làm **dev**, còn mã dùng làm **test**. Giao thức của paper chưa có trong mã công bố.

3. **Cách chia fold của tác giả không tái lập được.** [bằng chứng]
   Thứ tự tài liệu trước `random.shuffle` + `KFold` lấy theo `os.listdir` nên khác nhau giữa các máy. Hai smoke test cùng seed trên hai máy Colab cho 6.161 và 6.086 bước/epoch. Nhóm sắp xếp lại danh sách (P3) để mọi lần chạy cùng một cách chia (`dev_md5` fold 0 = `0373a1c920`), nhưng cách chia này khác cách chia trên máy tác giả.

4. **Siêu tham số trong `params.log` không nằm trong không gian tuning của mã.** [bằng chứng]
   Không gian tuning ở `main.py:37-45` (vd. `diff_lr` ≤ 1e-5) không chứa các giá trị trong `params.log` (`diff_lr` 5e-5, 8e-5). Mã tuning đã bị sửa sau khi tác giả chạy, nên không chắc các giá trị khác không ghi lại (vd. weight decay, warm-up của scheduler) còn giống lúc chạy.

5. **Độ đo của repo cộng thêm 1.** [bằng chứng]
   `trainer.py:121-136` cộng 1 vào TP, số dự đoán dương và số gold dương. Với vài trăm cặp dương, F1 bị đẩy lên một chút. Đo trên test fold 0: 40,51 (repo) so với 40,41 (không smoothing), tức **+0,1 điểm**. Ảnh hưởng không đáng kể, nhưng bảng chính của nhóm vẫn dùng số không smoothing.

6. **Cặp có nhãn mâu thuẫn do PLOT_LINK hai chiều.** [bằng chứng]
   Ở chế độ Intra+Inter, 55 cặp xuất hiện hai lần (mỗi chiều một mẫu); 50 cặp trong số đó có một chiều `NoRel`, một chiều nhân quả (NOTES.md mục 11.4). Mỗi cặp như vậy chắc chắn có một mẫu sai, ảnh hưởng tối đa khoảng 50 FP/FN trên toàn tập.

7. **Khác biệt khi chạy trên T4 qua nhiều phiên.** [giả thuyết, ảnh hưởng nhỏ]
   - Batch 8 × tích luỹ 2 cho cùng số bước optimizer và cùng lịch learning rate như batch 16, nhưng sai số làm tròn fp16 khác.
   - Resume qua nhiều phiên (P4) giữ đúng optimizer, scheduler và epoch, nhưng Lightning không lưu trạng thái RNG. Vì vậy thứ tự xáo dữ liệu và dropout sau mỗi lần resume khác với khi chạy liền một mạch. Số phiên ghi trong run card.

8. **Chỉ chạy fold 0.** [bằng chứng]
   Paper báo trung bình 5 fold; nhóm chỉ chạy fold 0 (đề bài cho phép chạy một phần khi tài nguyên hạn chế; TV4 chốt không chạy fold 1–4). Độ lệch giữa các fold chưa biết, nên chênh lệch dưới khoảng ±2 F1 chưa đủ để kết luận.

9. **Mã gốc đọc ESC v1.5, nhóm reproduce trên v0.9.** [bằng chứng + giả thuyết]
   `data_preparer.py:131` và `data_reader.py:154-155` cứng đường dẫn `annotated_data/v1.5/` và `.tab` của v1.5. Số công bố trùng `params.log` (nguồn 1), mà log đó do chính mã này sinh ra, nên nhiều khả năng số công bố được đo trên v1.5 [giả thuyết]. Ngược lại, paper ghi rõ "ESL (version 0.9) comprises 258 annotated documents spanning 22 topics", và thống kê cặp nhân quả trong paper (1.770 / 3.855) khớp v0.9 (mã cho 1.764 / 3.841 cặp không thứ tự trên v0.9; 2.090 / 4.206 trên v1.5). Số cặp ứng viên thì không khớp: paper ghi 7.805 cặp cùng câu và 46.521 cặp khác câu, mã tạo 10.347 / 60.232 (mọi cặp sự kiện trong tài liệu, `data/checks/diffusECI_pairs_fold1.jsonl`). Nhiều khả năng paper chép thống kê từ công trình trước, nên đây chưa phải bằng chứng về dữ liệu tác giả thực sự dùng. Nhóm reproduce trên v0.9 theo tài liệu; DiffusECI trên v1.5 có trong benchmark manifest. So hai kết quả này sẽ cho thấy phiên bản dữ liệu ảnh hưởng bao nhiêu (lưu ý hai bên còn khác cách chia dữ liệu).

10. **Intra và Inter lấy từ lần chạy Intra+Inter.** [bằng chứng]
   Lần chạy `--intra` của mã dùng bộ siêu tham số riêng (`params.log:19-26`: 50 epoch, adaLN-Zero, depth 4) và tập mẫu riêng: có 655 cặp dương khác câu, không có cặp âm khác câu (NOTES.md mục 11.3). Lần chạy `--inter` cũng vậy (`params.log:10-17`, `num_labels=3`). Lọc theo `pair_type` từ lần chạy Intra+Inter cho mô hình học trên cả hai loại cặp cùng lúc, với một bộ siêu tham số. Vì vậy số Intra/Inter của nhóm không so trực tiếp được với 71,4 / 60,9.

11. **Mô tả trong paper khác mã và `params.log`.** [bằng chứng]
   | | Paper (mục Hyperparameters) | Mã / `params.log` (Intra+Inter) |
   |---|---|---|
   | Encoder | RoBERTa-**base**, 12 lớp ("d = 728", nhiều khả năng là lỗi in của 768) | `roberta-large` (24 lớp, d = 1024) |
   | Mạng ε_θ | transformer K = 8 lớp, 8 head, 768 chiều | `diff_depth` 2, `block_type` in-context |
   | Batch | 32 | 16 (nhóm chạy 8 × tích luỹ gradient 2 = 16 hiệu dụng) |
   | Learning rate | 5e-5 (AdamW) | tách theo nhóm tham số: encoder 3e-6, diffusion 5e-5, head 5e-5 |

   Bảng tuning `params.log` khớp số công bố tới 0,1 F1 (nguồn 1), nên nhóm reproduce theo **mã** (NOTES.md mục 11.1). Như vậy cấu hình nhóm chạy là cấu hình trong mã, không phải cấu hình mô tả trong paper. So với paper, lần chạy của nhóm khác **hai điểm chính**:
   - **Backbone:** base → large (`roberta-large`, 433.267.714 tham số, `runs/diffusECI_repro_fold1.yaml`).
   - **Batch:** 32 → 16 hiệu dụng (8 × tích luỹ gradient 2, vì batch 16 hết VRAM trên T4).

   Backbone chỉ dùng large cho lần reproduce này. Trên benchmark ESC v1.5, TV4 chốt (2026-11-18) chạy **cả DiffusECI và baseline RoBERTa với `roberta-base`**, mỗi mô hình 5 fold, để vừa ngân sách GPU (NOTES.md mục 11.1 và 12). Hai mô hình cùng backbone và cùng siêu tham số nền, nên so sánh trên benchmark là **bật/tắt diffusion**, gần với ablation "RoBERTa" 42,2 F1 trong paper (Table 3, nhiều khả năng cũng base). Lưu ý:
   - số benchmark của DiffusECI-base **không so trực tiếp** với số reproduce ở đây (large, v0.9, cách chia của mã);
   - **cấu hình DiffusECI-base trên benchmark** (TV4 chốt 2026-11-19, áp dụng nếu G1 chọn base): DiffusECI-base = cấu hình `params.log`, backbone `roberta-base`, `encoder_lr` 5e-5 theo paper. Không dùng ε_θ 8 lớp / batch 32 vì không có log đối chiếu và vì ngân sách. Mã tách learning rate theo 3 nhóm; hai nhóm còn lại đã là 5e-5, nên cả mô hình dùng một lr 5e-5 như paper ghi. Baseline RoBERTa dùng cùng cấu hình, cùng lr. **Đổi ngày 2026-11-23:** với `encoder_lr` 5e-5, DiffusECI-base fold 1 (manifest v1.0) đoán toàn NoRel ngay sau epoch 0 (dev F1 0,0028, cả epoch 1 cũng vậy) và luật dừng sớm F1 < 0,1 của mã gốc dừng train; TV4 chốt dùng lại `encoder_lr` 3e-6 của `params.log` cho cả DiffusECI-base và baseline, theo nguyên tắc "theo mã khi mã và paper khác nhau" như khi chọn backbone (bằng chứng: `runs/evidence/diffusECI_fold1_lr5e-5/`). Đây là một khác biệt nữa so với paper (lr 5e-5). Trên benchmark dùng batch 16 không tích luỹ, còn lần reproduce này dùng 8 × 2 (NOTES.md mục 12). Nếu G1 chọn large thì giữ nguyên `params.log`.

12. **Ngữ cảnh đưa vào mô hình khác mô tả trong paper.** [bằng chứng; ảnh hưởng tới chênh lệch số: không đáng kể]
   Paper viết đầu vào là "a window of five sentences ... two previous and following sentences" quanh mỗi sự kiện, và "the order of the sentences in the input text D will be preserved". Mã (`EREDataModule.transfrom`, `data_modules.py:36-93`) làm khác ở hai điểm (NOTES.md mục 5):
   - **Cửa sổ lệch:** lấy câu có id trong `range(sid-2, sid+2)`, tức 2 câu trước và chỉ **1** câu sau mỗi sự kiện (4 câu, không phải 5). Với cặp khác câu ở xa nhau, ngữ cảnh là hợp hai cửa sổ, phần giữa bị bỏ.
   - **Thứ tự câu không được giữ:** hợp hai cửa sổ lưu trong `set` của Python. Đo trên v0.9 (70.579 cặp): 3.163 cặp (4,5%) có ngữ cảnh sai thứ tự câu; 83 cặp cho ngữ cảnh khác nhau tuỳ chiều cặp (A→B hay B→A). Trên v1.5: 76 cặp phụ thuộc chiều (NOTES.md mục 10.1).

   Số công bố được sinh từ chính mã này (nguồn 1), và nhóm chạy mã nguyên trạng, nên điểm này **không** giải thích chênh lệch giữa số của nhóm và số công bố. Nó chỉ cho thấy mô tả trong paper không khớp với cái mô hình thật sự nhận vào. Adapter manifest (Tuần 3) giữ nguyên hành vi này để số benchmark so được với reproduce. Sửa (giữ thứ tự, cửa sổ ±2) là một thay đổi mô hình, nếu làm thì phải ghi là biến thể riêng.

13. **Phiên bản thư viện, phần cứng và seed.** [phiên bản: bằng chứng, không phải nguồn; GPU và seed: giả thuyết, chưa đo]
   - **Thư viện:** nhóm cài đúng phần pip của `upstream/env.yaml` do tác giả để lại (Python 3.10, torch 2.0.1 với CUDA 11.7, transformers 4.30.2, pytorch-lightning 2.0.4, diffusers 0.18.2, datasets 2.13.1), không nâng hay hạ gói nào (`scripts/requirements-colab.txt`, SETUP.md). Phiên bản thư viện vì vậy không phải nguồn chênh lệch, trừ khi `env.yaml` khác môi trường tác giả thật sự dùng để chạy `params.log`.
   - **Phần cứng:** paper không nêu GPU (mục 1). Nhóm chạy trên T4 với `16-mixed` như mã; GPU khác có thể cho sai số làm tròn fp16 khác (cùng loại với nguồn 7).
   - **Seed:** nhóm chạy **một seed** (1741, `main.py:59`), chưa đo phương sai giữa các seed, nên không biết 23 điểm chênh ở test có bao nhiêu phần là dao động. Suy luận của DiffusECI cũng có yếu tố ngẫu nhiên: DDIM bắt đầu từ `torch.rand` (`trainer.py:114`). Trên test, dù test loader của mã có xáo (`data_modules.py:209`) còn `predict_pairs.py` thì không, F1 của hai bên trùng từng chữ số (mục 2). Trên dev, F1 theo độ đo repo tính lại là 62,97, còn lúc train là 63,25 (lệch 0,28 điểm). Vậy yếu tố ngẫu nhiên lúc suy luận chỉ đổi kết quả cỡ vài phần mười điểm, rất nhỏ so với khoảng cách dev–test.

### 3.1 Benchmark DiffusECI-base 5 fold trên manifest v1.0 (cập nhật 2026-11-27)

Phần này không thuộc lần reproduce v0.9 ở trên. Benchmark dùng manifest v1.0 (ESC v1.5), backbone `roberta-base`, `encoder_lr` 3e-6, batch 16 với gradient accumulation 1 và seed 1741. Lịch huấn luyện dự kiến gồm 35 epoch, trong đó 5 epoch đầu dành cho encoder warm-up. Checkpoint được chọn theo F1 dev trên hai topic cố định 37/41. DiffusECI-base resume ở phiên thứ hai từ epoch 24 cho fold 3 và từ epoch 32 cho fold 5. Fold 4 dừng ở epoch 15 khi F1 dev giảm xuống 0,0910 (exit 4). Theo quyết định của TV4 ngày 2026-11-26, kết quả test của fold này dùng checkpoint tốt nhất, ở epoch 10. Chi tiết nằm trong run card của [fold 3](../../runs/diffusECI_fold3.yaml), [fold 4](../../runs/diffusECI_fold4.yaml) và [fold 5](../../runs/diffusECI_fold5.yaml).

**Bảng 1. Kết quả test của DiffusECI-base và checkpoint được chọn.** P/R/F1 test (%) lấy từ `python -m eval.eval --pred predictions/diffusECI` cho từng fold và cả 5 fold. Các số dev ở thang 0–1 theo độ đo của repo, lấy từ `dev_f1_best_repo_metric` và chú thích trong `runs/diffusECI_fold{1..5}.yaml`.

| Fold | Intra P / R / F1 | Inter P / R / F1 | Intra+Inter P / R / F1 | Best epoch (F1 dev, P, R) |
|---|---:|---:|---:|---|
| 1 | 45,23 / 33,68 / 38,61 | 35,52 / 8,50 / 13,71 | 41,42 / 16,86 / 23,96 | 17 (0,3838, P 0,3286, R 0,4612) |
| 2 | 51,80 / 42,82 / 46,88 | 42,96 / 23,61 / 30,47 | 46,76 / 30,02 / 36,56 | 10 (0,4547, P 0,3765, R 0,5740) |
| 3 | 48,25 / 62,01 / 54,27 | 43,58 / 49,00 / 46,14 | 45,22 / 53,17 / 48,87 | 6 (0,4497, P 0,3673, R 0,5797) |
| 4 | 60,17 / 67,65 / 63,69 | 47,12 / 58,70 / 52,28 | 50,72 / 61,36 / 55,54 | 10 (0,3716, P 0,3910, R 0,3540) |
| 5 | 44,19 / 57,56 / 50,00 | 18,41 / 37,32 / 24,66 | 25,45 / 44,78 / 32,45 | 26 (0,4299, P 0,3577, R 0,5388) |
| **Micro 5 fold** | **49,36 / 52,28 / 50,78** | **34,58 / 35,37 / 34,97** | **39,58 / 40,96 / 40,26** | — |
| Trung bình ± độ lệch chuẩn (chỉ F1) | 50,69 ± 9,26 | 33,45 ± 15,74 | 39,48 ± 12,70 | — |

**Bảng 2. So sánh F1 test (%) với baseline RoBERTa-base.** Baseline là DiffusECI bỏ module diffusion, dùng cùng dữ liệu, siêu tham số nền, seed 1741 và lịch 35 epoch dự kiến. F1 dev của các epoch 0–4 trùng nhau giữa hai mô hình ở từng fold vì DiffusECI chưa dùng diffusion trong 5 epoch encoder warm-up. Theo `runs/roberta_base_fold{1..5}.yaml`, checkpoint của baseline lần lượt ở epoch 19, 13, 6, 20 và 13, với F1 dev tương ứng 0,3878, 0,4536, 0,3957, 0,3759 và 0,4206.

| Fold | DiffusECI-base F1 Intra / Inter / Intra+Inter | RoBERTa-base F1 Intra / Inter / Intra+Inter | Chênh lệch F1 Intra+Inter (điểm %) | Gold / cặp test |
|---|---:|---:|---:|---:|
| 1 | 38,61 / 13,71 / 23,96 | 32,91 / 14,00 / 21,59 | +2,37 | 1.145 / 12.685 (9,03%) |
| 2 | 46,88 / 30,47 / 36,56 | 43,77 / 23,61 / 31,17 | +5,39 | 1.106 / 10.559 (10,47%) |
| 3 | 54,27 / 46,14 / 48,87 | 53,51 / 46,00 / 48,55 | +0,32 | 1.183 / 6.848 (17,28%) |
| 4 | 63,69 / 52,28 / 55,54 | 64,31 / 54,04 / 57,10 | −1,56 | 1.030 / 5.483 (18,79%) |
| 5 | 50,00 / 24,66 / 32,45 | 51,25 / 26,48 / 34,87 | −2,42 | 1.112 / 22.127 (5,03%) |
| **Micro 5 fold** | **50,78 / 34,97 / 40,26** | **49,43 / 34,94 / 39,96** | **+0,30** | 5.576 / 57.702 (9,66%) |
| Trung bình ± độ lệch chuẩn | 50,69 ± 9,26 / 33,45 ± 15,74 / 39,48 ± 12,70 | 49,15 ± 11,68 / 32,83 ± 16,61 / 38,66 ± 14,14 | +0,82 ± 3,15 | — |

Số test của baseline lấy từ `python -m eval.eval --pred predictions/roberta_base`. Tỉ lệ gold tính từ `n_gold` và `n_pairs` trong JSON của evaluator. Chênh lệch là F1 của DiffusECI-base trừ F1 của RoBERTa-base. Trung bình theo fold cho mỗi fold trọng số như nhau. Chênh lệch, trung bình và độ lệch chuẩn mẫu (n − 1) được tính từ F1 mà evaluator xuất ở hai chữ số thập phân. Dòng micro tính P/R/F1 sau khi gộp các cặp từ 5 fold.

DiffusECI-base có micro F1 Intra+Inter cao hơn 0,30 điểm, với P/R là 39,58% / 40,96% so với 44,54% / 36,23% của RoBERTa-base. Chênh lệch F1 dương ở fold 1–3 và âm ở fold 4–5. Mỗi mô hình chỉ chạy một seed, và chênh lệch micro nhỏ hơn nhiều so với độ lệch chuẩn giữa các fold của cả hai mô hình (12,70 và 14,14 điểm).

1. **Overfit sớm.** [đã kiểm] F1 dev tốt nhất của DiffusECI-base rơi vào epoch 17, 10, 6, 10 và 26 theo thứ tự fold. `dev_f1_per_epoch` cho thấy F1 dev đã đạt 0,374 ở epoch 2 của fold 1 và 0,408 ở epoch 3 của fold 2, trong khi run card ghi `task_loss` giảm về khoảng 1e-5. Ở fold 3, F1 dev sau đỉnh epoch 6 nằm trong khoảng 0,366–0,415. Fold 4 giảm từ mức tốt nhất 0,3716 xuống 0,0910 khi dừng. Fold 5 đạt đỉnh muộn ở epoch 26 và kết thúc ở 0,426. [giả thuyết] Việc loss train tiếp tục giảm trong khi F1 dev cải thiện ít ở fold 1–2 phù hợp với khả năng overfit. Thời điểm đạt đỉnh thay đổi theo fold và chưa có thí nghiệm đối chứng để xác định nguyên nhân.
2. **Tương quan precision và recall thay đổi theo fold.** [đã kiểm] Trên test của DiffusECI-base, R thấp hơn P ở fold 1–2, lần lượt là 16,86% so với 41,42% và 30,02% so với 46,76%. Quan hệ đảo chiều ở fold 3–5, với R/P lần lượt là 53,17% / 45,22%, 61,36% / 50,72% và 44,78% / 25,45%. R thấp hơn P vì vậy không còn là xu hướng chung. Ở baseline, test R vượt P ở fold 3 và 5, còn fold 4 có R 55,24% và P 59,09%. Trên dev của DiffusECI-base, checkpoint được chọn cũng có R thấp hơn P ở fold 4 (0,3540 so với 0,3910). [giả thuyết] Khác biệt giữa hai topic dev cố định và từng tập test có thể ảnh hưởng đến mức độ phù hợp của ngưỡng quyết định.
3. **F1 Inter thấp hơn F1 Intra.** [đã kiểm] Điều này xảy ra ở cả 5 fold của cả hai mô hình. Trên micro 5 fold, DiffusECI-base đạt 34,97% Inter và 50,78% Intra, còn RoBERTa-base đạt 34,94% và 49,43%. Với cả hai mô hình, nhóm cách nhau ít nhất 6 câu có F1 thấp nhất trong các lát cắt khoảng cách câu bên dưới. [giả thuyết] Cửa sổ ngữ cảnh của mã (nguồn 12) có thể bỏ qua tín hiệu giữa hai sự kiện ở xa nhau.
4. **Dao động giữa các fold.** [đã kiểm] F1 Intra+Inter của hai mô hình tăng từ fold 1 đến fold 4 rồi giảm ở fold 5. Fold 3 và 4 có F1 cao nhất ở cả hai mô hình, đồng thời có tỉ lệ gold cao nhất (17,28% và 18,79%, so với 5,03–10,47% ở ba fold còn lại). Độ lệch chuẩn mẫu của F1 Intra+Inter lần lượt là 12,70 và 14,14 điểm. [giả thuyết] Độ khó của các topic test và mật độ cặp nhân quả có thể góp phần tạo ra dao động này. Các fold hiện có chưa cho phép xác định mức đóng góp của từng yếu tố.

**Lát cắt lỗi trên 5 fold.** Kết quả micro từ `analysis.slices` dưới đây ghi theo thứ tự DiffusECI-base / RoBERTa-base. Với `sent_dist` bằng 0, 1, 2, 3–5 và ≥6, F1 (%) lần lượt là 50,78 / 49,43, 37,02 / 37,18, 38,99 / 39,24, 34,74 / 33,97 và 28,43 / 28,74. Với `signal`, nhóm `cue` có F1 33,72% / 33,98%, còn nhóm `no_cue` có F1 40,86% / 40,49%. Trường `source` chỉ có ở cặp gold dương, nên lát cắt này báo recall. Recall của nhóm `xml` là 48,52% / 42,65%, còn của nhóm `tab` là 35,79% / 31,83%. Chi tiết nằm trong [notebook phân tích lỗi](../../analysis/error_analysis.ipynb).

Trong các trường hợp được TV4 rà soát trên `llm_subset` (PR #36), chỉ cặp *plea–case* trong `1_1ecbplus` là nhiễu nhãn, còn hai FN kia là COREF theo quy ước sự kiện bao trùm (*umbrella event*) của ESC. Mẫu lỗi nằm trong [tệp CSV](../../analysis/annotations/diffusECI.csv) và [notebook phân tích lỗi](../../analysis/error_analysis.ipynb).

**Phân bố `score` của cặp Inter (2026-11-27).** Phần này trả lời câu hỏi recall Inter thấp ở fold 1–2 là do ngưỡng 0,5 hay do mô hình không phân biệt được cặp nhân quả. Mọi số trong bảng dưới đây và trong các điểm 2–5 được sinh bằng `python -m models.diffusECI.scripts.score_threshold` từ trường `score` của `predictions/<model>/fold<k>.jsonl` (chỉ cặp `pair_type = inter`) và từ dự đoán dev trong `runs/evidence/diffusECI_dev_preds/`. Ngưỡng được quét từ 0,01 đến 0,99 với bước 0,01. Trên mọi dòng của cả hai mô hình, `pred` đúng bằng `score ≥ 0,5`. AUC là xác suất một cặp gold dương ngẫu nhiên có `score` cao hơn một cặp gold âm ngẫu nhiên (hoà tính một nửa).

| Fold | AUC DiffusECI / RoBERTa | Trung vị `score` cặp gold dương, DiffusECI / RoBERTa | DiffusECI: FN tại ngưỡng 0,5 (số có `score` < 0,1) | F1 Inter DiffusECI tại 0,5 → ngưỡng tốt nhất trên test |
|---|---:|---:|---:|---:|
| 1 | 0,805 / 0,793 | 0,022 / 0,009 | 700 (489) | 13,71 → 33,47 (ngưỡng 0,03) |
| 2 | 0,804 / 0,784 | 0,026 / 0,009 | 563 (452) | 30,47 → 34,79 (0,06) |
| 3 | 0,824 / 0,834 | 0,492 / 0,413 | 410 (194) | 46,14 → 48,33 (0,29) |
| 4 | 0,849 / 0,855 | 0,792 / 0,634 | 299 (214) | 52,28 → 52,30 (0,49) |
| 5 | 0,838 / 0,864 | 0,082 / 0,130 | 440 (360) | 24,66 → 25,73 (0,26) |

1. **Khả năng xếp hạng gần như như nhau giữa các fold.** [đã kiểm] AUC Inter của DiffusECI-base nằm trong khoảng 0,80–0,85 ở cả 5 fold (RoBERTa-base 0,78–0,86), trong khi F1 Inter tại ngưỡng 0,5 dao động từ 13,71 đến 52,28. Như vậy recall Inter rất thấp ở fold 1 không phải vì mô hình mất khả năng phân biệt cặp nhân quả.
2. **`score` bị dồn về 0 ở fold 1–2.** [đã kiểm] `score` có dạng hai đỉnh, gần 0 hoặc gần 1: gộp 5 fold, 1.709 trên 3.732 cặp Inter gold dương và 40.631 trên 45.488 cặp gold âm của DiffusECI-base có `score` < 0,1. Ở fold 1–2, trung vị `score` của cặp gold dương chỉ khoảng 0,02, nên phần lớn FN nằm xa ngưỡng (fold 1: 489 trên 700 FN có `score` < 0,1), không phải sát ngưỡng. Ở fold 3–4 trung vị là 0,49 và 0,79.
3. **Recall Inter thấp ở fold 1–2 do `score` của cặp dương bị dồn dưới 0,5 (vấn đề hiệu chỉnh), không do khả năng xếp hạng.** [đã kiểm trên test, chỉ để chẩn đoán] Hạ ngưỡng xuống 0,03 đưa F1 Inter fold 1 từ 13,71 lên 33,47 (P 25,66, R 48,10), gần mức của các fold khác; ở fold 3–5 ngưỡng tốt nhất chỉ thêm 0,02–2,19 điểm. Gộp 5 fold, ngưỡng tốt nhất là 0,11 với F1 Inter 38,16 so với 34,97 tại 0,5; RoBERTa-base có cùng hiện tượng (ngưỡng 0,09, 37,72 so với 34,94). Các ngưỡng này **chọn trên chính tập test** nên không phải kết quả báo cáo; cách chọn hợp lệ là chọn trên dev (điểm 4).
4. **Chọn ngưỡng trên dev không sửa được.** [đã kiểm, DiffusECI-base] Nhóm chạy lại checkpoint best của 5 fold trên dev (topic 37/41, 8.947 mẫu, bằng chứng ở `runs/evidence/diffusECI_dev_preds/`), chọn ngưỡng cho F1 dev Intra+Inter cao nhất rồi áp sang test. Ngưỡng chọn được là 0,62 / 0,49 / 0,50 / 0,17 / 0,01 cho fold 1–5. Micro F1 test giảm từ 40,26 xuống 38,79 (P 33,69, R 45,70); chọn ngưỡng riêng cho Intra và Inter cho 40,12. Fold 1 còn tệ hơn (F1 23,96 → 18,17, recall Inter 4,71%), vì trên dev checkpoint này không hề bị dồn `score`: ở ngưỡng 0,5, recall Inter trên dev là 42,98% và trung vị `score` cặp Inter gold dương là 0,129, so với 8,50% và 0,022 trên test. Fold 4 thì ngược lại: trên dev trung vị là 0,120 (recall Inter 28,73%), trên test là 0,792, nên ngưỡng 0,17 chọn trên dev làm precision test giảm (F1 55,54 → 54,91). Như vậy cùng một checkpoint cho `score` cao trên topic này và thấp trên topic khác; dev hai topic cố định không đại diện được mức `score` của tập test từng fold. DDIM lấy mẫu từ nhiễu ngẫu nhiên, nên `score` dev (lần chạy ngày 2026-11-27) và `score` test (lúc train) không đến từ cùng một lần lấy mẫu; ngưỡng dev áp sang test vì vậy có thêm nhiễu này, dù nhỏ so với chênh lệch theo topic (F1 dev fold 1: 0,3804 ở lần chạy lại, 0,3838 lúc train).
5. [giả thuyết] Độ hiệu chỉnh của `score` thay đổi theo **topic**, còn thứ hạng trong một topic thì ổn định (AUC Inter trên dev 0,86–0,90, trên test 0,80–0,85). Điều này khớp với giả thuyết 2 và 4 ở trên: chênh lệch giữa các fold chủ yếu đến từ việc topic test khác topic dev, và không sửa được bằng một ngưỡng chung chọn trên dev. Cách kiểm cần thí nghiệm đối chứng, ví dụ chia dev theo nhiều topic hơn hoặc hiệu chỉnh `score` theo từng tài liệu; nhóm chưa làm.

Nhóm chưa đánh giá qua nhiều seed, chưa chạy dự đoán dev cho RoBERTa-base (checkpoint nằm trên tài khoản Kaggle khác) và chưa thực hiện thí nghiệm đối chứng về cách chia dữ liệu.

## 4. Việc còn lại
- [x] Hoàn thành benchmark 5 fold của DiffusECI-base và RoBERTa-base trên manifest v1.0 (mục 3.1, run card fold 1–5 của hai mô hình, PR #35 và #38).
- [x] TV4 xác nhận chọn v0.9 cho reproduce (NOTES.md mục 11.6).
- [x] Script xuất dự đoán từng cặp (kèm `pair_type`): `models/diffusECI/scripts/predict_pairs.py` (PR #5).
- [x] Điền F1 test và phiên 4 từ `train.log` (`RESULT IN FOLD 0`) và `runs/diffusECI_repro_fold1.yaml`.
- [x] Chạy `predict_pairs.py` trên test của fold 0 bằng checkpoint tốt nhất, điền Intra / Inter (2026-11-17, notebook `TASK = 'predict'`, `scripts/predict_fold.sh`, nhánh `tv1/w3-predict-notebook`).
- [x] Dự đoán từng cặp trên dev của fold 0 (`SPLITS = 'dev'`) để có F1 dev Intra / Inter (2026-11-19, TV4 chạy trên Kaggle).
- [x] Chấm lại bằng `eval/eval.py` chung (2026-11-27): file reproduce phủ topic 37/41 chứ không phải `test_docs` của một fold manifest, nên chấm qua `models/diffusECI/scripts/score_repro.py` (PR #16, W3-TV1-01). Test (`--expect dev_topics`) và dev (`--expect dev_md5:0373a1c920`) đều qua `validate_predictions` với 0 lỗi; P/R/F1 trùng từng chữ số với số trong mục 2, nên không đổi số nào.
- [x] Bảng tóm tắt nguồn chênh lệch kèm trạng thái kiểm chứng (mục 3.0, W3-TV1-04).
- [x] Đối chiếu backbone, siêu tham số, phần cứng và phiên bản ESC với PDF paper (AAAI-24, tr. 18760–18768): paper ghi base / v0.9, mã dùng large / v1.5 (nguồn 9, 11).
