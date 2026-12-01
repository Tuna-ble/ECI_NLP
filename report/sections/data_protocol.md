# Dữ liệu và giao thức đánh giá

> Trạng thái: **nháp** (W3-TV4-02, 24/11/2026; cập nhật 27/11/2026 theo reproduce iLIF `exist/` và #38). Chủ sở hữu: TV4. Mọi số trong mục này sinh từ script, lệnh tái tạo ở
> mục 8. Chi tiết đầy đủ và lịch sử quyết định: `data/README.md`, `data/checks/report.md`, `docs/contracts.md`.

## 1. Hai phiên bản EventStoryLine và vai trò của từng bản

Nhóm dùng EventStoryLine (ESC), repo `tommasoc80/EventStoryLine` ghim ở commit `46edefe`. Hai phiên bản có vai trò khác nhau:

| | ESC v0.9 | ESC v1.5 |
|---|---|---|
| Dùng cho | **Chỉ** reproduce bằng mã và setting gốc của từng repo; kiểm tra quy tắc tạo cặp | Manifest của nhóm: **mọi** so sánh, phân tích lỗi, demo |
| Vì sao | Thống kê trong các paper khớp v0.9 (DiffusECI, iLIF ghi dùng v0.9) | Bản mới nhất; nhãn gồm link của chuyên gia và của crowd |
| Số công bố đặt cạnh | Có (kết quả reproduce) | **Không** — khác dữ liệu, khác cách chia |

Cả hai bản có cùng 258 tài liệu, 22 topic và cùng token; khác nhau ở lớp chú thích (`data/README.md` mục 2):

| | v1.5 (manifest) | v0.9 | Paper (v0.9) |
|---|---:|---:|---:|
| Sự kiện | 5.188 | 5.334 | 5.334 |
| Cặp ứng viên intra / inter | 9.736 / 56.913 | 10.347 / 60.232 | — |
| Cặp nhân quả intra / inter | 2.089 / 4.195 | 1.764 / 3.841 | 1.770 / 3.855 |
| — trong đó chỉ có nhờ `.tab` (intra / inter) | 181 / 3.529 | 176 / 3.186 | — |

v1.5 ít sự kiện hơn (198 span bị bỏ, 52 span mới) nhưng nhiều cặp nhân quả hơn, chủ yếu do link `crowd` (chỉ gán cho sự
kiện cùng câu) và cặp `.tab`. Số cặp nhân quả v0.9 của nhóm thiếu 6 / 14 so với paper; mã DiffusECI trên cùng dữ liệu
cũng cho đúng 1.764 / 3.841, nên chênh lệch không do quy tắc của manifest (nguồn số của paper: chưa xác minh).

## 2. Sự kiện, cặp ứng viên và nhãn

- **Sự kiện:** markable `ACTION_*` / `NEG_ACTION_*` có ít nhất một `token_anchor`; span từ anchor đầu đến anchor cuối.
- **Cặp ứng viên:** **mọi** cặp sự kiện trong cùng tài liệu, không thứ tự (e1 đứng trước e2). `intra` khi cùng câu,
  ngược lại `inter`; `sent_dist` = khoảng cách câu.
- **Nhãn (thiết lập existence):** `label = 1` khi hai sự kiện được nối, theo chiều bất kỳ, bởi `PRECONDITION` hoặc
  `FALLING_ACTION` từ **một trong hai nguồn**, giống reader của DiffusECI:
  1. PLOT_LINK trong file XML (`source = "xml"`);
  2. dòng trong file `.tab` của `evaluation_format/full_corpus/<v>/event_mentions_extended/`, tức PLOT_LINK đã mở rộng
     theo đồng tham chiếu ECB+ (`source = "tab"` nếu chỉ có ở đây).
- Ở v1.5, link `experts` và `crowd` đều tính; `relType` rỗng không tính. 106 dòng `.tab` v1.5 trỏ tới span không còn là
  sự kiện bị bỏ qua (mã DiffusECI cũng bỏ).
- Nếu chỉ dùng XML, inter thiếu khoảng 80% cặp dương (v0.9: 655 thay vì 3.841). Vì vậy `source` là một chiều phân tích
  lỗi (`analysis/slices.py`); mô hình không được dùng nó làm đặc trưng.

**Kiểm tra quy tắc trên v0.9** (`data/checks/report.md`): sinh manifest trên v0.9 rồi so theo từng tài liệu với tập cặp
hai repo xuất ra.
- DiffusECI: tập cặp và nhãn **khớp hoàn toàn** (70.579 cặp; `source` trùng ở cả 5.605 cặp dương). 55 cặp mã gốc tạo
  theo hai chiều, 50 cặp trong đó có nhãn mâu thuẫn giữa hai chiều; gộp OR thì khớp.
- iLIF: tập cặp khớp; nhãn lệch 261 cặp, do pickle của tác giả (ví dụ `18_4ecbplus` gán dương 55/55 cặp; 45 cặp có
  PLOT_LINK nhân quả trong XML bị gán 0).
- Kết luận: quy tắc đạt và được áp dụng nguyên cho v1.5. Reproduce iLIF giữ nhãn pickle gốc; benchmark v1.5 dùng nhãn
  manifest chung cho mọi mô hình.

## 3. Chia dữ liệu

**Manifest (benchmark v1.5):** chia **theo topic**, tất định, không có seed.
- Dev: 2 topic cuối theo thứ tự số, **37 và 41**; dùng để chọn epoch / ngưỡng, không báo cáo như kết quả test.
- 5 fold trên 20 topic còn lại; mỗi fold test 4 topic liên tiếp, train 16 topic còn lại.

| Split | Topics | Docs | Events | Intra pairs | Inter pairs | Causal intra | Causal inter | Only .tab (intra / inter) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 37, 41 | 25 | 645 | 1254 | 7693 | 245 (19.5%) | 463 (6.0%) | 26 / 373 |
| fold 1 test | 1, 3, 4, 5 | 52 | 988 | 1996 | 10689 | 380 (19.0%) | 765 (7.2%) | 28 / 646 |
| fold 2 test | 7, 8, 12, 13 | 44 | 818 | 1591 | 8968 | 369 (23.2%) | 737 (8.2%) | 33 / 638 |
| fold 3 test | 14, 16, 18, 19 | 44 | 704 | 1550 | 5298 | 379 (24.5%) | 804 (15.2%) | 46 / 711 |
| fold 4 test | 20, 22, 23, 24 | 47 | 690 | 1103 | 4380 | 306 (27.7%) | 724 (16.5%) | 17 / 625 |
| fold 5 test | 30, 32, 33, 35 | 46 | 1343 | 2242 | 19885 | 410 (18.3%) | 702 (3.5%) | 31 / 536 |
| llm_subset | 1, 3, 4, 5 | 52 | 988 | 1996 | 10689 | 380 (19.0%) | 765 (7.2%) | 28 / 646 |

Bảng sinh bằng `python -m data.scripts.split_stats` (manifest v1.0). Tỉ lệ cặp dương inter khác nhau nhiều giữa các
fold: 3,5% ở fold 5 (topic dài, 19.885 cặp inter) so với 16,5% ở fold 4. Vì độ đo cộng dồn TP/FP/FN (mục 5), fold 5
chiếm 40% số cặp inter của 5 fold nhưng chỉ 19% số cặp dương inter; F1 inter micro chịu ảnh hưởng lớn của fold này.

**Repo gốc (chỉ để reproduce và giải thích chênh lệch)** — `data/README.md` mục 5:

| Repo | Test | Dev | Ghi chú |
|---|---|---|---|
| DiffusECI | topic 37, 41 (cố định) | KFold(5) theo **tài liệu** trên 20 topic còn lại, seed 1741 | Paper ghi ngược lại: 37, 41 là dev. Fold 0 của mã = fold 1 của nhóm |
| iLIF | KFold(5, shuffle) theo **tài liệu** trên 233 tài liệu, fold 1 seed 209: 47 tài liệu test | topic 37, 41 | Chọn epoch theo F1 dev |
| Dr.ECI | toàn bộ `full_eventstoryline.csv` theo giao thức Zhang et al. (zero-shot, không chia fold) | — | Reproduce chỉ chạy mẫu 200 cặp (Gemini; bản DeepSeek ở PR #32). Benchmark chạy DeepSeek trên `llm_subset` của manifest |

Benchmark v1.5 dùng split của manifest cho mọi mô hình thông qua adapter (không dùng split của repo).

## 4. Tập con LLM (`llm_subset`)

Toàn bộ test fold 1: 52 tài liệu, 12.685 cặp (intra 1.996 / 380 dương; inter 10.689 / 765 dương), thứ tự xáo bằng seed 42
trong `splits.json` (TV4 chốt 20/11/2026). Dr.ECI, Vanilla LLM, CoT LLM chỉ có kết quả trên tập này; các mô hình có huấn
luyện trích `llm_subset.jsonl` từ `fold1.jsonl`, nên mọi phương pháp so được trên cùng một tập. Nếu phần LLM bị cắt vì
trễ, phần đã chạy luôn là một tiền tố của danh sách và tập con được thu hẹp bằng contract-change (Khối B sprint 3).

## 5. Độ đo

`eval/eval.py` là script chấm chung duy nhất (`python -m eval.eval --pred predictions/<model_id> ...`):
- Precision / Recall / F1 của **lớp nhân quả**, tính riêng Intra, Inter và Intra+Inter.
- **Micro-average qua fold:** cộng TP/FP/FN của mọi fold rồi mới tính P/R/F1. Đây **không** phải trung bình F1 từng fold.
- Gold lấy từ manifest, không lấy trường `gold` của file dự đoán; mọi cặp manifest của `test_docs` đều được chấm, cặp
  thiếu trong file tính là `pred = 0` (có cảnh báo). File phải qua `eval/validate_predictions.py` (cặp lạ, trùng, sai
  `pair_type` là lỗi).
- Đơn vị là cặp sự kiện **không thứ tự**; giá trị phần trăm, làm tròn 2 chữ số.

Khác với cách chấm của repo gốc (đối chiếu trong `report/tables/eval_crosscheck.md`, W3-TV4-01):
- DiffusECI cộng 1 vào TP, số dự đoán dương và số gold dương trước khi tính P/R (+1 smoothing,
  `trainer.py:126-128`) và chấm theo mẫu của repo (có cặp xuất hiện hai chiều);
- iLIF upstream lấy trung bình số học F1 của từng fold (không phải micro). Reproduce Existence của nhóm train 2 lớp
  trên bộ `exist/` của tác giả như paper; với nhãn 0/1, metric upstream trùng existence. Run 3 lớp (bộ mặc định) chỉ
  dùng cho Direction; existence gộp từ run này (46,79 ở fold 1) chỉ để tham khảo (`reproduce_ilif.md`, PR #37, #39).

## 6. Chia theo tài liệu và chia theo topic

Reproduce cho thấy cùng một mô hình được F1 cao hơn hẳn khi dữ liệu đánh giá chia **theo tài liệu**:
- DiffusECI fold 0, cùng checkpoint epoch 17: dev (KFold theo tài liệu) Intra+Inter **63,16**, test topic 37/41 **40,41**
  (`reproduce_diffusECI.md` mục 2).
- iLIF Existence (2 lớp, bộ `exist/`), đủ 5 fold: F1 test (KFold theo tài liệu) **59,26 – 66,97**, trung bình
  **62,94** (công bố 62,5); F1 dev tốt nhất trên topic 37/41 chỉ **47,19 – 47,92** ở cả 5 fold (`best_dev_f1` trong
  `runs/ilif_repro_exist_fold<k>.yaml`, PR #39). Topic 37/41 là dev của iLIF, tức chính tập dùng để chọn epoch (số
  dev là giá trị cao nhất qua 30 epoch, nên đã lạc quan), mà vẫn thấp hơn test của cùng fold 12–20 điểm. Run 3 lớp cho cùng hướng:
  46,79 trên test, 33,36 trên topic 37/41.
- Cùng mô hình iLIF trên benchmark v1.5 chia theo topic: micro 5 fold **34,43** (`predictions/ilif`). Mức này khác
  reproduce cả ở cách chia lẫn dữ liệu (v1.5) và nhãn (manifest thay pickle), nên không quy hết cho cách chia.

Khi chia theo tài liệu, tài liệu đánh giá có thể cùng topic (cùng sự việc, nhiều bài báo về cùng một câu chuyện) với tài
liệu train. Đây có thể là một dạng **rò rỉ topic**. Tuy nhiên đây mới là **giả thuyết**: topic 37/41 có thể vốn khó hơn,
và với các lần chạy hiện có nhóm chưa tách được hai nguyên nhân. Manifest chia theo topic cho cả dev và test nên không có
vấn đề này, nhưng cũng không dùng được để tách hai nguyên nhân (topic 37/41 là dev cố định, và benchmark còn khác reproduce
ở dữ liệu và backbone). Hệ quả cho báo cáo: số trên benchmark v1.5 có thể thấp hơn số công bố; đây là **khác biệt giao
thức**, không đọc như mô hình kém đi.

## 7. Giới hạn

- Một seed cho mỗi mô hình; chưa đo phương sai giữa các seed.
- Dev cố định (2 topic, 25 tài liệu) nên chọn epoch / ngưỡng có độ nhiễu lớn. Với DiffusECI-base, mức `score` thay
  đổi theo topic: ngưỡng chọn trên dev 37/41 áp sang test làm micro F1 giảm từ 40,26 xuống 38,79, nên số chính giữ
  ngưỡng 0,5 (`reproduce_diffusECI.md` mục 3.1, `python -m models.diffusECI.scripts.score_threshold`).
- Nhãn `.tab` được mở rộng tự động theo đồng tham chiếu ECB+, có thể chứa nhiễu; slice `source` dùng để xem lỗi tập trung ở
  đâu, không dùng để loại cặp.
- LLM chỉ chấm trên fold 1, nên so sánh LLM với mô hình có huấn luyện chỉ dựa trên 1/5 dữ liệu.

## 8. Tái tạo

Chạy từ thư mục `ECI_NLP/`:

```bash
python -m data.scripts.download_esc --version all
python -m data.scripts.build_manifest --esc-version v0.9   # data/checks/manifest_v0.9/
python -m data.scripts.build_manifest --esc-version v1.5   # data/manifest/ (khớp data/manifest/SHA256SUMS)
python -m data.scripts.select_llm_subset --manifest data/manifest --fold 1 --seed 42 --max-requests 82390 --requests-per-pair 6.495 --write
python -m common.manifest_io data/manifest
python -m data.scripts.split_stats                         # bảng mục 3
python -m data.scripts.check_pairs --manifest data/checks/manifest_v0.9 --repo diffusECI=data/checks/diffusECI_pairs_fold1.jsonl --repo ilif=data/checks/ilif_pairs_fold1.jsonl --out data/checks/report.md
```
