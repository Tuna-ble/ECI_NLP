# Dữ liệu — EventStoryLine (ESC)

Chủ sở hữu: **TV4**. Manifest hiện tại: **v1.0 (đóng băng ở G1, 20/11/2026)**, sinh từ ESC v1.5. Mọi thay đổi theo quy trình contract-change (`docs/contracts.md` mục 10). Bản kiểm tra `data/checks/manifest_v0.9/` giữ v0.2.

## 1. Nguồn và cách tải

| | |
|---|---|
| Repo | https://github.com/tommasoc80/EventStoryLine |
| Commit cố định | `46edefee5e82e0917b823abe0a18bf8c7770f15c` (HEAD của `master` ngày 08/11/2026) |
| ESC v1.5 | `annotated_data/v1.5/` → `data/raw/esc_v1.5/` |
| ESC v0.9 | `annotated_data/v0.9/` → `data/raw/esc_v0.9/` |
| `.tab` v1.5 | `evaluation_format/full_corpus/v1.5/event_mentions_extended/` → `data/raw/esc_v1.5_tab/` (254 file) |
| `.tab` v0.9 | `evaluation_format/full_corpus/v0.9/event_mentions_extended/` → `data/raw/esc_v0.9_tab/` (253 file) |
| Checksum | `data/RAW_SHA256SUMS` (1.047 file = 540 XML + 507 `.tab`; không tính `.DS_Store`) |

```bash
python -m data.scripts.download_esc --version all     # hoặc v1.5 / v0.9; thoát mã 1 nếu checksum lệch
```

- Script dùng `git clone --filter=blob:none` + sparse-checkout, nên chỉ tải bốn thư mục trên (cần git ≥ 2.25).
- Clone với `core.autocrlf=false`: nếu để git đổi LF → CRLF (mặc định trên Windows) thì checksum sẽ lệch.
- `data/raw/` không commit. `.gitattributes` ghim `eol=lf` cho `data/manifest/`, `data/checks/`, `RAW_SHA256SUMS`.

## 2. ESC v0.9 và v1.5 khác nhau ở đâu

Chỉ ghi những gì đọc được trong repo ESC (README gốc, `annotated_data/v0.9/README.txt`) và đếm trực tiếp trên file XML.

**Giống nhau**
- Cả hai đều ở định dạng CAT-XML, một file cho mỗi tài liệu: `<topic>/<topic>_<n>ecbplus.xml.xml`.
- Cùng 22 thư mục topic: 1, 3, 4, 5, 7, 8, 12, 13, 14, 16, 18, 19, 20, 22, 23, 24, 30, 32, 33, 35, 37, 41.
- Cùng danh sách 258 tên file. Token đều có `t_id`, `sentence`, `number`.

**Khác nhau**
- *File kèm theo:* v0.9 có `corpus.dtd` trong mỗi topic, `README.txt` (mô tả định dạng) và
  `ECBStar-AnnotationGuidelines-v09.pdf`. v1.5 chỉ có file XML.
- *Nguồn nhãn:* theo README gốc, v1.5 gồm PLOT_LINK của chuyên gia (toàn bộ ESC v1.0) cộng thêm link của crowd. Trong
  v1.5 mỗi PLOT_LINK có thêm hai thuộc tính `origin` (`experts` | `crowd`) và `validated`. README gốc ghi thêm: link của
  crowd (ESC v1.2) chỉ được gán cho các sự kiện cùng câu.
- *Số lượng:* xem bảng tự sinh trong `data/manifest/STATS.md` (cột "Diff" = v1.5 − v0.9). Tóm tắt:
  - v1.5 có ít sự kiện hơn;
  - v1.5 có nhiều PLOT_LINK hơn, chủ yếu là link intra-sentence;
  - v1.5 không còn `LOCATION_LINK` (v0.9 có);
  - một số markable đổi loại giữa hai bản, vd. `m_id=3` trong `1_10ecbplus` là `ACTION_OCCURRENCE` ở v0.9 nhưng là
    `NEG_ACTION_OCCURRENCE` ở v1.5.
- *Định dạng đánh giá:* repo ESC còn có `evaluation_format/full_corpus/<version>/`, nơi PLOT_LINK đã được mở rộng theo
  quan hệ đồng tham chiếu của ECB+ (`create_gold_document.py`). Bản v0.9 có `coref_chain/` và `event_mentions_extended/`;
  bản v1.5 chỉ có `event_mentions_extended/`. Script tải `event_mentions_extended/` (thư mục mã DiffusECI đọc) để lấy
  nhãn cho manifest, xem mục 3.

## 3. Manifest v1.0 — quy tắc đã đóng băng

```bash
python -m data.scripts.build_manifest --esc-version v0.9   # -> data/checks/manifest_v0.9/  (chỉ để kiểm tra, Tuần 2)
python -m data.scripts.build_manifest --esc-version v1.5   # -> data/manifest/ (chạy sau v0.9 để có cột so sánh)
python -m data.scripts.select_llm_subset --manifest data/manifest --fold 1 --seed 42 --max-requests 82390 --requests-per-pair 6.495 --write
python -m common.manifest_io data/manifest                 # kiểm tra schema
python -m data.scripts.build_manifest --esc-version v1.5 --no-tab --out <thư mục tạm>   # nhãn chỉ từ XML (v0.1), để so
```

Mỗi thư mục output gồm `documents.jsonl`, `pairs.jsonl`, `splits.json`, `VERSION`, `SHA256SUMS`, `stats.json`, `STATS.md`.
Kết quả sinh ra là tất định: chạy lại phải cho đúng `SHA256SUMS`.

| Mục | Quy tắc v1.0 | Trạng thái |
|---|---|---|
| `doc_id` | thuộc tính `doc_name` bỏ đuôi `.xml`, vd. `1_10ecbplus` | chốt |
| `topic` | tên thư mục topic, dạng chuỗi | chốt |
| Câu, token | nhóm theo `sentence`, sắp theo `number` (cả hai bắt đầu từ 0, liên tục trong mọi file) | chốt |
| Sự kiện | markable `ACTION_*` hoặc `NEG_ACTION_*` có ít nhất một `token_anchor`; bỏ markable không có anchor | v0.9 ra đúng 5.334 sự kiện như paper |
| Span | `token_start` = anchor đầu, `token_end` = anchor cuối (inclusive); `trigger` = các token anchor nối bằng dấu cách | 30 sự kiện có anchor không liền nhau, vd. `3_1ecbplus` e1: trigger "Pulls On", span "Pulls Gun On" |
| `event_id` | `e1, e2, …` theo thứ tự `(sent_id, token_start, token_end, m_id)` | chốt |
| Cặp ứng viên | **mọi** cặp sự kiện trong cùng tài liệu | khớp cả DiffusECI và iLIF trên v0.9. Có 261 cặp khác nhãn iLIF (mục 4) |
| Nhãn | `label = 1` khi hai sự kiện được nối (không xét chiều) bởi quan hệ `relType` ∈ {PRECONDITION, FALLING_ACTION} từ **một trong hai nguồn**, giống reader của DiffusECI (`diffus_ie/data_modules/data_reader.py`): (1) PLOT_LINK trong file XML; (2) dòng trong file `.tab` cùng tên (`data/raw/esc_<v>_tab/<topic>/<doc>.tab`), tức PLOT_LINK đã mở rộng theo đồng tham chiếu ECB+. Mention trong `.tab` (danh sách `t_id` nối bằng `_`) khớp với sự kiện đầu tiên (thứ tự XML) có đúng danh sách `t_id` của `token_anchor`; dòng không khớp bị bỏ và đếm trong `tab_lines_skipped_not_event_pair`. v1.5 gồm cả link `experts` và `crowd` (TV4 quyết định 08/11/2026). `relType` rỗng (XML) hoặc `null` (`.tab`) → không tính | v1.0 (quy tắc từ v0.2, 16/11/2026); xem mục 4 |
| `source` | chỉ có ở cặp `label = 1`: `"xml"` nếu có PLOT_LINK trong XML, ngược lại `"tab"` (chỉ có nhờ mở rộng đồng tham chiếu). Trường tùy chọn, `common/manifest_io.py` kiểm tra | v1.0 |
| Dev | 2 topic cuối theo thứ tự số: 37, 41 | chốt theo Khối A; các repo chia khác, xem mục 5 |
| 5 fold | 20 topic còn lại theo thứ tự số, mỗi fold 4 topic liên tiếp; train = 16 topic còn lại (xem `STATS.md`) | chốt theo Khối A; các repo chia khác, xem mục 5 |
| `llm_subset` | Toàn bộ test fold 1: 52 tài liệu, 12.685 cặp. Danh sách theo thứ tự xáo trộn seed 42 | TV4 chốt ngày 20/11/2026 (thay tập con 1 tài liệu chọn ngày 19/11) |

Cùng quy tắc, cùng cách chia topic được áp dụng cho cả hai phiên bản.

**Tập con LLM trên v1.5.** Mỗi lần sinh lại manifest, chạy tiếp lệnh `select_llm_subset --write` đầy đủ ở trên để khôi phục tập con. Script xáo trộn danh sách tài liệu đã sắp theo ID và dừng ở tài liệu đầu tiên vượt trần. Với trần hiện tại, script chọn **toàn bộ 52 tài liệu** test fold 1: **1.996 cặp intra (380 dương)** và **10.689 cặp inter (765 dương)**, tổng 12.685 cặp (100% fold 1). Vì vậy các phương pháp LLM và các mô hình có giám sát được chấm trên cùng tập test fold 1.

**Lý do (TV4 chốt 20/11/2026).** Tập con chọn ngày 19/11 theo quota Free Tier chỉ có 1 tài liệu (`1_19ecbplus`, 406 cặp, 26 cặp dương). Với 8 cặp dương intra, mỗi TP intra đổi recall intra 12,5 điểm %. Như vậy không đủ để so sánh các phương pháp, và tập này chỉ đại diện cho một topic.

**Ước tính request.** Model là `gemini-3.5-flash-lite` theo run card của TV3. Ước tính Dr.ECI dùng 899/200 = 4,495 request/cặp theo run card `runs/dreci_repro_zhang_sample.yaml` trên nhánh `tv3/w2-dreci` (commit `ee4ee47`). Cộng giả định một request/cặp cho mỗi baseline Vanilla và CoT theo `docs/api_budget.md` mục 6 của cùng nhánh, tổng là **6,495 request/cặp**. Trần tái tạo là **82.390 request**, làm tròn lên từ 12.685 × 6,495 = 82.389,08. Trần 82.389 chỉ chọn được 51 tài liệu (kiểm tra bằng dry-run). Với đơn giá giả định 0,0044447 USD/cặp cho ba phương pháp, chi phí ước tính khoảng **56 USD**. Với quota Free Tier 500 request/ngày của một project mà TV3 ghi nhận, lượng này cần khoảng 165 ngày. Kế hoạch chạy và gói dịch vụ do TV3 quản lý trong `docs/api_budget.md`. Mọi dự đoán của một phương pháp phải dùng cùng một model ID. Tỉ lệ 4,495 request/cặp đo trên mẫu 100 intra / 100 inter, còn fold 1 có 84% cặp inter. Vì vậy cần đo lại sau khi chạy và cập nhật ngân sách trong `docs/api_budget.md`. Khi báo cáo, ghi kèm số cặp dương.

## 4. Thống kê: v1.5 (manifest) / v0.9 / paper

Bảng đầy đủ: `data/manifest/STATS.md` và `data/checks/manifest_v0.9/STATS.md` (cột "Paper (v0.9)"). Ô `—` là không có số.

| Thống kê | v1.5 (`data/manifest`) | v0.9 (`data/checks/manifest_v0.9`) | Paper (v0.9) | Giải thích |
|---|---:|---:|---:|---|
| `documents` | 258 | 258 | 258 | Cùng 258 tài liệu. |
| `topics` | 22 | 22 | 22 | Cùng 22 topic. |
| `events` | 5.188 | 5.334 | 5.334 | v1.5 ít hơn v0.9 146 sự kiện. Token của 258 tài liệu giống hệt nhau giữa hai bản. Chênh lệch chỉ do lớp chú thích sự kiện. So tập token anchor của sự kiện trong từng tài liệu (không so theo `m_id`, vì `m_id` được đánh số lại): 198 span là sự kiện ở v0.9 nhưng không còn là sự kiện ở v1.5 (197 span không còn markable, 1 span đổi thành `HUMAN_PART_ORG`), rải trên 112 tài liệu, vd. "following", "spate", "its", "north". Ngược lại, v1.5 thêm 52 span sự kiện mới: 5.334 − 198 + 52 = 5.188. v0.9 khớp paper. |
| `pairs_intra` | 9.736 | 10.347 | — | Hệ quả của số sự kiện: mọi cặp trong cùng tài liệu đều là ứng viên. |
| `pairs_inter` | 56.913 | 60.232 | — | Như `pairs_intra`. |
| `causal_intra` | 2.089 | 1.764 | 1.770 | v1.5 nhiều hơn do thêm link `crowd` (`plot_links_origin_crowd`); README gốc ESC ghi link crowd chỉ gán cho sự kiện cùng câu (mục 2). v0.9 thiếu 6 so với paper: tập cặp DiffusECI xuất ra trên v0.9 cũng cho đúng 1.764 (`models/diffusECI/NOTES.md`, mục xuất cặp; `data/checks/report.md`) nên chênh lệch không do quy tắc của manifest; nguồn gốc số của paper: TODO(verify). Pickle iLIF: 1.751. |
| `causal_inter` | 4.195 | 3.841 | 3.855 | v1.5 nhiều hơn chủ yếu do cặp chỉ có nhờ `.tab` (so hai hàng `causal_inter_source_tab`). v0.9 thiếu 14 so với paper: DiffusECI cũng cho đúng 3.841 (như trên); nguồn gốc số của paper: TODO(verify). Pickle iLIF: 3.727. |
| `causal_total` | 6.284 | 5.605 | — | Tổng intra + inter. |
| `causal_intra_source_xml` | 1.908 | 1.588 | — | Cặp dương có PLOT_LINK trong XML. |
| `causal_intra_source_tab` | 181 | 176 | — | Cặp dương chỉ có nhờ `.tab`. |
| `causal_inter_source_xml` | 666 | 655 | — | Cặp dương có PLOT_LINK trong XML. |
| `causal_inter_source_tab` | 3.529 | 3.186 | — | Cặp dương chỉ có nhờ `.tab`; đây là phần lớn cặp inter (mở rộng theo đồng tham chiếu ECB+). |
| `plot_links` | 2.626 | 2.266 | — | v1.5 nhiều hơn do thêm link `crowd`, chủ yếu intra-sentence (mục 2). |
| `plot_links_origin_crowd` | 336 | — | — | Chỉ v1.5 có thuộc tính `origin`. |
| `tab_lines_skipped_not_event_pair` | 106 | 0 | — | Dòng `.tab` không khớp span sự kiện nào trong XML; manifest bỏ qua giống mã DiffusECI. v0.9 không có dòng nào bị bỏ (`stats.json` không ghi bộ đếm bằng 0), nên với v0.9, `.tab` khớp hoàn toàn với sự kiện XML. Ở v1.5, các dòng bị bỏ là hệ quả của mục `events`: `.tab` v1.5 vẫn trỏ tới một số span không còn là sự kiện. |
| `events_non_contiguous` | 30 | 30 | — | Anchor không liền nhau, span = anchor đầu..cuối (mục 3). |

Số sinh từ `stats.json`; khi sinh lại manifest phải cập nhật bảng.

**Đã xác minh (16/11/2026):** tiền xử lý của DiffusECI ghép nhãn XML với `.tab` của `event_mentions_extended/` (PLOT_LINK
mở rộng theo đồng tham chiếu ECB+). TV1 phát hiện khi làm adapter (manifest v0.1 chấm nhãn gốc của DiffusECI trên topic
37, 41 chỉ được F1 0,62); TV4 đếm lại độc lập ra cùng số. Chỉ dùng XML (v0.1) thì chỉ được 1.588 / 655 cặp intra / inter,
thiếu khoảng 80% cặp inter.

**Kiểm tra quy tắc tạo cặp (W2-TV4-03):** `data/checks/report.md`, sinh bằng
`python -m data.scripts.check_pairs --manifest data/checks/manifest_v0.9 --repo diffusECI=data/checks/diffusECI_pairs_fold1.jsonl --repo ilif=data/checks/ilif_pairs_fold1.jsonl --out data/checks/report.md`.
File iLIF là bản chuẩn hóa TV2 bàn giao (`data/checks/ilif_handoff.md`), SHA256 bắt đầu bằng `b32dd1875033`.
- DiffusECI: **KHỚP** trên v0.9. 70.634 dòng của repo = 70.579 cặp không chiều + 55 cặp xuất hiện hai chiều
  (`duplicate_rows`); 70.579 cặp chung, `only_repo` = 0, `only_manifest` = 0, `label_agree` = 70.579.
- Cặp dương của repo: 1.764 intra / 3.841 inter, bằng manifest v0.9.
- Cặp dương chỉ có nhờ `.tab`: manifest có 3.362 cặp, repo cũng gán dương cả 3.362 cặp (`man_tab_repo1`). Trường `source` trong file xuất của DiffusECI (PR #14) trùng với manifest ở cả 5.605 cặp dương (`source_compared` = `source_agree` = 5.605). File iLIF không có trường `source`.
- 50 trong 55 cặp hai chiều có nhãn mâu thuẫn (`duplicate_label_conflict`); gộp OR thì khớp 100% (xem `data/checks/report_causes.md`).
- iLIF: tập cặp **KHỚP** (70.579 cặp ứng viên trùng nhau), nhãn **KHÔNG KHỚP** (70.318 cặp trùng nhãn). Có 67 cặp chỉ iLIF gán dương và 194 cặp chỉ manifest gán dương. Tính cả hai chiều lệch, iLIF ít hơn 13 cặp dương intra và 114 cặp dương inter. Chênh lệch nằm ở nhãn pickle của tác giả: 45 cặp có PLOT_LINK nhân quả ngay trong XML gốc bị iLIF gán 0, và ở `18_4ecbplus` pickle gán dương cả 55/55 cặp. Chi tiết trong `data/checks/report_causes.md`.
- **Kết luận W2-TV4-03: quy tắc tạo cặp của `build_manifest.py` đạt.** Không sửa quy tắc và không sinh lại manifest v1.5.
- Ngày 19/11/2026, TV4 chốt dùng nhãn pickle gốc khi reproduce iLIF trên v0.9 và dùng nhãn manifest chung (XML và `.tab`) cho mọi mô hình khi so sánh trên v1.5.

## 5. Cách chia dữ liệu của từng repo (chỉ để giải thích chênh lệch)

| Repo | Dev | Test | Train/dev | Seed | Dẫn chứng |
|---|---|---|---|---|---|
| Manifest (nhóm) | topic 37, 41 | 5 fold theo topic, mỗi fold 4 topic liên tiếp theo thứ tự số; fold 1 test = 1, 3, 4, 5 | 16 topic còn lại | — (tất định) | `data/manifest/STATS.md`; theo Khối A, giữ nguyên |
| DiffusECI | KFold(5) trên 20 topic còn lại, theo tài liệu | topic 37, 41 (cố định) | `random.shuffle` theo **tài liệu** rồi `KFold(n_splits=5)` không shuffle; fold 0 của mã = fold 1 của nhóm | `seed_everything(1741)` | `models/diffusECI/NOTES.md` mục 4; `data_preparer.py:128-152`, `main.py:29`; tác giả để TODO "Fix the data split to public" (`data_preparer.py:127`) |
| iLIF | topic 37, 41 | `KFold(n_splits=5, shuffle=True, random_state=seed)` trên 233 tài liệu, không theo topic; fold 1 seed 209: 186 train / 47 test | epoch chọn theo dev F1 | 209 (fold 1) | `process.py:74`; `upstream/main.py:163`, `upstream/main.py:224`; `models/ilif/NOTES.md` mục e |
| Dr.ECI | — (zero-shot, không train) | toàn bộ `data/zhang et/full_eventstoryline.csv` theo giao thức Zhang et al., không chia fold | — | — | `models/dreci/NOTES.md` mục 7 trên nhánh `tv3/w2-dreci` (commit `ee4ee47`, chưa merge). Tuần 2 chỉ chạy mẫu 200 cặp (100 intra / 100 inter, seed 42), mục 8 |

Các repo chia khác manifest → kiểm tra quy tắc tạo cặp so theo tài liệu (W2-TV4-03); benchmark v1.5 dùng split của
manifest qua adapter.

## 6. Ngoại lệ về kích thước file

`pairs.jsonl` vượt ngưỡng 5 MB của mục 4.6 trong đặc tả: khoảng 6,9 MB ở `data/manifest/` và 7,3 MB ở
`data/checks/manifest_v0.9/`. Hai file này **vẫn được commit**, vì đây là đầu vào chung của cả nhóm (TV4 quyết định
08/11/2026).
