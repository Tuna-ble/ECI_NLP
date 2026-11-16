# Dữ liệu — EventStoryLine (ESC)

Chủ sở hữu: **TV4**. Manifest hiện tại: **v0.2 (nháp)**, sinh từ ESC v1.5. Đóng băng ở G1 thành v1.0.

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

## 3. Manifest v0.2 — quy tắc đang dùng

```bash
python -m data.scripts.build_manifest --esc-version v0.9   # -> data/checks/manifest_v0.9/  (chỉ để kiểm tra, Tuần 2)
python -m data.scripts.build_manifest --esc-version v1.5   # -> data/manifest/ (chạy sau v0.9 để có cột so sánh)
python -m common.manifest_io data/manifest                 # kiểm tra schema
python -m data.scripts.build_manifest --esc-version v1.5 --no-tab --out <thư mục tạm>   # nhãn chỉ từ XML (v0.1), để so
```

Mỗi thư mục output gồm `documents.jsonl`, `pairs.jsonl`, `splits.json`, `VERSION`, `SHA256SUMS`, `stats.json`, `STATS.md`.
Kết quả sinh ra là tất định: chạy lại phải cho đúng `SHA256SUMS`.

| Mục | Quy tắc v0.2 | Trạng thái |
|---|---|---|
| `doc_id` | thuộc tính `doc_name` bỏ đuôi `.xml`, vd. `1_10ecbplus` | chốt |
| `topic` | tên thư mục topic, dạng chuỗi | chốt |
| Câu, token | nhóm theo `sentence`, sắp theo `number` (cả hai bắt đầu từ 0, liên tục trong mọi file) | chốt |
| Sự kiện | markable `ACTION_*` hoặc `NEG_ACTION_*` có ít nhất một `token_anchor`; bỏ markable không có anchor | v0.9 ra đúng 5.334 sự kiện như paper |
| Span | `token_start` = anchor đầu, `token_end` = anchor cuối (inclusive); `trigger` = các token anchor nối bằng dấu cách | 30 sự kiện có anchor không liền nhau, vd. `3_1ecbplus` e1: trigger "Pulls On", span "Pulls Gun On" |
| `event_id` | `e1, e2, …` theo thứ tự `(sent_id, token_start, token_end, m_id)` | chốt |
| Cặp ứng viên | **mọi** cặp sự kiện trong cùng tài liệu | chốt ở Tuần 2 (W2-TV4-03) |
| Nhãn | `label = 1` khi hai sự kiện được nối (không xét chiều) bởi quan hệ `relType` ∈ {PRECONDITION, FALLING_ACTION} từ **một trong hai nguồn**, giống reader của DiffusECI (`diffus_ie/data_modules/data_reader.py`): (1) PLOT_LINK trong file XML; (2) dòng trong file `.tab` cùng tên (`data/raw/esc_<v>_tab/<topic>/<doc>.tab`), tức PLOT_LINK đã mở rộng theo đồng tham chiếu ECB+. Mention trong `.tab` (danh sách `t_id` nối bằng `_`) khớp với sự kiện đầu tiên (thứ tự XML) có đúng danh sách `t_id` của `token_anchor`; dòng không khớp bị bỏ và đếm trong `tab_lines_skipped_not_event_pair`. v1.5 gồm cả link `experts` và `crowd` (TV4 quyết định 08/11/2026). `relType` rỗng (XML) hoặc `null` (`.tab`) → không tính | v0.2 (16/11/2026); xem mục 4 |
| `source` | chỉ có ở cặp `label = 1`: `"xml"` nếu có PLOT_LINK trong XML, ngược lại `"tab"` (chỉ có nhờ mở rộng đồng tham chiếu). Trường tùy chọn, `common/manifest_io.py` kiểm tra | v0.2 |
| Dev | 2 topic cuối theo thứ tự số: 37, 41 | TODO(verify) với mã DiffusECI/iLIF |
| 5 fold | 20 topic còn lại theo thứ tự số, mỗi fold 4 topic liên tiếp; train = 16 topic còn lại (xem `STATS.md`) | TODO(verify) với mã DiffusECI/iLIF ở Tuần 2 |
| `llm_subset` | `{"fold": 1, "docs": [], "selection_seed": 42}`; `docs` để trống | chọn ở Tuần 2 theo ngân sách |

Cùng quy tắc, cùng cách chia topic được áp dụng cho cả hai phiên bản.

## 4. So với số công bố (v0.9)

Bảng đầy đủ: `data/checks/manifest_v0.9/STATS.md` (cột "Paper (v0.9)").
- Số tài liệu, topic và sự kiện khớp paper.
- Số cặp nhân quả thấp hơn paper, nhất là inter-sentence.

- Số cặp nhân quả (v0.2, XML + `.tab`): 1.764 intra / 3.841 inter, so với paper 1.770 / 3.855 (thiếu 6 / 14).
  Chỉ dùng XML (v0.1) thì chỉ được 1.588 / 655: thiếu khoảng 80% cặp inter.

**Đã xác minh (16/11/2026):** tiền xử lý của DiffusECI ghép nhãn XML với `.tab` của `event_mentions_extended/` (PLOT_LINK
mở rộng theo đồng tham chiếu ECB+). TV1 phát hiện khi làm adapter (manifest v0.1 chấm nhãn gốc của DiffusECI trên topic
37, 41 chỉ được F1 0,62); TV4 đếm lại độc lập ra cùng số. Pickle của iLIF có 1.751 / 3.727 cặp dương
(`models/ilif/NOTES.md`), cũng gần số XML + `.tab`.

**Còn mở — W2-TV4-03:** so theo từng tài liệu, event và nhãn với tập cặp DiffusECI/iLIF xuất ra
(`data/checks/<model_id>_pairs_fold<k>.jsonl`), giải thích phần chênh còn lại (6 / 14 so với paper, 13 / 114 so với
iLIF), rồi ghi kết luận vào `data/checks/report.md`. Trên v1.5 có 106 dòng `.tab` không khớp sự kiện nào trong XML
(span lệch hoặc trỏ vào token không thuộc sự kiện); manifest bỏ các dòng này giống mã DiffusECI.

## 5. Ngoại lệ về kích thước file

`pairs.jsonl` vượt ngưỡng 5 MB của mục 4.6 trong đặc tả: khoảng 6,9 MB ở `data/manifest/` và 7,3 MB ở
`data/checks/manifest_v0.9/`. Hai file này **vẫn được commit**, vì đây là đầu vào chung của cả nhóm (TV4 quyết định
08/11/2026).
