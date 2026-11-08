# Dữ liệu — EventStoryLine (ESC)

Chủ sở hữu: **TV4**. Manifest hiện tại: **v0.1 (nháp)**, sinh từ ESC v1.5. Đóng băng ở G1 thành v1.0.

## 1. Nguồn và cách tải

| | |
|---|---|
| Repo | https://github.com/tommasoc80/EventStoryLine |
| Commit cố định | `46edefee5e82e0917b823abe0a18bf8c7770f15c` (HEAD của `master` ngày 08/11/2026) |
| ESC v1.5 | `annotated_data/v1.5/` → `data/raw/esc_v1.5/` |
| ESC v0.9 | `annotated_data/v0.9/` → `data/raw/esc_v0.9/` |
| Checksum | `data/RAW_SHA256SUMS` (540 file; không tính `.DS_Store`) |

```bash
python -m data.scripts.download_esc --version all     # hoặc v1.5 / v0.9; thoát mã 1 nếu checksum lệch
```

- Script dùng `git clone --filter=blob:none` + sparse-checkout, nên chỉ tải hai thư mục trên (cần git ≥ 2.25).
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
  bản v1.5 chỉ có `event_mentions_extended/`. Script **chưa** tải phần này (ngoài phạm vi Tuần 1).

## 3. Manifest v0.1 — quy tắc đang dùng

```bash
python -m data.scripts.build_manifest --esc-version v0.9   # -> data/checks/manifest_v0.9/  (chỉ để kiểm tra, Tuần 2)
python -m data.scripts.build_manifest --esc-version v1.5   # -> data/manifest/ (chạy sau v0.9 để có cột so sánh)
python -m common.manifest_io data/manifest                 # kiểm tra schema
```

Mỗi thư mục output gồm `documents.jsonl`, `pairs.jsonl`, `splits.json`, `VERSION`, `SHA256SUMS`, `stats.json`, `STATS.md`.
Kết quả sinh ra là tất định: chạy lại phải cho đúng `SHA256SUMS`.

| Mục | Quy tắc v0.1 | Trạng thái |
|---|---|---|
| `doc_id` | thuộc tính `doc_name` bỏ đuôi `.xml`, vd. `1_10ecbplus` | chốt |
| `topic` | tên thư mục topic, dạng chuỗi | chốt |
| Câu, token | nhóm theo `sentence`, sắp theo `number` (cả hai bắt đầu từ 0, liên tục trong mọi file) | chốt |
| Sự kiện | markable `ACTION_*` hoặc `NEG_ACTION_*` có ít nhất một `token_anchor`; bỏ markable không có anchor | v0.9 ra đúng 5.334 sự kiện như paper |
| Span | `token_start` = anchor đầu, `token_end` = anchor cuối (inclusive); `trigger` = các token anchor nối bằng dấu cách | 30 sự kiện có anchor không liền nhau, vd. `3_1ecbplus` e1: trigger "Pulls On", span "Pulls Gun On" |
| `event_id` | `e1, e2, …` theo thứ tự `(sent_id, token_start, token_end, m_id)` | chốt |
| Cặp ứng viên | **mọi** cặp sự kiện trong cùng tài liệu, không mở rộng theo đồng tham chiếu | **tạm**, chốt ở Tuần 2 (W2-TV4-03) |
| Nhãn | `label = 1` khi có PLOT_LINK `relType` ∈ {PRECONDITION, FALLING_ACTION} nối hai sự kiện, không xét chiều. v1.5 gồm cả link `experts` và `crowd` (TV4 quyết định 08/11/2026). PLOT_LINK có `relType` rỗng → không tính | tạm, theo quy tắc cặp |
| Dev | 2 topic cuối theo thứ tự số: 37, 41 | TODO(verify) với mã DiffusECI/iLIF |
| 5 fold | 20 topic còn lại theo thứ tự số, mỗi fold 4 topic liên tiếp; train = 16 topic còn lại (xem `STATS.md`) | TODO(verify) với mã DiffusECI/iLIF ở Tuần 2 |
| `llm_subset` | `{"fold": 1, "docs": [], "selection_seed": 42}`; `docs` để trống | chọn ở Tuần 2 theo ngân sách |

Cùng quy tắc, cùng cách chia topic được áp dụng cho cả hai phiên bản.

## 4. So với số công bố (v0.9)

Bảng đầy đủ: `data/checks/manifest_v0.9/STATS.md` (cột "Paper (v0.9)").
- Số tài liệu, topic và sự kiện khớp paper.
- Số cặp nhân quả thấp hơn paper, nhất là inter-sentence.

**Giả thuyết, chưa xác minh — TODO(verify) ở Tuần 2:** tiền xử lý của các paper mở rộng nhãn theo chuỗi đồng tham chiếu
sự kiện của ECB+ (giống `evaluation_format/` của ESC), nên số cặp inter tăng mạnh. Cần đối chiếu với tập cặp mà
DiffusECI/iLIF xuất ra (`data/checks/<model_id>_pairs_fold<k>.jsonl`), rồi ghi kết luận vào `data/checks/report.md`.

## 5. Ngoại lệ về kích thước file

`pairs.jsonl` vượt ngưỡng 5 MB của mục 4.6 trong đặc tả: khoảng 6,8 MB ở `data/manifest/` và 7,2 MB ở
`data/checks/manifest_v0.9/`. Hai file này **vẫn được commit**, vì đây là đầu vào chung của cả nhóm (TV4 quyết định
08/11/2026).
