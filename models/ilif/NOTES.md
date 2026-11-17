# Ghi chú iLIF — W1-TV2-04

## Thư mục kết quả Drive chung của TV2

[Kết quả Colab/iLIF trên Google Drive](https://drive.google.com/drive/folders/1vpdqia0oi1Lxe4YRknL_SjfYEaHUSEQ_?usp=sharing).

Người dùng xác nhận ngày 18/11/2026: các kết quả Drive của những lần chạy sau sẽ nằm trong thư mục này. Dùng làm điểm tra cứu chung; khi bàn giao từng run cần ghi thêm tên thư mục con/file và hash từ summary để phân biệt phiên bản. Link được lưu theo người dùng cung cấp; chưa kiểm tra quyền truy cập hay nội dung Drive trực tiếp.

## W2-TV2-05 — exporter, đã có kết quả Colab do người dùng cung cấp

**Cập nhật kiểm chứng trực tiếp 18/11:** đã tải JSONL/summary Drive và xác minh hash toàn bộ file. Phát hiện 30 event không liên tục có end/trigger pickle không đúng XML; đã bổ sung `xml_event` và `align_export.py`, tạo bản chuẩn hóa với hash `b32dd18750334e1028e779ef506afcf8231d32621df5e82ebae1134b7e3c573d`. Bản này giữ nguyên 70.579 cặp, split và nhãn; toàn bộ span/trigger khớp XML. Chi tiết artifact, hash, kiểm chứng và cách tái tạo nằm ở [bàn giao W2-TV2-05](../../data/checks/ilif_handoff.md). Bản chuẩn hóa chưa upload Drive; có thể tạo từ JSONL Drive bằng align_export (không cần torch). Các ghi nhận ban đầu bên dưới được giữ để truy vết, không thay cho kết quả kiểm chứng mới này.

Ngày 18/11/2026, người dùng chạy lại bản sửa và gửi output PASS: 70.579 cặp, dương intra/inter 1.751/3.727, train/dev/test 186/25/47 tài liệu; JSONL 13.816.314 byte. Ba mẫu có doc_id=1_1ecbplus, Leaves ở [1,2,2], Checks Into ở [1,6,7], left ở [3,3,3], moving ở [3,10,10]. Các mẫu khớp ID/tọa độ XML sau ánh xạ. File JSONL và summary được người dùng lưu trong thư mục Drive chung ở trên; không commit JSONL >5 MB. Chưa có nội dung summary/hash trong repo, chưa xác minh trực tiếp artifact Drive, chưa merge PR.

Chạy trong env iLIF: `python -m models.ilif.adapters.export_pairs --cache-path "$ILIF_DATA_DIR" --output data/checks/ilif_pairs_fold1.jsonl`.

Script giữ split KFold seed 209, raw_label 0/1/2, label=int(raw_label!=0), source=null. process_event.py đã trừ 1 khỏi sentence của NPY trước khi ghi node_event. Biên WordPiece bắt đầu sau [CLS]; exporter cộng độ dài WordPiece từng token câu gốc, tìm biên start/end exclusive rồi đổi end sang inclusive. Biên không khớp gây lỗi. Cần torch để đọc scalar tensor.

Bản xuất trước khi sửa có 13.317.521 byte, ID 1_1 và câu Leaves=0; giữ ghi nhận này để phân biệt với bản đã sửa ở trên. Bản sửa dùng --documents (mặc định data/checks/manifest_v0.9/documents.jsonl), nối ID 1_1 với 1_1ecbplus và tìm từng câu bằng toàn bộ chuỗi token thay vì cộng hằng số. Chỉ bỏ ký tự lỗi U+FFFD khi so câu (32_1 có token XML �unemployed, pickle unemployed); số lượng/thứ tự token giữ nguyên. Trigger đầu ra lấy từ token XML. Không khớp hoặc nhiều câu khớp thì dừng lỗi. Đã kiểm ánh xạ câu thành công trên toàn bộ 258 tài liệu bằng metadata pickle thật. Tài liệu 1_1 ánh xạ các câu 0..7 sang 1..8; mẫu Leaves/Checks Into trùng mẫu DiffusECI về span và trigger.

Tổng dương yêu cầu 1751 intra/3727 inter. Sau export thành công có summary JSON kèm hash. Nếu lệnh lỗi, JSONL có thể dở: không bàn giao và dùng đường dẫn mới khi chạy lại. File >5.000.000 byte giữ Drive, không commit. Code có AI hỗ trợ; chưa có kết quả reproduce mới.

Mọi đường dẫn `upstream/...:dòng` dưới đây tương đối với `models/ilif/`. Snapshot: `d89b0267051183da52d59ac5bb8d2b3fa775c8eb`. Đây là khảo sát mã và metadata thật, **chưa phải kết quả huấn luyện**.

## a. Cấu trúc pickle

`upstream/data/process_esc_csr.py:5` định nghĩa `ESC_features`. `load_and_cache_features()` load pickle (`:55`), trả list features; mỗi feature là **một tài liệu**, không phải một cặp (`upstream/features_pkl_process/process.py:58`). Pickle lưu tên lớp `__main__.ESC_features`, nên chạy từ module cần alias trong `__main__`; wrapper đã làm việc này.

| Trường | Kiểu / nội dung |
| --- | --- |
| `topic_id`, `doc_id` | str; ví dụ `1`, `1_1` |
| `enc_text` | str văn bản tài liệu ghép từ token |
| `enc_tokens` | list token ID BERT của toàn tài liệu, không thêm special token |
| `sentences` | list các câu, mỗi câu là list token gốc |
| `enc_input_ids`, `enc_mask_ids` | torch.Tensor `[số câu, 105]` trong mẫu đã kiểm tra; token ID và attention mask |
| `node_event` | list `[sent_id, [start, end]]`, vị trí event trong câu sau WordPiece; end exclusive khi model trích vector |
| `t1_pos`, `t2_pos` | list chỉ số node event của hai vế cho từng cặp |
| `target` | list int 0/1/2 ở bộ mặc định, 0/1 ở bộ `exist/` |
| `rel_type` | list int 0 intra, 1 inter |
| `event_pairs` | list `[node1, node2]`, cùng số phần tử với target/rel_type/t1_pos/t2_pos |

Nguồn trường: `upstream/data/process_esc_csr.py:11`; nguồn tạo tensor/vị trí: `upstream/features_pkl_process/process_event.py:36`, `:58`; end exclusive: `upstream/model/model.py:128`. `collate_fn` chỉ lấy tensor và graph của `batch[0]` (`upstream/data/process_esc_csr.py:35`), nên phải giữ batch_size=1.

Thống kê đo bằng metadata-only unpickler (bỏ qua storage tensor, chỉ giữ shape; không gọi torch):

| Bộ pickle mặc định | Tài liệu | Topic | Event | Cặp intra | Cặp inter | Nhân quả intra | Nhân quả inter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train/test pool | 233 | 20 | 4668 | 8999 | 52066 | 1575 | 3358 |
| dev | 25 | 2 | 666 | 1348 | 8166 | 176 | 369 |

Tổng 258 tài liệu, 5334 event; số cặp nhân quả là 1751 intra + 3727 inter = 5478. Các số này là của pickle tại commit trên; không ép thành 1770/~3855 trong tài liệu dự án. TV4 cần đối chiếu quy tắc gán nhãn/tiền xử lý Tuần 2. `PICKLE_INSPECTION.json` ghi hash, kiểu, shape và thống kê từng file (cả bộ `exist/`). Log `runs/evidence/ilif_smoke/inspect_data.txt` đã xác nhận load train/dev bằng torch thật (`mode=real_torch`, trường tensor và shape); không suy đoán dtype không được log in ra.

Lệnh tái sinh thống kê, từ root ECI_NLP, sau khi chuẩn bị dữ liệu:

```bash
python -m models.ilif.scripts.inspect_pickles "$ILIF_DATA_DIR"/*_features.pkl
# Trong env iLIF: thêm --with-torch để load tensor thật.
```

## b. Nhãn và số lớp

`upstream/features_pkl_process/process_event.py:89`: `NONE→0`, `PRECONDITION→1`, mọi nhãn khác đi vào `else→2`; vì vậy không được giả định mã đã kiểm tra riêng `FALLING_ACTION`. Model MLP trả `no_of_classes` logit (`upstream/model/model.py:46`); parser mặc định 3 lớp (`upstream/parameter.py:36`).

Bộ mặc định có target 0/1/2. Bộ `data/database/exist/` có 0/1 và đảo thứ tự một số event_pairs (2674 cặp train, 193 dev có node1 > node2), không phải chỉ đổi nhãn của bộ mặc định. Chưa chọn bộ đó làm giao thức reproduce. Theo định nghĩa dự án, existence cần độc lập `gold != 0` và `pred != 0`; triển khai/gộp nhãn thuộc Tuần 2, không làm trong smoke test Tuần 1.

## c. Cặp ứng viên

`process_event.py:85` chỉ duyệt `doc_pair` có sẵn, **không** tạo tích Descartes/các tổ hợp từ ESC XML. Mỗi cặp lấy event index ở `[2]`, `[3]`, nhãn ở `[6]`, số câu ở `[7]`, `[8]`; cùng câu là intra (`:86`).

Kiểm tra trực tiếp **từng tài liệu** của cả bốn pickle: tập cặp sau chuẩn hóa chiều đúng bằng mọi tổ hợp hai node event, không có trùng lặp. Bộ mặc định luôn node1 < node2. Đây là kết luận về pickle được cấp, không chứng minh cách mở rộng nhãn theo coreference từ XML; bước so khớp đó thuộc Tuần 2.

## d. features_pkl_process làm gì

`upstream/features_pkl_process/process.py:54` đọc `./XXX.npy` bằng NumPy với allow_pickle, không đọc ESC XML. Đầu vào cần dict `data_document[topic][doc][0] = [sentences, event_nodes, doc_pairs]` (theo các chỉ số thực sự được dùng tại `:61` và `process_event.py:16`).

`process_event.py:15` dùng BertTokenizer `bert-base-uncased`: encode cả văn bản cho `enc_tokens`; encode từng câu, pad/truncate 105 (`process.py:40`, `process_event.py:43`); chèn marker `[CLS]` để xác định span event, encode tạm max_length=120 và xóa marker lấy vị trí (`process_event.py:66`). Phụ thuộc NumPy, torch, transformers và tokenizer tải từ Hugging Face.

Node record cần ít nhất các vị trí `[2]` (event index), `[4]` (sentence ID 1-based), `[5]` (chuỗi vị trí tách bằng `_`). Pair record cần các vị trí ở mục c. Kết quả ghi vào `./database/EventStoryLine_bert_intra_and_inter_{train,dev}_features.pkl` (`process.py:79`); thư mục phải tồn tại. File ZIP trong thư mục có cùng nội dung logic hai script (khác newline), không bổ sung bước XML→NPY.

## e. Fold, dev, đánh giá và paper

`process.py:74` tách topic `37`, `41` làm dev. `upstream/main.py:163` dùng `KFold(n_splits=5, shuffle=True, random_state=seed)` trên **233 feature tài liệu**, không GroupKFold theo topic (`:176`). Fold 1 seed 209 có 186 train, 47 test theo kích thước KFold; danh sách cụ thể được wrapper lưu khi thực thi. Không tự đổi split gốc hay split manifest của TV4.

`upstream/main.py:224` chọn epoch theo dev F1; test được đánh giá mỗi epoch. Các độ đo fold cuối được lấy trung bình (`:245` trở đi), không cộng TP/FP/FN qua fold như eval chung. Wrapper chỉ chạy một fold nên dòng upstream “5-Fold Avg” thực tế là số của một fold. Không ghi nó như kết quả năm fold.

**Cần TV4 xem trước benchmark Tuần 2:** `upstream/utils.py:56` có tên `transfor3to2` nhưng dùng **gold** để quyết định biến đổi pred: gold=1, pred=2 bị biến thành gold=1, pred=0. Vì vậy không phải phép gộp độc lập hai lớp nhân quả. `compute_f1` (`:35`) chỉ kiểm nonzero sau bước biến đổi; không thể nhìn riêng hàm này rồi kết luận toàn pipeline đang đánh giá existence. Smoke test giữ nguyên hành vi tác giả và đánh dấu rõ trong run card.

Paper Table 1 báo F1 existence intra/inter/all = 71.2/59.1/62.5; phần 4.1 phân biệt thiết lập direction và existence. Nguồn: https://aclanthology.org/2024.acl-long.210.pdf . Chưa có số reproduce của nhóm và chưa kết luận bản `exist/` tái lập được Table 1. Cần TV4 chốt cách chạy/đánh giá existence từ bằng chứng này trước khi so kết quả; không tự sửa metric upstream.

## f. Chạy trên ESC v1.5 cần gì

Repo này **không có pipeline hoàn chỉnh ESC XML→pickle**: bước XML→`XXX.npy` thiếu; chỉ có NPY→features. Đoạn NPY đó gắn với bố cục record và topic dev v0.9 tại các dòng nêu trên. Pickle lại gắn lớp Python `__main__.ESC_features`, cần xử lý alias khi load.

Tuần 3 cần adapter **ngoài upstream** nhận documents/pairs/splits manifest v1.5 từ TV4 và tạo đủ 13 trường ở mục a, cùng ánh xạ event_id↔node index để xuất predictions đúng manifest. Chuyển span token gốc 0-based inclusive sang WordPiece exclusive; kiểm tra event vượt 105 token, không im lặng cắt mất trigger; không đồng nhất giới hạn này với 512 token toàn tài liệu vì BERT ở đây chạy từng câu (`upstream/model/model.py:66`).

Phải giữ candidate set, label, train/test/dev đúng manifest, không tái dùng KFold tài liệu của upstream cho benchmark v1.5. Quy tắc truyền nhãn coreference/quan hệ cần được đối chiếu trên v0.9 trước khi đóng băng. Chưa viết adapter v1.5, không sinh dữ liệu hay predictions giả.

## Ghi nhận cho biên bản G1 — review TV1 ngày 14/11/2026

TV4 cần ghi các điểm sau vào biên bản G1 và quyết định giao thức trước benchmark: `transfor3to2` phạt sai chiều; KFold upstream theo tài liệu; pipeline thiếu bước XML → NPY. Dẫn chứng nằm ở mục d/e/f phía trên. Không tự đổi metric, split hay tập cặp để xử lý các khác biệt này.

Đối chiếu số cặp nhân quả do TV1 cung cấp trong review:

| Nguồn | Intra | Inter |
| --- | ---: | ---: |
| Pickle iLIF (đã đo metadata tại TV2) | 1751 | 3727 |
| DiffusECI, XML ∪ .tab, cặp không thứ tự (TV1 báo cáo) | 1764 | 3841 |
| Số tham chiếu paper trong review TV1 | 1770 | 3855 |

Chênh lệch tổng số giữa DiffusECI và iLIF là 13 intra / 114 inter; TV2 chưa tự tái kiểm số DiffusECI. Chênh lệch tổng số chưa xác định các cặp lệch, chiều lệch hay nguyên nhân. W2-TV4-03 cần so theo từng tài liệu, ID event, tập cặp và nhãn trước khi kết luận quy tắc cho manifest v1.5.

Thay đổi `.gitignore` dùng chung cần TV4 được thông báo khi review; chưa gửi thông báo ngoài repo.

## Smoke test có bằng chứng — W1-TV2-03

Run `smoke_20261113_165851` trên Colab Tesla T4 hoàn thành train/test/dev 1 epoch fold 1, seed 209, BERT-base-uncased, exit code 0. F1 test upstream = 0.2827067669172933; đây là smoke metric nhạy chiều, không phải benchmark existence trong Table 1. Số đo, log và các giới hạn truy vết (repo_commit null do ZIP, checkpoint binary chưa có trong archive) nằm trong `runs/ilif_smoke_summary.md`. Không trộn kết quả từ lần chạy `smoke_20261113_164521` cũng có trong ZIP.
