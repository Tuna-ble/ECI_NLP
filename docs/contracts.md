# Giao ước dữ liệu và giao diện

> Bản Markdown của mục 5 trong `dac_ta_cong_viec.docx`. Chủ sở hữu: **TV4**. Phát hành Tuần 1, **đóng băng ở G1**
> (manifest v1.0). Sau G1 mọi thay đổi phải theo quy trình ở cuối tài liệu. Sửa ở đây thì sửa cả bản docx.

## 1. `data/manifest/documents.jsonl`

```json
{"doc_id": "<tên file gốc bỏ đuôi>", "topic": "1",
 "sentences": [["The", "fire", "killed", "..."], ["..."]],
 "events": [{"event_id": "e1", "sent_id": 0, "token_start": 1, "token_end": 1, "trigger": "fire"}]}
```

- `sent_id`, `token_start`, `token_end` bắt đầu từ 0; `token_end` **tính cả** token cuối.
- `event_id` dạng `e1, e2, ...` đánh theo thứ tự `(sent_id, token_start)`; duy nhất trong tài liệu.
- Ví dụ chỉ minh họa cấu trúc; giá trị `doc_id` thật ghi trong `data/README.md`.

## 2. `data/manifest/pairs.jsonl`

```json
{"doc_id": "...", "e1": "e3", "e2": "e7", "pair_type": "inter", "sent_dist": 2, "label": 1, "source": "tab"}
{"doc_id": "...", "e1": "e3", "e2": "e8", "pair_type": "inter", "sent_dist": 3, "label": 0}
```

- e1 đứng trước e2 trong văn bản; mỗi cặp không thứ tự đúng một dòng.
- `pair_type = "intra"` khi hai sự kiện cùng câu; `sent_dist = |sent_id(e2) − sent_id(e1)|`.
- `label = 1` nếu có quan hệ PRECONDITION hoặc FALLING_ACTION theo bất kỳ chiều nào, lấy từ PLOT_LINK trong XML
  **hoặc** từ file `.tab` của `evaluation_format/full_corpus/<v>/event_mentions_extended/` (PLOT_LINK mở rộng theo
  đồng tham chiếu ECB+), giống reader của DiffusECI. Chi tiết và số liệu: `data/README.md` mục 3–4.
- `source` (tùy chọn, **chỉ** có ở cặp `label = 1`): `"xml"` nếu có PLOT_LINK trong XML, ngược lại `"tab"`. Dùng cho
  phân tích lỗi; mô hình không được dùng làm đặc trưng. Code đọc manifest phải chấp nhận trường này.
- Manifest được sinh từ **ESC v1.5**.
- **Quy tắc tạo cặp ứng viên và gán nhãn** (có mở rộng theo đồng tham chiếu hay không, inter-sentence lấy những cặp nào)
  phải giống quy tắc tiền xử lý của DiffusECI/iLIF. Cách kiểm tra (Tuần 2): chạy `build_manifest.py` trên **v0.9** rồi so
  với tập cặp repo xuất ra; quy tắc đã khớp trên v0.9 mới được áp dụng cho v1.5. Kết luận ghi trong `data/README.md`.

## 3. `data/manifest/splits.json`

```json
{"version": "1.0",
 "dataset": "ESC v1.5",
 "dev_topics": ["..", ".."],
 "folds": [{"fold": 1, "train_docs": ["..."], "test_docs": ["..."]}],
 "llm_subset": {"fold": 1, "docs": ["..."], "selection_seed": 42}}
```

`folds` có 5 phần tử, `fold` từ 1 đến 5.

## 4. File dự đoán

```
predictions/<model_id>/fold<k>.jsonl      (k = 1..5)
predictions/<model_id>/llm_subset.jsonl
```

```json
{"doc_id": "...", "e1": "e3", "e2": "e7", "pair_type": "inter", "sent_dist": 2,
 "gold": 1, "pred": 0, "score": 0.42, "model": "ilif", "fold": 1}
```

- Một dòng cho mỗi cặp trong `test_docs` của fold; `score` là xác suất lớp nhân quả, `null` nếu mô hình không có.
- Cặp thiếu → `eval.py` tính `pred = 0` và cảnh báo; cặp không có trong manifest hoặc trùng lặp → lỗi.
- Với mô hình có huấn luyện, `llm_subset.jsonl` được **trích từ `fold1.jsonl`** bằng script, không chạy riêng.
- `dreci`, `vanilla_llm`, `cot_llm` chỉ có `llm_subset.jsonl`.

## 5. Model ID

`diffusECI` · `ilif` · `dreci` · `roberta_base` · `vanilla_llm` · `cot_llm` · `hybrid` · `ilif_roberta`. Không thêm/đổi tên khi chưa qua TV4.

`ilif_roberta` là iLIF dùng encoder `roberta-base`, chỉ dành cho thí nghiệm ablation backbone, bổ sung ngày 18/12/2026.

## 6. Run card

```yaml
# runs/<model_id>_<fold1..fold5|llm_subset>.yaml   (manifest v1.5)
# runs/<model_id>_repro_fold<k>.yaml               (reproduce v0.9)
# runs/<model_id>_<tên-ngắn>.yaml                  (lần chạy khác, vd. chạy thử)
model: ilif
setting: manifest            # manifest (qua adapter, ESC v1.5) | original (repo gốc, dữ liệu tác giả)
data: esc_v1.5               # esc_v1.5 (manifest) | esc_v0.9 (reproduce)
upstream_commit: <hash>      # commit repo gốc
repo_commit: <hash>          # commit repo nhóm lúc chạy
fold: 1
seed: 42
hardware: {gpu: "T4 16GB", ram_gb: 12, platform: "Colab"}
time: {train_min: 0, infer_min: 0}
params: {total: 0, trainable: 0}
peak_vram_gb: 0
checkpoint: "ECI_NLP_shared/checkpoints/ilif/fold1/"
log: "ECI_NLP_shared/logs/ilif_fold1_<timestamp>.log"
llm: null                    # với LLM: {api_model: "...", calls: 0, tokens_in: 0, tokens_out: 0, cost_usd: 0}
notes: ""
```

## 7. File gán nhãn lỗi

```
# analysis/annotations/<model_id>.csv
doc_id,e1,e2,pair_type,sent_dist,gold,pred,error_types,explanation,annotator
```

`error_types`: một hoặc nhiều mã, ngăn cách bằng `;` — `DIST`, `IMPLICIT`, `INDIRECT`, `TEMPORAL`, `COREF`,
`ITER_PROP`, `LONG_DOC`, `LABEL_NOISE`, `OTHER`.

## 8. Giao diện demo

```python
# demo/models/<model_id>.py
MODEL_ID = "ilif"
SUPPORTS_LIVE = False

def predict(doc, mode="precomputed"):
    """doc: một dòng documents.jsonl.
    Trả về list[{e1, e2, pair_type, score, pred, explanation}] (explanation có thể None)."""
```

Chế độ `precomputed` đọc thẳng từ `predictions/`. Chế độ `live`: Dr.ECI qua API; DiffusECI/RoBERTa chỉ khi có GPU;
iLIF không chạy live (xung đột môi trường).

## 9. Định dạng xuất cặp để kiểm tra (giao ước tạm, Tuần 2)

```
data/checks/<model_id>_pairs_fold<k>.jsonl
{"doc_id": "...", "fold": k, "split": "train"|"dev"|"test",
 "e1_span": [sent_id, token_start, token_end], "e2_span": [sent_id, token_start, token_end],
 "e1_trigger": "...", "e2_trigger": "...", "label": 0|1, "raw_label": "<nhãn gốc trong repo>"}
```

Đây là tập cặp trong dữ liệu **v0.9** của repo; được so với manifest sinh thử trên v0.9 (`data/checks/manifest_v0.9/`).
Chỉ số theo quy ước manifest. Nếu repo dùng subword/offset ký tự thì quy về token và ghi cách quy đổi vào `NOTES.md`.

## 10. Thay đổi giao ước

1. Mở issue có nhãn `contract-change`: đổi gì, vì sao, ảnh hưởng ai.
2. TV4 quyết định trong 1 ngày; nếu đồng ý thì tăng phiên bản (vd. manifest v1.1), cập nhật file này và bản docx.
3. Thông báo cả nhóm; owner bị ảnh hưởng chạy lại phần liên quan.
4. AI không bao giờ được tự đổi giao ước.
