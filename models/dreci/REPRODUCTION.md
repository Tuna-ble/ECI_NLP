# Hướng dẫn tái lập thí nghiệm Dr.ECI

Tài liệu này hướng dẫn thiết lập môi trường, chuẩn bị dữ liệu, chạy pipeline Dr.ECI, tổng hợp kết quả và đánh giá dự đoán. Các đường dẫn bên dưới được tính từ thư mục gốc repository `ECI_NLP/`.

> **Lưu ý:** pipeline gọi LLM qua API nên kết quả, thời gian chạy và chi phí có thể thay đổi theo model/provider, trạng thái cache và giới hạn API. Hãy ghi lại cấu hình model và giữ lại các file output của mỗi lần chạy.


## Evidence của reproduction lịch sử Zhang 200 sample

Evidence của lần reproduction Zhang 200 mẫu (seed 42) được lưu tại:

```text
runs/evidence/dreci_repro_zhang_sample/
├── all_reasoner_extracted.csv
├── all_reasoner_extracted.jsonl
└── result/
    ├── explorer_ds.jsonl
    ├── explorer_choose.jsonl
    ├── mediator_ds.jsonl
    ├── get_mediator.jsonl
    ├── reasoner_ds.jsonl
    ├── metrics.json
    ├── report.md
    └── run.log
```

### Phạm vi và số liệu được ghi nhận


| Artifact / trường | Giá trị ghi nhận | Phạm vi |
|---|---:|---|
| `metrics.json`, `report.md` — Explorer | 200 mẫu | Đầu vào 200 mẫu |
| Choose | 150 mẫu | Mẫu được chọn từ Explorer |
| Mediator / Get Mediator | 150 mẫu | Các mẫu được Choose chuyển tiếp |
| Reasoner | 149 mẫu trong `reasoner_ds.jsonl` | Có chênh lệch 1 mẫu so với 150 mẫu đầu vào; chưa xác định nguyên nhân |
| `all_reasoner_extracted.jsonl` | 150 dòng | File tổng hợp extracted reasoner; không đồng nhất số dòng với số record Reasoner stage |
| API calls | 899 | Giá trị báo cáo trong `metrics.json`/`report.md` |
| Input tokens | 412,157 | Giá trị báo cáo trong `metrics.json`/`report.md` |
| Output tokens | 164,179 | Giá trị báo cáo trong `metrics.json`/`report.md` |
| Cache hits | 0 | Giá trị báo cáo trong `metrics.json`/`report.md` |
| Runtime | 10,191.79 giây | Giá trị đo được trong `metrics.json`/`report.md` |


Các số liệu trên là giá trị được artifacts của run ghi lại. Số record Reasoner stage (149) không khớp với số mẫu được chọn/chuyển Mediator (150); evidence hiện có chưa giải thích được chênh lệch này. Không suy diễn rằng toàn bộ 150 mẫu đều có Reasoner output.


Đây là evidence lịch sử, không phải output của hướng dẫn chạy mới. Evidence smoke test riêng được lưu tại `runs/evidence/dreci_smoke/`, gồm API-stat CSV và hai thư mục replay cache-miss/cache-hit; chúng tách biệt với evidence reproduction Zhang 200 sample ở tree bên trên.


## Evidence smoke test cache-miss/cache-hit

Artifacts smoke test được lưu riêng tại `runs/evidence/dreci_smoke/`, không thuộc tree reproduction Zhang bên trên:

```text
runs/evidence/dreci_smoke/
├── api_stats_when_cache_hit.csv
├── api_stats_when_cache_miss.csv
├── dreci_20261114_223547_cache_miss/
└── dreci_20261114_224716_cache_hit/
```

Mỗi thư mục replay chứa output các stage, `metrics.json` và `run.log`. Hai API-stat CSV lưu thông tin call/token theo cache-hit/cache-miss.

## 1. Cấu trúc các file chính

| File | Chức năng |
|---|---|
| `models/dreci/scripts/agent1/explorer_ds.py` | Explorer: chạy các câu hỏi/prompt ban đầu trên dữ liệu đầu vào |
| `models/dreci/scripts/agent2/choose.py` | Choose: chọn mẫu có ít nhất một câu trả lời `Yes` trong ba trường prompt |
| `models/dreci/scripts/agent2/mediator_ds.py` | Mediator: phân tích các mẫu được Choose chọn |
| `models/dreci/scripts/agent3/get_mediator.py` | Trích xuất/chuẩn hóa thông tin Mediator để đưa sang Reasoner |
| `models/dreci/scripts/agent3/reasoner_ds.py` | Reasoner: tạo câu trả lời cuối cùng |
| `models/dreci/scripts/run_experiment.py` | Bộ điều phối pipeline, chia mẫu thành batch, chạy các bước và tạo báo cáo từng batch |
| `models/dreci/scripts/merge_reasoner.py` | Đọc các `reasoner_ds.jsonl` trong thư mục run, trích xuất 8 Rule và tạo CSV/JSONL dự đoán |
| `models/dreci/scripts/evaluate.py` | Đối chiếu prediction với ground truth; báo cáo Overall và Intra/Inter nếu có |
| `models/dreci/scripts/core.py` | Tính P/R/F1 cho lớp nhãn `0` từ file JSONL có `predicted_label` và `true_label` |
| `models/dreci/scripts/sample_zhang.py` | Lấy mẫu 100 Intra + 100 Inter từ CSV, seed 42 |


## 2. Chuẩn bị môi trường

Thực hiện tại thư mục gốc `ECI_NLP/`.

### 2.1. Cấu hình API

Tạo file `.env` tại thư mục gốc `ECI_NLP/` (có thể sao chép từ `.env.example`) và điền thông tin provider/model đang sử dụng:

```dotenv
LLM_PROVIDER=
LLM_API_KEY=
LLM_BASE_URL=
LLM_MODEL_NAME=
ECI_DRIVE_DIR=
```

- `LLM_PROVIDER`: tên provider LLM.
- `LLM_API_KEY`: API key.
- `LLM_BASE_URL`: endpoint/base URL nếu provider cần.
- `LLM_MODEL_NAME`: model được gọi.
- `ECI_DRIVE_DIR`: thư mục chứa dataset mặc định nếu không truyền `--input` cho Explorer. Tốt nhất truyền input mọi lúc 

Không đưa API key vào Git hoặc chia sẻ file `.env`.


## 3. Dataset

Ví dụ 1 file data:


```text
models/dreci/adapters/eventstoryline_200.json
```

File này có thể được dùng trực tiếp làm input cho Explorer. Script `explorer_ds.py` hỗ trợ JSON array, JSON object và JSONL.

Để chạy trên một dataset khác, truyền đường dẫn qua tham số `--input`. Tham số `--start` và `--end` đánh số mẫu từ **1** và đều bao gồm mẫu ở đầu/cuối khoảng.


## 4. Chạy pipeline tự động

`run_experiment.py` được thiết kế để đặt ở thư mục gốc khi chạy, vì script dùng thư mục chứa chính nó làm `ROOT` và tìm `.env`, `common/`, `models/` và `output/` theo vị trí này.

Do file trong repository hiện nằm ở `models/dreci/scripts/run_experiment.py`, hãy sao chép nó ra thư mục gốc trước:

```bash
cp models/dreci/scripts/run_experiment.py run_experiment.py
```

Trên Windows PowerShell:

```powershell
Copy-Item models/dreci/scripts/run_experiment.py run_experiment.py
```

Chạy một khoảng mẫu, ví dụ 1–10:


```bash
python run_experiment.py --input models/dreci/adapters/eventstoryline_200.json --start 1 --end 10
```

Chạy 200 mẫu đầu:


```bash
python run_experiment.py --input models/dreci/adapters/eventstoryline_200.json --start 1 --end 200
```

Có thể thay `--input`, `--start` và `--end` để chạy dataset hoặc khoảng mẫu khác. `--end` là inclusive (bao gồm mẫu cuối).


### 4.1. Chia batch và các biến điều khiển

Pipeline chia khoảng mẫu thành batch. Mặc định `EXPERIMENT_BATCH_SIZE=10`; các batch được chạy tuần tự. Các biến sau có thể đặt trong môi trường shell trước khi chạy:


| Biến | Giá trị mặc định | Ý nghĩa |
|---|---:|---|
| `EXPERIMENT_BATCH_SIZE` | `10` | Số mẫu tối đa trong một batch |
| `GEMINI_STAGE_COOLDOWN` | `1` giây | Thời gian chờ giữa các stage gọi API |
| `GEMINI_429_RETRIES` | `2` | Số lần retry khi phát hiện rate limit HTTP 429 |
| `MEDIATOR_LIMIT` | `10` | Giới hạn mẫu Mediator khi chạy script độc lập; runner tự đặt `0` để xử lý toàn bộ output batch trước đó |
| `REASONER_LIMIT` | `10` | Giới hạn mẫu Reasoner khi chạy script độc lập; runner tự đặt `0` để xử lý toàn bộ output batch trước đó |


Ví dụ đặt batch size là 5:

**Linux/macOS:**
```bash
EXPERIMENT_BATCH_SIZE=5 python run_experiment.py --input models/dreci/adapters/eventstoryline_200.json --start 1 --end 20
```

**Windows PowerShell:**
```powershell
$env:EXPERIMENT_BATCH_SIZE="5"
python run_experiment.py --input models/dreci/adapters/eventstoryline_200.json --start 1 --end 20
```

Pipeline tạo thư mục báo cáo cho từng batch dưới:

```text
runs/dreci_zhang_200_seed42/
```

Tên thư mục batch thể hiện số batch và khoảng mẫu. Mỗi batch có `report.html`, `report.md`, `metrics.json`, `run.log` và các file JSONL stage có sẵn. Các output dùng chung trong `output/` được dọn giữa các batch để tránh sử dụng nhầm kết quả batch trước.


## 5. Chạy từng stage thủ công

Các script stage sử dụng đường dẫn input/output cố định trong repository. Chạy các lệnh sau từ thư mục gốc `ECI_NLP/`, theo đúng thứ tự.


### Bước 1 — Explorer

```bash
python models/dreci/scripts/agent1/explorer_ds.py --input models/dreci/upstream/data/ESC/intra_sent_causality.json --start 1 --end 10
```

Output:

```text
output/explorer_ds.jsonl
```

### Bước 2 — Choose

```bash
python models/dreci/scripts/agent2/choose.py
```

Input: `output/explorer_ds.jsonl`  
Output: `output/explorer_choose.jsonl`

Choose tính số câu trả lời `Yes` trong ba trường `causation_ans`, `causal_ans`, `causality_ans`. Mẫu được chọn khi `q >= 1`; các mẫu không được chọn không được ghi vào file output Choose.

### Bước 3 — Mediator

```bash
python models/dreci/scripts/agent2/mediator_ds.py
```

Input: `output/explorer_choose.jsonl`  
Output: `output/mediator_ds.jsonl`

### Bước 4 — Get Mediator

```bash
python models/dreci/scripts/agent3/get_mediator.py
```

Input: `output/mediator_ds.jsonl`  
Output: `output/get_mediator.jsonl`

### Bước 5 — Reasoner

```bash
python models/dreci/scripts/agent3/reasoner_ds.py
```

Input: `output/get_mediator.jsonl`  
Output: `output/reasoner_ds.jsonl`


## 6. Tổng hợp kết quả Reasoner từ nhiều run/batch

Script `merge_reasoner.py` tìm đệ quy các file `reasoner_ds.jsonl` trong thư mục input, trích xuất kết quả Rule 1–8 và tạo `all_reasoner_extracted.csv` cùng `all_reasoner_extracted.jsonl`.


Ví dụ, tổng hợp các batch trong thư mục run:

```bash
python models/dreci/scripts/merge_reasoner.py --input-dir runs/dreci_zhang_200_seed42 --output-dir runs/dreci_zhang_200_seed42/merged
```

Output:

```text
runs/dreci_zhang_200_seed42/merged/all_reasoner_extracted.csv
runs/dreci_zhang_200_seed42/merged/all_reasoner_extracted.jsonl
```

Các cột CSV gồm `item_id`, `true_label`, `Rule 1` đến `Rule 8`, và `predicted_label`. `predicted_label=1` nếu có ít nhất một Rule được trích xuất là `Yes`; ngược lại bằng `0`. Nếu không trích xuất được JSON chứa `Rules`, các Rule được đặt `No` theo logic của script.


## 7. Đánh giá

### 7.1. Evaluate trên toàn bộ ground truth

```bash
python models/dreci/scripts/evaluate.py --ground-truth models/dreci/adapters/eventstoryline_200.json --predictions runs/dreci_zhang_200_seed42/merged/all_reasoner_extracted.csv
```

Script ghép dự đoán với ground truth bằng `item_id` (tạo từ `events_id`), đánh giá Overall và phân nhóm Intra/Inter nếu cột `type` có các giá trị tương ứng. Sample không có prediction được xem là `predicted_label=0` và vẫn nằm trong đánh giá; script có in số sample bị thiếu.

Các metric được in: Accuracy, Precision, Recall, F1 và confusion matrix. Precision/Recall/F1 sử dụng lớp dương `1` theo mặc định của `sklearn.metrics`.

### 7.2. Core — metric cho lớp 0

```bash
python models/dreci/scripts/core.py runs/dreci_zhang_200_seed42/merged/all_reasoner_extracted.jsonl
```

`core.py` đếm dự đoán lớp `0` (`predicted_label == 0`), ground truth lớp `0` (`true_label == 0`) và số trường hợp đúng của lớp 0, sau đó tính Precision, Recall và F1 cho lớp 0. Đây không phải cùng cách tính với metric lớp dương trong `evaluate.py`.


## 8. Lấy Zhang sample (100 Intra + 100 Inter)

Script lấy mẫu từ CSV Zhang, chọn 100 dòng `intra` và 100 dòng `inter`, sử dụng seed 42, sau đó trộn hai nhóm và gán `sample_id` từ 1 đến 200. Script giữ thêm `source_row_id` để truy lại dòng gốc.


```bash
python models/dreci/scripts/sample_zhang.py --input "models/dreci/upstream/data/zhang et/full_eventstoryline.csv" --output models/dreci/adapters/zhang_200_sample_seed42.csv
```

Output CSV:

```text
models/dreci/adapters/zhang_200_sample_seed42.csv
```

> **Quan trọng:** `sample_zhang.py` tạo CSV sample. Pipeline Explorer hiện nhận JSON/JSONL theo cấu trúc dữ liệu Explorer, vì vậy CSV sample này không thể truyền thẳng vào `run_experiment.py`/`explorer_ds.py`. Cần `adapters/zhang_to_explorer.py` chuyển đổi dữ liệu tương thích trước khi dùng sample Zhang làm input pipeline. Không xem việc chạy 1–200 mẫu đầu của ESC là tương đương với chạy Zhang 200 sample.


## 9. Các file output

| File | Nội dung |
|---|---|
| `output/explorer_ds.jsonl` | Kết quả Explorer trên input range |
| `output/explorer_choose.jsonl` | Các mẫu được Choose chọn (`q >= 1`) |
| `output/mediator_ds.jsonl` | Kết quả Mediator |
| `output/get_mediator.jsonl` | Kết quả sau bước trích xuất Mediator |
| `output/reasoner_ds.jsonl` | Kết quả Reasoner |
| `runs/dreci_zhang_200_seed42/dreci_batch.../metrics.json` | Số lượng mẫu qua các stage, thời gian, API/cache/token metrics được báo cáo trong log stage cuối |
| `runs/dreci_zhang_200_seed42/dreci_batch.../run.log` | Log của batch |
| `runs/dreci_zhang_200_seed42/dreci_batch.../report.html` | Báo cáo HTML |
| `runs/dreci_zhang_200_seed42/dreci_batch.../report.md` | Báo cáo Markdown tóm tắt |


## 10. Lưu ý về khả năng tái lập

- Ghi lại provider, tên model, thời điểm chạy và các biến môi trường liên quan.
- Cache có thể làm lần chạy sau giảm số API calls và thời gian; không xóa cache nếu muốn tái sử dụng kết quả đã lưu.
- Pipeline có thể dừng khi một stage lỗi; kiểm tra `run.log` và trạng thái trong `report.md`/`metrics.json`.
- Khi API rate limit, runner có cơ chế nhận diện dấu hiệu 429 và retry stage; hãy kiểm tra log để biết stage có tiếp tục thành công hay không.
- `Choose` chỉ chuyển các sample có `q >= 1` sang Mediator. Vì vậy, số sample Reasoner có thể ít hơn số sample Explorer. Khi báo cáo metric, cần nêu rõ evaluation set và cách xử lý sample không có prediction.
- Không coi `MEDIATOR_LIMIT`/`REASONER_LIMIT` mặc định của script chạy độc lập là cấu hình cho toàn bộ experiment; runner điều chỉnh các biến này để stage downstream xử lý output của batch.

## 11. Các lưu ý khác và colab
- Những cách gọi file .py bên trên mang tính ví dụ, nên tham khảo colab mình gửi
- Link: https://drive.google.com/drive/u/2/folders/1GnEjTqgtPATqOmR0puTb5VAk_W__WiLJ


## 12. Hướng dẫn chạy
- Những file cần thiết có trong link phần 11
- Ở Drive của tôi, tạo thư mục ECI
- Bên trong thư mục ECI tạo 1 thư mục ECI_NLP
- Bên trong thư mục ECI giải nén api_cache-20261122T123105Z-1-001.zip
- Bên trong thư mục ECI chép file eventstoryline_200.json vào
- Bên trong ECI_NLP giải nén repo của nhóm vào
- Dùng file ipynb chạy
- Nếu có lỗi thì hãy gọi TV3