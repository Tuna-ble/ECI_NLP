# Dr.ECI — NOTES

> Phạm vi: mô tả pipeline Dr.ECI hiện có trong `models/dreci/scripts/` và đối chiếu với thiết kế gốc trong `models/dreci/upstream/`.
> Các số dòng dưới đây tham chiếu mã nguồn tại thời điểm khảo sát. Không sửa mã trong `upstream/`.

## Evidence reproduction Zhang 200 sample

Artifacts của reproduction lịch sử được lưu tại:


`runs/evidence/dreci_repro_zhang_sample/`

- `result/metrics.json` và `result/report.md` ghi nhận run từ sample 1 đến 200, Explorer xử lý 200, Choose chọn 150, Mediator/Get Mediator xử lý 150, Reasoner có 149 record; API calls 899, cache hits 0, input tokens 412,157, output tokens 164,179, runtime 10,191.79 giây.
- `result/run.log` là log thực thi.
- Các stage JSONL lưu output từng bước.
- `all_reasoner_extracted.csv` và `all_reasoner_extracted.jsonl` là kết quả tổng hợp.

Có chênh lệch giữa 150 mẫu chuyển tới Reasoner và 149 record trong `reasoner_ds.jsonl`; chưa xác định nguyên nhân. Không dùng số 150 để khẳng định Reasoner tạo output cho đủ 150 mẫu. Evidence smoke test hiện được lưu tại `runs/evidence/dreci_smoke/`, bao gồm API-stat CSV cache-hit/cache-miss và hai thư mục replay cache-miss/cache-hit. Đây là evidence lịch sử, không phải lần reproduction mới.

Giữ nguyên artifacts này như evidence lịch sử; không coi đây là kết quả chạy mới.

## 1. Các agent, thứ tự chạy và điều kiện dừng sớm

Theo README gốc, Dr.ECI có **4 agent logic** trong 2 giai đoạn: Discovery gồm Causal Explorer và Mediator Detector; Reasoning gồm Direct Reasoner và Indirect Reasoner (`upstream/README.md:20-29`).

Trong bản chạy của nhóm, thứ tự các script là:

1. **Causal Explorer** — `scripts/agent1/explorer_ds.py`: với mỗi cặp sự kiện, gửi 3 prompt lần lượt hỏi về `causal relationship`, `causation`, `causality`. Ba phản hồi được ghi vào `causal_ans`, `causation_ans`, `causality_ans` (`scripts/agent1/explorer_ds.py:241-305`).
2. **Choose** — `scripts/agent2/choose.py`: đây là bước lọc offline, không gọi LLM. Đặt `q` bằng số câu trả lời `Yes` trong ba phản hồi; giữ mẫu khi `q >= 1` (`scripts/agent2/choose.py:45-49,73-97`).
3. **Mediator Detector** — `scripts/agent2/mediator_ds.py`: gọi LLM một lần cho mỗi mẫu đã qua Choose để tìm mediator (`scripts/agent2/mediator_ds.py:271-310`).
4. **Get Mediator** — `scripts/agent3/get_mediator.py`: bước xử lý offline, trích câu trả lời của Subquestion 4 từ `mediator_ans`, ghi vào `mediator_ans_formal` (`scripts/agent3/get_mediator.py:12,34-69,83-102`).
5. **Reasoner** — `scripts/agent3/reasoner_ds.py`: gọi LLM để suy luận quan hệ nhân quả, đưa `mediator_ans_formal` vào prompt và lưu phản hồi ở `reasoner_ans` (`scripts/agent3/reasoner_ds.py:229-231,258-298`).

**Lưu ý về “4 agent”:** Direct Reasoner và Indirect Reasoner là hai nhánh reasoning theo thiết kế. README nói nếu có mediator (`E_st != ∅`) thì dùng Indirect Reasoner, nếu không có mediator thì dùng Direct Reasoner (`upstream/README.md:27-29`). Tuy nhiên, wrapper DeepSeek/Gemini hiện tại dùng chung một script `reasoner_ds.py` và một prompt; chưa thấy đoạn code chọn hai script Reasoner riêng biệt theo điều kiện mediator. Vì vậy nên phân biệt 4 agent logic trong thiết kế với 3 giai đoạn có gọi LLM trong pipeline wrapper hiện tại.

**Điều kiện dừng/lọc sớm:** ở mức từng mẫu, Choose loại mẫu có `q = 0`, chỉ chuyển mẫu có ít nhất một câu trả lời `Yes` sang Mediator (`choose.py:80-97`). Không thấy cơ chế dừng toàn bộ pipeline chỉ vì Reasoner đã đủ bằng chứng; đây là lọc candidate ở Choose.  
## 2. Định dạng đầu vào (JSON)

Explorer đọc dataset ESC dạng **JSONL**: mỗi dòng là một JSON object (`scripts/agent1/explorer_ds.py:132-150`). Một record mẫu có các trường chính:

| Trường | Kiểu / ý nghĩa |
|---|---|
| `item_id` | ID của record |
| `words` | Mảng token của câu |
| `events` | Mảng gồm hai mảng chỉ số token; `events[0]` là source event, `events[1]` là target event |
| `events_id` | ID của hai event |
| `bi_causal_label` | Nhãn nhị phân; `1` là positive/causal trong phần đánh giá |
| `tri_causal_label` | Nhãn ba lớp |
| `doc_name` | Tên/đường dẫn tài liệu nguồn |
| `sent_in_doc_id` | Vị trí câu trong tài liệu |
| `topic` | Topic của tài liệu |
| `ESC_rel` | Nhãn quan hệ gốc của ESC |

Schema trên được lấy từ record đầu tiên của dataset ESC `intra_sent_causality.json` trong bản dữ liệu khảo sát. Code Explorer dùng `words` và `events` để lấy cụm từ source/target, tạo câu có đánh dấu event và xây prompt (`scripts/agent1/explorer_ds.py:163-210,231-266`).

Các file trung gian cũng là JSONL. Những key pipeline cần giữ xuyên suốt gồm `events_id`, `words`, `tri_causal_label`, `bi_causal_label`, `events`; các stage lần lượt bổ sung `causal_ans`/`causation_ans`/`causality_ans`, `mediator_ans`, `mediator_ans_formal`, và `reasoner_ans` (`explorer_ds.py:296-305`; `mediator_ds.py:303-310`; `get_mediator.py:83-102`; `reasoner_ds.py:290-298`).  

## 3. Dữ liệu được sử dụng

Dataset ESC được pipeline Explorer dùng trực tiếp trong bản khảo sát có tên:

`data/ESC/intra_sent_causality.json`

Đây là JSONL, mỗi dòng là một cặp event trong cùng câu. Bản dữ liệu được khảo sát có **17.998 record**. Các trường `words`, `events`, `events_id`, `bi_causal_label`, `tri_causal_label`, `doc_name`, `sent_in_doc_id`, `topic`, `ESC_rel` có trong record mẫu đầu file.

Bản upstream ban đầu còn có dữ liệu Causal-TimeBank, MAVEN-ERE (train/valid), và script tiền xử lý MAVEN-ERE trong thư mục `data/`. Tuy nhiên, đường chạy smoke test được khảo sát sử dụng ESC `intra_sent_causality.json`; không nên mặc định các dataset còn lại được pipeline này sử dụng.

Dẫn chứng: đường dẫn dataset và thao tác đọc JSONL ở `scripts/agent1/explorer_ds.py:132-150`; cấu trúc dữ liệu thuộc thư mục `data/` của upstream.  

## 4. Output LLM được parse và chuyển thành nhãn như thế nào?

### 4.1. Explorer và Choose

Prompt Explorer yêu cầu đầu ra cuối dạng JSON `{"Answer":"Yes"}` hoặc `{"Answer":"No"}` (prompt gốc: `upstream/agent1/prompt.py:2-38`). Explorer lưu ba phản hồi riêng vào ba key `causal_ans`, `causation_ans`, `causality_ans` (`scripts/agent1/explorer_ds.py:296-305`).

Choose dùng regex để tìm JSON Answer Yes/No, chấp nhận khoảng trắng và không phân biệt hoa thường; nếu có nhiều kết quả trong một phản hồi thì lấy kết quả cuối (`scripts/agent2/choose.py:13-36`). Sau đó tính `q` là số câu trả lời Yes trong ba key và giữ mẫu nếu `q >= 1` (`choose.py:45-49,73-97`).

Đây là bước chọn candidate, chưa phải nhãn dự đoán cuối cùng của toàn bài toán.

### 4.2. Mediator và Reasoner

Mediator prompt yêu cầu xác định các event/entity liên quan đến source, target và các entity chung; phần trả lời Subquestion 4 là phần được dùng tiếp (prompt gốc: `upstream/agent2/prompt.py:1-25`). Phản hồi đầy đủ được lưu trong `mediator_ans` (`scripts/agent2/mediator_ds.py:271-310`).

Get Mediator tìm marker `Answer to subquestion 4:` rồi lấy phần còn lại trên cùng dòng, lưu thành `mediator_ans_formal` (`scripts/agent3/get_mediator.py:12,34-69,83-102`). Nếu không tìm thấy marker hoặc phần sau marker rỗng, giá trị là `None`.

Reasoner đưa `mediator_ans_formal` vào prompt dưới vai trò mediator `Z` (`scripts/agent3/reasoner_ds.py:229-231,258-276`). Phản hồi LLM được lưu nguyên văn vào `reasoner_ans` (`reasoner_ds.py:286-298`). Prompt gốc yêu cầu câu trả lời cuối ở dạng JSON với trường `Answer` (`upstream/agent3/prompt.py:4-17,53-54`).

### 4.3. Chuyển phản hồi Reasoner thành nhãn dự đoán

Trong mã đánh giá gốc `upstream/core.py`, hàm `contains_yes_answer` có tên dễ gây nhầm: nó thực tế tìm chuỗi `{"Answer":"No"}` (`core.py:14-24`). Nếu tìm thấy chuỗi No thì dự đoán negative; nếu không tìm thấy thì code xem mẫu là positive (`core.py:31-40`).

Vì vậy, phản hồi thiếu JSON hoặc sai format cũng có thể bị xem là positive. Đây là hạn chế của cách kiểm tra chuỗi chính xác, không phải một bộ parser JSON đầy đủ.

**Phân biệt với smoke test của nhóm:** các lần chạy smoke test ghi nhận phản hồi thô `reasoner_ans` cùng `bi_causal_label`. Chúng chưa chuyển phản hồi thành nhãn dự đoán cuối cùng và chưa tính F1. Do đó, không nên hiểu rằng kết quả smoke test Gemini đã có chỉ số F1 cuối cùng.

## 5. Repo tính Precision, Recall, F1 như thế nào?

Mã đánh giá gốc `upstream/core.py` đếm ba đại lượng:

- `C_correct`: số mẫu được dự đoán positive và có gold `bi_causal_label == 1` (TP).
- `C_Answer`: tổng số mẫu được dự đoán positive (TP + FP).
- `C_bi_causal_label`: tổng số mẫu có gold label bằng 1 (TP + FN).

Sau đó tính Precision, Recall:

\[
P = \frac{C_{\text{correct}}}{C_{\text{Answer}}}
\]

\[
R = \frac{C_{\text{correct}}}{C_{\text{bi-causal-label}}}
\]

Và F1:

\[
F1 = \frac{2PR}{P+R}
\]

Nếu mẫu số bằng 0, code đặt giá trị tương ứng bằng 0 (`upstream/core.py:31-45`). Các giá trị được in ra ở `upstream/core.py:48-55`.

Đây là cách tính micro từ tổng số đếm trên tập dữ liệu được đưa vào `core.py`, không phải macro-average theo từng lớp.

**Lưu ý khi tích hợp:** `core.py` mặc định đọc `./agent3/reasoner.jsonl` (`upstream/core.py:6`), trong khi script wrapper Reasoner của nhóm ghi `output/reasoner_ds.jsonl` (`scripts/agent3/reasoner_ds.py:309-315` và phần khai báo `OUTPUT_FILE` ở đầu file). Muốn đánh giá kết quả wrapper thì cần chỉ định hoặc chuẩn hóa đúng file đầu vào trước; không nên mặc định rằng chạy `core.py` sẽ đánh giá output mới nhất.  

## 6. Tóm tắt cho người viết adapter

- **Input ban đầu:** một record ESC JSONL có các trường `words`, `events`, `events_id`, `bi_causal_label` và metadata liên quan.
- **Pipeline wrapper:** Explorer (3 lần gọi LLM) → Choose (offline, giữ mẫu nếu `q >= 1`) → Mediator (1 lần gọi LLM) → Get Mediator (offline) → Reasoner (1 lần gọi LLM).
- **Output trung gian/cuối:** JSONL, giữ gold label và bổ sung các trường phản hồi theo từng stage: `causal_ans`, `causation_ans`, `causality_ans`, `mediator_ans`, `mediator_ans_formal`, `reasoner_ans`.
- **Nhãn cuối theo code đánh giá gốc:** tìm thấy chuỗi `{"Answer":"No"}` thì dự đoán negative; không tìm thấy thì dự đoán positive.
- **Đánh giá:** `upstream/core.py` tính Precision, Recall và F1 từ TP, FP, FN. Cần bảo đảm file đầu vào của `core.py` trỏ đúng đến output Reasoner trước khi đánh giá.

**Giới hạn hiện tại:** smoke test của nhóm mới ghi nhận phản hồi Reasoner và gold label; chưa tự chuyển phản hồi thành nhãn dự đoán cuối cùng và chưa tính F1.

## 7. Xác định tập mà paper sử dụng - W2
- **Tập mà paper sử dụng:** `data/zhang et/full_eventstoryline.csv`
- **Lý do:** Trong Section 4.1 (Experimental Setup), paper Dr.ECI mô tả rằng tác giả sử dụng dữ liệu testing được công bố trong nghiên cứu trước của Zhang et al. (2023) trên EventStoryLine: “We follow the data disclosed in previous work (Zhang et al., 2023) for testing.”
- **Link paper:** https://aclanthology.org/2025.coling-main.628.pdf
## 8. Chạy thử trên 200 cặp

### a. Lấy mẫu phân tầng 200 cặp — W2

**Thông tin lấy mẫu**

| Nội dung | Giá trị |
|---|---:|
| Số cặp Intra | 100 |
| Số cặp Inter | 100 |
| Tổng số cặp | 200 |
| Seed sử dụng | `42` |
| Phương pháp lấy mẫu | Phân tầng theo Intra / Inter |

**Phân bố nhãn trong tập mẫu**

| Nhóm | Số mẫu có nhãn nhân quả | Số mẫu không có nhãn nhân quả | Tổng số mẫu |
|---|---:|---:|---:|
| Intra | 70 | 30 | 100 |
| Inter | 54 | 46 | 100 |
| **Tổng cộng** | **124** | **76** | **200** |

**Ghi chú:** Điền số lượng dựa trên 200 cặp thực tế đã lấy mẫu. Kiểm tra tổng Intra + Inter bằng tổng số mẫu; trong từng nhóm, số mẫu có nhãn nhân quả + không có nhãn nhân quả phải bằng tổng số mẫu của nhóm.

**File lưu danh sách 200 cặp:** `Kết quả đang không yêu cầu -> Bỏ qua`

**Lệnh / script lấy mẫu:** `Kết quả đang không yêu cầu -> Bỏ qua`

### b. Cấu hình chạy — W2

| Tham số | Giá trị |
|---|---|
| Phương pháp | Dr.ECI zero-shot |
| Model ID | `gemini-3.5-flash-lite` |
| Temperature | `0` |
| Thinking config | Không |
| Setting | `original` |
| Dataset | Lấy mẫu 200 cặp từ `full_eventstoryline.csv` |
| Cỡ mẫu | 200 cặp |
| Seed | `42` |
| Cache | `common/llm_cache.py` |
| Thư mục cache | `$ECI_DRIVE_DIR/api_cache/` |



### c. Thống kê kết quả

Điền các chỉ số sau khi chạy trên tập 200 cặp. Các chỉ số cần được tính riêng cho Intra, Inter và toàn bộ Intra + Inter.

| Nhóm đánh giá | P (Precision) | R (Recall) | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intra | 84,42 | 92.86 | 88.44 | 18 | 12  | 5  | 65 |
| Inter | 78.33 | 87.04 | 82.46 | 33  | 13 |  7  | 47 |
| **Intra + Inter** | **81.75** | **90.32** | **85.82** | **51** | **25** | **12** | **112** |

**Quy ước:**
- TP: dự đoán có quan hệ nhân quả và nhãn thực tế cũng có quan hệ nhân quả.
- TN: dự đoán không có quan hệ nhân quả và nhãn thực tế cũng không có quan hệ nhân quả.
- FP: dự đoán có quan hệ nhân quả nhưng nhãn thực tế không có quan hệ nhân quả.
- FN: dự đoán không có quan hệ nhân quả nhưng nhãn thực tế có quan hệ nhân quả.
- P = TP / (TP + FP).
- R = TP / (TP + FN).
- F1 = 2 × P × R / (P + R).

**Lưu ý khi tính:** Các cặp bị bước Choose loại (`q = 0`) phải được tính là dự đoán không có quan hệ nhân quả (dự đoán 0), nhưng vẫn phải được giữ trong tập đánh giá và mẫu số khi tính Recall. Không loại các cặp này khỏi thống kê.

**File kết quả dự đoán:** `Không yêu cầu -> Bỏ qua`

**Script / cách tính P, R, F1 và confusion matrix:** `Không yêu cầu -> Bỏ qua`

**Số cặp bị Choose loại (`q = 0`):** `50`

---

## Ghi chú bổ sung

- **Ngày chạy:** 17/11/2026
- **Người thực hiện:** TV3
- **Model ID thực tế xác nhận từ cấu hình chạy:** Gemini 3.5 Flash-Lite
- **Thời gian chạy:** Thống kê sẽ mất từ 30 - 45 phút khi chạy 50 cặp một lần
- **Vấn đề phát sinh / ghi chú:** Có thể lỗi 429 API dẫn đến phải chạy lại 1 giai đoạn
- **Thống kê về số lần gọi API cho 1 cặp:** 3 cho Explorer, 1 cho Mediator và 1 cho Resoner. Tổng lại là 5
- **Thống kê về 1 API:** Nếu dùng 1 API Free Tier của Google thì có thể chạy 100 cặp/1 ngày

<!-- EXPLORER_PROMPT_AUDIT_START -->
# Kiểm tra Prompt Explorer — lấy mẫu ngẫu nhiên (seed=42)

- **File đầu vào:** `data\llm_subset\fold1_seed42\adapted\explorer_pairs.jsonl`
- **Tổng số bản ghi đã đọc tuần tự:** 12,685
- **Số mẫu:** 3
- **Seed ngẫu nhiên:** `42`
- Phương pháp lấy mẫu: reservoir sampling (đọc tuần tự; không nạp toàn bộ file vào RAM).
- Các biến thể prompt được tạo bằng chính các hàm trong `prompt_explorer.py`.
- Tái hiện bước chuẩn bị input của Explorer ở chế độ offline; không import API runner.
- Không inference, không gọi API, không phát sinh chi phí token API.

## Mẫu ngẫu nhiên 1: `3_2ecbplus`

- **Pair ID:** `3_2ecbplus::e15::e25`
- **ID các event:** `['e15', 'e25']`
- **Trigger nguồn (từ chỉ số Explorer):** `"claimed`
- **Trigger đích (từ chỉ số Explorer):** `imprisoned`
- **Trigger event 1 từ Adapter:** `"claimed`
- **Trigger event 2 từ Adapter:** `imprisoned`

### Ngữ cảnh có đánh dấu được Explorer sử dụng

```text
http : / / abcnews . go . com / US / convicted - child - molester - arcade - joseph - comeaux - jr - loose / story ? id=9208916 Convicted Child Molestor Arcade Joseph Comeaux Jr . On The Lam in Texas Nov . 30 , 2009 A convicted child molester who was supposedly confined to a wheelchair overpowered two prison guards today , handcuffed them , stole their weapons and walked off wearing one of their uniforms . Arcade Joseph Comeaux Jr . , 49 , is serving a life sentence for several charges – including indecency with a child – and was en route from the Estelle Unit in Huntsville , Texas , to the Stiles Unit in Beaumont , Texas , when he escaped just after 9 a . m . Lyons said that Comeaux used a wheelchair in prison – he <source event>"claimed<source event> it was necessary for his mobility" – and added , "Since he fled on foot , that's obviously in question . " Described as a 6 - feet tall and weighing approximately 200 pounds , Lyons warned that Comeaux knows the area where he escaped well and could have family nearby . He initially was <target event>imprisoned<target event> on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault . In 1999 , Comeaux stabbed his wife during a visit , using his wheelchair to pin her against a wall while he stabbed her . His wife survived , but another inmate who tried to break up the attack also suffered stab wounds , and Comeaux was convicted of additional assault charges and received two additional life sentences .
```

### Các biến thể prompt được tạo

#### `causal`

**TIN NHẮN SYSTEM**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**TIN NHẮN USER**

```text

"text": http : / / abcnews . go . com / US / convicted - child - molester - arcade - joseph - comeaux - jr - loose / story ? id=9208916 Convicted Child Molestor Arcade Joseph Comeaux Jr . On The Lam in Texas Nov . 30 , 2009 A convicted child molester who was supposedly confined to a wheelchair overpowered two prison guards today , handcuffed them , stole their weapons and walked off wearing one of their uniforms . Arcade Joseph Comeaux Jr . , 49 , is serving a life sentence for several charges – including indecency with a child – and was en route from the Estelle Unit in Huntsville , Texas , to the Stiles Unit in Beaumont , Texas , when he escaped just after 9 a . m . Lyons said that Comeaux used a wheelchair in prison – he <source event>"claimed<source event> it was necessary for his mobility" – and added , "Since he fled on foot , that's obviously in question . " Described as a 6 - feet tall and weighing approximately 200 pounds , Lyons warned that Comeaux knows the area where he escaped well and could have family nearby . He initially was <target event>imprisoned<target event> on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault . In 1999 , Comeaux stabbed his wife during a visit , using his wheelchair to pin her against a wall while he stabbed her . His wife survived , but another inmate who tried to break up the attack also suffered stab wounds , and Comeaux was convicted of additional assault charges and received two additional life sentences .
"source event": "claimed,
"target event": imprisoned,

Question: Is there a causal relationship between "claimed and imprisoned ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

#### `causation`

**TIN NHẮN SYSTEM**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**TIN NHẮN USER**

```text

"text": http : / / abcnews . go . com / US / convicted - child - molester - arcade - joseph - comeaux - jr - loose / story ? id=9208916 Convicted Child Molestor Arcade Joseph Comeaux Jr . On The Lam in Texas Nov . 30 , 2009 A convicted child molester who was supposedly confined to a wheelchair overpowered two prison guards today , handcuffed them , stole their weapons and walked off wearing one of their uniforms . Arcade Joseph Comeaux Jr . , 49 , is serving a life sentence for several charges – including indecency with a child – and was en route from the Estelle Unit in Huntsville , Texas , to the Stiles Unit in Beaumont , Texas , when he escaped just after 9 a . m . Lyons said that Comeaux used a wheelchair in prison – he <source event>"claimed<source event> it was necessary for his mobility" – and added , "Since he fled on foot , that's obviously in question . " Described as a 6 - feet tall and weighing approximately 200 pounds , Lyons warned that Comeaux knows the area where he escaped well and could have family nearby . He initially was <target event>imprisoned<target event> on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault . In 1999 , Comeaux stabbed his wife during a visit , using his wheelchair to pin her against a wall while he stabbed her . His wife survived , but another inmate who tried to break up the attack also suffered stab wounds , and Comeaux was convicted of additional assault charges and received two additional life sentences .
"source event": "claimed,
"target event": imprisoned,
Question: Is there causation between "claimed and imprisoned ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

#### `causality`

**TIN NHẮN SYSTEM**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**TIN NHẮN USER**

```text

"text": http : / / abcnews . go . com / US / convicted - child - molester - arcade - joseph - comeaux - jr - loose / story ? id=9208916 Convicted Child Molestor Arcade Joseph Comeaux Jr . On The Lam in Texas Nov . 30 , 2009 A convicted child molester who was supposedly confined to a wheelchair overpowered two prison guards today , handcuffed them , stole their weapons and walked off wearing one of their uniforms . Arcade Joseph Comeaux Jr . , 49 , is serving a life sentence for several charges – including indecency with a child – and was en route from the Estelle Unit in Huntsville , Texas , to the Stiles Unit in Beaumont , Texas , when he escaped just after 9 a . m . Lyons said that Comeaux used a wheelchair in prison – he <source event>"claimed<source event> it was necessary for his mobility" – and added , "Since he fled on foot , that's obviously in question . " Described as a 6 - feet tall and weighing approximately 200 pounds , Lyons warned that Comeaux knows the area where he escaped well and could have family nearby . He initially was <target event>imprisoned<target event> on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault . In 1999 , Comeaux stabbed his wife during a visit , using his wheelchair to pin her against a wall while he stabbed her . His wife survived , but another inmate who tried to break up the attack also suffered stab wounds , and Comeaux was convicted of additional assault charges and received two additional life sentences .
"source event": "claimed,
"target event": imprisoned,

Question: Is there causality between "claimed and imprisoned ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Checklist kiểm tra thủ công

- [ ] Ngữ cảnh khớp với chuỗi `words` trong bản ghi.
- [ ] Trigger nguồn và marker được đánh dấu chính xác.
- [ ] Trigger đích và marker được đánh dấu chính xác.
- [ ] Thứ tự pair được giữ nguyên (`events[0]` → `events[1]`).
- [ ] Trigger từ Adapter khớp với trigger tái dựng theo chỉ số Explorer.
- [ ] Nội dung và định dạng prompt khớp với `prompt_explorer.py`.

**Kết quả kiểm tra thủ công / vấn đề phát hiện:** _Điền sau khi kiểm tra._

## Mẫu ngẫu nhiên 2: `3_2ecbplus`

- **Pair ID:** `3_2ecbplus::e7::e23`
- **ID các event:** `['e7', 'e23']`
- **Trigger nguồn (từ chỉ số Explorer):** `wearing`
- **Trigger đích (từ chỉ số Explorer):** `warned`
- **Trigger event 1 từ Adapter:** `wearing`
- **Trigger event 2 từ Adapter:** `warned`

### Ngữ cảnh có đánh dấu được Explorer sử dụng

```text
http : / / abcnews . go . com / US / convicted - child - molester - arcade - joseph - comeaux - jr - loose / story ? id=9208916 Convicted Child Molestor Arcade Joseph Comeaux Jr . On The Lam in Texas Nov . 30 , 2009 A convicted child molester who was supposedly confined to a wheelchair overpowered two prison guards today , handcuffed them , stole their weapons and walked off <source event>wearing<source event> one of their uniforms . Arcade Joseph Comeaux Jr . , 49 , is serving a life sentence for several charges – including indecency with a child – and was en route from the Estelle Unit in Huntsville , Texas , to the Stiles Unit in Beaumont , Texas , when he escaped just after 9 a . m . Lyons said that Comeaux used a wheelchair in prison – he "claimed it was necessary for his mobility" – and added , "Since he fled on foot , that's obviously in question . " Described as a 6 - feet tall and weighing approximately 200 pounds , Lyons <target event>warned<target event> that Comeaux knows the area where he escaped well and could have family nearby . He initially was imprisoned on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault . In 1999 , Comeaux stabbed his wife during a visit , using his wheelchair to pin her against a wall while he stabbed her . His wife survived , but another inmate who tried to break up the attack also suffered stab wounds , and Comeaux was convicted of additional assault charges and received two additional life sentences .
```

### Các biến thể prompt được tạo

#### `causal`

**TIN NHẮN SYSTEM**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**TIN NHẮN USER**

```text

"text": http : / / abcnews . go . com / US / convicted - child - molester - arcade - joseph - comeaux - jr - loose / story ? id=9208916 Convicted Child Molestor Arcade Joseph Comeaux Jr . On The Lam in Texas Nov . 30 , 2009 A convicted child molester who was supposedly confined to a wheelchair overpowered two prison guards today , handcuffed them , stole their weapons and walked off <source event>wearing<source event> one of their uniforms . Arcade Joseph Comeaux Jr . , 49 , is serving a life sentence for several charges – including indecency with a child – and was en route from the Estelle Unit in Huntsville , Texas , to the Stiles Unit in Beaumont , Texas , when he escaped just after 9 a . m . Lyons said that Comeaux used a wheelchair in prison – he "claimed it was necessary for his mobility" – and added , "Since he fled on foot , that's obviously in question . " Described as a 6 - feet tall and weighing approximately 200 pounds , Lyons <target event>warned<target event> that Comeaux knows the area where he escaped well and could have family nearby . He initially was imprisoned on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault . In 1999 , Comeaux stabbed his wife during a visit , using his wheelchair to pin her against a wall while he stabbed her . His wife survived , but another inmate who tried to break up the attack also suffered stab wounds , and Comeaux was convicted of additional assault charges and received two additional life sentences .
"source event": wearing,
"target event": warned,

Question: Is there a causal relationship between wearing and warned ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

#### `causation`

**TIN NHẮN SYSTEM**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**TIN NHẮN USER**

```text

"text": http : / / abcnews . go . com / US / convicted - child - molester - arcade - joseph - comeaux - jr - loose / story ? id=9208916 Convicted Child Molestor Arcade Joseph Comeaux Jr . On The Lam in Texas Nov . 30 , 2009 A convicted child molester who was supposedly confined to a wheelchair overpowered two prison guards today , handcuffed them , stole their weapons and walked off <source event>wearing<source event> one of their uniforms . Arcade Joseph Comeaux Jr . , 49 , is serving a life sentence for several charges – including indecency with a child – and was en route from the Estelle Unit in Huntsville , Texas , to the Stiles Unit in Beaumont , Texas , when he escaped just after 9 a . m . Lyons said that Comeaux used a wheelchair in prison – he "claimed it was necessary for his mobility" – and added , "Since he fled on foot , that's obviously in question . " Described as a 6 - feet tall and weighing approximately 200 pounds , Lyons <target event>warned<target event> that Comeaux knows the area where he escaped well and could have family nearby . He initially was imprisoned on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault . In 1999 , Comeaux stabbed his wife during a visit , using his wheelchair to pin her against a wall while he stabbed her . His wife survived , but another inmate who tried to break up the attack also suffered stab wounds , and Comeaux was convicted of additional assault charges and received two additional life sentences .
"source event": wearing,
"target event": warned,
Question: Is there causation between wearing and warned ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

#### `causality`

**TIN NHẮN SYSTEM**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**TIN NHẮN USER**

```text

"text": http : / / abcnews . go . com / US / convicted - child - molester - arcade - joseph - comeaux - jr - loose / story ? id=9208916 Convicted Child Molestor Arcade Joseph Comeaux Jr . On The Lam in Texas Nov . 30 , 2009 A convicted child molester who was supposedly confined to a wheelchair overpowered two prison guards today , handcuffed them , stole their weapons and walked off <source event>wearing<source event> one of their uniforms . Arcade Joseph Comeaux Jr . , 49 , is serving a life sentence for several charges – including indecency with a child – and was en route from the Estelle Unit in Huntsville , Texas , to the Stiles Unit in Beaumont , Texas , when he escaped just after 9 a . m . Lyons said that Comeaux used a wheelchair in prison – he "claimed it was necessary for his mobility" – and added , "Since he fled on foot , that's obviously in question . " Described as a 6 - feet tall and weighing approximately 200 pounds , Lyons <target event>warned<target event> that Comeaux knows the area where he escaped well and could have family nearby . He initially was imprisoned on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault . In 1999 , Comeaux stabbed his wife during a visit , using his wheelchair to pin her against a wall while he stabbed her . His wife survived , but another inmate who tried to break up the attack also suffered stab wounds , and Comeaux was convicted of additional assault charges and received two additional life sentences .
"source event": wearing,
"target event": warned,

Question: Is there causality between wearing and warned ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Checklist kiểm tra thủ công

- [ ] Ngữ cảnh khớp với chuỗi `words` trong bản ghi.
- [ ] Trigger nguồn và marker được đánh dấu chính xác.
- [ ] Trigger đích và marker được đánh dấu chính xác.
- [ ] Thứ tự pair được giữ nguyên (`events[0]` → `events[1]`).
- [ ] Trigger từ Adapter khớp với trigger tái dựng theo chỉ số Explorer.
- [ ] Nội dung và định dạng prompt khớp với `prompt_explorer.py`.

**Kết quả kiểm tra thủ công / vấn đề phát hiện:** _Điền sau khi kiểm tra._

## Mẫu ngẫu nhiên 3: `4_10ecbplus`

- **Pair ID:** `4_10ecbplus::e6::e10`
- **ID các event:** `['e6', 'e10']`
- **Trigger nguồn (từ chỉ số Explorer):** `musicals`
- **Trigger đích (từ chỉ số Explorer):** `according`
- **Trigger event 1 từ Adapter:** `musicals`
- **Trigger event 2 từ Adapter:** `according`

### Ngữ cảnh có đánh dấu được Explorer sử dụng

```text
http : / / www . pennlive . com / entertainment / index . ssf / 2013 / 06 / esther _ williams _ olympic _ swimme . html Esther Williams , Olympic swimmer turned actress and pinup girl , dies at 91 Esther Williams , the swimming champion turned actress who starred in glittering and aquatic Technicolor <source event>musicals<source event> of the 1940s and 1950s , has died . She was 91 . Williams died early Thursday in her sleep , <target event>according<target event> to her longtime publicist Harlan Boll . Williams in a bathing suit became a favorite pinup of GI's in World War II , and her popularity continued afterward .
```

### Các biến thể prompt được tạo

#### `causal`

**TIN NHẮN SYSTEM**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**TIN NHẮN USER**

```text

"text": http : / / www . pennlive . com / entertainment / index . ssf / 2013 / 06 / esther _ williams _ olympic _ swimme . html Esther Williams , Olympic swimmer turned actress and pinup girl , dies at 91 Esther Williams , the swimming champion turned actress who starred in glittering and aquatic Technicolor <source event>musicals<source event> of the 1940s and 1950s , has died . She was 91 . Williams died early Thursday in her sleep , <target event>according<target event> to her longtime publicist Harlan Boll . Williams in a bathing suit became a favorite pinup of GI's in World War II , and her popularity continued afterward .
"source event": musicals,
"target event": according,

Question: Is there a causal relationship between musicals and according ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

#### `causation`

**TIN NHẮN SYSTEM**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**TIN NHẮN USER**

```text

"text": http : / / www . pennlive . com / entertainment / index . ssf / 2013 / 06 / esther _ williams _ olympic _ swimme . html Esther Williams , Olympic swimmer turned actress and pinup girl , dies at 91 Esther Williams , the swimming champion turned actress who starred in glittering and aquatic Technicolor <source event>musicals<source event> of the 1940s and 1950s , has died . She was 91 . Williams died early Thursday in her sleep , <target event>according<target event> to her longtime publicist Harlan Boll . Williams in a bathing suit became a favorite pinup of GI's in World War II , and her popularity continued afterward .
"source event": musicals,
"target event": according,
Question: Is there causation between musicals and according ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

#### `causality`

**TIN NHẮN SYSTEM**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**TIN NHẮN USER**

```text

"text": http : / / www . pennlive . com / entertainment / index . ssf / 2013 / 06 / esther _ williams _ olympic _ swimme . html Esther Williams , Olympic swimmer turned actress and pinup girl , dies at 91 Esther Williams , the swimming champion turned actress who starred in glittering and aquatic Technicolor <source event>musicals<source event> of the 1940s and 1950s , has died . She was 91 . Williams died early Thursday in her sleep , <target event>according<target event> to her longtime publicist Harlan Boll . Williams in a bathing suit became a favorite pinup of GI's in World War II , and her popularity continued afterward .
"source event": musicals,
"target event": according,

Question: Is there causality between musicals and according ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Checklist kiểm tra thủ công

- [ ] Ngữ cảnh khớp với chuỗi `words` trong bản ghi.
- [ ] Trigger nguồn và marker được đánh dấu chính xác.
- [ ] Trigger đích và marker được đánh dấu chính xác.
- [ ] Thứ tự pair được giữ nguyên (`events[0]` → `events[1]`).
- [ ] Trigger từ Adapter khớp với trigger tái dựng theo chỉ số Explorer.
- [ ] Nội dung và định dạng prompt khớp với `prompt_explorer.py`.

**Kết quả kiểm tra thủ công / vấn đề phát hiện:** _Điền sau khi kiểm tra._

## Phạm vi kiểm tra

Chỉ 3 pair được lấy mẫu ngẫu nhiên này được kiểm tra thủ công. Đây không phải kiểm tra thủ công toàn bộ dataset.

<!-- EXPLORER_PROMPT_AUDIT_END -->

<!-- W3-TV3-01_TRIGGER_AUDIT_SAMPLES_START -->

## Prompt Audit — two representative samples

Samples use trigger-token selection, not the full inclusive token span.

### Sample 1: `1_19ecbplus`
Pair ID: `1_19ecbplus::e1::e2`

```text
"text": http : / / www . usmagazine . com / celebrity - news / news / lindsay - lohan - checks - into - betty - ford - clinic - rehires - attorney - shawn - holley - 201335 Lindsay Lohan <source event>Checks<source event> <source event>Into<source event> Betty Ford Clinic , <target event>Rehires<target event> Attorney Shawn Holley MAY 3 , 2013 AT 1 : 10PM The 26 - year troubled starlet narrowly avoided jail time by checking into a second rehab center following her quick exit from Morningside Recovery in Newport Beach , Calif . on Thursday , May 2 . Santa Monica Chief Deputy City Attorney Terry White confirmed to the The Associated Press that Lohan has checked into an approved rehab facility . A source tells The Associated Press that the Liz & Dick star is now receiving treatment at the Betty Ford Center in Rancho Mirage , Calif . where she has spent time before . Lohan caused a stir on Thursday after she checked out of Morningside Recovery after only a few minutes , risking jail time with a probation violation . Now that Lohan is back at Betty Ford Center , she has also decided to rehire her former attorney Shawn Holley , who had been at her side during many of her courtroom appearances . During Lohan's stay at the famed Betty Ford Center in 2010 , Lohan was accused of attacking a female staffer , but she was not charged .
"source event": Checks Into,
"target event": Rehires,

Question: Is there a causal relationship between Checks Into and Rehires ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Sample 2: `3_1ecbplus`
Pair ID: `3_1ecbplus::e1::e2`

```text
"text": http : / / www . huffingtonpost . com / 2009 / 11 / 30 / arcade - joseph - comeaux - jr - _ n _ 374452 . html Arcade Joseph Comeaux Jr , Prison Inmate , <source event>Pulls<source event> Gun <source event>On<source event> And <target event>Handcuffs<target event> Guards , Runs Away 11 / 30 / 09 05 : 40 PM ET A convicted sex offender sentenced to life in prison pulled a gun on two guards during a prison transfer Monday and held them hostage temporarily before fleeing on foot in one of the guard's uniforms , authorities said . At the time of the escape , the inmate was in a wheelchair , which he claimed he needed to help move him around , officials said . Comeaux , 49 , took the officers' weapons and handcuffed them together in the back of the vehicle before fleeing on foot at around 9 a . m . , Lyons said . He was serving a life sentence after being convicted in June 1998 of aggravated sexual assault out of Brazos County , located northwest of Houston . Comeaux was given two extra life sentences after being convicted for stabbing his wife and another person in 1999 while she visited him in prison . She survived the attack . Comeaux also injured a man who was visiting another inmate at the time and tried to stop the attack . The escape triggered a lockdown at Lee College and three campuses in the Goose Creek school district , in and around Baytown .
"source event": Pulls On,
"target event": Handcuffs,

Question: Is there a causal relationship between Pulls On and Handcuffs ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

<!-- W3-TV3-01_TRIGGER_AUDIT_SAMPLES_END -->


