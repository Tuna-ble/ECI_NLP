# Dr.ECI — NOTES

> Phạm vi: khảo sát ZIP `ECI_NLPc.zip`, tập trung vào pipeline đang được nhóm gọi tại `models/dreci/scripts/` và đối chiếu thiết kế gốc trong `models/dreci/upstream/Dr.ECI-main_original_ver/`.
> Các số dòng dưới đây tính từ đầu file, theo đúng bản ZIP được khảo sát. Không sửa mã trong `upstream/`.

## 1. Các agent, thứ tự chạy và điều kiện dừng sớm

Theo README gốc, Dr.ECI có **4 agent logic** trong 2 giai đoạn: Discovery gồm Causal Explorer và Mediator Detector; Reasoning gồm Direct Reasoner và Indirect Reasoner (`upstream/Dr.ECI-main_original_ver/README.md:20-29`).

Trong bản chạy của nhóm, thứ tự các script là:

1. **Causal Explorer** — `scripts/agent1/explorer_ds.py`: với mỗi cặp sự kiện, gửi 3 prompt lần lượt hỏi về `causal relationship`, `causation`, `causality`. Ba phản hồi được ghi vào `causal_ans`, `causation_ans`, `causality_ans` (`scripts/agent1/explorer_ds.py:241-305`).
2. **Choose** — `scripts/agent2/choose.py`: đây là bước lọc offline, không gọi LLM. Đặt `q` bằng số câu trả lời `Yes` trong ba phản hồi; giữ mẫu khi `q >= 1` (`scripts/agent2/choose.py:45-49,73-97`).
3. **Mediator Detector** — `scripts/agent2/mediator_ds.py`: gọi LLM một lần cho mỗi mẫu đã qua Choose để tìm mediator (`scripts/agent2/mediator_ds.py:271-310`).
4. **Get Mediator** — `scripts/agent3/get_mediator.py`: bước xử lý offline, trích câu trả lời của Subquestion 4 từ `mediator_ans`, ghi vào `mediator_ans_formal` (`scripts/agent3/get_mediator.py:12,34-69,83-102`).
5. **Reasoner** — `scripts/agent3/reasoner_ds.py`: gọi LLM để suy luận quan hệ nhân quả, đưa `mediator_ans_formal` vào prompt và lưu phản hồi ở `reasoner_ans` (`scripts/agent3/reasoner_ds.py:229-231,258-298`).

Thứ tự orchestration này cũng được khai báo trong `run_experiment.py:14-19`; runner chạy từng bước tuần tự và dừng pipeline nếu một script trả exit code khác 0 (`run_experiment.py:138-180`).

**Lưu ý về “4 agent”:** Direct Reasoner và Indirect Reasoner là hai nhánh reasoning theo thiết kế. README nói nếu có mediator (`E_st != ∅`) thì dùng Indirect Reasoner, nếu không có mediator thì dùng Direct Reasoner (`upstream/Dr.ECI-main_original_ver/README.md:27-29`). Tuy nhiên, wrapper DeepSeek/Gemini hiện tại dùng chung một script `reasoner_ds.py` và một prompt; chưa thấy đoạn code chọn hai script Reasoner riêng biệt theo điều kiện mediator. Vì vậy nên phân biệt 4 agent logic trong thiết kế với 3 giai đoạn có gọi LLM trong pipeline wrapper hiện tại.

**Điều kiện dừng/lọc sớm:** ở mức từng mẫu, Choose loại mẫu có `q = 0`, chỉ chuyển mẫu có ít nhất một câu trả lời `Yes` sang Mediator (`choose.py:80-97`). Ở mức toàn pipeline, `run_experiment.py` dừng các stage tiếp theo khi một script lỗi (`run_experiment.py:174-180`). Không thấy cơ chế dừng toàn bộ pipeline chỉ vì Reasoner đã đủ bằng chứng; đây là lọc candidate ở Choose.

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

Ví dụ schema được lấy từ record đầu tiên của `upstream/Dr.ECI-main_original_ver/data/ESC/intra_sent_causality.json`. Code Explorer dùng `words` và `events` để lấy cụm từ source/target, tạo câu có đánh dấu event và xây prompt (`scripts/agent1/explorer_ds.py:163-210,231-266`).

Các file trung gian cũng là JSONL. Những key pipeline cần giữ xuyên suốt gồm `events_id`, `words`, `tri_causal_label`, `bi_causal_label`, `events`; các stage lần lượt bổ sung `causal_ans`/`causation_ans`/`causality_ans`, `mediator_ans`, `mediator_ans_formal`, và `reasoner_ans` (`explorer_ds.py:296-305`; `mediator_ds.py:303-310`; `get_mediator.py:83-102`; `reasoner_ds.py:290-298`).

## 3. Repo cung cấp dữ liệu mẫu nào?

Dataset ESC được pipeline Explorer dùng trực tiếp là:

`models/dreci/upstream/Dr.ECI-main_original_ver/data/ESC/intra_sent_causality.json`

Đây là JSONL, mỗi dòng là một cặp event trong cùng câu. Trong bản ZIP khảo sát có **17.998 record**. Các trường `words`, `events`, `events_id`, `bi_causal_label`, `tri_causal_label`, `doc_name`, `sent_in_doc_id`, `topic`, `ESC_rel` có trong record mẫu đầu file.

Repo còn có dữ liệu Causal-TimeBank, MAVEN-ERE (train/valid), và script tiền xử lý MAVEN-ERE trong thư mục `upstream/Dr.ECI-main_original_ver/data/`. Tuy nhiên, đường chạy smoke test hiện tại đọc ESC `intra_sent_causality.json`; không nên mặc định các dataset còn lại được pipeline này sử dụng.

Dẫn chứng: đường dẫn dataset và thao tác đọc JSONL ở `scripts/agent1/explorer_ds.py:132-150`; các file dữ liệu được đóng gói trong `upstream/Dr.ECI-main_original_ver/data/`.

## 4. Output LLM được parse và chuyển thành nhãn như thế nào?

### 4.1. Explorer và Choose

Prompt Explorer yêu cầu đầu ra cuối dạng JSON `{"Answer":"Yes"}` hoặc `{"Answer":"No"}` (prompt gốc: `upstream/Dr.ECI-main_original_ver/agent1/prompt.py:2-38`). Explorer lưu ba phản hồi riêng vào ba key `causal_ans`, `causation_ans`, `causality_ans` (`scripts/agent1/explorer_ds.py:296-305`).

Choose dùng regex để tìm JSON Answer Yes/No, chấp nhận khoảng trắng và không phân biệt hoa thường; nếu có nhiều kết quả trong một phản hồi thì lấy kết quả cuối (`scripts/agent2/choose.py:13-36`). Sau đó tính `q` là số câu trả lời Yes trong ba key và giữ mẫu nếu `q >= 1` (`choose.py:45-49,73-97`). Đây là nhãn chọn candidate, chưa phải dự đoán cuối cùng của toàn bài toán.

### 4.2. Mediator và Reasoner

Mediator prompt yêu cầu xác định các event/entity liên quan đến source, target và các entity chung; phần trả lời Subquestion 4 là phần được dùng tiếp (prompt gốc: `upstream/Dr.ECI-main_original_ver/agent2/prompt.py:1-25`). Phản hồi đầy đủ được lưu trong `mediator_ans` (`scripts/agent2/mediator_ds.py:271-310`).

Get Mediator tìm marker `Answer to subquestion 4:` rồi lấy phần còn lại trên cùng dòng, lưu thành `mediator_ans_formal` (`scripts/agent3/get_mediator.py:12,34-69,83-102`). Nếu không tìm thấy marker hoặc phần sau marker rỗng, giá trị là `None`.

Reasoner đưa `mediator_ans_formal` vào prompt dưới vai trò mediator `Z` (`scripts/agent3/reasoner_ds.py:229-231,258-276`). Phản hồi LLM được lưu nguyên văn vào `reasoner_ans` (`reasoner_ds.py:286-298`). Prompt gốc yêu cầu câu trả lời cuối ở dạng JSON với trường `Answer` (`upstream/Dr.ECI-main_original_ver/agent3/prompt.py:4-17,53-54`).

### 4.3. Chuyển phản hồi Reasoner thành nhãn dự đoán

Trong mã đánh giá gốc `upstream/Dr.ECI-main_original_ver/core.py`, hàm `contains_yes_answer` có tên dễ gây nhầm: nó thực tế tìm chuỗi `{"Answer":"No"}` (`core.py:14-24`). Nếu tìm thấy chuỗi No thì dự đoán negative; nếu không tìm thấy thì code xem mẫu là positive (`core.py:31-40`). Vì vậy, phản hồi thiếu JSON hoặc sai format cũng có thể bị xem là positive — đây là hạn chế của parser dựa trên regex/chuỗi chính xác.

**Phân biệt với runner smoke test của nhóm:** `run_experiment.py` hiện chỉ hiển thị `reasoner_ans` và `bi_causal_label`, đồng thời ghi rõ chưa tự suy diễn nhãn dự đoán hoặc tính F1 (`run_experiment.py:68-74,86-89`). Vì vậy không được hiểu rằng các lần chạy smoke test Gemini đã tạo ra F1 cuối cùng.

## 5. Repo tính Precision, Recall, F1 như thế nào?

Mã đánh giá gốc `upstream/Dr.ECI-main_original_ver/core.py` đếm:

- `C_correct`: số mẫu được dự đoán positive và có gold `bi_causal_label == 1` (TP).
- `C_Answer`: tổng số mẫu được dự đoán positive (TP + FP).
- `C_bi_causal_label`: tổng số mẫu có gold label bằng 1 (TP + FN).

Sau đó tính:

\[
P = \frac{C_{\text{correct}}}{C_{\text{Answer}}}, \qquad
R = \frac{C_{\text{correct}}}{C_{\text{bi-causal-label}}}
\]

\[
F1 = \frac{2PR}{P+R}
\]

Nếu mẫu số bằng 0, code đặt giá trị tương ứng bằng 0 (`core.py:31-45`). Các giá trị được in ra ở `core.py:48-55`. Đây là cách tính micro từ tổng số đếm trên tập dữ liệu được đưa vào `core.py`, không phải macro-average theo từng lớp.

**Lưu ý tích hợp:** `core.py` mặc định đọc `./agent3/reasoner.jsonl` (`core.py:6`), trong khi script wrapper Reasoner của nhóm ghi `output/reasoner_ds.jsonl` (`scripts/agent3/reasoner_ds.py:309-315` và phần khai báo `OUTPUT_FILE` ở đầu file). Muốn đánh giá kết quả wrapper thì cần chỉ định/chuẩn hóa đúng file đầu vào trước; không nên chạy `core.py` rồi mặc định rằng nó đang đánh giá output mới nhất.

---

## Tóm tắt cho người viết adapter

- Input ban đầu: một record ESC JSONL có `words`, `events`, `events_id`, `bi_causal_label` và các metadata.
- Pipeline wrapper: Explorer (3 lần gọi LLM) → Choose (offline, `q >= 1`) → Mediator (1 lần gọi LLM) → Get Mediator (offline) → Reasoner (1 lần gọi LLM).
- Output trung gian/cuối: JSONL, giữ gold label và bổ sung các trường phản hồi theo từng stage.
- Nhãn cuối theo code đánh giá gốc: tìm `{"Answer":"No"}` thì negative; không tìm thấy thì positive.
- F1 theo `core.py`: từ TP, FP, FN như công thức trên. Runner smoke test hiện tại chưa tính F1.
