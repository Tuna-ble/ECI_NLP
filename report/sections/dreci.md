# Dr.ECI và các baseline LLM

## 1. Phương pháp

Dr.ECI nhận dạng quan hệ nhân quả giữa hai sự kiện trong tài liệu theo một pipeline nhiều agent. Bài toán của nhóm là **existence**: dự đoán có/không có quan hệ, không đánh giá chiều nguyên nhân/kết quả. Pipeline gồm:

- **Explorer và Choose:** Explorer hỏi về quan hệ giữa hai sự kiện qua ba cách diễn đạt. Choose đếm số câu trả lời `Yes` thành `q` và giữ cặp khi `q >= 1`. Cặp bị loại được gán `pred = 0` khi chấm trên toàn bộ tập ban đầu, nên có thể tạo FN trước khi tới Reasoner. Mã Choose hiện tại phân biệt phản hồi không phân tích được với phản hồi âm hợp lệ; không coi mọi lỗi định dạng là bằng chứng không có quan hệ. [Choose](../../models/dreci/scripts/agent2/choose.py).
- **Mediator:** tìm sự kiện hoặc thực thể liên quan tới cả hai sự kiện đích; Get Mediator trích xuất chúng thành đầu vào trung gian cho Reasoner. Prompt nhóm yêu cầu JSON cuối dạng `{"Mediator": [...]}`, với danh sách rỗng nếu không tìm thấy. [Prompt Mediator](../../models/dreci/scripts/agent2/prompt_mediator.py).
- **Reasoner:** xét tám quy tắc: từ ngữ nhân quả tường minh, tín hiệu nhân quả ngầm, thứ tự nhân quả theo tri thức thường thức, đồng tham chiếu của từng sự kiện, chain, collider và fork. Đây là các mẫu suy luận của Dr.ECI; thứ tự thời gian hoặc cùng liên quan một sự kiện chưa đủ để khẳng định nhân quả trong từng ví dụ. Prompt nhóm yêu cầu đánh giá từng rule bằng `Met`/`Not met`, rồi kết thúc bằng JSON `Answer`/`Rules`. [Prompt Reasoner](../../models/dreci/scripts/agent3/prompt_resoner.py).

Hai baseline dùng cùng tài liệu, cặp sự kiện và model API:

- **Vanilla:** một lời gọi hỏi trực tiếp liệu hai sự kiện có quan hệ nhân quả, với ngữ cảnh văn bản, `Source` và `Target`. [Prompt câu hỏi](../../models/baselines/llm_prompting/prompts/vanilla.txt).
- **CoT:** one-shot chain-of-thought, gồm lời gọi suy luận và lời gọi thứ hai yêu cầu chuẩn hóa câu trả lời cuối thành JSON `{"Answer": "Yes"}` hoặc `{"Answer": "No"}`. [Prompt câu hỏi](../../models/baselines/llm_prompting/prompts/cot.txt) và [run card](../../runs/cot_llm_subset.yaml).

Phần nhóm tự viết/sửa gồm adapter từ manifest, tích hợp provider/cache, Choose/parser và định dạng phản hồi. Đặc biệt, prompt Mediator đã sửa Subquestion 4; Reasoner đã sửa hướng dẫn trả lời theo rule. Chưa có ablation tách tác động của các thay đổi prompt, nên không xem chúng mặc định chỉ là thay đổi trình bày. Mã tác giả được giữ ở `upstream/`; lịch sử điều chỉnh nằm trong [CHANGES.md](../../models/dreci/CHANGES.md#4-quản-lý-prompt-và-điều-chỉnh-định-dạng-phản-hồi-của-dreci).

## 2. Thiết lập thực nghiệm

Ba hệ thống LLM chạy trên `llm_subset` của manifest v1.0, ESC v1.5: toàn bộ test fold 1, gồm 52 tài liệu, 12.685 cặp (1.996 intra, 10.689 inter) và 1.145 cặp dương. Run card ghi `seed = 42`, `setting: manifest`, `data: esc_v1.5`, provider DeepInfra và cùng model `deepseek-ai/DeepSeek-V4.1-Flash-1017`. Cấu hình tích hợp dùng `https://api.deepinfra.com/v1/openai`, `temperature = 0`; mã hiện tại đặt thêm `top_p = 0.7`. Các tham số gửi lên API không chứng minh provider áp dụng chúng giống nhau ở mọi chế độ sinh. [Giao thức dữ liệu](data_protocol.md), [bảng G2](../tables/main_llm_subset.md), [ngân sách mục 12.3](../../docs/api_budget.md#123-model-pinning-cho-các-lần-chạy-mới).

Theo xác nhận của TV3, benchmark Vanilla và CoT trên test fold 1 được chạy bằng [run_experiment_vanilla.py](../../models/baselines/llm_prompting/run_experiment_vanilla.py) và [run_experiment_cot.py](../../models/baselines/llm_prompting/run_experiment_cot.py). Đối chiếu hai runner và các hàm tạo prompt cho thấy cả hai đánh dấu mention bằng `<source event>` và `<target event>` trong ngữ cảnh, đồng thời đưa hai trigger vào các trường `Source` và `Target`. Việc xác nhận cấu hình thực chạy dựa trên thông tin TV3 cung cấp kết hợp với mã nguồn; commit thực chạy vẫn chưa được ghi nhận trong run card.

Vanilla ghép `Text`, `Source`, `Target` và câu hỏi trực tiếp về quan hệ nhân quả qua [vanilla.build_prompt()](../../models/baselines/llm_prompting/vanilla.py). CoT dùng lời gọi đầu gồm các ví dụ hướng dẫn, ngữ cảnh có marker và yêu cầu suy luận từng bước; lời gọi thứ hai đưa lại ngữ cảnh, câu hỏi và kết quả suy luận để yêu cầu câu trả lời JSON `{"Answer": "Yes"}` hoặc `{"Answer": "No"}` qua [các hàm tạo prompt CoT](../../models/baselines/llm_prompting/cot.py). Trong output của Vanilla, trường `context` lưu văn bản chưa chèn marker; trường `prompt` mới chứa nội dung có marker được gửi tới API. CoT lưu hai prompt tương ứng tại `prompt_call_1` và `prompt_call_2`.

Cache cục bộ dùng [common/llm_cache.py](../../common/llm_cache.py), khóa theo model, messages và tham số; cache hit tái dùng phản hồi thay vì gọi lại API. Cache này khác với **server-side prompt caching** của DeepInfra: dashboard ghi 30,96 triệu cached tokens và mức giảm chi phí phía nhà cung cấp, không phải số cache hit cục bộ. Cấu hình API đọc từ biến môi trường.

Ba prediction cuối đều bao phủ 12.685 cặp và đã qua validator theo run card; `score = null` vì chỉ xuất nhãn 0/1. Vanilla có 269 dòng ban đầu không parse được, sau xử lý lại cache/fallback thành 204 nhãn 0 và 65 nhãn 1. CoT có 4 dòng được xử lý lại từ cache, đều thành nhãn 0. Các số này mô tả hậu xử lý đã thực hiện, không phải phép đo tác động riêng của sửa parser. Nguồn: [Vanilla run card](../../runs/vanilla_llm_subset.yaml), [CoT run card](../../runs/cot_llm_subset.yaml).

Đây là suy luận API, không có giai đoạn huấn luyện; phần cứng, tham số và VRAM cục bộ được bảng tài nguyên ghi `n/a`. Thời gian benchmark và commit thực chạy chưa được ghi nhận (`unknown`/`null`), không được thay bằng 0 hoặc suy ra từ ước lượng giây/cặp. [Dr.ECI run card](../../runs/dreci_llm_subset.yaml) và [bảng tài nguyên G2](../tables/resources.md).

## 3. Reproduce trên ESC v0.9

Paper Dr.ECI báo cáo kết quả zero-shot bằng PaLM 2 theo giao thức Zhang et al. (2023). PaLM 2 đã ngừng cung cấp; mã upstream gọi `deepseek-chat`. Nhóm reproduce bằng Gemini `gemini-3.5-flash-lite` và bổ sung một lượt DeepSeek `deepseek-ai/DeepSeek-V4.1-Flash-1017`, trên cùng mẫu 200 cặp của giao thức Zhang, gồm 100 intra và 100 inter, seed 42. Bảng dưới chép từ [reproduce_dreci.md](reproduce_dreci.md), nơi có confusion matrix và bằng chứng đối chiếu ID/gold:

| Thiết lập | Intra F1 | Inter F1 | Intra + Inter F1 |
|---|---:|---:|---:|
| Paper, PaLM 2 | 84,10% | 75,60% | 78,30% |
| Gemini, 200 cặp | 88,44% | 82,46% | 85,82% |
| DeepSeek, 200 cặp | 78,13% | 80,00% | 78,97% |

Hai lượt Gemini và DeepSeek có cùng 200 ID, cùng 124 nhãn dương và 76 nhãn âm; cả hai dùng các prompt Mediator/Reasoner đã sửa như nhau theo đối chiếu trong tài liệu reproduce. Gemini chia thành bốn phần 50 cặp do quota, DeepSeek xử lý theo batch 10; đây là cách vận hành trên cùng mẫu. So sánh với PaLM 2 vẫn khác model, quy mô mẫu và prompt/output so với paper; không thể coi chênh lệch F1 là mức cải thiện riêng do thay model. Chưa có confidence interval cho mẫu này.

Base rate cần được tính theo đúng phạm vi: toàn bộ CSV Zhang có 5.684/9.978 cặp dương (56,97%, khoảng 57%); **mẫu reproduce có 124/200 = 62%**; toàn manifest ESC v1.5 có 6.284/66.649 = 9,43%. Riêng `llm_subset` có 1.145/12.685 = 9,03%. Những khác biệt này làm thay đổi precision ngay cả khi tỷ lệ báo nhầm trên cặp âm tương tự nhau; không dùng khoảng 57% thay cho tỷ lệ thực của mẫu 200 cặp.

**Ảnh hưởng của Choose:** Gemini giữ 150/200, lọc 50/200, trong đó có 8 cặp dương và 42 cặp âm; DeepSeek giữ 135/200, lọc 65/200, gồm 16 dương và 49 âm. Các cặp dương bị loại thành FN, đóng góp mức mất recall 8/124 = 6,45 và 16/124 = 12,90 điểm phần trăm trước các lỗi Reasoner khác. Gemini có 149 record Reasoner cho 150 cặp được giữ; tài liệu reproduce đã đối chiếu cặp gold 0 còn lại với bảng rule tổng hợp và xác định nó là TN, thay vì mặc định coi là FN. DeepSeek có đủ 135 record cho 135 cặp được giữ.

Chi tiết khác biệt evaluator với `upstream/core.py`, prompt và bằng chứng nằm ở [reproduce_dreci.md](reproduce_dreci.md). Đây là đối chiếu mẫu theo giao thức reproduce ESC v0.9; không đặt cạnh số benchmark v1.5 hoặc số reproduce DiffusECI/iLIF để xếp hạng trực tiếp.

## 4. Benchmark trên `llm_subset` và chi phí

Bảng dưới chép số từ **bảng G2 đã đủ sáu hệ thống**, [main_llm_subset.md](../tables/main_llm_subset.md), sinh bằng `analysis.make_main_tables`. Tất cả được chấm trên cùng 12.685 cặp, bằng micro P/R/F1 của lớp nhân quả; Intra/Inter là F1 theo `pair_type`. Phân rã TP/FP/FN được đối chiếu với [slices_llm_subset.md](../tables/slices_llm_subset.md), sinh bằng `analysis.slices`.

| Mô hình | Intra F1 | Inter F1 | All P | All R | All F1 |
|---|---:|---:|---:|---:|---:|
| DiffusECI-base | 38,61% | 13,71% | 41,42% | 16,86% | 23,96% |
| iLIF | 29,84% | 15,40% | 20,79% | 18,34% | 19,49% |
| RoBERTa-base | 32,91% | 14,00% | 39,53% | 14,85% | 21,59% |
| Dr.ECI | 38,68% | 26,98% | 21,01% | 53,62% | 30,19% |
| Vanilla LLM | 39,19% | 30,59% | 25,26% | 49,08% | 33,35% |
| CoT LLM | 39,25% | 26,14% | 19,58% | 60,35% | 29,57% |

Lệnh có thể dùng để đối chiếu prediction LLM, chỉ in kết quả khi không chỉ định `--out`:

```text
python -B -m analysis.slices --pred predictions/dreci --subset llm_subset
python -B -m analysis.slices --pred predictions/vanilla_llm --subset llm_subset
python -B -m analysis.slices --pred predictions/cot_llm --subset llm_subset
```

Vanilla có F1 tổng cao nhất trong ba LLM (33,35%); CoT có recall cao nhất (60,35%) nhưng precision thấp nhất (19,58%). Dr.ECI đạt 614 TP, 2.308 FP và 531 FN. Ở inter, Dr.ECI có 398 TP/1.787 FP, còn Vanilla có 350 TP/1.173 FP: phần recall tăng đi kèm nhiều FP hơn. Chưa có ablation để quy chênh lệch riêng cho Mediator, Choose hay từng rule.

Cả ba LLM có F1 tổng cao hơn ba mô hình huấn luyện **trên test fold 1 này**. Fold 1 cũng là fold có F1 thấp nhất của các mô hình huấn luyện; không khái quát thứ hạng này sang toàn bộ ESC v1.5 hoặc so với micro 5 fold như cùng phạm vi đánh giá. Xem [Thực nghiệm, mục 4.4](experiments.md#44-mô-hình-huấn-luyện-so-với-llm-trên-llm_subset).

Chi phí/calls/token dưới đây chép từ [resources.md](../tables/resources.md), ba run card và [api_budget.md, mục 13](../../docs/api_budget.md#13-thực-chi--benchmark-llm_subset-w3-tv3-06-cập-nhật-01122026):

| Hệ thống | Calls trong run card | Input tokens | Output tokens | Chi phí (USD) | Nguồn chi phí |
|---|---:|---:|---:|---:|---|
| Dr.ECI | 48.220 | 36.680.000 | 7.700.000 | 4,76 | Dashboard sau lượt Dr.ECI |
| Vanilla LLM | 12.631 | 5.166.031 | 1.327.416 | 0,50 | Phân bổ từ tổng còn lại |
| CoT LLM | 19.702 | 27.197.722 | 1.892.681 | 1,79 | Phân bổ từ tổng còn lại |

Dashboard DeepInfra ngày 30/11 ghi tổng thực chi **7,05 USD**, so với trần nhóm 45 USD. Dr.ECI được ghi trực tiếp ở mốc 28/11; phần còn lại 2,29 USD được chia cho Vanilla/CoT theo tỷ trọng cận trên giá token niêm yết 0,90/3,22 USD. Do provider không tách hóa đơn theo phương pháp, 0,50 và 1,79 USD là khoản **phân bổ**, không phải phép đo độc lập. Tổng cận trên trước cache là 9,98 USD. Theo cách phân bổ này, Dr.ECI tốn khoảng 9,5 lần Vanilla (4,76/0,50), trong khi F1 thấp hơn; chưa có lợi ích chi phí/F1 của pipeline nhiều agent trên subset đã chạy.

Phạm vi kế toán vẫn có giới hạn: dashboard toàn tài khoản ghi 86.320 requests, còn ba run card cộng lại 80.553 calls. Mục 13.3 ngân sách nêu retry/chạy thử/lượt Zhang trong phần chênh và còn ghi việc đối soát chi tiết. Không suy ra số calls đúng bằng số cặp: có cache reuse và retry, nhất là CoT hai lời gọi. Không cộng lại chi phí Zhang ước tính vào tổng dashboard vốn đã bao phủ hoạt động tài khoản.

Mức giảm F1 từ reproduce DeepSeek 78,97% xuống benchmark 30,19% cũng cần đọc cùng phân phối nhãn: reproduce có 17 FP trên 76 cặp âm, trong khi `llm_subset` có 2.308 FP trên 11.540 cặp âm. Tỷ lệ báo nhầm trên cặp âm gần nhau; với nhiều cặp âm hơn, cùng tỷ lệ báo nhầm tạo ra nhiều FP hơn so với số TP. Base rate quan sát giảm từ 62% xuống 9,03%, đi kèm precision giảm từ 84,40% xuống 21,01% và recall giảm từ 74,19% xuống 53,62%. Đây là bằng chứng mô tả sự khác nhau giữa hai tập, chưa phải thí nghiệm kiểm soát để khẳng định một nguyên nhân duy nhất.

## 5. Phân tích lỗi

[analysis.slices](../../analysis/slices.py) tính metric trên toàn bộ cặp của split, với gold từ manifest; cặp thiếu prediction được tính là dự đoán 0. Script cắt theo `pair_type`, khoảng cách câu (0, 1, 2, 3-5, từ 6 trở lên), tín hiệu từ vựng nhân quả (`cue`/`no_cue`) và nguồn nhãn (`xml`/`tab`). Lát cắt `source` chỉ có positive nên chỉ báo cáo recall; `cue` là heuristic trên câu chứa hai sự kiện, không phải nhãn tay về quan hệ tường minh. Các số dưới đây lấy từ [bảng slices G2](../tables/slices_llm_subset.md).

Dr.ECI đạt F1 38,68% trên intra và 26,98% trên inter. Theo khoảng cách câu, F1 là 38,68% ở sent_dist 0, 25,90% ở 1, 32,13% ở 2, 25,22% ở 3-5 và 25,64% từ 6 câu trở lên. Ở nhóm cách ít nhất 6 câu, recall là 70,09% nhưng precision chỉ 15,69%, cho thấy nhiều dự đoán dương sai ở các cặp xa. F1 giữa cặp có cue và không cue gần nhau (30,93% và 30,07%). Recall theo nguồn nhãn là 56,48% với `xml` và 51,63% với `tab`.

Mẫu TV3 ở [dreci.csv](../../analysis/annotations/dreci.csv), đã merge qua PR #47, gồm 30 cặp lỗi, chia đều 15 FP/15 FN và 15 intra/15 inter. Các mã theo [contracts.md, mục 7](../../docs/contracts.md#7-file-gán-nhãn-lỗi); một cặp có thể mang nhiều mã. Ba FP mang mã **TEMPORAL** minh họa việc nhầm trình tự kể chuyện hoặc đồng hiện với nhân quả. Những FN gán `COREF`, `IMPLICIT` và `INDIRECT` đòi hỏi nối các lần nhắc hoặc suy ra quan hệ trung gian. Mẫu được cân bằng để phân tích định tính, không dùng tỷ lệ các mã để ước lượng tần suất lỗi trên toàn subset. Bảng nối nhãn với mẫu hình dự đoán được sinh tại [cross_errors.md, mục 5](../tables/cross_errors.md#5-nối-với-gán-nhãn-lỗi).

Năm ví dụ dưới đây giữ đúng mã và nội dung giải thích của bản annotation đã merge. FP/FN được xác định theo gold hiện tại; `LABEL_NOISE` là nghi vấn của người gán nhãn, không phải gold đã được sửa:

| Cặp | Dự đoán | Mã lỗi | Giải thích |
|---|---|---|---|
| `1_12ecbplus` e6/e15 | FP | TEMPORAL | Việc vào cơ sở cai nghiện và chuyến bay về New York được kể nối tiếp nhau, nhưng văn bản không nói sự kiện đầu gây ra sự kiện sau. |
| `3_11ecbplus` e8/e14 | FP | LABEL_NOISE | Nhãn âm có thể bỏ sót việc cuộc trốn thoát dẫn đến hậu quả kỷ luật cho nhân viên; cần xem đây là ca nghi nhiễu nhãn thay vì khẳng định mô hình suy luận sai. |
| `3_11ecbplus` e8/e40 | FN | COREF | `escape` e8 và `escaped` e20/e41 nhắc cùng vụ trốn; `drove` e40 nhắc lại `driving` e22. XML nối e20-e22, còn `.tab` mở rộng quan hệ qua hai chuỗi đồng tham chiếu sang e8-e40. |
| `5_2ecbplus` e1/e27 | FN | DIST;LONG_DOC;COREF | `take over` e1 đồng tham chiếu với `return` e26; XML nối e26 với `surprise` e27. Nhãn `.tab` mở rộng qua chuỗi này, với hai sự kiện cách 28 câu trong tài liệu dài. |
| `1_10ecbplus` e13/e16 | FN | INDIRECT | Vụ án lái xe dẫn tới quản chế rồi mới tới vi phạm quản chế. Quan hệ giữa `case` và `violation` đi qua `probation`; không đủ căn cứ coi gold dương là nhiễu. |

**Giới hạn lưu trữ bằng chứng và quy lỗi theo stage:** raw stage output và API cache đầy đủ của benchmark được lưu ngoài repo do dung lượng lớn và giới hạn kích thước tệp, như ghi trong [run card Dr.ECI](../../runs/dreci_llm_subset.yaml). Các artifact đưa vào repo chưa có thống kê số cặp được Choose giữ/loại trên toàn bộ `llm_subset`; prediction chuẩn chỉ chứa kết quả cuối. Vì vậy, báo cáo chưa định lượng tỷ lệ lọc Choose trên 12.685 cặp hoặc phân biệt FN phát sinh tại Choose với FN tại Reasoner. Các tỷ lệ 50/200 và 65/200 ở Mục 3 chỉ được diễn giải trong phạm vi mẫu reproduce 200 cặp; số calls và số `pred = 0` cũng không đủ để suy ra thống kê Choose benchmark. Đây là giới hạn bằng chứng có thể đối chiếu từ repo; các metric benchmark vẫn được tính trên prediction chuẩn của toàn bộ `llm_subset`.

**Nguồn đối chiếu:** [reproduce](reproduce_dreci.md), [benchmark G2](../tables/main_llm_subset.md), [tài nguyên G2](../tables/resources.md), [slices G2](../tables/slices_llm_subset.md), [ngân sách](../../docs/api_budget.md), [annotation TV3](../../analysis/annotations/dreci.csv) và ba run card [Dr.ECI](../../runs/dreci_llm_subset.yaml), [Vanilla](../../runs/vanilla_llm_subset.yaml), [CoT](../../runs/cot_llm_subset.yaml). Các bảng/nhãn nguồn được giữ nguyên; phần này tổng hợp kết quả và ghi rõ các giới hạn bằng chứng còn lại.
