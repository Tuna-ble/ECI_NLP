# Dr.ECI â€” NOTES

> Pháº¡m vi: kháº£o sÃ¡t ZIP `ECI_NLPc.zip`, táº­p trung vÃ o pipeline Ä‘ang Ä‘Æ°á»£c nhÃ³m gá»i táº¡i `models/dreci/scripts/` vÃ  Ä‘á»‘i chiáº¿u thiáº¿t káº¿ gá»‘c trong `models/dreci/upstream/`.
> CÃ¡c sá»‘ dÃ²ng dÆ°á»›i Ä‘Ã¢y tÃ­nh tá»« Ä‘áº§u file, theo Ä‘Ãºng báº£n ZIP Ä‘Æ°á»£c kháº£o sÃ¡t. KhÃ´ng sá»­a mÃ£ trong `upstream/`.

## 1. CÃ¡c agent, thá»© tá»± cháº¡y vÃ  Ä‘iá»u kiá»‡n dá»«ng sá»›m

Theo README gá»‘c, Dr.ECI cÃ³ **4 agent logic** trong 2 giai Ä‘oáº¡n: Discovery gá»“m Causal Explorer vÃ  Mediator Detector; Reasoning gá»“m Direct Reasoner vÃ  Indirect Reasoner (`upstream/README.md:20-29`).

Trong báº£n cháº¡y cá»§a nhÃ³m, thá»© tá»± cÃ¡c script lÃ :

1. **Causal Explorer** â€” `scripts/agent1/explorer_ds.py`: vá»›i má»—i cáº·p sá»± kiá»‡n, gá»­i 3 prompt láº§n lÆ°á»£t há»i vá» `causal relationship`, `causation`, `causality`. Ba pháº£n há»“i Ä‘Æ°á»£c ghi vÃ o `causal_ans`, `causation_ans`, `causality_ans` (`scripts/agent1/explorer_ds.py:241-305`).
2. **Choose** â€” `scripts/agent2/choose.py`: Ä‘Ã¢y lÃ  bÆ°á»›c lá»c offline, khÃ´ng gá»i LLM. Äáº·t `q` báº±ng sá»‘ cÃ¢u tráº£ lá»i `Yes` trong ba pháº£n há»“i; giá»¯ máº«u khi `q >= 1` (`scripts/agent2/choose.py:45-49,73-97`).
3. **Mediator Detector** â€” `scripts/agent2/mediator_ds.py`: gá»i LLM má»™t láº§n cho má»—i máº«u Ä‘Ã£ qua Choose Ä‘á»ƒ tÃ¬m mediator (`scripts/agent2/mediator_ds.py:271-310`).
4. **Get Mediator** â€” `scripts/agent3/get_mediator.py`: bÆ°á»›c xá»­ lÃ½ offline, trÃ­ch cÃ¢u tráº£ lá»i cá»§a Subquestion 4 tá»« `mediator_ans`, ghi vÃ o `mediator_ans_formal` (`scripts/agent3/get_mediator.py:12,34-69,83-102`).
5. **Reasoner** â€” `scripts/agent3/reasoner_ds.py`: gá»i LLM Ä‘á»ƒ suy luáº­n quan há»‡ nhÃ¢n quáº£, Ä‘Æ°a `mediator_ans_formal` vÃ o prompt vÃ  lÆ°u pháº£n há»“i á»Ÿ `reasoner_ans` (`scripts/agent3/reasoner_ds.py:229-231,258-298`).

Thá»© tá»± orchestration nÃ y cÅ©ng Ä‘Æ°á»£c khai bÃ¡o trong `run_experiment.py:14-19`; runner cháº¡y tá»«ng bÆ°á»›c tuáº§n tá»± vÃ  dá»«ng pipeline náº¿u má»™t script tráº£ exit code khÃ¡c 0 (`run_experiment.py:138-180`).

**LÆ°u Ã½ vá» â€œ4 agentâ€:** Direct Reasoner vÃ  Indirect Reasoner lÃ  hai nhÃ¡nh reasoning theo thiáº¿t káº¿. README nÃ³i náº¿u cÃ³ mediator (`E_st != âˆ…`) thÃ¬ dÃ¹ng Indirect Reasoner, náº¿u khÃ´ng cÃ³ mediator thÃ¬ dÃ¹ng Direct Reasoner (`upstream/README.md:27-29`). Tuy nhiÃªn, wrapper DeepSeek/Gemini hiá»‡n táº¡i dÃ¹ng chung má»™t script `reasoner_ds.py` vÃ  má»™t prompt; chÆ°a tháº¥y Ä‘oáº¡n code chá»n hai script Reasoner riÃªng biá»‡t theo Ä‘iá»u kiá»‡n mediator. VÃ¬ váº­y nÃªn phÃ¢n biá»‡t 4 agent logic trong thiáº¿t káº¿ vá»›i 3 giai Ä‘oáº¡n cÃ³ gá»i LLM trong pipeline wrapper hiá»‡n táº¡i.

**Äiá»u kiá»‡n dá»«ng/lá»c sá»›m:** á»Ÿ má»©c tá»«ng máº«u, Choose loáº¡i máº«u cÃ³ `q = 0`, chá»‰ chuyá»ƒn máº«u cÃ³ Ã­t nháº¥t má»™t cÃ¢u tráº£ lá»i `Yes` sang Mediator (`choose.py:80-97`). á»ž má»©c toÃ n pipeline, `run_experiment.py` dá»«ng cÃ¡c stage tiáº¿p theo khi má»™t script lá»—i (`run_experiment.py:174-180`). KhÃ´ng tháº¥y cÆ¡ cháº¿ dá»«ng toÃ n bá»™ pipeline chá»‰ vÃ¬ Reasoner Ä‘Ã£ Ä‘á»§ báº±ng chá»©ng; Ä‘Ã¢y lÃ  lá»c candidate á»Ÿ Choose.

## 2. Äá»‹nh dáº¡ng Ä‘áº§u vÃ o (JSON)

Explorer Ä‘á»c dataset ESC dáº¡ng **JSONL**: má»—i dÃ²ng lÃ  má»™t JSON object (`scripts/agent1/explorer_ds.py:132-150`). Má»™t record máº«u cÃ³ cÃ¡c trÆ°á»ng chÃ­nh:

| TrÆ°á»ng | Kiá»ƒu / Ã½ nghÄ©a |
|---|---|
| `item_id` | ID cá»§a record |
| `words` | Máº£ng token cá»§a cÃ¢u |
| `events` | Máº£ng gá»“m hai máº£ng chá»‰ sá»‘ token; `events[0]` lÃ  source event, `events[1]` lÃ  target event |
| `events_id` | ID cá»§a hai event |
| `bi_causal_label` | NhÃ£n nhá»‹ phÃ¢n; `1` lÃ  positive/causal trong pháº§n Ä‘Ã¡nh giÃ¡ |
| `tri_causal_label` | NhÃ£n ba lá»›p |
| `doc_name` | TÃªn/Ä‘Æ°á»ng dáº«n tÃ i liá»‡u nguá»“n |
| `sent_in_doc_id` | Vá»‹ trÃ­ cÃ¢u trong tÃ i liá»‡u |
| `topic` | Topic cá»§a tÃ i liá»‡u |
| `ESC_rel` | NhÃ£n quan há»‡ gá»‘c cá»§a ESC |

VÃ­ dá»¥ schema Ä‘Æ°á»£c láº¥y tá»« record Ä‘áº§u tiÃªn cá»§a `upstream/data/ESC/intra_sent_causality.json`. Code Explorer dÃ¹ng `words` vÃ  `events` Ä‘á»ƒ láº¥y cá»¥m tá»« source/target, táº¡o cÃ¢u cÃ³ Ä‘Ã¡nh dáº¥u event vÃ  xÃ¢y prompt (`scripts/agent1/explorer_ds.py:163-210,231-266`).

CÃ¡c file trung gian cÅ©ng lÃ  JSONL. Nhá»¯ng key pipeline cáº§n giá»¯ xuyÃªn suá»‘t gá»“m `events_id`, `words`, `tri_causal_label`, `bi_causal_label`, `events`; cÃ¡c stage láº§n lÆ°á»£t bá»• sung `causal_ans`/`causation_ans`/`causality_ans`, `mediator_ans`, `mediator_ans_formal`, vÃ  `reasoner_ans` (`explorer_ds.py:296-305`; `mediator_ds.py:303-310`; `get_mediator.py:83-102`; `reasoner_ds.py:290-298`).

## 3. Repo cung cáº¥p dá»¯ liá»‡u máº«u nÃ o?

Dataset ESC Ä‘Æ°á»£c pipeline Explorer dÃ¹ng trá»±c tiáº¿p lÃ :

`models/dreci/upstream/data/ESC/intra_sent_causality.json`

ÄÃ¢y lÃ  JSONL, má»—i dÃ²ng lÃ  má»™t cáº·p event trong cÃ¹ng cÃ¢u. Trong báº£n ZIP kháº£o sÃ¡t cÃ³ **17.998 record**. CÃ¡c trÆ°á»ng `words`, `events`, `events_id`, `bi_causal_label`, `tri_causal_label`, `doc_name`, `sent_in_doc_id`, `topic`, `ESC_rel` cÃ³ trong record máº«u Ä‘áº§u file.

Repo cÃ²n cÃ³ dá»¯ liá»‡u Causal-TimeBank, MAVEN-ERE (train/valid), vÃ  script tiá»n xá»­ lÃ½ MAVEN-ERE trong thÆ° má»¥c `upstream/data/`. Tuy nhiÃªn, Ä‘Æ°á»ng cháº¡y smoke test hiá»‡n táº¡i Ä‘á»c ESC `intra_sent_causality.json`; khÃ´ng nÃªn máº·c Ä‘á»‹nh cÃ¡c dataset cÃ²n láº¡i Ä‘Æ°á»£c pipeline nÃ y sá»­ dá»¥ng.

Dáº«n chá»©ng: Ä‘Æ°á»ng dáº«n dataset vÃ  thao tÃ¡c Ä‘á»c JSONL á»Ÿ `scripts/agent1/explorer_ds.py:132-150`; cÃ¡c file dá»¯ liá»‡u Ä‘Æ°á»£c Ä‘Ã³ng gÃ³i trong `upstream/data/`.

## 4. Output LLM Ä‘Æ°á»£c parse vÃ  chuyá»ƒn thÃ nh nhÃ£n nhÆ° tháº¿ nÃ o?

### 4.1. Explorer vÃ  Choose

Prompt Explorer yÃªu cáº§u Ä‘áº§u ra cuá»‘i dáº¡ng JSON `{"Answer":"Yes"}` hoáº·c `{"Answer":"No"}` (prompt gá»‘c: `upstream/agent1/prompt.py:2-38`). Explorer lÆ°u ba pháº£n há»“i riÃªng vÃ o ba key `causal_ans`, `causation_ans`, `causality_ans` (`scripts/agent1/explorer_ds.py:296-305`).

Choose dÃ¹ng regex Ä‘á»ƒ tÃ¬m JSON Answer Yes/No, cháº¥p nháº­n khoáº£ng tráº¯ng vÃ  khÃ´ng phÃ¢n biá»‡t hoa thÆ°á»ng; náº¿u cÃ³ nhiá»u káº¿t quáº£ trong má»™t pháº£n há»“i thÃ¬ láº¥y káº¿t quáº£ cuá»‘i (`scripts/agent2/choose.py:13-36`). Sau Ä‘Ã³ tÃ­nh `q` lÃ  sá»‘ cÃ¢u tráº£ lá»i Yes trong ba key vÃ  giá»¯ máº«u náº¿u `q >= 1` (`choose.py:45-49,73-97`). ÄÃ¢y lÃ  nhÃ£n chá»n candidate, chÆ°a pháº£i dá»± Ä‘oÃ¡n cuá»‘i cÃ¹ng cá»§a toÃ n bÃ i toÃ¡n.

### 4.2. Mediator vÃ  Reasoner

Mediator prompt yÃªu cáº§u xÃ¡c Ä‘á»‹nh cÃ¡c event/entity liÃªn quan Ä‘áº¿n source, target vÃ  cÃ¡c entity chung; pháº§n tráº£ lá»i Subquestion 4 lÃ  pháº§n Ä‘Æ°á»£c dÃ¹ng tiáº¿p (prompt gá»‘c: `upstream/agent2/prompt.py:1-25`). Pháº£n há»“i Ä‘áº§y Ä‘á»§ Ä‘Æ°á»£c lÆ°u trong `mediator_ans` (`scripts/agent2/mediator_ds.py:271-310`).

Get Mediator tÃ¬m marker `Answer to subquestion 4:` rá»“i láº¥y pháº§n cÃ²n láº¡i trÃªn cÃ¹ng dÃ²ng, lÆ°u thÃ nh `mediator_ans_formal` (`scripts/agent3/get_mediator.py:12,34-69,83-102`). Náº¿u khÃ´ng tÃ¬m tháº¥y marker hoáº·c pháº§n sau marker rá»—ng, giÃ¡ trá»‹ lÃ  `None`.

Reasoner Ä‘Æ°a `mediator_ans_formal` vÃ o prompt dÆ°á»›i vai trÃ² mediator `Z` (`scripts/agent3/reasoner_ds.py:229-231,258-276`). Pháº£n há»“i LLM Ä‘Æ°á»£c lÆ°u nguyÃªn vÄƒn vÃ o `reasoner_ans` (`reasoner_ds.py:286-298`). Prompt gá»‘c yÃªu cáº§u cÃ¢u tráº£ lá»i cuá»‘i á»Ÿ dáº¡ng JSON vá»›i trÆ°á»ng `Answer` (`upstream/agent3/prompt.py:4-17,53-54`).

### 4.3. Chuyá»ƒn pháº£n há»“i Reasoner thÃ nh nhÃ£n dá»± Ä‘oÃ¡n

Trong mÃ£ Ä‘Ã¡nh giÃ¡ gá»‘c `upstream/core.py`, hÃ m `contains_yes_answer` cÃ³ tÃªn dá»… gÃ¢y nháº§m: nÃ³ thá»±c táº¿ tÃ¬m chuá»—i `{"Answer":"No"}` (`core.py:14-24`). Náº¿u tÃ¬m tháº¥y chuá»—i No thÃ¬ dá»± Ä‘oÃ¡n negative; náº¿u khÃ´ng tÃ¬m tháº¥y thÃ¬ code xem máº«u lÃ  positive (`core.py:31-40`). VÃ¬ váº­y, pháº£n há»“i thiáº¿u JSON hoáº·c sai format cÅ©ng cÃ³ thá»ƒ bá»‹ xem lÃ  positive â€” Ä‘Ã¢y lÃ  háº¡n cháº¿ cá»§a parser dá»±a trÃªn regex/chuá»—i chÃ­nh xÃ¡c.

**PhÃ¢n biá»‡t vá»›i runner smoke test cá»§a nhÃ³m:** `run_experiment.py` hiá»‡n chá»‰ hiá»ƒn thá»‹ `reasoner_ans` vÃ  `bi_causal_label`, Ä‘á»“ng thá»i ghi rÃµ chÆ°a tá»± suy diá»…n nhÃ£n dá»± Ä‘oÃ¡n hoáº·c tÃ­nh F1 (`run_experiment.py:68-74,86-89`). VÃ¬ váº­y khÃ´ng Ä‘Æ°á»£c hiá»ƒu ráº±ng cÃ¡c láº§n cháº¡y smoke test Gemini Ä‘Ã£ táº¡o ra F1 cuá»‘i cÃ¹ng.

## 5. Repo tÃ­nh Precision, Recall, F1 nhÆ° tháº¿ nÃ o?

MÃ£ Ä‘Ã¡nh giÃ¡ gá»‘c `upstream/core.py` Ä‘áº¿m:

- `C_correct`: sá»‘ máº«u Ä‘Æ°á»£c dá»± Ä‘oÃ¡n positive vÃ  cÃ³ gold `bi_causal_label == 1` (TP).
- `C_Answer`: tá»•ng sá»‘ máº«u Ä‘Æ°á»£c dá»± Ä‘oÃ¡n positive (TP + FP).
- `C_bi_causal_label`: tá»•ng sá»‘ máº«u cÃ³ gold label báº±ng 1 (TP + FN).

Sau Ä‘Ã³ tÃ­nh:

\[
P = \frac{C_{\text{correct}}}{C_{\text{Answer}}}, \qquad
R = \frac{C_{\text{correct}}}{C_{\text{bi-causal-label}}}
\]

\[
F1 = \frac{2PR}{P+R}
\]

Náº¿u máº«u sá»‘ báº±ng 0, code Ä‘áº·t giÃ¡ trá»‹ tÆ°Æ¡ng á»©ng báº±ng 0 (`core.py:31-45`). CÃ¡c giÃ¡ trá»‹ Ä‘Æ°á»£c in ra á»Ÿ `core.py:48-55`. ÄÃ¢y lÃ  cÃ¡ch tÃ­nh micro tá»« tá»•ng sá»‘ Ä‘áº¿m trÃªn táº­p dá»¯ liá»‡u Ä‘Æ°á»£c Ä‘Æ°a vÃ o `core.py`, khÃ´ng pháº£i macro-average theo tá»«ng lá»›p.

**LÆ°u Ã½ tÃ­ch há»£p:** `core.py` máº·c Ä‘á»‹nh Ä‘á»c `./agent3/reasoner.jsonl` (`core.py:6`), trong khi script wrapper Reasoner cá»§a nhÃ³m ghi `output/reasoner_ds.jsonl` (`scripts/agent3/reasoner_ds.py:309-315` vÃ  pháº§n khai bÃ¡o `OUTPUT_FILE` á»Ÿ Ä‘áº§u file). Muá»‘n Ä‘Ã¡nh giÃ¡ káº¿t quáº£ wrapper thÃ¬ cáº§n chá»‰ Ä‘á»‹nh/chuáº©n hÃ³a Ä‘Ãºng file Ä‘áº§u vÃ o trÆ°á»›c; khÃ´ng nÃªn cháº¡y `core.py` rá»“i máº·c Ä‘á»‹nh ráº±ng nÃ³ Ä‘ang Ä‘Ã¡nh giÃ¡ output má»›i nháº¥t.

---

## TÃ³m táº¯t cho ngÆ°á»i viáº¿t adapter

- Input ban Ä‘áº§u: má»™t record ESC JSONL cÃ³ `words`, `events`, `events_id`, `bi_causal_label` vÃ  cÃ¡c metadata.
- Pipeline wrapper: Explorer (3 láº§n gá»i LLM) â†’ Choose (offline, `q >= 1`) â†’ Mediator (1 láº§n gá»i LLM) â†’ Get Mediator (offline) â†’ Reasoner (1 láº§n gá»i LLM).
- Output trung gian/cuá»‘i: JSONL, giá»¯ gold label vÃ  bá»• sung cÃ¡c trÆ°á»ng pháº£n há»“i theo tá»«ng stage.
- NhÃ£n cuá»‘i theo code Ä‘Ã¡nh giÃ¡ gá»‘c: tÃ¬m `{"Answer":"No"}` thÃ¬ negative; khÃ´ng tÃ¬m tháº¥y thÃ¬ positive.
- F1 theo `core.py`: tá»« TP, FP, FN nhÆ° cÃ´ng thá»©c trÃªn. Runner smoke test hiá»‡n táº¡i chÆ°a tÃ­nh F1.
