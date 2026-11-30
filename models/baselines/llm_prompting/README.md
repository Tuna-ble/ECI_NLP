# Shared Vanilla / CoT prompt input adapter

`adapter.py` uses the same rich pair JSONL exported by the Manifest adapter and the prompt templates in `prompts/`. It builds offline prompt records for both Vanilla and CoT, preserving pair IDs, event IDs, document IDs, source/target spans, context, label and pair type.


## Generate prompts (offline)

```bash
python -m models.baselines.llm_prompting.adapter
```

Default input is `data/llm_subset/fold1_seed42/adapted/explorer_pairs.jsonl`. Prompt files are generated locally under `.../adapted/baseline_prompts/`. No inference/API call is made.


CoT prompt records and the CoT runner mark event mentions using `<source event>` and `<target event>` tags. Discontinuous spans are marked segment-by-segment. Vanilla prompt records retain their original prompt text. The Vanilla runner marks source and target event mentions in the context using
`vanilla.mark_event_context()` and builds prompts with `vanilla.build_prompt()`.
The offline adapter uses the same prompt-building functions as the runners.
