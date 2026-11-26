# Shared Vanilla / CoT prompt input adapter

`adapter.py` uses the same rich pair JSONL exported by the Manifest adapter and the prompt templates in `prompts/`. It builds offline prompt records for both Vanilla and CoT, preserving pair IDs, event IDs, document IDs, source/target spans, context, label and pair type.


## Generate prompts (offline)

```bash
python -m models.baselines.llm_prompting.adapter
```

Default input is `data/llm_subset/fold1_seed42/adapted/explorer_pairs.jsonl`. Prompt files are generated locally under `.../adapted/baseline_prompts/`. No inference/API call is made.
