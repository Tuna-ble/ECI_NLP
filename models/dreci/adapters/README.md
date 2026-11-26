# Manifest Adapter and subset export

The adapter exports selected Manifest documents and pair records without calling any LLM API.

## Re-export the full `llm_subset`

From repository root:

```bash
python -m models.dreci.adapters.export_subset
```

The default inputs are `data/manifest/` and `data/manifest/splits.json`. Document order is taken from `splits.json` → `llm_subset.docs`, and pair order is preserved within each document. Local generated exports are written to `data/llm_subset/fold1_seed42/adapted/` (ignored by Git).


## Custom split/output

```bash
python -m models.dreci.adapters.export_subset \
  --source data/manifest \
  --splits data/manifest/splits.json \
  --subset llm_subset \
  --output /path/to/local/adapted
```

The exporter validates selected document IDs, pair counts, uniqueness of `pair_id`, and that pair order follows the selected document list.
