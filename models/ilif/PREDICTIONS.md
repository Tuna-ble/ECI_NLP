# W3-TV2-01 — iLIF reproduction contract

The checked contract file is
`runs/evidence/ilif_repro_fold1/predictions/ilif/fold1.jsonl`.
It covers exactly the original recorded 47 test documents / 10,319 pairs, not
manifest fold 1's topic test split. Do not copy it to benchmark predictions.
Raw classes are merged independently: gold/pred are nonzero iff causal. W2
did not retain probabilities, so score is null. IDs come from the trusted
author pickles, WordPiece boundaries and exact XML anchors using the W2 mapper.

```bash
python -m models.ilif.adapters.to_predictions \
  --input runs/evidence/ilif_repro_fold1/test_best.jsonl \
  --manifest data/checks/manifest_v0.9 --author-pickles "$ILIF_DATA_DIR" \
  --split-documents runs/evidence/ilif_repro_fold1/split_documents.json --gold input \
  --out runs/evidence/ilif_repro_fold1/predictions/ilif/fold1.jsonl
python -m models.ilif.scripts.score_contract_reproduce \
  --predictions runs/evidence/ilif_repro_fold1/predictions/ilif/fold1.jsonl \
  --out /tmp/ilif_contract_eval.json
python -m unittest models.ilif.tests.test_manifest_adapters -v
```

The validator and shared eval run unchanged against a temporary manifest with
test docs from the original split and gold from the independent checked W2
author-pair export. Frozen files are unchanged. All candidates must be present;
deleting an entire document is an error, as are duplicate pairs and mixed folds.

Verified CPU output: 0 errors / 0 warnings; original-gold F1 intra/inter/all
64.00 / 39.76 / 46.79%, identical to `merge_labels.py`. There are 110 test gold
disagreements with frozen v0.9 labels. The same predictions with frozen gold
give 64.71 / 41.47 / 48.20%; that separate crosscheck is not a new reproduce
result. Full reports are in `predictions/contract_eval.json` under the evidence
directory above. TV4 independently reran score_contract_reproduce in the PR #30 review and confirmed an exact match with contract_eval.json and merge_labels.py. TV4's report/tables/eval_crosscheck.md remains a separate W3-TV4-01 deliverable.

The adapter was CPU validated with Python 3.10, torch 1.13.1+cpu and transformers
4.30.2. No training/model upstream source changed. No new GPU result is claimed.
Code and checks were AI-assisted.
