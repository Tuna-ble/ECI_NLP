# Sprint 3 — TV2 (24/11/2026)

Source starts at `origin/main d11699f`. Workspace W2 was left unchanged.

| Task | Current state | Evidence / next action |
| --- | --- | --- |
| W3-TV2-01 | [PR #30](https://github.com/Tuna-ble/ECI_NLP/pull/30); CPU verified, TV4 crosscheck pending | `adapters/to_predictions.py`, `scripts/score_contract_reproduce.py`, reproduction contract and report under `runs/evidence/ilif_repro_fold1/predictions/` |
| W3-TV2-02 | Adapter and v0.9 gate verified; Colab training not started | `adapters/from_manifest.py`, `scripts/check_manifest.py`, `colab_manifest.ipynb`; five run cards explicitly `not_started` |
| W3-TV2-03 | [PR #31](https://github.com/Tuna-ble/ECI_NLP/pull/31); script and tests implemented | `analysis/make_resource_table.py`; existing incomplete Dr.ECI cards are reported as errors, measurements are not invented |
| W3-TV2-04 | Updated evidence-backed hypothesis table | `report/sections/reproduce_ilif.md`, section 7 |
| W3-TV2-05 | Done | GitHub reviews #17/#18 approved with CPU validation; PRs merged |

## CPU checks and reproduction

Run from repo root in the iLIF environment. Local validation used Python 3.10,
torch 1.13.1+cpu and transformers 4.30.2; training remains pinned to the original
Python 3.7 / torch 1.13.1+cu117 / transformers 4.15.0 / PyG 2.1.0 environment.

```bash
python -m models.ilif.scripts.prepare_data --output-dir "$ILIF_DATA_DIR"
python -m models.ilif.adapters.to_predictions \
  --input runs/evidence/ilif_repro_fold1/test_best.jsonl \
  --manifest data/checks/manifest_v0.9 --author-pickles "$ILIF_DATA_DIR" \
  --split-documents runs/evidence/ilif_repro_fold1/split_documents.json --gold input \
  --out runs/evidence/ilif_repro_fold1/predictions/ilif/fold1.jsonl
python -m models.ilif.scripts.score_contract_reproduce \
  --predictions runs/evidence/ilif_repro_fold1/predictions/ilif/fold1.jsonl \
  --out /tmp/ilif_contract_eval.json
python -m models.ilif.adapters.from_manifest --manifest data/checks/manifest_v0.9 --output-dir /tmp/ilif_v09
python -m models.ilif.scripts.check_manifest --features-dir /tmp/ilif_v09 --out /tmp/ilif_v09_check.json
python -m models.ilif.adapters.from_manifest --manifest data/manifest --output-dir /tmp/ilif_v15
python -m unittest models.ilif.tests.test_manifest_adapters models.ilif.tests.test_manifest_features -v
python -m unittest discover -s eval/tests -t .
```

Output directories for feature generation must be empty. Generated pickles stay
outside Git. No upstream source, shared eval code or frozen manifest is edited.
The v0.9 check must show 70,579 pairs, no candidate difference, exactly 261 label
differences (67 repo-positive/manifest-negative, 194 reverse), or stop before
training v1.5. Event spans use inclusive ESC tokens -> exclusive WordPiece
boundaries with `[CLS]` offset. Any event past the 105-token sentence window is
an error. Context outside that window follows upstream truncation; no trigger
is silently truncated. Full-document `enc_tokens` is metadata, not BERT input.

## Colab execution and acceptance

Open `models/ilif/colab_manifest.ipynb` on Colab T4. It clones private Git with a
Secret or masked input, never a token in a remote URL or notebook output. Set a
non-secret account label. The default queue runs folds 1..5 sequentially. Its first-fold preflight is
followed automatically by restore and continuation to 30 epochs; later folds
start after the previous fold finishes. Re-running the notebook resumes the
queue and skips training for folds already confirmed at epoch 30. Keep source/data/config fixed across
resume; regenerate features deterministically and compare semantic content as
tensor pickle bytes can contain process-specific storage identifiers.

New checkpoints use exactly Drive root
`1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M`, under
`checkpoints/ilif/manifest/fold<k>/manifest_v10_seed209/`. Historical reproduction
folders are untouched. Snapshots retain last+best weights, optimizer, scheduler,
RNG, source/data hashes and the original split. Selection uses dev existence
F1 on topic 37/41, ties latest; test is inferred only once after training.
Manifest labels are NONE=0 / causal=1, with a two-class head; no direction is
invented. See CHANGES.md. Final cards record actual parameter counts and times.

Each final verified snapshot contains flat `fold<k>.jsonl`, `evaluation.json`,
and fold-1 `llm_subset.jsonl`. Put the fold file under `predictions/ilif/` before
running the common validator. All original test documents/pairs are required.
Do not use a paused preflight as a completed fold. Replace run-card templates
only with actual verified output, then re-generate the resource table.

There is no CUDA device or accessible Colab execution session in the current
local execution environment. GPU acceptance, five actual fold results, and TV4's independent
crosscheck remain pending. No experimental PR is opened before those results
are verified, per AGENTS.md. The notebook and source can be committed/pushed
to make the Colab run possible.

## Resource table contract

The resource script and its generated table are on the independent branch
`tv2/w3-resource-table` (worktree `ECI_NLP-w3-resources`), to allow separate
TV4 review. Run `python -m analysis.make_resource_table --check` and
`python -m analysis.make_resource_table --out report/tables/resources.md`
there, or after that branch is merged. It does not depend on GPU experiments.

The table uses only Python 3.7 standard library. Its bounded YAML reader accepts
the repository's mapping/flow/sequence/block-scalar syntax and JSON cards; it
rejects unsupported tags/anchors instead of evaluating them. No new shared
dependency was added. `TEMPLATE.yaml` is excluded. Missing required template
fields are errors; explicit null/TODO stays unknown and never becomes zero.
`--check` checks without writing. The table includes schema diagnostics and
exits nonzero for invalid cards; the existing Dr.ECI cards have missing fields.
Do not fill those with estimates or silently drop the cards. Cumulative
inference and single-pass latency remain distinguished by card notes.

## Handoff for the user

Source has been pushed to `tv2/w3-ilif-predictions` (verified reproduction
conversion), `tv2/w3-ilif-benchmark` (preprocessing and pending Colab experiment)
and `tv2/w3-resource-table` (independent code-only tool). Only the verified
reproduction-conversion task and resource tool have PRs. The benchmark branch
has no PR because GPU experiments have not run.

[Open the private-source benchmark notebook in Colab](https://colab.research.google.com/github/Tuna-ble/ECI_NLP/blob/tv2/w3-ilif-benchmark/models/ilif/colab_manifest.ipynb).
Use T4 and run all cells with `FOLDS=[1,2,3,4,5]` and
`CHECK_RESUME_FIRST=True`. The preflight/resume transition and fold changes are
automatic; no manual True/False toggle is required. If Colab stops the runtime,
open it again and Run all with the same configuration; it cannot restart a
revoked runtime by itself. User-side Colab execution is required because this
execution environment cannot allocate or control a GPU runtime.

## Recover an already restored snapshot after download throttling

Do not reset a runtime that has printed a successful `Restored epoch` line.
Update source and the notebook's queue cell, then put that exact directory in
`VERIFIED_LOCAL_RUNS`, keyed by fold. The supervisor checks its original run
card against the latest Drive receipt and resumes from the existing local
files. It downloads only the small receipt for this recheck, not the snapshot
archive. This is an explicit reuse of the earlier successful verified restore,
not an unverified local fallback. Do not edit the restored checkpoint files.
Leave the dictionary empty in a fresh runtime. Automatic preflight continuation
now uses the same local directory, so it never needs a second archive download.
