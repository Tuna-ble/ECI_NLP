"""Validate prediction files against docs/contracts.md (section 4) and the manifest.

    python -m eval.validate_predictions predictions/ilif/fold1.jsonl [more files ...] [--manifest data/manifest]

Errors (exit code 1): bad JSON, missing/unknown fields, wrong types, pred/gold not in {0, 1}, invalid model ID,
model/fold not matching the file path, pair not in the manifest, pair outside the fold's test docs, pair_type /
sent_dist / gold different from the manifest, duplicate pairs.
Warnings (exit code 0): pairs of the fold missing from the file (eval.py will count them as pred = 0).

Python 3.7+, standard library only.
"""
import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from common import pred_io

log = logging.getLogger("validate_predictions")

PairKey = Tuple[str, str, str]


class Manifest(object):
    """The parts of the manifest the validator needs: pairs (by key) and splits."""

    def __init__(self, manifest_dir):
        # type: (str) -> None
        self.dir = manifest_dir
        self.pairs = {}  # type: Dict[PairKey, Dict[str, Any]]
        self.docs_pairs = {}  # type: Dict[str, List[PairKey]]
        for _, p in pred_io.read_jsonl(os.path.join(manifest_dir, "pairs.jsonl")):
            key = (p["doc_id"], p["e1"], p["e2"])
            self.pairs[key] = p
            self.docs_pairs.setdefault(p["doc_id"], []).append(key)
        with open(os.path.join(manifest_dir, "splits.json"), encoding="utf-8") as f:
            self.splits = json.load(f)

    def test_docs(self, split):
        # type: (Any) -> List[str]
        if split == pred_io.LLM_SUBSET:
            return list(self.splits["llm_subset"]["docs"])
        return list(self.splits["folds"][split - 1]["test_docs"])

    def expected_fold_field(self, split):
        # type: (Any) -> int
        return int(self.splits["llm_subset"]["fold"]) if split == pred_io.LLM_SUBSET else int(split)


class Report(object):
    def __init__(self, path, max_errors):
        # type: (str, int) -> None
        self.path = path
        self.max_errors = max_errors
        self.n_errors = 0
        self.n_warnings = 0

    def error(self, where, msg):
        # type: (str, str) -> None
        self.n_errors += 1
        if self.n_errors <= self.max_errors:
            log.error("%s:%s: %s", self.path, where, msg)

    def warning(self, msg):
        # type: (str) -> None
        self.n_warnings += 1
        log.warning("%s: %s", self.path, msg)


def validate_file(path, manifest, max_errors=20, model=None, split=None):
    # type: (str, Manifest, int, Optional[str], Any) -> Report
    """Validate one prediction file; `model`/`split` override what is inferred from the path."""
    rep = Report(path, max_errors)
    path_model, path_split = pred_io.parse_prediction_path(path)
    model = model or path_model
    split = split if split is not None else path_split
    if model is None:
        rep.error("-", "parent folder must be a model ID %s (predictions/<model_id>/...)" % list(pred_io.MODEL_IDS))
    if split is None:
        rep.error("-", "file name must be fold1.jsonl .. fold%d.jsonl or llm_subset.jsonl" % pred_io.N_FOLDS)
    if model in pred_io.LLM_SUBSET_ONLY_MODELS and split not in (None, pred_io.LLM_SUBSET):
        rep.error("-", "model %s only has llm_subset.jsonl, not fold files" % model)
    if rep.n_errors:
        return rep

    split_name = split if split == pred_io.LLM_SUBSET else "fold %d" % split
    allowed_docs = set(manifest.test_docs(split))  # type: Set[str]
    if not allowed_docs:
        rep.warning("manifest %s has no docs for %s yet; skipping test-doc and coverage checks"
                    % (manifest.dir, split_name))
    fold_field = manifest.expected_fold_field(split)
    seen = set()  # type: Set[PairKey]
    try:
        rows = list(pred_io.read_jsonl(path))
    except ValueError as exc:
        rep.error("-", str(exc))
        return rep
    except IOError as exc:
        rep.error("-", "cannot read file: %s" % exc)
        return rep

    for lineno, row in rows:
        where = str(lineno)
        errs = pred_io.check_row(row)
        for e in errs:
            rep.error(where, e)
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k]
                                                for k in ("doc_id", "e1", "e2")):
            continue  # identifier missing or of the wrong type: already reported by check_row, no manifest lookup
        if row.get("model") in pred_io.MODEL_IDS and row["model"] != model:
            rep.error(where, "model %r does not match folder %r" % (row["model"], model))
        if pred_io.is_int(row.get("fold")) and row["fold"] != fold_field:
            rep.error(where, "fold %r, expected %d for %s" % (row["fold"], fold_field, os.path.basename(path)))
        key = (row["doc_id"], row["e1"], row["e2"])
        if key in seen:
            rep.error(where, "duplicate pair %s" % (key,))
            continue
        seen.add(key)
        gold = manifest.pairs.get(key)
        if gold is None:
            rep.error(where, "pair %s not in manifest (check e1/e2 order: e1 must come first)" % (key,))
            continue
        if allowed_docs and row["doc_id"] not in allowed_docs:
            rep.error(where, "doc %s is not a test doc of %s" % (row["doc_id"], split_name))
        for k, gk in (("pair_type", "pair_type"), ("sent_dist", "sent_dist"), ("gold", "label")):
            if k in row and row[k] != gold[gk]:
                rep.error(where, "%s %r differs from manifest (%r)" % (k, row[k], gold[gk]))

    if allowed_docs:
        expected = [k for d in sorted(allowed_docs) for k in manifest.docs_pairs.get(d, [])]
        missing = [k for k in expected if k not in seen]
        if missing:
            rep.warning("%d of %d pairs missing (eval.py counts them as pred = 0), e.g. %s"
                        % (len(missing), len(expected), missing[:3]))
    if rep.n_errors > max_errors:
        log.error("%s: ... %d more errors", path, rep.n_errors - max_errors)
    return rep


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    p = argparse.ArgumentParser(description="Validate prediction files against the contract and the manifest")
    p.add_argument("files", nargs="+", help="predictions/<model_id>/fold<k>.jsonl or llm_subset.jsonl")
    p.add_argument("--manifest", default=os.path.join("data", "manifest"), help="manifest folder")
    p.add_argument("--max-errors", type=int, default=20, help="errors printed per file")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        manifest = Manifest(args.manifest)
    except (IOError, ValueError, KeyError) as exc:
        log.error("cannot load manifest from %s: %s", args.manifest, exc)
        return 1

    n_bad = 0
    for path in args.files:
        rep = validate_file(path, manifest, args.max_errors)
        status = "OK" if rep.n_errors == 0 else "INVALID"
        log.info("%s: %s (%d errors, %d warnings)", path, status, rep.n_errors, rep.n_warnings)
        n_bad += rep.n_errors > 0
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
