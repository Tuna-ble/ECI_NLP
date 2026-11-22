"""Shared evaluation script: P/R/F1 of the causal class, micro-averaged over folds (docs/contracts.md, sections 4, 9).

    python -m eval.eval --pred predictions/<model_id> --manifest data/manifest
                        [--folds 1,2,3,4,5 | --subset llm_subset] [--out report/tables/<model_id>.json]

Gold labels come from the manifest (not from the `gold` field of the prediction file). The pairs scored for a split are
all manifest pairs of the split's test docs; a pair missing from the file is counted as pred = 0.
Counts are reported for intra, inter and all pairs. The micro-average sums TP/FP/FN over folds before computing
P/R/F1 (it is NOT the mean of per-fold F1). Values are percentages rounded to 2 decimals.

Errors (exit code 1): --pred folder is not a model ID, prediction file missing, validate_predictions reports errors
(unknown or duplicate pairs, wrong gold/pair_type, pairs outside the test docs, ...), llm_subset has no docs yet.
Warnings (exit code 0): pairs missing from a prediction file (counted as pred = 0).

Python 3.7+, standard library only.
"""
import argparse
import collections
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from common import pred_io
from eval import validate_predictions as vp

log = logging.getLogger("eval")

GROUPS = ("intra", "inter", "all")
PairKey = Tuple[str, str, str]


class EvalError(Exception):
    """A condition that makes evaluation impossible (reported as exit code 1)."""


def prf(tp, fp, fn):
    # type: (int, int, int) -> Tuple[float, float, float]
    """Precision, recall, F1 as fractions; a zero denominator gives 0.0."""
    p = tp / float(tp + fp) if tp + fp else 0.0
    r = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def count_confusion(rows_by_key, gold_pairs):
    # type: (Dict[PairKey, Dict[str, Any]], Dict[PairKey, Dict[str, Any]]) -> Dict[str, Dict[str, int]]
    """TP/FP/FN of the causal class for intra, inter and all.

    gold_pairs: manifest pair rows to score (key -> row with `label`, `pair_type`).
    rows_by_key: prediction rows by key; a key absent from it counts as pred = 0.
    Also returns n_pairs, n_gold and n_missing per group."""
    counts = collections.OrderedDict(
        (g, collections.OrderedDict((k, 0) for k in ("tp", "fp", "fn", "n_pairs", "n_gold", "n_missing")))
        for g in GROUPS)
    for key, pair in gold_pairs.items():
        row = rows_by_key.get(key)
        pred = row["pred"] if row is not None else 0
        gold = pair["label"]
        for g in (pair["pair_type"], "all"):
            c = counts[g]
            c["n_pairs"] += 1
            c["n_gold"] += gold
            if row is None:
                c["n_missing"] += 1
            if pred == 1 and gold == 1:
                c["tp"] += 1
            elif pred == 1:
                c["fp"] += 1
            elif gold == 1:
                c["fn"] += 1
    return counts


def _metrics(c):
    # type: (Dict[str, int]) -> Dict[str, Any]
    p, r, f1 = prf(c["tp"], c["fp"], c["fn"])
    return collections.OrderedDict([
        ("tp", c["tp"]), ("fp", c["fp"]), ("fn", c["fn"]), ("n_pairs", c["n_pairs"]), ("n_gold", c["n_gold"]),
        ("p", round(p * 100, 2)), ("r", round(r * 100, 2)), ("f1", round(f1 * 100, 2))])


def _eval_split(path, split, manifest, model_id):
    # type: (str, Any, vp.Manifest, str) -> Dict[str, Dict[str, int]]
    """Validate and score one prediction file; returns raw counts per group."""
    if not os.path.isfile(path):
        raise EvalError("prediction file not found: %s" % path)
    rep = vp.validate_file(path, manifest, model=model_id, split=split)
    if rep.n_errors:
        raise EvalError("%s: %d validation errors" % (path, rep.n_errors))
    gold_pairs = collections.OrderedDict()  # type: Dict[PairKey, Dict[str, Any]]
    for doc in sorted(set(manifest.test_docs(split))):
        for key in manifest.docs_pairs.get(doc, []):
            gold_pairs[key] = manifest.pairs[key]
    rows_by_key = {pred_io.pair_key(row): row for _, row in pred_io.read_jsonl(path)}
    counts = count_confusion(rows_by_key, gold_pairs)
    n_missing = counts["all"]["n_missing"]
    if n_missing:
        log.warning("%s: %d pairs missing, counted as pred=0", path, n_missing)
    return counts


def evaluate(pred_dir, manifest_dir, splits):
    # type: (str, str, List[Any]) -> Dict[str, Any]
    """Score `pred_dir` (predictions/<model_id>) on `splits` (fold numbers, or ['llm_subset']); returns the report."""
    pred_dir = os.path.normpath(pred_dir)
    model_id = os.path.basename(pred_dir)
    if model_id not in pred_io.MODEL_IDS:
        raise EvalError("folder name %r is not a model ID %s" % (model_id, list(pred_io.MODEL_IDS)))
    root = os.path.dirname(pred_dir)
    manifest = vp.Manifest(manifest_dir)
    is_subset = list(splits) == [pred_io.LLM_SUBSET]
    if is_subset and not manifest.splits.get("llm_subset", {}).get("docs"):
        raise EvalError("llm_subset chưa được chọn (llm_subset.docs is empty in %s)" % manifest_dir)

    total = collections.OrderedDict(
        (g, collections.OrderedDict((k, 0) for k in ("tp", "fp", "fn", "n_pairs", "n_gold"))) for g in GROUPS)
    per_fold = collections.OrderedDict()
    n_missing_total = 0
    for split in splits:
        path = pred_io.prediction_path(model_id, split, root=root)
        counts = _eval_split(path, split, manifest, model_id)
        entry = collections.OrderedDict((g, _metrics(counts[g])) for g in GROUPS)
        entry["n_missing"] = counts["all"]["n_missing"]
        per_fold[str(split)] = entry
        n_missing_total += counts["all"]["n_missing"]
        for g in GROUPS:
            for k in total[g]:
                total[g][k] += counts[g][k]

    folds = [int(manifest.splits["llm_subset"]["fold"])] if is_subset else [int(s) for s in splits]
    return collections.OrderedDict([
        ("model", model_id),
        ("manifest_version", manifest.splits.get("version")),
        ("dataset", manifest.splits.get("dataset")),
        ("split", pred_io.LLM_SUBSET if is_subset else "folds"),
        ("folds", folds),
        ("micro", collections.OrderedDict((g, _metrics(total[g])) for g in GROUPS)),
        ("per_fold", per_fold),
        ("n_missing_total", n_missing_total)])


def format_table(report):
    # type: (Dict[str, Any]) -> str
    lines = ["model=%s split=%s folds=%s (micro, %%)" % (report["model"], report["split"], report["folds"]),
             "%-13s %7s %7s %7s" % ("", "P", "R", "F1")]
    for name, g in (("Intra", "intra"), ("Inter", "inter"), ("Intra+Inter", "all")):
        m = report["micro"][g]
        lines.append("%-13s %7.2f %7.2f %7.2f" % (name, m["p"], m["r"], m["f1"]))
    return "\n".join(lines)


def _parse_folds(text):
    # type: (str) -> List[int]
    try:
        folds = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("--folds must be comma-separated integers, got %r" % text)
    if not folds or len(set(folds)) != len(folds) or any(not 1 <= k <= pred_io.N_FOLDS for k in folds):
        raise argparse.ArgumentTypeError("--folds must be distinct integers in 1..%d, got %r" % (pred_io.N_FOLDS, text))
    return folds


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    p = argparse.ArgumentParser(description="Micro-averaged P/R/F1 of the causal class per pair type")
    p.add_argument("--pred", required=True, help="predictions/<model_id> folder")
    p.add_argument("--manifest", default=os.path.join("data", "manifest"), help="manifest folder")
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--folds", type=_parse_folds, default=None, help="comma-separated folds (default 1,2,3,4,5)")
    grp.add_argument("--subset", choices=[pred_io.LLM_SUBSET], default=None, help="evaluate the LLM subset")
    p.add_argument("--out", default=None, help="write the report as JSON to this path")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.subset:
        splits = [pred_io.LLM_SUBSET]  # type: List[Any]
    else:
        splits = list(args.folds or range(1, pred_io.N_FOLDS + 1))
    try:
        report = evaluate(args.pred, args.manifest, splits)
    except EvalError as exc:
        log.error("%s", exc)
        return 1
    except (IOError, ValueError, KeyError) as exc:
        log.error("cannot evaluate: %s", exc)
        return 1

    print(format_table(report))
    if args.out:
        parent = os.path.dirname(args.out)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
        log.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
