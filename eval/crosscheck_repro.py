"""Cross-check eval/eval.py against the scores of the original repos on reproduce predictions (W3-TV4-01).

    python -m eval.crosscheck_repro --pred <contract file> --manifest data/checks/manifest_v0.9
                                    [--expect-docs N] [--ilif-raw <test_best.jsonl>] [--out <json>]

Reproduce predictions cover the test documents of the repo's own split, not the test_docs of a manifest fold, so
eval.py cannot read them directly. This script copies the manifest to a temporary folder, sets test_docs of fold 1 to
the documents of the prediction file and runs validate_predictions + eval.py unchanged. It is written independently
of models/diffusECI/scripts/score_repro.py and models/ilif/scripts/score_contract_reproduce.py.

Reported, per pair type (intra / inter / all):
    eval_manifest_gold  eval.py, gold from the manifest
    file_gold           counts from the `gold` / `pred` fields of the file (the repo's own labels)
    repo_smoothed       DiffusECI metric: +1 added to TP, predicted positives and gold positives (trainer.py:126-128)
    gold_disagreements  pairs whose file gold differs from the manifest label
With --ilif-raw: existence counts (gold != 0, pred != 0) straight from the iLIF upstream output, per document and pair
type, compared with the contract file (no event-ID mapping needed).

Python 3.7+, standard library only.
"""
import argparse
import collections
import json
import logging
import os
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from common import pred_io
from eval import eval as ev

log = logging.getLogger("crosscheck_repro")

GROUPS = ("intra", "inter", "all")


def _counts():
    # type: () -> Dict[str, Dict[str, int]]
    return collections.OrderedDict((g, collections.OrderedDict((k, 0) for k in ("tp", "fp", "fn", "n")))
                                   for g in GROUPS)


def _add(c, pair_type, gold, pred):
    # type: (Dict[str, Dict[str, int]], str, int, int) -> None
    for g in (pair_type, "all"):
        c[g]["n"] += 1
        if gold and pred:
            c[g]["tp"] += 1
        elif pred:
            c[g]["fp"] += 1
        elif gold:
            c[g]["fn"] += 1


def _with_prf(c, smoothed=False):
    # type: (Dict[str, Dict[str, int]], bool) -> Dict[str, Dict[str, Any]]
    out = collections.OrderedDict()
    for g, x in c.items():
        if smoothed:
            tp, n_pred, n_gold = x["tp"] + 1, x["tp"] + x["fp"] + 1, x["tp"] + x["fn"] + 1
            p, r = tp / float(n_pred), tp / float(n_gold)
            f1 = 2 * p * r / (p + r)
        else:
            p, r, f1 = ev.prf(x["tp"], x["fp"], x["fn"])
        out[g] = collections.OrderedDict(list(x.items()) + [("p", p), ("r", r), ("f1", f1)])
    return out


def file_counts(rows):
    # type: (List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]
    c = _counts()
    for r in rows:
        _add(c, r["pair_type"], int(r["gold"] == 1), int(r["pred"] == 1))
    return c


def ilif_raw_check(raw_path, rows):
    # type: (str, List[Dict[str, Any]]) -> Dict[str, Any]
    """Existence counts of the iLIF upstream output vs the contract file, per (doc, pair_type)."""
    raw = _counts()
    per_raw = collections.Counter()  # type: Dict[Tuple[str, str, str], int]
    for _, r in pred_io.read_jsonl(raw_path):
        gold, pred = int(r["gold"] != 0), int(r["pred"] != 0)
        _add(raw, r["pair_type"], gold, pred)
        doc = r["doc_id"] if r["doc_id"].endswith("ecbplus") else r["doc_id"] + "ecbplus"
        per_raw[(doc, r["pair_type"], "%d%d" % (gold, pred))] += 1
    per_file = collections.Counter()  # type: Dict[Tuple[str, str, str], int]
    for r in rows:
        per_file[(r["doc_id"], r["pair_type"], "%d%d" % (r["gold"], r["pred"]))] += 1
    diff = sorted(k for k in set(per_raw) | set(per_file) if per_raw[k] != per_file[k])
    return collections.OrderedDict([
        ("raw_existence", _with_prf(raw)),
        ("cells_compared", len(set(per_raw) | set(per_file))),
        ("cells_different", len(diff)),
        ("first_differences", [list(k) + [per_raw[k], per_file[k]] for k in diff[:10]])])


def crosscheck(pred_path, manifest_dir, expect_docs=None, ilif_raw=None):
    # type: (str, str, Optional[int], Optional[str]) -> Dict[str, Any]
    rows = [r for _, r in pred_io.read_jsonl(pred_path)]
    models = sorted({r["model"] for r in rows})
    if len(models) != 1 or models[0] not in pred_io.MODEL_IDS:
        raise ValueError("expected one model ID in %s, got %s" % (pred_path, models))
    model = models[0]
    docs = sorted({r["doc_id"] for r in rows})
    if expect_docs is not None and len(docs) != expect_docs:
        raise ValueError("%s has %d documents, expected %d" % (pred_path, len(docs), expect_docs))

    labels = {}  # type: Dict[Tuple[str, str, str], int]
    for _, p in pred_io.read_jsonl(os.path.join(manifest_dir, "pairs.jsonl")):
        labels[(p["doc_id"], p["e1"], p["e2"])] = p["label"]
    disagree = collections.Counter()  # type: Dict[str, int]
    for r in rows:
        key = pred_io.pair_key(r)
        if key in labels and labels[key] != r["gold"]:
            disagree[r["pair_type"]] += 1
            disagree["all"] += 1

    tmp = tempfile.mkdtemp(prefix="crosscheck-")
    try:
        man = os.path.join(tmp, "manifest")
        os.makedirs(man)
        shutil.copyfile(os.path.join(manifest_dir, "pairs.jsonl"), os.path.join(man, "pairs.jsonl"))
        with open(os.path.join(manifest_dir, "splits.json"), encoding="utf-8") as f:
            splits = json.load(f)
        fold1 = [f for f in splits["folds"] if int(f["fold"]) == 1][0]
        fold1["test_docs"] = docs
        fold1["train_docs"] = [d for d in fold1["train_docs"] if d not in set(docs)]
        with open(os.path.join(man, "splits.json"), "w", encoding="utf-8") as f:
            json.dump(splits, f)
        # eval.py checks the `gold` field against the manifest, so the copy carries the manifest label
        fixed = [dict(r, gold=labels.get(pred_io.pair_key(r), r["gold"]), fold=1) for r in rows]
        pred_io.write_predictions(pred_io.prediction_path(model, 1, root=os.path.join(tmp, "predictions")), fixed)
        report = ev.evaluate(os.path.join(tmp, "predictions", model), man, [1])
    finally:
        shutil.rmtree(tmp)

    fc = file_counts(rows)
    out = collections.OrderedDict([
        ("pred", pred_path.replace(os.sep, "/")), ("manifest", manifest_dir.replace(os.sep, "/")), ("model", model),
        ("documents", len(docs)), ("rows", len(rows)),
        ("eval_manifest_gold", report["micro"]), ("eval_n_missing", report["n_missing_total"]),
        ("file_gold", _with_prf(fc)), ("repo_smoothed", _with_prf(fc, smoothed=True)),
        ("gold_disagreements", collections.OrderedDict((g, disagree[g]) for g in GROUPS))])
    if ilif_raw:
        out["ilif_raw"] = ilif_raw_check(ilif_raw, rows)
    return out


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    p = argparse.ArgumentParser(description="Cross-check eval.py with the original repo scores on reproduce files")
    p.add_argument("--pred", required=True, help="reproduce prediction file in the contract format (section 4)")
    p.add_argument("--manifest", default=os.path.join("data", "checks", "manifest_v0.9"), help="manifest folder")
    p.add_argument("--expect-docs", type=int, default=None, help="fail unless the file covers this many documents")
    p.add_argument("--ilif-raw", default=None, help="iLIF upstream test output (test_best.jsonl)")
    p.add_argument("--out", default=None, help="write the report as JSON")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        rep = crosscheck(args.pred, args.manifest, args.expect_docs, args.ilif_raw)
    except (ev.EvalError, IOError, ValueError, KeyError) as exc:
        log.error("%s", exc)
        return 1
    for name in ("eval_manifest_gold", "file_gold", "repo_smoothed"):
        m = rep[name]
        print("%-19s " % name + "  ".join("%s F1 %.4f (tp %d fp %d fn %d)" % (
            g, m[g]["f1"] / (100.0 if name == "eval_manifest_gold" else 1.0), m[g]["tp"], m[g]["fp"], m[g]["fn"])
            for g in GROUPS))
    print("gold_disagreements  %s" % dict(rep["gold_disagreements"]))
    if "ilif_raw" in rep:
        m = rep["ilif_raw"]["raw_existence"]
        print("ilif_raw            " + "  ".join("%s F1 %.4f (tp %d fp %d fn %d)" % (
            g, m[g]["f1"], m[g]["tp"], m[g]["fp"], m[g]["fn"]) for g in GROUPS))
        print("ilif_raw cells different: %d / %d" % (rep["ilif_raw"]["cells_different"],
                                                     rep["ilif_raw"]["cells_compared"]))
    if args.out:
        parent = os.path.dirname(args.out)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
