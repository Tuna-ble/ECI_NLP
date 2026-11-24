"""Sample false positives / false negatives for manual error annotation (W3-TV4-03).

    python -m analysis.sample_errors --pred predictions/<model_id> [--manifest data/manifest]
                                     [--folds 1,2,3,4,5 | --subset llm_subset] [--n-fp 15] [--n-fn 15]
                                     [--seed 42] [--out analysis/annotations/<model_id>.csv] [--force]

Pairs are scored exactly as in analysis/slices.py (gold from the manifest, missing pair = pred 0). Errors are split
into FP and FN, then each kind is sampled balanced between intra and inter: FP takes ceil(n/2) intra and the rest inter,
FN takes ceil(n/2) inter and the rest intra, so 15 + 15 gives 15 intra and 15 inter in total. When one pair type has
too few errors the other type fills the gap. Candidates are sorted before sampling, so the same seed and inputs give
the same rows on any OS.

Output: CSV with the columns of docs/contracts.md section 7, UTF-8 without BOM, LF line endings, FP rows first.
`error_types`, `explanation`, `annotator` are left empty for the annotator. An existing file is not overwritten
unless --force is given (it may already hold annotations).

Python 3.7+, standard library only.
"""
import argparse
import csv
import logging
import os
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

from analysis import slices
from common import manifest_io

log = logging.getLogger("sample_errors")

CSV_FIELDS = ("doc_id", "e1", "e2", "pair_type", "sent_dist", "gold", "pred", "error_types", "explanation",
              "annotator")
DEFAULT_SEED = 42


def _sort_key(r):
    # type: (Dict[str, Any]) -> Tuple[Any, ...]
    return (r["doc_id"], manifest_io.event_index(r["e1"]), manifest_io.event_index(r["e2"]))


def _take_balanced(rng, by_type, n, first):
    # type: (random.Random, Dict[str, List[Dict[str, Any]]], int, str) -> List[Dict[str, Any]]
    """Sample n rows: ceil(n/2) of pair type `first`, the rest of the other type; a short type is filled by the other."""
    other = "inter" if first == "intra" else "intra"
    want = {first: (n + 1) // 2, other: n // 2}
    for t, short_of in ((first, other), (other, first)):
        lack = want[t] - len(by_type[t])
        if lack > 0:
            want[t] -= lack
            want[short_of] += lack
    out = []  # type: List[Dict[str, Any]]
    for t in (first, other):
        k = min(want[t], len(by_type[t]))
        out += sorted(rng.sample(sorted(by_type[t], key=_sort_key), k), key=_sort_key)
    return out


def sample_errors(records, n_fp=15, n_fn=15, seed=DEFAULT_SEED):
    # type: (List[Dict[str, Any]], int, int, int) -> List[Dict[str, Any]]
    """FP rows then FN rows, sampled from the scored records of slices.load_records."""
    rng = random.Random(seed)
    fp = {"intra": [], "inter": []}  # type: Dict[str, List[Dict[str, Any]]]
    fn = {"intra": [], "inter": []}  # type: Dict[str, List[Dict[str, Any]]]
    for r in records:
        if r["pred"] == 1 and r["gold"] == 0:
            fp[r["pair_type"]].append(r)
        elif r["pred"] == 0 and r["gold"] == 1:
            fn[r["pair_type"]].append(r)
    for name, pool, n in (("FP", fp, n_fp), ("FN", fn, n_fn)):
        have = len(pool["intra"]) + len(pool["inter"])
        if have < n:
            log.warning("only %d %s available, %d requested", have, name, n)
    return _take_balanced(rng, fp, n_fp, "intra") + _take_balanced(rng, fn, n_fn, "inter")


def write_csv(path, rows):
    # type: (str, List[Dict[str, Any]]) -> int
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_FIELDS)
        for r in rows:
            w.writerow([r["doc_id"], r["e1"], r["e2"], r["pair_type"], r["sent_dist"], r["gold"], r["pred"],
                        "", "", ""])
    return len(rows)


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    p = argparse.ArgumentParser(description="Sample FP/FN pairs into an annotation CSV (contracts.md section 7)")
    slices.add_split_args(p)
    p.add_argument("--n-fp", type=int, default=15, help="false positives to sample (default 15)")
    p.add_argument("--n-fn", type=int, default=15, help="false negatives to sample (default 15)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sampling seed (default 42)")
    p.add_argument("--out", default=None, help="CSV path (default analysis/annotations/<model_id>.csv)")
    p.add_argument("--force", action="store_true", help="overwrite an existing CSV")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.n_fp < 0 or args.n_fn < 0:
        log.error("--n-fp and --n-fn must be >= 0")
        return 1

    model_id = os.path.basename(os.path.normpath(args.pred))
    out = args.out or os.path.join("analysis", "annotations", "%s.csv" % model_id)
    if os.path.exists(out) and not args.force:
        log.error("%s exists (it may hold annotations); use --force to overwrite", out)
        return 1
    try:
        records = slices.load_records(args.pred, args.manifest, slices.parse_splits(args))
    except slices.SliceError as exc:
        log.error("%s", exc)
        return 1
    except (IOError, ValueError, KeyError) as exc:
        log.error("cannot sample: %s", exc)
        return 1
    rows = sample_errors(records, args.n_fp, args.n_fn, args.seed)
    n = write_csv(out, rows)
    n_fp = sum(1 for r in rows if r["pred"] == 1)
    log.info("wrote %s: %d rows (%d FP, %d FN; intra %d, inter %d; seed %d)", out, n, n_fp, n - n_fp,
             sum(1 for r in rows if r["pair_type"] == "intra"), sum(1 for r in rows if r["pair_type"] == "inter"),
             args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
