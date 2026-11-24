"""Error slices: P/R/F1 of the causal class per slice of the pairs (W3-TV4-03).

    python -m analysis.slices --pred predictions/<model_id> [--manifest data/manifest]
                              [--folds 1,2,3,4,5 | --subset llm_subset] [--out report/tables/slices_<model_id>.json]

Slices (each one partitions all scored pairs, except `source`):
    pair_type   intra / inter
    sent_dist   0, 1, 2, 3-5, >=6
    signal      cue / no_cue: an explicit causal cue (CAUSAL_CUES) occurs in the sentence of e1 or of e2
    source      xml / tab: where the gold label of a causal pair comes from (manifest field `source`). Only gold
                pairs have a source, so this slice reports recall only (precision is not defined; shown as null).

Scoring follows eval/eval.py: gold labels come from the manifest, every manifest pair of the split's test docs is
scored, a pair missing from the prediction file counts as pred = 0, counts are summed over folds (micro-average).
The prediction file must pass eval/validate_predictions.py. Values are percentages rounded to 2 decimals.

Python 3.7+, standard library only.
"""
import argparse
import collections
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from common import manifest_io, pred_io
from eval import eval as ev
from eval import validate_predictions as vp

log = logging.getLogger("slices")

# Explicit causal cues, matched as lower-cased token sequences. Chosen by hand by the team (fixed list, not learned):
# - connectives: explicit connectives whose usual sense is Contingency.Cause in PDTB 2.0 (Prasad et al., 2008).
#   "since", "as", "so" are left out on purpose: in news text they are mostly temporal / comparative / intensifiers.
# - causative verbs and their inflections that the ESC news stories use for cause-effect (cause, lead to, result in,
#   trigger, spark, prompt).
# The list is a heuristic for slicing errors, not a gold annotation of explicit causality.
CAUSAL_CUES = (
    # connectives
    "because", "because of", "due to", "owing to", "thanks to", "as a result", "as a result of", "as a consequence",
    "in consequence", "consequently", "therefore", "thus", "hence", "thereby", "accordingly", "so that",
    # causative verbs
    "cause", "causes", "caused", "causing",
    "lead to", "leads to", "led to", "leading to",
    "result in", "results in", "resulted in", "resulting in", "result from", "results from", "resulted from",
    "trigger", "triggers", "triggered", "triggering",
    "spark", "sparks", "sparked", "sparking",
    "prompt", "prompts", "prompted", "prompting",
)

SENT_DIST_BUCKETS = ("0", "1", "2", "3-5", ">=6")
SLICES = collections.OrderedDict([
    ("pair_type", ("intra", "inter")),
    ("sent_dist", SENT_DIST_BUCKETS),
    ("signal", ("cue", "no_cue")),
    ("source", ("xml", "tab")),
])
RECALL_ONLY_SLICES = ("source",)


class SliceError(Exception):
    """A condition that makes slicing impossible (reported as exit code 1)."""


def sent_dist_bucket(d):
    # type: (int) -> str
    if d <= 2:
        return str(d)
    return "3-5" if d <= 5 else ">=6"


def _cue_tokens(cues):
    # type: (Sequence[str]) -> List[Tuple[str, ...]]
    return sorted({tuple(c.lower().split()) for c in cues}, key=lambda t: (-len(t), t))


_CUES = _cue_tokens(CAUSAL_CUES)


def find_cue(tokens, cues=None):
    # type: (Sequence[str], Optional[List[Tuple[str, ...]]]) -> Optional[str]
    """First cue (longest first at each position) occurring in `tokens` as a contiguous lower-cased sequence."""
    cues = _CUES if cues is None else cues
    low = [t.lower() for t in tokens]
    for i in range(len(low)):
        for cue in cues:
            if tuple(low[i:i + len(cue)]) == cue:
                return " ".join(cue)
    return None


def load_records(pred_dir, manifest_dir, splits):
    # type: (str, str, List[Any]) -> List[Dict[str, Any]]
    """One record per scored manifest pair of `splits`, with gold, pred and the slice values.

    Raises SliceError when a prediction file is missing or fails validation."""
    pred_dir = os.path.normpath(pred_dir)
    model_id = os.path.basename(pred_dir)
    if model_id not in pred_io.MODEL_IDS:
        raise SliceError("folder name %r is not a model ID %s" % (model_id, list(pred_io.MODEL_IDS)))
    root = os.path.dirname(pred_dir)
    manifest = vp.Manifest(manifest_dir)
    if list(splits) == [pred_io.LLM_SUBSET] and not manifest.splits.get("llm_subset", {}).get("docs"):
        raise SliceError("llm_subset.docs is empty in %s" % manifest_dir)
    docs = {d["doc_id"]: d for d in manifest_io.load_documents(manifest_dir)}

    records = []  # type: List[Dict[str, Any]]
    for split in splits:
        path = pred_io.prediction_path(model_id, split, root=root)
        if not os.path.isfile(path):
            raise SliceError("prediction file not found: %s" % path)
        rep = vp.validate_file(path, manifest, model=model_id, split=split)
        if rep.n_errors:
            raise SliceError("%s: %d validation errors" % (path, rep.n_errors))
        rows = {pred_io.pair_key(r): r for _, r in pred_io.read_jsonl(path)}
        n_missing = 0
        for doc_id in sorted(set(manifest.test_docs(split))):
            doc = docs.get(doc_id)
            if doc is None:
                raise SliceError("doc %s of split %s is not in documents.jsonl" % (doc_id, split))
            sent_of = {e["event_id"]: e["sent_id"] for e in doc["events"]}
            cue_of_sent = {}  # type: Dict[int, Optional[str]]
            for key in manifest.docs_pairs.get(doc_id, []):
                pair = manifest.pairs[key]
                row = rows.get(key)
                if row is None:
                    n_missing += 1
                cue = None
                for s in sorted({sent_of[pair["e1"]], sent_of[pair["e2"]]}):
                    if s not in cue_of_sent:
                        cue_of_sent[s] = find_cue(doc["sentences"][s])
                    cue = cue or cue_of_sent[s]
                records.append(collections.OrderedDict([
                    ("doc_id", doc_id), ("e1", pair["e1"]), ("e2", pair["e2"]),
                    ("pair_type", pair["pair_type"]), ("sent_dist", pair["sent_dist"]),
                    ("gold", pair["label"]), ("pred", row["pred"] if row is not None else 0),
                    ("score", row.get("score") if row is not None else None),
                    ("fold", manifest.expected_fold_field(split)), ("split", split),
                    ("source", pair.get("source")), ("cue", cue)]))
        if n_missing:
            log.warning("%s: %d pairs missing, counted as pred=0", path, n_missing)
    return records


def slice_value(record, slice_name):
    # type: (Dict[str, Any], str) -> Optional[str]
    if slice_name == "pair_type":
        return record["pair_type"]
    if slice_name == "sent_dist":
        return sent_dist_bucket(record["sent_dist"])
    if slice_name == "signal":
        return "cue" if record["cue"] else "no_cue"
    if slice_name == "source":
        return record["source"] if record["gold"] == 1 else None
    raise KeyError(slice_name)


def _metrics(tp, fp, fn, n_pairs, n_gold, recall_only=False):
    # type: (int, int, int, int, int, bool) -> Dict[str, Any]
    p, r, f1 = ev.prf(tp, fp, fn)
    return collections.OrderedDict([
        ("n_pairs", n_pairs), ("n_gold", n_gold), ("tp", tp), ("fp", None if recall_only else fp), ("fn", fn),
        ("p", None if recall_only else round(p * 100, 2)), ("r", round(r * 100, 2)),
        ("f1", None if recall_only else round(f1 * 100, 2))])


def compute_slices(records):
    # type: (List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]
    """{slice: {value: metrics}} plus {'all': {'all': metrics}}."""
    def count(rs):
        tp = sum(1 for r in rs if r["gold"] == 1 and r["pred"] == 1)
        fp = sum(1 for r in rs if r["gold"] == 0 and r["pred"] == 1)
        fn = sum(1 for r in rs if r["gold"] == 1 and r["pred"] == 0)
        return tp, fp, fn, len(rs), sum(r["gold"] for r in rs)

    out = collections.OrderedDict()  # type: Dict[str, Dict[str, Dict[str, Any]]]
    out["all"] = collections.OrderedDict([("all", _metrics(*count(records)))])
    for name, values in SLICES.items():
        groups = collections.OrderedDict((v, []) for v in values)  # type: Dict[str, List[Dict[str, Any]]]
        for r in records:
            v = slice_value(r, name)
            if v is not None:
                groups[v].append(r)
        out[name] = collections.OrderedDict(
            (v, _metrics(*count(rs), recall_only=name in RECALL_ONLY_SLICES)) for v, rs in groups.items())
    return out


def build_report(pred_dir, manifest_dir, splits):
    # type: (str, str, List[Any]) -> Dict[str, Any]
    records = load_records(pred_dir, manifest_dir, splits)
    is_subset = list(splits) == [pred_io.LLM_SUBSET]
    return collections.OrderedDict([
        ("model", os.path.basename(os.path.normpath(pred_dir))),
        ("split", pred_io.LLM_SUBSET if is_subset else "folds"),
        ("folds", sorted({r["fold"] for r in records})),
        ("cues", list(CAUSAL_CUES)),
        ("slices", compute_slices(records))])


def format_markdown(report):
    # type: (Dict[str, Any]) -> str
    def num(x):
        return "-" if x is None else ("%.2f" % x if isinstance(x, float) else str(x))

    lines = ["**%s**, split=%s, folds=%s (micro, %%)" % (report["model"], report["split"], report["folds"]), "",
             "| Slice | Value | Pairs | Gold | TP | FP | FN | P | R | F1 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, groups in report["slices"].items():
        for value, m in groups.items():
            lines.append("| %s | %s | %s |" % (name, value, " | ".join(
                num(m[k]) for k in ("n_pairs", "n_gold", "tp", "fp", "fn", "p", "r", "f1"))))
    lines.append("")
    lines.append("`source` only covers gold = 1 pairs, so it reports recall only.")
    return "\n".join(lines)


def parse_splits(args):
    # type: (argparse.Namespace) -> List[Any]
    if args.subset:
        return [pred_io.LLM_SUBSET]
    return list(args.folds or range(1, pred_io.N_FOLDS + 1))


def add_split_args(p):
    # type: (argparse.ArgumentParser) -> None
    p.add_argument("--pred", required=True, help="predictions/<model_id> folder")
    p.add_argument("--manifest", default=os.path.join("data", "manifest"), help="manifest folder")
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--folds", type=ev._parse_folds, default=None, help="comma-separated folds (default 1,2,3,4,5)")
    grp.add_argument("--subset", choices=[pred_io.LLM_SUBSET], default=None, help="use the LLM subset")


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    p = argparse.ArgumentParser(description="P/R/F1 of the causal class per slice of the pairs")
    add_split_args(p)
    p.add_argument("--out", default=None, help="write the report as JSON to this path")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        report = build_report(args.pred, args.manifest, parse_splits(args))
    except SliceError as exc:
        log.error("%s", exc)
        return 1
    except (IOError, ValueError, KeyError) as exc:
        log.error("cannot slice: %s", exc)
        return 1
    print(format_markdown(report))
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
