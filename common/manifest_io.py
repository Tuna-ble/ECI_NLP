"""Read, write and validate the data manifest (docs/contracts.md, sections 1-3).

    documents.jsonl  {doc_id, topic, sentences, events: [{event_id, sent_id, token_start, token_end, trigger}]}
    pairs.jsonl      {doc_id, e1, e2, pair_type, sent_dist, label}
    splits.json      {version, dataset, dev_topics, folds: [{fold, train_docs, test_docs}], llm_subset: {fold, docs}}

Validate a manifest folder from the ECI_NLP root:
    python -m common.manifest_io data/manifest

Python 3.7+, standard library only.
"""
import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

DOCUMENTS_FILE = "documents.jsonl"
PAIRS_FILE = "pairs.jsonl"
SPLITS_FILE = "splits.json"

DOCUMENT_FIELDS = ("doc_id", "topic", "sentences", "events")
EVENT_FIELDS = ("event_id", "sent_id", "token_start", "token_end", "trigger")
PAIR_FIELDS = ("doc_id", "e1", "e2", "pair_type", "sent_dist", "label")
PAIR_OPTIONAL_FIELDS = ("source",)  # only on label-1 pairs: where the causal label comes from
LABEL_SOURCES = ("xml", "tab")
SPLITS_FIELDS = ("version", "dataset", "dev_topics", "folds", "llm_subset")
FOLD_FIELDS = ("fold", "train_docs", "test_docs")
N_FOLDS = 5
PAIR_TYPES = ("intra", "inter")

log = logging.getLogger("manifest_io")


# ----------------------------------------------------------------------------------------------- jsonl io
def read_jsonl(path):
    # type: (str) -> Iterator[Dict[str, Any]]
    """Yield one dict per non-empty line; raise ValueError with file:line on bad JSON."""
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError("%s:%d: invalid JSON: %s" % (path, lineno, exc))


def write_jsonl(path, rows):
    # type: (str, Iterable[Dict[str, Any]]) -> int
    """Write rows as UTF-8 JSON lines with LF endings (byte-stable across OSes). Returns the row count."""
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
            n += 1
    return n


def write_json(path, obj):
    # type: (str, Any) -> None
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")


def load_documents(manifest_dir):
    # type: (str) -> List[Dict[str, Any]]
    return list(read_jsonl(os.path.join(manifest_dir, DOCUMENTS_FILE)))


def load_pairs(manifest_dir):
    # type: (str) -> List[Dict[str, Any]]
    return list(read_jsonl(os.path.join(manifest_dir, PAIRS_FILE)))


def load_splits(manifest_dir):
    # type: (str) -> Dict[str, Any]
    with open(os.path.join(manifest_dir, SPLITS_FILE), encoding="utf-8") as f:
        return json.load(f)


def pair_key(row):
    # type: (Dict[str, Any]) -> Tuple[str, str, str]
    return (row["doc_id"], row["e1"], row["e2"])


def event_index(event_id):
    # type: (str) -> int
    """'e12' -> 12; raises ValueError on other forms."""
    if not isinstance(event_id, str) or not event_id.startswith("e") or not event_id[1:].isdigit():
        raise ValueError("bad event_id %r" % (event_id,))
    return int(event_id[1:])


# ----------------------------------------------------------------------------------------------- validation
def _is_int(x):
    # type: (Any) -> bool
    return isinstance(x, int) and not isinstance(x, bool)


def _check_fields(obj, fields, where, errors, optional=()):
    # type: (Any, Tuple[str, ...], str, List[str], Tuple[str, ...]) -> bool
    if not isinstance(obj, dict):
        errors.append("%s: expected an object, got %s" % (where, type(obj).__name__))
        return False
    missing = [k for k in fields if k not in obj]
    extra = sorted(k for k in obj if k not in fields and k not in optional)
    if missing:
        errors.append("%s: missing fields %s" % (where, missing))
    if extra:
        errors.append("%s: unknown fields %s" % (where, extra))
    return not missing


def validate_documents(docs):
    # type: (List[Dict[str, Any]]) -> List[str]
    errors = []  # type: List[str]
    seen = set()
    for i, d in enumerate(docs):
        where = "documents[%d]" % i
        if not _check_fields(d, DOCUMENT_FIELDS, where, errors):
            continue
        doc_id = d["doc_id"]
        where = "documents[%s]" % doc_id
        if not isinstance(doc_id, str) or not doc_id:
            errors.append("%s: doc_id must be a non-empty string" % where)
        elif doc_id in seen:
            errors.append("%s: duplicate doc_id" % where)
        seen.add(doc_id)
        if not isinstance(d["topic"], str):
            errors.append("%s: topic must be a string" % where)
        sents = d["sentences"]
        if not isinstance(sents, list) or not all(
                isinstance(s, list) and s and all(isinstance(t, str) for t in s) for s in sents):
            errors.append("%s: sentences must be a list of non-empty lists of strings" % where)
            continue
        if not isinstance(d["events"], list):
            errors.append("%s: events must be a list" % where)
            continue
        prev = None  # type: Optional[Tuple[int, int]]
        for k, e in enumerate(d["events"]):
            ew = "%s.events[%d]" % (where, k)
            if not _check_fields(e, EVENT_FIELDS, ew, errors):
                continue
            if e["event_id"] != "e%d" % (k + 1):
                errors.append("%s: event_id %r, expected 'e%d' (numbered in text order from e1)"
                              % (ew, e["event_id"], k + 1))
            nums = (e["sent_id"], e["token_start"], e["token_end"])
            if not all(_is_int(x) for x in nums):
                errors.append("%s: sent_id/token_start/token_end must be integers" % ew)
                continue
            s, a, b = nums
            if not (0 <= s < len(sents)) or not (0 <= a <= b < len(sents[s])):
                errors.append("%s: span (%d, %d, %d) out of range" % (ew, s, a, b))
            if not isinstance(e["trigger"], str) or not e["trigger"]:
                errors.append("%s: trigger must be a non-empty string" % ew)
            if prev is not None and (s, a) < prev:
                errors.append("%s: events not sorted by (sent_id, token_start)" % ew)
            prev = (s, a)
    return errors


def validate_pairs(pairs, docs):
    # type: (List[Dict[str, Any]], List[Dict[str, Any]]) -> List[str]
    errors = []  # type: List[str]
    events = {}  # type: Dict[str, Dict[str, int]]
    for d in docs:
        if isinstance(d, dict) and isinstance(d.get("events"), list):
            events[d.get("doc_id")] = {e.get("event_id"): e.get("sent_id") for e in d["events"] if isinstance(e, dict)}
    seen = set()
    for i, p in enumerate(pairs):
        where = "pairs[%d]" % i
        if not _check_fields(p, PAIR_FIELDS, where, errors, PAIR_OPTIONAL_FIELDS):
            continue
        ev = events.get(p["doc_id"])
        if ev is None:
            errors.append("%s: unknown doc_id %r" % (where, p["doc_id"]))
            continue
        if p["e1"] not in ev or p["e2"] not in ev:
            errors.append("%s: unknown event %r or %r in %s" % (where, p["e1"], p["e2"], p["doc_id"]))
            continue
        if event_index(p["e1"]) >= event_index(p["e2"]):
            errors.append("%s: e1 must come before e2" % where)
        key = (p["doc_id"], p["e1"], p["e2"])
        if key in seen:
            errors.append("%s: duplicate pair %s" % (where, key))
        seen.add(key)
        dist = abs(ev[p["e2"]] - ev[p["e1"]])
        if p["pair_type"] != ("intra" if dist == 0 else "inter"):
            errors.append("%s: pair_type %r inconsistent with sentence ids" % (where, p["pair_type"]))
        if not _is_int(p["sent_dist"]) or p["sent_dist"] != dist:
            errors.append("%s: sent_dist %r, expected %d" % (where, p["sent_dist"], dist))
        if not _is_int(p["label"]) or p["label"] not in (0, 1):
            errors.append("%s: label must be 0 or 1" % where)
        elif "source" in p:  # optional; build_manifest.py writes it on every label-1 pair
            if p["label"] == 0:
                errors.append("%s: source is only allowed on label-1 pairs" % where)
            elif p["source"] not in LABEL_SOURCES:
                errors.append("%s: source must be one of %s, got %r" % (where, LABEL_SOURCES, p["source"]))
    return errors


def validate_splits(splits, docs):
    # type: (Dict[str, Any], List[Dict[str, Any]]) -> List[str]
    errors = []  # type: List[str]
    if not _check_fields(splits, SPLITS_FIELDS, "splits", errors):
        return errors
    topic_of = {d.get("doc_id"): d.get("topic") for d in docs if isinstance(d, dict)}
    dev_topics = splits["dev_topics"]
    if not isinstance(dev_topics, list) or not all(isinstance(t, str) for t in dev_topics):
        errors.append("splits.dev_topics must be a list of strings")
        dev_topics = []
    folds = splits["folds"]
    if not isinstance(folds, list) or [f.get("fold") if isinstance(f, dict) else None for f in folds] != list(
            range(1, N_FOLDS + 1)):
        errors.append("splits.folds must be %d objects with fold = 1..%d in order" % (N_FOLDS, N_FOLDS))
        return errors
    non_dev = set(d for d, t in topic_of.items() if t not in dev_topics)
    tested = set()  # type: set
    for f in folds:
        where = "splits.folds[%d]" % f["fold"]
        if not _check_fields(f, FOLD_FIELDS, where, errors):
            continue
        train, test = set(f["train_docs"]), set(f["test_docs"])
        unknown = sorted((train | test) - set(topic_of))
        if unknown:
            errors.append("%s: unknown docs %s" % (where, unknown[:5]))
        if train & test:
            errors.append("%s: %d docs in both train and test" % (where, len(train & test)))
        if (train | test) - non_dev:
            errors.append("%s: dev-topic docs inside train/test" % where)
        if (train | test) != non_dev:
            errors.append("%s: train+test does not cover all non-dev docs" % where)
        if set(topic_of.get(d) for d in train) & set(topic_of.get(d) for d in test):
            errors.append("%s: a topic is split across train and test" % where)
        if tested & test:
            errors.append("%s: test docs overlap with an earlier fold" % where)
        tested |= test
    if tested != non_dev:
        errors.append("splits: test folds do not cover all non-dev docs exactly once")
    sub = splits["llm_subset"]
    if not isinstance(sub, dict) or "fold" not in sub or "docs" not in sub:
        errors.append("splits.llm_subset must have fields fold, docs")
    elif _is_int(sub["fold"]) and 1 <= sub["fold"] <= N_FOLDS:
        outside = set(sub["docs"]) - set(folds[sub["fold"] - 1]["test_docs"])
        if outside:
            errors.append("splits.llm_subset: docs not in test of fold %d: %s" % (sub["fold"], sorted(outside)[:5]))
    else:
        errors.append("splits.llm_subset.fold must be an integer in 1..%d" % N_FOLDS)
    return errors


def validate_manifest(manifest_dir):
    # type: (str) -> List[str]
    """Validate documents.jsonl, pairs.jsonl and splits.json in one folder; return a list of error messages."""
    try:
        docs = load_documents(manifest_dir)
        pairs = load_pairs(manifest_dir)
        splits = load_splits(manifest_dir)
    except (IOError, ValueError) as exc:
        return [str(exc)]
    return validate_documents(docs) + validate_pairs(pairs, docs) + validate_splits(splits, docs)


def main(argv=None):
    # type: (List[str]) -> int
    p = argparse.ArgumentParser(description="Validate a manifest folder against docs/contracts.md")
    p.add_argument("manifest_dir", nargs="?", default=os.path.join("data", "manifest"))
    p.add_argument("--max-errors", type=int, default=20)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    errors = validate_manifest(args.manifest_dir)
    for e in errors[:args.max_errors]:
        log.error(e)
    if len(errors) > args.max_errors:
        log.error("... %d more errors", len(errors) - args.max_errors)
    if errors:
        log.error("%s: INVALID (%d errors)", args.manifest_dir, len(errors))
        return 1
    log.info("%s: OK", args.manifest_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
