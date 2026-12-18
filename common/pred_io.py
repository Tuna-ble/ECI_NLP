"""Read and write prediction files (docs/contracts.md, sections 4-5).

    predictions/<model_id>/fold<k>.jsonl   (k = 1..5)
    predictions/<model_id>/llm_subset.jsonl
    {doc_id, e1, e2, pair_type, sent_dist, gold, pred, score, model, fold}

Python 3.7+, standard library only.
"""
import collections
import json
import os
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

MODEL_IDS = ("diffusECI", "ilif", "dreci", "roberta_base", "vanilla_llm", "cot_llm", "hybrid", "ilif_roberta")
LLM_SUBSET_ONLY_MODELS = ("dreci", "vanilla_llm", "cot_llm")  # these models have only llm_subset.jsonl
PREDICTION_FIELDS = ("doc_id", "e1", "e2", "pair_type", "sent_dist", "gold", "pred", "score", "model", "fold")
PAIR_TYPES = ("intra", "inter")
N_FOLDS = 5
LLM_SUBSET = "llm_subset"
PREDICTIONS_DIR = "predictions"

_FOLD_FILE_RE = re.compile(r"^fold([1-9][0-9]*)\.jsonl$")


def read_jsonl(path):
    # type: (str) -> Iterator[Tuple[int, Any]]
    """Yield (line number, parsed JSON) per non-empty line; raise ValueError with file:line on bad JSON."""
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield lineno, json.loads(line)
            except ValueError as exc:
                raise ValueError("%s:%d: invalid JSON: %s" % (path, lineno, exc))


def write_jsonl(path, rows):
    # type: (str, Iterable[Dict[str, Any]]) -> int
    """Write rows as UTF-8 JSON lines with LF endings. Returns the row count."""
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
            n += 1
    return n


def make_prediction(doc_id, e1, e2, pair_type, sent_dist, gold, pred, score, model, fold):
    # type: (str, str, str, str, int, int, int, Optional[float], str, int) -> Dict[str, Any]
    """Build one prediction row with fields in contract order."""
    return collections.OrderedDict([
        ("doc_id", doc_id), ("e1", e1), ("e2", e2), ("pair_type", pair_type), ("sent_dist", sent_dist),
        ("gold", gold), ("pred", pred), ("score", score), ("model", model), ("fold", fold)])


def read_predictions(path):
    # type: (str) -> List[Dict[str, Any]]
    return [row for _, row in read_jsonl(path)]


def write_predictions(path, rows):
    # type: (str, Iterable[Dict[str, Any]]) -> int
    """Write prediction rows (fields re-ordered to the contract); raise ValueError on a malformed row."""
    out = []
    for i, row in enumerate(rows):
        errors = check_row(row)
        if errors:
            raise ValueError("row %d: %s" % (i, "; ".join(errors)))
        out.append(collections.OrderedDict((k, row[k]) for k in PREDICTION_FIELDS))
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    return write_jsonl(path, out)


def prediction_path(model_id, split, root=PREDICTIONS_DIR):
    # type: (str, Any, str) -> str
    """split: fold number 1..5 or 'llm_subset'."""
    name = "%s.jsonl" % LLM_SUBSET if split == LLM_SUBSET else "fold%d.jsonl" % int(split)
    return os.path.join(root, model_id, name)


def parse_prediction_path(path):
    # type: (str) -> Tuple[Optional[str], Any]
    """'predictions/ilif/fold3.jsonl' -> ('ilif', 3); '.../dreci/llm_subset.jsonl' -> ('dreci', 'llm_subset').
    Returns None for a part that does not follow the naming rule."""
    model = os.path.basename(os.path.dirname(os.path.abspath(path)))
    name = os.path.basename(path)
    split = None  # type: Any
    if name == LLM_SUBSET + ".jsonl":
        split = LLM_SUBSET
    else:
        m = _FOLD_FILE_RE.match(name)
        if m and 1 <= int(m.group(1)) <= N_FOLDS:
            split = int(m.group(1))
    return (model if model in MODEL_IDS else None), split


def pair_key(row):
    # type: (Dict[str, Any]) -> Tuple[str, str, str]
    return (row["doc_id"], row["e1"], row["e2"])


def is_int(x):
    # type: (Any) -> bool
    return isinstance(x, int) and not isinstance(x, bool)


def check_row(row):
    # type: (Any) -> List[str]
    """Field and type checks of one prediction row (no manifest lookup). Returns error messages."""
    if not isinstance(row, dict):
        return ["expected a JSON object, got %s" % type(row).__name__]
    errors = []
    missing = [k for k in PREDICTION_FIELDS if k not in row]
    if missing:
        errors.append("missing fields %s" % missing)
    extra = sorted(k for k in row if k not in PREDICTION_FIELDS)
    if extra:
        errors.append("unknown fields %s" % extra)
    for k in ("doc_id", "e1", "e2"):
        if k in row and (not isinstance(row[k], str) or not row[k]):
            errors.append("%s must be a non-empty string" % k)
    if "pair_type" in row and row["pair_type"] not in PAIR_TYPES:
        errors.append("pair_type must be 'intra' or 'inter', got %r" % (row["pair_type"],))
    if "sent_dist" in row and (not is_int(row["sent_dist"]) or row["sent_dist"] < 0):
        errors.append("sent_dist must be a non-negative integer, got %r" % (row["sent_dist"],))
    for k in ("gold", "pred"):
        if k in row and (not is_int(row[k]) or row[k] not in (0, 1)):
            errors.append("%s must be 0 or 1, got %r" % (k, row[k]))
    if "score" in row and row["score"] is not None:
        s = row["score"]
        if isinstance(s, bool) or not isinstance(s, (int, float)) or s != s:
            errors.append("score must be a number or null, got %r" % (s,))
    if "model" in row and row["model"] not in MODEL_IDS:
        errors.append("model %r is not a valid model ID %s" % (row["model"], list(MODEL_IDS)))
    if "fold" in row and (not is_int(row["fold"]) or not 1 <= row["fold"] <= N_FOLDS):
        errors.append("fold must be an integer in 1..%d, got %r" % (N_FOLDS, row["fold"]))
    return errors
