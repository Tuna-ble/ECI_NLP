"""Cross-model error tables for the five test folds and llm_subset (W5-TV1-03)."""
import argparse
from collections import Counter
import csv
from itertools import combinations, product
import json
import logging
from pathlib import Path
import random
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

from analysis.slices import SliceError, load_records
from common import manifest_io, pred_io
from eval import eval as ev

log = logging.getLogger("cross_model")

TRAINED = ("diffusECI", "ilif", "roberta_base")
LLMS = ("dreci", "vanilla_llm", "cot_llm")
MODELS = TRAINED + LLMS
MAIN_MODELS = TRAINED + ("dreci",)
NAMES = dict(zip(MODELS, ("DiffusECI-base", "iLIF", "RoBERTa-base", "Dr.ECI", "Vanilla LLM", "CoT LLM")))
FOLDS = tuple(range(1, pred_io.N_FOLDS + 1))
SUBSET = pred_io.LLM_SUBSET
MISSING = "chưa có"
ANNOTATIONS_PENDING = "chờ W5-TV*-01"
CONFUSION = ("tp", "fp", "fn")
PATTERNS = tuple(product((True, False), repeat=3))
PATTERN_NAMES = tuple(" ".join(model + ("✓" if ok else "✗") for model, ok in zip("DIR", pattern))
                      for pattern in PATTERNS)
PATTERN_BY_CORRECT = dict(zip(PATTERNS, PATTERN_NAMES))
B_GROUPS = {
    "all_correct": "Tất cả đúng",
    "paper_wrong": "Cả 3 mô hình paper cùng sai",
    "llm_only": "Chỉ LLM đúng",
    "trained_only": "Chỉ mô hình huấn luyện đúng",
    "other": "Khác",
}
# "R" alone is absent: with D, I and Dr.ECI all wrong the pair is already in "paper_wrong".
TRAINED_CASES = ("D", "I", "D+I", "D+R", "I+R", "D+I+R")
AGENTS_ROW = "Dr.ECI đúng, cả Vanilla lẫn CoT đều sai"
EXAMPLE_NAMES = {
    "all_wrong_fn": "Cả 3 cùng sai (FN), Bảng A",
    "all_wrong_fp": "Cả 3 cùng sai (FP), Bảng A",
    "llm_only": "Chỉ LLM đúng, Bảng B",
    "trained_only": "Chỉ mô hình huấn luyện đúng, Bảng B",
}

Split = Union[int, str]
PairKey = Tuple[str, str, str]
Key = Tuple[Split, str, str, str]
Record = Dict[str, Any]
Records = Dict[Key, Record]
Status = Dict[Split, Dict[str, str]]
Annotations = Dict[str, Dict[PairKey, List[str]]]


def split_name(split):
    # type: (Split) -> str
    """Return the split name used in prediction filenames."""
    return SUBSET if split == SUBSET else "fold%d" % split


def scored(records, models):
    # type: (Iterable[Record], Tuple[str, ...]) -> Dict[str, Any]
    """Count confusion and metrics for the union of model positives."""
    counts = {scope: Counter() for scope in ev.GROUPS}
    for row in records:
        positive = any(row["pred"][model] == 1 for model in models)
        gold = row["gold"]
        for scope in (row["pair_type"], "all"):
            counts[scope]["tp"] += positive and gold == 1
            counts[scope]["fp"] += positive and gold == 0
            counts[scope]["fn"] += not positive and gold == 1
    result = {}
    for scope, count in counts.items():
        tp, fp, fn = (count[k] for k in CONFUSION)
        result[scope] = dict(tp=tp, fp=fp, fn=fn)
        result[scope].update(zip(("p", "r", "f1"), (round(value * 100, 2) for value in ev.prf(tp, fp, fn))))
    return result


def assert_confusion(actual, expected, model, split):
    # type: (Dict[str, Any], Dict[str, Any], str, str) -> None
    """Fail before writing reports when eval disagrees."""
    for scope in ev.GROUPS:
        ours = tuple(actual[scope][k] for k in CONFUSION)
        theirs = tuple(expected[scope][k] for k in CONFUSION)
        if ours != theirs:
            raise AssertionError("%s %s %s: TP/FP/FN %s != eval %s" % (model, split, scope, ours, theirs))


def portable_error(exc, path, manifest_dir):
    # type: (Exception, str, str) -> str
    """Keep input locations independent of the machine in report errors."""
    message = str(exc)
    file = Path(path)
    for spelling in (str(file.resolve()), str(file), path):
        message = message.replace(spelling, "/".join(file.parts[-2:]))
    directory = Path(manifest_dir)
    for spelling in (str(directory.resolve()), str(directory), manifest_dir):
        for separator in ("/", "\\"):
            message = message.replace(spelling + separator, "manifest/")
        if message.endswith(" in " + spelling):
            message = message[:-len(spelling)] + "manifest"
    return "lỗi: " + message


def load_scored(manifest_dir, pred_root):
    # type: (str, str) -> Tuple[Dict[Split, Records], Status, Dict[str, Any]]
    """Join validated records by split and verify each model against eval."""
    joined = {split: {} for split in FOLDS + (SUBSET,)}  # type: Dict[Split, Records]
    status = {split: dict.fromkeys(MODELS, MISSING) for split in joined}  # type: Status
    checked = {}  # type: Dict[str, Any]
    for model in MODELS:
        pred_dir = str(Path(pred_root) / model)
        checked[model] = {"per_split": {}, "fold_micro": MISSING, "folds": []}
        for cohort in (FOLDS, (SUBSET,)) if model in TRAINED else ((SUBSET,),):
            available = []
            for split in cohort:
                path = pred_io.prediction_path(model, split, root=pred_root)
                if not Path(path).is_file():
                    continue
                try:
                    rows = load_records(pred_dir, manifest_dir, [split])
                except (SliceError, OSError, ValueError, KeyError) as exc:
                    log.error("%s", exc)
                    status[split][model] = portable_error(exc, path, manifest_dir)
                    continue

                records = {(row["split"], *pred_io.pair_key(row)): row for row in rows}
                previous = joined[split]
                if len(records) != len(rows) or (any(s == "ok" for s in status[split].values())
                                                  and records.keys() != previous.keys()):
                    raise AssertionError("%s %s: tập khóa cặp khác nhau" % (model, split_name(split)))
                for key, row in records.items():
                    pair = previous.setdefault(key, {k: row[k] for k in ("pair_type", "sent_dist", "gold")})
                    pair.setdefault("pred", {})[model] = row["pred"]
                status[split][model] = "ok"
                available.append(split)

            if not available:
                continue
            reference = ev.evaluate(pred_dir, manifest_dir, available)
            for split in available:
                metrics = scored(joined[split].values(), (model,))
                assert_confusion(metrics, reference["per_fold"][str(split)], model, split_name(split))
                checked[model]["per_split"][split_name(split)] = metrics
            micro = scored((row for split in available for row in joined[split].values()), (model,))
            assert_confusion(micro, reference["micro"], model, "micro")
            if cohort == FOLDS:
                checked[model].update(fold_micro=micro, folds=available)
    return joined, status, checked


def unavailable(status, models):
    # type: (Dict[str, str], Tuple[str, ...]) -> Optional[str]
    """Return the report cell for a model set that cannot be scored."""
    issues = [(model, status.get(model, MISSING)) for model in models]
    errors = ["%s (%s)" % (NAMES[model], state[len("lỗi: "):])
              for model, state in issues if state.startswith("lỗi: ")]
    if errors:
        return "lỗi: " + ", ".join(errors)
    return MISSING if any(state != "ok" for _, state in issues) else None


def training_pattern(row):
    # type: (Record) -> Tuple[bool, ...]
    """Return D, I and R correctness in that order."""
    return tuple(row["pred"][model] == row["gold"] for model in TRAINED)


def classify_subset(row):
    # type: (Record) -> Tuple[str, Optional[str]]
    """Assign a single primary group and, when applicable, a trained-only subgroup."""
    d, i, r = training_pattern(row)
    llm = row["pred"]["dreci"] == row["gold"]
    if d and i and r and llm:
        return "all_correct", None
    if not (d or i or llm):
        return "paper_wrong", None
    if llm and not (d or i or r):
        return "llm_only", None
    if not llm:
        return "trained_only", "+".join(model for model, ok in zip("DIR", (d, i, r)) if ok)
    return "other", None


def strata(rows):
    # type: (Iterable[Record]) -> Dict[int, Dict[str, int]]
    """Count pairs by gold and sentence scope."""
    counts = {gold: dict.fromkeys(ev.GROUPS, 0) for gold in (1, 0)}
    for row in rows:
        counts[row["gold"]][row["pair_type"]] += 1
        counts[row["gold"]]["all"] += 1
    return counts


def partition(records, labels, classify):
    # type: (Records, Iterable[str], Callable[[Record], str]) -> Dict[str, Records]
    """Assign each pair to a single group, including empty groups."""
    buckets = {label: {} for label in labels}  # type: Dict[str, Records]
    for key, row in records.items():
        buckets[classify(row)][key] = row
    assert sum(len(rows) for rows in buckets.values()) == len(records)
    return buckets


def pattern_groups(records):
    # type: (Records) -> Dict[str, Records]
    """Build the eight mutually exclusive training patterns."""
    return partition(records, PATTERN_NAMES, lambda row: PATTERN_BY_CORRECT[training_pattern(row)])


def count_groups(groups):
    # type: (Dict[str, Records]) -> Dict[str, Any]
    """Summarize groups without retaining their pair keys in the report."""
    return {label: strata(records.values()) for label, records in groups.items()}


def check_patterns(counts, checked, splits):
    # type: (Dict[str, Any], Dict[str, Any], List[Split]) -> None
    """Reconstruct each model's confusion from the published pattern counts."""
    for index, model in enumerate(TRAINED):
        actual, expected = {}, {}
        for scope in ev.GROUPS:
            tp = fp = fn = 0
            for pattern, name in zip(PATTERNS, PATTERN_NAMES):
                if pattern[index]:
                    tp += counts[name][1][scope]
                else:
                    fp += counts[name][0][scope]
                    fn += counts[name][1][scope]
            actual[scope] = dict(tp=tp, fp=fp, fn=fn)
            by_split = checked[model]["per_split"]
            expected[scope] = {k: sum(by_split[split_name(split)][scope][k] for split in splits)
                               for k in CONFUSION}
        assert_confusion(actual, expected, model, ", ".join(map(split_name, splits)))


def oracle_and_models(records, status, models):
    # type: (Records, Dict[str, str], Tuple[str, ...]) -> Dict[str, Any]
    """Score individual models and the oracle unions for this table."""
    selections = {m: (m,) for m in models}
    selections["trained_union"] = TRAINED
    if models == MAIN_MODELS:
        selections["main_union"] = MAIN_MODELS
    return {label: unavailable(status, selected) or scored(records.values(), selected)
            for label, selected in selections.items()}


def overlap(records, status, models):
    # type: (Records, Dict[str, str], Tuple[str, ...]) -> Dict[str, Any]
    """Compute FN and FP intersections and unions for each model pair."""
    errors = {}
    for model in models:
        if status.get(model) != "ok":
            continue
        by_scope = {kind: {g: set() for g in ev.GROUPS} for kind in ("fn", "fp")}
        for key, row in records.items():
            if row["pred"][model] != row["gold"]:
                kind = "fn" if row["gold"] else "fp"
                by_scope[kind][row["pair_type"]].add(key)
                by_scope[kind]["all"].add(key)
        errors[model] = by_scope

    result = {}
    for left, right in combinations(models, 2):
        pair = left + "/" + right
        issue = unavailable(status, (left, right))
        if issue:
            result[pair] = issue
            continue
        result[pair] = {}
        for kind in ("fn", "fp"):
            result[pair][kind] = {}
            for scope in ev.GROUPS:
                a, b = errors[left][kind][scope], errors[right][kind][scope]
                intersection, union = len(a & b), len(a | b)
                result[pair][kind][scope] = dict(intersection=intersection, union=union,
                                                 jaccard=intersection / union if union else None)
    return result


def load_annotations(directory):
    # type: (str) -> Annotations
    """Index annotation presence and nonblank codes by file stem and pair."""
    annotations = {}  # type: Annotations
    for path in sorted(Path(directory).glob("*.csv")):
        by_pair = annotations.setdefault(path.stem, {})
        with path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                labels = by_pair.setdefault(pred_io.pair_key(row), [])
                labels.extend(code.strip() for code in (row.get("error_types") or "").split(";") if code.strip())
    return annotations


def annotation_counts(annotations, groups):
    # type: (Annotations, Dict[str, Records]) -> Any
    """Count one occurrence per model, pair and distinct error code."""
    eligible = {m: rows for m, rows in annotations.items() if m in pred_io.MODEL_IDS and any(rows.values())}
    if len(eligible) < 2:
        return ANNOTATIONS_PENDING
    return {pattern: {model: dict(Counter(code for key in records for code in set(rows.get(key[1:], []))))
                      for model, rows in eligible.items()} for pattern, records in groups.items()}


def example_sentences(doc, e1, e2):
    # type: (Record, str, str) -> List[str]
    """Render source sentences in order with inclusive trigger spans in bold."""
    spans = {}  # type: Dict[int, List[Tuple[int, int]]]
    for event in doc["events"]:
        if event["event_id"] in (e1, e2):
            spans.setdefault(event["sent_id"], []).append((event["token_start"], event["token_end"]))
    result = []
    for sent_id, events in sorted(spans.items()):
        tokens = [token.replace("\\", "\\\\").replace("*", "\\*").replace("_", "\\_")
                  for token in doc["sentences"][sent_id]]
        merged = []  # type: List[Tuple[int, int]]
        for start, end in sorted(events):
            if merged and start <= merged[-1][1]:
                start, previous_end = merged.pop()
                end = max(end, previous_end)
            merged.append((start, end))
        for start, end in merged:
            tokens[start] = "**" + tokens[start]
            tokens[end] += "**"
        result.append(" ".join(tokens))
    return result


def sample_examples(records, annotations, docs, status, models):
    # type: (Records, Annotations, Dict[str, Record], Dict[str, str], Tuple[str, ...]) -> List[Record]
    """Sample annotated pairs first, using one seeded generator per example group."""
    indexed = {key for rows in annotations.values() for key in rows}
    keys = sorted(records)
    preferred = [key for key in keys if key[1:] in indexed]
    rest = [key for key in keys if key[1:] not in indexed]
    rng = random.Random(42)
    selected = rng.sample(preferred, min(3, len(preferred)))
    selected += rng.sample(rest, min(3 - len(selected), len(rest)))
    examples = []
    for key in selected:
        split, doc_id, e1, e2 = key
        row = records[key]
        examples.append(dict(
            split=split_name(split), doc_id=doc_id, e1=e1, e2=e2,
            pair_type=row["pair_type"], sent_dist=row["sent_dist"], gold=row["gold"],
            pred={model: row["pred"].get(model, status.get(model, MISSING)) for model in models},
            error_types=sorted({code for rows in annotations.values() for code in rows.get(key[1:], [])}),
            sentences=example_sentences(docs[doc_id], e1, e2),
        ))
    return examples


def build_report(manifest_dir, pred_root, annotation_dir):
    # type: (str, str, str) -> Dict[str, Any]
    """Build both cross-model tables and their supporting results."""
    joined, status, checked = load_scored(manifest_dir, pred_root)
    metadata = manifest_io.load_splits(manifest_dir)
    annotations = load_annotations(annotation_dir)
    docs = {doc["doc_id"]: doc for doc in manifest_io.load_documents(manifest_dir)}

    folds = [fold for fold in FOLDS if unavailable(status[fold], TRAINED) is None]
    records_a = {key: row for fold in folds for key, row in joined[fold].items()}
    status_a = {}
    for model in TRAINED:
        states = [status[fold][model] for fold in FOLDS]
        status_a[model] = "ok" if folds else next((s for s in states if s.startswith("lỗi: ")), MISSING)
    issue_a = unavailable(status_a, TRAINED)
    patterns_a = pattern_groups(records_a)
    counts_a = dict.fromkeys(PATTERN_NAMES, issue_a) if issue_a else count_groups(patterns_a)
    if not issue_a:
        check_patterns(counts_a, checked, folds)

    records_b, status_b = joined[SUBSET], status[SUBSET]
    issue_b = unavailable(status_b, MAIN_MODELS)
    issue_trained_b = unavailable(status_b, TRAINED)
    counts_b = (dict.fromkeys(PATTERN_NAMES, issue_trained_b) if issue_trained_b
                else count_groups(pattern_groups(records_b)))
    if not issue_trained_b:
        check_patterns(counts_b, checked, [SUBSET])
    if issue_b:
        groups_b = {}
        trained_cases = dict.fromkeys(TRAINED_CASES, issue_b)
        paper_wrong_roberta_correct = issue_b
    else:
        groups_b = partition(records_b, B_GROUPS, lambda row: classify_subset(row)[0])
        trained_cases = count_groups(partition(groups_b["trained_only"], TRAINED_CASES,
                                               lambda row: classify_subset(row)[1] or ""))
        paper_wrong_roberta_correct = strata(
            row for row in groups_b["paper_wrong"].values() if row["pred"]["roberta_base"] == row["gold"])
    agents = unavailable(status_b, LLMS) or strata(
        row for row in records_b.values()
        if row["pred"]["dreci"] == row["gold"]
        and all(row["pred"][model] != row["gold"] for model in LLMS[1:]))

    counts_by_annotation = annotation_counts(annotations, patterns_a)
    if issue_a and counts_by_annotation != ANNOTATIONS_PENDING:
        counts_by_annotation = issue_a
    examples = {}
    for label, gold in (("all_wrong_fn", 1), ("all_wrong_fp", 0)):
        candidates = {key: row for key, row in patterns_a[PATTERN_NAMES[-1]].items() if row["gold"] == gold}
        examples[label] = issue_a or sample_examples(candidates, annotations, docs, status_a, TRAINED)
    for label in ("llm_only", "trained_only"):
        examples[label] = issue_b or sample_examples(groups_b[label], annotations, docs, status_b, MODELS)

    return {
        "manifest_version": metadata["version"],
        "dataset": metadata["dataset"],
        "availability": {split_name(split): states for split, states in status.items()},
        "model_metrics": checked,
        "table_a": {
            "folds": folds,
            "totals": issue_a or strata(records_a.values()),
            "patterns": counts_a,
            "oracle": oracle_and_models(records_a, status_a, TRAINED),
            "overlap": overlap(records_a, status_a, TRAINED),
        },
        "table_b": {
            "split": SUBSET,
            "totals": strata(records_b.values()) if "ok" in status_b.values() else MISSING,
            "patterns": counts_b,
            "groups": dict.fromkeys(B_GROUPS, issue_b) if issue_b else count_groups(groups_b),
            "paper_wrong_roberta_correct": paper_wrong_roberta_correct,
            "trained_only": trained_cases,
            "dreci_correct_vanilla_cot_wrong": agents,
            "oracle": oracle_and_models(records_b, status_b, MAIN_MODELS),
            "overlap": overlap(records_b, status_b, MODELS),
        },
        "examples": examples,
        "annotation_counts": counts_by_annotation,
    }


def markdown_table(headers, rows):
    # type: (Iterable[str], Iterable[Iterable[Any]]) -> List[str]
    """Format a Markdown table with escaped pipe characters in every cell."""
    headers = tuple(headers)
    lines = [headers, ("---",) * len(headers)]
    lines.extend(rows)
    return ["| " + " | ".join(str(cell).replace("|", r"\|").replace("\r", "").replace("\n", "<br>")
                              for cell in row) + " |" for row in lines] + [""]


def format_partition(title, groups, totals):
    # type: (str, Iterable[Tuple[str, Any]], Any) -> List[str]
    """Format group counts and percentages within each gold/scope stratum."""
    rows = []
    for label, counts in groups:
        cells = []
        for gold in (1, 0):
            for scope in ev.GROUPS:
                if isinstance(counts, str):
                    cells.append(counts)
                else:
                    count, total = counts[gold][scope], totals[gold][scope]
                    cells.append("%d (%.2f%%)" % (count, 100 * count / total) if total else "%d (—)" % count)
        rows.append([label] + cells)
    headers = ["Nhóm"] + ["Gold %d · %s" % (gold, scope) for gold in (1, 0) for scope in ev.GROUPS]
    return ["### " + title, ""] + markdown_table(headers, rows)


def format_markdown(report):
    # type: (Dict[str, Any]) -> str
    """Render the five sections of the published cross-error report."""
    a, b = report["table_a"], report["table_b"]
    lines = ["Tệp được tạo bằng `python -m analysis.cross_model`. Không chỉnh sửa thủ công.", "",
             "Manifest v%s · %s" % (report["manifest_version"], report["dataset"]), "",
             "## 1. Phân nhóm đúng/sai", "",
             "D = DiffusECI-base, I = iLIF, R = RoBERTa-base.", "",
             "Bảng A dùng các fold có dự đoán hợp lệ của cả D, I và R. Fold đã dùng gồm %s."
             % (", ".join(map(str, a["folds"])) or MISSING), "",
             "Mỗi ô ghi số cặp và tỷ lệ trong cùng lớp gold và phạm vi câu. Dấu — biểu thị mẫu số bằng 0.", ""]
    availability = report["availability"]
    splits = [split_name(fold) for fold in FOLDS] + [SUBSET]
    display_status = {"ok": "hợp lệ"}
    lines += markdown_table(["Mô hình"] + splits, (
        [NAMES[model]] + [display_status.get(state, state) for state in
                          (availability[split].get(model, MISSING) for split in splits)] for model in MODELS))
    lines += format_partition("Bảng A · 8 mẫu hình trên các fold",
                              [(name, a["patterns"][name]) for name in PATTERN_NAMES] + [("Tổng", a["totals"])],
                              a["totals"])
    lines += format_partition("Bảng B · 8 mẫu hình trên llm_subset",
                              [(name, b["patterns"][name]) for name in PATTERN_NAMES] + [("Tổng", b["totals"])],
                              b["totals"])
    subset_rows = []
    for name, title in B_GROUPS.items():
        subset_rows.append((title, b["groups"][name]))
        if name == "paper_wrong":
            subset_rows.append(("↳ trong đó R đúng", b["paper_wrong_roberta_correct"]))
        if name == "trained_only":
            for case in TRAINED_CASES:
                subset_rows.append(("↳ " + ("Chỉ " if len(case) == 1 else "") + case, b["trained_only"][case]))
    subset_rows.append(("Tổng cặp llm_subset", b["totals"]))
    subset_rows.append((AGENTS_ROW, b["dreci_correct_vanilla_cot_wrong"]))
    lines += format_partition("Bảng B · Phân nhóm với Dr.ECI", subset_rows, b["totals"])
    lines += ["Thứ tự ưu tiên là Tất cả đúng → Cả 3 mô hình paper cùng sai (D, I và Dr.ECI) → "
              "Chỉ LLM đúng → Chỉ mô hình huấn luyện đúng → Khác. Mỗi cặp vào nhóm đầu tiên thỏa điều kiện. "
              "Vì vậy nhóm con \"Chỉ R\" không xuất hiện: các cặp chỉ RoBERTa-base đúng nằm ở dòng "
              "\"↳ trong đó R đúng\".", "",
              "## 2. Cận trên oracle", "",
              "Oracle dự đoán dương khi ít nhất một mô hình trong tập dự đoán dương. P, R và F1 tính theo %.", ""]

    oracle_names = dict(NAMES, trained_union="Oracle D + I + R", main_union="Oracle D + I + R + Dr.ECI")
    for title, table in (("Bảng A", a), ("Bảng B", b)):
        lines += ["### " + title, ""]
        rows = []
        for model, metrics in table["oracle"].items():
            for scope in ev.GROUPS:
                if isinstance(metrics, str):
                    cells = [metrics] * 6
                else:
                    values = metrics[scope]
                    cells = [values[k] for k in CONFUSION] + ["%.2f" % values[k] for k in ("p", "r", "f1")]
                rows.append([oracle_names[model], scope] + cells)
        lines += markdown_table(("Mô hình", "Phạm vi", "TP", "FP", "FN", "P (%)", "R (%)", "F1 (%)"), rows)

    lines += ["## 3. Chồng lấn lỗi theo cặp mô hình", "",
              "Jaccard tính theo %. Dấu — biểu thị hợp hai tập lỗi rỗng.", ""]
    for title, table in (("Bảng A", a), ("Bảng B", b)):
        lines += ["### " + title, ""]
        rows = []
        for pair, metrics in table["overlap"].items():
            label = " / ".join(NAMES[model] for model in pair.split("/"))
            cells = []
            for kind in ("fn", "fp"):
                for scope in ev.GROUPS:
                    if isinstance(metrics, str):
                        cells.append(metrics)
                    else:
                        value = metrics[kind][scope]["jaccard"]
                        cells.append("—" if value is None else "%.2f%%" % (100 * value))
            rows.append([label] + cells)
        lines += markdown_table(["Cặp mô hình"] + ["%s · %s" % (k, s) for k in ("FN", "FP") for s in ev.GROUPS],
                                rows)

    lines += ["## 4. Ví dụ", "", "Mẫu dùng seed 42 và ưu tiên cặp có trong CSV gán nhãn. CSV gán nhãn lấy mẫu trên "
              "llm_subset, tức các tài liệu test của fold 1, nên ví dụ Bảng A đều thuộc fold 1.", ""]
    fields = ("split", "doc_id", "e1", "e2", "pair_type", "sent_dist", "gold")
    for group, examples in report["examples"].items():
        lines += ["### " + EXAMPLE_NAMES[group], ""]
        if isinstance(examples, str) or not examples:
            lines += [examples or "Không có cặp trong nhóm.", ""]
            continue
        models = list(examples[0]["pred"])
        lines += markdown_table(list(fields) + [NAMES[m] for m in models] + ["error_types", "Câu gốc"], (
            [row[field] for field in fields] + [row["pred"][m] for m in models]
            + [", ".join(row["error_types"]) or "—", "<br>".join(row["sentences"])] for row in examples))

    lines += ["## 5. Nối với gán nhãn lỗi", ""]
    annotations = report["annotation_counts"]
    if isinstance(annotations, str):
        lines += [annotations, ""]
    else:
        lines += ["Mỗi mã được đếm một lần cho mỗi cặp và mỗi mô hình gán nhãn.", ""]
        lines += markdown_table(("Mẫu hình Bảng A", "Mô hình gán nhãn", "Mã lỗi và số cặp"), (
            (pattern, NAMES.get(model, model), ", ".join("%s (%d)" % item for item in sorted(codes.items())) or "—")
            for pattern, models in annotations.items() for model, codes in models.items()))
    return "\n".join(lines)


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    """Write both reports and return 1 if any input prediction file is invalid."""
    parser = argparse.ArgumentParser(description="Sinh bảng lỗi chéo giữa các mô hình.")
    parser.add_argument("--manifest", default="data/manifest")
    parser.add_argument("--pred-root", default="predictions")
    parser.add_argument("--annotations", default="analysis/annotations")
    parser.add_argument("--out-md", default="report/tables/cross_errors.md", type=Path)
    parser.add_argument("--out-json", default="report/tables/cross_errors.json", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = build_report(args.manifest, args.pred_root, args.annotations)
    outputs = ((args.out_md, format_markdown(report)),
               (args.out_json, json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"))
    for path, content in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as file:
            file.write(content)
        log.info("Đã ghi %s", path)
    return int(any(state.startswith("lỗi: ") for states in report["availability"].values()
                   for state in states.values()))


if __name__ == "__main__":
    sys.exit(main())
