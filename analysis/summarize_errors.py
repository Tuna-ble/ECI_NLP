"""Summarize manual error annotations by taxonomy code (W5-TV4-01).

    python -m analysis.summarize_errors [--annotations analysis/annotations] [--models diffusECI,ilif,dreci]
                                        [--out report/tables/error_taxonomy.md]

Reads analysis/annotations/<model_id>.csv (columns of docs/contracts.md section 7) and validates every row: exact
header, no blank column, pair_type intra|inter, gold/pred 0|1 with gold != pred (an annotated row is an error),
integer sent_dist >= 0, no duplicate pair (in either event order), and error_types made of the 9 codes of section 7 separated by ';' (no
unknown, empty or repeated code). All problems are reported together as <file>:<line>: <message> and the script exits
with status 1 without writing a table.

A pair is counted once for every code it carries, so a pair with several codes counts toward several rows and the
shares of one column may add up to more than 100%. Share = pairs carrying the code / pairs in the column.

Output: Markdown (UTF-8 without BOM, LF) to --out, or to stdout when --out is omitted.

Python 3.7+, standard library only.
"""
import argparse
import csv
import logging
import os
import re
import sys
from collections import Counter, OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

from analysis.cross_model import NAMES
from common import pred_io

log = logging.getLogger("summarize_errors")

CSV_FIELDS = ("doc_id", "e1", "e2", "pair_type", "sent_dist", "gold", "pred", "error_types", "explanation",
              "annotator")
# Order of docs/contracts.md section 7.
ERROR_CODES = ("DIST", "IMPLICIT", "INDIRECT", "TEMPORAL", "COREF", "ITER_PROP", "LONG_DOC", "LABEL_NOISE", "OTHER")
DEFAULT_MODELS = ("diffusECI", "ilif", "dreci")
DEFAULT_DIR = os.path.join("analysis", "annotations")
KINDS = ("FP", "FN")
PAIR_TYPES = ("intra", "inter")
GROUPS = ("all",) + KINDS + PAIR_TYPES
DIGITS = re.compile(r"[0-9]+\Z")  # ASCII only: str.isdigit() also accepts e.g. '²'

# One parsed annotation: (kind, pair_type, codes).
Row = Tuple[str, str, Tuple[str, ...]]


class AnnotationError(ValueError):
    """One or more annotation rows break docs/contracts.md section 7."""


def display_path(path):
    # type: (str) -> str
    """Path relative to the working directory with '/' separators, so the table never holds a machine path."""
    try:
        path = os.path.relpath(path)
    except ValueError:  # another drive on Windows
        pass
    return path.replace(os.sep, "/")


def parse_codes(value):
    # type: (str) -> Tuple[Tuple[str, ...], List[str]]
    """Split error_types on ';'. Returns (codes, problems)."""
    codes = tuple(code.strip() for code in value.split(";"))
    problems = []  # type: List[str]
    if any(not code for code in codes):
        problems.append("empty code in error_types %r" % value)
    unknown = sorted({code for code in codes if code and code not in ERROR_CODES})
    if unknown:
        problems.append("unknown error code(s) %s in error_types %r (allowed: %s)"
                        % (", ".join(unknown), value, ", ".join(ERROR_CODES)))
    repeated = sorted(code for code, n in Counter(codes).items() if code and n > 1)
    if repeated:
        problems.append("repeated error code(s) %s in error_types %r" % (", ".join(repeated), value))
    return tuple(code for code in codes if code), problems


def check_row(row):
    # type: (Dict[Optional[str], Optional[str]]) -> Tuple[Optional[Row], List[str]]
    """Validate one CSV row. Returns (parsed row or None, problems)."""
    if None in row:
        return None, ["%d column(s) more than the header" % len(row[None] or [])]
    missing = [field for field in CSV_FIELDS if row.get(field) is None]
    if missing:
        return None, ["missing column(s) %s" % ", ".join(missing)]
    values = {field: (row[field] or "").strip() for field in CSV_FIELDS}
    problems = ["empty column %s" % field for field in CSV_FIELDS if not values[field]]
    if values["pair_type"] and values["pair_type"] not in PAIR_TYPES:
        problems.append("pair_type must be intra or inter, got %r" % values["pair_type"])
    if values["sent_dist"] and not DIGITS.match(values["sent_dist"]):
        problems.append("sent_dist must be an integer >= 0, got %r" % values["sent_dist"])
    for field in ("gold", "pred"):
        if values[field] and values[field] not in ("0", "1"):
            problems.append("%s must be 0 or 1, got %r" % (field, values[field]))
    if values["gold"] in ("0", "1") and values["gold"] == values["pred"]:
        problems.append("gold == pred == %s: an annotated pair must be an error" % values["gold"])
    codes = ()  # type: Tuple[str, ...]
    if values["error_types"]:
        codes, code_problems = parse_codes(values["error_types"])
        problems += code_problems
    if problems:
        return None, problems
    kind = "FP" if values["pred"] == "1" else "FN"
    return (kind, values["pair_type"], codes), []


def load_annotations(path):
    # type: (str) -> List[Row]
    """Read and validate one annotation CSV; raise AnnotationError listing every problem."""
    shown = display_path(path)
    problems = []  # type: List[str]
    rows = []  # type: List[Row]
    seen = {}  # type: Dict[Tuple[str, Tuple[str, ...]], int]
    with open(path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        header = tuple(reader.fieldnames or ())
        if header != CSV_FIELDS:
            raise AnnotationError("%s:1: header must be %s, got %s" % (shown, ",".join(CSV_FIELDS), ",".join(header)))
        for row in reader:
            line = reader.line_num
            parsed, row_problems = check_row(row)
            doc_id, e1, e2 = ((row.get(field) or "").strip() for field in ("doc_id", "e1", "e2"))
            key = (doc_id, tuple(sorted((e1, e2))))  # unordered: e2/e1 is the same pair as e1/e2
            if doc_id and e1 and e2 and key in seen:
                row_problems.append("duplicate pair %s/%s/%s (first at line %d)" % (doc_id, e1, e2, seen[key]))
            elif doc_id and e1 and e2:
                seen[key] = line
            problems += ["%s:%d: %s" % (shown, line, message) for message in row_problems]
            if parsed is not None and not row_problems:
                rows.append(parsed)
    if not problems and not rows:
        problems.append("%s: no annotation rows" % shown)
    if problems:
        raise AnnotationError("\n".join(problems))
    return rows


class Summary(object):
    """Group sizes, per-code pair counts per group, pairs with several codes and total codes."""

    def __init__(self, rows):
        # type: (Sequence[Row]) -> None
        self.sizes = Counter()  # type: Counter
        self.codes = {group: Counter() for group in GROUPS}  # type: Dict[str, Counter]
        for kind, pair_type, row_codes in rows:
            for group in ("all", kind, pair_type):
                self.sizes[group] += 1
                self.codes[group].update(row_codes)
        self.multi = sum(len(codes) > 1 for _, _, codes in rows)
        self.n_codes = sum(len(codes) for _, _, codes in rows)


def cell(count, total):
    # type: (int, int) -> str
    return "%d (%.2f%%)" % (count, 100.0 * count / total) if total else "—"


def table(header, body):
    # type: (Sequence[str], Sequence[Sequence[str]]) -> List[str]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return lines + ["| " + " | ".join(cells) + " |" for cells in body]


def render(rows_by_model, sources, command):
    # type: (Dict[str, List[Row]], Dict[str, str], str) -> str
    """Markdown report: one column per model (insertion order) plus a pooled column."""
    models = list(rows_by_model)
    columns = [(NAMES.get(m, m), Summary(rows_by_model[m])) for m in models]
    columns.append(("Tổng", Summary([row for m in models for row in rows_by_model[m]])))

    out = ["# Phân bố lỗi theo taxonomy", "",
           "Tệp được tạo bằng `%s`. Không chỉnh sửa thủ công." % command, "",
           "Nguồn: " + "; ".join("`%s` (%s)" % (sources[m], NAMES.get(m, m)) for m in models)
           + ". Mã lỗi theo `docs/contracts.md` mục 7.", "",
           "Cách đếm: mỗi cặp được đếm một lần cho mỗi mã nó mang. Một cặp có thể mang nhiều mã (ngăn cách bằng `;`), "
           "nên tổng tỷ lệ các mã trong một cột có thể vượt 100%. Tỷ lệ = số cặp mang mã / số cặp của cột. Các tỷ lệ "
           "mô tả mẫu đã gán nhãn tay, không phải tần suất lỗi trên toàn bộ dự đoán.", "",
           "## 1. Cơ cấu mẫu", ""]
    out += table(("Mô hình", "Số cặp", "FP", "FN", "Intra", "Inter", "Cặp nhiều mã", "Tổng số mã"),
                 [[name] + [str(s.sizes[g]) for g in GROUPS] + [str(s.multi), str(s.n_codes)]
                  for name, s in columns])

    def code_table(groups, labels):
        # type: (Sequence[str], Sequence[str]) -> List[str]
        header = ["Mã lỗi"] + ["%s · %s" % (name, label) if len(groups) > 1 else name
                              for name, _ in columns for label in labels]
        body = []
        for code in ERROR_CODES:
            body.append([code] + [cell(s.codes[g][code], s.sizes[g])
                                  for _, s in columns for g in groups])
        body.append(["Số cặp"] + [str(s.sizes[g]) for _, s in columns for g in groups])
        return table(header, body)

    out += ["", "## 2. Phân bố mã lỗi theo mô hình", ""] + code_table(("all",), ("",))
    out += ["", "## 3. Tách FP / FN", "",
            "FP: gold = 0, pred = 1. FN: gold = 1, pred = 0. Tỷ lệ tính trên số cặp FP (hoặc FN) của mô hình.", ""]
    out += code_table(KINDS, KINDS)
    out += ["", "## 4. Tách intra / inter", "", "Tỷ lệ tính trên số cặp intra (hoặc inter) của mô hình.", ""]
    out += code_table(PAIR_TYPES, ("Intra", "Inter"))
    return "\n".join(out) + "\n"


def build(directory, models, command):
    # type: (str, Sequence[str], str) -> str
    """Load and validate every model's CSV (all problems reported together), then render the report."""
    rows_by_model = OrderedDict()  # type: Dict[str, List[Row]]
    sources = {}  # type: Dict[str, str]
    problems = []  # type: List[str]
    for model in models:
        path = os.path.join(directory, "%s.csv" % model)
        sources[model] = display_path(path)
        if not os.path.isfile(path):
            problems.append("%s: file not found" % sources[model])
            continue
        try:
            rows_by_model[model] = load_annotations(path)
        except AnnotationError as exc:
            problems.append(str(exc))
    if problems:
        raise AnnotationError("\n".join(problems))
    return render(rows_by_model, sources, command)


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    p = argparse.ArgumentParser(description="Error taxonomy table from annotation CSVs (contracts.md section 7)")
    p.add_argument("--annotations", default=DEFAULT_DIR, help="directory of <model_id>.csv (default %(default)s)")
    p.add_argument("--models", default=",".join(DEFAULT_MODELS),
                   help="comma-separated model IDs, in column order (default %(default)s)")
    p.add_argument("--out", default=None, help="Markdown output path (default: stdout)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = [m for m in models if m not in pred_io.MODEL_IDS]
    if not models or bad or len(set(models)) != len(models):
        log.error("--models must list distinct model IDs from %s, got %r", list(pred_io.MODEL_IDS), args.models)
        return 1
    command = "python -m analysis.summarize_errors"
    if args.annotations != DEFAULT_DIR:
        command += " --annotations %s" % display_path(args.annotations)
    if models != list(DEFAULT_MODELS):
        command += " --models %s" % ",".join(models)
    if args.out:
        command += " --out %s" % display_path(args.out)
    try:
        text = build(args.annotations, models, command)
    except AnnotationError as exc:
        log.error("invalid annotations:\n%s", exc)
        return 1
    except (IOError, UnicodeDecodeError, csv.Error) as exc:
        log.error("%s", exc)
        return 1
    if args.out:
        parent = os.path.dirname(args.out)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent)
        with open(args.out, "w", encoding="utf-8", newline="\n") as file:
            file.write(text)
        log.info("wrote %s (%s)", args.out, ", ".join(models))
    elif hasattr(sys.stdout, "buffer"):  # UTF-8 bytes: a cp1252 Windows console cannot encode Vietnamese text
        sys.stdout.flush()
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.buffer.flush()
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
