"""Generate comparison tables and figures from the shared evaluator's reports.

    python -m analysis.make_main_tables [--pred-root predictions] [--manifest data/manifest]
        [--tables-dir report/tables] [--figures-dir report/figures] [--no-figures]

Missing prediction files are allowed. Evaluation failures are reported after processing
all models. Only the optional PNG figures require matplotlib.
"""
import argparse
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from common import pred_io
from eval import eval as ev

log = logging.getLogger(__name__)
FOLD_MODELS = ("diffusECI", "ilif", "roberta_base")
SUBSET_MODELS = FOLD_MODELS + ("dreci", "vanilla_llm", "cot_llm")
NAMES = dict(zip(SUBSET_MODELS, ("DiffusECI-base", "iLIF", "RoBERTa-base", "Dr.ECI", "Vanilla LLM", "CoT LLM")))
COLORS = {"diffusECI": "#0072B2", "ilif": "#D55E00", "roberta_base": "#009E73"}
FOLDS = range(1, pred_io.N_FOLDS + 1)
GROUPS = {"intra": "Intra", "inter": "Inter", "all": "Intra+Inter"}
MISSING = "chưa có"
Report = Dict[str, Any]


def mean_std(values):
    # type: (Sequence[float]) -> Optional[Tuple[float, Optional[float]]]
    if not values:
        return None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def fold_list(folds):
    # type: (Sequence[int]) -> str
    return ", ".join(map(str, folds))


def format_folds(folds):
    # type: (Sequence[int]) -> str
    if not folds:
        return MISSING
    missing = [k for k in FOLDS if k not in folds]
    return fold_list(folds) + (" (thiếu %s)" % fold_list(missing) if missing else "")


def collect(pred_root, manifest):
    # type: (str, str) -> Dict[str, Any]
    missing = {"folds": {}, "llm_subset": {}, "errors": {}}
    data = {"folds": {}, "llm_subset": {}, "missing": missing}
    for section, models, splits in (("folds", FOLD_MODELS, FOLDS),
                                   ("llm_subset", SUBSET_MODELS, [pred_io.LLM_SUBSET])):
        for model in models:
            data[section][model] = None
            try:
                available = [s for s in splits if Path(pred_io.prediction_path(model, s, pred_root)).is_file()]
                missing[section][model] = [s for s in splits if s not in available]
                if available:
                    data[section][model] = ev.evaluate(str(Path(pred_root) / model), manifest, available)
            except (ev.EvalError, IOError, ValueError, KeyError) as exc:
                log.error("%s/%s: %s", model, section, exc)
                missing["errors"].setdefault(section, {})[model] = "lỗi: %s" % exc
    return data


def row(cells):
    # type: (Sequence[str]) -> str
    return "| " + " | ".join(c.replace("|", r"\|").replace("\n", " ").replace("\r", " ") for c in cells) + " |"


def markdown(data, section):
    # type: (Dict[str, Any], str) -> str
    subset = section == "llm_subset"
    reports = data[section]
    errors = data["missing"]["errors"].get(section, {})
    first = next((r for r in reports.values() if r), {})
    metadata = first or next((r for s in ("folds", "llm_subset") for r in data[s].values() if r), {})
    lines = ["Tệp được tạo bằng `python -m analysis.make_main_tables`. Không chỉnh sửa thủ công.", "",
             "Manifest %s · Bộ dữ liệu %s." % (metadata.get("manifest_version") or MISSING,
                                               metadata.get("dataset") or MISSING), ""]
    columns = ["Mô hình"]
    if subset:
        lines += ["## Tập con `%s` (fold %s)" % (first.get("split", section),
                                                fold_list(first.get("folds", [])) or MISSING), ""]
    else:
        lines += ["## Bảng 1. Số chính — micro qua các fold (eval.py)", ""]
        columns.append("Fold đã có")
    columns += [name + " P/R/F1" for name in GROUPS.values()]
    if subset:
        columns += ["n_pairs (all)", "n_gold (all)"]
    lines += [row(columns), row(["---"] * len(columns))]
    notes = []
    for model, report in reports.items():
        status = errors.get(model, MISSING)
        cells = [NAMES[model]]
        if not subset:
            folds = [k for k in FOLDS if k not in data["missing"][section].get(model, FOLDS)]
            cells.append(format_folds(folds))
            if report and len(folds) < len(FOLDS):
                notes.append("%s chỉ có số micro trên các fold %s." % (NAMES[model], fold_list(folds)))
        for group in GROUPS:
            cells.append(" / ".join("%.2f" % report["micro"][group][m] for m in ("p", "r", "f1"))
                         if report else status)
        if subset:
            cells += [str(report["micro"]["all"][key]) if report else status for key in ("n_pairs", "n_gold")]
        lines.append(row(cells))
    if subset:
        return "\n".join(lines) + "\n"
    if notes:
        lines += [""] + notes
    for number, group in enumerate(("all", "intra", "inter"), 2):
        columns = ["Mô hình"] + ["Fold %d" % k for k in FOLDS] + ["Trung bình ± ĐLC"]
        lines += ["", "## Bảng %d. F1 %s theo fold" % (number, GROUPS[group]), "",
                  row(columns), row(["---"] * len(columns))]
        for model, report in reports.items():
            absent = data["missing"]["folds"].get(model, [])
            status = errors.get(model, MISSING)
            values = []
            cells = [NAMES[model]]
            for k in FOLDS:
                if report and str(k) in report["per_fold"]:
                    value = report["per_fold"][str(k)][group]["f1"]
                    values.append(value)
                    cells.append("%.2f" % value)
                else:
                    cells.append(MISSING if k in absent else status)
            stats = mean_std(values)
            if stats:
                mean, std = stats
                status = "%.2f ± %s" % (mean, "—" if std is None else "%.2f" % std)
            lines.append(row(cells + [status]))
    lines += ["", "Số chính là micro (cộng TP/FP/FN qua các fold đã có). Trung bình ± độ lệch chuẩn mẫu "
              "(n−1) chỉ để thấy biến thiên giữa các fold.", ""]
    return "\n".join(lines)


def make_figures(reports, directory):
    # type: (Dict[str, Optional[Report]], Path) -> None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        log.warning("Skipping figures: %s", exc)
        return

    directory.mkdir(parents=True, exist_ok=True)
    for by_fold, filename in ((True, "main_f1_by_fold.png"), (False, "main_f1_intra_inter.png")):
        fig, ax = plt.subplots(figsize=(8, 4.6))
        labels = ["Fold %d" % k for k in FOLDS] if by_fold else list(GROUPS.values())
        for i, model in enumerate(FOLD_MODELS):
            report = reports[model]
            if not report:
                continue
            label = NAMES[model]
            if by_fold:
                points = [(k - 1, report["per_fold"][str(k)]["all"]["f1"]) for k in report["folds"]]
            else:
                points = [(j, report["micro"][g]["f1"]) for j, g in enumerate(GROUPS)]
                if len(report["folds"]) < len(FOLDS):
                    label += " (folds %s)" % fold_list(report["folds"])
            ax.bar([x + (i - 1) * 0.25 for x, _ in points], [v for _, v in points],
                   width=0.24, color=COLORS[model], label=label)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_ylabel("F1 Intra+Inter (%)" if by_fold else "F1 micro (%)")
        ax.set_ylim(0, 100)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        if any(reports.values()):
            ax.legend()
        fig.tight_layout()
        fig.savefig(str(directory / filename), dpi=150)
        plt.close(fig)


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    parser = argparse.ArgumentParser(description="Generate fold and LLM subset comparison tables")
    parser.add_argument("--pred-root", default=pred_io.PREDICTIONS_DIR)
    parser.add_argument("--manifest", default="data/manifest")
    parser.add_argument("--tables-dir", type=Path, default=Path("report/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("report/figures"))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = collect(args.pred_root, args.manifest)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    for section in ("folds", "llm_subset"):
        with (args.tables_dir / ("main_%s.md" % section)).open("w", encoding="utf-8", newline="\n") as f:
            f.write(markdown(data, section))
    with (args.tables_dir / "main_numbers.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    if not args.no_figures:
        make_figures(data["folds"], args.figures_dir)
    return int(bool(data["missing"]["errors"]))


if __name__ == "__main__":
    sys.exit(main())
