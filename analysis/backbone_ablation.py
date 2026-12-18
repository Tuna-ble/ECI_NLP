"""Generate the encoder and method comparisons with paired document bootstrap CIs.

    python -m analysis.backbone_ablation
"""
import argparse
import json
import logging
import random
from pathlib import Path

from analysis.make_main_tables import GROUPS, mean_std, row
from analysis.make_resource_table import load_card
from common import pred_io
from eval import eval as ev
from eval.validate_predictions import Manifest

log = logging.getLogger(__name__)
FOLDS = list(range(1, pred_io.N_FOLDS + 1))
TRAINED = {
    "ilif": ("bert-base-uncased", "iLIF"),
    "ilif_roberta": ("roberta-base", "iLIF"),
    "roberta_base": ("roberta-base", "Phân loại cặp"),
    "diffusECI": ("roberta-base", "DiffusECI-base"),
}
LLM_CARDS = {"dreci": "dreci_llm_subset.yaml", "vanilla_llm": "vanilla_llm_subset.yaml",
             "cot_llm": "cot_llm_subset.yaml"}
EFFECTS = [
    ("Đổi encoder trong iLIF", "ilif_roberta", "ilif"),
    ("Đổi phương pháp trên roberta-base", "roberta_base", "ilif_roberta"),
    ("Đổi phương pháp trên roberta-base", "diffusECI", "ilif_roberta"),
    ("Bật diffusion", "diffusECI", "roberta_base"),
    ("Chênh lệch ban đầu", "roberta_base", "ilif"),
    ("Chênh lệch ban đầu", "diffusECI", "ilif"),
]
LLM_EFFECTS = [("Vanilla", "vanilla_llm", "dreci"), ("CoT", "cot_llm", "dreci")]


def document_counts(manifest, split, path):
    """Keep every test document, including those with no pairs, in a stable order."""
    predictions = {pred_io.pair_key(r): r["pred"] for _, r in pred_io.read_jsonl(path)}
    counts = {g: [] for g in GROUPS}
    for doc in sorted(manifest.test_docs(split)):
        by_type = {g: [0, 0, 0] for g in pred_io.PAIR_TYPES}
        for key in manifest.docs_pairs.get(doc, []):
            pair = manifest.pairs[key]
            pred, gold = predictions.get(key, 0), pair["label"]
            group = by_type[pair["pair_type"]]
            group[0] += pred * gold
            group[1] += pred * (1 - gold)
            group[2] += (1 - pred) * gold
        for g, values in by_type.items():
            counts[g].append(tuple(values))
        counts["all"].append(tuple(map(sum, zip(*by_type.values()))))
    return counts


def check_counts(counts, expected, context):
    for g, docs in counts.items():
        totals = tuple(map(sum, zip(*docs)))
        ref = expected[g]
        if totals != (ref["tp"], ref["fp"], ref["fn"]):
            raise AssertionError("%s %s: document counts disagree with eval.eval" % (context, g))
        scores = tuple(round(x * 100, 2) for x in ev.prf(*totals))
        if scores != (ref["p"], ref["r"], ref["f1"]):
            raise AssertionError("%s %s: P/R/F1 disagree with eval.eval" % (context, g))


def score_models(pred_root, manifest, models, splits):
    reports, pooled = {}, {}
    for model in models:
        report = ev.evaluate(str(pred_root / model), str(manifest.dir), splits)
        reports[model] = report
        pooled[model] = {g: [] for g in GROUPS}
        for split in splits:
            path = pred_io.prediction_path(model, split, pred_root)
            counts = document_counts(manifest, split, path)
            check_counts(counts, report["per_fold"][str(split)], path)
            for g in GROUPS:
                pooled[model][g].extend(counts[g])
        check_counts(pooled[model], report["micro"], model)
    return reports, pooled


def f1(metrics):
    """Use unrounded percentages for differences, fold wins and ratios."""
    return 100 * ev.prf(metrics["tp"], metrics["fp"], metrics["fn"])[2]


def resampled_f1(docs, indices):
    tp = fp = fn = 0
    for i in indices:
        t, p, n = docs[i]
        tp += t
        fp += p
        fn += n
    return 100 * ev.prf(tp, fp, fn)[2]


def percentile(ordered, fraction):
    """Linearly interpolate between adjacent order statistics."""
    position = fraction * (len(ordered) - 1)
    i = int(position)
    return ordered[i] + (position - i) * (ordered[min(i + 1, len(ordered) - 1)] - ordered[i])


def comparisons(reports, pooled, effects, n_boot, seed):
    """Draw one document index vector per replicate, shared across models and groups."""
    rng = random.Random(seed)
    models = sorted({model for _, a, b in effects for model in (a, b)})
    size = len(pooled[models[0]]["all"])
    samples = {(a, b, g): [] for _, a, b in effects for g in GROUPS}
    for _ in range(n_boot):
        indices = rng.choices(range(size), k=size)
        for g in GROUPS:
            scores = {m: resampled_f1(pooled[m][g], indices) for m in models}
            for _, a, b in effects:
                samples[a, b, g].append(scores[a] - scores[b])

    results = []
    for label, a, b in effects:
        left, right = reports[a], reports[b]
        result = {"effect": label, "left": a, "right": b}
        for g in GROUPS:
            ordered = sorted(samples[a, b, g])
            result[g] = {"delta": f1(left["micro"][g]) - f1(right["micro"][g]),
                         "ci95": [percentile(ordered, q) for q in (0.025, 0.975)]}
            if left["split"] == "folds":
                result[g]["positive_folds"] = sum(
                    f1(fold[g]) > f1(right["per_fold"][k][g]) for k, fold in left["per_fold"].items())
        results.append(result)
    return results


def dev_scores(runs, model):
    scores = {}
    for k in FOLDS:
        path = runs / ("%s_fold%d.yaml" % (model, k))
        value = load_card(path).get("best_dev_f1")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError("%s: expected best_dev_f1 in [0, 1]" % path)
        scores[str(k)] = value * 100
    return scores


def llm_backbone(runs, model):
    path = runs / LLM_CARDS[model]
    if not path.is_file():
        path = runs / (model + "_llm_subset.yaml")
    card = load_card(path) if path.is_file() else {}
    llm = card.get("llm")
    api_model = llm.get("api_model") if isinstance(llm, dict) else None
    return api_model if isinstance(api_model, str) and api_model.strip() else "TODO(verify)"


def collect(args):
    manifest = Manifest(args.manifest)
    docs = [doc for k in FOLDS for doc in manifest.test_docs(k)]
    subset_docs = manifest.test_docs(pred_io.LLM_SUBSET)
    if len(set(docs)) != len(docs) or len(set(subset_docs)) != len(subset_docs):
        raise ValueError("duplicate test document in pooled folds or llm_subset")
    folds, pooled = score_models(args.pred_root, manifest, TRAINED, FOLDS)
    subset, subset_counts = score_models(args.pred_root, manifest, list(TRAINED) + list(LLM_CARDS),
                                         [pred_io.LLM_SUBSET])
    for model, report in folds.items():
        report["backbone"], report["method"] = TRAINED[model]
        values = [fold["all"]["f1"] for fold in report["per_fold"].values()]
        report["fold_mean"], report["fold_sample_std"] = mean_std(values)
        if model in ("ilif", "ilif_roberta"):
            report["dev_f1"] = dev_scores(args.runs, model)
    for model, report in subset.items():
        report["backbone"] = TRAINED[model][0] if model in TRAINED else llm_backbone(args.runs, model)

    data = {
        "bootstrap": {"n_boot": args.n_boot, "seed": args.seed, "unit": "document",
                      "percentiles": [2.5, 97.5], "interpolation": "linear"},
        "n_docs": len(docs), "n_subset_docs": len(subset_docs),
        "folds": folds, "llm_subset": subset,
        "comparisons": comparisons(folds, pooled, EFFECTS, args.n_boot, args.seed),
        "llm_comparisons": comparisons(subset, subset_counts, LLM_EFFECTS, args.n_boot, args.seed),
    }
    scores = {m: f1(r["micro"]["all"]) for m, r in folds.items()}
    gap = scores["roberta_base"] - scores["ilif"]
    if gap:
        data["encoder_share"] = (scores["ilif_roberta"] - scores["ilif"]) / gap
    return data


def number(value):
    return ("%.2f" % value).replace(".", ",")


def header(columns):
    return [row(columns), row(["---"] * len(columns))]


def prf_cells(report):
    return [" / ".join(number(report["micro"][g][key]) for key in ("p", "r", "f1")) for g in GROUPS]


def comparison_table(results, show_folds):
    columns = ["Thành phần", "Hiệu F1"] + list(GROUPS.values())
    if show_folds:
        columns.append("Số fold có ΔF1 > 0 (Intra+Inter)")
    lines = header(columns)
    for result in results:
        cells = [result["effect"], "`%s` − `%s`" % (result["left"], result["right"])]
        for g in GROUPS:
            low, high = result[g]["ci95"]
            cells.append("%s [%s; %s]" % (number(result[g]["delta"]), number(low), number(high)))
        if show_folds:
            cells.append("%d/%d" % (result["all"]["positive_folds"], len(FOLDS)))
        lines.append(row(cells))
    return lines


def markdown(data):
    folds = data["folds"]
    subset = data["llm_subset"]
    boot = data["bootstrap"]
    metrics = [g + " P/R/F1" for g in GROUPS.values()]
    lines = ["# Phân rã chênh lệch F1 theo encoder và phương pháp", "",
             "## Bảng A. Kết quả micro trên %d tài liệu test của 5 fold (%%)" % data["n_docs"], ""]
    lines += header(["Hệ thống", "Encoder", "Phương pháp"] + metrics + ["F1 TB ± ĐLC theo fold (Intra+Inter)"])
    for model, report in folds.items():
        summary = "%s ± %s" % (number(report["fold_mean"]), number(report["fold_sample_std"]))
        lines.append(row(["`%s`" % model, report["backbone"], report["method"]] + prf_cells(report) + [summary]))

    lines += ["", "## Bảng B. F1 Intra+Inter theo fold (%)", ""]
    lines += header(["Hệ thống", "Tập đánh giá"] + ["Fold %d" % k for k in FOLDS])
    for model, report in folds.items():
        lines.append(row(["`%s`" % model, "Test"] + [number(report["per_fold"][str(k)]["all"]["f1"]) for k in FOLDS]))
    for model, report in folds.items():
        if "dev_f1" in report:
            lines.append(row(["`%s`" % model, "Dev tại epoch được chọn"] + [number(v) for v in report["dev_f1"].values()]))

    lines += ["", "## Bảng C. Chênh lệch F1 micro trên 5 fold (điểm phần trăm) và khoảng tin cậy 95%", ""]
    lines += comparison_table(data["comparisons"], True)
    if "encoder_share" in data:
        lines += ["", "Tỷ lệ chênh lệch F1 Intra+Inter ứng với bước đổi encoder "
                  "`(ilif_roberta − ilif) / (roberta_base − ilif)` = **%s%%**." % number(100 * data["encoder_share"])]

    lines += ["", "## Bảng D. Kết quả micro trên `llm_subset` (test fold %d, %d tài liệu, %%)" %
              (subset["dreci"]["folds"][0], data["n_subset_docs"]), ""]
    lines += header(["Hệ thống", "Backbone"] + metrics)
    for model, report in subset.items():
        lines.append(row(["`%s`" % model, report["backbone"]] + prf_cells(report)))
    lines += ["", "Chênh lệch F1 micro so với `dreci` (điểm phần trăm) và khoảng tin cậy 95% trên cùng tập con.", ""]
    lines += comparison_table(data["llm_comparisons"], False)
    lines += ["", "## Cách đọc", "",
              "- ĐLC là độ lệch chuẩn mẫu giữa 5 fold. Chênh lệch và tỷ lệ được tính từ F1 chưa làm tròn.",
              "- Bootstrap ghép cặp lấy mẫu có hoàn lại theo tài liệu, dùng cùng mẫu cho hai hệ thống "
              "(%d lần, seed %d). Khoảng tin cậy lấy theo phân vị 2,5%% và 97,5%%." % (boot["n_boot"], boot["seed"]),
              "- Khoảng tin cậy phản ánh biến thiên do lấy mẫu test, không đo biến thiên giữa các seed "
              "huấn luyện. Mỗi cấu hình chỉ dùng một seed.",
              "- `ilif_roberta` thay encoder và tokenizer, giữ nguyên `t_lr = 2e-5` của iLIF.",
              "- Tạo lại các số liệu bằng `python -m analysis.backbone_ablation --n-boot %d --seed %d`." %
              (boot["n_boot"], boot["seed"]), ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-root", type=Path, default=Path("predictions"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("report/tables/backbone_ablation.md"))
    parser.add_argument("--json", type=Path, default=Path("report/tables/backbone_ablation.json"))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.n_boot < 1:
        parser.error("--n-boot must be positive")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        data = collect(args)
        for path, content in [(args.out, markdown(data)), (args.json, json.dumps(data, ensure_ascii=False, indent=2) + "\n")]:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
            log.info("wrote %s", path)
    except (ev.EvalError, OSError, ValueError, KeyError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
