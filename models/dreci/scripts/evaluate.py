import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)


def read_text_with_fallback(path: Path):
    """Read text as UTF-8; fallback to CP1252 for legacy Windows-encoded files."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        try:
            return raw.decode("cp1252"), "cp1252 (fallback)"
        except UnicodeDecodeError as exc:
            raise ValueError(f"Cannot decode {path}: {exc}") from exc


def load_jsonl(path: Path):
    text, encoding_used = read_text_with_fallback(path)
    data = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    print(f"Ground-truth encoding: {encoding_used}")
    return data


def make_item_id(item):
    """Use the project's pair identity: doc_id::event1_id::event2_id."""
    events_id = item.get("events_id")
    if not isinstance(events_id, (list, tuple)) or len(events_id) != 2:
        events_id = [item.get("e1"), item.get("e2")]
    if not all(isinstance(event_id, str) and event_id for event_id in events_id):
        return None

    doc_id = item.get("doc_id")
    if doc_id:
        return f"{doc_id}::{events_id[0]}::{events_id[1]}"
    # Legacy records without doc_id retain the old identity format.
    return "|".join(events_id)



def get_label(item):
    label = item.get("bi_causal_label", item.get("label"))
    if label is None:
        raise ValueError("Ground-truth record missing bi_causal_label/label")
    label = int(label)
    if label not in (0, 1):
        raise ValueError(f"Invalid binary ground-truth label: {label}")
    return label



parser = argparse.ArgumentParser(description="Evaluate Dr.ECI predictions")
parser.add_argument("--ground-truth", required=True, help="Path to ground-truth JSONL file")
parser.add_argument("--predictions", required=True, help="Path to prediction CSV file")
parser.add_argument(
    "--stage-status",
    required=True,
    help="JSONL trạng thái theo pair_id, được tạo từ đối soát pipeline",
)
args = parser.parse_args()

json_path = Path(args.ground_truth)
pred_path = Path(args.predictions)

# 1. LOAD GROUND TRUTH
data = load_jsonl(json_path)
ground_truth = []
for line_no, item in enumerate(data, start=1):
    item_id = make_item_id(item)
    if item_id is None:
        print(f"WARNING: Skipping ground-truth record {line_no}: invalid events_id/e1/e2")
        continue
    pair_type = item.get("pair_type", item.get("type", "unknown"))
    ground_truth.append({
        "item_id": item_id,
        "true_label": get_label(item),
        "type": str(pair_type).lower(),
    })

gt_df = pd.DataFrame(ground_truth)
if gt_df.empty:
    raise ValueError("No valid ground-truth records loaded")
if gt_df["item_id"].duplicated().any():
    duplicate_ids = gt_df.loc[gt_df["item_id"].duplicated(keep=False), "item_id"].tolist()
    raise ValueError(f"Duplicate ground-truth item_id(s): {duplicate_ids}")


# 2. LOAD PREDICTIONS
pred_df = pd.read_csv(pred_path)
required_columns = {"item_id", "predicted_label"}
missing_columns = required_columns - set(pred_df.columns)
if missing_columns:
    raise ValueError(f"Prediction CSV missing required columns: {sorted(missing_columns)}")
pred_df = pred_df[["item_id", "predicted_label"]].copy()
pred_df["item_id"] = pred_df["item_id"].astype(str).str.strip()
pred_df["predicted_label"] = pd.to_numeric(pred_df["predicted_label"], errors="coerce")
invalid_pred = pred_df["predicted_label"].isna() | ~pred_df["predicted_label"].isin([0, 1])
if invalid_pred.any():
    raise ValueError(f"Predictions contain {int(invalid_pred.sum())} invalid/missing labels (expected 0/1)")
pred_df["predicted_label"] = pred_df["predicted_label"].astype(int)
if pred_df["item_id"].duplicated().any():
    duplicate_ids = pred_df.loc[pred_df["item_id"].duplicated(keep=False), "item_id"].tolist()
    raise ValueError(f"Duplicate prediction item_id(s): {duplicate_ids}")

# 3. MATCH PREDICTIONS AND REPORT COVERAGE
matched_ids = set(gt_df["item_id"]) & set(pred_df["item_id"])
extra_ids = set(pred_df["item_id"]) - set(gt_df["item_id"])

df = gt_df.merge(pred_df, on="item_id", how="left")
missing_mask = df["predicted_label"].isna()
missing_count = int(missing_mask.sum())
missing_ids = df.loc[missing_mask, ["item_id", "type"]].copy()

# Preserve previous policy: only Choose-rejected pairs are treated as negative (0);
# missing predictions for selected or failed pairs raise an error listing retry IDs.
import importlib.util as _importlib_util

_merge_spec = _importlib_util.spec_from_file_location(
    "dreci_merge_reasoner",
    Path(__file__).resolve().parent / "merge_reasoner.py",
)
_merge_mod = _importlib_util.module_from_spec(_merge_spec)
_merge_spec.loader.exec_module(_merge_mod)

stage_status_path = Path(args.stage_status)
stage_status_rows = load_jsonl(stage_status_path)
status_by_id = {
    row["pair_id"]: row
    for row in stage_status_rows
    if row.get("pair_id")
}
pred_by_id = dict(zip(pred_df["item_id"], pred_df["predicted_label"]))
resolved_preds, choose_rejected_ids = _merge_mod.reconcile_stage_predictions(
    df["item_id"].tolist(),
    pred_by_id,
    status_by_id,
)

df["predicted_label"] = df["item_id"].map(resolved_preds).astype(int)
eval_df = df.copy()
y_true = eval_df["true_label"]
y_pred = eval_df["predicted_label"]


def evaluate(y_true, y_pred, name="Overall"):
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"\n===== {name} =====")
    print(f"Samples   : {len(y_true)}")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1       : {f1:.4f}")
    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("               No (0)  Yes (1)")
    print(f"Actual No (0)   {cm[0, 0]:>5}    {cm[0, 1]:>5}")
    print(f"Actual Yes (1)  {cm[1, 0]:>5}    {cm[1, 1]:>5}")
    return {
        "Dataset": name,
        "N": len(y_true),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


# 4. EVALUATION
results = [evaluate(y_true, y_pred, name="Overall")]
for dataset_type in ["intra", "inter"]:
    subset = eval_df[eval_df["type"] == dataset_type]
    if not subset.empty:
        results.append(evaluate(subset["true_label"], subset["predicted_label"], name=dataset_type.upper()))

results_df = pd.DataFrame(results)
print("\n\n===== SUMMARY =====")
print(results_df.round(4).to_string(index=False))

# 5. DATA CHECKS
print("\n===== DATA CHECK =====")
print(f"Ground truth samples : {len(gt_df)}")
print(f"Prediction rows      : {len(pred_df)}")
print(f"Matched predictions  : {len(matched_ids)}")
print(f"Missing predictions  : {missing_count} (treated as 0 for scoring)")
print(f"Extra predictions    : {len(extra_ids)} (not in ground truth; excluded from scoring)")
print(f"Samples evaluated    : {len(eval_df)}")
if missing_count:
    print("\nMissing sample IDs:")
    print(missing_ids.to_string(index=False))
if extra_ids:
    print("\nExtra prediction IDs:")
    print("\n".join(sorted(extra_ids)))
else:
    print("No extra predictions.")
