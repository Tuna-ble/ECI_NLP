import pandas as pd
import json
import argparse
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =========================
# 1. LOAD GROUND TRUTH
# =========================


parser = argparse.ArgumentParser(description="Evaluate Dr.ECI predictions")

parser.add_argument(
    "--ground-truth",
    required=True,
    help="Path to ground-truth JSONL file"
)

parser.add_argument(
    "--predictions",
    required=True,
    help="Path to prediction CSV file"
)

args = parser.parse_args()

json_path = args.ground_truth
pred_path = args.predictions
# File JSON chứa mỗi dòng là một object JSON
data = []

with open(json_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            data.append(json.loads(line))

ground_truth = []

for item in data:
    sample = item.get("sample", {})
    events_id = item.get("events_id", [])

    if len(events_id) != 2:
        continue

    item_id = "|".join(events_id)

    ground_truth.append({
        "item_id": item_id,
        "true_label": int(item["bi_causal_label"]),
        "type": sample.get("type", "unknown")
    })

gt_df = pd.DataFrame(ground_truth)

# =========================
# 2. LOAD PREDICTIONS
# =========================

pred_df = pd.read_csv(pred_path)

# Chỉ giữ thông tin cần thiết
pred_df = pred_df[["item_id", "predicted_label"]].copy()

pred_df["predicted_label"] = pd.to_numeric(
    pred_df["predicted_label"], errors="coerce"
)

# =========================
# 3. MATCH PREDICTIONS
# =========================

df = gt_df.merge(
    pred_df,
    on="item_id",
    how="left"
)

# Identify missing predictions before filling them
missing_mask = df["predicted_label"].isna()
missing = missing_mask.sum()
missing_ids = df.loc[missing_mask, ["item_id", "type"]].copy()

# Missing predictions are treated as No (0)
df["predicted_label"] = df["predicted_label"].fillna(0).astype(int)
# Đánh giá toàn bộ ground truth, không loại bỏ mẫu bị thiếu
eval_df = df.copy()

y_true = eval_df["true_label"]
y_pred = eval_df["predicted_label"]

# =========================
# 4. EVALUATION FUNCTION
# =========================

def evaluate(y_true, y_pred, name="Overall"):

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    accuracy = accuracy_score(y_true, y_pred)

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    print(f"\n===== {name} =====")
    print(f"Samples   : {len(y_true)}")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1       : {f1:.4f}")

    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("               No (0)  Yes (1)")
    print(f"Actual No (0)   {cm[0,0]:>5}    {cm[0,1]:>5}")
    print(f"Actual Yes (1)  {cm[1,0]:>5}    {cm[1,1]:>5}")

    return {
        "Dataset": name,
        "N": len(y_true),
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }

# =========================
# 5. OVERALL SCORE
# =========================

results = []

results.append(
    evaluate(
        y_true,
        y_pred,
        name="Overall"
    )
)

# =========================
# 6. INTRA / INTER SCORE
# =========================

for dataset_type in ["intra", "inter"]:

    subset = eval_df[eval_df["type"] == dataset_type]

    if len(subset) > 0:

        results.append(
            evaluate(
                subset["true_label"],
                subset["predicted_label"],
                name=dataset_type.upper()
            )
        )

# =========================
# 7. SUMMARY TABLE
# =========================

results_df = pd.DataFrame(results)

print("\n\n===== SUMMARY =====")
print(results_df.round(4).to_string(index=False))

# =========================
# 8. CHECK MISSING PREDICTIONS
# =========================

print("\n===== DATA CHECK =====")
print(f"Ground truth samples : {len(gt_df)}")
print(f"Predictions found   : {len(pred_df)}")
print(f"Samples evaluated  : {len(eval_df)}")
print(f"Explorer skipped  : {missing}")

# Những sample chưa có prediction
# Samples without predictions
if missing > 0:
    print("\nMissing sample IDs:")
    print(missing_ids.to_string(index=False))
else:
    print("No missing predictions.")