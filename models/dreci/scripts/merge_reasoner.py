import argparse
import json
import re
import csv
from pathlib import Path

# Dr.ECI Reasoner rules observed in reasoner_ds.jsonl
RULES = [f"Rule {i}" for i in range(1, 9)]
OUTPUT_COLUMNS = ["item_id", "true_label", *RULES, "predicted_label"]



SCRIPT_DIR = Path(__file__).resolve().parent
PAIR_IDENTITY_PATH = SCRIPT_DIR / "utils" / "pair_identity.py"

import importlib.util

spec = importlib.util.spec_from_file_location(
    "dreci_pair_identity",
    PAIR_IDENTITY_PATH
)
pair_identity_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pair_identity_module)

get_pair_id = pair_identity_module.get_pair_id

def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge Reasoner JSONL batch outputs into one CSV."
    )
    parser.add_argument("--input-dir", required=True, help="Directory containing selected run folders")
    parser.add_argument("--output-dir", required=True, help="Directory to save merged CSV")
    return parser.parse_args()


def extract_json_objects(text):
    if not text:
        return []
    objects = []
    blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = blocks if blocks else [text]
    decoder = json.JSONDecoder()
    for candidate in candidates:
        for match in re.finditer(r"\{", candidate):
            try:
                obj, _ = decoder.raw_decode(candidate[match.start():])
                if isinstance(obj, dict):
                    objects.append(obj)
            except json.JSONDecodeError:
                continue
    return objects


def extract_rules(reasoner_ans):
    objects = [
        obj for obj in extract_json_objects(reasoner_ans)
        if "Rules" in obj
    ]
    if not objects:
        raise ValueError("Reasoner answer has no parseable Rules field")

    rules_value = objects[-1]["Rules"]
    if isinstance(rules_value, str):
        rules_value = [rules_value]
    if not isinstance(rules_value, list):
        raise ValueError("Reasoner Rules field must be a list or string")

    results = {rule: "No" for rule in RULES}
    for rule in rules_value:
        rule = str(rule).strip()
        if rule not in results:
            raise ValueError(f"Unknown Reasoner rule: {rule}")
        results[rule] = "Yes"

    return results


def process_item(item):
    item_id = get_pair_id(item)
    try:
        rules = extract_rules(item.get("reasoner_ans", ""))
    except ValueError as exc:
        raise ValueError(f"{item_id}: {exc}") from exc

    true_label = item.get("bi_causal_label")
    if true_label is not None:
        try:
            true_label = int(true_label)
        except (ValueError, TypeError):
            true_label = None

    predicted_label = int(any(value == "Yes" for value in rules.values()))

    result = {"item_id": item_id, "true_label": true_label}
    result.update(rules)
    result["predicted_label"] = predicted_label
    return result


def find_reasoner_files(data_dir):
    """Return reasoner_ds.jsonl files under data_dir, skipping archived previous_outputs_* dirs."""
    return sorted(
        path
        for path in Path(data_dir).rglob("reasoner_ds.jsonl")
        if not any(part.startswith("previous_outputs_") for part in path.parts)
    )


def reconcile_stage_predictions(gt_ids, pred_by_id, stage_status_by_id):
    """Reconcile Reasoner predictions with per-pair stage status.

    Pairs legitimately rejected by Choose (status == 'CHOOSE_REJECTED') receive
    prediction 0. Any missing pair that was selected, unparsed, or has no status
    raises ValueError listing the IDs that require retry.
    """
    resolved = {}
    choose_rejected_ids = []
    retry_ids = []
    for item_id in gt_ids:
        if item_id in pred_by_id:
            resolved[item_id] = int(pred_by_id[item_id])
            continue
        status = (stage_status_by_id.get(item_id) or {}).get("status")
        if status == "CHOOSE_REJECTED":
            resolved[item_id] = 0
            choose_rejected_ids.append(item_id)
        else:
            retry_ids.append(item_id)
    if retry_ids:
        raise ValueError(
            "Missing/failed predictions for selected or unclassified IDs; "
            "retry required: " + ", ".join(sorted(retry_ids))
        )
    return resolved, choose_rejected_ids


def main():
    args = parse_args()
    data_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    input_files = find_reasoner_files(data_dir)
    if not input_files:
        print(f"No reasoner_ds.jsonl files found in {data_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "all_reasoner_extracted.csv"
    output_jsonl_file = output_dir / "all_reasoner_extracted.jsonl"
    all_rows = []
    merge_errors = []
    print(f"Found {len(input_files)} run files.")

    for input_file in input_files:
        file_count = 0
        with input_file.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    result = process_item(item)
                    all_rows.append(result)
                    file_count += 1
                except Exception as exc:
                    merge_errors.append(f"{input_file}, line {line_number}: {exc}")
        print(f"{input_file.parent.name}: {file_count} predictions")

    if merge_errors:
        raise RuntimeError(
            "Reasoner outputs contain invalid records; retry these IDs:\n"
            + "\n".join(merge_errors)
        )

    if not all_rows:
        print("No predictions to merge.")
        return

    with output_file.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    with output_jsonl_file.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("\n========== MERGE COMPLETED ==========")
    print(f"Total predictions: {len(all_rows)}")
    print(f"CSV Output: {output_file.resolve()}")
    print(f"JSONL Output: {output_jsonl_file.resolve()}")


if __name__ == "__main__":
    main()
