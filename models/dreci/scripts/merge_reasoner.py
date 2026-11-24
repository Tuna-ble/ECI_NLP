import argparse
import json
import re
import csv
from pathlib import Path

# Dr.ECI Reasoner rules observed in reasoner_ds.jsonl
RULES = [f"Rule {i}" for i in range(1, 9)]
OUTPUT_COLUMNS = ["item_id", "true_label", *RULES, "predicted_label"]



SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(SCRIPT_DIR))
from utils.pair_identity import get_pair_id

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
    results = {rule: "No" for rule in RULES}
    objects = [obj for obj in extract_json_objects(reasoner_ans) if "Rules" in obj]
    if not objects:
        return results
    rules_value = objects[-1].get("Rules")
    if isinstance(rules_value, str):
        rules_value = [rules_value]
    if not isinstance(rules_value, list):
        return results
    for rule in rules_value:
        rule = str(rule).strip()
        if rule in results:
            results[rule] = "Yes"
    return results


def process_item(item):
    rules = extract_rules(item.get("reasoner_ans", ""))
    true_label = item.get("bi_causal_label")
    if true_label is not None:
        try:
            true_label = int(true_label)
        except (ValueError, TypeError):
            true_label = None

    predicted_label = int(any(value == "Yes" for value in rules.values()))
    item_id = get_pair_id(item)

    result = {"item_id": item_id, "true_label": true_label}
    for rule in RULES:
        result[rule] = rules[rule]
    result["predicted_label"] = predicted_label
    return result


def main():
    args = parse_args()
    data_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    input_files = sorted(data_dir.rglob("reasoner_ds.jsonl"))
    if not input_files:
        print(f"No reasoner_ds.jsonl files found in {data_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "all_reasoner_extracted.csv"
    output_jsonl_file = output_dir / "all_reasoner_extracted.jsonl"
    all_rows = []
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
                    print(f"[ERROR] {input_file}, line {line_number}: {exc}")
        print(f"{input_file.parent.name}: {file_count} predictions")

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
