import re
import json
from pathlib import Path


# Project root: ECI_NLP
PROJECT_ROOT = Path(__file__).resolve().parents[4]

INPUT_FILE = PROJECT_ROOT / "output" / "mediator_ds.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "output" / "get_mediator.jsonl"

# MARKER = "Answer to subquestion 4:"


def load_json_lines(file_path):
    """Load data from a JSONL file."""
    data = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

    return data

def extract_mediator_ans_formal(mediator_ans):
    """Return the last {"Mediator": [...]} as a JSON string, or None if unparsable."""
    if not isinstance(mediator_ans, str):
        return None

    decoder = json.JSONDecoder()
    found = None

    for m in re.finditer(r"\{", mediator_ans):
        try:
            obj, _ = decoder.raw_decode(mediator_ans[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("Mediator"), list):
            found = obj["Mediator"]

    if found is None:
        return None

    entities = [str(x).strip() for x in found if str(x).strip()]
    return json.dumps(entities, ensure_ascii=False) if entities else "None"



def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = load_json_lines(INPUT_FILE)

    extracted_count = 0
    missing_count = 0

    for item in data:
        mediator_ans = item.get("mediator_ans", "")

        mediator_ans_formal = extract_mediator_ans_formal(
            mediator_ans
        )

        item["mediator_ans_formal"] = mediator_ans_formal

        if mediator_ans_formal is None:
            missing_count += 1
        else:
            extracted_count += 1

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for item in data:
            json.dump(item, file, ensure_ascii=False)
            file.write("\n")

    print("========== GET MEDIATOR SUMMARY ==========")
    print(f"Input samples:       {len(data)}")
    print(f"Extracted answers:   {extracted_count}")
    print(f"Missing answers:     {missing_count}")
    print(f"Output:              {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
