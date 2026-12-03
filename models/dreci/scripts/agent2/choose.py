
import importlib.util
import json
import re
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[4]
INPUT_FILE = PROJECT_ROOT / "output" / "explorer_ds.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "output" / "explorer_choose.jsonl"
STATUS_FILE = PROJECT_ROOT / "output" / "stage_status.jsonl"

PAIR_IDENTITY_PATH = Path(__file__).resolve().parents[1] / "utils" / "pair_identity.py"
_spec = importlib.util.spec_from_file_location("dreci_choose_pair_identity", PAIR_IDENTITY_PATH)
_pair_id_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pair_id_mod)
get_pair_id = _pair_id_mod.get_pair_id

PROMPT_FIELDS = (
    "causation_ans",
    "causal_ans",
    "causality_ans",
)


# Match JSON answers, including answers inside Markdown code fences
ANSWER_PATTERN = re.compile(
    r'(?:\{\s*"Answer"\s*:\s*"|\bAnswer\s*:\s*\**\s*"?)(Yes|No)\b',
    re.IGNORECASE
)


def extract_answer(text):
    """
    Extract the final Yes/No answer from an LLM response.

    Returns:
        "Yes", "No", or None if no valid answer is found.
    """
    if not isinstance(text, str):
        return None

    matches = ANSWER_PATTERN.findall(text)

    if not matches:
        return None

    # Use the last matching answer in the response
    return matches[-1].capitalize()


def classify_choose_item(data):
    """Classify one Explorer record into CHOOSE_SELECTED, CHOOSE_REJECTED, or EXPLORER_UNPARSED."""
    answers = [extract_answer(data.get(field)) for field in PROMPT_FIELDS]
    item_unparsed = sum(answer is None for answer in answers)
    q = sum(answer == "Yes" for answer in answers)
    if q >= 1:
        status = "CHOOSE_SELECTED"
    elif item_unparsed > 0:
        status = "EXPLORER_UNPARSED"
    else:
        status = "CHOOSE_REJECTED"
    try:
        pair_id = data.get("pair_id") or get_pair_id(data)
    except ValueError:
        pair_id = None
    return status, q, item_unparsed, pair_id


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    selected = 0
    correct = 0
    actual_positive = 0
    unparsed = 0

    with INPUT_FILE.open("r", encoding="utf-8") as infile, \
         OUTPUT_FILE.open("w", encoding="utf-8") as outfile, \
         STATUS_FILE.open("w", encoding="utf-8") as statusfile:

        for line_number, line in enumerate(infile, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            total += 1
            status, q, item_unparsed, pair_id = classify_choose_item(data)
            unparsed += item_unparsed

            label = data.get("bi_causal_label")

            if label == 1:
                actual_positive += 1

            statusfile.write(
                json.dumps(
                    {
                        "pair_id": pair_id,
                        "status": status,
                        "q": q,
                        "unparsed": item_unparsed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

            # Choose condition: q >= 1
            if status == "CHOOSE_SELECTED":
                selected += 1

                if label == 1:
                    correct += 1

                outfile.write(
                    json.dumps(data, ensure_ascii=False) + "\n"
                )

    precision = correct / selected if selected else 0
    recall = correct / actual_positive if actual_positive else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print("========== CHOOSE RESULTS ==========")
    print(f"Total samples:       {total}")
    print(f"Selected samples:    {selected}")
    print(f"Actual positives:    {actual_positive}")
    print(f"Correct positives:   {correct}")
    print(f"Unparsed answers:    {unparsed}")
    print(f"Precision:           {precision:.4f}")
    print(f"Recall:              {recall:.4f}")
    print(f"F1:                  {f1:.4f}")
    print(f"Output:              {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
