"""Build shared Vanilla/CoT prompt records from the Dr.ECI rich pair JSONL."""
from __future__ import annotations
import json
from pathlib import Path

try:
    from . import vanilla, cot
except ImportError:  # Support direct script execution from this directory.
    import vanilla
    import cot

try:
    from .cot import mark_event_context
except ImportError:  # Support direct script execution from this directory.
    from cot import mark_event_context

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def load_templates(prompt_dir: Path = PROMPT_DIR) -> dict[str, str]:
    return {
        "vanilla": (prompt_dir / "vanilla.txt").read_text(encoding="utf-8").strip(),
        "cot": (prompt_dir / "cot.txt").read_text(encoding="utf-8").strip(),
    }


def build_prompt_records(pair_records, templates: dict[str, str]) -> dict[str, list[dict]]:
    result = {"vanilla": [], "cot": []}
    for row in pair_records:
        words = row.get("words", [])
        events = row.get("events", [])
        if len(events) != 2 or not all(isinstance(span, list) and span for span in events):
            raise ValueError(f"Invalid event spans for pair {row.get('pair_id')}")
        source = " ".join(words[i] for i in events[0])
        target = " ".join(words[i] for i in events[1])
        base = {
            "pair_id": row.get("pair_id"),
            "doc_id": row.get("doc_id"),
            "events_id": row.get("events_id"),
            "source": source,
            "target": target,
            "context": " ".join(words),
            "true_label": row.get("bi_causal_label"),
            "pair_type": row.get("pair_type"),
        }
        for method in templates:
            if method not in result:
                raise ValueError(f"Unsupported method template: {method}")

            if method == "vanilla":
                context = vanilla.mark_event_context(words, events)
                prompt = vanilla.build_prompt(context, source, target)
            else:
                context = cot.mark_event_context(words, events)
                prompt = cot.build_reasoning_prompt(context, source, target)

            result[method].append({
                **base,
                "context": context,
                "prompt": prompt,
            })
    return result


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Prepare shared Vanilla/CoT prompt inputs offline")
    parser.add_argument("--input", default="data/llm_subset/fold1_seed42/adapted/explorer_pairs.jsonl")
    parser.add_argument("--output", default="data/llm_subset/fold1_seed42/adapted/baseline_prompts")
    args = parser.parse_args()
    templates = load_templates()
    records = build_prompt_records(read_jsonl(Path(args.input)), templates)
    output_dir = Path(args.output)
    write_jsonl(output_dir / "vanilla_prompts.jsonl", records["vanilla"])
    write_jsonl(output_dir / "cot_prompts.jsonl", records["cot"])
    print(f"Vanilla prompts: {len(records['vanilla'])}")
    print(f"CoT prompts: {len(records['cot'])}")
    print(f"Output: {output_dir.resolve()}")

if __name__ == "__main__":
    main()
