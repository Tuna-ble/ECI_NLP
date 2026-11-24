
import json
import os
import sys
import time
import importlib.util
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

UPSTREAM_AGENT3 = (
    PROJECT_ROOT
    / "models"
    / "dreci"
    / "scripts"
    / "agent3"
)

INPUT_FILE = PROJECT_ROOT / "output" / "get_mediator.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "output" / "reasoner_ds.jsonl"


# 0 means process all samples
SAMPLE_LIMIT = int(os.getenv("REASONER_LIMIT", "10"))

# Original author's generation parameters
MAX_TOKENS = 8192
TEMPERATURE = 0
TOP_P = 0.7


# ============================================================
# 2. LOAD ENVIRONMENT
# ============================================================

load_dotenv(PROJECT_ROOT / ".env")

provider = os.getenv("LLM_PROVIDER")
model_name = os.getenv("LLM_MODEL_NAME")
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")

if not api_key:
    raise ValueError("Missing LLM_API_KEY in .env")

if not model_name:
    raise ValueError("Missing LLM_MODEL_NAME in .env")

client = OpenAI(
    api_key=api_key,
    base_url=base_url or None
)


# ============================================================
# 3. LOAD ORIGINAL AGENT 3 PROMPT
# ============================================================

def load_original_prompt():
    prompt_path = UPSTREAM_AGENT3 / "prompt_resoner.py"

    if not prompt_path.exists():
        raise FileNotFoundError(
            f"Original Agent 3 prompt not found: {prompt_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "dreci_agent3_original_prompt",
        prompt_path
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Cannot load prompt module: {prompt_path}"
        )

    prompt_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = prompt_module
    spec.loader.exec_module(prompt_module)

    return prompt_module


prompt = load_original_prompt()


# ============================================================
# 4. INITIALIZE CACHE
# ============================================================

# Reuse the shared LLM cache implementation
sys.path.insert(0, str(PROJECT_ROOT))

from common.llm_cache import LLMCache

cache = LLMCache()


# ============================================================
# 5. STATISTICS
# ============================================================

stats = {
    "api_calls": 0,
    "cache_hits": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "failed_samples": 0
}


# ============================================================
# 6. LLM CALL
# ============================================================

def gpt(messages):
    params = {
        "provider": provider,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P
    }

    def api_call():
        stats["api_calls"] += 1

        return client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P
        )

    result, cache_hit, usage = cache.cached_call(
        model_name,
        messages,
        params,
        api_call
    )

    if cache_hit:
        stats["cache_hits"] += 1
    else:
        stats["input_tokens"] += usage.get("input_tokens", 0)
        stats["output_tokens"] += usage.get("output_tokens", 0)

    return result["content"]


# ============================================================
# 7. LOAD INPUT DATA
# ============================================================

def load_json_lines(file_path):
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


# ============================================================
# 8. PREPARE REASONER INPUT
# ============================================================

def generate_cot_text(item):
    words = item.get("words", [])
    events = item.get("events", [])

    if len(events) < 2:
        raise ValueError("Sample must contain two events")

    source_indices = events[0]
    target_indices = events[1]

    if not source_indices or not target_indices:
        raise ValueError("Source or target event is empty")

    if any(i < 0 or i >= len(words) for i in source_indices):
        raise ValueError("Invalid source event indices")

    if any(i < 0 or i >= len(words) for i in target_indices):
        raise ValueError("Invalid target event indices")

    source_event = " ".join(
        words[i] for i in source_indices
    )

    target_event = " ".join(
        words[i] for i in target_indices
    )

    # Preserve the original author's event tagging
    words_with_tags = words[:]

    for idx in source_indices:
        words_with_tags[idx] = (
            f"<source event>{words_with_tags[idx]}<source event>"
        )

    for idx in target_indices:
        words_with_tags[idx] = (
            f"<target event>{words_with_tags[idx]}<target event>"
        )

    text = " ".join(words_with_tags)

    mediator_both = item.get("mediator_ans_formal", [])

    return text, source_event, target_event, mediator_both


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    data = load_json_lines(INPUT_FILE)

    if SAMPLE_LIMIT > 0:
        data = data[:SAMPLE_LIMIT]

    results = []
    start_time = time.time()

    for index, item in enumerate(data):
        try:
            text, source_event, target_event, mediator_both = (
                generate_cot_text(item)
            )

            # Original Agent 3 prompt
            reasoner_system = prompt.reasoner_system

            reasoner_user = prompt.reasoner(
                source_event,
                target_event,
                text,
                mediator_both
            )

            messages = [
                {
                    "role": "system",
                    "content": reasoner_system
                },
                {
                    "role": "user",
                    "content": reasoner_user
                }
            ]

            print(
                f"\nProcessing sample {index + 1}/{len(data)}"
            )
            print(f"Source event: {source_event}")
            print(f"Target event: {target_event}")
            print(f"Mediator: {mediator_both}")

            response_text = gpt(messages)

            print(f"Reasoner answer:\n{response_text}")

            # Preserve original output fields and Rich Pair Adapter V2 metadata.
            result_item = {
                "events_id": item["events_id"],
                "words": item["words"],
                "tri_causal_label": item["tri_causal_label"],
                "bi_causal_label": item["bi_causal_label"],
                "events": item["events"],
                "reasoner_ans": response_text
            }

            metadata_fields = (
                "doc_id",
                "topic",
                "pair_type",
                "sent_dist",
                "event1",
                "event2",
                "source",
            )

            for field in metadata_fields:
                if field in item:
                    result_item[field] = item[field]

            results.append(result_item)

            print(f"Sample {index + 1} processed successfully.")

        except Exception as exc:
            stats["failed_samples"] += 1

            print(
                f"Error processing sample {index + 1}: {exc}"
            )

    # Save results
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for result in results:
            json.dump(result, file, ensure_ascii=False)
            file.write("\n")

    elapsed_time = time.time() - start_time

    total_tokens = (
        stats["input_tokens"] + stats["output_tokens"]
    )

    total_calls = stats["api_calls"] + stats["cache_hits"]

    print("\n========== REASONER SUMMARY ==========")
    print(f"Samples processed: {len(results)}/{len(data)}")
    print(f"Failed samples:    {stats['failed_samples']}")
    print(f"API calls:         {stats['api_calls']}")
    print(f"Cache hits:        {stats['cache_hits']}")
    print(f"Input tokens:      {stats['input_tokens']}")
    print(f"Output tokens:     {stats['output_tokens']}")
    print(f"Total tokens:      {total_tokens}")

    if total_calls > 0:
        print(
            f"Average tokens per call: "
            f"{total_tokens / total_calls:.2f}"
        )

    print(f"Elapsed time:      {elapsed_time:.2f} seconds")
    print(f"Output:            {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
