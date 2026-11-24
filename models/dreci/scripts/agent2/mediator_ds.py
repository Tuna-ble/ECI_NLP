import os
import sys
import json
import time
import importlib.util
import argparse
from pathlib import Path

from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI



PROJECT_ROOT = Path(__file__).resolve().parents[4]

sys.path.insert(0, str(PROJECT_ROOT))

INPUT_FILE = PROJECT_ROOT / "output" / "explorer_choose.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "output" / "mediator_ds.jsonl"


UPSTREAM_PROMPT = (
    PROJECT_ROOT
    / "models"
    / "dreci"
    / "scripts"
    / "agent2"
    / "prompt_mediator.py"
)



if not UPSTREAM_PROMPT.exists():
    raise FileNotFoundError(
        f"Original prompt file not found: {UPSTREAM_PROMPT}"
    )

spec = importlib.util.spec_from_file_location(
    "dreci_original_agent2_prompt",
    UPSTREAM_PROMPT
)

if spec is None or spec.loader is None:
    raise ImportError(
        f"Cannot load prompt file: {UPSTREAM_PROMPT}"
    )

prompt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompt)




load_dotenv(PROJECT_ROOT / ".env")

provider = os.getenv("LLM_PROVIDER")
model_name = os.getenv("LLM_MODEL_NAME")
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")

if not api_key or not model_name:
    raise ValueError(
        "Missing LLM_API_KEY or LLM_MODEL_NAME in .env"
    )

client = OpenAI(
    api_key=api_key,
    base_url=base_url or None
)



from common.llm_cache import LLMCache

cache = LLMCache()



MODEL = model_name

PARAMS = {
    "max_tokens": 8192,
    "temperature": 0,
    "top_p": 0.7
}



SAMPLE_LIMIT = int(os.getenv("MEDIATOR_LIMIT", "10"))



stats = {
    "api_calls": 0,
    "cache_hits": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "failed_samples": 0
}



def gpt(
    messages,
    model=None,
    response_length=8192,
    temperature=0,
    top_p=0.7
):
    if model is None:
        model = MODEL

    params = {
        "max_tokens": response_length,
        "temperature": temperature,
        "top_p": top_p
    }

    def api_call():
        return client.chat.completions.create(
            model=model,
            messages=messages,
            **params
        )

    cache_params = {
        "provider": provider,
        **params
    }

    result, cache_hit, metadata = cache.cached_call(
        model=model,
        messages=messages,
        params=cache_params,
        api_call=api_call
    )

    if cache_hit:
        stats["cache_hits"] += 1
        print("Cache HIT")

    else:
        stats["api_calls"] += 1
        print("Cache MISS")

        stats["input_tokens"] += metadata.get(
            "input_tokens",
            metadata.get("input_token", 0)
        ) or 0

        stats["output_tokens"] += metadata.get(
            "output_tokens",
            metadata.get("output_token", 0)
        ) or 0

    return result["content"]



def generate_cot_text(item):
    words = item.get("words", [])
    events = item.get("events", [])

    if len(events) < 2:
        raise ValueError(
            "Sample does not contain two events"
        )

    source_indices = events[0]
    target_indices = events[1]

    bi_causal_label = item.get("bi_causal_label", [])

    sample = item.get("sample", [])

    ground_true = (
        "Causal"
        if bi_causal_label == 1
        else "Non-Causal"
    )

    source_event = " ".join(
        [words[t] for t in source_indices]
    )

    target_event = " ".join(
        [words[t] for t in target_indices]
    )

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

    mediator_both = item.get("mediator_both", [])
    llm_pre = item.get("addcon_ans", [])

    return (
        text,
        source_event,
        target_event,
        ground_true,
        llm_pre,
        mediator_both,
        sample
    )



if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    representative_cots_data = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

print("Total input samples:", len(representative_cots_data))

if SAMPLE_LIMIT > 0:
    representative_cots_data = (
        representative_cots_data[:SAMPLE_LIMIT]
    )

print("Samples to process:", len(representative_cots_data))
print("Input:", INPUT_FILE)
print("Output:", OUTPUT_FILE)
print("Provider:", provider)
print("Model:", MODEL)



results = []

start_time = time.time()

for index, item in enumerate(
    tqdm(
        representative_cots_data,
        desc="Processing items",
        unit="item"
    )
):
    try:
        (
            text,
            source_event,
            target_event,
            ground_true,
            llm_pre,
            mediator_both,
            sample
        ) = generate_cot_text(item)

        mediator_system = prompt.mediator_system

        mediator = prompt.mediator(
            source_event,
            target_event,
            text
        )

        messages = [
            {
                "role": "system",
                "content": mediator_system
            },
            {
                "role": "user",
                "content": mediator
            }
        ]

        print(f"\nMessages: {messages}")

        # Round 1
        response_text_round = gpt(
            messages,
            response_length=8192,
            temperature=0
        )

        print(response_text_round)

        # Round 2 remains disabled, as in the original code

        result_item = {
            "events_id": item["events_id"],
            "words": item["words"],
            "tri_causal_label": item["tri_causal_label"],
            "bi_causal_label": item["bi_causal_label"],
            "events": item["events"],
            "mediator_ans": response_text_round
        }


        # Preserve Rich Pair Adapter V2 metadata from the NEW schema.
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

        print(f"Item {index} processed successfully.")

    except Exception as e:
        stats["failed_samples"] += 1

        print(
            f"\nError processing data for item {index}"
        )
        print("Exception type:", type(e).__name__)
        print("Error:", repr(e))

        if hasattr(e, "status_code"):
            print("Status code:", e.status_code)

        if hasattr(e, "response"):
            print("Response body:", e.response.text)

        if hasattr(e, "body"):
            print("Error body:", e.body)



OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for result in results:
        f.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )


elapsed_time = time.time() - start_time

total_tokens = (
    stats["input_tokens"] + stats["output_tokens"]
)

print("\n========== MEDIATOR SUMMARY ==========")

print(
    f"Samples processed: "
    f"{len(results)}/{len(representative_cots_data)}"
)

print(f"Failed samples:    {stats['failed_samples']}")
print(f"API calls:         {stats['api_calls']}")
print(f"Cache hits:        {stats['cache_hits']}")

print(f"Input tokens:      {stats['input_tokens']}")
print(f"Output tokens:     {stats['output_tokens']}")
print(f"Total tokens:      {total_tokens}")

if stats["api_calls"] > 0:
    print(
        "Average tokens per API call: "
        f"{total_tokens / stats['api_calls']:.2f}"
    )

print(f"Elapsed time:      {elapsed_time:.2f} seconds")
print(f"Output:            {OUTPUT_FILE}")

print("======================================")
