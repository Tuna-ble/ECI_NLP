import argparse
import os
import sys
import json
import time
import requests
from pathlib import Path
import importlib.util
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PAIR_IDENTITY_PATH = (
    Path(__file__).resolve().parents[1]
    / "utils"
    / "pair_identity.py"
)

spec = importlib.util.spec_from_file_location(
    "pair_identity_local",
    PAIR_IDENTITY_PATH
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

get_pair_id = module.get_pair_id
from tqdm import tqdm
PROMPT_PATH = (
    PROJECT_ROOT
    / "models"
    / "dreci"
    / "scripts"
    / "agent1"
    / "prompt_explorer.py"
)

spec = importlib.util.spec_from_file_location(
    "dreci_explorer_prompt",
    PROMPT_PATH
)
prompt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompt)
from dotenv import load_dotenv
from openai import OpenAI
from common.llm_cache import LLMCache

load_dotenv()


cache = LLMCache()

provider = os.getenv("LLM_PROVIDER")
model_name = os.getenv("LLM_MODEL_NAME")
api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")

if not api_key or not model_name:
    raise ValueError("Missing LLM_API_KEY or LLM_MODEL_NAME in .env")

client = OpenAI(
    api_key=api_key,
    base_url=base_url or None
)


TEMPERATURE = 0

RESPONSE_LENGTH = 8192

stats = {
    "api_calls": 0,
    "cache_hits": 0,
    "input_tokens": 0,
    "output_tokens": 0
}


def gpt(
        messages,
        model=None,
        response_length=RESPONSE_LENGTH,
        temperature=TEMPERATURE,
        top_p=0.7,
        # frequency_penalty=0,
        # presence_penalty=0
):
    if model is None:
        model = model_name

    params = {
        "max_tokens": response_length,
        "temperature": temperature,
        "top_p": top_p,
        #"frequency_penalty": frequency_penalty,
        #"presence_penalty": presence_penalty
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

    input_tokens = metadata.get(
        "input_tokens",
        metadata.get("input_token", 0)
    ) or 0

    output_tokens = metadata.get(
        "output_tokens",
        metadata.get("output_token", 0)
    ) or 0

    if not cache_hit:
        stats["input_tokens"] += input_tokens
        stats["output_tokens"] += output_tokens

    return result["content"]


def decoder_for_gpt(
        messages,
        response_length=RESPONSE_LENGTH,
        temperature=TEMPERATURE
):
    return gpt(
        messages,
        response_length=response_length,
        temperature=temperature
    )


def is_connected():
    try:
        requests.get("https://www.google.com/", timeout=3)
        return True
    except requests.RequestException:
        return False




parser = argparse.ArgumentParser()
parser.add_argument(
    "--input",
    type=Path,
    default=None,
    help="Path to ESC intra-sentence dataset"
)
parser.add_argument(
    "--start",
    type=int,
    default=1,
    help="Starting sample index (1-based, inclusive)"
)

parser.add_argument(
    "--end",
    type=int,
    default=None,
    help="Ending sample index (1-based, inclusive)"
)
args = parser.parse_args()

if args.start < 1:
    raise ValueError("--start must be >= 1")

if args.end is not None and args.end < args.start:
    raise ValueError("--end must be >= --start")

drive_dir = os.getenv("ECI_DRIVE_DIR")

if args.input:
    input_file_path = args.input
elif drive_dir:
    input_file_path = Path(drive_dir) / "intra_sent_causality.json"
else:
    raise ValueError(
        "Provide --input or configure ECI_DRIVE_DIR"
    )

if not input_file_path.exists():
    raise FileNotFoundError(
        "Dataset not found: {}".format(input_file_path)
    )

# Đọc dataset
print(f"Loading dataset from: {input_file_path}")

with open(input_file_path, "r", encoding="utf-8") as f:
    content = f.read().strip()

if not content:
    raise ValueError("Dataset is empty")

# Hỗ trợ cả JSON array và JSONL
try:
    loaded_data = json.loads(content)

    if isinstance(loaded_data, list):
        representative_cots_data = loaded_data
    elif isinstance(loaded_data, dict):
        representative_cots_data = [loaded_data]
    else:
        raise ValueError("Unsupported JSON dataset format")

except json.JSONDecodeError:
    representative_cots_data = [
        json.loads(line)
        for line in content.splitlines()
        if line.strip()
    ]

print(f"Total samples in dataset: {len(representative_cots_data)}")

# Kiểm tra phạm vi mẫu
if args.start > len(representative_cots_data):
    raise ValueError(
        f"Start index {args.start} exceeds dataset size "
        f"({len(representative_cots_data)})"
    )

end = (
    args.end
    if args.end is not None
    else len(representative_cots_data)
)

end = min(end, len(representative_cots_data))

# Lấy batch theo chỉ số 1-based, inclusive
test_data = representative_cots_data[args.start - 1:end]

print(
    f"Processing samples {args.start}-{end} "
    f"({len(test_data)} samples)"
)


def generate_cot_text(item):
    words = item.get("words", [])
    events = item.get("events", [])

    if len(events) < 2:
        raise ValueError("Sample does not contain two events")

    source_indices = events[0]
    target_indices = events[1]

    bi_causal_label = item.get("bi_causal_label", 0)
    sample = item.get("sample", [])

    ground_true = (
        "Causal"
        if bi_causal_label == 1
        else "Non-Causal"
    )

    source_event = " ".join(
        words[t] for t in source_indices
    )

    target_event = " ".join(
        words[t] for t in target_indices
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


total_cost = 0.0
results = []

start_time = time.time()

failed_records = []

for index, item in tqdm(
        enumerate(test_data),
        total=len(test_data),
        desc="Processing items",
        unit="item"
):
    try:
        while not is_connected():
            print("No internet connection. Retrying in 60 seconds...")
            time.sleep(60)

        (
            text,
            source_event,
            target_event,
            ground_true,
            llm_pre,
            mediator_both,
            sample
        ) = generate_cot_text(item)

        system_content = prompt.system

        causal = prompt.causal(
            source_event,
            target_event,
            text
        )

        causality = prompt.causality(
            source_event,
            target_event,
            text
        )

        causation = prompt.causation(
            source_event,
            target_event,
            text
        )

        ans_formal = prompt.vanilla_formal

        messages1 = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": causal + ans_formal}
        ]

        print(f"\nMessages Round 1: {messages1}")

        response_text_round1 = gpt(messages1)

        print(response_text_round1)

        messages2 = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": causation + ans_formal}
        ]

        print(f"\nMessages Round 2: {messages2}")

        response_text_round2 = gpt(messages2)

        print(response_text_round2)

        messages3 = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": causality + ans_formal}
        ]

        print(f"\nMessages Round 3: {messages3}")

        response_text_round3 = gpt(messages3)

        print(response_text_round3)

        # Preserve pair metadata from the Rich Pair Adapter V2 input.
        # These fields are not used by the LLM prompts, but are required
        # by downstream merge/evaluation stages.
        metadata_fields = (
            "doc_id",
            "topic",
            "pair_type",
            "sent_dist",
            "event1",
            "event2",
            "source",
        )

        result_item = {
            "pair_id": item.get("pair_id") or get_pair_id(item),
            "events_id": item.get("events_id"),
            "words": item.get("words"),
            "tri_causal_label": item.get("tri_causal_label"),
            "bi_causal_label": item.get("bi_causal_label"),
            "events": item.get("events"),
            "causal_ans": response_text_round1,
            "causation_ans": response_text_round2,
            "causality_ans": response_text_round3,
        }

        for field in metadata_fields:
            if field in item:
                result_item[field] = item[field]


        results.append(result_item)


        print(f"Item {index} processed successfully.")


    except Exception as e:

        print(f"\nError processing data for item {index}")

        print("Exception type:", type(e).__name__)

        print("Error:", repr(e))

        try:
            failed_pair_id = item.get("pair_id") or get_pair_id(item)
        except Exception:
            failed_pair_id = None

        failed_records.append({
            "pair_id": failed_pair_id,
            "stage": "Explorer",
            "error": repr(e),
        })

        if hasattr(e, "status_code"):
            print("Status code:", e.status_code)

        if hasattr(e, "response"):
            print("Response body:", e.response.text)

        if hasattr(e, "body"):
            print("Error body:", e.body)

end_time = time.time()
elapsed_time = end_time - start_time

total_tokens = (
        stats["input_tokens"] + stats["output_tokens"]
)

print("\n========== EXPERIMENT SUMMARY ==========")
print(f"Samples processed: {len(results)}/{len(test_data)}")
print(f"API calls: {stats['api_calls']}")
print(f"Cache hits: {stats['cache_hits']}")
print(f"Input tokens: {stats['input_tokens']}")
print(f"Output tokens: {stats['output_tokens']}")
print(f"Total tokens: {total_tokens}")
print(f"Elapsed time: {elapsed_time:.2f} seconds")

if stats["api_calls"] > 0:
    print(
        "Average tokens per API call: "
        f"{total_tokens / stats['api_calls']:.2f}"
    )

output_file_path = PROJECT_ROOT / "output" / "explorer_ds.jsonl"

output_file_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(output_file_path, "w", encoding="utf-8") as f:
    for result in results:
        json_line = json.dumps(
            result,
            ensure_ascii=False
        )
        f.write(json_line + "\n")
failure_file_path = PROJECT_ROOT / "output" / "explorer_failures.jsonl"
with failure_file_path.open("w", encoding="utf-8") as failure_file:
    for failure in failed_records:
        failure_file.write(json.dumps(failure, ensure_ascii=False) + "\n")


print(f"\nResults saved to {output_file_path}")
