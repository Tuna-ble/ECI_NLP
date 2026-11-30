#!/usr/bin/env python3
"""Run the two-call one-shot CoT baseline with custom input/output paths."""
from __future__ import annotations
import argparse, json, os, re, time, urllib.error, urllib.request, sys
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
try:
    from . import cot
except ImportError:  # Support direct script execution from this directory.
    import cot

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from common.llm_cache import LLMCache
DEFAULT_INPUT = ROOT / "data/llm_subset/explorer_pairs.jsonl"
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepinfra.com/v1/openai").rstrip("/")
MODEL = os.getenv("LLM_MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash-1017")
TEMPERATURE = float(os.getenv("BASELINE_TEMPERATURE", "0"))
TOP_P = float(os.getenv("BASELINE_TOP_P", "0.7"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f: return [json.loads(line) for line in f if line.strip()]


def get_source_target(row):
    words, events = row.get("words", []), row.get("events", [])
    if len(events) != 2 or not all(isinstance(span, list) and span for span in events):
        raise ValueError(f"Invalid event spans for pair {row.get('pair_id')}")
    return " ".join(words[i] for i in events[0]), " ".join(words[i] for i in events[1])


def get_context(row):
    return cot.mark_event_context(row.get("words", []), row.get("events", []))


def call_api(prompt, max_retries=4):
    api_key = os.getenv("LLM_API_KEY")
    if not api_key: raise RuntimeError("Missing LLM_API_KEY environment variable")
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": TEMPERATURE, "top_p": TOP_P}
    req = urllib.request.Request(BASE_URL + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, method="POST")
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp: payload = json.loads(resp.read().decode())
            return payload["choices"][0]["message"]["content"], payload.get("usage", {})
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(min(2 ** attempt, 30)); continue
            raise RuntimeError(f"DeepInfra HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < max_retries: time.sleep(min(2 ** attempt, 30)); continue
            raise RuntimeError(f"DeepInfra request failed: {e}")
    raise RuntimeError("API retries exhausted")


def cache_directory():
    explicit = os.getenv("LLM_CACHE_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    drive_dir = os.getenv("ECI_DRIVE_DIR")
    if drive_dir:
        return (Path(drive_dir).expanduser() / "api_cache" / "cot").resolve()
    return (ROOT / "api_cache" / "cot").resolve()


def cached_call(prompt, cache):
    messages = [{"role": "user", "content": prompt}]
    params = {
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "provider": os.getenv("LLM_PROVIDER", ""),
        "base_url": BASE_URL,
    }

    def api_call_as_response():
        answer, usage = call_api(prompt)
        usage_obj = SimpleNamespace(
            prompt_tokens=usage.get("prompt_tokens", 0) or 0,
            completion_tokens=usage.get("completion_tokens", 0) or 0,
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=answer))],
            usage=usage_obj,
            model=MODEL,
        )

    cached_result, cache_hit, metadata = cache.cached_call(
        model=MODEL, messages=messages, params=params, api_call=api_call_as_response
    )
    usage = {
        "prompt_tokens": metadata.get("input_tokens", 0),
        "completion_tokens": metadata.get("output_tokens", 0),
    }
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    return cached_result["content"], usage, cache_hit


def parse_prediction(answer):
    match = re.search(r'"Answer"\s*:\s*"(Yes|No)"', answer, re.I)
    if match: return int(match.group(1).lower() == "yes")
    match = re.search(r"\b(yes|no)\b", answer, re.I)
    return int(match.group(1).lower() == "yes") if match else None

def add_usage_to_totals(usage_total, usage):
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        usage_total[key] += int(usage.get(key, 0) or 0)

def main():
    ap = argparse.ArgumentParser(description="Run two-call One-shot CoT baseline with custom dataset/output paths.")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input JSONL dataset path")
    ap.add_argument("--start", type=int, default=1, help="1-based inclusive sample index")
    ap.add_argument("--end", type=int, default=None, help="1-based inclusive sample index; default last row")
    ap.add_argument("--batch-size", type=int, default=int(os.getenv("EXPERIMENT_BATCH_SIZE", "10")))
    ap.add_argument("--cooldown", type=float, default=float(os.getenv("BASELINE_API_COOLDOWN", "1")))
    ap.add_argument("--output", type=Path, default=ROOT / "runs/baseline_cot", help="Output parent directory")
    ap.add_argument("--dry-run", action="store_true", help="Print both prompts/API payloads without calling API")
    args = ap.parse_args()
    input_path = args.input.expanduser().resolve(); output_parent = args.output.expanduser().resolve()
    if not input_path.is_file(): ap.error(f"Input file not found: {input_path}")
    rows = read_jsonl(input_path); end = len(rows) if args.end is None else args.end
    if args.start < 1 or end < args.start or end > len(rows): ap.error(f"Range must be 1..{len(rows)}")
    if args.batch_size < 1: ap.error("--batch-size must be >= 1")
    selected = rows[args.start-1:end]
    cache_dir = cache_directory()
    cache = LLMCache(cache_dir)
    row = selected[0]; context = get_context(row); source, target = get_source_target(row)
    prompt1 = cot.build_reasoning_prompt(context, source, target)
    if args.dry_run:
        prompt2_placeholder = "<reasoning output from API Call 1 will be inserted here>"
        prompt2 = cot.build_formalization_prompt(context, source, target, prompt2_placeholder)
        print(json.dumps({"input": str(input_path), "sample_index": args.start, "pair_id": row.get("pair_id"),
            "model": MODEL, "api_url": BASE_URL + "/chat/completions", "api_calls_per_sample": 2,
            "cache_enabled": True, "cache_dir": str(cache_dir),
            "call_1_request_body": {"model": MODEL, "messages": [{"role": "user", "content": prompt1}], "temperature": TEMPERATURE, "top_p": TOP_P},
            "call_2_request_body_template": {"model": MODEL, "messages": [{"role": "user", "content": prompt2}], "temperature": TEMPERATURE, "top_p": TOP_P}}, indent=2, ensure_ascii=False))
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S"); run_dir = output_parent / f"run_{args.start}_{end}_{stamp}"; run_dir.mkdir(parents=True, exist_ok=False)
    out_path = run_dir / "predictions.jsonl"; logs = []; results = []
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_calls": 0}
    cache_stats = {"hits": 0, "misses": 0, "api_calls": 0}
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as out:
        for batch_i, batch_start in enumerate(range(0, len(selected), args.batch_size), 1):
            batch = selected[batch_start:batch_start+args.batch_size]
            print(f"[Batch {batch_i}] samples {args.start+batch_start}-{args.start+batch_start+len(batch)-1}")
            for local_i, row in enumerate(batch):
                index = args.start + batch_start + local_i; sample_start = time.time()
                context = get_context(row); source, target = get_source_target(row)
                prompt1 = cot.build_reasoning_prompt(context, source, target)
                prompt2 = None; reasoning = None
                cache_hit_1 = cache_hit_2 = None
                api_calls_sample = 0
                try:
                    reasoning, usage1, cache_hit_1 = cached_call(prompt1, cache)
                    cache_stats["hits" if cache_hit_1 else "misses"] += 1
                    if not cache_hit_1:
                        cache_stats["api_calls"] += 1
                        api_calls_sample += 1
                        add_usage_to_totals(usage_total, usage1)
                        usage_total["api_calls"] += 1

                    prompt2 = cot.build_formalization_prompt(
                        context, source, target, reasoning
                    )

                    answer, usage2, cache_hit_2 = cached_call(prompt2, cache)
                    cache_stats["hits" if cache_hit_2 else "misses"] += 1
                    if not cache_hit_2:
                        cache_stats["api_calls"] += 1
                        api_calls_sample += 1
                        add_usage_to_totals(usage_total, usage2)
                        usage_total["api_calls"] += 1

                    usage = {"call_1": usage1, "call_2": usage2}
                    prediction = parse_prediction(answer)
                    status = "SUCCESS" if prediction is not None else "PARSE_ERROR"

                    result = {
                        "method": "cot_2_call",
                        "sample_index": index,
                        "pair_id": row.get("pair_id"),
                        "doc_id": row.get("doc_id"),
                        "events_id": row.get("events_id"),
                        "source": source,
                        "target": target,
                        "context": context,
                        "true_label": row.get("bi_causal_label"),
                        "prompt_call_1": prompt1,
                        "raw_reasoning_call_1": reasoning,
                        "prompt_call_2": prompt2,
                        "raw_answer_call_2": answer,
                        "prediction": prediction,
                        "usage": usage,
                        "api_calls": api_calls_sample,
                        "cache_hit_call_1": cache_hit_1,
                        "cache_hit_call_2": cache_hit_2,
                        "elapsed_seconds": round(time.time() - sample_start, 3),
                        "status": status,
                    }

                    print(
                        f"  [{index}/{end}] {status} · pred={prediction} · "
                        f"cache=({'HIT' if cache_hit_1 else 'MISS'}, "
                        f"{'HIT' if cache_hit_2 else 'MISS'}) · "
                        f"API calls={api_calls_sample} · "
                        f"{result['elapsed_seconds']}s"
                    )
                except Exception as exc:
                    result = {
                        "method": "cot_2_call",
                        "sample_index": index,
                        "pair_id": row.get("pair_id"),
                        "doc_id": row.get("doc_id"),
                        "true_label": row.get("bi_causal_label"),
                        "prompt_call_1": prompt1,
                        "prompt_call_2": prompt2,
                        "reasoning_call_1": reasoning,
                        "error": str(exc),
                        "api_calls_attempted": api_calls_sample,
                        "cache_hit_call_1": cache_hit_1,
                        "cache_hit_call_2": cache_hit_2,
                        "status": "FAILED",
                    }
                    print(f"  [{index}/{end}] FAILED: {exc}")

                out.write(json.dumps(result, ensure_ascii=False) + "\n"); out.flush(); results.append(result); logs.append(json.dumps(result, ensure_ascii=False))
                if args.cooldown > 0 and index < end: time.sleep(args.cooldown)
    elapsed = round(time.time()-t0, 2)
    metrics = {"method": "cot_2_call", "input": str(input_path), "model": MODEL, "base_url": BASE_URL,
        "sample_start": args.start, "sample_end": end, "samples_requested": len(selected),
        "success": sum(r["status"] == "SUCCESS" for r in results),
        "parse_error": sum(r["status"] == "PARSE_ERROR" for r in results),
        "failed": sum(r["status"] == "FAILED" for r in results),
        "api_calls_expected": 2 * len(selected),
        "api_calls_actual": usage_total["api_calls"],
        "elapsed_seconds": elapsed, "usage": usage_total, "cache": cache_stats, "cache_dir": str(cache_dir),
        "temperature": TEMPERATURE, "top_p": TOP_P}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "run.log").write_text("\n".join(logs) + "\n", encoding="utf-8")
    (run_dir / "report.md").write_text("# CoT two-call baseline report\n\n" + "\n".join(f"- {k}: {v}" for k, v in metrics.items()) + "\n", encoding="utf-8")
    print(f"Finished. Output: {run_dir}")

if __name__ == "__main__": main()
