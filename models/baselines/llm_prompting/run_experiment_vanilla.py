#!/usr/bin/env python3
"""Run Vanilla baseline. Input/output paths can be explicitly selected."""
from __future__ import annotations
import argparse, json, os, re, time, urllib.error, urllib.request, sys
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
try:
    from . import vanilla
except ImportError:  # Support direct script execution from this directory.
    import vanilla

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
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]



def get_source_target(row):
    words, events = row.get("words", []), row.get("events", [])
    if len(events) != 2 or not all(isinstance(span, list) and span for span in events):
        raise ValueError(f"Invalid event spans for pair {row.get('pair_id')}")
    return " ".join(words[i] for i in events[0]), " ".join(words[i] for i in events[1])



def make_prompt(row):
    words, events = row.get("words", []), row.get("events", [])
    source, target = get_source_target(row)
    context = vanilla.mark_event_context(words, events)
    return vanilla.build_prompt(context, source, target)


def call_api(prompt, max_retries=4):
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise RuntimeError("Missing LLM_API_KEY environment variable")
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": TEMPERATURE, "top_p": TOP_P}
    req = urllib.request.Request(BASE_URL + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, method="POST")
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                payload = json.loads(resp.read().decode())
            return payload["choices"][0]["message"]["content"], payload.get("usage", {})
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(min(2 ** attempt, 30)); continue
            raise RuntimeError(f"DeepInfra HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 30)); continue
            raise RuntimeError(f"DeepInfra request failed: {e}")
    raise RuntimeError("API retries exhausted")



def cache_directory():
    explicit = os.getenv("LLM_CACHE_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    drive_dir = os.getenv("ECI_DRIVE_DIR")
    if drive_dir:
        return (Path(drive_dir).expanduser() / "api_cache" / "vanilla").resolve()
    return (ROOT / "api_cache" / "vanilla").resolve()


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
    return cached_result["content"], usage, cache_hit


def parse_prediction(answer):
    # Prefer a JSON Answer field, then fall back to the first standalone Yes/No.
    match = re.search(r'"Answer"\s*:\s*"(Yes|No)"', answer, re.I)
    if match:
        return int(match.group(1).lower() == "yes")
    match = re.search(r"\b(yes|no)\b", answer, flags=re.I)
    return int(match.group(1).lower() == "yes") if match else None



def main():
    ap = argparse.ArgumentParser(description="Run Vanilla baseline with custom dataset/output paths.")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input JSONL dataset path")
    ap.add_argument("--start", type=int, default=1, help="1-based inclusive sample index")
    ap.add_argument("--end", type=int, default=None, help="1-based inclusive sample index; default last row")
    ap.add_argument("--batch-size", type=int, default=int(os.getenv("EXPERIMENT_BATCH_SIZE", "10")))
    ap.add_argument("--cooldown", type=float, default=float(os.getenv("BASELINE_API_COOLDOWN", "1")))
    ap.add_argument("--output", type=Path, default=ROOT / "runs/baseline_vanilla", help="Output parent directory")
    ap.add_argument("--dry-run", action="store_true", help="Print prompt and API payload without calling the API")
    args = ap.parse_args()
    input_path = args.input.expanduser().resolve()
    output_parent = args.output.expanduser().resolve()
    if not input_path.is_file(): ap.error(f"Input file not found: {input_path}")
    rows = read_jsonl(input_path)
    end = len(rows) if args.end is None else args.end
    if args.start < 1 or end < args.start or end > len(rows): ap.error(f"Range must be 1..{len(rows)}")
    if args.batch_size < 1: ap.error("--batch-size must be >= 1")
    selected = rows[args.start-1:end]
    cache_dir = cache_directory()
    cache = LLMCache(cache_dir)
    if args.dry_run:
        row = selected[0]
        prompt = make_prompt(row)
        print(json.dumps({"input": str(input_path), "sample_index": args.start, "pair_id": row.get("pair_id"),
            "model": MODEL, "api_url": BASE_URL + "/chat/completions", "cache_enabled": True, "cache_dir": str(cache_dir), "request_body": {
                "model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": TEMPERATURE, "top_p": TOP_P}}, indent=2, ensure_ascii=False))
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_parent / f"run_{args.start}_{end}_{stamp}"; run_dir.mkdir(parents=True, exist_ok=False)
    out_path, log_path = run_dir / "predictions.jsonl", run_dir / "run.log"
    logs, usage_total, results = [], {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, []
    cache_stats = {"hits": 0, "misses": 0, "api_calls": 0}
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as out:
        for batch_i, batch_start in enumerate(range(0, len(selected), args.batch_size), 1):
            batch = selected[batch_start:batch_start+args.batch_size]
            print(f"[Batch {batch_i}] samples {args.start+batch_start}-{args.start+batch_start+len(batch)-1}")
            for local_i, row in enumerate(batch):
                index = args.start + batch_start + local_i; prompt = make_prompt(row); start_time = time.time()
                source, target = get_source_target(row)
                try:
                    answer, usage, cache_hit = cached_call(prompt, cache)
                    cache_stats["hits" if cache_hit else "misses"] += 1
                    prediction = parse_prediction(answer)
                    status = "SUCCESS" if prediction is not None else "PARSE_ERROR"
                    if not cache_hit:
                        cache_stats["api_calls"] += 1
                    result = {"method": "vanilla", "sample_index": index, "pair_id": row.get("pair_id"), "doc_id": row.get("doc_id"),
                        "events_id": row.get("events_id"), "source": source, "target": target, "context": " ".join(row.get("words", [])),
                        "true_label": row.get("bi_causal_label"), "prompt": prompt, "raw_answer": answer, "prediction": prediction,
                        "usage": usage, "cache_hit": cache_hit, "elapsed_seconds": round(time.time()-start_time, 3), "status": status}
                    if not cache_hit:
                        usage_total["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
                        usage_total["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
                        usage_total["total_tokens"] += int(usage.get("prompt_tokens", 0) or 0) + int(usage.get("completion_tokens", 0) or 0)
                    cache_status = "HIT" if cache_hit else "MISS"
                    print(f"  [{index}/{end}] OK · prediction={result['prediction']} · cache={cache_status} · {result['elapsed_seconds']}s")
                except Exception as exc:
                    result = {"method": "vanilla", "sample_index": index, "pair_id": row.get("pair_id"), "doc_id": row.get("doc_id"),
                        "true_label": row.get("bi_causal_label"), "prompt": prompt, "error": str(exc), "status": "FAILED"}
                    print(f"  [{index}/{end}] FAILED: {exc}")
                out.write(json.dumps(result, ensure_ascii=False) + "\n"); out.flush(); results.append(result); logs.append(json.dumps(result, ensure_ascii=False))
                if args.cooldown > 0 and index < end: time.sleep(args.cooldown)
    elapsed = round(time.time()-t0, 2)
    metrics = {"method": "vanilla", "input": str(input_path), "model": MODEL, "base_url": BASE_URL,
        "sample_start": args.start, "sample_end": end, "samples_requested": len(selected),
        "success": sum(r["status"] == "SUCCESS" for r in results),
        "parse_error": sum(r["status"] == "PARSE_ERROR" for r in results),
        "failed": sum(r["status"] == "FAILED" for r in results),
        "elapsed_seconds": elapsed, "usage": usage_total, "cache": cache_stats, "cache_dir": str(cache_dir), "temperature": TEMPERATURE, "top_p": TOP_P}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")
    (run_dir / "report.md").write_text("# Vanilla baseline report\n\n" + "\n".join(f"- {k}: {v}" for k, v in metrics.items()) + "\n", encoding="utf-8")
    print(f"Finished. Output: {run_dir}")

if __name__ == "__main__": main()
