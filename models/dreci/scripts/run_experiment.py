#!/usr/bin/env python3
"""Run the Dr.ECI pipeline over an inclusive sample range in batches of 10.

Copy this file to the ECI_NLP project root (next to common/, models/, output/),
then run: python run_experiment.py

Configure EXPERIMENT_START / EXPERIMENT_END in the environment or .env.
Each batch processes at most EXPERIMENT_BATCH_SIZE samples. API stages are
separated by GEMINI_STAGE_COOLDOWN seconds.
"""
from __future__ import print_function
import os
import sys
import json
import time
import shutil
import subprocess
import html
import argparse
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
PYTHON = sys.executable
STEPS = [
    ("Explorer", ROOT / "models/dreci/scripts/agent1/explorer_ds.py", "explorer_ds.jsonl"),
    ("Choose", ROOT / "models/dreci/scripts/agent2/choose.py", "explorer_choose.jsonl"),
    ("Mediator", ROOT / "models/dreci/scripts/agent2/mediator_ds.py", "mediator_ds.jsonl"),
    ("Get Mediator", ROOT / "models/dreci/scripts/agent3/get_mediator.py", "get_mediator.jsonl"),
    ("Reasoner", ROOT / "models/dreci/scripts/agent3/reasoner_ds.py", "reasoner_ds.jsonl"),
]
OUTPUT = ROOT / "output"
API_COOLDOWN_SECONDS = int(os.getenv("GEMINI_STAGE_COOLDOWN", "1"))
MAX_429_RETRIES = int(os.getenv("GEMINI_429_RETRIES", "2"))
BATCH_SIZE = int(os.getenv("EXPERIMENT_BATCH_SIZE", "10"))
API_STAGE_NAMES = {"Explorer", "Mediator", "Reasoner"}


def read_jsonl(path):
    rows = []
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
    return rows


def write_report(run_dir, logs, elapsed, status, sample_start, sample_end):
    files = {name: read_jsonl(OUTPUT / name) for _, _, name in STEPS}
    counts = {name: len(rows) for name, rows in files.items()}
    reasoner = files["reasoner_ds.jsonl"]
    log_text = "\n".join(logs)

    def last_metric(label):
        import re
        vals = re.findall(
            r"(?im)^\s*" + re.escape(label) + r"\s*:\s*([0-9]+(?:\.[0-9]+)?)",
            log_text,
        )
        return vals[-1] if vals else "N/A"

    metrics = {
        "sample_start": sample_start,
        "sample_end": sample_end,
        "batch_size_requested": sample_end - sample_start + 1,
        "elapsed_seconds": round(elapsed, 2),
        "explorer_samples": counts["explorer_ds.jsonl"],
        "selected_samples": counts["explorer_choose.jsonl"],
        "mediator_samples": counts["mediator_ds.jsonl"],
        "reasoner_samples": counts["reasoner_ds.jsonl"],
        "api_calls_reported": last_metric("API calls"),
        "cache_hits_reported": last_metric("Cache hits"),
        "input_tokens_reported": last_metric("Input tokens"),
        "output_tokens_reported": last_metric("Output tokens"),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for _, _, filename in STEPS:
        src = OUTPUT / filename
        if src.exists():
            shutil.copy2(src, run_dir / filename)
    (run_dir / "run.log").write_text(log_text, encoding="utf-8")

    rows_html = "".join(
        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            html.escape(str(i)),
            html.escape(str(x.get("events_id", ""))),
            html.escape(str(x.get("bi_causal_label", ""))),
            html.escape(
                str(x.get("reasoner_ans", ""))[:500]
                + ("…" if len(str(x.get("reasoner_ans", ""))) > 500 else "")
            ),
        )
        for i, x in enumerate(reasoner, 1)
    ) or '<tr><td colspan="4">Chưa có kết quả Reasoner.</td></tr>'

    cards = [
        ("Explorer", metrics["explorer_samples"]),
        ("Choose", metrics["selected_samples"]),
        ("Mediator", metrics["mediator_samples"]),
        ("Reasoner", metrics["reasoner_samples"]),
        ("Thời gian", str(round(elapsed, 1)) + " s"),
        ("API calls (log cuối)", metrics["api_calls_reported"]),
        ("Input tokens (log cuối)", metrics["input_tokens_reported"]),
        ("Output tokens (log cuối)", metrics["output_tokens_reported"]),
    ]
    cards_html = "".join(
        '<div class="card"><small>{}</small><strong>{}</strong></div>'.format(
            html.escape(str(k)), html.escape(str(v))
        )
        for k, v in cards
    )
    page = '''<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Dr.ECI Run Report</title>
<style>body{{font-family:Inter,Segoe UI,Arial,sans-serif;background:#f4f6fb;color:#182230;margin:0;padding:32px}}main{{max-width:1100px;margin:auto}}.top{{background:#172554;color:white;padding:28px;border-radius:18px}}.top h1{{margin:0 0 8px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}}.card{{background:white;border:1px solid #e5e9f2;border-radius:14px;padding:18px}}.card small{{display:block;color:#667085;margin-bottom:10px}}.card strong{{font-size:24px}}section{{background:white;border:1px solid #e5e9f2;border-radius:14px;padding:20px;margin-top:18px}}table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #edf0f5;vertical-align:top}}td:last-child{{white-space:pre-wrap;max-width:650px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#101828;color:#e5e7eb;padding:16px;border-radius:10px;max-height:420px;overflow:auto}}.muted{{color:#667085}}</style></head><body><main>
<div class="top"><h1>Dr.ECI · Experiment Report</h1><div>Gemini API run · {stamp}</div><p>Samples {sample_start}–{sample_end} · Trạng thái: <b>{status}</b></p></div>
<div class="grid">{cards}</div>
<section><h2>Kết quả Reasoner</h2><p class="muted">Ground-truth label được giữ nguyên; câu trả lời Reasoner hiển thị dạng trích đoạn. Không tự suy diễn nhãn dự đoán hoặc tính F1.</p><table><thead><tr><th>#</th><th>Events ID</th><th>Bi-causal label</th><th>Reasoner answer (excerpt)</th></tr></thead><tbody>{rows}</tbody></table></section>
<section><h2>Nhật ký chạy</h2><pre>{log}</pre></section><p class="muted">File JSONL và metrics.json nằm cùng thư mục báo cáo.</p></main></body></html>'''.format(
        stamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        sample_start=sample_start,
        sample_end=sample_end,
        status=html.escape(status),
        cards=cards_html,
        rows=rows_html,
        log=html.escape(log_text[-30000:]),
    )
    (run_dir / "report.html").write_text(page, encoding="utf-8")
    summary = ["# Dr.ECI Experiment Report", "", "- Status: " + status]
    summary += ["- {}: {}".format(k, v) for k, v in metrics.items()]
    (run_dir / "report.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def run_stage(name, script, output_name, env, logs, dataset, batch_start, batch_end):
    attempt = 0
    while True:
        attempt += 1
        print("\n" + "=" * 18 + " " + name + " (attempt {}) ".format(attempt) + "=" * 18, flush=True)
        cmd = [PYTHON, str(script)]
        if name == "Explorer":
            cmd.extend([
                "--input", str(dataset),
                "--start", str(batch_start),
                "--end", str(batch_end),
            ])

        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        captured = []
        for line in proc.stdout:
            print(line, end="")
            captured.append(line)
        code = proc.wait()
        attempt_text = "".join(captured)
        logs.append("\n### " + name + " · attempt " + str(attempt) + " ###\n" + attempt_text)
        lower_log = attempt_text.lower()
        saw_429 = (
            "429" in lower_log
            or "ratelimit" in lower_log
            or "rate limit exceeded" in lower_log
            or "requests per minute" in lower_log
        )
        if saw_429 and attempt <= MAX_429_RETRIES:
            print(
                "\n[RETRY] Phát hiện Gemini 429. Giữ cache, chờ {} giây rồi chạy lại {}...".format(
                    API_COOLDOWN_SECONDS, name
                ),
                flush=True,
            )
            partial_output = OUTPUT / output_name
            if partial_output.exists():
                partial_output.unlink()
            time.sleep(API_COOLDOWN_SECONDS)
            continue
        if saw_429:
            print("\n[WARNING] {} vẫn có lỗi rate limit sau {} lần retry.".format(name, MAX_429_RETRIES), flush=True)
        return code, saw_429


def main():
    parser = argparse.ArgumentParser(
        description="Chạy Dr.ECI trên một file dataset và một khoảng mẫu, chia batch."
    )
    parser.add_argument("--run-dir",type=Path,default=ROOT / "runs" / "dreci_zhang_200_seed42",help="Thư mục chứa output/report của run này",)
    parser.add_argument("--input", required=True, type=Path,
                        help="Đường dẫn dataset đầu vào, ví dụ /content/drive/MyDrive/ECI/intra_sent_causality.json")
    parser.add_argument("--start", required=True, type=int,
                        help="Số thứ tự mẫu bắt đầu (đánh số từ 1, inclusive).")
    parser.add_argument("--end", required=True, type=int,
                        help="Số thứ tự mẫu kết thúc (inclusive).")
    args = parser.parse_args()


    runs_dir = args.run_dir.expanduser()
    if not runs_dir.is_absolute():
        runs_dir = (ROOT / runs_dir).resolve()
    else:
        runs_dir = runs_dir.resolve()

    dataset = args.input.expanduser()
    if not dataset.is_absolute():
        dataset = (ROOT / dataset).resolve()
    else:
        dataset = dataset.resolve()
    if not dataset.is_file():
        print("[ERROR] Không tìm thấy dataset:", dataset)
        return 2
    if args.start < 1 or args.end < args.start:
        parser.error("--start phải >= 1 và --end phải >= --start")

    required = [
        ROOT / ".env",
        ROOT / "common/llm_cache.py",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    missing += [str(p.relative_to(ROOT)) for _, p, _ in STEPS if not p.exists()]
    if missing:
        print("[ERROR] Thiếu file/thư mục cần thiết:")
        for item in missing:
            print(" -", item)
        print("Hãy đặt run_experiment.py ở thư mục gốc ECI_NLP và kiểm tra ECI_DRIVE_DIR trong .env.")
        return 2

    env = os.environ.copy()
    sample_start = args.start
    sample_end = args.end
    batch_size = int(env.get("EXPERIMENT_BATCH_SIZE", str(BATCH_SIZE)))
    if sample_start < 1 or sample_end < sample_start:
        raise ValueError("EXPERIMENT_START phải >= 1 và EXPERIMENT_END phải >= EXPERIMENT_START.")
    if batch_size < 1:
        raise ValueError("EXPERIMENT_BATCH_SIZE phải >= 1.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Move existing fixed-name outputs aside before starting this experiment.
    initial_archive = None
    old_files = [
        OUTPUT / filename
        for _, _, filename in STEPS
        if (OUTPUT / filename).exists()
    ]
    if old_files:
        initial_archive = runs_dir / (
            "previous_outputs_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        initial_archive.mkdir(parents=True, exist_ok=False)
        for old_file in old_files:
            shutil.move(str(old_file), str(initial_archive / old_file.name))
        initial_archive.mkdir(parents=True, exist_ok=False)
        for old_file in old_files:
            shutil.move(str(old_file), str(initial_archive / old_file.name))

    print("Dr.ECI pipeline · range {}-{} · batch size {}".format(sample_start, sample_end, batch_size))
    print("Cooldown giữa các API stages: {} giây".format(API_COOLDOWN_SECONDS))
    print("Cache được giữ nguyên để tái sử dụng kết quả đã lưu.")

    last_api_stage = False
    any_rate_limit = False
    overall_start = time.time()
    batch_number = 0

    for batch_start in range(sample_start, sample_end + 1, batch_size):
        batch_end = min(batch_start + batch_size - 1, sample_end)
        batch_number += 1
        batch_env = env.copy()
        batch_count = batch_end - batch_start + 1
        batch_env["EXPLORER_START"] = str(batch_start)
        batch_env["EXPLORER_END"] = str(batch_end)
        batch_env["EXPLORER_LIMIT"] = str(batch_count)
        # Later stages consume the complete output of the preceding stage.
        for prefix in ("MEDIATOR", "REASONER"):
            batch_env[prefix + "_START"] = "1"
            batch_env[prefix + "_END"] = "0"
            batch_env[prefix + "_LIMIT"] = "0"

            

        # Tạo thư mục báo cáo riêng cho từng batch.
        base_run_dir = runs_dir / (
            "dreci_batch{:03d}_{}_{}".format(
                batch_number, batch_start, batch_end
            )
        )

        run_dir = base_run_dir
        suffix = 1

        # Nếu thư mục đã tồn tại, thêm hậu tố để không ghi đè.
        while run_dir.exists():
            run_dir = Path("{}_{}".format(base_run_dir, suffix))
            suffix += 1

        run_dir.mkdir(parents=True, exist_ok=False)



        
        logs = []
        batch_start_time = time.time()
        status = "SUCCESS"
        print("\n[BATCH {}/{}] Samples {}-{}".format(
            batch_number,
            (sample_end - sample_start) // batch_size + 1,
            batch_start,
            batch_end,
        ))

        for name, script, output_name in STEPS:
            is_api_stage = name in API_STAGE_NAMES
            if is_api_stage and last_api_stage:
                print("\n[COOLDOWN] Chờ {} giây trước giai đoạn {}...".format(
                    API_COOLDOWN_SECONDS, name
                ), flush=True)
                time.sleep(API_COOLDOWN_SECONDS)

            code, saw_429 = run_stage(
                name, script, output_name, batch_env, logs,
                dataset, batch_start, batch_end,
            )
            any_rate_limit = any_rate_limit or saw_429
            if code != 0:
                status = "FAILED at {} (exit {})".format(name, code)
                print("\n[ERROR] Dừng pipeline tại", name)
                break
            if is_api_stage:
                last_api_stage = True

        elapsed = time.time() - batch_start_time
        write_report(run_dir, logs, elapsed, status, batch_start, batch_end)
        print("[BATCH REPORT]", run_dir / "report.html")

        # Clear fixed-name outputs so a failed next batch cannot reuse this batch's files.
        for _, _, filename in STEPS:
            output_path = OUTPUT / filename
            if output_path.exists():
                output_path.unlink()

        if status != "SUCCESS":
            print("Pipeline stopped after failed batch {}.".format(batch_number))
            return 1

    total_elapsed = time.time() - overall_start
    print("\nCompleted {} batch(es) for samples {}-{} in {:.1f}s.".format(
        batch_number, sample_start, sample_end, total_elapsed
    ))
    if any_rate_limit:
        print("WARNING: Có phản hồi rate-limit; xem run.log và số lượng sample trong từng report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
