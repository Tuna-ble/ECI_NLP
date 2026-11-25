"""Trích giá trị run card DiffusECI và nguồn từ output đã lưu."""

import argparse
import csv
from datetime import datetime, time
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, NamedTuple, Optional, Tuple


Number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?"
Stamp = r"\d{4}[-/]\d\d[-/]\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)?"
Session = re.compile(r"^\s*=== session (\d+) ===", re.I)
FoldFile = re.compile(r"fold(\d+)\.eval\.json")
Units = {"mib": 1 / 1024, "gib": 1, "mb": 10**6 / 2**30, "gb": 10**9 / 2**30}
Lines = List[Tuple[int, str]]
Meta = Dict[int, Dict[str, Tuple[int, str]]]


class Reading(NamedTuple):
    value: Any
    source: str


class Sample(NamedTuple):
    used: Optional[Reading]
    total: Optional[Reading]
    stamp: str
    gpu: Optional[str]


MemoryLogs = Dict[int, Tuple[Path, List[Sample]]]


def read_lines(path: Path) -> Lines:
    """Giữ số dòng vật lý khi progress bar ghi đè bằng ký tự CR."""
    try:
        with path.open(encoding="utf-8", errors="replace", newline="") as stream:
            return [(line, part) for line, row in enumerate(stream.read().split("\n"), 1)
                    for part in row.split("\r") if part.strip()]
    except OSError:
        return []


def read_json(path: Path) -> Dict[str, Any]:
    """Đọc object JSON nếu file có thể dùng được."""
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            data = json.load(stream)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def number(value: Any) -> Optional[float]:
    """Chỉ nhận giá trị số hữu hạn, không âm."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        result = float(value)
    except (ValueError, OverflowError):
        return None
    return result if math.isfinite(result) and result >= 0 else None


def memory(value: str, default_unit: str = "") -> Optional[float]:
    """Đổi đơn vị bộ nhớ về GiB."""
    match = re.fullmatch(rf"({Number})\s*(MiB|GiB|MB|GB)?", value.strip(), re.I)
    if match:
        amount = number(match[1])
        unit = (match[2] or default_unit).lower()
        if amount is not None and unit in Units:
            return amount * Units[unit]
    return None


def metadata(lines: Lines) -> Meta:
    """Đọc các khoá và thông tin GPU của từng session trong run_meta.txt."""
    sessions: Meta = {}
    session = 1
    for line, row in lines:
        marker = Session.match(row)
        if marker:
            session = int(marker[1])
            sessions.setdefault(session, {})
            continue
        key = re.fullmatch(r"\s*([\w.]+)\s*:\s*(.+?)\s*", row)
        gpu = re.fullmatch(r"\s*([^,]+),\s*(\d+\s*MiB),\s*[\d.]+\s*", row)
        if key or gpu:
            fields = sessions.setdefault(session, {})
            if key:
                fields[key[1].lower()] = (line, key[2])
            else:
                fields[f"gpu@{line}"] = (line, f"{gpu[1]} {gpu[2]}")
    return sessions


def common_meta(values: List[Tuple[int, str]], reason: str) -> Reading:
    """Một trường dùng chung phải nhất quán qua các session."""
    if not values:
        return Reading(None, reason)
    if len({value for _, value in values}) > 1:
        return Reading(None, "giá trị khác nhau trong run_meta.txt:" + ",".join(str(i) for i, _ in values))
    line, value = values[0]
    return Reading(value, f"run_meta.txt:{line}")


def resolve_fold(root: Path, fold: Optional[int], eval_path: Optional[Path], meta: Meta) -> Optional[int]:
    """Suy ra fold từ data tag, tên eval hoặc metadata của run cũ."""
    if fold is not None:
        return fold
    override = FoldFile.fullmatch(eval_path.name) if eval_path is not None else None
    if override:
        return int(override[1])
    # n_fold là số fold upstream. Data tag ghi fold manifest của lượt chạy.
    tags = {int(match[1]) for fields in meta.values()
            for match in re.finditer(r"(?<![a-z0-9])fold(\d+)(?![a-z0-9])", fields.get("data", (0, ""))[1], re.I)}
    tags.update(int(fields[key][1]) for fields in meta.values() for key in ("fold", "manifest_fold")
                if key in fields and fields[key][1].isdecimal())
    if len(tags) == 1:
        return next(iter(tags))
    names = {int(match[1]) for directory in (root / "predictions/diffusECI", root)
             for path in directory.glob("fold*.eval.json") for match in [FoldFile.fullmatch(path.name)] if match}
    return next(iter(names)) if len(names) == 1 else None


def sample_files(root: Path, kind: str) -> MemoryLogs:
    """Đọc CSV có header và CSV không header do run_fold.sh tạo."""
    logs = {}
    for path in sorted(root.glob(f"{kind}_mem_s*.csv")):
        match = re.fullmatch(rf"{kind}_mem_s(\d+)\.csv", path.name)
        if not match:
            continue
        columns: Dict[str, Tuple[int, str]] = {}
        samples = []
        for line, row in read_lines(path):
            cells = [cell.strip() for cell in next(csv.reader([row]))]
            if not cells:
                continue
            labels = [re.sub(r"[^a-z0-9]+", "_", cell.lower()).strip("_") for cell in cells]
            if any(label in ("timestamp", "time", "datetime") for label in labels) or any(
                    re.search(r"(?:^|_)(used|total)(?:_|$)", label) for label in labels):
                columns = {}
                for index, label in enumerate(labels):
                    for name, pattern in (("stamp", r"timestamp|time|datetime"), ("gpu", r"index|gpu_index"),
                                          ("used", r"(?:.*_)?used(?:_.*)?"), ("total", r"(?:.*_)?total(?:_.*)?")):
                        if re.fullmatch(pattern, label):
                            unit = label.rsplit("_", 1)[-1]
                            columns[name] = (index, unit if unit in Units else "")
                continue
            if not columns:
                columns = {"stamp": (0, ""), "used": (1, "mib" if kind == "ram" else "")}

            def cell(key: str) -> str:
                index = columns.get(key, (len(cells), ""))[0]
                return cells[index] if index < len(cells) else ""

            def reading(key: str) -> Optional[Reading]:
                value = memory(cell(key), columns.get(key, (0, ""))[1])
                return Reading(value, f"{path.name}:{line}") if value is not None else None

            samples.append(Sample(reading("used"), reading("total"), cell("stamp"), cell("gpu") or None))
        logs[int(match[1])] = path, samples
    return logs


def parse_stamp(value: str) -> Optional[datetime]:
    """Đọc timestamp ISO của metadata, nvidia-smi hoặc log Python."""
    if not re.fullmatch(Stamp, value):
        return None
    value = value.replace("/", "-").replace(",", ".")
    value = re.sub(r"\.(\d+)", lambda match: "." + match[1][:6].ljust(6, "0"), value)
    value = re.sub(r"([+-]\d\d)(\d\d)$", r"\1:\2", value.replace("Z", "+00:00"))
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def seconds(start: str, end: str) -> Optional[float]:
    """Tính thời lượng giữa hai mốc, gồm CSV RAM đi qua nửa đêm."""
    first, last = parse_stamp(start), parse_stamp(end)
    if first is not None and last is not None:
        try:
            return number((last - first).total_seconds())
        except TypeError:
            return None
    try:
        clocks = [time.fromisoformat(value) for value in (start, end)]
    except ValueError:
        return None
    return (datetime.combine(datetime.min, clocks[1]) - datetime.combine(datetime.min, clocks[0])).total_seconds() % 86400


def train_time(meta: Meta, log: Path, lines: Lines,
               gpu: MemoryLogs, ram: MemoryLogs) -> Reading:
    """Cộng các khoảng thời gian quan sát được theo session."""
    stamps: Dict[int, List[Tuple[int, str]]] = {}
    session = 1
    explicit_sessions = False
    for line, row in lines:
        marker = Session.match(row)
        if marker:
            session = int(marker[1])
            explicit_sessions = True
        stamp = re.match(Stamp, row.lstrip())
        if stamp:
            stamps.setdefault(session, []).append((line, stamp[0]))
    sessions = set(meta) | set(gpu) | set(ram) | set(stamps)
    durations = []
    sources = []
    for key in sorted(sessions):
        fields = meta.get(key, {})
        if "load_ckpt" in fields:
            continue
        start_line, start = fields.get("start", (0, ""))
        end_line, end = fields.get("end", (0, ""))
        duration = seconds(start, end)
        if duration is not None:
            source = f"run_meta.txt:{start_line}-{end_line} (end − start của cả session {key})"
        else:
            candidates = []
            if explicit_sessions or len(sessions) == 1:
                timestamps = stamps.get(key, [])
                if len(timestamps) >= 2:
                    candidates.append((timestamps[0][1], timestamps[-1][1],
                                       f"{log.name}:{timestamps[0][0]}-{timestamps[-1][0]}"))
            for files in (gpu, ram):
                if key in files:
                    path, samples = files[key]
                    times = [sample.stamp for sample in samples if sample.stamp]
                    if len(times) >= 2:
                        candidates.append((times[0], times[-1], f"{path.name}:timestamp"))
            for start, end, source in candidates:
                duration = seconds(start, end)
                if duration is not None:
                    source += f" (timestamp cuối − đầu của session {key})"
                    break
        if duration is None:
            return Reading(None, f"thiếu cặp timestamp của session {key} trong run_meta.txt, log train hoặc CSV")
        durations.append(duration)
        sources.append(source)
    if not durations:
        return Reading(None, "thiếu timestamp của session train")
    return Reading(sum(durations) / 60, " + ".join(sources))


def memory_fields(meta: Meta, gpu: MemoryLogs, ram: MemoryLogs) -> Dict[str, Reading]:
    """Lấy VRAM đỉnh và phân biệt RAM tổng với RAM đã dùng."""
    peaks = []
    unpinned = []
    for key, (path, samples) in gpu.items():
        device_list = meta.get(key, {}).get("cuda_visible_devices", (0, ""))[1]
        visible = {device.strip() for device in device_list.split(",") if device.strip().isdecimal()}
        indices = {sample.gpu for sample in samples if sample.gpu is not None}
        if len(visible) != 1 and (len(indices) > 1 or len(visible) > 1 or device_list == "all"):
            unpinned.append(path.name)
        eligible = [sample.used for sample in samples
                    if sample.used is not None and (not visible or not indices or sample.gpu in visible)]
        peaks.extend(eligible)
    peak = max(peaks, key=lambda entry: entry.value,
               default=Reading(None, "thiếu mẫu memory.used của GPU được dùng trong gpu_mem_s*.csv"))
    if peak.value is not None and unpinned:
        peak = peak._replace(source=peak.source + " (lấy max vì chưa xác định GPU ở " + ", ".join(unpinned) + ")")

    totals = [sample.total for _, samples in ram.values() for sample in samples if sample.total is not None]
    used = [sample.used for _, samples in ram.values() for sample in samples if sample.used is not None]
    for fields in meta.values():
        for key, (line, raw) in fields.items():
            match = re.fullmatch(r"(ram_total|total_ram|ram|peak_ram)(?:[_.](mib|gib|mb|gb))?", key)
            if match:
                value = memory(raw, match[2] or "")
                if value is not None:
                    target = used if match[1] == "peak_ram" else totals
                    target.append(Reading(value, f"run_meta.txt:{line}"))
    total = totals[0] if totals else Reading(None, "thiếu RAM tổng trong run_meta.txt và ram_mem_s*.csv")
    if len({round(entry.value, 1) for entry in totals}) > 1:
        total = Reading(None, "RAM tổng khác nhau giữa các nguồn: " + ", ".join(sorted({entry.source for entry in totals})))
    result = {"hardware.ram_gb": total, "peak_vram_gb": peak}
    if total.value is None and used:
        result["peak_ram_used_gb"] = max(used, key=lambda entry: entry.value)
    return result


def train_best(log: Path, lines: Lines) -> Tuple[Reading, Reading]:
    """Chọn dev F1 cao nhất, giữ epoch xuất hiện trước khi bằng điểm.

    Ưu tiên dòng upstream "Best result is updated to (P, R, F1)" vì F1 ở đó đủ chữ số; progress bar chỉ có
    3 chữ số nên hai epoch có thể bằng điểm giả (fold 1 benchmark: epoch 8 0,38366 và epoch 17 0,38380).
    """
    scores = []
    updates = []
    pending = None
    current_epoch = None
    for line, row in lines:
        if Session.match(row) or re.match(r"\s*(?:Testing\b|\[resume\])", row):
            current_epoch = None
            pending = None
        best = re.search(rf"Best result is updated to \(\s*{Number}\s*,\s*{Number}\s*,\s*({Number})\s*\)", row)
        if best:
            value = number(best[1])
            pending = None if value is None else (value, line)
            continue
        epoch = re.search(r"\bepoch\s*[:=]?\s*(\d+)\b(?!-)", row, re.I)
        if epoch:
            current_epoch = int(epoch[1])
            if pending is not None:
                updates.append((pending[0], current_epoch, pending[1]))
                pending = None
        metric = re.search(rf"(?<![\w-])(?:hp_metric(?:/f1_val)?|f1_val|dev[ _]f1)\s*[:=]\s*({Number})", row, re.I)
        if current_epoch is not None and metric:
            value = number(metric[1])
            if value is not None:
                scores.append((value, current_epoch, line))
    if updates:
        scores = updates
    if not scores:
        missing = Reading(None, f"thiếu dev F1 theo epoch trong {log.name}")
        return missing, missing
    value, epoch, line = max(scores, key=lambda row: row[0])
    return Reading(epoch, f"{log.name}:{line}"), Reading(value, f"{log.name}:{line}")


def label(path: Path, root: Path) -> str:
    """Dùng đường dẫn tương đối với run cho các file nằm trong run."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def inference(root: Path, fold: Optional[int]) -> Reading:
    """Lấy thời gian inference của lượt predict đầy đủ nếu có."""
    for path in (root / "predictions/pairs_test.jsonl.summary.json", root / "pairs_test.jsonl.summary.json"):
        summary = read_json(path)
        if summary.get("limit_docs") is None and (fold is None or summary.get("fold", fold) == fold):
            minutes = number(summary.get("infer_min"))
            if minutes is not None:
                return Reading(minutes, f"{label(path, root)}:infer_min")
    for name in ("predict.log", "predict_pairs.log", "predictions/predict.log", "predictions/predict_pairs.log"):
        for line, row in reversed(read_lines(root / name)):
            match = re.search(rf"\binfer_min\s*[:=]\s*({Number})|"
                              rf"\binference(?: time)?\s*(?:[:=]|took)\s*({Number})\s*(min\w*|s(?:ec\w*)?)\b", row, re.I)
            if match:
                minutes = number(match[1] or match[2])
                if minutes is not None:
                    if match[3] and match[3].lower().startswith("s"):
                        minutes /= 60
                    return Reading(minutes, f"{name}:{line}")
    return Reading(None, "thiếu infer_min trong log predict hoặc pairs_test.jsonl.summary.json")


def eval_metrics(root: Path, path: Optional[Path], fold: Optional[int]) -> Dict[str, Reading]:
    """Lấy P/R/F1 đúng fold, giữ thang điểm do eval.eval xuất."""
    data = read_json(path) if path is not None else {}
    folds = data.get("folds")
    per_fold = data.get("per_fold")
    if fold is not None and isinstance(folds, list) and folds != [fold]:
        group_path = f"per_fold.{fold}"
        groups = per_fold.get(str(fold), {}) if isinstance(per_fold, dict) and fold in folds else {}
    else:
        group_path = "micro"
        groups = data.get("micro", {})
    result = {}
    for scope in ("all", "intra", "inter"):
        group = groups.get(scope) if isinstance(groups, dict) else None
        metrics = [number(group.get(key)) for key in ("p", "r", "f1")] if isinstance(group, dict) else []
        if metrics and all(value is not None for value in metrics):
            entry = Reading(metrics, f"{label(path, root)}:{group_path}.{scope}.{{p,r,f1}}")
        else:
            where = label(path, root) if path is not None else "file eval của fold"
            entry = Reading(None, f"thiếu {group_path}.{scope}.{{p,r,f1}} trong {where}")
        result[f"results.test_p_r_f1_{scope}"] = entry
    return result


def collect(root: Path, fold: Optional[int], eval_path: Optional[Path]) -> Tuple[Optional[int], Dict[str, Reading]]:
    """Thu thập giá trị và nguồn để hiển thị ở cả hai chế độ CLI."""
    meta = metadata(read_lines(root / "run_meta.txt"))
    fold = resolve_fold(root, fold, eval_path, meta)
    if eval_path is None and fold is not None:
        name = f"fold{fold}.eval.json"
        preferred = root / "predictions/diffusECI" / name
        eval_path = preferred if preferred.is_file() else root / name
    log = root / "train.log"
    if not log.is_file():
        log = root / "train_noprogress.txt"
    lines = read_lines(log)
    gpu, ram = sample_files(root, "gpu"), sample_files(root, "ram")
    best_epoch, best_f1 = train_best(log, lines)
    result = {
        "repo_commit": common_meta([fields["repo_commit"] for fields in meta.values()
                                    if fields.get("repo_commit", (0, "unknown"))[1].lower() != "unknown"],
                                   "thiếu repo_commit trong run_meta.txt"),
        "hardware.gpu": common_meta([entry for fields in meta.values() for key, entry in fields.items()
                                     if key == "gpu" or key.startswith("gpu@")],
                                    "thiếu thông tin GPU trong run_meta.txt"),
        "time.train_min": train_time(meta, log, lines, gpu, ram),
        "time.infer_min": inference(root, fold),
        "checkpoint.best_epoch": best_epoch,
        "results.dev_f1_best_repo_metric": best_f1,
    }
    result.update(memory_fields(meta, gpu, ram))
    result.update(eval_metrics(root, eval_path, fold))
    return fold, result


def main(argv: Optional[List[str]] = None) -> int:
    """In các trường run card mà không thay đổi file input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--eval", type=Path, dest="eval_path")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir():
        parser.exit(1, f"Lỗi: thư mục run không tồn tại: {args.run_dir}\n")
    fold, fields = collect(args.run_dir, args.fold, args.eval_path)
    if fold is None:
        print("Lỗi: không xác định được fold từ run_meta.txt hoặc tên file eval. Hãy truyền --fold K.", file=sys.stderr)
    output = {}
    for key, (value, source) in fields.items():
        digits = 4 if key.startswith("results.") else 1
        if isinstance(value, float):
            value = round(value, digits)
        if isinstance(value, list):
            value = [round(item, digits) for item in value]
        output[key] = {"value": value, "source": source}
        if not args.as_json:
            if isinstance(value, list):
                formatted = "[" + ", ".join(f"{item:.4f}" for item in value) + "]"
            else:
                formatted = json.dumps(value, ensure_ascii=False)
            origin = "không tìm thấy" if value is None else "nguồn"
            print(f"{key}: {formatted}    # {origin}: {source}")
    if args.as_json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    # Console Windows (cp1252) không in được tiếng Việt có dấu.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    sys.exit(main())
