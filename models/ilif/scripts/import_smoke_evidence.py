"""Import one completed Colab smoke run from a Drive ZIP without large binaries."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--template-ref", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    template = subprocess.check_output(
        ["git", "show", args.template_ref + ":runs/TEMPLATE.yaml"], cwd=str(root)).decode()
    keys = re.findall(r"^([a-z_]+):", template, re.MULTILINE)
    if not keys:
        raise ValueError("No run card fields in TV4 template")
    prefix = "ECI_NLP_shared/checkpoints/ilif/fold1/" + args.run + "/"
    session = "ECI_NLP_shared/logs/ilif/" + args.session + "/"
    dest = root / "runs/evidence/ilif_smoke"
    with ZipFile(args.archive) as archive:
        original = archive.read(prefix + "ilif_smoke_fold1.yaml")
        raw = json.loads(original)
        log = archive.read(prefix + "run.log").decode()
        console_name, = [n for n in archive.namelist()
                         if n.startswith(session + "training_" + args.run[-6:] + "_")]
        console = archive.read(console_name).decode()
        if raw["status"] != "completed" or raw["fold"] != 1 or raw["epochs"] != 1:
            raise ValueError("Expected a completed fold 1, epoch 1 smoke run")
        if "END — exit code 0" not in console or "Fold 1:" not in log:
            raise ValueError("Missing successful console/fold completion")
        metrics = {}
        for phase, loss, recall, precision, f1 in re.findall(
                r"Epoch1: (Train|Test|Valid) Loss (\S+) R (\S+) P (\S+) F (\S+)", log):
            metrics[phase.lower()] = dict(loss=float(loss), precision=float(precision),
                                          recall=float(recall), f1=float(f1))
        if set(metrics) != {"train", "test", "valid"}:
            raise ValueError("Incomplete train/test/dev metrics")
        test_line = next(line for line in log.splitlines() if "Epoch1: Test Loss" in line)
        slices = re.search(r"intra(\{.*?\}) cross(\{.*?\})", test_line)
        metrics["test"]["intra"] = ast.literal_eval(slices[1])
        metrics["test"]["inter"] = ast.literal_eval(slices[2])
        split = json.loads(archive.read(prefix + "split_indices.json"))
        if (len(split["train"]), len(split["test"])) != (186, 47):
            raise ValueError("Unexpected split sizes")
        if (set(split["train"]) & set(split["test"]) or
                sorted(split["train"] + split["test"]) != list(range(233))):
            raise ValueError("Split indices must partition the original 233 documents")
        members = {"original_run_card.json": prefix + "ilif_smoke_fold1.yaml",
                   "run_log.txt": prefix + "run.log", "training_console.txt": console_name,
                   "split_indices.json": prefix + "split_indices.json"}
        for name in ("environment", "gpu_check", "inspect_data", "prepare_data"):
            members[name + ".txt"] = session + name + ".log"
        dest.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for target, member in members.items():
            payload = archive.read(member)
            (dest / target).write_bytes(payload)
            manifest[target] = {"zip_member": member, "sha256": hashlib.sha256(payload).hexdigest()}
        checkpoint_member = prefix + "epoch1.pt"
        checkpoint_in_zip = checkpoint_member in archive.namelist()
    (dest / "run_card_template.yaml").write_text(template)
    (dest / "manifest.json").write_text(json.dumps({
        "archive": args.archive.name, "members": manifest,
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "template_source": args.template_ref + ":runs/TEMPLATE.yaml",
        "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "checkpoint_in_zip": checkpoint_in_zip}, indent=2) + "\n")
    card = {key: raw[key] for key in keys}
    card.update(status=raw["status"], epochs=1, started_at=raw["started_at"],
                wall_seconds=raw["wall_seconds"], metrics=metrics,
                environment={key: raw[key] for key in ("python", "torch", "pyg", "cuda", "scatter", "sparse")},
                hyperparameters=raw["hyperparameters"],
                train_documents=raw["train_documents"], test_documents=raw["test_documents"],
                evidence="runs/evidence/ilif_smoke/manifest.json",
                template_source=args.template_ref + ":runs/TEMPLATE.yaml")
    card["notes"] = (raw["notes"] + " Platform: Google Colab. repo_commit remains null because "
                     "the run used an uploaded ZIP without .git; exact source revision cannot be recovered. "
                     "Peak VRAM is torch max_memory_allocated in GiB. Checkpoint save completed according "
                     "to the runner, but the binary is absent from the supplied Drive ZIP. "
                     "Metrics are original upstream direction-sensitive smoke metrics, not an existence benchmark.")
    # JSON is valid YAML; retain numeric precision without adding runtime dependencies.
    (root / "runs/ilif_smoke.yaml").write_text(json.dumps(card, indent=2) + "\n")
    lines = ["# Bằng chứng smoke test iLIF — W1-TV2-03", "",
             "Nguồn: Drive ZIP người chạy cung cấp; chọn lần `" + args.run + "`, không trộn hai lần chạy.", "",
             "Colab Tesla T4, Python 3.7.16, BERT-base-uncased; fold 1, seed 209, 1 epoch, batch size 1.", "",
             "| Chỉ số | Giá trị |", "| --- | ---: |"]
    for label, value in [("Train (phút)", raw["time"]["train_min"]),
                         ("Test inference (phút; không gồm dev)", raw["time"]["infer_min"]),
                         ("Wall time (giây)", raw["wall_seconds"]),
                         ("Peak VRAM (GiB, torch allocated)", raw["peak_vram_gb"]),
                         ("Tham số tổng / trainable", str(raw["params"]["total"]) + " / " + str(raw["params"]["trainable"]))]:
        lines.append("| {} | {} |".format(label, value))
    for phase in ("train", "test", "valid"):
        lines.append("| {} F1 (%) | {:.6f} |".format(phase, metrics[phase]["f1"] * 100))
    lines += ["", "Các số thời gian/VRAM/tham số lấy nguyên từ run card; F1 trích từ log, quy đổi %.",
              "Metric upstream nhạy chiều; dòng ‘5-Fold Avg’ chỉ tổng kết một fold đang chạy.", "",
              "## Trích log gốc để dán vào PR", "", "```text"]
    lines += [line for line in log.splitlines() if any(s in line for s in (
        "Epoch1: Train Loss", "Epoch1: Test Loss", "Epoch1: Valid Loss", "Fold 1:"))]
    lines += [line for line in console.splitlines() if "END — exit code" in line]
    lines += ["```", "", "## Giới hạn truy vết", "",
              "`repo_commit=null` là giá trị gốc: chạy từ ZIP không có Git HEAD. Không gán hash đoán vào lần chạy cũ.",
              "Run card ghi đường dẫn checkpoint và status=completed sau torch.save; ZIP cung cấp không có epoch1.pt nên chưa kiểm hash/nạp lại checkpoint.",
              "Log nguyên byte nằm trong evidence/ilif_smoke/; manifest.json ghi member ZIP và SHA256.", "",
              "## Lệnh tái sinh", "", "```bash",
              "python -m models.ilif.scripts.import_smoke_evidence --archive <Drive-ZIP> --run " + args.run +
              " --session " + args.session + " --template-ref " + args.template_ref, "```", ""]
    (root / "runs/ilif_smoke_summary.md").write_text("\n".join(lines))
    print("Imported completed smoke run; run card and summary written under runs/.")


if __name__ == "__main__":
    main()
