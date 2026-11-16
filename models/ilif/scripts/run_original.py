"""Run one original upstream fold for the W1 smoke test without editing upstream."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--seed", type=int, default=209)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-path", required=True, type=Path)
    cli = parser.parse_args()
    output = cli.output_dir.resolve()
    if not os.environ.get("ECI_DRIVE_DIR"):
        parser.error("Set ECI_DRIVE_DIR to the shared Drive directory")
    drive = Path(os.environ["ECI_DRIVE_DIR"]).resolve()
    if drive not in output.parents:
        parser.error("output-dir must be a child directory of ECI_DRIVE_DIR")
    output.mkdir(parents=True, exist_ok=False)
    card = {"model": "ilif", "setting": "original", "data": "esc_v0.9",
            "upstream_commit": "d89b0267051183da52d59ac5bb8d2b3fa775c8eb",
            "seed": cli.seed, "fold": cli.fold, "epochs": 1, "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "train_seconds": None, "inference_seconds": None, "gpu": None,
            "parameters_total": None, "parameters_trainable": None, "peak_vram_bytes": None,
            "output_dir": str(output), "checkpoint": None,
            "repo_commit": None, "llm": None, "log": str(output / "run.log"),
            "notes": "W1 smoke test; upstream direction-sensitive metric; not existence benchmark. infer_min measures test only, excluding dev. Later isolated folds do not reproduce the RNG state of a sequential five-fold run."}
    try:
        card["repo_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parents[3]),
            stderr=subprocess.DEVNULL, universal_newlines=True).strip()
    except subprocess.CalledProcessError:
        card["notes"] += " Source directory has no readable Git HEAD."
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(str(output / "run.log")), logging.StreamHandler()])
    model_ref = []
    try:
        import torch
        import torch_geometric
        import torch_scatter
        import torch_sparse
        if sys.version_info[:2] != (3, 7) or torch.__version__ != "1.13.1+cu117":
            raise RuntimeError("Expected Python 3.7 and torch 1.13.1+cu117; see SETUP.md")
        if torch_geometric.__version__ != "2.1.0" and torch_geometric.__version__ != "2.1.0.post1":
            raise RuntimeError("Expected PyG 2.1.0.post1")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for W1 acceptance")
        for split in ("train", "dev"):
            path = cli.cache_path / ("EventStoryLine_bert_intra_and_inter_" + split + "_features.pkl")
            if not path.is_file():
                raise FileNotFoundError(str(path))
        card.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                    pyg=torch_geometric.__version__, cuda=torch.version.cuda,
                    scatter=torch_scatter.__version__, sparse=torch_sparse.__version__)
        upstream = Path(__file__).resolve().parents[1] / "upstream"
        sys.path.insert(0, str(upstream))
        spec = importlib.util.spec_from_file_location("ilif_upstream", str(upstream / "main.py"))
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        # Author pickle stores __main__.ESC_features, even when used from a module.
        setattr(sys.modules["__main__"], "ESC_features", original.ESC_features)
        sys.argv = ["main.py", "--epoch", "1", "--seed", str(cli.seed),
                    "--cache_path", str(cli.cache_path.resolve()), "--beta_intra", "0.3", "--beta_inter", "0.7"]
        args = original.parse_args()
        args.device = torch.device("cuda")
        card["hyperparameters"] = {k: v for k, v in vars(args).items() if k != "device"}
        original.setup_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        real_kfold = original.KFold

        class SelectedFold:
            def __init__(self, **kwargs):
                self.splitter = real_kfold(**kwargs)

            def split(self, dataset):
                for number, indices in enumerate(self.splitter.split(dataset), 1):
                    if number == cli.fold:
                        card["train_documents"] = len(indices[0])
                        card["test_documents"] = len(indices[1])
                        (output / "split_indices.json").write_text(json.dumps({
                            "train": indices[0].tolist(), "test": indices[1].tolist()}))
                        yield indices

        original.KFold = SelectedFold
        real_model = original.MODEL_CLASSES["bert"][1]

        def make_model(args):
            model = real_model(args)
            model_ref.append(model)
            card["parameters_total"] = sum(p.numel() for p in model.parameters())
            card["parameters_trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            return model

        def timed(fn, field):
            def call(*args, **kwargs):
                torch.cuda.synchronize()
                before = time.perf_counter()
                result = fn(*args, **kwargs)
                torch.cuda.synchronize()
                card[field] = (card[field] or 0.0) + time.perf_counter() - before
                return result
            return call

        original.train_epoch = timed(original.train_epoch, "train_seconds")
        original.test_epoch = timed(original.test_epoch, "inference_seconds")
        # Upstream enumerates this single yielded fold as 1; make its logs unambiguous.
        original.printlog = lambda message, printout=True: logging.info(
            str(message).replace("Fold 1", "Fold {}".format(cli.fold)))
        tokenizer = original.MODEL_CLASSES["bert"][2].from_pretrained(args.model_name, add_special_tokens=True)
        processor = original.ESC_processor(args, tokenizer, original.printlog)
        original.cross_validation(args, make_model, processor)
        checkpoint = output / "epoch1.pt"
        torch.save({"model_state_dict": model_ref[0].state_dict(), "seed": cli.seed,
                    "fold": cli.fold, "epoch": 1}, str(checkpoint))
        card.update(status="completed", checkpoint=str(checkpoint),
                    peak_vram_bytes=torch.cuda.max_memory_allocated())
    except Exception as exc:
        card.update(status="failed", error="{}: {}".format(type(exc).__name__, exc))
        logging.exception("Original smoke test failed")
        raise
    finally:
        card["wall_seconds"] = time.perf_counter() - started
        card["hardware"] = {"gpu": card.pop("gpu"), "platform": platform.platform(),
                            "ram_gb": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3}
        train, infer = card.pop("train_seconds"), card.pop("inference_seconds")
        card["time"] = {"train_min": None if train is None else train / 60,
                        "infer_min": None if infer is None else infer / 60}
        card["params"] = {"total": card.pop("parameters_total"), "trainable": card.pop("parameters_trainable")}
        peak = card.pop("peak_vram_bytes")
        card["peak_vram_gb"] = None if peak is None else peak / 1024 ** 3
        # JSON is a YAML 1.2 subset; no PyYAML dependency in the old environment.
        (output / "ilif_smoke_fold{}.yaml".format(cli.fold)).write_text(json.dumps(card, indent=2) + "\n")


if __name__ == "__main__":
    main()
