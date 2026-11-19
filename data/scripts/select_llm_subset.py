"""Select a whole-document prefix of shuffled ESC v1.5 fold 1 within a USD cap."""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import logging
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

from common import manifest_io
from data.scripts.build_manifest import sha256_file


def positive_usd(value):
    try:
        amount = Decimal(value)
    except InvalidOperation:
        raise ValueError("Invalid USD amount: %r" % value)
    if not amount.is_finite() or amount <= 0:
        raise ValueError("USD amount must be positive and finite: %r" % value)
    return amount


def fold_counts(root, docs):
    counts = {doc: Counter() for doc in docs}
    for pair in manifest_io.read_jsonl(root / manifest_io.PAIRS_FILE):
        doc = pair["doc_id"]
        if doc in counts:
            kind = pair["pair_type"]
            counts[doc]["pairs"] += 1
            counts[doc][kind] += 1
            counts[doc]["positive_" + kind] += pair["label"]
    return counts


def select_prefix(order, counts, cap, price):
    selected = []
    totals = Counter()
    for doc in order:
        if (totals["pairs"] + counts[doc]["pairs"]) * price > cap:
            break
        selected.append(doc)
        totals.update(counts[doc])
    return selected, totals


def write_subset(root, splits, selected, fold, seed):
    split_path = root / manifest_io.SPLITS_FILE
    sums_path = root / "SHA256SUMS"
    # Only one selector may update the two files at a time.
    lock = root / ".select_llm_subset.lock"
    lock.mkdir()
    try:
        original = split_path.read_bytes()
        if manifest_io.load_splits(root) != splits:
            raise ValueError("splits.json changed during selection; retry")
        checksums = sums_path.read_bytes().splitlines(keepends=True)
        matches = [i for i, line in enumerate(checksums)
                   if line.split()[1:] == [b"splits.json"]]
        if len(matches) != 1:
            raise ValueError("Expected exactly one splits.json entry in SHA256SUMS")
        with TemporaryDirectory(dir=root) as tmp:
            backup = Path(tmp) / "previous.json"
            backup.write_bytes(original)
            staged = Path(tmp) / split_path.name
            manifest_io.write_json(staged, dict(splits, llm_subset={
                "fold": fold, "docs": selected, "selection_seed": seed}))
            checksums[matches[0]] = ("%s  splits.json\n" % sha256_file(staged)).encode("ascii")
            staged_sums = Path(tmp) / sums_path.name
            staged_sums.write_bytes(b"".join(checksums))
            staged.replace(split_path)
            try:
                errors = manifest_io.validate_manifest(root)
                if errors:
                    raise ValueError(errors[0])
                staged_sums.replace(sums_path)
            except BaseException:
                backup.replace(split_path)
                raise
    finally:
        lock.rmdir()


def print_row(cap, n_docs, totals, price, fold_pairs):
    n_pairs = totals["pairs"]
    pct = 100.0 * n_pairs / fold_pairs if fold_pairs else 0.0
    print("%s\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%.2f" % (
        cap, n_docs, n_pairs, totals["intra"], totals["inter"],
        totals["positive_intra"], totals["positive_inter"], format(n_pairs * price, "f"), pct))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest"))
    caps = parser.add_mutually_exclusive_group(required=True)
    caps.add_argument("--cap-usd", help="budget for the selected documents")
    caps.add_argument("--dry-run-caps", help="comma-separated budgets to compare")
    parser.add_argument("--cost-per-pair-usd", required=True,
                        help="combined estimated cost of all LLM methods")
    parser.add_argument("--fold", type=int, choices=[1], default=1)
    parser.add_argument("--seed", type=int, choices=[42], default=42)
    parser.add_argument("--write", action="store_true", help="save the selected subset")
    args = parser.parse_args(argv)
    if args.write and args.dry_run_caps is not None:
        parser.error("--write requires --cap-usd")
    try:
        price = positive_usd(args.cost_per_pair_usd)
        budgets = [positive_usd(v) for v in (args.dry_run_caps.split(",")
                   if args.dry_run_caps is not None else [args.cap_usd])]
        errors = manifest_io.validate_manifest(args.manifest)
        if errors:
            raise ValueError(errors[0])
        splits = manifest_io.load_splits(args.manifest)
        if splits["dataset"] != "ESC v1.5":
            raise ValueError("Selection requires the ESC v1.5 manifest")
        docs = sorted(splits["folds"][args.fold - 1]["test_docs"])
        if len(set(docs)) != len(docs):
            raise ValueError("Duplicate test document in fold 1")
        random.Random(args.seed).shuffle(docs)
        counts = fold_counts(args.manifest, docs)
        full = Counter()
        for summary in counts.values():
            full.update(summary)
        print("cap_usd\tdocs\tpairs\tintra\tinter\tpos_intra\tpos_inter\tcost_usd\tpct_fold_pairs")
        any_selected = False
        for cap in budgets:
            selected, totals = select_prefix(docs, counts, cap, price)
            print_row(cap, len(selected), totals, price, full["pairs"])
            any_selected = any_selected or bool(selected)
        print_row("full", len(docs), full, price, full["pairs"])
        if not any_selected:
            raise ValueError("No whole document fits the requested budget(s)")
        if args.write:
            write_subset(args.manifest, splits, selected, args.fold, args.seed)
    except (OSError, ValueError) as exc:
        logging.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
