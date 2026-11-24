"""Export Manifest llm_subset into rich shared adapter JSONL files (offline only)."""
from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_subset(source_dir: Path, output_dir: Path, fold: int = 1):
    from models.dreci.adapters.from_manifest import from_manifest, convert_manifest_to_explorer_pairs
    from common.manifest_io import load_documents, load_pairs

    source_dir, output_dir = source_dir.resolve(), output_dir.resolve()
    documents, pairs = load_documents(str(source_dir)), load_pairs(str(source_dir))
    converted = from_manifest(str(source_dir), fold=fold)
    pair_records = [pair for doc in converted for pair in doc["pairs"]]
    explorer_records = convert_manifest_to_explorer_pairs(documents, pairs)


    source_doc_ids = [d["doc_id"] for d in documents]
    converted_doc_ids = [d["doc_id"] for d in converted]
    if source_doc_ids != converted_doc_ids:
        raise RuntimeError("Document IDs/order changed during conversion")
    if len(pair_records) != len(pairs) or len(explorer_records) != len(pairs):
        raise RuntimeError(f"Pair count mismatch: source={len(pairs)}, adapted={len(pair_records)}, explorer={len(explorer_records)}")
    pair_ids = [p["pair_id"] for p in pair_records]
    if len(pair_ids) != len(set(pair_ids)):
        raise RuntimeError("pair_id collision detected")
    if [p["pair_id"] for p in pair_records] != [p["pair_id"] for p in explorer_records]:
        raise RuntimeError("Pair identity/order mismatch between pair exports")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "adapted_documents.jsonl", converted)
    _write_jsonl(output_dir / "adapted_pairs.jsonl", pair_records)
    _write_jsonl(output_dir / "explorer_pairs.jsonl", explorer_records)
    (output_dir / "adapter_errors.jsonl").write_text("", encoding="utf-8")

    labels = {}
    pair_types = {}
    for p in pairs:
        key = str(p.get("label")); labels[key] = labels.get(key, 0) + 1
        key = str(p.get("pair_type")); pair_types[key] = pair_types.get(key, 0) + 1
    metadata = {
        "adapter_schema": "Rich Pair Adapter Schema v2",
        "adapter": "Manifest -> rich shared schema via models/dreci/adapters/from_manifest.py",
        "source_dir": str(source_dir), "fold": fold,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {"documents": len(converted), "events": sum(len(d["events"]) for d in converted),
                   "pairs": len(pair_records), "labels": labels, "pair_types": pair_types},
        "checks": {"all_source_documents_exported": True, "all_source_pairs_exported": True,
                   "source_pair_count": len(pairs), "converted_pair_count": len(pair_records),
                   "unique_pair_ids": len(pair_ids), "pair_order_preserved": True},
        "outputs": ["adapted_documents.jsonl", "adapted_pairs.jsonl", "explorer_pairs.jsonl", "adapter_errors.jsonl"],
    }
    with (output_dir / "adapter_metadata.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2); f.write("\n")
    return metadata



def main():
    parser = argparse.ArgumentParser(description="Export Manifest subset to Rich Pair Adapter Schema v2")
    parser.add_argument("--source", default="data/llm_subset/fold1_seed42", help="Folder containing documents.jsonl and pairs.jsonl")
    parser.add_argument("--output", default="data/llm_subset/fold1_seed42/adapted", help="Export folder")
    parser.add_argument("--fold", type=int, default=1)
    args = parser.parse_args()
    try:
        metadata = export_subset(Path(args.source), Path(args.output), args.fold)
    except Exception as exc:
        out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_errors.jsonl").write_text(json.dumps({"error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Adapter export failed: {exc}", file=sys.stderr); return 1
    print(json.dumps(metadata["counts"], ensure_ascii=False, indent=2))
    print(f"Export completed: {Path(args.output).resolve()}"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
