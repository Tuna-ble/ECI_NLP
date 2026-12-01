"""Export a split from Manifest into rich shared adapter JSONL files (offline)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_subset_doc_ids(splits_path: Path, subset_name: str = "llm_subset") -> tuple[int, list[str]]:
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    subset = splits.get(subset_name)
    if not isinstance(subset, dict):
        raise ValueError(f"Missing split '{subset_name}' in {splits_path}")
    docs = subset.get("docs")
    fold = subset.get("fold", 1)
    if not isinstance(docs, list) or not docs or any(not isinstance(x, str) or not x for x in docs):
        raise ValueError(f"Split '{subset_name}' must contain a non-empty docs list")
    if len(docs) != len(set(docs)):
        raise ValueError(f"Split '{subset_name}' contains duplicate document IDs")
    if isinstance(fold, bool) or not isinstance(fold, int) or not 1 <= fold <= 5:
        raise ValueError(f"Split '{subset_name}' has invalid fold: {fold!r}")
    return fold, docs


def export_subset(source_dir: Path, output_dir: Path, fold: int = 1, doc_ids=None):
    from models.dreci.adapters.from_manifest import from_manifest, convert_manifest_to_explorer_pairs
    from common.manifest_io import load_documents, load_pairs

    source_dir, output_dir = source_dir.resolve(), output_dir.resolve()
    documents, pairs = load_documents(str(source_dir)), load_pairs(str(source_dir))
    if doc_ids is None:
        doc_ids = [d["doc_id"] for d in documents]
    doc_ids = list(doc_ids)
    converted = from_manifest(str(source_dir), doc_ids=doc_ids, fold=fold)
    pair_records = [pair for doc in converted for pair in doc["pairs"]]
    explorer_records = convert_manifest_to_explorer_pairs(documents, pairs, doc_ids=doc_ids)

    source_doc_ids = [d["doc_id"] for d in documents]
    converted_doc_ids = [d["doc_id"] for d in converted]
    if converted_doc_ids != doc_ids:
        raise RuntimeError("Document IDs/order changed during conversion")
    source_pairs_by_doc = {doc_id: sum(1 for p in pairs if p["doc_id"] == doc_id) for doc_id in doc_ids}
    expected_pair_count = sum(source_pairs_by_doc.values())
    if len(pair_records) != expected_pair_count or len(explorer_records) != expected_pair_count:
        raise RuntimeError(
            f"Pair count mismatch: expected={expected_pair_count}, adapted={len(pair_records)}, "
            f"explorer={len(explorer_records)}"
        )
    pair_ids = [p["pair_id"] for p in pair_records]
    if len(pair_ids) != len(set(pair_ids)):
        raise RuntimeError("pair_id collision detected")
    if [p["pair_id"] for p in pair_records] != [p["pair_id"] for p in explorer_records]:
        raise RuntimeError("Pair identity/order mismatch between pair exports")
    if [p["doc_id"] for p in pair_records] != [
        doc_id for doc_id in doc_ids for _ in range(source_pairs_by_doc[doc_id])
    ]:
        raise RuntimeError("Pair document order does not match split docs")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "adapted_documents.jsonl", converted)
    _write_jsonl(output_dir / "adapted_pairs.jsonl", pair_records)
    _write_jsonl(output_dir / "explorer_pairs.jsonl", explorer_records)
    (output_dir / "adapter_errors.jsonl").write_text("", encoding="utf-8")



    labels, pair_types = {}, {}
    for p in pair_records:
        key = str(p.get("label")); labels[key] = labels.get(key, 0) + 1
        key = str(p.get("pair_type")); pair_types[key] = pair_types.get(key, 0) + 1
    metadata = {
        "adapter_schema": "Rich Pair Adapter Schema v2",
        "adapter": "Manifest -> rich shared schema via models/dreci/adapters/from_manifest.py",
        "source_dir": str(source_dir), "fold": fold,
        "selected_doc_ids": doc_ids,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {"documents": len(converted), "events": sum(len(d["events"]) for d in converted),
                   "pairs": len(pair_records), "labels": labels, "pair_types": pair_types},
        "checks": {"all_selected_documents_exported": True, "all_selected_pairs_exported": True,
                   "source_pair_count": expected_pair_count, "converted_pair_count": len(pair_records),
                   "unique_pair_ids": len(pair_ids), "pair_order_matches_split_docs": True,
                   "pair_order_preserved_within_document": True},
        "outputs": ["adapted_documents.jsonl", "adapted_pairs.jsonl", "explorer_pairs.jsonl", "adapter_errors.jsonl"],
    }
    with (output_dir / "adapter_metadata.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2); f.write("\n")
    return metadata



def main():
    parser = argparse.ArgumentParser(description="Export a Manifest split to Rich Pair Adapter Schema v2")
    parser.add_argument("--source", default="data/manifest", help="Manifest directory")
    parser.add_argument("--splits", default="data/manifest/splits.json", help="Split definitions JSON")
    parser.add_argument("--subset", default="llm_subset", help="Split key in splits.json")
    parser.add_argument("--output", default="data/llm_subset/fold1_seed42/adapted", help="Ignored/local output directory")
    args = parser.parse_args()
    try:
        fold, doc_ids = load_subset_doc_ids(Path(args.splits), args.subset)
        metadata = export_subset(Path(args.source), Path(args.output), fold, doc_ids=doc_ids)
    except Exception as exc:
        out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_errors.jsonl").write_text(
            json.dumps({"error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False) + "\n",
            encoding="utf-8"
        )
        print(f"Adapter export failed: {exc}", file=sys.stderr); return 1
    print(json.dumps(metadata["counts"], ensure_ascii=False, indent=2))
    print(f"Export completed: {Path(args.output).resolve()}")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
