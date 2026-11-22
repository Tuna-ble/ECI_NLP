"""Convert Manifest records to Shared Adapter Schema v1.

This module is data-only: it does not build prompts, call models, run pipeline
stages, or produce predictions.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

from common import manifest_io

PAIR_OUTPUT_FIELDS = ("e1", "e2", "pair_type", "sent_dist", "label")

class ManifestAdapterError(ValueError):
    """Raised when Manifest input cannot be converted without data loss."""

def _validate_input(documents: List[Dict[str, Any]], pairs: List[Dict[str, Any]]) -> None:
    doc_errors = manifest_io.validate_documents(documents)
    # Shared Adapter v1 optionally carries tri_causal_label. The Manifest contract
    # does not define this field, so strip it only for canonical pair validation
    # while preserving it in adapter output if supplied.
    canonical_pairs = [
        ({k: v for k, v in pair.items() if k != "tri_causal_label"}
         if isinstance(pair, dict) else pair)
        for pair in pairs
    ]
    pair_errors = manifest_io.validate_pairs(canonical_pairs, documents)
    errors = doc_errors + pair_errors
    if errors:
        raise ManifestAdapterError("Invalid Manifest input:\n- " + "\n- ".join(errors))

def convert_manifest(
    documents: List[Dict[str, Any]],
    pairs: List[Dict[str, Any]],
    *,
    doc_ids: Optional[Iterable[str]] = None,
    fold: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Convert Manifest data to document-centric Shared Adapter Schema v1.

    If ``doc_ids`` is provided, output document order follows that iterable.
    Otherwise documents retain their input order. Pairs retain their source order
    within each document. ``fold`` is optional caller context stored as metadata.
    """
    _validate_input(documents, pairs)

    if fold is not None and (
        isinstance(fold, bool) or not isinstance(fold, int) or not 1 <= fold <= 5
    ):
        raise ManifestAdapterError("fold must be an integer from 1 to 5, or None")

    documents_by_id = {doc["doc_id"]: doc for doc in documents}
    if doc_ids is None:
        selected_ids = [doc["doc_id"] for doc in documents]
    else:
        selected_ids = list(doc_ids)
        if any((not isinstance(doc_id, str) or not doc_id) for doc_id in selected_ids):
            raise ManifestAdapterError("doc_ids must contain non-empty strings")
        if len(selected_ids) != len(set(selected_ids)):
            raise ManifestAdapterError("doc_ids contains duplicates")
        unknown = [doc_id for doc_id in selected_ids if doc_id not in documents_by_id]
        if unknown:
            raise ManifestAdapterError("unknown doc_ids: %s" % unknown)

    pairs_by_doc = defaultdict(list)
    for pair in pairs:
        pairs_by_doc[pair["doc_id"]].append(pair)

    output = []
    for doc_id in selected_ids:
        source_doc = documents_by_id[doc_id]
        sentences = copy.deepcopy(source_doc["sentences"])
        words = []
        sentence_offsets = []
        offset = 0
        for sentence in sentences:
            sentence_offsets.append(offset)
            words.extend(sentence)
            offset += len(sentence)

        mapped_events = {}
        for event in source_doc["events"]:
            sent_id = event["sent_id"]
            token_start = event["token_start"]
            token_end = event["token_end"]  # Manifest contract: inclusive.
            flat_start = sentence_offsets[sent_id] + token_start
            flat_end = sentence_offsets[sent_id] + token_end
            # Explicit bounds check after validation, protecting mapping code
            # against future changes to validation or input shape.
            if not (0 <= flat_start <= flat_end < len(words)):
                raise ManifestAdapterError(
                    "%s event %s maps to invalid flat span [%d, %d] for %d tokens"
                    % (doc_id, event["event_id"], flat_start, flat_end, len(words))
                )
            mapped_events[event["event_id"]] = {
                "event_id": event["event_id"],
                "sent_id": sent_id,
                "token_start": token_start,
                "token_end": token_end,
                "flat_start": flat_start,
                "flat_end": flat_end,
                "trigger": event["trigger"],
            }

        mapped_pairs = []
        for pair in pairs_by_doc[doc_id]:
            mapped_pair = {key: pair[key] for key in PAIR_OUTPUT_FIELDS}
            mapped_pair["tri_causal_label"] = pair.get("tri_causal_label")
            # `source` is annotation provenance metadata, not a model feature.
            if "source" in pair:
                mapped_pair["source"] = pair["source"]
            mapped_pairs.append(mapped_pair)

        metadata = {}
        if fold is not None:
            metadata["fold"] = fold
        output.append({
            "doc_id": source_doc["doc_id"],
            "topic": source_doc["topic"],
            "sentences": sentences,
            "words": words,
            "events": mapped_events,
            "pairs": mapped_pairs,
            "metadata": metadata,
        })
    return output

def from_manifest(
    manifest_dir: str,
    *,
    doc_ids: Optional[Iterable[str]] = None,
    fold: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load and convert a Manifest folder using the project's Manifest IO helpers."""
    documents = manifest_io.load_documents(manifest_dir)
    pairs = manifest_io.load_pairs(manifest_dir)
    return convert_manifest(documents, pairs, doc_ids=doc_ids, fold=fold)
