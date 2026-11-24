"""Convert Manifest records into rich shared adapter records.


The adapter is data-only: no prompt construction, model calls or predictions.
Source document/event/pair fields are preserved; normalized fields are added.
"""
from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

from common import manifest_io


class ManifestAdapterError(ValueError):
    """Raised when Manifest input cannot be safely converted."""



def _validate_input(documents: List[Dict[str, Any]], pairs: List[Dict[str, Any]]) -> None:
    # tri_causal_label is adapter-side optional metadata and not part of the
    # canonical Manifest pair contract.
    canonical_pairs = [
        ({k: v for k, v in p.items() if k != "tri_causal_label"} if isinstance(p, dict) else p)
        for p in pairs
    ]
    errors = manifest_io.validate_documents(documents) + manifest_io.validate_pairs(canonical_pairs, documents)
    if errors:
        raise ManifestAdapterError("Invalid Manifest input:\n- " + "\n- ".join(errors))


def _flatten_document(doc: Dict[str, Any]):
    sentences = copy.deepcopy(doc["sentences"])
    words: List[str] = []
    sentence_offsets: List[int] = []
    offset = 0
    for sentence in sentences:
        sentence_offsets.append(offset)
        words.extend(sentence)
        offset += len(sentence)

    events: Dict[str, Dict[str, Any]] = {}
    for raw_event in doc["events"]:
        event = copy.deepcopy(raw_event)  # retain every source event field
        sid = event["sent_id"]
        start = sentence_offsets[sid] + event["token_start"]
        end = sentence_offsets[sid] + event["token_end"]  # inclusive
        if not (0 <= start <= end < len(words)):
            raise ManifestAdapterError(
                f"{doc['doc_id']} event {event.get('event_id')} maps to invalid flat span [{start}, {end}]"
            )
        event.update(flat_start=start, flat_end=end, flat_span=list(range(start, end + 1)))
        events[event["event_id"]] = event
    return sentences, words, events



def _pair_id(doc_id: str, e1: str, e2: str) -> str:
    """Stable ID; event IDs are document-local, so doc_id is part of the key."""
    return f"{doc_id}::{e1}::{e2}"



def _rich_pair(doc_id: str, topic: Any, pair: Dict[str, Any], words: List[str],
               events: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    e1, e2 = pair["e1"], pair["e2"]
    ev1, ev2 = copy.deepcopy(events[e1]), copy.deepcopy(events[e2])
    result = copy.deepcopy(pair)  # preserve all original pair fields, incl. source/optional fields
    result.update({
        "doc_id": doc_id,
        "topic": topic,
        "pair_id": _pair_id(doc_id, e1, e2),
        "events_id": [e1, e2],
        "event1": ev1,
        "event2": ev2,
        "words": copy.deepcopy(words),
        "events": [copy.deepcopy(ev1["flat_span"]), copy.deepcopy(ev2["flat_span"])],
        "tri_causal_label": pair.get("tri_causal_label"),
        "bi_causal_label": pair.get("label"),
    })
    return result



def convert_manifest(
    documents: List[Dict[str, Any]],
    pairs: List[Dict[str, Any]],
    *, doc_ids: Optional[Iterable[str]] = None, fold: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return document-centric rich records, with one pair record per pair."""
    _validate_input(documents, pairs)
    if fold is not None and (isinstance(fold, bool) or not isinstance(fold, int) or not 1 <= fold <= 5):
        raise ManifestAdapterError("fold must be an integer from 1 to 5, or None")

    docs_by_id = {d["doc_id"]: d for d in documents}
    if doc_ids is None:
        selected = [d["doc_id"] for d in documents]
    else:
        selected = list(doc_ids)
        if any(not isinstance(x, str) or not x for x in selected):
            raise ManifestAdapterError("doc_ids must contain non-empty strings")
        if len(selected) != len(set(selected)):
            raise ManifestAdapterError("doc_ids contains duplicates")
        unknown = [x for x in selected if x not in docs_by_id]
        if unknown:
            raise ManifestAdapterError(f"unknown doc_ids: {unknown}")

    pairs_by_doc = defaultdict(list)
    for pair in pairs:
        pairs_by_doc[pair["doc_id"]].append(pair)

    output = []
    for doc_id in selected:
        source = docs_by_id[doc_id]
        sentences, words, events = _flatten_document(source)
        rich_pairs = [_rich_pair(doc_id, source.get("topic"), p, words, events)
                      for p in pairs_by_doc[doc_id]]
        metadata = {"fold": fold} if fold is not None else {}
        record = copy.deepcopy(source)  # preserve all document-level source fields
        record.update({"sentences": sentences, "words": words, "events": events,
                      "pairs": rich_pairs, "metadata": metadata})
        output.append(record)
    return output



def convert_manifest_to_explorer_pairs(
    documents: List[Dict[str, Any]], pairs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Create one rich Explorer-compatible record per pair (pair-centric JSONL)."""
    _validate_input(documents, pairs)
    docs_by_id = {d["doc_id"]: d for d in documents}
    flattened = {doc_id: _flatten_document(doc) for doc_id, doc in docs_by_id.items()}
    output = []
    for pair in pairs:
        doc_id = pair["doc_id"]
        source_doc = docs_by_id[doc_id]
        sentences, words, events = flattened[doc_id]
        rich = _rich_pair(doc_id, source_doc.get("topic"), pair, words, events)
        # Preserve all source document information as pair-level context too.
        rich["sentences"] = copy.deepcopy(sentences)
        rich["document_events"] = copy.deepcopy(events)
        # Explorer's legacy interface remains unchanged: events are flat inclusive
        # token-index lists and words is the flattened token sequence.
        output.append(rich)
    return output



def from_manifest(manifest_dir: str, *, doc_ids: Optional[Iterable[str]] = None,
                  fold: Optional[int] = None) -> List[Dict[str, Any]]:
    documents = manifest_io.load_documents(manifest_dir)
    pairs = manifest_io.load_pairs(manifest_dir)
    return convert_manifest(documents, pairs, doc_ids=doc_ids, fold=fold)
