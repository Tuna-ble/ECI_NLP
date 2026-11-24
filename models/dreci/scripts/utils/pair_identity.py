
"""Shared pair identity helper for Rich Pair Adapter V2 and legacy records."""


def get_pair_id(item):
    """Return a document-scoped pair ID, with legacy fallback."""
    events_id = item.get("events_id")

    if not isinstance(events_id, (list, tuple)) or len(events_id) != 2:
        raise ValueError(f"Invalid events_id for pair: {events_id}")

    event1_id, event2_id = events_id

    if event1_id is None or event2_id is None:
        raise ValueError(f"Missing event ID in events_id: {events_id}")

    doc_id = item.get("doc_id")

    if doc_id:
        return f"{doc_id}::{event1_id}::{event2_id}"

    # Legacy records without doc_id
    return f"{event1_id}|{event2_id}"
