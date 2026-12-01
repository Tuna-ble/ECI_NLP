
"""Shared pair identity helper for Rich Pair Adapter V2 and legacy records."""


def get_pair_id(item):
    return get_pair_id_from_events(item)


def get_pair_id_from_events(item):
    """Return the project's stable ID, allowing legacy event-key records."""
    events_id = item.get("events_id")

    if not isinstance(events_id, (list, tuple)) or len(events_id) != 2:
        events_id = [item.get("e1"), item.get("e2")]

    if not isinstance(events_id, (list, tuple)) or len(events_id) != 2:
        raise ValueError(f"Invalid events_id/e1/e2 for pair: {events_id}")

    event1_id, event2_id = events_id
    if not event1_id or not event2_id:
        raise ValueError(f"Missing event ID: {events_id}")

    doc_id = item.get("doc_id")
    if doc_id:
        return f"{doc_id}::{event1_id}::{event2_id}"

    return f"{event1_id}|{event2_id}"