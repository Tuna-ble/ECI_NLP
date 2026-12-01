"""Vanilla prompt for causal relation detection, adapted from the provided baseline."""


def base_question(source: str, target: str) -> str:
    return f"Question: Is there a causal relationship between {source} and {target}?"


def mark_event_context(words, events) -> str:
    """Mark source/target event token indices in context without changing token order."""
    if len(events) != 2:
        raise ValueError("Expected exactly two event spans (source, target)")
    labels = ("source event", "target event")
    token_marks = {}
    for label, span in zip(labels, events):
        if not isinstance(span, list) or not span:
            raise ValueError(f"Invalid span for {label}: {span!r}")
        indices = sorted(set(span))
        if any(not isinstance(i, int) or i < 0 or i >= len(words) for i in indices):
            raise ValueError(f"Out-of-range token index in {label}: {indices}")
        # Mark each contiguous segment; this also safely handles discontinuous spans.
        segments = []
        start = previous = indices[0]
        for i in indices[1:]:
            if i == previous + 1:
                previous = i
            else:
                segments.append((start, previous))
                start = previous = i
        segments.append((start, previous))
        for start, end in segments:
            token_marks.setdefault(start, []).append(f"<{label}>")
            token_marks.setdefault(end + 1, []).append(f"</{label}>")
    output = []
    for i, word in enumerate(words):
        output.extend(token_marks.get(i, []))
        output.append(word)
    output.extend(token_marks.get(len(words), []))
    return " ".join(output)


def build_prompt(context: str, source: str, target: str) -> str:
    input_eci = f"Text: {context}\n Source: {source}\n Target: {target}\n"
    return input_eci + base_question(source, target)
