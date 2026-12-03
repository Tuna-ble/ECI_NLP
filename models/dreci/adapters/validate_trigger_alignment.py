"""Validate trigger token selection/alignment for the first 3 llm_subset documents.

Trigger text is a potentially discontinuous token selection inside token_start/token_end;
never reconstruct it by taking the whole inclusive span.
Offline checker: no API calls.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path


def find_root() -> Path:
    # Normal project placement: models/dreci/adapters/validate_trigger_alignment.py
    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parents]:
        if (candidate / "data/manifest/splits.json").is_file() and (candidate / "common/manifest_io.py").is_file():
            return candidate
    # Useful when the script is copied to a temporary folder for validation.
    env_root = Path(__import__("os").environ.get("ECI_NLP_ROOT", ""))
    if env_root and (env_root / "data/manifest/splits.json").is_file():
        return env_root.resolve()
    raise RuntimeError("Cannot locate ECI_NLP project root. Place this script in the repo or set ECI_NLP_ROOT.")


ROOT = find_root()
sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "data/manifest"
SPLITS = MANIFEST / "splits.json"
NOTES = ROOT / "models/dreci/NOTES.md"
REPORT = ROOT / "runs/evidence/w3_tv3_01_trigger_alignment_3docs/w3_tv3_01_trigger_alignment_3docs.md"
EXPECTED_DOCS = 3
EXPECTED_PAIRS = 1423



def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().casefold()



def select_trigger_tokens(sentence: list[str], event: dict) -> tuple[list[int], str]:
    """Select only trigger tokens, in order, within the annotated start/end region.



    The annotation trigger may be discontinuous (e.g. ``Pulls On`` inside
    ``Pulls Gun On``). Match trigger tokens as an ordered subsequence of the
    inclusive candidate span; do not include intervening non-trigger tokens.
    """
    trigger_tokens = str(event.get("trigger", "")).split()
    start, end = event["token_start"], event["token_end"]
    candidates = sentence[start:end + 1]
    selected: list[int] = []
    cursor = 0
    for trigger_token in trigger_tokens:
        found = None
        for i in range(cursor, len(candidates)):
            if norm(candidates[i]) == norm(trigger_token):
                found = i
                break
        if found is None:
            return [], f"trigger token {trigger_token!r} not found in candidate span {candidates!r}"
        selected.append(start + found)
        cursor = found + 1
    return selected, ""



def append_prompt_samples(doc_ids, docs_by_id, adapted):
    """Write two prompt examples using trigger-selected tokens (not full spans)."""
    import importlib.util
    prompt_path = ROOT / "models/dreci/scripts/agent1/prompt_explorer.py"
    spec = importlib.util.spec_from_file_location("audit_explorer_prompt", prompt_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    samples = []
    for doc_id in doc_ids[:2]:
        row = next(r for r in adapted if r["doc_id"] == doc_id)
        doc = docs_by_id[doc_id]
        event_lookup = {e["event_id"]: e for e in doc["events"]}
        words = row["words"]
        selected = []
        for event_id in row["events_id"][:2]:
            event = event_lookup[event_id]
            indices, err = select_trigger_tokens(doc["sentences"][event["sent_id"]], event)
            if err:
                raise RuntimeError(f"Cannot make prompt sample for {doc_id}/{event_id}: {err}")
            # Convert sentence-relative trigger token positions to flattened word indices.
            offset = sum(len(s) for s in doc["sentences"][:event["sent_id"]])
            selected.append([offset + i for i in indices])
        source = " ".join(words[t] for t in selected[0])
        target = " ".join(words[t] for t in selected[1])
        marked = list(words)
        for t in selected[0]: marked[t] = f"<source event>{marked[t]}<source event>"
        for t in selected[1]: marked[t] = f"<target event>{marked[t]}<target event>"
        prompt = module.causal(source, target, " ".join(marked)) + module.vanilla_formal
        samples.append((doc_id, row["pair_id"], prompt.strip()))
    marker = "<!-- W3-TV3-01_TRIGGER_AUDIT_SAMPLES_START -->"
    end_marker = "<!-- W3-TV3-01_TRIGGER_AUDIT_SAMPLES_END -->"
    if not NOTES.exists():
        return
    notes = NOTES.read_text(encoding="utf-8")
    block = [marker, "", "## Prompt Audit — two representative samples", "",
             "Samples use trigger-token selection, not the full inclusive token span.", ""]
    for i, (doc_id, pair_id, prompt) in enumerate(samples, 1):
        block.extend([f"### Sample {i}: `{doc_id}`", f"Pair ID: `{pair_id}`", "", "```text", prompt, "```", ""])
    block.append(end_marker)
    content = "\n".join(block)
    if marker in notes and end_marker in notes:
        notes = notes[:notes.index(marker)] + content + "\n" + notes[notes.index(end_marker) + len(end_marker):]
    elif marker in notes:
        notes = notes[:notes.index(marker)] + content + "\n"
    else:
        notes = notes.rstrip() + "\n\n" + content + "\n"
    NOTES.write_text(notes, encoding="utf-8")


def main() -> int:
    from common.manifest_io import load_documents, load_pairs
    from models.dreci.adapters.from_manifest import convert_manifest_to_explorer_pairs

    split = json.loads(SPLITS.read_text(encoding="utf-8"))
    doc_ids = split["llm_subset"]["docs"][:EXPECTED_DOCS]
    documents = load_documents(str(MANIFEST))
    pairs = load_pairs(str(MANIFEST))
    docs_by_id = {d["doc_id"]: d for d in documents}
    subset_pairs = [p for p in pairs if p["doc_id"] in set(doc_ids)]
    adapted = convert_manifest_to_explorer_pairs(documents, pairs, doc_ids=doc_ids)
    append_prompt_samples(doc_ids, docs_by_id, adapted)
    errors: list[str] = []

    if len(doc_ids) != EXPECTED_DOCS:
        errors.append(f"Expected {EXPECTED_DOCS} docs, got {len(doc_ids)}")
    if len(subset_pairs) != EXPECTED_PAIRS:
        errors.append(f"Expected {EXPECTED_PAIRS} pairs, got {len(subset_pairs)}")
    expected_order = [(p["doc_id"], p["e1"], p["e2"]) for p in subset_pairs]
    actual_order = [(p["doc_id"], p["events_id"][0], p["events_id"][1]) for p in adapted]
    if actual_order != expected_order:
        errors.append("Pair order/identity mismatch against Manifest filtered in llm_subset.docs order")

    checked_events = 0
    source_errors = target_errors = sent_errors = span_errors = 0
    selected_examples = []
    for doc_id in doc_ids:
        doc = docs_by_id[doc_id]
        event_lookup = {e["event_id"]: e for e in doc["events"]}
        doc_adapted = [r for r in adapted if r["doc_id"] == doc_id]
        for row in doc_adapted:
            for role, event_id, event_num in (("source", row["events_id"][0], 1), ("target", row["events_id"][1], 2)):
                expected = event_lookup[event_id]
                sentence = doc["sentences"][expected["sent_id"]]
                selected, selection_error = select_trigger_tokens(sentence, expected)
                checked_events += 1
                if selection_error:
                    errors.append(f"{doc_id} {event_id} {role}: {selection_error}")
                    if role == "source": source_errors += 1
                    else: target_errors += 1
                    continue
                reconstructed = " ".join(sentence[i] for i in selected)
                if norm(reconstructed) != norm(expected["trigger"]):
                    errors.append(f"{doc_id} {event_id} {role} trigger reconstruction mismatch: expected={expected['trigger']!r} actual={reconstructed!r}")
                    if role == "source": source_errors += 1
                    else: target_errors += 1

                event_obj = row[f"event{event_num}"]
                if event_obj.get("sent_id") != expected.get("sent_id"):
                    errors.append(f"{doc_id} {row['pair_id']} {role} sent_id mismatch: expected={expected.get('sent_id')} actual={event_obj.get('sent_id')}")
                    sent_errors += 1
                expected_span = (expected["token_start"], expected["token_end"])
                if (event_obj.get("token_start"), event_obj.get("token_end")) != expected_span:
                    errors.append(f"{doc_id} {row['pair_id']} {role} event span mapping mismatch")
                    span_errors += 1
                span_width = expected["token_end"] - expected["token_start"] + 1
                if doc_id == doc_ids[0] and len(selected_examples) < 3:
                    selected_examples.append((event_id, expected["trigger"], reconstructed, selected, sentence, False))
                if span_width > len(selected) and not any(item[5] for item in selected_examples):
                    selected_examples.append((event_id, expected["trigger"], reconstructed, selected, sentence, True))

    lines = ["# Trigger Alignment Validation — first 3 llm_subset documents", "",
              f"- Documents: {len(doc_ids)}", f"- Document IDs: `{', '.join(doc_ids)}`",
              f"- Pair records checked: {len(adapted)}", f"- Event trigger selections checked: {checked_events}",
              f"- Source trigger selection errors: {source_errors}", f"- Target trigger selection errors: {target_errors}",
              f"- sent_id mismatches: {sent_errors}", f"- Span mapping errors: {span_errors}", f"- Total errors: {len(errors)}", "",
              "## Trigger selection examples", ""]
    for event_id, trigger, reconstructed, indices, sentence, is_discontinuous in selected_examples:
        label = " (discontinuous trigger example)" if is_discontinuous else ""
        lines.append(f"- `{event_id}`{label}: annotated trigger `{trigger}` | reconstructed `{reconstructed}` | selected token indices `{indices}`")
    lines += ["", "## Errors", ""]
    lines += errors if errors else ["None."]
    lines += ["", f"**Result: {'PASS' if not errors else 'FAIL'}**", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Documents checked: {len(doc_ids)}")
    print(f"Pair records checked: {len(adapted)}")
    print(f"Event trigger selections checked: {checked_events}")
    print(f"Source trigger selection errors: {source_errors}")
    print(f"Target trigger selection errors: {target_errors}")
    print(f"sent_id mismatches: {sent_errors}")
    print(f"Span mapping errors: {span_errors}")
    print(f"Errors: {len(errors)}")
    print(f"Result: {'PASS' if not errors else 'FAIL'}")
    print(f"Evidence: {REPORT.relative_to(ROOT)}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
