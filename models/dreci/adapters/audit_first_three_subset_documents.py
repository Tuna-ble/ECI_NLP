"""Offline prompt audit for the first three llm_subset documents, in split order."""
from __future__ import annotations
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPLITS = ROOT / "data/manifest/splits.json"
MANIFEST = ROOT / "data/manifest"
PROMPT_PATH = ROOT / "models/dreci/scripts/agent1/prompt_explorer.py"
OUT = ROOT / "runs/evidence/w3_tv3_01_prompt_audit_first3/w3_tv3_01_prompt_audit_first3.md"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().casefold()



def load_prompt_module():
    spec = importlib.util.spec_from_file_location("audit_prompt_explorer", PROMPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load prompt module: {PROMPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module



def main():
    from common.manifest_io import load_documents, load_pairs
    from models.dreci.adapters.from_manifest import convert_manifest_to_explorer_pairs
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    doc_ids = splits["llm_subset"]["docs"][:3]
    docs = load_documents(str(MANIFEST))
    pairs = load_pairs(str(MANIFEST))
    records = convert_manifest_to_explorer_pairs(docs, pairs, doc_ids=doc_ids)
    first_pair_by_doc = {}
    for row in records:
        first_pair_by_doc.setdefault(row["doc_id"], row)
    if list(first_pair_by_doc) != doc_ids:
        raise RuntimeError(f"Audit records not in requested document order: {list(first_pair_by_doc)}")
    prompt = load_prompt_module()
    lines = [
        "# Explorer Prompt Audit — first 3 llm_subset documents",
        "",
        f"- Split source: `data/manifest/splits.json` → `llm_subset.docs`",
        f"- Document IDs (ordered): `{doc_ids}`",
        "- Scope: first pair of each document; all three Explorer prompt variants.",
        "- Mode: offline; no model/API calls.",
        "",
    ]
    alignment_results = []
    for i, doc_id in enumerate(doc_ids, 1):
        row = first_pair_by_doc[doc_id]
        words = row["words"]
        e1idx, e2idx = row["events"]
        source = " ".join(words[t] for t in e1idx)
        target = " ".join(words[t] for t in e2idx)
        source_trigger_manifest = row.get("event1", {}).get("trigger", "")
        target_trigger_manifest = row.get("event2", {}).get("trigger", "")
        source_trigger_span = row.get("event1", {}).get("trigger_from_span", "")
        target_trigger_span = row.get("event2", {}).get("trigger_from_span", "")
        source_span_ok = normalize(source) == normalize(source_trigger_span)
        target_span_ok = normalize(target) == normalize(target_trigger_span)
        source_metadata_ok = normalize(source) == normalize(source_trigger_manifest)
        target_metadata_ok = normalize(target) == normalize(target_trigger_manifest)
        marked = words.copy()
        for idx in e1idx:
            marked[idx] = f"<source event>{marked[idx]}<source event>"
        for idx in e2idx:
            marked[idx] = f"<target event>{marked[idx]}<target event>"
        context = " ".join(marked)
        formal = prompt.vanilla_formal
        variants = {
            "causal": prompt.causal(source, target, context),
            "causation": prompt.causation(source, target, context),
            "causality": prompt.causality(source, target, context),
        }
        alignment_results.append({"doc_id": doc_id, "pair_id": row["pair_id"],
                                 "source_span_match": source_span_ok, "target_span_match": target_span_ok,
                                 "source_manifest_match": source_metadata_ok, "target_manifest_match": target_metadata_ok})
        lines.extend([
            f"## Document {i}: `{doc_id}`",
            "",
            f"- Pair ID: `{row['pair_id']}`",
            f"- Source trigger reconstructed from spans: `{source}`",
            f"- Source trigger manifest field: `{source_trigger_manifest}`",
            f"- Source trigger normalized from span: `{source_trigger_span}`",
            f"- Source span/normalized trigger alignment: **{'MATCH' if source_span_ok else 'MISMATCH'}**",
            f"- Source span/manifest field alignment: **{'MATCH' if source_metadata_ok else 'MISMATCH'}**",
            f"- Target trigger reconstructed from spans: `{target}`",
            f"- Target trigger manifest field: `{target_trigger_manifest}`",
            f"- Target trigger normalized from span: `{target_trigger_span}`",
            f"- Target span/normalized trigger alignment: **{'MATCH' if target_span_ok else 'MISMATCH'}**",
            f"- Target span/manifest field alignment: **{'MATCH' if target_metadata_ok else 'MISMATCH'}**",
            "",
            "### Marked context",
            "",
            "```text",
            context,
            "```",
            "",
        ])
        for variant, text in variants.items():
            lines.extend([f"### Prompt variant `{variant}`", "", "**System**", "", "```text", prompt.system.rstrip(), "```", "", "**User**", "", "```text", (text + formal).rstrip(), "```", ""])
    lines.extend([
        "## Audit conclusion",
        "",
        f"- Span-to-normalized-trigger checks: {sum(x['source_span_match'] and x['target_span_match'] for x in alignment_results)}/{len(alignment_results)} pairs matched both triggers.",
        f"- Manifest trigger text matches reconstructed spans: {sum(x['source_manifest_match'] and x['target_manifest_match'] for x in alignment_results)}/{len(alignment_results)} pairs.",
        "- `3_1ecbplus` event 1: manifest trigger is `Pulls On`, while token span/normalized trigger is `Pulls Gun On`; Explorer prompts use token spans and the mismatch is preserved as an audit finding.",
        "- This check verifies span/trigger alignment and prompt construction; it does not replace human review of causal interpretation.",
        "- No API call was made.",
        "",
    ])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote audit: {OUT}")
    for item in alignment_results:
        print(item)

if __name__ == "__main__":
    main()
