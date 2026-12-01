"""Offline prompt-construction check for the first two llm_subset documents (no API)."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/evidence/w3_tv3_01_offline_smoke_2docs/w3_tv3_01_offline_smoke_2docs.md"


def main():
    from common.manifest_io import load_documents, load_pairs
    from models.dreci.adapters.from_manifest import convert_manifest_to_explorer_pairs
    from models.baselines.llm_prompting.adapter import build_prompt_records, load_templates
    split = json.loads((ROOT / "data/manifest/splits.json").read_text(encoding="utf-8"))
    doc_ids = split["llm_subset"]["docs"][:2]
    records = convert_manifest_to_explorer_pairs(load_documents(str(ROOT / "data/manifest")),
                                                 load_pairs(str(ROOT / "data/manifest")), doc_ids=doc_ids)
    first_by_doc = {}
    for row in records:
        first_by_doc.setdefault(row["doc_id"], row)
    pairs = [first_by_doc[doc_id] for doc_id in doc_ids]
    baseline = build_prompt_records(pairs, load_templates())
    prompt_path = ROOT / "models/dreci/scripts/agent1/prompt_explorer.py"
    spec = importlib.util.spec_from_file_location("smoke_explorer_prompts", prompt_path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    lines = ["# Offline prompt-construction smoke test — 2 llm_subset documents", "",
             f"- Document IDs in split order: `{doc_ids}`", "- Methods: Dr.ECI Explorer (3 prompt variants), Vanilla, CoT", 
             "- API calls: **0**. This checks input/prompt construction only, not API inference.", ""]
    prompt_count = 0
    for i, row in enumerate(pairs, 1):
        words = row["words"]
        source = " ".join(words[t] for t in row["events"][0])
        target = " ".join(words[t] for t in row["events"][1])
        marked = words.copy()
        for t in row["events"][0]: marked[t] = f"<source event>{marked[t]}<source event>"
        for t in row["events"][1]: marked[t] = f"<target event>{marked[t]}<target event>"
        context = " ".join(marked)
        variants = {
            "Dr.ECI / causal": module.causal(source, target, context) + module.vanilla_formal,
            "Dr.ECI / causation": module.causation(source, target, context) + module.vanilla_formal,
            "Dr.ECI / causality": module.causality(source, target, context) + module.vanilla_formal,
            "Vanilla": baseline["vanilla"][i-1]["prompt"],
            "CoT": baseline["cot"][i-1]["prompt"],
        }
        lines.extend([f"## Document {i}: `{row['doc_id']}`", "", f"- Pair ID: `{row['pair_id']}`", 
                    f"- Source span: `{source}`", f"- Target span: `{target}`", ""])
        for method, prompt_text in variants.items():
            prompt_count += 1
            lines.extend([f"### {method}", "", "```text", prompt_text.rstrip(), "```", ""])
        lines.extend(["- Offline construction succeeded for all five prompt forms.", ""])
    lines.extend([f"## Summary", "", f"- Documents: {len(pairs)}", f"- Prompt records rendered: {prompt_count}",
                 "- No API/model calls or token cost.", ""])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Offline prompt construction passed for {len(pairs)} docs, {prompt_count} prompts. Evidence: {OUT}")

if __name__ == "__main__":
    main()
