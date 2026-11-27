"""Per-split statistics of the manifest as a Markdown table (for report/sections/data_protocol.md, W3-TV4-02).

    python -m data.scripts.split_stats [--manifest data/manifest]

Rows: dev (dev_topics), test of fold 1..5, llm_subset. Columns: topics, documents, events, intra / inter pairs,
causal intra / inter pairs (and the share of positives), causal pairs found only in .tab (source = tab).

Python 3.7+, standard library only.
"""
import argparse
import collections
import logging
import os
import sys
from typing import Any, Dict, List, Optional

from common import manifest_io

log = logging.getLogger("split_stats")


def split_rows(manifest_dir):
    # type: (str) -> List[Dict[str, Any]]
    docs = {d["doc_id"]: d for d in manifest_io.load_documents(manifest_dir)}
    splits = manifest_io.load_splits(manifest_dir)
    by_doc = collections.defaultdict(list)  # type: Dict[str, List[Dict[str, Any]]]
    for p in manifest_io.load_pairs(manifest_dir):
        by_doc[p["doc_id"]].append(p)

    named = [("dev", [d for d, doc in docs.items() if doc["topic"] in splits["dev_topics"]])]
    named += [("fold %d test" % f["fold"], f["test_docs"]) for f in splits["folds"]]
    named.append(("llm_subset", splits["llm_subset"]["docs"]))
    rows = []
    for name, doc_ids in named:
        c = collections.Counter()  # type: Dict[str, int]
        for d in doc_ids:
            c["events"] += len(docs[d]["events"])
            for p in by_doc[d]:
                t = p["pair_type"]
                c["pairs_" + t] += 1
                c["causal_" + t] += p["label"]
                if p["label"] == 1 and p.get("source") == "tab":
                    c["tab_" + t] += 1
        topics = sorted({docs[d]["topic"] for d in doc_ids}, key=int)
        rows.append(collections.OrderedDict([("split", name), ("topics", ", ".join(topics)), ("docs", len(doc_ids))]
                                            + [(k, c[k]) for k in ("events", "pairs_intra", "pairs_inter",
                                                                   "causal_intra", "causal_inter",
                                                                   "tab_intra", "tab_inter")]))
    return rows


def format_markdown(rows):
    # type: (List[Dict[str, Any]]) -> str
    def pct(a, b):
        return "%.1f%%" % (100.0 * a / b) if b else "-"

    lines = ["| Split | Topics | Docs | Events | Intra pairs | Inter pairs | Causal intra | Causal inter | "
             "Only .tab (intra / inter) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| %s | %s | %d | %d | %d | %d | %d (%s) | %d (%s) | %d / %d |" % (
            r["split"], r["topics"], r["docs"], r["events"], r["pairs_intra"], r["pairs_inter"],
            r["causal_intra"], pct(r["causal_intra"], r["pairs_intra"]),
            r["causal_inter"], pct(r["causal_inter"], r["pairs_inter"]), r["tab_intra"], r["tab_inter"]))
    return "\n".join(lines)


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    p = argparse.ArgumentParser(description="Per-split statistics of the manifest (Markdown)")
    p.add_argument("--manifest", default=os.path.join("data", "manifest"), help="manifest folder")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        print(format_markdown(split_rows(args.manifest)))
    except (IOError, ValueError, KeyError) as exc:
        log.error("cannot read manifest: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
