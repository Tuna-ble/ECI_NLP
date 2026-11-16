"""Build the data manifest (documents.jsonl, pairs.jsonl, splits.json) from ESC CAT-XML.

    python -m data.scripts.build_manifest --esc-version v1.5   # -> data/manifest/          (main manifest)
    python -m data.scripts.build_manifest --esc-version v0.9   # -> data/checks/manifest_v0.9/  (pair-rule check only)

Draft rules of manifest v0.2 (fold assignment is NOT final, see data/README.md):
- event   = markable ACTION_* / NEG_ACTION_* with at least one token_anchor; span = first..last anchor (inclusive)
- pairs   = every unordered pair of events in a document, e1 before e2
- label   = 1 iff the two events are joined (either direction) by a causal link (relType PRECONDITION or
            FALLING_ACTION) from EITHER source, as in the DiffusECI reader (diffus_ie/data_modules/data_reader.py):
              xml: PLOT_LINK in the CAT-XML file
              tab: line of evaluation_format/full_corpus/<v>/event_mentions_extended/<topic>/<doc>.tab, i.e. PLOT_LINK
                   extended by ECB+ event coreference. A .tab mention is matched to the first event (XML order) whose
                   token_anchor t_ids (in XML order) are exactly the mention's t_ids; unmatched lines are skipped
                   and counted.
- source  = only on label-1 pairs: "xml" if the pair has an XML link, else "tab"
- splits  = topics sorted numerically; last 2 -> dev; the other 20 -> 5 folds of 4 consecutive topics
            TODO(verify): compare fold assignment with DiffusECI / iLIF code in week 2.

Python 3.7+, standard library only. Reads data/raw/esc_<version>/ and data/raw/esc_<version>_tab/
(see data/scripts/download_esc.py). --no-tab gives the XML-only labels of manifest v0.1, for comparison.
"""
import argparse
import collections
import glob
import hashlib
import json
import logging
import os
import re
import sys
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

from common import manifest_io

MANIFEST_VERSION = "0.2"
CAUSAL_RELTYPES = ("PRECONDITION", "FALLING_ACTION")
EVENT_TAG_PREFIXES = ("ACTION_", "NEG_ACTION_")
N_DEV_TOPICS = 2
N_FOLDS = manifest_io.N_FOLDS
PAIR_TYPES = manifest_io.PAIR_TYPES
LLM_SUBSET_FOLD = 1
LLM_SUBSET_SEED = 42
DEFAULT_OUT = {"v1.5": os.path.join("data", "manifest"), "v0.9": os.path.join("data", "checks", "manifest_v0.9")}
DATASET_NAME = {"v1.5": "ESC v1.5", "v0.9": "ESC v0.9"}
# Numbers reported by the papers for ESC v0.9 (sprint 1, card W1-TV4-03).
PAPER_V09 = collections.OrderedDict([("documents", 258), ("topics", 22), ("events", 5334),
                                     ("causal_intra", 1770), ("causal_inter", 3855)])

log = logging.getLogger("build_manifest")


# ----------------------------------------------------------------------------------------------- parsing
def doc_sort_key(path):
    # type: (str) -> Tuple[int, int, str]
    """'.../1/1_10ecbplus.xml.xml' -> (1, 10, name): topic, then document number, numerically."""
    name = os.path.basename(path)
    m = re.match(r"(\d+)_(\d+)", name)
    if not m:
        return (sys.maxsize, sys.maxsize, name)
    return (int(m.group(1)), int(m.group(2)), name)


def parse_document(path, topic):
    # type: (str, str) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], Dict[Tuple[int, ...], str]]
    """Return (document row, causal XML links, per-document counters, {anchor t_ids in XML order: event_id})."""
    root = ET.parse(path).getroot()
    doc_name = root.get("doc_name") or os.path.basename(path)
    doc_id = doc_name[:-len(".xml")] if doc_name.endswith(".xml") else doc_name

    tokens = {}  # type: Dict[str, Tuple[int, int, str]]
    by_sent = collections.defaultdict(dict)  # type: Dict[int, Dict[int, str]]
    for t in root.iter("token"):
        s, n = int(t.get("sentence")), int(t.get("number"))
        text = t.text or ""
        tokens[t.get("t_id")] = (s, n, text)
        by_sent[s][n] = text
    n_sent = max(by_sent) + 1 if by_sent else 0
    sentences = []  # type: List[List[str]]
    for s in range(n_sent):
        row = by_sent.get(s, {})
        if sorted(row) != list(range(len(row))) or not row:
            raise ValueError("%s: sentence %d has missing token numbers" % (path, s))
        sentences.append([row[n] for n in range(len(row))])

    raw_events = []  # type: List[Tuple[int, int, int, int, str, str]]
    span_of_mid = {}  # type: Dict[str, Tuple[int, ...]]
    mids_in_order = []  # type: List[str]
    counters = collections.Counter()  # type: Dict[str, int]
    for m in root.find("Markables"):
        if not m.tag.startswith(EVENT_TAG_PREFIXES):
            continue
        anchors = [tokens[a.get("t_id")] for a in m.findall("token_anchor")]
        if not anchors:
            counters["event_markables_without_anchor"] += 1
            continue
        sents = set(a[0] for a in anchors)
        if len(sents) != 1:
            raise ValueError("%s: event m_id=%s spans several sentences" % (path, m.get("m_id")))
        nums = sorted(a[1] for a in anchors)
        if nums != list(range(nums[0], nums[-1] + 1)):
            counters["events_non_contiguous"] += 1
        trigger = " ".join(a[2] for a in sorted(anchors, key=lambda a: a[1]))
        raw_events.append((anchors[0][0], nums[0], nums[-1], int(m.get("m_id")), m.get("m_id"), trigger))
        span_of_mid[m.get("m_id")] = tuple(int(a.get("t_id")) for a in m.findall("token_anchor"))
        mids_in_order.append(m.get("m_id"))
    raw_events.sort()

    events = []  # type: List[Dict[str, Any]]
    eid_of_mid = {}  # type: Dict[str, str]
    for k, (s, a, b, _, mid, trig) in enumerate(raw_events, 1):
        eid = "e%d" % k
        eid_of_mid[mid] = eid
        events.append(collections.OrderedDict([("event_id", eid), ("sent_id", s), ("token_start", a),
                                               ("token_end", b), ("trigger", trig)]))

    links = []  # type: List[Dict[str, Any]]
    relations = root.find("Relations")
    for r in (relations.findall("PLOT_LINK") if relations is not None else []):
        counters["plot_links"] += 1
        rel = r.get("relType") or ""
        origin = r.get("origin")
        counters["plot_links_reltype_" + (rel or "EMPTY")] += 1
        if origin is not None:
            counters["plot_links_origin_" + origin] += 1
        if rel not in CAUSAL_RELTYPES:
            continue
        src, tgt = r.find("source"), r.find("target")
        e1 = eid_of_mid.get(src.get("m_id")) if src is not None else None
        e2 = eid_of_mid.get(tgt.get("m_id")) if tgt is not None else None
        if e1 is None or e2 is None or e1 == e2:
            counters["causal_links_skipped_not_event_pair"] += 1
            continue
        links.append({"e1": e1, "e2": e2, "relType": rel, "origin": origin, "source": "xml"})

    # .tab mentions are matched like DiffusECI's find_m_id: first event (XML order) with exactly these anchors
    eid_of_span = {}  # type: Dict[Tuple[int, ...], str]
    for mid in mids_in_order:
        eid_of_span.setdefault(span_of_mid[mid], eid_of_mid[mid])

    doc = collections.OrderedDict([("doc_id", doc_id), ("topic", topic), ("sentences", sentences),
                                   ("events", events)])
    return doc, links, counters, eid_of_span


def read_tab_links(path, eid_of_span):
    # type: (str, Dict[Tuple[int, ...], str]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]
    """Causal links of one .tab file; each line is '<t_id>_<t_id>...<TAB><t_id>_...<TAB><relType>'."""
    links = []  # type: List[Dict[str, Any]]
    counters = collections.Counter()  # type: Dict[str, int]
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 3:
                raise ValueError("%s:%d: expected 3 tab-separated fields" % (path, lineno))
            counters["tab_lines"] += 1
            rel = parts[2].strip()
            if rel not in CAUSAL_RELTYPES:
                counters["tab_lines_reltype_" + (rel or "EMPTY")] += 1
                continue
            try:
                spans = [tuple(int(t) for t in x.strip().split("_")) for x in parts[:2]]
            except ValueError:
                raise ValueError("%s:%d: bad token id list" % (path, lineno))
            e1, e2 = eid_of_span.get(spans[0]), eid_of_span.get(spans[1])
            if e1 is None or e2 is None or e1 == e2:
                counters["tab_lines_skipped_not_event_pair"] += 1
                continue
            links.append({"e1": e1, "e2": e2, "relType": rel, "origin": None, "source": "tab"})
    return links, counters


def build_pairs(doc, links):
    # type: (Dict[str, Any], List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]
    """All unordered event pairs of a document; returns (pairs, number of duplicate XML causal links).

    `links` holds XML links (source "xml") and .tab links (source "tab"). A pair is positive if any link joins it;
    its source is "xml" when at least one of those links comes from the XML file, else "tab"."""
    source_of = {}  # type: Dict[frozenset, str]
    dup = 0
    for l in links:
        key = frozenset([l["e1"], l["e2"]])
        if l["source"] == "xml":
            if source_of.get(key) == "xml":
                dup += 1
            source_of[key] = "xml"
        else:
            source_of.setdefault(key, "tab")
    events = doc["events"]
    pairs = []
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            a, b = events[i], events[j]
            dist = b["sent_id"] - a["sent_id"]
            src = source_of.get(frozenset([a["event_id"], b["event_id"]]))
            row = collections.OrderedDict([
                ("doc_id", doc["doc_id"]), ("e1", a["event_id"]), ("e2", b["event_id"]),
                ("pair_type", "intra" if dist == 0 else "inter"), ("sent_dist", dist),
                ("label", 0 if src is None else 1)])
            if src is not None:
                row["source"] = src
            pairs.append(row)
    return pairs, dup


def build_splits(docs, dataset):
    # type: (List[Dict[str, Any]], str) -> Dict[str, Any]
    topics = sorted(set(d["topic"] for d in docs), key=int)
    if len(topics) != N_DEV_TOPICS + 4 * N_FOLDS:
        raise ValueError("expected %d topics, found %d" % (N_DEV_TOPICS + 4 * N_FOLDS, len(topics)))
    dev_topics = topics[-N_DEV_TOPICS:]
    cv_topics = topics[:-N_DEV_TOPICS]
    per_fold = len(cv_topics) // N_FOLDS
    docs_of = collections.defaultdict(list)  # type: Dict[str, List[str]]
    for d in docs:
        docs_of[d["topic"]].append(d["doc_id"])
    folds = []
    for k in range(N_FOLDS):
        test_topics = cv_topics[k * per_fold:(k + 1) * per_fold]
        test = [x for t in test_topics for x in docs_of[t]]
        train = [x for t in cv_topics if t not in test_topics for x in docs_of[t]]
        folds.append(collections.OrderedDict([("fold", k + 1), ("train_docs", train), ("test_docs", test)]))
    return collections.OrderedDict([
        ("version", MANIFEST_VERSION), ("dataset", dataset), ("dev_topics", dev_topics), ("folds", folds),
        # llm_subset.docs is chosen in week 2 (budget); left empty in v0.1
        ("llm_subset", collections.OrderedDict([("fold", LLM_SUBSET_FOLD), ("docs", []),
                                                ("selection_seed", LLM_SUBSET_SEED)]))])


# ----------------------------------------------------------------------------------------------- stats
def compute_stats(docs, pairs, counters, splits):
    # type: (List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int], Dict[str, Any]) -> Dict[str, Any]
    st = collections.OrderedDict()  # type: Dict[str, Any]
    st["documents"] = len(docs)
    st["topics"] = len(set(d["topic"] for d in docs))
    st["events"] = sum(len(d["events"]) for d in docs)
    st["pairs_intra"] = sum(1 for p in pairs if p["pair_type"] == "intra")
    st["pairs_inter"] = sum(1 for p in pairs if p["pair_type"] == "inter")
    st["causal_intra"] = sum(1 for p in pairs if p["pair_type"] == "intra" and p["label"] == 1)
    st["causal_inter"] = sum(1 for p in pairs if p["pair_type"] == "inter" and p["label"] == 1)
    st["causal_total"] = st["causal_intra"] + st["causal_inter"]
    for t in PAIR_TYPES:
        for src in ("xml", "tab"):
            st["causal_%s_source_%s" % (t, src)] = sum(
                1 for p in pairs if p["pair_type"] == t and p.get("source") == src)
    for k in sorted(counters):
        st[k] = counters[k]
    st["dev_topics"] = splits["dev_topics"]
    st["fold_test_topics"] = [sorted(set(d["topic"] for d in docs if d["doc_id"] in set(f["test_docs"])), key=int)
                              for f in splits["folds"]]
    return st


def stats_markdown(stats, esc_version, ref, ref_label, use_tab):
    # type: (Dict[str, Any], str, Optional[Dict[str, Any]], str, bool) -> str
    """Markdown table of `stats`; with `ref`, add a reference column and the difference (this - ref)."""
    # ASCII only: this text is also printed to consoles that may not be UTF-8 (Windows cp1252)
    lines = ["# Manifest statistics - %s (manifest v%s)" % (DATASET_NAME[esc_version], MANIFEST_VERSION), "",
             "Generated by `python -m data.scripts.build_manifest --esc-version %s`. Do not edit by hand." % esc_version,
             ("Causal pairs: XML PLOT_LINK + .tab links (PLOT_LINK extended by ECB+ coreference); "
              "causal_<type>_source_tab = positive pairs found only in .tab." if use_tab else
              "Causal pairs: XML PLOT_LINK only (--no-tab, v0.1 rule; no coreference expansion)."), ""]
    if ref:
        lines += ["| Statistic | This manifest | %s | Diff |" % ref_label, "|---|---:|---:|---:|"]
    else:
        lines += ["| Statistic | This manifest |", "|---|---:|"]
    keys = list(stats) + [k for k in (ref or {}) if k not in stats]
    for k in keys:
        v = stats.get(k, 0)
        if isinstance(v, list):
            continue
        if ref:
            r = ref.get(k)
            lines.append("| %s | %d | %s | %s |" % (k, v, "" if r is None else r, "" if r is None else "%+d" % (v - r)))
        else:
            lines.append("| %s | %d |" % (k, v))
    lines += ["", "Dev topics: %s" % ", ".join(stats["dev_topics"])]
    for k, t in enumerate(stats["fold_test_topics"], 1):
        lines.append("Fold %d test topics: %s" % (k, ", ".join(t)))
    return "\n".join(lines) + "\n"


def sha256_file(path):
    # type: (str) -> str
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    # type: (List[str]) -> int
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--esc-version", choices=["v1.5", "v0.9"], default="v1.5")
    p.add_argument("--raw-dir", default=os.path.join("data", "raw"), help="folder holding esc_v1.5/ and esc_v0.9/")
    p.add_argument("--out", default=None, help="output folder (default: data/manifest for v1.5, "
                                               "data/checks/manifest_v0.9 for v0.9)")
    p.add_argument("--no-tab", action="store_true",
                   help="labels from XML PLOT_LINK only (v0.1 rule); for comparison, never for the shared manifest")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    src = os.path.join(args.raw_dir, "esc_" + args.esc_version)
    tab_dir = os.path.join(args.raw_dir, "esc_%s_tab" % args.esc_version)
    if not args.no_tab and not os.path.isdir(tab_dir):
        log.error("%s not found; run python -m data.scripts.download_esc first (or pass --no-tab)", tab_dir)
        return 1
    out = args.out or DEFAULT_OUT[args.esc_version]
    files = sorted(glob.glob(os.path.join(src, "*", "*.xml")), key=doc_sort_key)
    if not files:
        log.error("no XML files under %s; run python -m data.scripts.download_esc first", src)
        return 1

    docs, pairs = [], []  # type: List[Dict[str, Any]], List[Dict[str, Any]]
    counters = collections.Counter()  # type: Dict[str, int]
    for f in files:
        topic = os.path.basename(os.path.dirname(f))
        doc, links, c, eid_of_span = parse_document(f, topic)
        counters.update(c)
        if not args.no_tab:
            tab = os.path.join(tab_dir, topic, os.path.basename(f).replace(".xml.xml", ".tab"))
            if os.path.exists(tab):
                tab_links, tc = read_tab_links(tab, eid_of_span)
                links = links + tab_links
                counters.update(tc)
            else:
                counters["documents_without_tab"] += 1
        doc_pairs, dup = build_pairs(doc, links)
        counters["causal_links_duplicate_pair"] += dup
        docs.append(doc)
        pairs.extend(doc_pairs)
    splits = build_splits(docs, DATASET_NAME[args.esc_version])

    if not os.path.isdir(out):
        os.makedirs(out)
    manifest_io.write_jsonl(os.path.join(out, manifest_io.DOCUMENTS_FILE), docs)
    manifest_io.write_jsonl(os.path.join(out, manifest_io.PAIRS_FILE), pairs)
    manifest_io.write_json(os.path.join(out, manifest_io.SPLITS_FILE), splits)
    with open(os.path.join(out, "VERSION"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(MANIFEST_VERSION + "\n")
    with open(os.path.join(out, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as fh:
        for name in (manifest_io.DOCUMENTS_FILE, manifest_io.PAIRS_FILE, manifest_io.SPLITS_FILE):
            fh.write("%s  %s\n" % (sha256_file(os.path.join(out, name)), name))

    errors = manifest_io.validate_manifest(out)
    for e in errors[:20]:
        log.error(e)
    if errors:
        log.error("manifest in %s is INVALID (%d errors)", out, len(errors))
        return 1

    stats = compute_stats(docs, pairs, counters, splits)
    manifest_io.write_json(os.path.join(out, "stats.json"), stats)
    if args.esc_version == "v0.9":
        ref, ref_label = PAPER_V09, "Paper (v0.9)"  # type: Optional[Dict[str, Any]], str
    else:
        ref, ref_label = None, ""
        ref_path = os.path.join(DEFAULT_OUT["v0.9"], "stats.json")
        if os.path.exists(ref_path):
            with open(ref_path, encoding="utf-8") as fh:
                ref = {k: v for k, v in json.load(fh).items() if not isinstance(v, list)}
            ref_label = "v0.9 (%s)" % ref_path.replace(os.sep, "/")
        else:
            log.warning("%s not found: build v0.9 first to get the v1.5 - v0.9 comparison", ref_path)
    md = stats_markdown(stats, args.esc_version, ref, ref_label, not args.no_tab)
    with open(os.path.join(out, "STATS.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md)
    sys.stdout.write(md)
    log.info("wrote %d documents, %d pairs to %s (schema OK)", len(docs), len(pairs), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
