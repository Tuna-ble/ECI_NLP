"""Compare the pair lists used by the model repos with the manifest built by build_manifest.py (ESC v0.9).

For every document the repo's event spans are mapped onto manifest events, the pairs are keyed as
(doc_id, e_a, e_b) with e_a before e_b, and the two pair sets and their labels are compared.

    python -m data.scripts.check_pairs --manifest data/checks/manifest_v0.9 \
        --repo diffusECI=data/checks/diffusECI_pairs_fold1.jsonl [--repo ilif=<path>] \
        --out data/checks/report.md [--json data/checks/report.json]

Repo pair files follow docs/contracts.md section 9. The output is deterministic (no timestamps).
Python 3.7+, standard library only.
"""
import argparse
import hashlib
import logging
import os
import sys
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from common import manifest_io

log = logging.getLogger("check_pairs")

MODEL_IDS = ("diffusECI", "ilif")
MODEL_NAMES = {"diffusECI": "DiffusECI", "ilif": "iLIF"}
METHODS = ("exact", "start", "trigger", "unmatched", "ambiguous")
EXAMPLE_METHODS = ("start", "trigger", "unmatched", "ambiguous")
MISMATCH_KINDS = ("only_repo", "only_manifest", "repo1_man0", "repo0_man1")
PAIR_VERDICT_COUNTERS = ("unmatched", "ambiguous", "unknown_doc", "only_repo", "only_manifest")
LABEL_VERDICT_COUNTERS = ("repo1_man0", "repo0_man1")
VERDICT_COUNTERS = PAIR_VERDICT_COUNTERS + LABEL_VERDICT_COUNTERS
MAX_METHOD_EXAMPLES = 10
TOP_DOCS = 20
DETAIL_DOCS = 5
DETAIL_PAIRS = 5
CROSS_DOC_ROWS = 30
CROSS_PAIR_ROWS = 20
CAUSES_FILE = "report_causes.md"


# ----------------------------------------------------------------------------------------------- helpers
def norm_text(s):
    # type: (Any) -> str
    return " ".join(str(s if s is not None else "").split())


def topic_of(doc_id):
    # type: (str) -> str
    return str(doc_id).split("_", 1)[0]


def topic_sort_key(t):
    # type: (str) -> Tuple[int, Any]
    return (0, int(t)) if t.isdigit() else (1, t)


def display_path(path):
    # type: (str) -> str
    """Relative path (forward slashes) if the path lies under the cwd, else only the file name."""
    ab = os.path.abspath(path)
    cwd = os.path.abspath(os.getcwd())
    try:
        inside = os.path.commonpath([ab, cwd]) == cwd
    except ValueError:  # different drives
        inside = False
    if inside:
        return os.path.relpath(ab, cwd).replace(os.sep, "/")
    return os.path.basename(ab)


def file_info(path):
    # type: (str) -> Dict[str, Any]
    h = hashlib.sha256()
    lines = 0
    with open(path, "rb") as f:
        for line in f:
            h.update(line)
            if line.strip():
                lines += 1
    return {"file": display_path(path), "lines": lines, "sha256_12": h.hexdigest()[:12]}


def span_str(span):
    # type: (Any) -> str
    return "[%s]" % ",".join(str(x) for x in span)


def key_order(k):
    # type: (Tuple[str, str]) -> Tuple[int, int]
    return (manifest_io.event_index(k[0]), manifest_io.event_index(k[1]))


# ----------------------------------------------------------------------------------------------- manifest side
class DocIndex(object):
    """Event lookups for one manifest document."""

    def __init__(self, doc):
        # type: (Dict[str, Any]) -> None
        self.doc_id = doc["doc_id"]
        self.events = OrderedDict()  # type: Dict[str, Dict[str, Any]]
        self.by_span = {}  # type: Dict[Tuple[int, int, int], List[str]]
        self.by_start = {}  # type: Dict[Tuple[int, int], List[str]]
        self.by_sent = {}  # type: Dict[int, List[str]]
        for ev in doc["events"]:
            eid = ev["event_id"]
            self.events[eid] = ev
            self.by_span.setdefault((ev["sent_id"], ev["token_start"], ev["token_end"]), []).append(eid)
            self.by_start.setdefault((ev["sent_id"], ev["token_start"]), []).append(eid)
            self.by_sent.setdefault(ev["sent_id"], []).append(eid)

    def span_of(self, eid):
        # type: (str) -> List[int]
        ev = self.events[eid]
        return [ev["sent_id"], ev["token_start"], ev["token_end"]]

    def trigger_of(self, eid):
        # type: (str) -> str
        return norm_text(self.events[eid]["trigger"])


def load_manifest(manifest_dir):
    # type: (str) -> Tuple[Dict[str, DocIndex], Dict[str, Dict[Tuple[str, str], Dict[str, Any]]], Dict[str, Any]]
    docs = OrderedDict()  # type: Dict[str, DocIndex]
    for d in manifest_io.load_documents(manifest_dir):
        docs[d["doc_id"]] = DocIndex(d)
    pairs = {}  # type: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]]
    for p in manifest_io.load_pairs(manifest_dir):
        a, b = p["e1"], p["e2"]
        if manifest_io.event_index(a) > manifest_io.event_index(b):
            a, b = b, a
        pairs.setdefault(p["doc_id"], {})[(a, b)] = p
    splits = manifest_io.load_splits(manifest_dir)
    return docs, pairs, splits


def map_span(doc, span, trigger):
    # type: (DocIndex, Any, Any) -> Tuple[str, Optional[str], List[str]]
    """Return (method, event_id or None, candidates). method is one of METHODS."""
    sent, start, end = int(span[0]), int(span[1]), int(span[2])
    cands = doc.by_span.get((sent, start, end), [])
    if len(cands) == 1:
        return "exact", cands[0], cands
    if len(cands) > 1:
        return "ambiguous", None, cands
    cands = doc.by_start.get((sent, start), [])
    if len(cands) == 1:
        return "start", cands[0], cands
    if len(cands) > 1:
        return "ambiguous", None, cands
    want = norm_text(trigger)
    cands = [e for e in doc.by_sent.get(sent, []) if doc.trigger_of(e) == want]
    if len(cands) == 1:
        return "trigger", cands[0], cands
    if len(cands) > 1:
        return "ambiguous", None, cands
    return "unmatched", None, []


# ----------------------------------------------------------------------------------------------- one model
def analyze_model(docs, man_pairs, rows):
    # type: (Dict[str, DocIndex], Dict[str, Dict[Tuple[str, str], Dict[str, Any]]], List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]
    """Compare one repo pair list with the manifest. Returns (result, private); private holds
    non-serialisable details used for the mismatch listing and the cross-model section."""
    c = Counter()  # type: Counter
    methods = Counter()  # type: Counter
    examples = dict((m, []) for m in EXAMPLE_METHODS)  # type: Dict[str, List[str]]
    repo_pairs = {}  # type: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]]
    split_docs = {}  # type: Dict[str, set]

    for row in rows:
        c["rows"] += 1
        doc_id = row.get("doc_id")
        doc = docs.get(doc_id)
        if doc is None:
            c["unknown_doc"] += 1
            continue
        split_docs.setdefault(str(row.get("split")), set()).add(doc_id)
        mapped = []
        for side in ("e1", "e2"):
            span = row[side + "_span"]
            trig = row.get(side + "_trigger")
            method, eid, cands = map_span(doc, span, trig)
            methods[method] += 1
            if method in examples and len(examples[method]) < MAX_METHOD_EXAMPLES:
                examples[method].append("%s %s %s '%s' -> %s" % (
                    doc_id, side, span_str(span), norm_text(trig), ",".join(cands) if cands else "-"))
            mapped.append(eid)
        if mapped[0] is None or mapped[1] is None:
            c["dropped_rows"] += 1
            continue
        if mapped[0] == mapped[1]:
            c["self_pair"] += 1
            continue
        swap = manifest_io.event_index(mapped[0]) > manifest_io.event_index(mapped[1])
        a, b = (mapped[1], mapped[0]) if swap else (mapped[0], mapped[1])
        sa, sb = ("e2", "e1") if swap else ("e1", "e2")
        info = {"label": int(row["label"]), "raw": row.get("raw_label"), "source": row.get("source"),
                "span_a": row[sa + "_span"], "span_b": row[sb + "_span"],
                "trig_a": norm_text(row.get(sa + "_trigger")), "trig_b": norm_text(row.get(sb + "_trigger"))}
        entry = repo_pairs.setdefault(doc_id, {}).get((a, b))
        if entry is None:
            repo_pairs[doc_id][(a, b)] = {"labels": [info["label"]], "first": info, "sources": set()}
            entry = repo_pairs[doc_id][(a, b)]
        else:
            c["duplicate_rows"] += 1
            entry["labels"].append(info["label"])
        if info["label"] == 1 and info["source"] is not None:
            entry["sources"].add(info["source"])
    for dp in repo_pairs.values():
        for entry in dp.values():
            if len(set(entry["labels"])) > 1:
                c["duplicate_label_conflict"] += 1

    # per-document comparison over all manifest documents
    per_doc = OrderedDict()  # type: Dict[str, Dict[str, Any]]
    mismatches = {}  # type: Dict[str, List[Tuple[str, str, str]]]
    pos_keys = {}  # type: Dict[str, Dict[Tuple[str, str], Tuple[Optional[int], Optional[int]]]]
    totals = Counter()  # type: Counter
    for doc_id in sorted(docs):
        doc = docs[doc_id]
        rp = repo_pairs.get(doc_id, {})
        mp = man_pairs.get(doc_id, {})
        s = Counter()  # type: Counter
        s["n_repo"] = len(rp)
        s["n_manifest"] = len(mp)
        mm = []  # type: List[Tuple[str, str, str]]
        pk = {}  # type: Dict[Tuple[str, str], Tuple[Optional[int], Optional[int]]]
        for key in sorted(set(rp) | set(mp), key=key_order):
            a, b = key
            in_r, in_m = key in rp, key in mp
            if in_m:
                ptype = mp[key]["pair_type"]
            else:
                ptype = "intra" if doc.events[a]["sent_id"] == doc.events[b]["sent_id"] else "inter"
            rl = max(rp[key]["labels"]) if in_r else None
            ml = int(mp[key]["label"]) if in_m else None
            if rl == 1:
                s["repo_pos_" + ptype] += 1
            if ml == 1:
                s["man_pos_" + ptype] += 1
                if mp[key].get("source") == "tab":
                    s["man_tab_pos"] += 1
                    if rl == 1:
                        s["man_tab_repo1"] += 1
                srcs = rp[key]["sources"] if rl == 1 else set()
                if srcs:
                    # repo pair source, merged over both directions the same way as the manifest: xml wins
                    s["source_compared"] += 1
                    if ("xml" if "xml" in srcs else "tab") == mp[key].get("source"):
                        s["source_agree"] += 1
            if rl == 1 or ml == 1:
                pk[key] = (rl, ml)
            if in_r and in_m:
                s["n_common"] += 1
                if rl == ml:
                    s["label_agree"] += 1
                elif rl == 1:
                    s["repo1_man0"] += 1
                    mm.append(("repo1_man0", a, b))
                else:
                    s["repo0_man1"] += 1
                    mm.append(("repo0_man1", a, b))
            elif in_r:
                s["only_repo"] += 1
                mm.append(("only_repo", a, b))
            else:
                s["only_manifest"] += 1
                mm.append(("only_manifest", a, b))
        per_doc[doc_id] = dict(s)
        mismatches[doc_id] = mm
        pos_keys[doc_id] = pk
        totals.update(s)

    counters = OrderedDict()  # type: Dict[str, int]
    for k in ("rows", "unknown_doc", "dropped_rows", "self_pair", "duplicate_rows", "duplicate_label_conflict"):
        counters[k] = c[k]
    counters["unmatched"] = methods["unmatched"]
    counters["ambiguous"] = methods["ambiguous"]
    for k in ("n_repo", "n_manifest", "n_common", "only_repo", "only_manifest", "label_agree", "repo1_man0",
              "repo0_man1", "repo_pos_intra", "repo_pos_inter", "man_pos_intra", "man_pos_inter",
              "man_tab_pos", "man_tab_repo1", "source_compared", "source_agree"):
        counters[k] = totals[k]
    bad = [(k, counters[k]) for k in VERDICT_COUNTERS if counters[k] != 0]

    result = OrderedDict()  # type: Dict[str, Any]
    result["methods"] = OrderedDict((m, methods[m]) for m in METHODS)
    result["examples"] = examples
    result["counters"] = counters
    result["per_doc"] = per_doc
    result["match"] = not bad
    result["pairs_match"] = not any(counters[k] for k in PAIR_VERDICT_COUNTERS)
    result["labels_match"] = not any(counters[k] for k in LABEL_VERDICT_COUNTERS)
    result["nonzero_verdict_counters"] = OrderedDict(bad)
    result["repo_splits"] = OrderedDict((sp, sorted(ids)) for sp, ids in sorted(split_docs.items()))
    private = {"mismatches": mismatches, "repo_pairs": repo_pairs, "pos_keys": pos_keys}
    return result, private


def doc_badness(s):
    # type: (Dict[str, Any]) -> int
    return sum(s.get(k, 0) for k in MISMATCH_KINDS)


# ----------------------------------------------------------------------------------------------- report text
def table(headers, rows):
    # type: (List[str], List[List[Any]]) -> List[str]
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return out


def fmt_pair_detail(kind, doc, a, b, private, man_pairs):
    # type: (str, DocIndex, str, str, Dict[str, Any], Dict[str, Any]) -> str
    ent = private["repo_pairs"].get(doc.doc_id, {}).get((a, b))
    man = man_pairs.get(doc.doc_id, {}).get((a, b))
    if ent is not None:
        i = ent["first"]
        repo = "%s '%s' / %s '%s'; nhãn %s, raw_label=%s" % (
            span_str(i["span_a"]), i["trig_a"], span_str(i["span_b"]), i["trig_b"], max(ent["labels"]), i["raw"])
    else:
        repo = "không có"
    if man is not None:
        mf = "%s '%s' / %s '%s'; nhãn %s, source=%s" % (
            span_str(doc.span_of(a)), doc.trigger_of(a), span_str(doc.span_of(b)), doc.trigger_of(b),
            man["label"], man.get("source", "-"))
    else:
        mf = "không có"
    return "- `%s` %s %s-%s | repo: %s | manifest: %s" % (kind, doc.doc_id, a, b, repo, mf)


def _part_verdict(res, names):
    # type: (Dict[str, Any], Tuple[str, ...]) -> str
    bad = [(k, v) for k, v in res["nonzero_verdict_counters"].items() if k in names]
    if not bad:
        return "KHỚP"
    return "KHÔNG KHỚP (" + ", ".join("%s=%d" % kv for kv in bad) + ")"


def verdict_text(res):
    # type: (Dict[str, Any]) -> str
    """Verdict on the candidate pair set and on the labels, reported separately."""
    return "tập cặp %s; nhãn %s" % (_part_verdict(res, PAIR_VERDICT_COUNTERS),
                                    _part_verdict(res, LABEL_VERDICT_COUNTERS))


def split_summary(docs_by_split):
    # type: (Dict[str, List[str]]) -> Dict[str, Tuple[int, List[str]]]
    out = OrderedDict()  # type: Dict[str, Tuple[int, List[str]]]
    for sp in ("train", "dev", "test"):
        ids = docs_by_split.get(sp, [])
        topics = sorted(set(topic_of(d) for d in ids), key=topic_sort_key)
        out[sp] = (len(ids), topics)
    return out


def manifest_split_docs(docs, splits):
    # type: (Dict[str, DocIndex], Dict[str, Any]) -> Dict[str, List[str]]
    dev_topics = set(str(t) for t in splits["dev_topics"])
    fold1 = [f for f in splits["folds"] if f["fold"] == 1][0]
    test = set(fold1["test_docs"])
    out = {"train": [], "dev": [], "test": []}  # type: Dict[str, List[str]]
    for d in docs:
        if d in test:
            out["test"].append(d)
        elif topic_of(d) in dev_topics:
            out["dev"].append(d)
        else:
            out["train"].append(d)
    return out


def fmt_int(v):
    # type: (int) -> str
    return "{:,}".format(v).replace(",", ".")


def build_report(command, inputs, docs, man_pairs, splits, results, privates, causes_text):
    # type: (str, List[Dict[str, Any]], Dict[str, DocIndex], Any, Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Optional[str]) -> str
    L = []  # type: List[str]
    L.append("# Kiểm tra quy tắc tạo cặp (ESC v0.9)")
    L.append("")
    L.append("Sinh bằng `%s`. Không sửa tay." % command)
    L.append("")
    L.append("## Đầu vào")
    L.append("")
    L += table(["Vai trò", "File", "Số dòng", "SHA256 (12 ký tự đầu)"],
               [[i["role"], "`%s`" % i["file"], fmt_int(i["lines"]), "`%s`" % i["sha256_12"]] for i in inputs])
    L.append("")
    L.append("Chỉ số span: `[sent_id, token_start, token_end]`, từ 0, `token_end` inclusive. "
             "Khóa cặp: `(doc_id, e_a, e_b)` với `e_a` đứng trước theo chỉ số event.")
    L.append("")

    present = [m for m in MODEL_IDS if m in results]
    L.append("## Kết luận")
    L.append("")
    for m in present:
        L.append("- %s: **%s**" % (MODEL_NAMES[m], verdict_text(results[m])))
    if "ilif" not in results:
        L.append("- iLIF: chưa có dữ liệu (chờ W2-TV2-05)")
    L.append("")

    def _who(key, value):
        # type: (str, bool) -> str
        return ", ".join(MODEL_NAMES[m] for m in present if results[m][key] == value)

    parts = []
    for key, what in (("pairs_match", "tập cặp ứng viên"), ("labels_match", "nhãn")):
        ok, ko = _who(key, True), _who(key, False)
        txt = what + ": " + ("KHỚP với %s" % ok if ok else "")
        if ko:
            txt += ("; " if ok else "") + "KHÔNG KHỚP với %s" % ko
        parts.append(txt)
    L.append("**Kết luận chung (tự động): %s.** Script chỉ đếm; nguyên nhân và quyết định giữ hay sửa quy tắc nằm ở "
             "mục \"Nguyên nhân chênh lệch\" (phân tích tay)." % "; ".join(parts))
    L.append("")

    for m in present:
        res, priv = results[m], privates[m]
        name = MODEL_NAMES[m]
        L.append("## %s" % name)
        L.append("")
        L.append("Kết luận: **%s**" % verdict_text(res))
        L.append("")
        L.append("### Ánh xạ sự kiện (theo từng span)")
        L.append("")
        L += table(["Phương pháp", "Số span"], [[k, fmt_int(v)] for k, v in res["methods"].items()])
        for k in EXAMPLE_METHODS:
            exs = res["examples"][k]
            if exs:
                L.append("")
                L.append("Ví dụ `%s` (tối đa %d):" % (k, MAX_METHOD_EXAMPLES))
                L.append("")
                for e in exs:
                    L.append("- %s" % e)
        L.append("")
        L.append("### Bộ đếm tổng")
        L.append("")
        L += table(["Bộ đếm", "Giá trị"], [[k, fmt_int(v)] for k, v in res["counters"].items()])
        L.append("")
        L.append("### %d tài liệu lệch nhiều nhất" % TOP_DOCS)
        L.append("")
        ranked = sorted(res["per_doc"].items(), key=lambda kv: (-doc_badness(kv[1]), kv[0]))
        top = [kv for kv in ranked if doc_badness(kv[1]) > 0][:TOP_DOCS]
        if not top:
            L.append("Không có tài liệu nào lệch.")
        else:
            L += table(["doc_id", "n_repo", "n_manifest", "n_common", "only_repo", "only_manifest",
                        "repo1_man0", "repo0_man1", "tổng lệch"],
                       [[d, s.get("n_repo", 0), s.get("n_manifest", 0), s.get("n_common", 0),
                         s.get("only_repo", 0), s.get("only_manifest", 0), s.get("repo1_man0", 0),
                         s.get("repo0_man1", 0), doc_badness(s)] for d, s in top])
            L.append("")
            L.append("Cặp lệch của %d tài liệu đầu (tối đa %d cặp mỗi tài liệu; hiển thị span và trigger hai "
                     "bên, nhãn và `raw_label` phía repo, nhãn và `source` phía manifest):" % (DETAIL_DOCS, DETAIL_PAIRS))
            for d, _ in top[:DETAIL_DOCS]:
                L.append("")
                L.append("**%s**" % d)
                L.append("")
                for kind, a, b in priv["mismatches"][d][:DETAIL_PAIRS]:
                    L.append(fmt_pair_detail(kind, docs[d], a, b, priv, man_pairs))
        L.append("")
        L.append("### Cách chia của repo (chỉ để giải thích)")
        L.append("")
        rs = split_summary(res["repo_splits"])
        ms = split_summary(manifest_split_docs(docs, splits))
        rows = []
        for sp in ("train", "dev", "test"):
            rows.append([sp, rs[sp][0], ", ".join(rs[sp][1]) or "-", ms[sp][0], ", ".join(ms[sp][1]) or "-"])
        L += table(["split", "Số tài liệu (repo)", "Topic (repo)", "Số tài liệu (manifest fold 1)",
                    "Topic (manifest fold 1)"], rows)
        L.append("")
        L.append("Manifest: dev = topic %s; test fold 1 = topic %s." % (
            ", ".join(str(t) for t in splits["dev_topics"]), ", ".join(ms["test"][1])))
        L.append("")

    if len(present) >= 2:
        ma, mb = present[0], present[1]
        na, nb = MODEL_NAMES[ma], MODEL_NAMES[mb]
        L.append("## So chéo %s và %s" % (na, nb))
        L.append("")
        pa, pb = results[ma]["per_doc"], results[mb]["per_doc"]
        diffs = []
        tot = Counter()  # type: Counter
        for d in sorted(docs):
            sa, sb = pa.get(d, {}), pb.get(d, {})
            row = [sa.get("repo_pos_intra", 0), sb.get("repo_pos_intra", 0),
                   sa.get("repo_pos_inter", 0), sb.get("repo_pos_inter", 0)]
            tot["ai"] += row[0]
            tot["bi"] += row[1]
            tot["ae"] += row[2]
            tot["be"] += row[3]
            if row[0] != row[1] or row[2] != row[3]:
                diffs.append((d, row))
        L += table(["", "intra", "inter"],
                   [["Cặp dương %s" % na, tot["ai"], tot["ae"]], ["Cặp dương %s" % nb, tot["bi"], tot["be"]],
                    ["Chênh lệch (%s - %s)" % (na, nb), tot["ai"] - tot["bi"], tot["ae"] - tot["be"]]])
        L.append("")
        L.append("Số tài liệu có cặp dương khác nhau: %d." % len(diffs))
        if diffs:
            L.append("")
            L += table(["doc_id", "%s intra" % na, "%s intra" % nb, "%s inter" % na, "%s inter" % nb,
                        "chênh intra", "chênh inter"],
                       [[d, r[0], r[1], r[2], r[3], r[0] - r[1], r[2] - r[3]] for d, r in diffs[:CROSS_DOC_ROWS]])
            if len(diffs) > CROSS_DOC_ROWS:
                L.append("")
                L.append("(còn %d tài liệu nữa, không liệt kê)" % (len(diffs) - CROSS_DOC_ROWS))
        only = []  # type: List[Tuple[str, str, str, str]]
        for d in sorted(docs):
            ka, kb = privates[ma]["pos_keys"].get(d, {}), privates[mb]["pos_keys"].get(d, {})
            pos_a = set(k for k in ka if ka[k][0] == 1)
            pos_b = set(k for k in kb if kb[k][0] == 1)
            for k in sorted(pos_a ^ pos_b, key=key_order):
                only.append((d, k[0], k[1], na if k in pos_a else nb))
        L.append("")
        L.append("Số cặp chỉ một mô hình gán nhãn 1: %d (tối đa %d ví dụ):" % (len(only), CROSS_PAIR_ROWS))
        L.append("")
        for d, a, b, who in only[:CROSS_PAIR_ROWS]:
            doc = docs[d]
            L.append("- %s %s-%s: chỉ %s gán 1 | %s '%s' / %s '%s'" % (
                d, a, b, who, span_str(doc.span_of(a)), doc.trigger_of(a), span_str(doc.span_of(b)),
                doc.trigger_of(b)))
        L.append("")

    if causes_text is not None:
        L.append("## Nguyên nhân chênh lệch (phân tích tay)")
        L.append("")
        L.append(causes_text.rstrip("\n"))
        L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------- main
def parse_repo_arg(text):
    # type: (str) -> Tuple[str, str]
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected <model_id>=<path>, got %r" % text)
    model_id, path = text.split("=", 1)
    if model_id not in MODEL_IDS:
        raise argparse.ArgumentTypeError("model_id must be one of %s, got %r" % (", ".join(MODEL_IDS), model_id))
    return model_id, path


def main(argv=None):
    # type: (Optional[List[str]]) -> int
    ap = argparse.ArgumentParser(description="Compare repo pair lists with the manifest (per document).")
    ap.add_argument("--manifest", required=True, help="manifest folder (documents.jsonl, pairs.jsonl, splits.json)")
    ap.add_argument("--repo", action="append", type=parse_repo_arg, required=True, metavar="MODEL=PATH",
                    help="repo pair list, <model_id>=<path>, model_id in %s; repeatable" % ", ".join(MODEL_IDS))
    ap.add_argument("--out", required=True, help="Markdown report path")
    ap.add_argument("--json", default=None, help="optional machine-readable output")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    repos = OrderedDict()  # type: Dict[str, str]
    for model_id, path in args.repo:
        if model_id in repos:
            ap.error("duplicate --repo %s" % model_id)
        repos[model_id] = path

    docs, man_pairs, splits = load_manifest(args.manifest)
    log.info("manifest: %d documents, %d pairs", len(docs), sum(len(v) for v in man_pairs.values()))

    results = OrderedDict()  # type: Dict[str, Dict[str, Any]]
    privates = OrderedDict()  # type: Dict[str, Dict[str, Any]]
    inputs = [dict(file_info(os.path.join(args.manifest, manifest_io.PAIRS_FILE)), role="manifest pairs"),
              dict(file_info(os.path.join(args.manifest, manifest_io.DOCUMENTS_FILE)), role="manifest documents")]
    cmd = ["python -m data.scripts.check_pairs", "--manifest %s" % display_path(args.manifest)]
    for model_id in MODEL_IDS:
        if model_id not in repos:
            continue
        path = repos[model_id]
        rows = list(manifest_io.read_jsonl(path))
        log.info("%s: %d rows", model_id, len(rows))
        res, priv = analyze_model(docs, man_pairs, rows)
        results[model_id] = res
        privates[model_id] = priv
        inputs.append(dict(file_info(path), role="repo %s" % MODEL_NAMES[model_id]))
        cmd.append("--repo %s=%s" % (model_id, display_path(path)))
    cmd.append("--out %s" % display_path(args.out))
    if args.json:
        cmd.append("--json %s" % display_path(args.json))
    command = " ".join(cmd)

    causes_text = None
    causes_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), CAUSES_FILE)
    if os.path.isfile(causes_path):
        with open(causes_path, encoding="utf-8", newline="") as f:
            causes_text = f.read().replace("\r\n", "\n")

    text = build_report(command, inputs, docs, man_pairs, splits, results, privates, causes_text)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")
    log.info("wrote %s", args.out)

    if args.json:
        payload = OrderedDict()  # type: Dict[str, Any]
        payload["inputs"] = inputs
        payload["models"] = OrderedDict((m, results[m]) for m in results)
        payload["match"] = all(results[m]["match"] for m in results)
        manifest_io.write_json(args.json, payload)
        log.info("wrote %s", args.json)
    for m, res in results.items():
        log.info("%s: match=%s", m, res["match"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
