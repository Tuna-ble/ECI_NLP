"""Tests for data/scripts/check_pairs.py on a tiny fake manifest (two documents)."""
import json
import os
import shutil
import tempfile
import unittest

from common import manifest_io
from data.scripts import check_pairs


def ev(n, sent, start, end, trigger):
    return {"event_id": "e%d" % n, "sent_id": sent, "token_start": start, "token_end": end, "trigger": trigger}


DOCS = [
    {"doc_id": "1_1ecbplus", "topic": "1", "sentences": [["a"] * 10, ["b"] * 10, ["c"] * 10],
     "events": [ev(1, 0, 1, 1, "left"), ev(2, 0, 4, 5, "checks in"), ev(3, 1, 2, 2, "arrest")]},
    {"doc_id": "2_1ecbplus", "topic": "2", "sentences": [["a"] * 10, ["b"] * 10],
     "events": [ev(1, 0, 0, 0, "hit"), ev(2, 1, 3, 3, "dies"), ev(3, 1, 6, 6, "fell")]},
]


def mp(doc, e1, e2, ptype, dist, label, source=None):
    row = {"doc_id": doc, "e1": e1, "e2": e2, "pair_type": ptype, "sent_dist": dist, "label": label}
    if source:
        row["source"] = source
    return row


PAIRS = [
    mp("1_1ecbplus", "e1", "e2", "intra", 0, 1, "xml"),
    mp("1_1ecbplus", "e1", "e3", "inter", 1, 0),
    mp("1_1ecbplus", "e2", "e3", "inter", 1, 1, "tab"),
    mp("2_1ecbplus", "e1", "e2", "inter", 1, 0),
    mp("2_1ecbplus", "e1", "e3", "inter", 1, 0),
    mp("2_1ecbplus", "e2", "e3", "intra", 0, 1, "xml"),
]

SPLITS = {"version": "0.2", "dataset": "ESC v0.9", "dev_topics": ["2"],
          "folds": [{"fold": 1, "train_docs": ["2_1ecbplus"], "test_docs": ["1_1ecbplus"]}],
          "llm_subset": {"fold": 1, "docs": []}}


def rr(doc, s1, t1, s2, t2, label, split="train"):
    return {"doc_id": doc, "fold": 1, "split": split, "e1_span": s1, "e2_span": s2, "e1_trigger": t1,
            "e2_trigger": t2, "label": label, "raw_label": "PRECONDITION" if label else None}


def exact_rows():
    return [
        rr("1_1ecbplus", [0, 1, 1], "left", [0, 4, 5], "checks in", 1),
        rr("1_1ecbplus", [0, 1, 1], "left", [1, 2, 2], "arrest", 0),
        rr("1_1ecbplus", [0, 4, 5], "checks in", [1, 2, 2], "arrest", 1),
        rr("2_1ecbplus", [0, 0, 0], "hit", [1, 3, 3], "dies", 0),
        rr("2_1ecbplus", [0, 0, 0], "hit", [1, 6, 6], "fell", 0),
        rr("2_1ecbplus", [1, 3, 3], "dies", [1, 6, 6], "fell", 1),
    ]


class CheckPairsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.mdir = os.path.join(self.tmp, "manifest")
        os.makedirs(self.mdir)
        manifest_io.write_jsonl(os.path.join(self.mdir, manifest_io.DOCUMENTS_FILE), DOCS)
        manifest_io.write_jsonl(os.path.join(self.mdir, manifest_io.PAIRS_FILE), PAIRS)
        manifest_io.write_json(os.path.join(self.mdir, manifest_io.SPLITS_FILE), SPLITS)
        self.docs, self.pairs, self.splits = check_pairs.load_manifest(self.mdir)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_rows(self, rows):
        res, _ = check_pairs.analyze_model(self.docs, self.pairs, rows)
        return res

    def test_exact_match(self):
        res = self.run_rows(exact_rows())
        self.assertTrue(res["match"])
        self.assertEqual(res["methods"]["exact"], 12)
        self.assertEqual(res["counters"]["n_common"], 6)
        self.assertEqual(res["counters"]["label_agree"], 6)
        self.assertEqual(res["counters"]["repo_pos_intra"], 2)
        self.assertEqual(res["counters"]["repo_pos_inter"], 1)
        self.assertEqual(res["counters"]["man_tab_pos"], 1)
        self.assertEqual(res["counters"]["man_tab_repo1"], 1)

    def test_source_compared_when_repo_has_it(self):
        rows = exact_rows()
        for r, src in ((rows[0], "xml"), (rows[2], "xml"), (rows[5], "xml")):  # rows[2] is "tab" in the manifest
            r["source"] = src
        c = self.run_rows(rows)["counters"]
        self.assertEqual(c["source_compared"], 3)
        self.assertEqual(c["source_agree"], 2)
        self.assertEqual(self.run_rows(exact_rows())["counters"]["source_compared"], 0)

    def test_start_method(self):
        rows = exact_rows()
        rows[0]["e2_span"] = [0, 4, 6]  # token_end differs, same start
        res = self.run_rows(rows)
        self.assertEqual(res["methods"]["start"], 1)
        self.assertEqual(res["methods"]["exact"], 11)
        self.assertTrue(res["match"])

    def test_trigger_method(self):
        rows = exact_rows()
        rows[1]["e2_span"] = [1, 7, 7]  # wrong position, trigger still unique in the sentence
        res = self.run_rows(rows)
        self.assertEqual(res["methods"]["trigger"], 1)
        self.assertTrue(res["match"])

    def test_mismatch_counters(self):
        rows = exact_rows()
        rows = [r for r in rows if not (r["doc_id"] == "2_1ecbplus" and r["e2_trigger"] == "fell" and r["label"] == 0)]
        rows[0]["label"] = 0  # repo0_man1 on 1_1ecbplus e1-e2
        rows[1]["label"] = 1  # repo1_man0 on 1_1ecbplus e1-e3
        rows.append(rr("1_1ecbplus", [0, 1, 1], "left", [2, 0, 0], "ghost", 0))  # unmatched span
        rows.append(rr("9_1ecbplus", [0, 0, 0], "x", [0, 1, 1], "y", 0))  # unknown doc
        res = self.run_rows(rows)
        c = res["counters"]
        self.assertFalse(res["match"])
        self.assertFalse(res["pairs_match"])
        self.assertFalse(res["labels_match"])
        self.assertEqual(c["only_manifest"], 1)
        self.assertEqual(c["only_repo"], 0)
        self.assertEqual(c["repo0_man1"], 1)
        self.assertEqual(c["repo1_man0"], 1)
        self.assertEqual(c["unmatched"], 1)
        self.assertEqual(c["unknown_doc"], 1)
        self.assertEqual(c["dropped_rows"], 1)
        self.assertEqual(
            dict(res["nonzero_verdict_counters"]),
            {"unmatched": 1, "unknown_doc": 1, "only_manifest": 1, "repo1_man0": 1, "repo0_man1": 1})

    def test_only_repo(self):
        docs = [dict(DOCS[0]), DOCS[1]]
        docs[0] = dict(docs[0], events=DOCS[0]["events"] + [ev(4, 2, 0, 0, "extra")])
        mdir = os.path.join(self.tmp, "m2")
        os.makedirs(mdir)
        manifest_io.write_jsonl(os.path.join(mdir, manifest_io.DOCUMENTS_FILE), docs)
        manifest_io.write_jsonl(os.path.join(mdir, manifest_io.PAIRS_FILE), PAIRS)
        manifest_io.write_json(os.path.join(mdir, manifest_io.SPLITS_FILE), SPLITS)
        d, p, _ = check_pairs.load_manifest(mdir)
        rows = exact_rows() + [rr("1_1ecbplus", [0, 1, 1], "left", [2, 0, 0], "extra", 0)]
        res, _ = check_pairs.analyze_model(d, p, rows)
        self.assertEqual(res["counters"]["only_repo"], 1)
        self.assertEqual(res["counters"]["only_manifest"], 0)

    def test_duplicate_both_directions_label_conflict(self):
        rows = exact_rows()
        rows.append(rr("1_1ecbplus", [0, 4, 5], "checks in", [0, 1, 1], "left", 0))  # reversed, label differs
        res = self.run_rows(rows)
        c = res["counters"]
        self.assertEqual(c["duplicate_rows"], 1)
        self.assertEqual(c["duplicate_label_conflict"], 1)
        self.assertEqual(c["n_repo"], 6)
        self.assertEqual(c["label_agree"], 6)  # label OR keeps 1
        self.assertTrue(res["match"])

    def test_cli_deterministic(self):
        repo = os.path.join(self.tmp, "diffusECI_pairs.jsonl")
        manifest_io.write_jsonl(repo, exact_rows())
        outs = []
        for name in ("a.md", "b.md"):
            out = os.path.join(self.tmp, name)
            self.assertEqual(check_pairs.main(["--manifest", self.mdir, "--repo", "diffusECI=" + repo,
                                               "--out", out, "--json", out + ".json"]), 0)
            with open(out, encoding="utf-8", newline="") as f:
                outs.append(f.read().replace(name, "X"))
        self.assertEqual(outs[0], outs[1])
        self.assertIn("# Kiểm tra quy tắc tạo cặp (ESC v0.9)", outs[0])
        self.assertIn("Kết luận chung (tự động): tập cặp ứng viên: KHỚP với DiffusECI; nhãn: KHỚP với DiffusECI.",
                      outs[0])
        self.assertIn("iLIF: chưa có dữ liệu (chờ W2-TV2-05)", outs[0])
        self.assertNotIn(self.tmp, outs[0])
        with open(os.path.join(self.tmp, "a.md.json"), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["match"])

    def test_cross_model(self):
        r1 = os.path.join(self.tmp, "diffusECI_pairs.jsonl")
        r2 = os.path.join(self.tmp, "ilif_pairs.jsonl")
        manifest_io.write_jsonl(r1, exact_rows())
        rows2 = exact_rows()
        rows2[2]["label"] = 0
        manifest_io.write_jsonl(r2, rows2)
        out = os.path.join(self.tmp, "r.md")
        check_pairs.main(["--manifest", self.mdir, "--repo", "diffusECI=" + r1, "--repo", "ilif=" + r2,
                          "--out", out])
        with open(out, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("## So chéo DiffusECI và iLIF", text)
        self.assertIn("tập cặp ứng viên: KHỚP với DiffusECI, iLIF; nhãn: KHỚP với DiffusECI; KHÔNG KHỚP với iLIF",
                      text)
        self.assertIn("iLIF: **tập cặp KHỚP; nhãn KHÔNG KHỚP (repo0_man1=1)**", text)
        self.assertIn("Số cặp chỉ một mô hình gán nhãn 1: 1", text)


if __name__ == "__main__":
    unittest.main()
