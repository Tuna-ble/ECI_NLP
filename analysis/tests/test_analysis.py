"""Tests for analysis/slices.py and analysis/sample_errors.py on a tiny synthetic manifest and fake predictions.

    python -m unittest analysis.tests.test_analysis -v

Every synthetic doc d<k> (test doc of fold k) has 6 events in sentences 0, 0, 1, 1, 4, 9 (one event per token),
hence 15 pairs: 2 intra (e1-e2, e3-e4) and 13 inter with sent_dist 1, 3, 4, 5, 8, 9. Sentence 1 holds the cue
"led to"; the other sentences have no cue.
"""
import csv
import json
import logging
import os
import shutil
import tempfile
import unittest

from analysis import sample_errors as se
from analysis import slices
from common import pred_io
from eval import eval as ev
from eval.tests.test_validate_predictions import _pairs_of

logging.disable(logging.CRITICAL)

SENT_IDS = [0, 0, 1, 1, 4, 9]
CAUSAL = {("e1", "e2"), ("e1", "e3"), ("e2", "e5"), ("e3", "e4"), ("e5", "e6")}
SOURCES = {("e1", "e2"): "xml", ("e3", "e4"): "xml", ("e1", "e3"): "tab", ("e2", "e5"): "tab", ("e5", "e6"): "tab"}


def _doc(doc_id):
    sentences = [["w%d" % s, "ev%d" % s] for s in range(10)]
    sentences[1] = ["The", "storm", "led", "to", "floods"]
    events = []
    for i, s in enumerate(SENT_IDS):
        tok = 1 if i % 2 == 0 else 0
        if s == 1:
            tok = 1 if i % 2 == 0 else 4
        events.append({"event_id": "e%d" % (i + 1), "sent_id": s, "token_start": tok, "token_end": tok,
                       "trigger": sentences[s][tok]})
    return {"doc_id": doc_id, "topic": doc_id[1:], "sentences": sentences, "events": events}


class AnalysisTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.manifest_dir = os.path.join(self.tmp, "manifest")
        self.pred_root = os.path.join(self.tmp, "predictions")
        os.makedirs(self.manifest_dir)
        pairs = []
        for k in range(1, 6):
            for p in _pairs_of("d%d" % k, SENT_IDS, CAUSAL):
                if p["label"] == 1:
                    p["source"] = SOURCES[(p["e1"], p["e2"])]
                pairs.append(p)
        self.pairs = pairs
        pred_io.write_jsonl(os.path.join(self.manifest_dir, "pairs.jsonl"), pairs)
        pred_io.write_jsonl(os.path.join(self.manifest_dir, "documents.jsonl"),
                            [_doc("d%d" % k) for k in range(1, 6)])
        docs = ["d%d" % k for k in range(1, 6)]
        splits = {"version": "0.test", "dataset": "synthetic", "dev_topics": [],
                  "folds": [{"fold": k, "train_docs": [d for d in docs if d != "d%d" % k], "test_docs": ["d%d" % k]}
                            for k in range(1, 6)],
                  "llm_subset": {"fold": 1, "docs": ["d1"], "selection_seed": 42}}
        with open(os.path.join(self.manifest_dir, "splits.json"), "w") as f:
            json.dump(splits, f)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    # ------------------------------------------------------------------ helpers
    def write_preds(self, k, pred_of, model="ilif", name=None, drop=()):
        """pred_of(pair) -> 0/1 for the pairs of doc d<k>; pairs in `drop` are left out of the file."""
        rows = [pred_io.make_prediction(p["doc_id"], p["e1"], p["e2"], p["pair_type"], p["sent_dist"], p["label"],
                                        pred_of(p), None, model, 1 if name == "llm_subset.jsonl" else k)
                for p in self.pairs if p["doc_id"] == "d%d" % k and (p["e1"], p["e2"]) not in drop]
        path = os.path.join(self.pred_root, model, name or "fold%d.jsonl" % k)
        pred_io.write_predictions(path, rows)
        return path

    def all_ones(self, folds=range(1, 6)):
        for k in folds:
            self.write_preds(k, lambda p: 1)

    def report(self, splits, model="ilif"):
        return slices.build_report(os.path.join(self.pred_root, model), self.manifest_dir, list(splits))

    # ------------------------------------------------------------------ slices
    def test_find_cue(self):
        self.assertEqual(slices.find_cue(["The", "storm", "Led", "to", "floods"]), "led to")
        self.assertEqual(slices.find_cue(["It", "happened", "as", "a", "result", "of", "x"]), "as a result of")
        self.assertIsNone(slices.find_cue(["led", "the", "team"]))
        self.assertIsNone(slices.find_cue([]))

    def test_buckets(self):
        self.assertEqual([slices.sent_dist_bucket(d) for d in (0, 1, 2, 3, 5, 6, 40)],
                         ["0", "1", "2", "3-5", "3-5", ">=6", ">=6"])

    def test_all_matches_eval(self):
        self.write_preds(1, lambda p: 1 if p["pair_type"] == "intra" or p["sent_dist"] == 1 else 0)
        rep = self.report([1])
        ev_rep = ev.evaluate(os.path.join(self.pred_root, "ilif"), self.manifest_dir, [1])
        for g, s in (("all", ("all", "all")), ("intra", ("pair_type", "intra")), ("inter", ("pair_type", "inter"))):
            mine = rep["slices"][s[0]][s[1]]
            for k in ("tp", "fp", "fn", "p", "r", "f1"):
                self.assertEqual(mine[k], ev_rep["micro"][g][k], (g, k))

    def test_slice_partitions_and_counts(self):
        self.all_ones()
        rep = self.report(range(1, 6))
        sl = rep["slices"]
        self.assertEqual(sl["all"]["all"]["n_pairs"], 75)
        for name in ("pair_type", "sent_dist", "signal"):
            self.assertEqual(sum(m["n_pairs"] for m in sl[name].values()), 75, name)
        # per doc: sent_dist 0 -> 2 pairs, 1 -> 4, 3 -> 2 (e3/e4-e5), 4 -> 2 (e1/e2-e5), 5 -> 1 (e5-e6),
        # 8 -> 2 (e3/e4-e6), 9 -> 2 (e1/e2-e6) -> buckets 0:2, 1:4, 2:0, 3-5:5, >=6:4 (x5 docs)
        self.assertEqual([sl["sent_dist"][b]["n_pairs"] for b in slices.SENT_DIST_BUCKETS], [10, 20, 0, 25, 20])
        # cue sentence 1 holds e3, e4: pairs touching e3 or e4 = 15 - C(4,2) = 9 per doc
        self.assertEqual(sl["signal"]["cue"]["n_pairs"], 45)
        self.assertEqual(sl["signal"]["no_cue"]["n_pairs"], 30)
        self.assertEqual(sl["sent_dist"]["2"]["f1"], 0.0)  # empty slice gives zeros, not an exception

    def test_source_is_recall_only(self):
        self.write_preds(1, lambda p: 1 if (p["e1"], p["e2"]) in {("e1", "e2"), ("e1", "e3")} else 0)
        src = self.report([1])["slices"]["source"]
        self.assertEqual((src["xml"]["n_gold"], src["xml"]["tp"], src["xml"]["fn"]), (2, 1, 1))
        self.assertEqual((src["tab"]["n_gold"], src["tab"]["tp"], src["tab"]["fn"]), (3, 1, 2))
        self.assertIsNone(src["xml"]["p"])
        self.assertIsNone(src["xml"]["fp"])
        self.assertEqual(src["xml"]["r"], 50.0)

    def test_missing_pair_counts_as_negative(self):
        self.write_preds(1, lambda p: 1, drop={("e1", "e2")})
        rec = {(r["e1"], r["e2"]): r for r in slices.load_records(
            os.path.join(self.pred_root, "ilif"), self.manifest_dir, [1])}
        self.assertEqual(len(rec), 15)
        self.assertEqual(rec[("e1", "e2")]["pred"], 0)

    def test_llm_subset(self):
        self.write_preds(1, lambda p: 1, model="dreci", name="llm_subset.jsonl")
        rep = self.report(["llm_subset"], model="dreci")
        self.assertEqual(rep["split"], "llm_subset")
        self.assertEqual(rep["folds"], [1])
        self.assertEqual(rep["slices"]["all"]["all"]["n_pairs"], 15)

    def test_invalid_predictions_fail(self):
        path = self.write_preds(1, lambda p: 1)
        with open(path, "a") as f:
            f.write(json.dumps(pred_io.make_prediction("d1", "e1", "e9", "inter", 1, 0, 1, None, "ilif", 1)) + "\n")
        self.assertEqual(slices.main(["--pred", os.path.join(self.pred_root, "ilif"),
                                      "--manifest", self.manifest_dir, "--folds", "1"]), 1)

    def test_cli_writes_json(self):
        self.all_ones([1])
        out = os.path.join(self.tmp, "report", "slices_ilif.json")
        self.assertEqual(slices.main(["--pred", os.path.join(self.pred_root, "ilif"),
                                      "--manifest", self.manifest_dir, "--folds", "1", "--out", out]), 0)
        with open(out, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["slices"]["all"]["all"]["tp"], 5)

    def test_missing_file_fails(self):
        self.all_ones([1])
        self.assertEqual(slices.main(["--pred", os.path.join(self.pred_root, "ilif"),
                                      "--manifest", self.manifest_dir]), 1)

    # ------------------------------------------------------------------ sample_errors
    def _records(self, folds=range(1, 6)):
        return slices.load_records(os.path.join(self.pred_root, "ilif"), self.manifest_dir, list(folds))

    def test_sample_balanced_and_deterministic(self):
        self.all_ones()
        # 4 more docs' worth of FN: predict 0 everywhere in folds 4-5
        self.write_preds(4, lambda p: 0)
        self.write_preds(5, lambda p: 0)
        recs = self._records()
        # FP (folds 1-3): intra 0 (both intra pairs causal), inter 10 x 3 = 30; FN (folds 4-5): intra 4, inter 6
        rows = se.sample_errors(recs, n_fp=6, n_fn=6, seed=7)
        fp = [r for r in rows if r["pred"] == 1]
        fn = [r for r in rows if r["pred"] == 0]
        self.assertEqual(len(fp), 6)
        self.assertEqual(len(fn), 6)
        self.assertTrue(all(r["gold"] == 0 for r in fp) and all(r["gold"] == 1 for r in fn))
        self.assertTrue(all(r["pair_type"] == "inter" for r in fp))  # no intra FP: inter fills the gap
        self.assertEqual(sorted(r["pair_type"] for r in fn), ["inter"] * 3 + ["intra"] * 3)
        self.assertEqual(rows, se.sample_errors(self._records(), n_fp=6, n_fn=6, seed=7))
        self.assertEqual(len({(r["doc_id"], r["e1"], r["e2"]) for r in rows}), 12)

    def test_sample_fewer_than_requested(self):
        self.write_preds(1, lambda p: p["label"])  # perfect: no errors
        self.assertEqual(se.sample_errors(self._records([1])), [])

    def test_odd_split(self):
        self.write_preds(1, lambda p: 1 - p["label"])  # every pair is an error
        recs = self._records([1])  # FP: 10 inter; FN: 2 intra + 3 inter
        rows = se.sample_errors(recs, n_fp=3, n_fn=3, seed=1)
        fn = [r for r in rows if r["pred"] == 0]
        self.assertEqual(sorted(r["pair_type"] for r in fn), ["inter", "inter", "intra"])

    def test_cli_csv_and_no_overwrite(self):
        self.all_ones()
        out = os.path.join(self.tmp, "annotations", "ilif.csv")
        argv = ["--pred", os.path.join(self.pred_root, "ilif"), "--manifest", self.manifest_dir, "--out", out]
        self.assertEqual(se.main(argv), 0)
        with open(out, "rb") as f:
            raw = f.read()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertNotIn(b"\r\n", raw)
        with open(out, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(tuple(rows[0].keys()), se.CSV_FIELDS)
        self.assertEqual(len(rows), 15)  # all-ones predictions have FP only
        self.assertTrue(all(r["error_types"] == r["explanation"] == r["annotator"] == "" for r in rows))
        self.assertEqual(se.main(argv), 1)  # existing file is kept
        self.assertEqual(se.main(argv + ["--force"]), 0)


if __name__ == "__main__":
    unittest.main()
