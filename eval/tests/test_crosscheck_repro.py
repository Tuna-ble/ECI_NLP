"""Tests for eval/crosscheck_repro.py on a tiny synthetic manifest.

    python -m unittest eval.tests.test_crosscheck_repro -v

Docs d1..d5 have 3 events in sentences 0, 0, 2 (pairs e1-e2 intra, e1-e3 and e2-e3 inter); e1-e2 is causal.
"""
import json
import logging
import os
import shutil
import tempfile
import unittest

from common import pred_io
from eval import crosscheck_repro as cr
from eval.tests.test_validate_predictions import _pairs_of

logging.disable(logging.CRITICAL)


class CrosscheckTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.man = os.path.join(self.tmp, "manifest")
        os.makedirs(self.man)
        self.pairs = []
        for k in range(1, 6):
            self.pairs += _pairs_of("d%d" % k, [0, 0, 2], {("e1", "e2")})
        pred_io.write_jsonl(os.path.join(self.man, "pairs.jsonl"), self.pairs)
        docs = ["d%d" % k for k in range(1, 6)]
        splits = {"version": "t", "dataset": "synthetic", "dev_topics": [],
                  "folds": [{"fold": k, "train_docs": [d for d in docs if d != "d%d" % k], "test_docs": ["d%d" % k]}
                            for k in range(1, 6)],
                  "llm_subset": {"fold": 1, "docs": ["d1"], "selection_seed": 42}}
        with open(os.path.join(self.man, "splits.json"), "w") as f:
            json.dump(splits, f)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write(self, docs, pred_of, gold_of=None, model="diffusECI"):
        rows = [pred_io.make_prediction(p["doc_id"], p["e1"], p["e2"], p["pair_type"], p["sent_dist"],
                                        gold_of(p) if gold_of else p["label"], pred_of(p), None, model, 1)
                for p in self.pairs if p["doc_id"] in docs]
        path = os.path.join(self.tmp, "repro.jsonl")
        pred_io.write_jsonl(path, rows)
        return path

    def test_docs_outside_fold1_and_smoothing(self):
        # d2, d3 are test docs of folds 2, 3 in the manifest; predict every pair causal
        path = self.write({"d2", "d3"}, lambda p: 1)
        rep = cr.crosscheck(path, self.man, expect_docs=2)
        self.assertEqual(rep["eval_manifest_gold"]["all"]["tp"], 2)
        self.assertEqual(rep["eval_manifest_gold"]["all"]["fp"], 4)
        self.assertEqual(rep["eval_manifest_gold"]["all"]["f1"], 50.0)
        self.assertAlmostEqual(rep["file_gold"]["all"]["f1"], 0.5)
        # smoothed: tp 3, predicted 7, gold 3 -> P 3/7, R 1
        self.assertAlmostEqual(rep["repo_smoothed"]["all"]["f1"], 2 * (3 / 7.0) / (3 / 7.0 + 1))
        self.assertEqual(rep["gold_disagreements"]["all"], 0)

    def test_gold_disagreement_is_reported_not_used_by_eval(self):
        path = self.write({"d1"}, lambda p: 1, gold_of=lambda p: 1, model="ilif")
        rep = cr.crosscheck(path, self.man)
        self.assertEqual(rep["gold_disagreements"]["inter"], 2)
        self.assertEqual(rep["eval_manifest_gold"]["all"]["tp"], 1)  # manifest gold
        self.assertEqual(rep["file_gold"]["all"]["tp"], 3)           # file gold

    def test_expect_docs(self):
        path = self.write({"d1"}, lambda p: 0)
        with self.assertRaises(ValueError):
            cr.crosscheck(path, self.man, expect_docs=2)

    def test_ilif_raw(self):
        path = self.write({"d1"}, lambda p: 1 if p["pair_type"] == "intra" else 0, model="ilif")
        raw = os.path.join(self.tmp, "raw.jsonl")
        pred_io.write_jsonl(raw, [
            {"doc_id": "d1", "node1": 0, "node2": 1, "gold": 2, "pred": 1, "pair_type": "intra"},
            {"doc_id": "d1", "node1": 0, "node2": 2, "gold": 0, "pred": 0, "pair_type": "inter"},
            {"doc_id": "d1", "node1": 1, "node2": 2, "gold": 0, "pred": 0, "pair_type": "inter"}])
        # raw doc ids get the 'ecbplus' suffix, the synthetic file does not use it: every cell differs
        rep = cr.crosscheck(path, self.man, ilif_raw=raw)
        self.assertEqual(rep["ilif_raw"]["raw_existence"]["all"]["tp"], 1)
        self.assertEqual(rep["ilif_raw"]["cells_different"], 4)

    def test_cli(self):
        path = self.write({"d1"}, lambda p: p["label"])
        out = os.path.join(self.tmp, "out", "x.json")
        self.assertEqual(cr.main(["--pred", path, "--manifest", self.man, "--out", out]), 0)
        with open(out, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["eval_manifest_gold"]["all"]["f1"], 100.0)
        self.assertEqual(cr.main(["--pred", path, "--manifest", self.man, "--expect-docs", "3"]), 1)


if __name__ == "__main__":
    unittest.main()
