"""Tests for eval/eval.py on a tiny synthetic manifest.

    python -m unittest eval.tests.test_eval -v     (or: python -m pytest eval/tests)

Every synthetic doc d<k> (test doc of fold k) has 3 events in sentences 0, 0, 2, hence 3 pairs:
    e1-e2 intra, e1-e3 inter, e2-e3 inter.
"""
import json
import logging
import os
import shutil
import tempfile
import unittest

from common import pred_io
from eval import eval as ev
from eval.tests.test_validate_predictions import _pairs_of

logging.disable(logging.CRITICAL)  # keep test output clean; results are checked through exit codes and the report

E12, E13, E23 = ("e1", "e2"), ("e1", "e3"), ("e2", "e3")


class EvalTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.manifest_dir = os.path.join(self.tmp, "manifest")
        self.pred_root = os.path.join(self.tmp, "predictions")
        self.out = os.path.join(self.tmp, "report", "tables", "ilif.json")
        self.llm_docs = ["d1"]
        self.causal = {}
        self.write_manifest({k: {E12} for k in range(1, 6)})

    def tearDown(self):
        shutil.rmtree(self.tmp)

    # ------------------------------------------------------------------ helpers
    def write_manifest(self, causal_by_fold, llm_docs=("d1",)):
        """causal_by_fold: {k: set of causal (e1, e2) of doc d<k>}."""
        os.makedirs(self.manifest_dir, exist_ok=True)
        self.causal = causal_by_fold
        pairs = []
        for k in range(1, 6):
            pairs += _pairs_of("d%d" % k, [0, 0, 2], causal_by_fold.get(k, set()))
        pred_io.write_jsonl(os.path.join(self.manifest_dir, "pairs.jsonl"), pairs)
        docs = ["d%d" % k for k in range(1, 6)]
        splits = {"version": "0.test", "dataset": "synthetic", "dev_topics": [],
                  "folds": [{"fold": k, "train_docs": [d for d in docs if d != "d%d" % k], "test_docs": ["d%d" % k]}
                            for k in range(1, 6)],
                  "llm_subset": {"fold": 1, "docs": list(llm_docs), "selection_seed": 42}}
        with open(os.path.join(self.manifest_dir, "splits.json"), "w") as f:
            json.dump(splits, f)

    def rows(self, k, preds=None, model="ilif", fold=None):
        """Prediction rows of doc d<k>; preds: {(e1, e2): 0/1}, default = gold."""
        out = []
        for p in _pairs_of("d%d" % k, [0, 0, 2], self.causal.get(k, set())):
            pred = p["label"] if preds is None else preds[(p["e1"], p["e2"])]
            out.append(pred_io.make_prediction(p["doc_id"], p["e1"], p["e2"], p["pair_type"], p["sent_dist"],
                                               p["label"], pred, None, model, fold or k))
        return out

    def write(self, rows, name, model="ilif"):
        path = os.path.join(self.pred_root, model, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return path

    def write_all_folds(self, preds=None, model="ilif"):
        for k in range(1, 6):
            self.write(self.rows(k, preds, model), "fold%d.jsonl" % k, model)

    def run_cli(self, *extra, **kw):
        model = kw.get("model", "ilif")
        argv = ["--pred", os.path.join(self.pred_root, model), "--manifest", self.manifest_dir] + list(extra)
        return ev.main(argv)

    def report(self, *extra):
        self.assertEqual(self.run_cli("--out", self.out, *extra), 0)
        with open(self.out, encoding="utf-8") as f:
            return json.load(f)

    # ------------------------------------------------------------------ metrics
    def test_perfect_prediction(self):
        self.write_manifest({k: {E12, E13} for k in range(1, 6)})
        self.write_all_folds()
        rep = self.report()
        for g in ("intra", "inter", "all"):
            m = rep["micro"][g]
            self.assertEqual((m["p"], m["r"], m["f1"]), (100.0, 100.0, 100.0))
        self.assertEqual(rep["micro"]["all"]["tp"], 10)
        self.assertEqual(rep["micro"]["all"]["n_pairs"], 15)

    def test_all_zero_prediction(self):
        self.write_all_folds(preds={E12: 0, E13: 0, E23: 0})
        rep = self.report()
        for g in ("intra", "inter", "all"):
            m = rep["micro"][g]
            self.assertEqual((m["p"], m["r"], m["f1"]), (0.0, 0.0, 0.0))
        self.assertEqual(rep["micro"]["all"]["fn"], 5)

    def test_prf_zero_denominators(self):
        self.assertEqual(ev.prf(0, 0, 0), (0.0, 0.0, 0.0))
        self.assertEqual(ev.prf(0, 3, 0), (0.0, 0.0, 0.0))
        self.assertEqual(ev.prf(1, 1, 1), (0.5, 0.5, 0.5))

    def test_hand_computed_example(self):
        # fold 1 only. gold causal: e1-e2 (intra), e1-e3 (inter). preds: e1-e2 = 1, e1-e3 = 0, e2-e3 = 1.
        #   intra: TP=1 FP=0 FN=0 -> P=R=F1=100.0
        #   inter: TP=0 FP=1 (e2-e3) FN=1 (e1-e3) -> P=R=F1=0.0
        #   all:   TP=1 FP=1 FN=1 -> P=R=F1=50.0
        self.write_manifest({1: {E12, E13}})
        self.write(self.rows(1, {E12: 1, E13: 0, E23: 1}), "fold1.jsonl")
        rep = self.report("--folds", "1")
        m = rep["micro"]
        self.assertEqual((m["intra"]["tp"], m["intra"]["fp"], m["intra"]["fn"]), (1, 0, 0))
        self.assertEqual((m["intra"]["p"], m["intra"]["r"], m["intra"]["f1"]), (100.0, 100.0, 100.0))
        self.assertEqual((m["inter"]["tp"], m["inter"]["fp"], m["inter"]["fn"]), (0, 1, 1))
        self.assertEqual((m["inter"]["p"], m["inter"]["r"], m["inter"]["f1"]), (0.0, 0.0, 0.0))
        self.assertEqual((m["all"]["tp"], m["all"]["fp"], m["all"]["fn"]), (1, 1, 1))
        self.assertEqual((m["all"]["p"], m["all"]["r"], m["all"]["f1"]), (50.0, 50.0, 50.0))
        self.assertEqual((m["inter"]["n_pairs"], m["inter"]["n_gold"]), (2, 1))

    def test_micro_average_differs_from_mean_of_f1(self):
        # fold 1: gold {e1-e2, e1-e3}, preds both 1 -> TP=2 FP=0 FN=0, F1=100.0
        # fold 2: gold {e1-e2}; preds e1-e3 = e2-e3 = 1, e1-e2 = 0 -> TP=0 FP=2 FN=1, F1=0.0
        # mean of fold F1 = 50.0; micro: TP=2 FP=2 FN=1 -> P=50.0, R=66.67, F1=57.14
        self.write_manifest({1: {E12, E13}, 2: {E12}})
        self.write(self.rows(1), "fold1.jsonl")
        self.write(self.rows(2, {E12: 0, E13: 1, E23: 1}), "fold2.jsonl")
        rep = self.report("--folds", "1,2")
        m = rep["micro"]["all"]
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (2, 2, 1))
        self.assertEqual((m["p"], m["r"], m["f1"]), (50.0, 66.67, 57.14))
        self.assertEqual(rep["per_fold"]["1"]["all"]["f1"], 100.0)
        self.assertEqual(rep["per_fold"]["2"]["all"]["f1"], 0.0)
        self.assertNotEqual(m["f1"], (100.0 + 0.0) / 2)

    def test_gold_comes_from_manifest_not_file(self):
        # the validator rejects a differing `gold`, so a file that lies about gold is an error, not a silent mismatch
        rows = self.rows(1)
        rows[0]["gold"] = 1 - rows[0]["gold"]
        self.write(rows, "fold1.jsonl")
        self.assertEqual(self.run_cli("--folds", "1"), 1)

    # ------------------------------------------------------------------ missing / unknown / duplicate pairs
    def test_missing_pairs_count_as_pred_zero(self):
        self.write_manifest({1: {E12, E13}})
        self.write(self.rows(1)[:1], "fold1.jsonl")  # only e1-e2 present; e1-e3 (gold) and e2-e3 missing
        rep = self.report("--folds", "1")
        self.assertEqual(rep["per_fold"]["1"]["n_missing"], 2)
        self.assertEqual(rep["n_missing_total"], 2)
        m = rep["micro"]["all"]
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 0, 1))
        self.assertEqual(m["n_pairs"], 3)

    def test_unknown_pair_is_error(self):
        rows = self.rows(1)
        rows[0]["e2"] = "e9"
        self.write(rows, "fold1.jsonl")
        self.assertEqual(self.run_cli("--folds", "1"), 1)

    def test_duplicate_pair_is_error(self):
        rows = self.rows(1)
        self.write(rows + [rows[0]], "fold1.jsonl")
        self.assertEqual(self.run_cli("--folds", "1"), 1)

    def test_missing_fold_file_is_error(self):
        for k in (1, 2, 3, 4):  # fold5.jsonl absent
            self.write(self.rows(k), "fold%d.jsonl" % k)
        self.assertEqual(self.run_cli(), 1)

    def test_model_folder_must_be_model_id(self):
        self.write(self.rows(1), "fold1.jsonl", model="bert")
        self.assertEqual(self.run_cli("--folds", "1", model="bert"), 1)

    # ------------------------------------------------------------------ llm_subset
    def test_llm_subset_empty_docs_is_error(self):
        self.write_manifest({1: {E12}}, llm_docs=())
        self.write(self.rows(1), "llm_subset.jsonl")
        self.assertEqual(self.run_cli("--subset", "llm_subset"), 1)

    def test_llm_subset_scored(self):
        # llm_subset = d1 (fold 1). gold {e1-e2}; preds e1-e2 = 1, e1-e3 = 1, e2-e3 = 0 -> TP=1 FP=1 FN=0
        self.write(self.rows(1, {E12: 1, E13: 1, E23: 0}), "llm_subset.jsonl")
        rep = self.report("--subset", "llm_subset")
        self.assertEqual((rep["split"], rep["folds"]), ("llm_subset", [1]))
        self.assertEqual(list(rep["per_fold"]), ["llm_subset"])
        m = rep["micro"]["all"]
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 0))
        self.assertEqual((m["p"], m["r"], m["f1"]), (50.0, 100.0, 66.67))

    def test_llm_only_model_subset(self):
        self.write(self.rows(1, model="dreci"), "llm_subset.jsonl", model="dreci")
        self.assertEqual(self.run_cli("--subset", "llm_subset", model="dreci"), 0)

    def test_folds_and_subset_are_exclusive(self):
        with self.assertRaises(SystemExit):
            self.run_cli("--folds", "1", "--subset", "llm_subset")

    # ------------------------------------------------------------------ output
    def test_out_json_keys_and_order(self):
        self.write_all_folds()
        rep = self.report()
        self.assertEqual(list(rep), ["model", "manifest_version", "dataset", "split", "folds", "micro", "per_fold",
                                     "n_missing_total"])
        self.assertEqual((rep["model"], rep["manifest_version"], rep["dataset"]), ("ilif", "0.test", "synthetic"))
        self.assertEqual((rep["split"], rep["folds"]), ("folds", [1, 2, 3, 4, 5]))
        self.assertEqual(list(rep["micro"]), ["intra", "inter", "all"])
        self.assertEqual(list(rep["micro"]["all"]), ["tp", "fp", "fn", "n_pairs", "n_gold", "p", "r", "f1"])
        self.assertEqual(list(rep["per_fold"]), ["1", "2", "3", "4", "5"])
        self.assertEqual(list(rep["per_fold"]["1"]), ["intra", "inter", "all", "n_missing"])
        self.assertEqual(rep["n_missing_total"], 0)

    def test_no_out_does_not_write(self):
        self.write_all_folds()
        self.assertEqual(self.run_cli(), 0)
        self.assertFalse(os.path.exists(self.out))


if __name__ == "__main__":
    unittest.main()
