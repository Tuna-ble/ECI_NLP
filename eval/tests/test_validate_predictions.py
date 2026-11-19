"""Tests for eval/validate_predictions.py on a tiny synthetic manifest, including deliberately broken files.

    python -m unittest eval.tests.test_validate_predictions -v     (or: python -m pytest eval/tests)
"""
import json
import logging
import os
import shutil
import tempfile
import unittest

from common import pred_io
from eval import validate_predictions as vp

logging.disable(logging.CRITICAL)  # keep test output clean; results are checked through the Report counters


def _pairs_of(doc_id, sent_ids, causal):
    """All pairs of one synthetic document; causal = set of (e1, e2) with label 1."""
    rows = []
    for i in range(len(sent_ids)):
        for j in range(i + 1, len(sent_ids)):
            e1, e2 = "e%d" % (i + 1), "e%d" % (j + 1)
            dist = sent_ids[j] - sent_ids[i]
            rows.append({"doc_id": doc_id, "e1": e1, "e2": e2, "pair_type": "intra" if dist == 0 else "inter",
                         "sent_dist": dist, "label": 1 if (e1, e2) in causal else 0})
    return rows


class ValidatePredictionsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.manifest_dir = os.path.join(self.tmp, "manifest")
        os.makedirs(self.manifest_dir)
        # one test doc per fold, 3 events each (sentences 0, 0, 2) -> 3 pairs per doc
        pairs = []
        for k in range(1, 6):
            pairs += _pairs_of("d%d" % k, [0, 0, 2], {("e1", "e2")})
        pred_io.write_jsonl(os.path.join(self.manifest_dir, "pairs.jsonl"), pairs)
        docs = ["d%d" % k for k in range(1, 6)]
        splits = {"version": "test", "dataset": "synthetic", "dev_topics": [],
                  "folds": [{"fold": k, "train_docs": [d for d in docs if d != "d%d" % k], "test_docs": ["d%d" % k]}
                            for k in range(1, 6)],
                  "llm_subset": {"fold": 1, "docs": ["d1"], "selection_seed": 42}}
        with open(os.path.join(self.manifest_dir, "splits.json"), "w") as f:
            json.dump(splits, f)
        self.manifest = vp.Manifest(self.manifest_dir)
        self.gold_d1 = [p for p in pairs if p["doc_id"] == "d1"]

    def tearDown(self):
        shutil.rmtree(self.tmp)

    # ------------------------------------------------------------------ helpers
    def good_rows(self, model="ilif", fold=1):
        return [pred_io.make_prediction(p["doc_id"], p["e1"], p["e2"], p["pair_type"], p["sent_dist"], p["label"],
                                        p["label"], 0.9 if p["label"] else 0.1, model, fold) for p in self.gold_d1]

    def write(self, rows, model="ilif", name="fold1.jsonl", raw_lines=None):
        path = os.path.join(self.tmp, "predictions", model, name)
        if not os.path.isdir(os.path.dirname(path)):
            os.makedirs(os.path.dirname(path))
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
            for line in raw_lines or []:
                f.write(line + "\n")
        return path

    def check(self, path):
        return vp.validate_file(path, self.manifest)

    def assert_invalid(self, rows, **kw):
        rep = self.check(self.write(rows, **kw))
        self.assertGreater(rep.n_errors, 0)
        return rep

    # ------------------------------------------------------------------ valid files
    def test_good_file_passes(self):
        rep = self.check(self.write(self.good_rows()))
        self.assertEqual((rep.n_errors, rep.n_warnings), (0, 0))

    def test_null_score_is_allowed(self):
        rows = self.good_rows()
        for r in rows:
            r["score"] = None
        self.assertEqual(self.check(self.write(rows)).n_errors, 0)

    def test_missing_pair_is_warning_only(self):
        rep = self.check(self.write(self.good_rows()[:-1]))
        self.assertEqual(rep.n_errors, 0)
        self.assertEqual(rep.n_warnings, 1)

    def test_llm_subset_file(self):
        rep = self.check(self.write(self.good_rows(model="dreci"), model="dreci", name="llm_subset.jsonl"))
        self.assertEqual(rep.n_errors, 0)

    # ------------------------------------------------------------------ deliberately broken files
    def test_missing_field(self):
        rows = self.good_rows()
        del rows[0]["score"]
        self.assert_invalid(rows)

    def test_unknown_field(self):
        rows = self.good_rows()
        rows[0]["prob"] = 0.3
        self.assert_invalid(rows)

    def test_pred_out_of_range(self):
        rows = self.good_rows()
        rows[0]["pred"] = 2
        self.assert_invalid(rows)

    def test_pred_bool_or_string(self):
        rows = self.good_rows()
        rows[0]["pred"] = True
        rows[1]["pred"] = "1"
        self.assertEqual(self.assert_invalid(rows).n_errors, 2)

    def test_identifier_wrong_type_does_not_crash(self):
        rows = self.good_rows()
        rows[0]["e1"] = ["e1"]           # unhashable: used to raise TypeError when building the pair key
        rows[1]["e2"] = {"id": "e3"}
        rows[2]["doc_id"] = 1
        rep = self.assert_invalid(rows)
        self.assertEqual(rep.n_errors, 3)  # one schema error per row, no manifest lookup

    def test_score_wrong_type(self):
        rows = self.good_rows()
        rows[0]["score"] = "0.5"
        self.assert_invalid(rows)

    def test_invalid_model_id_in_row(self):
        rows = self.good_rows()
        rows[0]["model"] = "iLIF"
        self.assert_invalid(rows)

    def test_model_not_matching_folder(self):
        self.assert_invalid(self.good_rows(model="diffusECI"), model="ilif")

    def test_unknown_model_folder(self):
        self.assert_invalid(self.good_rows(), model="bert")

    def test_bad_file_name(self):
        self.assert_invalid(self.good_rows(), name="fold6.jsonl")

    def test_wrong_fold_field(self):
        self.assert_invalid(self.good_rows(fold=2))

    def test_llm_only_model_with_fold_file(self):
        self.assert_invalid(self.good_rows(model="dreci"), model="dreci", name="fold1.jsonl")

    def test_pair_not_in_manifest(self):
        rows = self.good_rows()
        rows[0]["e2"] = "e9"
        self.assert_invalid(rows)

    def test_reversed_pair(self):
        rows = self.good_rows()
        rows[0]["e1"], rows[0]["e2"] = rows[0]["e2"], rows[0]["e1"]
        self.assert_invalid(rows)

    def test_doc_outside_fold(self):
        rows = self.good_rows()
        rows[0]["doc_id"] = "d2"  # d2 is a test doc of fold 2, not fold 1
        self.assert_invalid(rows)

    def test_duplicate_pair(self):
        rows = self.good_rows()
        self.assert_invalid(rows + [rows[0]])

    def test_gold_differs_from_manifest(self):
        rows = self.good_rows()
        rows[0]["gold"] = 1 - rows[0]["gold"]
        self.assert_invalid(rows)

    def test_pair_type_and_sent_dist_differ(self):
        rows = self.good_rows()
        rows[0]["pair_type"] = "inter"
        rows[1]["sent_dist"] = 5
        self.assertGreaterEqual(self.assert_invalid(rows).n_errors, 2)

    def test_bad_json_line(self):
        self.assert_invalid(self.good_rows(), raw_lines=["{not json"])

    def test_cli_exit_codes(self):
        good = self.write(self.good_rows())
        bad_rows = self.good_rows()
        bad_rows[0]["pred"] = 2
        bad = self.write(bad_rows, name="fold2.jsonl")
        self.assertEqual(vp.main([good, "--manifest", self.manifest_dir]), 0)
        self.assertEqual(vp.main([good, bad, "--manifest", self.manifest_dir]), 1)


if __name__ == "__main__":
    unittest.main()
