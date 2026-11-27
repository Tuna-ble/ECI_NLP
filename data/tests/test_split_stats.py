"""Tests for data/scripts/split_stats.py on a tiny synthetic manifest.

    python -m unittest data.tests.test_split_stats -v
"""
import json
import os
import shutil
import tempfile
import unittest

from common import manifest_io
from data.scripts import split_stats


def _doc(doc_id, topic, sent_ids):
    events = [{"event_id": "e%d" % (i + 1), "sent_id": s, "token_start": 0, "token_end": 0, "trigger": "x"}
              for i, s in enumerate(sent_ids)]
    return {"doc_id": doc_id, "topic": topic, "sentences": [["x"]] * (max(sent_ids) + 1), "events": events}


class SplitStatsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        docs = [_doc("a", "1", [0, 0, 1]), _doc("b", "2", [0, 1]), _doc("c", "37", [0, 0])]
        pairs = [
            {"doc_id": "a", "e1": "e1", "e2": "e2", "pair_type": "intra", "sent_dist": 0, "label": 1, "source": "xml"},
            {"doc_id": "a", "e1": "e1", "e2": "e3", "pair_type": "inter", "sent_dist": 1, "label": 1, "source": "tab"},
            {"doc_id": "a", "e1": "e2", "e2": "e3", "pair_type": "inter", "sent_dist": 1, "label": 0},
            {"doc_id": "b", "e1": "e1", "e2": "e2", "pair_type": "inter", "sent_dist": 1, "label": 0},
            {"doc_id": "c", "e1": "e1", "e2": "e2", "pair_type": "intra", "sent_dist": 0, "label": 1, "source": "tab"},
        ]
        manifest_io.write_jsonl(os.path.join(self.tmp, "documents.jsonl"), docs)
        manifest_io.write_jsonl(os.path.join(self.tmp, "pairs.jsonl"), pairs)
        splits = {"version": "t", "dataset": "synthetic", "dev_topics": ["37"],
                  "folds": [{"fold": 1, "train_docs": ["b"], "test_docs": ["a"]},
                            {"fold": 2, "train_docs": ["a"], "test_docs": ["b"]}],
                  "llm_subset": {"fold": 1, "docs": ["a"], "selection_seed": 42}}
        with open(os.path.join(self.tmp, "splits.json"), "w") as f:
            json.dump(splits, f)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_rows(self):
        rows = {r["split"]: r for r in split_stats.split_rows(self.tmp)}
        self.assertEqual(list(rows), ["dev", "fold 1 test", "fold 2 test", "llm_subset"])
        a = rows["fold 1 test"]
        self.assertEqual((a["topics"], a["docs"], a["events"]), ("1", 1, 3))
        self.assertEqual((a["pairs_intra"], a["pairs_inter"], a["causal_intra"], a["causal_inter"]), (1, 2, 1, 1))
        self.assertEqual((a["tab_intra"], a["tab_inter"]), (0, 1))
        self.assertEqual((rows["dev"]["docs"], rows["dev"]["tab_intra"]), (1, 1))
        self.assertEqual(rows["llm_subset"]["pairs_inter"], 2)

    def test_markdown(self):
        md = split_stats.format_markdown(split_stats.split_rows(self.tmp))
        self.assertIn("| fold 1 test | 1 | 1 | 3 | 1 | 2 | 1 (100.0%) | 1 (50.0%) | 0 / 1 |", md)
        self.assertIn("| fold 2 test | 2 | 1 | 2 | 0 | 1 | 0 (-) | 0 (0.0%) | 0 / 0 |", md)


if __name__ == "__main__":
    unittest.main()
