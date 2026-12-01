import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


merge_reasoner = _load_module("test_dreci_merge_reasoner", SCRIPTS_DIR / "merge_reasoner.py")
choose = _load_module("test_dreci_choose", SCRIPTS_DIR / "agent2" / "choose.py")


class StageReconciliationTests(unittest.TestCase):
    def test_find_reasoner_files_skips_previous_outputs_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            good = root / "dreci_batch001_1_10" / "reasoner_ds.jsonl"
            archived = root / "previous_outputs_20261201_020000" / "reasoner_ds.jsonl"
            good.parent.mkdir(parents=True)
            archived.parent.mkdir(parents=True)
            good.write_text("", encoding="utf-8")
            archived.write_text("", encoding="utf-8")

            found = merge_reasoner.find_reasoner_files(root)
            self.assertEqual(found, [good])

    def test_extract_rules_valid_and_malformed(self):
        rules = merge_reasoner.extract_rules('```json\n{"Answer": "Yes", "Rules": ["Rule 1", "Rule 3"]}\n```')
        self.assertEqual(rules["Rule 1"], "Yes")
        self.assertEqual(rules["Rule 3"], "Yes")
        self.assertEqual(rules["Rule 2"], "No")

        with self.assertRaisesRegex(ValueError, "no parseable Rules"):
            merge_reasoner.extract_rules("The answer is unclear without JSON.")

        with self.assertRaisesRegex(ValueError, "Unknown Reasoner rule"):
            merge_reasoner.extract_rules('{"Rules": ["Rule 99"]}')

    def test_reconcile_fills_zero_only_for_choose_rejected(self):
        gt_ids = ["doc::e1::e2", "doc::e1::e3"]
        pred_by_id = {"doc::e1::e2": 1}
        status_by_id = {
            "doc::e1::e2": {"pair_id": "doc::e1::e2", "status": "CHOOSE_SELECTED"},
            "doc::e1::e3": {"pair_id": "doc::e1::e3", "status": "CHOOSE_REJECTED"},
        }
        resolved, rejected = merge_reasoner.reconcile_stage_predictions(gt_ids, pred_by_id, status_by_id)
        self.assertEqual(resolved, {"doc::e1::e2": 1, "doc::e1::e3": 0})
        self.assertEqual(rejected, ["doc::e1::e3"])

    def test_reconcile_raises_for_selected_or_unclassified_missing_pair(self):
        gt_ids = ["doc::e1::e2", "doc::e1::e3", "doc::e1::e4"]
        pred_by_id = {"doc::e1::e2": 1}
        status_by_id = {
            "doc::e1::e2": {"pair_id": "doc::e1::e2", "status": "CHOOSE_SELECTED"},
            "doc::e1::e3": {"pair_id": "doc::e1::e3", "status": "CHOOSE_SELECTED"},
        }
        with self.assertRaises(ValueError) as ctx:
            merge_reasoner.reconcile_stage_predictions(gt_ids, pred_by_id, status_by_id)
        message = str(ctx.exception)
        self.assertIn("doc::e1::e3", message)
        self.assertIn("doc::e1::e4", message)

    def test_choose_classify_distinguishes_selected_rejected_unparsed(self):
        sel = {
            "doc_id": "d1",
            "events_id": ["e1", "e2"],
            "causation_ans": '{"Answer": "Yes"}',
            "causal_ans": '{"Answer": "No"}',
            "causality_ans": '{"Answer": "No"}',
        }
        rej = {
            "doc_id": "d1",
            "events_id": ["e1", "e3"],
            "causation_ans": '{"Answer": "No"}',
            "causal_ans": '{"Answer": "No"}',
            "causality_ans": '{"Answer": "No"}',
        }
        unp = {
            "doc_id": "d1",
            "events_id": ["e1", "e4"],
            "causation_ans": "invalid output",
            "causal_ans": '{"Answer": "No"}',
            "causality_ans": '{"Answer": "No"}',
        }
        self.assertEqual(choose.classify_choose_item(sel)[:3], ("CHOOSE_SELECTED", 1, 0))
        self.assertEqual(choose.classify_choose_item(rej)[:3], ("CHOOSE_REJECTED", 0, 0))
        self.assertEqual(choose.classify_choose_item(unp)[:3], ("EXPLORER_UNPARSED", 0, 1))


if __name__ == "__main__":
    unittest.main()
