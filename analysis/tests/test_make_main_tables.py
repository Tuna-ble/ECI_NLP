"""Tests for fold and subset comparisons using evaluator reports with distinct micro scores."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from analysis import make_main_tables as tables


def fake_report(pred_dir, manifest, splits):
    subset = splits == ["llm_subset"]

    def metrics(f1):
        return {g: {"p": 12.3, "r": 45.6, "f1": f1, "n_pairs": 20, "n_gold": 3} for g in tables.GROUPS}

    return {"model": Path(pred_dir).name, "manifest_version": "test", "dataset": "synthetic",
            "split": "llm_subset" if subset else "folds", "folds": [1] if subset else splits,
            "micro": metrics(71.23), "per_fold": {str(s): metrics(10.0 * i) for i, s in enumerate(splits, 1)}}


class MainTablesTest(unittest.TestCase):
    def test_mean_std(self):
        mean, std = tables.mean_std([23.96, 36.56, 32.45])
        self.assertAlmostEqual(mean, 30.99)
        # Squared deviations from 30.99 sum to 82.5774 over two degrees of freedom.
        self.assertAlmostEqual(std, (82.5774 / 2) ** 0.5)
        self.assertEqual(tables.mean_std([7]), (7, None))
        self.assertIsNone(tables.mean_std([]))

    def test_format_folds(self):
        self.assertEqual(tables.format_folds([1, 2, 5]), "1, 2, 5 (thiếu 3, 4)")
        self.assertEqual(tables.format_folds(range(1, 6)), "1, 2, 3, 4, 5")
        self.assertEqual(tables.format_folds([]), "chưa có")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "predictions" / "diffusECI"
        self.model.mkdir(parents=True)
        for name in ("fold1.jsonl", "fold2.jsonl", "llm_subset.jsonl"):
            (self.model / name).touch()
        self.output = self.root / "tables"
        self.argv = ["--pred-root", str(self.model.parent), "--manifest", str(self.root / "manifest"),
                     "--tables-dir", str(self.output), "--figures-dir", str(self.root / "figures"), "--no-figures"]

    def test_partial_and_repeatable(self):
        with patch.object(tables.ev, "evaluate", side_effect=fake_report) as evaluate:
            self.assertEqual(tables.main(self.argv), 0)
            self.assertEqual(evaluate.call_args_list, [
                call(str(self.model), str(self.root / "manifest"), [1, 2]),
                call(str(self.model), str(self.root / "manifest"), ["llm_subset"])])
            snapshot = {p.name: p.read_bytes() for p in self.output.iterdir()}
            self.assertEqual(tables.main(self.argv), 0)
            self.assertEqual(snapshot, {p.name: p.read_bytes() for p in self.output.iterdir()})
        folds = snapshot["main_folds.md"].decode("utf-8")
        self.assertIn("1, 2 (thiếu 3, 4, 5) |" + " 12.30 / 45.60 / 71.23 |" * 3, folds)
        self.assertIn("| DiffusECI-base | 10.00 | 20.00 |" + " chưa có |" * 3 + " 15.00 ± 7.07 |", folds)
        self.assertIn("| iLIF |" + " chưa có |" * 4, folds)
        subset = snapshot["main_llm_subset.md"].decode("utf-8")
        self.assertIn("`llm_subset` (fold 1)", subset)
        self.assertIn("71.23 | 20 | 3 |", subset)
        self.assertIn("| Dr.ECI |" + " chưa có |" * 5, subset)
        numbers = json.loads(snapshot["main_numbers.json"])
        self.assertEqual(numbers["missing"]["folds"]["diffusECI"], [3, 4, 5])
        self.assertEqual(numbers["folds"]["diffusECI"], fake_report(str(self.model), "", [1, 2]))
        self.assertIsNone(numbers["llm_subset"]["dreci"])
        self.assertFalse((self.root / "figures").exists())

    def test_fold_error_preserves_subset(self):
        for exc in (tables.ev.EvalError, IOError, ValueError):
            with self.subTest(exc=exc), patch.object(tables.ev, "evaluate", side_effect=[
                    exc("bad fold"), fake_report(str(self.model), "", ["llm_subset"])]):
                self.assertEqual(tables.main(self.argv), 1)
                folds = (self.output / "main_folds.md").read_text(encoding="utf-8")
                self.assertIn("| DiffusECI-base | lỗi: bad fold | lỗi: bad fold | chưa có |", folds)
                numbers = json.loads((self.output / "main_numbers.json").read_text(encoding="utf-8"))
                self.assertIsNone(numbers["folds"]["diffusECI"])
                self.assertEqual(numbers["llm_subset"]["diffusECI"]["split"], "llm_subset")


if __name__ == "__main__":
    unittest.main()
