"""End-to-end comparisons on a five-fold manifest with unequal document scores."""
import json
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis import backbone_ablation as ablation
from common import pred_io
from eval import eval as ev


class BackboneAblationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.pred = root / "predictions"
        self.manifest = root / "manifest"
        self.runs = root / "runs"
        self.manifest.mkdir()
        self.runs.mkdir()
        self.md = root / "tables" / "result.md"
        self.json = self.md.with_suffix(".json")
        self.argv = ["--pred-root", str(self.pred), "--manifest", str(self.manifest),
                     "--runs", str(self.runs), "--out", str(self.md), "--json", str(self.json),
                     "--n-boot", "200", "--seed", "17"]

        folds, pairs = [], []
        for k in range(1, 6):
            docs = ["a%d" % k, "b%d" % k]
            folds.append({"fold": k, "train_docs": [], "test_docs": docs})
            for doc in docs:
                for e1, e2, dist, label in [("e1", "e2", 0, 1), ("e1", "e3", 1, 0), ("e2", "e3", 1, 1)]:
                    pairs.append({"doc_id": doc, "e1": e1, "e2": e2, "label": label,
                                  "pair_type": "inter" if dist else "intra", "sent_dist": dist})
            for model in ("ilif", "ilif_roberta"):
                (self.runs / ("%s_fold%d.yaml" % (model, k))).write_text(
                    json.dumps({"best_dev_f1": k / 10}), encoding="utf-8")
        splits = {"version": "test", "dataset": "synthetic", "folds": folds,
                  "llm_subset": {"fold": 1, "docs": ["b1", "a1"]}}
        (self.manifest / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
        pred_io.write_jsonl(self.manifest / "pairs.jsonl", pairs)
        (self.runs / "dreci_llm_subset.yaml").write_text("llm:\n  api_model: fixture-api\n", encoding="utf-8")
        (self.runs / "vanilla_llm_subset.yaml").write_text("llm: {}\n", encoding="utf-8")

        for model in ("ilif", "ilif_roberta", "roberta_base", "diffusECI", "dreci", "vanilla_llm", "cot_llm"):
            for fold in folds:
                k = fold["fold"]
                if k > 1 and model in pred_io.LLM_SUBSET_ONLY_MODELS:
                    continue
                rows = []
                for pair in pairs:
                    doc = pair["doc_id"]
                    if doc not in fold["test_docs"]:
                        continue
                    gold = pair["label"]
                    pred = gold if doc.startswith("a") else 0
                    if model in ("ilif_roberta", "vanilla_llm"):
                        pred = gold if k != 5 else pred
                    elif model in ("roberta_base", "diffusECI"):
                        pred = gold if doc.startswith("a") else 1
                    rows.append(pred_io.make_prediction(doc, pair["e1"], pair["e2"], pair["pair_type"],
                                                        pair["sent_dist"], gold, pred, None, model, k))
                if model not in pred_io.LLM_SUBSET_ONLY_MODELS:
                    pred_io.write_predictions(pred_io.prediction_path(model, k, self.pred), rows)
                if k == 1:
                    pred_io.write_predictions(pred_io.prediction_path(model, "llm_subset", self.pred), rows)

    def generate(self):
        self.assertEqual(ablation.main(self.argv), 0)
        return json.loads(self.json.read_text(encoding="utf-8"))

    def test_shared_metrics_and_cards(self):
        data = self.generate()
        report = data["folds"]["ilif_roberta"]
        expected = ev.evaluate(str(self.pred / "ilif_roberta"), str(self.manifest), [1, 2, 3, 4, 5])
        self.assertEqual(report["micro"], expected["micro"])
        self.assertEqual(report["per_fold"], expected["per_fold"])
        self.assertNotEqual(report["micro"]["all"]["f1"], report["fold_mean"])
        self.assertAlmostEqual(report["fold_sample_std"], statistics.stdev([100] * 4 + [66.67]))
        self.assertEqual(report["dev_f1"]["3"], 30)
        self.assertEqual(data["llm_subset"]["dreci"]["backbone"], "fixture-api")
        for model in ("vanilla_llm", "cot_llm"):
            self.assertEqual(data["llm_subset"][model]["backbone"], "TODO(verify)")
        self.assertIn("66,67", self.md.read_text(encoding="utf-8"))

    def test_bootstrap_and_repeatability(self):
        data = self.generate()
        result = data["comparisons"][0]["all"]
        low, high = result["ci95"]
        self.assertLess(low, result["delta"])
        self.assertLess(result["delta"], high)
        self.assertAlmostEqual(result["delta"], 100 * (36 / 38 - 20 / 30))
        self.assertEqual(result["positive_folds"], 4)
        self.assertAlmostEqual(data["encoder_share"], result["delta"] / (100 * (40 / 45 - 20 / 30)))
        self.assertEqual(data["llm_comparisons"][0]["all"]["ci95"], [0, 100])
        before = [path.read_bytes() for path in (self.md, self.json)]
        self.generate()
        self.assertEqual(before, [path.read_bytes() for path in (self.md, self.json)])
        for content in before:
            self.assertNotIn(b"\r", content)

    def test_identical_systems(self):
        data = self.generate()
        for comparison in (data["comparisons"][3], data["llm_comparisons"][1]):
            for g in ev.GROUPS:
                self.assertEqual(comparison[g]["delta"], 0)
                self.assertEqual(comparison[g]["ci95"], [0, 0])

    def test_zero_gap_omits_share(self):
        for k in range(1, 6):
            rows = pred_io.read_predictions(pred_io.prediction_path("ilif", k, self.pred))
            for r in rows:
                r["model"] = "roberta_base"
            pred_io.write_predictions(pred_io.prediction_path("roberta_base", k, self.pred), rows)
        self.assertNotIn("encoder_share", self.generate())
        self.assertNotIn("Tỷ lệ chênh lệch", self.md.read_text(encoding="utf-8"))

    def test_missing_file(self):
        (self.pred / "ilif_roberta" / "fold3.jsonl").unlink()
        # test_analysis disables logging globally during discovery.
        with patch.object(ablation.log, "error") as error:
            self.assertEqual(ablation.main(self.argv), 1)
        error.assert_called_once()
        self.assertRegex(str(error.call_args[0][-1]), r"prediction file not found.*ilif_roberta.*fold3\.jsonl")
        self.assertFalse(self.md.exists())
        self.assertFalse(self.json.exists())


if __name__ == "__main__":
    unittest.main()
