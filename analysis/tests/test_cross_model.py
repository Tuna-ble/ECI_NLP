"""Cross-model reports on synthetic predictions and a five-fold manifest."""
import csv
import itertools
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from typing import Optional
import unittest
from unittest.mock import patch

from analysis import cross_model as cm
from common import manifest_io, pred_io
from eval import eval as ev


class CrossModelTest(unittest.TestCase):
    """Exercise every four-model correctness pattern for each gold label."""

    def setUp(self):
        # type: () -> None
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.manifest = root / "manifest"
        self.manifest.mkdir()
        self.predictions = root / "predictions"
        self.annotations = root / "annotations"
        self.annotations.mkdir()
        self.out_md = root / "report.md"
        self.out_json = root / "report.json"
        self.argv = ["--manifest", str(self.manifest), "--pred-root", str(self.predictions),
                     "--annotations", str(self.annotations), "--out-md", str(self.out_md),
                     "--out-json", str(self.out_json)]
        self.cases = {fold: [] for fold in cm.FOLDS}
        pairs, docs = [], []
        for gold, correct in itertools.product((0, 1), itertools.product((0, 1), repeat=4)):
            doc_id = "g%d-%s" % (gold, "".join(map(str, correct)))
            self.add_case(1, doc_id, gold, correct, correct[3], pairs, docs)
        for fold in cm.FOLDS[1:]:
            self.add_case(fold, "d%d" % fold, 1, (1, 1, 1, 1), 0, pairs, docs)
        manifest_io.write_jsonl(self.manifest / "pairs.jsonl", pairs)
        manifest_io.write_jsonl(self.manifest / "documents.jsonl", docs)
        manifest_io.write_json(self.manifest / "splits.json", {
            "version": "0.test", "dataset": "synthetic", "dev_topics": [],
            "folds": [{"fold": fold, "test_docs": [p["doc_id"] for p, _ in self.cases[fold]],
                       "train_docs": [doc["doc_id"] for doc in docs if doc["topic"] != str(fold)]}
                      for fold in cm.FOLDS],
            "llm_subset": {"fold": 1, "docs": [p["doc_id"] for p, _ in self.cases[1]], "selection_seed": 42},
        })
        for model in cm.TRAINED:
            for fold in cm.FOLDS:
                self.write_preds(model, fold)
        for model in cm.MODELS:
            self.write_preds(model, cm.SUBSET)

    def add_case(self, fold, doc_id, gold, correct, sent_dist, pairs, docs):
        # type: (int, str, int, tuple, int, list, list) -> None
        """Add a document with a two-token trigger and a pipe in its text."""
        event = {"event_id": "e2", "sent_id": sent_dist, "token_start": 0 if sent_dist else 4,
                 "token_end": 0 if sent_dist else 4, "trigger": "floods"}
        sentences = [["A", "storm", "front", "|", "floods"], ["floods", "spread"]]
        docs.append(dict(doc_id=doc_id, topic=str(fold), sentences=sentences,
                         events=[dict(event_id="e1", sent_id=0, token_start=1, token_end=2, trigger="storm front"),
                                 event]))
        pair = dict(doc_id=doc_id, e1="e1", e2="e2", pair_type="inter" if sent_dist else "intra",
                    sent_dist=sent_dist, label=gold)
        pairs.append(pair)
        self.cases[fold].append((pair, correct))

    def write_preds(self, model, split, drop=None):
        # type: (str, cm.Split, Optional[str]) -> Path
        """Write predictions with one optionally omitted pair."""
        fold = 1 if split == cm.SUBSET else split
        path = pred_io.prediction_path(model, split, str(self.predictions))
        index = cm.MAIN_MODELS.index(model) if model in cm.MAIN_MODELS else None
        rows = []
        for pair, correct in self.cases[fold]:
            if pair["doc_id"] == drop:
                continue
            ok = correct[index] if index is not None else False
            rows.append(pred_io.make_prediction(pair["doc_id"], pair["e1"], pair["e2"], pair["pair_type"],
                                                pair["sent_dist"], pair["label"],
                                                pair["label"] if ok else 1 - pair["label"], None, model, fold))
        pred_io.write_predictions(path, rows)
        return Path(path)

    def write_annotations(self, model, doc_id, codes):
        # type: (str, str, str) -> None
        """Write one annotation row."""
        with (self.annotations / (model + ".csv")).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["doc_id", "e1", "e2", "error_types"])
            writer.writerow([doc_id, "e1", "e2", codes])

    def report(self):
        # type: () -> dict
        """Build the report without writing files."""
        return cm.build_report(str(self.manifest), str(self.predictions), str(self.annotations))

    def test_confusion_matches_eval(self):
        for model, totals in self.report()["model_metrics"].items():
            scopes = [list(cm.FOLDS), [cm.SUBSET]] if model in cm.TRAINED else [[cm.SUBSET]]
            for splits in scopes:
                expected = ev.evaluate(str(self.predictions / model), str(self.manifest), splits)
                for split in splits:
                    for scope in ev.GROUPS:
                        actual = totals["per_split"][cm.split_name(split)][scope]
                        self.assertEqual(actual, {k: expected["per_fold"][str(split)][scope][k] for k in actual})
                if splits == list(cm.FOLDS):
                    for scope in ev.GROUPS:
                        actual = totals["fold_micro"][scope]
                        self.assertEqual(actual, {k: expected["micro"][scope][k] for k in actual})

    def test_eval_disagreement_prevents_writes(self):
        original = ev.evaluate
        for target in ("per_fold", "micro"):
            with self.subTest(target=target):
                def wrong(pred_dir, manifest_dir, splits):
                    # type: (str, str, list) -> dict
                    result = original(pred_dir, manifest_dir, splits)
                    entry = result["per_fold"][str(splits[0])] if target == "per_fold" else result["micro"]
                    entry["inter"]["fp"] += 1
                    return result

                with patch.object(ev, "evaluate", side_effect=wrong):
                    with self.assertRaisesRegex(AssertionError, "TP/FP/FN"):
                        cm.main(self.argv)
                self.assertFalse(self.out_md.exists())
                self.assertFalse(self.out_json.exists())

    def test_different_pair_keys_raise(self):
        original = cm.load_records

        def drop_record(pred_dir, manifest_dir, splits):
            # type: (str, str, list) -> list
            rows = original(pred_dir, manifest_dir, splits)
            return rows[:-1] if Path(pred_dir).name == "ilif" and splits == [1] else rows

        with patch.object(cm, "load_records", side_effect=drop_record):
            with self.assertRaisesRegex(AssertionError, "tập khóa cặp khác nhau"):
                self.report()

    def test_partitions_and_priority(self):
        report = self.report()
        a, b = report["table_a"], report["table_b"]
        self.assertEqual(tuple(a["patterns"]), cm.PATTERN_NAMES)
        self.assertEqual(a["folds"], [1, 2, 3, 4, 5])
        for table, group_field in ((a, "patterns"), (b, "patterns"), (b, "groups")):
            for gold, scope in itertools.product((0, 1), ev.GROUPS):
                self.assertEqual(sum(group[gold][scope] for group in table[group_field].values()),
                                 table["totals"][gold][scope])
        for gold in (0, 1):
            self.assertEqual([group[gold]["all"] for group in b["patterns"].values()], [2] * 8)
            self.assertEqual([group[gold]["all"] for group in b["groups"].values()], [1, 2, 1, 6, 6])
            self.assertEqual([group[gold]["all"] for group in b["trained_only"].values()],
                             [1, 1, 1, 1, 1, 1])
            self.assertNotIn("R", b["trained_only"])
            self.assertEqual(b["groups"]["paper_wrong"][gold], dict(all=2, intra=2, inter=0))
            self.assertEqual(b["paper_wrong_roberta_correct"][gold], dict(all=1, intra=1, inter=0))
            self.assertEqual(b["dreci_correct_vanilla_cot_wrong"][gold]["all"], 8)
        markdown = cm.format_markdown(report)
        self.assertRegex(markdown, r"\| Cả 3 mô hình paper cùng sai \|[^\n]*\n\| ↳ trong đó R đúng \|")
        self.assertNotIn("↳ Chỉ R |", markdown)
        records, _, _ = cm.load_scored(str(self.manifest), str(self.predictions))
        priority = records[cm.SUBSET][(cm.SUBSET, "g1-0010", "e1", "e2")]
        self.assertEqual(cm.classify_subset(priority), ("paper_wrong", None))

    def test_oracle_and_jaccard(self):
        report = self.report()
        a, b = report["table_a"], report["table_b"]
        self.assertEqual(b["oracle"]["trained_union"]["all"],
                         dict(tp=14, fp=14, fn=2, p=50.0, r=87.5, f1=63.64))
        self.assertEqual(b["oracle"]["main_union"]["all"],
                         dict(tp=15, fp=15, fn=1, p=50.0, r=93.75, f1=65.22))
        self.assertEqual(a["oracle"]["trained_union"]["all"]["tp"], 18)
        self.assertEqual(tuple(a["oracle"]), cm.TRAINED + ("trained_union",))
        self.assertIn("dreci", b["oracle"])
        self.assertEqual(len(a["overlap"]), 3)
        self.assertEqual(len(b["overlap"]), 15)
        for kind in ("fn", "fp"):
            pair = b["overlap"]["diffusECI/ilif"][kind]
            self.assertEqual(pair["all"], dict(intersection=4, union=12, jaccard=1 / 3))
            self.assertEqual(pair["intra"], dict(intersection=2, union=6, jaccard=1 / 3))
        self.assertEqual(b["overlap"]["dreci/vanilla_llm"]["fn"]["inter"],
                         dict(intersection=0, union=8, jaccard=0.0))
        empty = cm.overlap({}, dict.fromkeys(cm.TRAINED, "ok"), cm.TRAINED)
        self.assertEqual(empty["diffusECI/ilif"]["fp"]["all"], dict(intersection=0, union=0, jaccard=None))

    def test_missing_pair_and_missing_or_invalid_files(self):
        self.write_preds("diffusECI", 1, drop="g1-1111")
        records, _, _ = cm.load_scored(str(self.manifest), str(self.predictions))
        self.assertEqual(records[1][(1, "g1-1111", "e1", "e2")]["pred"]["diffusECI"], 0)
        Path(pred_io.prediction_path("dreci", cm.SUBSET, str(self.predictions))).unlink()
        Path(pred_io.prediction_path("ilif", 4, str(self.predictions))).unlink()
        invalid = self.write_preds("roberta_base", 2)
        invalid.write_text("invalid JSON\n", encoding="utf-8")
        self.assertEqual(cm.main(self.argv), 1)
        md = self.out_md.read_text(encoding="utf-8")
        report = json.loads(self.out_json.read_text(encoding="utf-8"))
        self.assertIn("lỗi: roberta_base/fold2.jsonl: 1 validation errors", md)
        self.assertNotIn(str(self.predictions), md)
        self.assertEqual(report["availability"]["fold4"]["ilif"], cm.MISSING)
        self.assertEqual(report["table_a"]["folds"], [1, 3, 5])
        self.assertEqual(report["table_b"]["groups"]["trained_only"], cm.MISSING)
        self.assertEqual(report["table_b"]["paper_wrong_roberta_correct"], cm.MISSING)
        self.assertEqual(report["table_b"]["dreci_correct_vanilla_cot_wrong"], cm.MISSING)
        self.assertEqual(report["table_b"]["overlap"]["dreci/vanilla_llm"], cm.MISSING)
        self.assertEqual(report["table_b"]["patterns"][cm.PATTERN_NAMES[0]]["1"]["all"], 2)

    def test_examples_annotations_and_repeatable_cli(self):
        self.write_annotations("diffusECI", "g1-0001", "COREF;DIST;DIST")
        self.write_annotations("ilif", "g1-0000", "")
        self.write_annotations("other", "g1-0000", "IMPLICIT")
        self.assertEqual(self.report()["annotation_counts"], cm.ANNOTATIONS_PENDING)
        self.write_annotations("other", "g1-1110", "IMPLICIT")
        self.write_annotations("ilif", "g1-0000", "DIST")
        self.assertEqual(cm.main(self.argv), 0)
        first = self.out_md.read_bytes(), self.out_json.read_bytes()
        report = json.loads(first[1])
        examples = report["examples"]["all_wrong_fn"]
        rng = random.Random(42)
        self.assertEqual([row["doc_id"] for row in examples], rng.sample(["g1-0000", "g1-0001"], 2))
        annotated_example = next(row for row in examples if row["doc_id"] == "g1-0001")
        self.assertEqual(annotated_example["error_types"], ["COREF", "DIST"])
        self.assertEqual(annotated_example["sentences"], ["A **storm front** | floods", "**floods** spread"])
        self.assertIn(r"A **storm front** \| floods<br>**floods** spread", first[0].decode("utf-8"))
        candidates = ["g%d-%s" % (gold, mask) for gold in (0, 1)
                      for mask in ("0100", "0110", "1000", "1010", "1100", "1110")
                      if (gold, mask) != (1, "1110")]
        rng = random.Random(42)
        expected = rng.sample(["g1-1110"], 1) + rng.sample(candidates, 2)
        self.assertEqual([row["doc_id"] for row in report["examples"]["trained_only"]],
                         expected)
        annotated = report["annotation_counts"][cm.PATTERN_NAMES[-1]]
        self.assertEqual(annotated, {"diffusECI": {"COREF": 1, "DIST": 1}, "ilif": {"DIST": 1}})
        self.assertEqual(cm.main(self.argv), 0)
        self.assertEqual(first, (self.out_md.read_bytes(), self.out_json.read_bytes()))


if __name__ == "__main__":
    unittest.main()
