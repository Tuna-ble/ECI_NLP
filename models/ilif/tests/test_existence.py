"""Compare independent existence scoring with authoritative upstream transform."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from models.ilif.adapters.merge_labels import evaluate
from models.ilif.scripts.score_reproduce import score_run


class ExistenceTests(unittest.TestCase):
    def test_all_nine_class_combinations_against_upstream(self):
        source = Path(__file__).resolve().parents[1] / 'upstream/utils.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ('transfor3to2', 'compute_f1')]
        namespace = {}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
        rows = [dict(gold=g, pred=p, pair_type='intra') for g in range(3) for p in range(3)]
        for selected in [[row] for row in rows] + [rows]:
            gold, pred = namespace['transfor3to2']([r['gold'] for r in selected], [r['pred'] for r in selected])
            expected = namespace['compute_f1'](gold, pred, SimpleNamespace(info=lambda *a: None))
            result = evaluate(selected)['all']['upstream_direction_sensitive']
            for name, value in zip(('precision', 'recall', 'f1'), expected):
                self.assertAlmostEqual(result[name], value)
        all_metrics = evaluate(rows)['all']
        self.assertAlmostEqual(all_metrics['existence']['f1'], 2 / 3)
        self.assertAlmostEqual(all_metrics['upstream_direction_sensitive']['f1'], 0.4)

    def fixture(self, directory):
        rows = [dict(doc_id='1_1', node1=0, node2=1, gold=1, pred=2, pair_type='intra',
                     model='ilif', fold=1, epoch=2)]
        card = dict(model='ilif', data='esc_v0.9', setting='original', fold=1, status='completed',
                    epochs=30, completed_epoch=30, best_epoch=2)
        (directory / 'ilif_repro_fold1.yaml').write_text(json.dumps(card), encoding='utf-8')
        (directory / 'test_best.jsonl').write_text(json.dumps(rows[0]) + '\n', encoding='utf-8')
        (directory / 'split_documents.json').write_text(json.dumps(dict(train=['2_1'], dev=['37_1'], test=['1_1'])), encoding='utf-8')
        (directory / 'metrics_best.json').write_text(json.dumps(dict(epoch=2, test=evaluate(rows),
                                        upstream_test=dict(p=0.0, r=0.0, f1=0.0))), encoding='utf-8')
        return card

    def test_complete_run_and_best_epoch_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.fixture(directory)
            result = score_run(directory)
            self.assertTrue(result['complete'])
            self.assertEqual(result['metrics']['all']['existence']['f1'], 1.0)
            path = directory / 'test_best.jsonl'
            path.write_text(path.read_text(encoding='utf-8').replace('"epoch": 2', '"epoch": 3'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Mixed epoch'):
                score_run(directory)

    def test_partial_run_needs_explicit_option(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            card = self.fixture(directory)
            card.update(status='paused', completed_epoch=2)
            (directory / 'ilif_repro_fold1.yaml').write_text(json.dumps(card), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                score_run(directory)
            self.assertFalse(score_run(directory, allow_partial=True)['complete'])


if __name__ == '__main__':
    unittest.main()
