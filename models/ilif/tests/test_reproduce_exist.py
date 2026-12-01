"""Regression coverage for original/default and binary author configuration."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from models.ilif.scripts.prepare_data import HASHES, EXIST_HASHES, variant_hashes
from models.ilif.scripts.run_reproduce import upstream_arguments
from models.ilif.scripts.audit_reproduce_exist import audit


class ExistTests(unittest.TestCase):
    def test_default_arguments_unchanged(self):
        self.assertEqual(upstream_arguments(30, 209, '.'),
                         ['main.py', '--epoch', '30', '--seed', '209', '--cache_path',
                          str(Path('.').resolve()), '--beta_intra', '0.3', '--beta_inter', '0.7'])
        self.assertEqual(upstream_arguments(30, 209, '.', 'exist'),
                         upstream_arguments(30, 209, '.') + ['--no_of_classes', '2'])

    def test_hash_tables_match_pinned_inspection(self):
        rows = json.loads((Path(__file__).resolve().parents[1] / 'PICKLE_INSPECTION.json').read_text())
        for row in rows:
            variant = 'exist' if '/exist/' in row['file'] else 'default'
            self.assertEqual(variant_hashes(variant)[Path(row['file']).name], row['sha256'])
        self.assertEqual(variant_hashes('default'), HASHES)
        self.assertNotEqual(HASHES, EXIST_HASHES)

    def test_native_kfold_mismatch_stops(self):
        from types import SimpleNamespace
        pool = [SimpleNamespace(doc_id=str(i)) for i in range(233)]
        dev = [SimpleNamespace(doc_id='d' + str(i)) for i in range(25)]
        with tempfile.TemporaryDirectory() as folder:
            ref = Path(folder) / 'split.json'
            ref.write_text(json.dumps(dict(train=[], test=[], dev=[])))
            with patch('models.ilif.scripts.audit_reproduce_exist.load', return_value=dict(train=pool, dev=dev)):
                with self.assertRaisesRegex(ValueError, 'stop and report to TV4'):
                    audit('.', '.', ref)

    def test_notebook_code_compiles_and_has_no_outputs(self):
        path = Path(__file__).resolve().parents[1] / 'kaggle_reproduce_exist.ipynb'
        for cell in json.loads(path.read_text())['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])
