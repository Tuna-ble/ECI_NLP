"""Contract and preprocessing regressions; CPU only, no model download."""
import json
from pathlib import Path
import tempfile
import unittest

from models.ilif.adapters.to_predictions import convert
from models.ilif.scripts.score_contract_reproduce import score

ROOT = Path(__file__).resolve().parents[3]


class ContractTests(unittest.TestCase):
    def test_independent_reproduce_scores(self):
        evidence = ROOT / 'runs/evidence/ilif_repro_fold1'
        result = score(evidence / 'predictions/ilif/fold1.jsonl', ROOT / 'data/checks/manifest_v0.9',
                       ROOT / 'data/checks/ilif_pairs_fold1.jsonl', evidence / 'split_documents.json')
        self.assertEqual(result['gold_disagreements'], 110)
        self.assertEqual(result['original_pickle_gold']['micro']['all']['f1'], 46.79)
        self.assertEqual(result['frozen_manifest_gold']['micro']['all']['f1'], 48.2)

    def test_deleted_whole_document_is_rejected(self):
        evidence = ROOT / 'runs/evidence/ilif_repro_fold1'
        rows = [json.loads(x) for x in (evidence / 'predictions/ilif/fold1.jsonl').read_text().splitlines()]
        rows = [r for r in rows if r['doc_id'] != rows[0]['doc_id']]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'partial.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in rows))
            with self.assertRaisesRegex(ValueError, 'Reproduction validation failed'):
                score(path, ROOT / 'data/checks/manifest_v0.9', ROOT / 'data/checks/ilif_pairs_fold1.jsonl',
                      evidence / 'split_documents.json')

    def test_duplicate_raw_pair_rejected(self):
        pair = json.loads((ROOT / 'data/manifest/pairs.jsonl').read_text().splitlines()[0])
        mapping = {pair['doc_id']: dict(doc_id=pair['doc_id'], events=[pair['e1'], pair['e2']])}
        row = dict(doc_id=pair['doc_id'], node1=0, node2=1, gold=pair['label'], pred=0,
                   pair_type=pair['pair_type'], model='ilif', fold=1)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            convert([row, dict(row, pred=1)], ROOT / 'data/manifest', 1, mapping, [pair['doc_id']])




if __name__ == '__main__':
    unittest.main()
