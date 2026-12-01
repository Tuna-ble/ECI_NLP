"""CPU tests of manifest WordPiece bounds and the real upstream collate."""
from pathlib import Path
import unittest
import json
import tempfile

ROOT = Path(__file__).resolve().parents[3]


class SpanTests(unittest.TestCase):
    def test_regenerated_features_have_stable_semantic_identity(self):
        from models.ilif.adapters.from_manifest import build
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            manifest = directory / 'manifest'
            manifest.mkdir()
            doc = dict(doc_id='toy', topic='1', sentences=[['fire', 'killed']],
                       events=[dict(event_id='e1', sent_id=0, token_start=0, token_end=0),
                               dict(event_id='e2', sent_id=0, token_start=1, token_end=1)])
            pair = dict(doc_id='toy', e1='e1', e2='e2', label=1, pair_type='intra')
            (manifest / 'documents.jsonl').write_text(json.dumps(doc) + '\n')
            (manifest / 'pairs.jsonl').write_text(json.dumps(pair) + '\n')
            (manifest / 'splits.json').write_text(json.dumps(dict(dev_topics=['37'], folds=[dict(fold=1, train_docs=[], test_docs=['toy'])])))
            one = build(manifest, directory / 'one', self.tokenizer)
            two = build(manifest, directory / 'two', self.tokenizer)
            self.assertEqual(one['features_content_sha256'], two['features_content_sha256'])
            self.assertEqual(one['event_map_sha256'], two['event_map_sha256'])

    def test_manifest_checkpoint_roundtrip_without_fake_test_predictions(self):
        from models.ilif.tests.test_durable_checkpoints import MemoryStore, stage
        from models.ilif.scripts.durable_checkpoints import publish, restore_latest
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as destination:
            source, destination = Path(source), Path(destination)
            stage(source, 1)
            old = source / 'ilif_repro_fold1.yaml'
            card = json.loads(old.read_text())
            card.update(setting='manifest', fold=1)
            old.unlink()
            (source / 'ilif_fold1.yaml').write_text(json.dumps(card))
            (source / 'test_best.jsonl').unlink()
            (source / 'dev_best.jsonl').write_text('{}\n')
            store = MemoryStore()
            publish(store, source, 1)
            self.assertEqual(restore_latest(store, destination)['epoch'], 1)
            self.assertTrue((destination / 'dev_best.jsonl').exists())
            self.assertFalse((destination / 'test_best.jsonl').exists())


    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import BertTokenizer
        except ImportError:
            raise unittest.SkipTest('Run in CPU validation or pinned iLIF environment')
        cls.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', local_files_only=True)

    def test_real_upstream_collate_and_span(self):
        from models.ilif.adapters.from_manifest import build_document
        import importlib.util
        path = ROOT / 'models/ilif/upstream/data/process_esc_csr.py'
        spec = importlib.util.spec_from_file_location('original_collate', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        doc = dict(doc_id='toy', topic='1', sentences=[['The', 'fire', 'killed', 'people', '.']],
                   events=[dict(event_id='e1', sent_id=0, token_start=1, token_end=1),
                           dict(event_id='e2', sent_id=0, token_start=2, token_end=2)])
        pairs = [dict(e1='e1', e2='e2', label=1, pair_type='intra')]
        feature, mapping = build_document(doc, pairs, self.tokenizer)
        batch = module.ESC_dataset([feature]).collate_fn([feature])
        self.assertEqual(tuple(batch[0].shape), (1, 105))
        self.assertEqual(feature.node_event, [[0, [2, 3]], [0, [3, 4]]])
        self.assertEqual(feature.target, [1])
        self.assertEqual(len(vars(feature)), 13)
        self.assertEqual(mapping['events'], ['e1', 'e2'])

    def test_trigger_in_truncated_tail_raises(self):
        from models.ilif.adapters.from_manifest import build_document
        doc = dict(doc_id='long', topic='1', sentences=[['word'] * 110],
                   events=[dict(event_id='e1', sent_id=0, token_start=104, token_end=104)])
        with self.assertRaisesRegex(ValueError, 'exceeds 105'):
            build_document(doc, [], self.tokenizer)


if __name__ == "__main__":
    unittest.main()
