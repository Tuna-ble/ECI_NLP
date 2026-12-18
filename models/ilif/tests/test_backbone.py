"""Offline checks for the backbone ablation. No GPU or model downloads."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis import make_resource_table
from models.ilif.adapters.from_manifest import build_document
from models.ilif.adapters.to_predictions import convert
from models.ilif.scripts import run_backbone as runner


class RobertaTokenizerFast:
    cls_token_id, sep_token_id, pad_token_id = 0, 2, 1

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        # A word without a leading space has a different ID and piece count.
        return {' fire': [10, 11], ' spread': [12], ' fire spread': [10, 11, 12],
                'fire': [20], 'spread': [21], 'fire spread': [20, 12]}[text]


class BertTokenizer:
    cls_token_id, sep_token_id, pad_token_id = 101, 102, 0

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return {'fire': [10], 'spread': [11, 12], 'fire spread': [10, 11, 12]}[text]


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.doc = dict(doc_id='doc', topic='1', sentences=[['fire', 'spread']],
                        events=[dict(event_id='e1', sent_id=0, token_start=0, token_end=0),
                                dict(event_id='e2', sent_id=0, token_start=1, token_end=1)])
        self.pair = dict(doc_id='doc', e1='e1', e2='e2', label=1, pair_type='intra', sent_dist=0)

    def build(self, tokenizer, **kwargs):
        torch = SimpleNamespace(tensor=lambda data, dtype: data, long=int)
        with patch.dict(sys.modules, torch=torch):
            return build_document(self.doc, [self.pair], tokenizer, **kwargs)[0]

    def test_bpe_boundaries_and_window(self):
        feature = self.build(RobertaTokenizerFast())
        self.assertEqual(feature.enc_input_ids, [[0, 10, 11, 12, 2] + [1] * 100])
        self.assertEqual(feature.enc_mask_ids, [[1] * 5 + [0] * 100])
        self.assertEqual(feature.node_event, [[0, [1, 3]], [0, [3, 4]]])
        self.assertEqual(feature.enc_text, 'fire spread')
        self.assertEqual(feature.enc_tokens, [20, 12])
        with self.assertRaisesRegex(ValueError, 'Event exceeds .*e2 BPE'):
            self.build(RobertaTokenizerFast(), max_length=4, prefix_space=True)

    def test_sentence_mismatch(self):
        for tokenizer, name in [(RobertaTokenizerFast(), 'BPE'), (BertTokenizer(), 'WordPiece')]:
            encode = tokenizer.encode
            with patch.object(tokenizer, 'encode', side_effect=lambda text, **kw:
                              [] if text.endswith('fire spread') else encode(text, **kw)):
                with self.assertRaisesRegex(ValueError, 'sentence ' + name + ' disagree'):
                    self.build(tokenizer)

    def test_wordpiece_unchanged(self):
        feature = self.build(BertTokenizer(), prefix_space=False)
        self.assertEqual(vars(feature), vars(self.build(BertTokenizer())))
        self.assertEqual(vars(feature), dict(
            topic_id='1', doc_id='doc', sentences=[['fire', 'spread']], enc_text='fire spread',
            enc_tokens=[10, 11, 12], enc_input_ids=[[101, 10, 11, 12, 102] + [0] * 100],
            enc_mask_ids=[[1] * 5 + [0] * 100], node_event=[[0, [1, 2]], [0, [2, 4]]],
            event_pairs=[[0, 1]], target=[1], rel_type=[0], t1_pos=[0], t2_pos=[1]))

    def test_convert_requires_selected_model(self):
        row = dict(model='ilif_roberta', fold=1, doc_id='doc', node1=0, node2=1,
                   gold=1, pred=1, pair_type='intra', probabilities=[0.25, 0.75])
        mapping = {'doc': dict(doc_id='doc', events=['e1', 'e2'])}
        args = ([row], Path('manifest'), 1, mapping, ['doc'])
        with patch('models.ilif.adapters.to_predictions.read_jsonl', return_value=[self.pair]):
            rows, _ = convert(*args, model_id='ilif_roberta')
            self.assertEqual(rows[0]['model'], 'ilif_roberta')
            self.assertEqual(rows[0]['score'], 0.75)
            row['model'] = 'ilif'
            with self.assertRaisesRegex(ValueError, 'Mixed model'):
                convert(*args, model_id='ilif_roberta')
            self.assertEqual(convert(*args)[0][0]['model'], 'ilif')


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.argv = ['--manifest', str(runner.ROOT / 'data/manifest'), '--features-dir', 'features',
                     '--output-dir', 'unused-backbone-test', '--fold', '1', '--account', 'TV4']

    def test_arguments(self):
        for extra, message in [(['--epochs', '5'], 'requires 30 epochs'),
                               (['--model-id', 'unknown'], 'invalid choice')]:
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit):
                runner.parse_args(self.argv + extra)
            self.assertIn(message, errors.getvalue())
        cli = runner.parse_args(self.argv + ['--epochs', '5', '--preflight'])
        self.assertEqual((cli.backbone, cli.model_id, cli.seed, cli.platform),
                         ('roberta-base', 'ilif_roberta', 209, 'Kaggle'))

    def test_identity_card_and_reference_hyperparameters(self):
        cli = runner.parse_args(self.argv)
        with patch.object(sys, 'argv', runner.upstream_arguments(cli)):
            args = runpy.run_path(str(runner.UPSTREAM / 'parameter.py'))['parse_args']()
        provenance = dict(tokenizer=cli.backbone, features_sha256='pickle', features_content_sha256='content')
        identity = runner.build_identity(cli, args, {}, provenance, dict(gpu='T4'))
        self.assertNotIn('features_sha256', identity['provenance'])
        self.assertEqual(identity['provenance']['features_content_sha256'], 'content')
        self.assertIn('models/ilif/upstream/model/model.py', identity['source_sha256'])
        card = runner.build_card(cli, identity, dict(total=10, trainable=8), 16, 'a' * 40)
        card = json.loads(json.dumps(card))
        self.assertTrue(set(make_resource_table.REQUIRED).issubset(card))
        self.assertEqual(make_resource_table.validate(card), [])
        self.assertEqual(card['model'], 'ilif_roberta')
        self.assertEqual(card['backbone'], 'roberta-base')
        for fold in range(1, 6):
            reference = make_resource_table.load_card(runner.ROOT / 'runs/ilif_fold{}.yaml'.format(fold))
            expected = dict(reference['hyperparameters'], model_name='roberta-base')
            self.assertEqual(card['hyperparameters'], expected)

    def test_encoder_swap_is_scoped_and_checked(self):
        module = SimpleNamespace(BertModel=object())
        before = module.BertModel
        auto = object()
        args = SimpleNamespace(model_name='roberta-base', device='cpu')

        def construct(_):
            self.assertIs(module.BertModel, auto)
            return SimpleNamespace(pretrained_model=encoder, to=lambda device: encoder)

        original = SimpleNamespace(MODEL_CLASSES={'bert': (None, construct)})
        with patch.dict(sys.modules, {'model.model': module, 'transformers': SimpleNamespace(AutoModel=auto)}):
            for name, width in [('BertModel', 768), ('RobertaModel', 1024), ('RobertaModel', 768)]:
                encoder = type(name, (), {'config': SimpleNamespace(hidden_size=width)})()
                if name == 'RobertaModel' and width == 768:
                    self.assertIs(runner.build_model(original, args), encoder)
                else:
                    with self.assertRaises(ValueError):
                        runner.build_model(original, args)
                self.assertIs(module.BertModel, before)


if __name__ == '__main__':
    unittest.main()
