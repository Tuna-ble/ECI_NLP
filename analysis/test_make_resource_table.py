import json
from pathlib import Path
import tempfile
import unittest

from analysis.make_resource_table import load_card, render, validate


class ResourceTests(unittest.TestCase):
    def test_two_synthetic_cards_yaml_and_json(self):
        yaml = '''model: ilif
setting: manifest
data: esc_v1.5
upstream_commit: abc
repo_commit: def
fold: 1
seed: 209
hardware: {gpu: "T4 #1", ram_gb: 12, platform: Colab}
time: {train_min: 120, infer_min: 6}
params: {total: 100, trainable: 90}
peak_vram_gb: 3.5
checkpoint: checkpoint.pt
log: run.log
llm: null
notes: >-
  first line
  second line
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'one.yaml'
            path.write_text(yaml)
            one = load_card(path)
            self.assertEqual(validate(one), [])
            self.assertEqual(one['hardware']['gpu'], 'T4 #1')
            self.assertEqual(one['notes'], 'first line second line')
            two = dict(one, model='dreci', llm=dict(api_model='test', calls=5, tokens_in=100, tokens_out=50, cost_usd=0.1))
            p2 = Path(directory) / 'two.yaml'
            p2.write_text(json.dumps(two))
            two = load_card(p2)
            self.assertEqual(validate(two), [])
            table = render([(path, one, []), (p2, two, [])])
            self.assertIn('2.0 | 0.1', table)
            self.assertIn('dreci', table)
            del two['time']['train_min']
            self.assertIn('missing time.train_min', validate(two))

    def test_duplicate_keys_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'bad.yaml'
            p.write_text('model: ilif\nmodel: dreci\n')
            with self.assertRaises(ValueError):
                load_card(p)
        self.assertIn('missing model', validate({}))


if __name__ == '__main__':
    unittest.main()
