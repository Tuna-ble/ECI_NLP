"""CPU checks for resume state, original optimizer grouping and raw metrics."""
import ast
from pathlib import Path
import random
import tempfile
import unittest

from models.ilif.adapters.merge_labels import evaluate
from models.ilif.scripts.run_reproduce import atomic_save, optimizer_groups, raw_rows, rng_state, restore_rng

try:
    import numpy as np
    import torch
except ImportError:
    torch = None


class MetricsTests(unittest.TestCase):
    def test_opposite_direction_is_positive_in_existence(self):
        result = evaluate([dict(gold=1, pred=2, pair_type='intra'),
                           dict(gold=0, pred=1, pair_type='inter'),
                           dict(gold=2, pred=0, pair_type='inter')])
        self.assertEqual(result['all']['existence']['f1'], 0.5)
        self.assertEqual(result['all']['upstream_direction_sensitive']['f1'], 0.0)
        self.assertEqual(evaluate([])['all']['existence']['f1'], 0.0)

    def test_raw_capture_rejects_missing_documents(self):
        with self.assertRaises(ValueError):
            raw_rows([object()], [], 1, 1)


@unittest.skipIf(torch is None, 'torch required for CPU serialization test')
class ResumeTests(unittest.TestCase):
    def build(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(0.4), torch.nn.Linear(4, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / 10)
        return model, optimizer, scheduler

    def step(self, model, optimizer, scheduler):
        optimizer.zero_grad()
        loss = (model(torch.randn(2, 3)) ** 2).sum() * (random.random() + np.random.rand())
        loss.backward()
        optimizer.step()
        scheduler.step()

    def seed(self):
        random.seed(209)
        np.random.seed(209)
        torch.manual_seed(209)

    def test_resume_matches_uninterrupted_dropout_training(self):
        self.seed()
        model, optimizer, scheduler = self.build()
        for _ in range(4):
            self.step(model, optimizer, scheduler)
        expected = {k: v.clone() for k, v in model.state_dict().items()}
        expected_lr = scheduler.get_last_lr()
        self.seed()
        model, optimizer, scheduler = self.build()
        for _ in range(2):
            self.step(model, optimizer, scheduler)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'last.pt'
            atomic_save(torch, path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), rng=rng_state(torch, np)))
            model, optimizer, scheduler = self.build()
            # This checkpoint was created by this test and includes NumPy RNG state.
            saved = torch.load(str(path), map_location='cpu', weights_only=False)
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            restore_rng(torch, np, saved['rng'])
            for _ in range(2):
                self.step(model, optimizer, scheduler)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, expected[name]), name)
        self.assertEqual(scheduler.get_last_lr(), expected_lr)

    def test_optimizer_groups_match_upstream_expression(self):
        from argparse import Namespace
        model = Namespace(**{name: torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.LayerNorm(3))
                              for name in ('pretrained_model', 'mlp', 'CGE')})
        args = Namespace(weight_decay=0.01, t_lr=2e-5)
        source = Path(__file__).resolve().parents[1] / 'upstream/main.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'optimizer_grouped_parameters' for t in node.targets))
        expected = eval(compile(ast.Expression(assignment.value), str(source), 'eval'),
                        dict(model=model, args=args, no_decay=['bias', 'LayerNorm.bias', 'LayerNorm.weight']))
        actual = optimizer_groups(model, args)
        for a, b in zip(actual, expected):
            self.assertEqual([id(p) for p in a['params']], [id(p) for p in b['params']])
            self.assertEqual(a['weight_decay'], b['weight_decay'])
            self.assertEqual(a.get('lr'), b.get('lr'))

    def test_model_optimizer_rng_survive_verified_snapshot_restore(self):
        import json
        from models.ilif.tests.test_durable_checkpoints import MemoryStore
        from models.ilif.scripts.durable_checkpoints import publish, restore_latest
        self.seed()
        model, optimizer, scheduler = self.build()
        for _ in range(4):
            self.step(model, optimizer, scheduler)
        expected = {k: v.clone() for k, v in model.state_dict().items()}
        self.seed()
        model, optimizer, scheduler = self.build()
        for _ in range(2):
            self.step(model, optimizer, scheduler)
        with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as destination:
            directory = Path(source)
            atomic_save(torch, directory / 'last.pt', dict(model=model.state_dict(),
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng_state(torch, np)))
            atomic_save(torch, directory / 'best_epoch2.pt', dict(model=model.state_dict()))
            (directory / 'ilif_repro_fold1.yaml').write_text(json.dumps(dict(completed_epoch=2,
                        best_checkpoint=str(directory / 'best_epoch2.pt'))), encoding='utf-8')
            for name in ('test_best.jsonl', 'metrics_best.json', 'split_documents.json'):
                (directory / name).write_text('{}', encoding='utf-8')
            store = MemoryStore()
            publish(store, directory, 2)
            self.assertEqual(restore_latest(store, Path(destination))['epoch'], 2)
            model, optimizer, scheduler = self.build()
            saved = torch.load(str(Path(destination) / 'last.pt'), map_location='cpu', weights_only=False)
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            restore_rng(torch, np, saved['rng'])
            for _ in range(2):
                self.step(model, optimizer, scheduler)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, expected[name]), name)


if __name__ == '__main__':
    unittest.main()
