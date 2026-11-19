"""The CPU-only allocation adapter must preserve upstream CGE arithmetic."""
import ast
from pathlib import Path
from typing import List, Optional
import unittest
from unittest.mock import patch

from models.ilif.scripts.predict_reproduce_dev import cpu_group

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'torch required for CPU group comparison')
class DevCpuTests(unittest.TestCase):
    def test_group_matches_upstream_with_only_device_transfer_neutralized(self):
        source = Path(__file__).resolve().parents[1] / 'upstream/model/CGE.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        group = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'group')
        namespace = dict(torch=torch, Tensor=torch.Tensor, Optional=Optional, List=List)
        exec(compile(ast.Module(body=[group], type_ignores=[]), str(source), 'exec'), namespace)
        upstream = namespace['group']
        first = torch.tensor([[1., -2.], [3., 4.], [5., 6.]])
        second = torch.tensor([[0., 0.], [7., -8.], [0., 9.]])
        for xs in ([], [first, second], [first, torch.zeros_like(second)],
                   [first[:0], second[:0]]):
            with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
                expected = upstream(xs, 0.3, 0.7)
            actual = cpu_group(xs, 0.3, 0.7)
            if expected is None:
                self.assertIsNone(actual)
            else:
                self.assertTrue(torch.equal(expected, actual))


if __name__ == '__main__':
    unittest.main()
