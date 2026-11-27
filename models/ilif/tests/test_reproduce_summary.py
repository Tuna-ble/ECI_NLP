"""Protect fold averaging and the population standard deviation convention."""
import unittest
from models.ilif.scripts.summarize_reproduce_folds import table


class FoldSummaryTest(unittest.TestCase):
    def test_mean_is_not_pooled_micro(self):
        runs = []
        for value in (0.1, 0.3, 0.5, 0.7, 0.9):
            metrics = {key: {'existence': {'f1': value}} for key in ('intra', 'inter', 'all')}
            runs.append(({}, {'metrics': metrics}, []))
        lines, means, _ = table(runs, (71.2, 59.1, 62.5), 'existence')
        self.assertEqual(means, [50.0, 50.0, 50.0])
        self.assertIn('50.00 ± 28.28', '\n'.join(lines))
        self.assertIn('-12.50', '\n'.join(lines))

    def test_identical_folds_have_zero_std(self):
        metrics = {key: {'upstream_direction_sensitive': {'f1': 0.478}} for key in ('intra', 'inter', 'all')}
        lines, means, _ = table([({}, {'metrics': metrics}, [])] * 5,
                                (60.0, 42.8, 47.8), 'upstream_direction_sensitive')
        self.assertIn('47.80 ± 0.00', '\n'.join(lines))


if __name__ == '__main__':
    unittest.main()
