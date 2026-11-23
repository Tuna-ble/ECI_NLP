"""Queue orchestration: no Google login, GPU, or real training in these tests."""
import unittest
from unittest.mock import patch

from models.ilif.scripts.colab_manifest import run_all


class QueueTests(unittest.TestCase):
    def arguments(self):
        return dict(repo='repo', python='python', features_dir='features', account='TV2')

    @patch('models.ilif.scripts.colab_manifest.connect_drive', return_value=object())
    @patch('models.ilif.scripts.colab_manifest.run')
    def test_preflight_then_five_folds_without_manual_toggle(self, run, connect):
        run.side_effect = [dict(durable_epoch=k) for k in [1, 30, 30, 30, 30, 30]]
        results = run_all(**self.arguments())
        self.assertEqual([r['fold'] for r in results], [1, 2, 3, 4, 5])
        self.assertEqual([c.kwargs['fold'] for c in run.call_args_list], [1, 1, 2, 3, 4, 5])
        self.assertEqual([c.kwargs['stop_after_epoch'] for c in run.call_args_list], [1, None, None, None, None, None])
        self.assertEqual(connect.call_count, 1)
        self.assertTrue(all(c.kwargs['service'] is connect.return_value for c in run.call_args_list))

    @patch('models.ilif.scripts.colab_manifest.connect_drive')
    @patch('models.ilif.scripts.colab_manifest.run')
    def test_restart_does_not_repeat_preflight_for_completed_first_fold(self, run, connect):
        run.side_effect = [dict(durable_epoch=30) for _ in range(5)]
        results = run_all(**self.arguments())
        self.assertEqual(len(results), 5)
        self.assertEqual([c.kwargs['fold'] for c in run.call_args_list], [1, 2, 3, 4, 5])

    @patch('models.ilif.scripts.colab_manifest.connect_drive')
    @patch('models.ilif.scripts.colab_manifest.run')
    def test_failure_stops_before_next_fold(self, run, connect):
        run.side_effect = [dict(durable_epoch=1), RuntimeError('Drive confirmation failed')]
        with self.assertRaisesRegex(RuntimeError, 'Drive confirmation failed'):
            run_all(**self.arguments())
        self.assertEqual([c.kwargs['fold'] for c in run.call_args_list], [1, 1])

    @patch('models.ilif.scripts.colab_manifest.connect_drive')
    @patch('models.ilif.scripts.colab_manifest.run', return_value=dict(durable_epoch=12))
    def test_incomplete_fold_stops_queue(self, run, connect):
        with self.assertRaisesRegex(RuntimeError, 'incomplete'):
            run_all(check_resume_first=False, **self.arguments())
        self.assertEqual(run.call_count, 1)

    @patch('models.ilif.scripts.colab_manifest.connect_drive')
    def test_invalid_folds_fail_before_login(self, connect):
        for folds in ([], [1, 1], [0], [6], [True]):
            with self.assertRaises(ValueError):
                run_all(folds=folds, **self.arguments())
        connect.assert_not_called()


if __name__ == '__main__':
    unittest.main()
