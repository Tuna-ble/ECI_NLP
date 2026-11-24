"""Queue orchestration: no Google login, GPU, or real training in these tests."""
import unittest
from unittest.mock import patch, MagicMock
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile

from models.ilif.scripts.colab_manifest import run_all, run as run_fold, reuse_verified_restore
from models.ilif.tests.test_durable_checkpoints import MemoryStore, stage
from models.ilif.scripts.durable_checkpoints import publish, restore_latest


class QueueTests(unittest.TestCase):
    def arguments(self):
        return dict(repo='repo', python='python', features_dir='features', account='TV2')

    @patch('models.ilif.scripts.colab_manifest.connect_drive', return_value=object())
    @patch('models.ilif.scripts.colab_manifest.run')
    def test_preflight_then_five_folds_without_manual_toggle(self, run, connect):
        run.side_effect = [dict(durable_epoch=30) for _ in range(5)]
        results = run_all(**self.arguments())
        self.assertEqual([r['fold'] for r in results], [1, 2, 3, 4, 5])
        self.assertEqual([c.kwargs['fold'] for c in run.call_args_list], [1, 2, 3, 4, 5])
        self.assertEqual([c.kwargs['stop_after_epoch'] for c in run.call_args_list], [1, None, None, None, None])
        self.assertTrue(run.call_args_list[0].kwargs['continue_after_preflight'])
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
        run.side_effect = RuntimeError('Drive confirmation failed')
        with self.assertRaisesRegex(RuntimeError, 'Drive confirmation failed'):
            run_all(**self.arguments())
        self.assertEqual([c.kwargs['fold'] for c in run.call_args_list], [1])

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

    def test_preflight_continues_in_same_directory_with_only_one_restore(self):
        store = MemoryStore()
        service = MagicMock()
        service.files.return_value.get.return_value.execute.return_value = dict(mimeType='application/vnd.google-apps.folder')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            commands = []
            def worker(command, *args, **kwargs):
                commands.append(command.copy())
                work = Path(command[command.index('--output-dir') + 1])
                epoch = 1 if '--stop-after-epoch' in command else 30
                (work / 'ilif_fold1.yaml').write_text(json.dumps(dict(durable_epoch=epoch)))
            prefix = 'models.ilif.scripts.colab_manifest.'
            with patch(prefix + 'LOCAL_ROOT', root), patch(prefix + 'DriveStore', return_value=store), \
                 patch(prefix + 'child_folder', return_value=store.folder_id), \
                 patch(prefix + 'restore_latest', return_value=None) as restore, \
                 patch(prefix + 'checkpoint_server', side_effect=lambda *a: nullcontext('http://127.0.0.1:1/publish')), \
                 patch(prefix + 'run_logged', side_effect=worker):
                result = run_fold(**self.arguments(), fold=1, service=service, continue_after_preflight=True)
            self.assertEqual(result['durable_epoch'], 30)
            self.assertEqual(restore.call_count, 1)
            self.assertEqual(len(commands), 2)
            self.assertIn('--stop-after-epoch', commands[0])
            self.assertNotIn('--stop-after-epoch', commands[1])
            self.assertIn('--resume', commands[1])
            self.assertEqual(commands[0][commands[0].index('--output-dir') + 1], commands[1][commands[1].index('--output-dir') + 1])

    def test_explicit_local_restore_requires_matching_remote_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, restored = root / 'source', root / 'restored'
            source.mkdir(); restored.mkdir()
            stage(source, 1)
            path = source / 'ilif_repro_fold1.yaml'
            card = json.loads(path.read_text())
            card.update(setting='manifest', fold=1)
            path.unlink()
            (source / 'ilif_fold1.yaml').write_text(json.dumps(card))
            (source / 'dev_best.jsonl').write_text('{}\n')
            store = MemoryStore()
            publish(store, source, 1)
            restore_latest(store, restored)
            # After the initial restore, reusing it may download only the tiny
            # receipt, never the snapshot archive.
            original_download = store.download
            downloaded = []
            def download(ident, target):
                downloaded.append(store.files[ident]['kind'])
                return original_download(ident, target)
            with patch.object(store, 'download', side_effect=download):
                work, receipt = reuse_verified_restore(store, root, restored, 1)
            self.assertEqual(work, restored)
            self.assertEqual(receipt['epoch'], 1)
            self.assertEqual(downloaded, ['receipt'])
            card['completed_epoch'] = 2
            (restored / 'ilif_fold1.yaml').write_text(json.dumps(card))
            with self.assertRaisesRegex(ValueError, 'latest confirmed'):
                reuse_verified_restore(store, root, restored, 1)


if __name__ == '__main__':
    unittest.main()
