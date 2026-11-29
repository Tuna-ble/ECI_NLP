"""Fold routing, interruption limits and no epoch-one pause in original CV."""
import ast
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from models.ilif.scripts.audit_reproduce_exist import kfold_indices, audit
from models.ilif.scripts.colab_durable import run
from models.ilif.scripts.stream_command import run_logged
from models.ilif.scripts import kaggle_reproduce as queue


class FoldQueueTests(unittest.TestCase):
    def test_uneven_folds_cover_pool_once_without_overlap(self):
        tests = []
        for fold, expected in enumerate((47, 47, 47, 46, 46), 1):
            train, test = kfold_indices(233, fold)
            self.assertEqual(len(test), expected)
            self.assertEqual(len(train), 233 - expected)
            self.assertFalse(set(train) & set(test))
            self.assertEqual(set(train) | set(test), set(range(233)))
            tests.extend(test)
        self.assertEqual(sorted(tests), list(range(233)))

    def test_supervisor_routes_fold_and_binary_arguments_without_pause(self):
        for variant in ('default', 'exist'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                service = MagicMock()
                service.files().get().execute.return_value = dict(mimeType='application/vnd.google-apps.folder')
                store = MagicMock()

                def worker(command, *args, **kwargs):
                    output = Path(command[4])
                    (output / 'ilif_repro_fold4.yaml').write_text(json.dumps(dict(durable_epoch=30)))
                    self.assertEqual(command[2:4], ['4', '209'])
                    self.assertNotIn('--stop-after-epoch', command)
                    self.assertEqual('--data-variant' in command, variant == 'exist')
                    if variant == 'exist':
                        self.assertEqual(command[command.index('--data-variant') + 1], 'exist')
                    self.assertEqual(kwargs['timeout_seconds'], 10800)

                with patch('models.ilif.scripts.colab_durable.child_folder', return_value='folder') as child, \
                     patch('models.ilif.scripts.colab_durable.upload_verified', return_value={'id': 'probe'}), \
                     patch('models.ilif.scripts.colab_durable.fingerprint', return_value={}), \
                     patch('models.ilif.scripts.colab_durable.restore_latest', return_value=None), \
                     patch('models.ilif.scripts.colab_durable.checkpoint_server', return_value=nullcontext('http://127.0.0.1/publish')), \
                     patch('models.ilif.scripts.colab_durable.run_logged', side_effect=worker):
                    result = run('.', 'python', 'data', service=service, fold=4, data_variant=variant,
                                 default_data_dir='default', local_root=tmp, run_name='repro_' + variant,
                                 store_factory=lambda *args: store, stop_after_epoch=None, timeout_seconds=10800)
                self.assertEqual(result['durable_epoch'], 30)
                self.assertIn('fold4', [c.args[2] for c in child.call_args_list])

    def test_queue_stops_before_next_fold_if_training_fails(self):
        with patch.object(queue, 'run_durable', side_effect=RuntimeError('interrupted')) as worker:
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                queue.run_all('.', 'python', 'default', 'exist', service=object())
        self.assertEqual(worker.call_count, 1)
        self.assertIsNone(worker.call_args.kwargs['stop_after_epoch'])
        self.assertEqual(worker.call_args.kwargs['fold'], 2)

    def test_completed_restore_skips_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            service, store = MagicMock(), MagicMock()
            service.files().get().execute.return_value = dict(mimeType='application/vnd.google-apps.folder')
            card = dict(data_variant='exist', fold=3, best_checkpoint='/old/best_epoch7.pt')

            def restore(store, work):
                (work / 'ilif_repro_fold3.yaml').write_text(json.dumps(card))
                return dict(epoch=30, receipt_id='confirmed-30', run_card=card)

            with patch('models.ilif.scripts.colab_durable.child_folder', return_value='folder'), \
                 patch('models.ilif.scripts.colab_durable.upload_verified', return_value={'id': 'probe'}), \
                 patch('models.ilif.scripts.colab_durable.fingerprint', return_value={}), \
                 patch('models.ilif.scripts.colab_durable.restore_latest', side_effect=restore), \
                 patch('models.ilif.scripts.colab_durable.run_logged') as worker:
                result = run('.', 'python', 'exist', service=service, fold=3, data_variant='exist',
                             default_data_dir='default', local_root=tmp, run_name='repro_exist',
                             store_factory=lambda *args: store, stop_after_epoch=None)
            worker.assert_not_called()
            self.assertEqual(result['durable_epoch'], 30)

    def test_queue_runs_all_folds_and_separates_variants(self):
        for variant in ('exist', 'default'):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                def export(work, destination, fold, variant):
                    destination.mkdir(parents=True)
                    name = 'ilif_repro_{}fold{}.yaml'.format('exist_' if variant == 'exist' else '', fold)
                    (destination / name).write_text('{}')
                    return dict(complete=True, fold=fold)

                with patch.object(queue, 'run_durable', return_value=dict(durable_epoch=30, folder_id='folder', local_run=tmp)) as worker, \
                     patch.object(queue, 'run_logged'), patch.object(queue, 'export_fold', side_effect=export):
                    results = queue.run_all('.', 'python', 'default', 'exist', variant=variant,
                                            service=object(), working_root=tmp)
                self.assertEqual([r['fold'] for r in results], [2, 3, 4, 5])
                self.assertEqual([c.kwargs['fold'] for c in worker.call_args_list], [2, 3, 4, 5])
                for call in worker.call_args_list:
                    self.assertIsNone(call.kwargs['stop_after_epoch'])
                    self.assertEqual(call.kwargs['data_variant'], variant)
                    label = 'exist' if variant == 'exist' else 'direction'
                    self.assertIn(label, call.kwargs['run_name'])

    def test_binary_export_rejects_metric_mismatch(self):
        metric = dict(existence={'f1': 1}, upstream_direction_sensitive={'f1': 0})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'existence_verified.json').write_text(json.dumps(dict(complete=True, fold=2, metrics={'all': metric})))
            with self.assertRaisesRegex(ValueError, 'report to TV4'):
                queue.export_fold(p, p / 'export', 2, 'exist')

    def test_timeout_stops_child_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(TimeoutError, 'report to TV4'):
                run_logged([sys.executable, '-c', 'import time; time.sleep(30)'],
                           Path(tmp) / 'test.log', 'timeout test', heartbeat_seconds=0.02, timeout_seconds=0.05)

    def test_both_notebooks_compile_and_run_all_requested_folds(self):
        root = Path(__file__).resolve().parents[1]
        for variant in ('exist', 'direction'):
            notebook = json.loads((root / ('kaggle_reproduce_' + variant + '_folds2_5.ipynb')).read_text())
            code = ''
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    source = ''.join(cell['source'])
                    ast.parse(source)
                    code += source
                    self.assertEqual(cell['outputs'], [])
            self.assertIn('FOLDS = [2, 3, 4, 5]', code)
            self.assertIn('tv2/w3-ilif-repro-folds', code)
            self.assertNotIn('CHECK_RESUME_FIRST', code)
