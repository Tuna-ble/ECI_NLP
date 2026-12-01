"""Colab -> Kaggle resume boundaries; fake states, no GPU/login required."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from models.ilif.scripts import kaggle_manifest as kaggle
from models.ilif.scripts import resume_colab_on_kaggle as continuation
from models.ilif.scripts import colab_manifest as supervisor
from models.ilif.tests.test_durable_checkpoints import MemoryStore


def checkpoint():
    return dict(identity=dict(gpu='Tesla T4', fold=1, seed=209, epochs=30,
                splits={'train': ['doc1']}, provenance={'features_content_sha256': 'features'},
                environment={'python': '3.7.16', 'torch': '1.13.1+cu117'},
                source_sha256={'worker.py': 'source'}, hyperparameters={'lr': 1e-5}),
                model={'weights': [1, 2]}, optimizer={'step': 400}, scheduler={'last_epoch': 400},
                rng={'python': 'python-rng', 'numpy': 'numpy-rng', 'torch': 'torch-rng', 'cuda': ['cuda-rng']})


class ContinuationTests(unittest.TestCase):
    def test_tuple_valued_upstream_args_match_json_card_without_changing_worker_identity(self):
        saved = checkpoint()
        saved['identity']['hyperparameters']['metadata'] = (['event'], [('event', 'intra', 'event')])
        card = json.loads(json.dumps(dict(identity=saved['identity'])))
        result = continuation.adapt_checkpoint(saved, card, 'Tesla P100', 1)
        self.assertIsInstance(result['identity']['hyperparameters']['metadata'], tuple)
        self.assertEqual(result['identity'], dict(saved['identity'], gpu='Tesla P100'))

    def test_only_gpu_identity_changes_and_all_resume_state_is_retained(self):
        saved = checkpoint()
        before = deepcopy(saved)
        card = dict(identity=deepcopy(saved['identity']))
        migrated = continuation.adapt_checkpoint(saved, card, 'Tesla P100-PCIE-16GB', 1)
        expected = dict(saved['identity'], gpu='Tesla P100-PCIE-16GB')
        self.assertEqual(migrated['identity'], expected)
        self.assertEqual(saved, before)
        for key in ('model', 'optimizer', 'scheduler', 'rng'):
            self.assertIs(migrated[key], saved[key])
        # Full comparison in the unchanged worker still rejects every non-GPU
        # mismatch. The adapter must not overwrite these fields with current data.
        for key in ('fold', 'seed', 'epochs', 'splits', 'provenance', 'environment', 'source_sha256', 'hyperparameters'):
            changed = dict(expected, **{key: 'different-current-value'})
            self.assertNotEqual(migrated['identity'], changed, key)

    def test_bad_card_separate_kaggle_and_incomplete_states_rejected(self):
        saved = checkpoint()
        card = dict(identity=deepcopy(saved['identity']))
        with self.assertRaisesRegex(ValueError, 'run card'):
            continuation.adapt_checkpoint(saved, dict(identity={}), 'new-gpu', 1)
        with self.assertRaisesRegex(ValueError, 'one visible GPU'):
            continuation.adapt_checkpoint(saved, card, 'new-gpu', 2)
        broken = deepcopy(saved)
        broken['rng']['cuda'] = []
        with self.assertRaisesRegex(ValueError, 'one saved CUDA'):
            continuation.adapt_checkpoint(broken, card, 'new-gpu', 1)
        broken = deepcopy(saved)
        del broken['optimizer']
        with self.assertRaisesRegex(ValueError, 'optimizer'):
            continuation.adapt_checkpoint(broken, card, 'new-gpu', 1)
        broken = deepcopy(saved)
        broken['identity']['provenance']['execution'] = {'platform': 'Kaggle'}
        with self.assertRaisesRegex(ValueError, 'separate Kaggle'):
            continuation.adapt_checkpoint(broken, dict(identity=broken['identity']), 'new-gpu', 1)

    def test_load_hook_does_not_touch_files_or_best_weights_and_records_origin(self):
        from models.ilif.scripts.run_reproduce import atomic_json
        saved = checkpoint()
        card = dict(identity=saved['identity'], hardware=dict(platform='Colab'), completed_epoch=7)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / 'ilif_fold1.yaml').write_text(json.dumps(card))
            (output / 'last.pt').write_bytes(b'immutable original checkpoint')
            best = {'model': 'best-weights', 'identity': {'gpu': 'Tesla T4'}}
            load = MagicMock(side_effect=lambda path, **kw: saved if Path(path).name == 'last.pt' else best)
            torch = SimpleNamespace(load=load, cuda=SimpleNamespace(get_device_name=lambda k: 'Tesla P100', device_count=lambda: 1))
            worker = SimpleNamespace(atomic_json=atomic_json)
            with self.assertRaisesRegex(RuntimeError, 'interrupt'):
                with continuation.continuation_context(worker, torch, output, 1, True):
                    adapted = torch.load(output / 'last.pt', map_location='cpu')
                    self.assertEqual(adapted['identity']['gpu'], 'Tesla P100')
                    self.assertIs(torch.load(output / 'best_epoch5.pt', map_location='cpu'), best)
                    current = dict(card, identity=adapted['identity'], hardware={'platform': 'Colab'}, sessions=[{'resume': True}], completed_epoch=8)
                    worker.atomic_json(output / 'ilif_fold1.yaml', current)
                    raise RuntimeError('interrupt')
            self.assertIs(torch.load, load)
            self.assertIs(worker.atomic_json, atomic_json)
            self.assertEqual((output / 'last.pt').read_bytes(), b'immutable original checkpoint')
            result = json.loads((output / 'ilif_fold1.yaml').read_text())
            self.assertEqual(result['hardware']['platform'], 'Kaggle')
            self.assertEqual(result['sessions'][-1]['resumed_from'], dict(platform='Colab', gpu='Tesla T4', completed_epoch=7))
            self.assertEqual(result['sessions'][-1]['gpu'], 'Tesla P100')
            self.assertIn('continuation_adapter_sha256', result['sessions'][-1])

    def test_default_queue_uses_original_run_and_removes_only_local_execution_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'provenance.json'
            path.write_text(json.dumps(dict(features_content_sha256='unchanged', execution={'platform': 'Kaggle'})))
            with patch.object(kaggle, 'connect_drive', return_value=object()), \
                 patch.object(kaggle, 'require_existing_checkpoint') as lookup, \
                 patch.object(kaggle, 'verified_queue') as queue:
                kaggle.run_all('repo', 'python', tmp, 'TV2')
            lookup.assert_called_once_with(unittest.mock.ANY, 1, 'manifest_v10_seed209')
            self.assertEqual(queue.call_args.kwargs['run_name'], 'manifest_v10_seed209')
            self.assertEqual(queue.call_args.kwargs['worker_module'], 'models.ilif.scripts.resume_colab_on_kaggle')
            self.assertTrue(queue.call_args.kwargs['require_first_checkpoint'])
            self.assertIs(queue.call_args.kwargs['store_factory'], kaggle.DriveStore)
            self.assertEqual(json.loads(path.read_text()), dict(features_content_sha256='unchanged'))

    def test_missing_or_ambiguous_remote_folder_never_creates_folder_or_starts_queue(self):
        for matches in ([], [{'id': 'one'}, {'id': 'two'}]):
            service = MagicMock()
            service.files.return_value.list.return_value.execute.return_value = {'files': matches}
            with self.assertRaisesRegex(ValueError, 'existing Colab folder'):
                kaggle.require_existing_checkpoint(service, 1, 'manifest_v10_seed209')
            service.files.return_value.create.assert_not_called()
        service = MagicMock()
        service.files.return_value.list.return_value.execute.return_value = {'files': [{'id': 'folder'}]}
        with patch.object(kaggle, 'DriveStore', return_value=SimpleNamespace(receipts=lambda: [])):
            with self.assertRaisesRegex(ValueError, 'No confirmed Colab checkpoint'):
                kaggle.require_existing_checkpoint(service, 1, 'manifest_v10_seed209')

    def test_no_restore_never_launches_training(self):
        service = MagicMock()
        service.files.return_value.get.return_value.execute.return_value = dict(mimeType='application/vnd.google-apps.folder')
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(supervisor, 'DriveStore', return_value=MemoryStore()), \
             patch.object(supervisor, 'child_folder', return_value='folder'), \
             patch.object(supervisor, 'restore_latest', return_value=None), \
             patch.object(supervisor, 'run_logged') as train:
            with self.assertRaisesRegex(RuntimeError, 'refusing to restart'):
                supervisor.run(repo='repo', python='py', features_dir='features', fold=1,
                               account='TV2', service=service, local_root=Path(tmp), require_checkpoint=True)
            train.assert_not_called()

    def test_require_checkpoint_only_first_fold(self):
        factory = object()
        with patch.object(supervisor, 'run', return_value={'durable_epoch': 30}) as run:
            supervisor.run_all(repo='repo', python='py', features_dir='features', account='TV2',
                               service=object(), require_first_checkpoint=True, folds=[2, 3], store_factory=factory)
            self.assertTrue(run.call_args_list[0].kwargs['require_checkpoint'])
            self.assertNotIn('require_checkpoint', run.call_args_list[1].kwargs)
            self.assertTrue(all(c.kwargs['store_factory'] is factory for c in run.call_args_list))


if __name__ == '__main__':
    unittest.main()
