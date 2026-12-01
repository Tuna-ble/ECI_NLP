"""Kaggle integration boundaries: no real credentials, GPU, or network."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from models.ilif.scripts import kaggle_manifest as kaggle
from models.ilif.scripts import run_kaggle_manifest as adapter
from models.ilif.scripts.authorize_kaggle_drive import save_credentials
from models.ilif.scripts.colab_manifest import run_all


class KaggleTests(unittest.TestCase):
    def test_credentials_only_keep_refresh_fields_and_errors_hide_input(self):
        info = dict(type='authorized_user', client_id='fake-id', client_secret='fake-secret',
                    refresh_token='fake-refresh', token='cached-token', scopes=[kaggle.DRIVE_SCOPE])
        self.assertEqual(set(kaggle.parse_credentials(json.dumps(info))),
                         {'client_id', 'client_secret', 'refresh_token'})
        for payload in ('fake-secret malformed', json.dumps(dict(type='service_account')),
                        json.dumps(dict(info, token_uri='https://untrusted.invalid')),
                        json.dumps(dict(info, scopes=['other']))):
            with self.assertRaises(ValueError) as error:
                kaggle.parse_credentials(payload)
            self.assertNotIn('fake-secret', str(error.exception))
            self.assertNotIn('fake-refresh', str(error.exception))

    def test_local_credentials_private_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'private' / 'credentials.json'
            save_credentials(path, dict(client_id='fake-id', client_secret='fake-secret'),
                             dict(refresh_token='fake-refresh', access_token='do-not-save'))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertNotIn('access_token', json.loads(path.read_text()))
            with self.assertRaises(FileExistsError):
                save_credentials(path, dict(client_id='id', client_secret='s'), dict(refresh_token='r'))

    def test_injected_service_does_not_call_colab_auth_and_reaches_each_fold(self):
        service = object()
        with patch('models.ilif.scripts.colab_manifest.connect_drive') as auth, \
             patch('models.ilif.scripts.colab_manifest.run', return_value=dict(durable_epoch=30)) as worker:
            run_all(repo='repo', python='py', features_dir='features', account='TV2', service=service,
                    local_root='/kaggle/working/runs', worker_module='kaggle.worker', folds=[2, 3])
        auth.assert_not_called()
        self.assertEqual([c.kwargs['fold'] for c in worker.call_args_list], [2, 3])
        for call in worker.call_args_list:
            self.assertIs(call.kwargs['service'], service)
            self.assertEqual(call.kwargs['worker_module'], 'kaggle.worker')
            self.assertEqual(call.kwargs['local_root'], '/kaggle/working/runs')

    def test_kaggle_queue_stamps_identity_and_uses_distinct_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            provenance = Path(tmp) / 'provenance.json'
            provenance.write_text(json.dumps(dict(manifest_sha256={'data': 'unchanged'})))
            with patch.object(kaggle, 'connect_drive', return_value=object()), \
                 patch.object(kaggle, 'verified_queue', return_value=[]) as queue:
                kaggle.run_all('repo', 'python', tmp, 'TV2', folds=[2],
                               run_name='kaggle_manifest_v10_seed209', continue_colab=False)
                self.assertTrue(queue.call_args.kwargs['run_name'].startswith('kaggle_'))
                self.assertEqual(queue.call_args.kwargs['worker_module'], 'models.ilif.scripts.run_kaggle_manifest')
                self.assertEqual(str(queue.call_args.kwargs['local_root']), '/kaggle/working/ilif_manifest_runs')
                with self.assertRaises(ValueError):
                    kaggle.run_all('repo', 'python', tmp, 'TV2', run_name='manifest_v10_seed209', continue_colab=False)
            content = json.loads(provenance.read_text())
            self.assertEqual(content['manifest_sha256'], {'data': 'unchanged'})
            self.assertEqual(content['execution'], adapter.execution_marker())

    def test_run_card_metadata_bound_to_execution_identity(self):
        written = []
        write = adapter.record_platform(lambda path, value: written.append(value))
        card = dict(hardware=dict(platform='Colab'), identity=dict(provenance=dict(execution=adapter.execution_marker())))
        write(Path('ilif_fold2.yaml'), card)
        self.assertEqual(written[0]['hardware']['platform'], 'Kaggle')
        with self.assertRaises(ValueError):
            write(Path('ilif_fold2.yaml'), dict(hardware={}, identity={}))
        other = dict(metric=1)
        write(Path('metrics_best.json'), other)
        self.assertEqual(other, dict(metric=1))

    def test_worker_delegates_and_restores_writer_even_on_failure(self):
        from models.ilif.scripts import run_manifest as worker
        with tempfile.TemporaryDirectory() as tmp:
            provenance = Path(tmp) / 'provenance.json'
            provenance.write_text('{}')
            with patch('sys.argv', ['worker', '--features-dir', tmp]):
                with self.assertRaisesRegex(ValueError, 'supervisor'):
                    adapter.main()
                adapter.stamp_features(tmp)
                original = worker.atomic_json
                def train():
                    worker.atomic_json(Path(tmp) / 'ilif_fold2.yaml', dict(
                        hardware={}, identity=dict(provenance=dict(execution=adapter.execution_marker()))))
                    raise RuntimeError('injected training interruption')
                with patch.object(worker, 'main', side_effect=train):
                    with self.assertRaisesRegex(RuntimeError, 'injected'):
                        adapter.main()
                self.assertIs(worker.atomic_json, original)
                self.assertEqual(json.loads((Path(tmp) / 'ilif_fold2.yaml').read_text())['hardware']['platform'], 'Kaggle')

    def test_notebook_clean_compiles_and_uses_secret_without_colab(self):
        root = Path(__file__).resolve().parents[3]
        notebook = json.loads((root / 'models/ilif/kaggle_manifest.ipynb').read_text())
        code = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
        self.assertNotIn('google.colab', code)
        self.assertNotIn('getpass', code)
        self.assertIn('UserSecretsClient', code)
        self.assertIn('kaggle_manifest.run_all', code)
        for c in notebook['cells']:
            if c['cell_type'] == 'code':
                self.assertEqual(c['outputs'], [])
                self.assertIsNone(c['execution_count'])
                compile(''.join(c['source']), 'kaggle_manifest.ipynb', 'exec')
        # Exercise the notebook's actual clone function, including redaction.
        tree = ast.parse(code)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'clone_private_repo')
        import subprocess
        import base64
        import sys
        import types
        secret_module = types.ModuleType('kaggle_secrets')
        secret_module.UserSecretsClient = lambda: type('Secrets', (), {'get_secret': lambda self, name: 'fake-sensitive-token'})()
        namespace = dict(os=os, subprocess=subprocess, base64=base64, REPOSITORY_URL='https://github.com/Tuna-ble/ECI_NLP.git')
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'clone', 'exec'), namespace)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {'kaggle_secrets': secret_module}), \
             patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 1, '', 'fake-sensitive-token')) as command:
            with self.assertRaises(RuntimeError) as error:
                namespace['clone_private_repo'](Path(tmp) / 'new', 'branch')
            self.assertNotIn('fake-sensitive-token', str(error.exception))
            self.assertNotIn('fake-sensitive-token', ' '.join(command.call_args.args[0]))
            self.assertNotIn('GIT_CONFIG_VALUE_0', os.environ)


if __name__ == '__main__':
    unittest.main()
