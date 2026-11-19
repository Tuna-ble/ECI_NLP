"""Check notebook Git bootstrap without making network requests or using real tokens."""
import ast
import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class ColabGitTests(unittest.TestCase):
    def bootstrap(self):
        path = Path(__file__).resolve().parents[1] / 'colab_reproduce.ipynb'
        cells = json.loads(path.read_text(encoding='utf-8'))['cells']
        code = next(''.join(c['source']) for c in cells if c['cell_type'] == 'code'
                    and 'def clone_private_repo' in ''.join(c['source']))
        tree = ast.parse(code)
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'clone_private_repo')
        namespace = dict(os=os, subprocess=subprocess, base64=base64,
                         REPOSITORY_URL='https://github.com/Tuna-ble/ECI_NLP.git',
                         getpass=lambda prompt: 'fake-token-for-tests')
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
        return namespace['clone_private_repo']

    def test_token_only_passed_in_subprocess_environment(self):
        clone = self.bootstrap()
        captured = []
        token = 'fake-token-for-tests'
        encoded = base64.b64encode(('x-access-token:' + token).encode()).decode()
        before = dict(os.environ)

        def run(arguments, **kwargs):
            captured.append((arguments, kwargs))
            return SimpleNamespace(returncode=0, stdout='a' * 40 if 'rev-parse' in arguments else '', stderr='')

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch.object(subprocess, 'run', side_effect=run), redirect_stdout(output):
            clone(Path(directory) / 'clone', 'tv2/w2-ilif-repro')
        self.assertEqual(dict(os.environ), before)
        self.assertNotIn(token, output.getvalue())
        self.assertNotIn(encoded, output.getvalue())
        self.assertTrue(any('clone' in args for args, _ in captured))
        for arguments, kwargs in captured:
            self.assertNotIn(token, ' '.join(arguments))
            self.assertNotIn(encoded, ' '.join(arguments))
            self.assertEqual(kwargs['env']['GIT_CONFIG_VALUE_0'], 'Authorization: Basic ' + encoded)
            self.assertEqual(kwargs['env']['GIT_CONFIG_VALUE_1'], '')

    def test_failed_auth_does_not_echo_subprocess_output(self):
        clone = self.bootstrap()
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch.object(subprocess, 'run', return_value=
                SimpleNamespace(returncode=128, stdout='fake-token-for-tests', stderr='sensitive-auth-output')), redirect_stdout(output):
            with self.assertRaises(RuntimeError) as error:
                clone(Path(directory) / 'clone', 'tv2/w2-ilif-repro')
        self.assertNotIn('fake-token-for-tests', str(error.exception) + output.getvalue())
        self.assertNotIn('sensitive-auth-output', str(error.exception) + output.getvalue())


if __name__ == '__main__':
    unittest.main()
