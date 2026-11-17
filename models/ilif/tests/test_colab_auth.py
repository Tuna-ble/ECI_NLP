"""Google CLI must not inherit the training Python selected by PATH."""
import os
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from models.ilif.scripts.colab_durable import configure_gcloud_python, storage_budget


class ColabAuthTests(unittest.TestCase):
    def test_insufficient_quota_rejected_before_training(self):
        with self.assertRaisesRegex(RuntimeError, 'Drive storage'):
            storage_budget(dict(limit=str(15 * 1024 ** 3), usage=str(14 * 1024 ** 3)), 6 * 1024 ** 3)

    def test_recovery_can_reserve_just_one_snapshot(self):
        quota = dict(limit=str(15 * 1024 ** 3), usage=str(12 * 1024 ** 3))
        self.assertEqual(storage_budget(quota, 2 * 1024 ** 3), 3 * 1024 ** 3)

    def test_unlimited_storage_is_not_treated_as_zero(self):
        self.assertIsNone(storage_budget(dict(usage='10000000000'), 6 * 1024 ** 3))

    def test_uses_kernel_python_even_with_miniconda_on_path(self):
        def run(command, **kwargs):
            self.assertEqual(command, ['gcloud', '--version'])
            self.assertEqual(os.environ['CLOUDSDK_PYTHON'], sys.executable)
            return SimpleNamespace(returncode=0, stdout='Google Cloud SDK', stderr='')
        with patch.dict(os.environ, PATH='/content/miniconda-ilif/bin:' + os.environ['PATH'],
                        CLOUDSDK_PYTHON='/content/miniconda-ilif/bin/python'), patch.object(subprocess, 'run', side_effect=run):
            configure_gcloud_python()

    def test_reports_cli_error_instead_of_suppressing_auth_failure(self):
        with patch.dict(os.environ), patch.object(subprocess, 'run', return_value=
                SimpleNamespace(returncode=1, stdout='', stderr='diagnostic CLI failure')):
            with self.assertRaisesRegex(RuntimeError, 'diagnostic CLI failure'):
                configure_gcloud_python()


if __name__ == '__main__':
    unittest.main()
