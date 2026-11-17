"""Recovery orchestration must preserve the only local checkpoint on upload failure."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from models.ilif.scripts.colab_durable import retry_local_upload
from models.ilif.tests.test_durable_checkpoints import MemoryStore, stage


class QuotaRecoveryTests(unittest.TestCase):
    def check_recovery(self, fail):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / 'run'
            work.mkdir()
            stage(work, 1)
            path = work / 'ilif_repro_fold1.yaml'
            card = json.loads(path.read_text())
            card.update(status='failed', error='HTTP Error 500: upload quota exceeded')
            path.write_text(json.dumps(card))
            original = path.read_text()
            store = MemoryStore()
            if fail:
                store.fail_kind = 'snapshot'
            progress = json.dumps(dict(completed_epoch=1, best_epoch=1))
            real_path = Path
            def mapped_path(value):
                return root if str(value) == '/content/ilif_local_runs' else real_path(value)
            with patch('models.ilif.scripts.colab_durable.Path', side_effect=mapped_path), \
                 patch('models.ilif.scripts.colab_durable.subprocess.check_output', return_value=progress), \
                 patch('models.ilif.scripts.colab_durable.drive_service', return_value=object()), \
                 patch('models.ilif.scripts.colab_durable.DriveStore', return_value=store), \
                 patch('models.ilif.scripts.colab_durable.check_storage') as quota, \
                 patch('models.ilif.scripts.score_reproduce.score_run', return_value={}):
                if fail:
                    with self.assertRaises(ConnectionError):
                        retry_local_upload(work, store.folder_id, 'test-python')
                    self.assertEqual(path.read_text(), original)
                    self.assertEqual(store.receipts(), [])
                else:
                    receipt = retry_local_upload(work, store.folder_id, 'test-python')
                    self.assertEqual(receipt['epoch'], 1)
                    updated = json.loads(path.read_text())
                    self.assertEqual(updated['durable_epoch'], 1)
                    self.assertEqual(updated['upload_recovery']['previous_status'], 'failed')
                quota.assert_called_once()
                self.assertEqual((work / 'last.pt').read_bytes(), b'complete-state-epoch-1')

    def test_failed_retry_preserves_local_card_and_checkpoint(self):
        self.check_recovery(fail=True)

    def test_successful_retry_confirms_epoch_without_training(self):
        self.check_recovery(fail=False)


if __name__ == '__main__':
    unittest.main()
