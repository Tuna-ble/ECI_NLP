"""Fault injection for cloud commit protocol; no real Drive credentials required."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from models.ilif.scripts.durable_checkpoints import publish, restore_latest, prune_confirmed, InvalidSnapshot
from models.ilif.scripts.colab_durable import checkpoint_server
from models.ilif.scripts.run_reproduce import confirm_remote_epoch
from unittest.mock import patch


class MemoryStore:
    folder_id = 'test-run-folder'

    def __init__(self):
        self.files = {}
        self.fail_kind = None
        self.bad_checksum_kind = None
        self.deleted = []

    def upload(self, path, kind, epoch):
        if kind == self.fail_kind:
            raise ConnectionError('Injected interruption during ' + kind)
        ident = str(len(self.files) + 1)
        self.files[ident] = dict(data=path.read_bytes(), kind=kind, epoch=epoch)
        return self.metadata(ident)

    def metadata(self, ident):
        if ident not in self.files or ident in self.deleted:
            raise FileNotFoundError(ident)
        record = self.files[ident]
        return dict(id=ident, parents=[self.folder_id], size=str(len(record['data'])),
                    md5Checksum='incorrect' if record['kind'] == self.bad_checksum_kind else hashlib.md5(record['data']).hexdigest(),
                    appProperties=dict(ilif_kind=record['kind'], ilif_epoch=str(record['epoch'])))

    def download(self, ident, path):
        self.metadata(ident)
        path.write_bytes(self.files[ident]['data'])

    def receipts(self):
        return [self.metadata(i) for i, r in self.files.items() if r['kind'] == 'receipt' and i not in self.deleted]

    def delete(self, ident):
        self.deleted.append(ident)


def stage(directory, epoch):
    card = dict(completed_epoch=epoch, epochs=30, best_epoch=epoch,
                best_checkpoint=str(directory / 'best_epoch{}.pt'.format(epoch)))
    (directory / 'ilif_repro_fold1.yaml').write_text(json.dumps(card), encoding='utf-8')
    (directory / 'last.pt').write_bytes(('complete-state-epoch-' + str(epoch)).encode())
    (directory / 'best_epoch{}.pt'.format(epoch)).write_bytes(b'best-state')
    for name in ('test_best.jsonl', 'metrics_best.json', 'split_documents.json'):
        (directory / name).write_text('{}', encoding='utf-8')


class DurabilityTests(unittest.TestCase):
    def test_verified_roundtrip_survives_loss_of_local_work(self):
        store = MemoryStore()
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            source, restored = Path(first), Path(second)
            stage(source, 1)
            receipt = publish(store, source, 1)
            result = restore_latest(store, restored)
            self.assertEqual(result['receipt_id'], receipt['receipt_id'])
            self.assertEqual((restored / 'last.pt').read_bytes(), b'complete-state-epoch-1')

    def test_interrupted_snapshot_upload_keeps_previous_commit(self):
        store = MemoryStore()
        with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as recovered:
            directory = Path(work)
            stage(directory, 1)
            publish(store, directory, 1)
            stage(directory, 2)
            store.fail_kind = 'snapshot'
            with self.assertRaises(ConnectionError):
                publish(store, directory, 2)
            self.assertEqual(restore_latest(store, Path(recovered))['epoch'], 1)
            self.assertEqual(store.deleted, [])

    def test_interrupted_receipt_does_not_promote_orphan_archive(self):
        store = MemoryStore()
        with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as recovered:
            directory = Path(work)
            stage(directory, 1)
            publish(store, directory, 1)
            stage(directory, 2)
            store.fail_kind = 'receipt'
            with self.assertRaises(ConnectionError):
                publish(store, directory, 2)
            self.assertEqual(restore_latest(store, Path(recovered))['epoch'], 1)

    def test_server_checksum_mismatch_is_not_committed(self):
        store = MemoryStore()
        store.bad_checksum_kind = 'snapshot'
        with tempfile.TemporaryDirectory() as work:
            stage(Path(work), 1)
            with self.assertRaisesRegex(InvalidSnapshot, 'md5Checksum'):
                publish(store, Path(work), 1)
            self.assertEqual(store.receipts(), [])

    def test_corrupt_latest_falls_back_and_retains_two_generations(self):
        store = MemoryStore()
        with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as recovered:
            directory = Path(work)
            for epoch in (1, 2, 3):
                stage(directory, epoch)
                last = publish(store, directory, epoch)
            prune_confirmed(store)
            self.assertEqual(sorted(int(r['appProperties']['ilif_epoch']) for r in store.receipts()), [2, 3])
            store.files[last['snapshot']['id']]['data'] = b'corrupt data'
            self.assertEqual(restore_latest(store, Path(recovered))['epoch'], 2)

    def test_http_worker_gets_ack_only_after_verified_commit(self):
        store = MemoryStore()
        with tempfile.TemporaryDirectory() as work:
            stage(Path(work), 1)
            with checkpoint_server(store, Path(work), 'fake-local-key') as endpoint:
                with patch.dict('os.environ', ILIF_DURABILITY_URL=endpoint, ILIF_DURABILITY_KEY='fake-local-key'):
                    receipt = confirm_remote_epoch(1)
                    self.assertEqual(receipt['epoch'], 1)
                    self.assertEqual(len(store.receipts()), 1)

    def test_failed_cloud_upload_does_not_acknowledge_worker(self):
        from urllib.error import HTTPError
        store = MemoryStore()
        store.fail_kind = 'receipt'
        with tempfile.TemporaryDirectory() as work:
            stage(Path(work), 1)
            with checkpoint_server(store, Path(work), 'fake-local-key') as endpoint:
                with patch.dict('os.environ', ILIF_DURABILITY_URL=endpoint, ILIF_DURABILITY_KEY='fake-local-key'):
                    with self.assertRaises(HTTPError):
                        confirm_remote_epoch(1)
                    self.assertEqual(store.receipts(), [])


if __name__ == '__main__':
    unittest.main()
