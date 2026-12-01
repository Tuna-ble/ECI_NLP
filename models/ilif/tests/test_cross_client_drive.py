"""OAuth-client boundary regression: no appProperties on Colab artifacts."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from models.ilif.scripts.cross_client_drive import CrossClientDriveStore, portable_metadata
from models.ilif.scripts.durable_checkpoints import (InvalidSnapshot, publish, restore_latest,
                                                     read_receipt, prune_confirmed)
from models.ilif.scripts.colab_durable import DriveStore
from models.ilif.tests.test_durable_checkpoints import MemoryStore, stage


class NamedMemoryStore(MemoryStore):
    def upload(self, path, kind, epoch):
        result = super().upload(path, kind, epoch)
        self.files[result['id']]['name'] = path.name
        return result


def foreign_service(backend):
    """Google files.get/list for a second OAuth app: files visible, tags hidden."""
    service = MagicMock()
    def raw(ident):
        value = backend.metadata(ident)
        value['name'] = backend.files[ident]['name']
        value.pop('appProperties')
        return value
    def listing(**kwargs):
        if 'appProperties has' in kwargs['q']:
            files = []
        else:
            files = [raw(i) for i in backend.files if i not in backend.deleted]
        response = MagicMock()
        response.execute.return_value = {'files': files}
        return response
    service.files.return_value.list.side_effect = listing
    service.files.return_value.get.side_effect = lambda fileId, **kw: type('Result', (), {'execute': lambda self, **k: raw(fileId)})()
    return service


class CrossClientTests(unittest.TestCase):
    def test_restore_same_archive_and_receipt_with_private_properties_hidden(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, restored = Path(tmp) / 'source', Path(tmp) / 'restored'
            source.mkdir(); restored.mkdir()
            stage(source, 17)
            backend = NamedMemoryStore()
            publish(backend, source, 17)
            service = foreign_service(backend)
            original = DriveStore(service, backend.folder_id)
            self.assertEqual(original.receipts(), [])  # reproduce user's failure
            portable = CrossClientDriveStore(service, backend.folder_id)
            with patch.object(portable, 'download', side_effect=backend.download):
                records = portable.receipts()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]['appProperties'], dict(ilif_kind='receipt', ilif_epoch='17'))
                receipt = restore_latest(portable, restored)
            self.assertEqual(receipt['epoch'], 17)
            self.assertEqual((restored / 'last.pt').read_bytes(), b'complete-state-epoch-17')
            self.assertTrue(all('appProperties has' not in c.kwargs['q'] for c in service.files.return_value.list.call_args_list[1:]))
            service.files.return_value.update.assert_not_called()
            service.files.return_value.delete.assert_not_called()

    def test_wrong_parent_tags_and_noncanonical_names_rejected(self):
        good = dict(id='receipt', name='epoch0017-' + 'a' * 32 + '.receipt.json', parents=['folder'])
        normalized = portable_metadata(good, 'folder')
        self.assertNotIn('appProperties', good)
        self.assertEqual(normalized['appProperties']['ilif_epoch'], '17')
        for raw in (dict(good, parents=['other']), dict(good, trashed=True),
                    dict(good, appProperties={'ilif_kind': 'snapshot'}),
                    dict(good, appProperties={'ilif_epoch': '16'})):
            with self.assertRaises(InvalidSnapshot):
                portable_metadata(raw, 'folder')
        for name in ('epoch0017-invalid.receipt.json', 'copy-epoch0017-' + 'a'*32 + '.receipt.json',
                     'epoch0000-' + 'a'*32 + '.receipt.json', 'epoch0031-' + 'a'*32 + '.receipt.json'):
            self.assertNotIn('appProperties', portable_metadata(dict(good, name=name), 'folder'))

    def test_corrupted_archive_and_receipt_still_fail_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, restored = Path(tmp) / 'source', Path(tmp) / 'restored'
            source.mkdir(); restored.mkdir()
            stage(source, 17)
            backend = NamedMemoryStore()
            publish(backend, source, 17)
            portable = CrossClientDriveStore(foreign_service(backend), backend.folder_id)
            def corrupt(ident, path):
                backend.download(ident, path)
                if backend.files[ident]['kind'] == 'snapshot':
                    path.write_bytes(b'corrupted archive')
            with patch.object(portable, 'download', side_effect=corrupt):
                with self.assertRaises(InvalidSnapshot):
                    restore_latest(portable, restored)
            def corrupt_receipt(ident, path):
                backend.download(ident, path)
                if backend.files[ident]['kind'] == 'receipt':
                    path.write_bytes(b'corrupted receipt')
            with patch.object(portable, 'download', side_effect=corrupt_receipt):
                with self.assertRaises(InvalidSnapshot):
                    restore_latest(portable, restored)

    def test_receipt_wrong_epoch_or_folder_still_rejected(self):
        for wrong in (dict(epoch=16), dict(folder_id='other-folder')):
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp)
                stage(source, 17)
                backend = NamedMemoryStore()
                publish(backend, source, 17)
                for record in backend.files.values():
                    if record['kind'] == 'receipt':
                        payload = json.loads(record['data'])
                        payload.update(wrong)
                        record['data'] = json.dumps(payload).encode()
                portable = CrossClientDriveStore(foreign_service(backend), backend.folder_id)
                with patch.object(portable, 'download', side_effect=backend.download):
                    with self.assertRaises(InvalidSnapshot):
                        read_receipt(portable, portable.receipts()[0], source)

    def test_foreign_snapshots_are_preserved_when_pruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            backend = NamedMemoryStore()
            for epoch in (15, 16, 17):
                stage(source, epoch)
                publish(backend, source, epoch)
            service = foreign_service(backend)
            portable = CrossClientDriveStore(service, backend.folder_id)
            with patch.object(portable, 'download', side_effect=backend.download):
                prune_confirmed(portable)
            service.files.return_value.delete.assert_not_called()
            self.assertEqual(backend.deleted, [])

    def test_current_client_probe_can_still_be_deleted(self):
        service = MagicMock()
        service.files.return_value.get.return_value.execute.return_value = dict(
            id='probe', name='probe.bin', parents=['folder'], appProperties=dict(ilif_kind='probe', ilif_epoch='0'))
        portable = CrossClientDriveStore(service, 'folder')
        portable.delete('probe')
        service.files.return_value.delete.assert_called_once_with(fileId='probe')

    def test_receipt_listing_paginates_without_private_query(self):
        service = MagicMock()
        def meta(epoch):
            return dict(id=str(epoch), name='epoch{:04d}-{}.receipt.json'.format(epoch, 'a'*32), parents=['folder'])
        service.files.return_value.list.return_value.execute.side_effect = [
            dict(files=[meta(16)], nextPageToken='second'), dict(files=[meta(17)])]
        records = CrossClientDriveStore(service, 'folder').receipts()
        self.assertEqual([r['appProperties']['ilif_epoch'] for r in records], ['16', '17'])
        self.assertEqual(service.files.return_value.list.call_args_list[1].kwargs['pageToken'], 'second')


if __name__ == '__main__':
    unittest.main()
