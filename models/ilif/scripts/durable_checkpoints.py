"""Immutable Drive API snapshots, verified before publishing a commit receipt.

This module does not use the mounted Drive filesystem for checkpoint storage.
The store interface makes interrupted/corrupt uploads testable without credentials.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import uuid


class InvalidSnapshot(ValueError):
    pass


def fingerprint(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    size = 0
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return dict(sha256=sha.hexdigest(), md5Checksum=md5.hexdigest(), size=str(size))


def verify_metadata(store, file_id, expected, kind):
    remote = store.metadata(file_id)  # Fresh API GET, not a DriveFS cache lookup.
    if remote.get('trashed') or store.folder_id not in remote.get('parents', []):
        raise InvalidSnapshot('Remote artifact missing or outside this run folder')
    if remote.get('appProperties', {}).get('ilif_kind') != kind:
        raise InvalidSnapshot('Unexpected remote artifact kind')
    for key in ('size', 'md5Checksum'):
        if str(remote.get(key)) != str(expected[key]):
            raise InvalidSnapshot('Remote {} mismatch for {}'.format(key, file_id))
    return remote


def upload_verified(store, path, kind, epoch):
    expected = fingerprint(path)
    remote = store.upload(path, kind, epoch)
    verify_metadata(store, remote['id'], expected, kind)
    return dict(id=remote['id'], **expected)


def publish(store, run_dir, epoch):
    """Commit an epoch only after archive AND receipt are confirmed by the server."""
    cards = list(run_dir.glob('ilif_repro_fold*.yaml')) + list(run_dir.glob('ilif_fold*.yaml'))
    if len(cards) != 1:
        raise InvalidSnapshot('Expected one run card')
    card = json.loads(cards[0].read_text())
    if card['completed_epoch'] != epoch:
        raise InvalidSnapshot('Requested epoch differs from local completed epoch')
    best_name = Path(card['best_checkpoint']).name
    predictions = 'dev_best.jsonl' if card.get('setting') == 'manifest' else 'test_best.jsonl'
    required = ('last.pt', best_name, predictions, 'metrics_best.json', 'split_documents.json')
    if any(not (run_dir / name).is_file() for name in required):
        raise InvalidSnapshot('Missing checkpoint or scoring artifacts')
    nonce = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix='ilif-publish-', dir=str(run_dir.parent)) as temporary:
        directory = Path(temporary)
        archive = directory / 'epoch{:04d}-{}.tar'.format(epoch, nonce)
        with tarfile.open(str(archive), 'w') as handle:
            for path in sorted(run_dir.iterdir()):
                if path.is_symlink():
                    raise InvalidSnapshot('Symlink in local run')
                if path.is_file() and not path.name.endswith('.tmp'):
                    handle.add(str(path), arcname=path.name, recursive=False)
        snapshot = upload_verified(store, archive, 'snapshot', epoch)
        receipt = dict(schema=1, folder_id=store.folder_id, epoch=epoch, snapshot=snapshot,
                       run_card=card, metrics_best=json.loads((run_dir / 'metrics_best.json').read_text()),
                       created_at=datetime.now(timezone.utc).isoformat())
        path = directory / 'epoch{:04d}-{}.receipt.json'.format(epoch, nonce)
        path.write_text(json.dumps(receipt, indent=2) + '\n')
        committed = upload_verified(store, path, 'receipt', epoch)
        receipt['receipt_id'] = committed['id']
        return receipt


def read_receipt(store, metadata, directory):
    path = directory / 'receipt.json'
    store.download(metadata['id'], path)
    hashes = fingerprint(path)
    verify_metadata(store, metadata['id'], hashes, 'receipt')
    receipt = json.loads(path.read_text())
    if receipt.get('schema') != 1 or receipt.get('folder_id') != store.folder_id:
        raise InvalidSnapshot('Receipt schema/run mismatch')
    if str(receipt['epoch']) != metadata['appProperties']['ilif_epoch']:
        raise InvalidSnapshot('Receipt epoch mismatch')
    verify_metadata(store, receipt['snapshot']['id'], receipt['snapshot'], 'snapshot')
    return receipt


def restore_latest(store, run_dir):
    """Restore latest valid committed snapshot; uncommitted uploads are ignored."""
    if any(run_dir.iterdir()):
        raise ValueError('Restore destination must be empty')
    receipts = sorted(store.receipts(), key=lambda m: int(m['appProperties']['ilif_epoch']), reverse=True)
    for metadata in receipts:
        try:
            with tempfile.TemporaryDirectory(prefix='ilif-restore-', dir=str(run_dir.parent)) as temporary:
                directory = Path(temporary)
                receipt = read_receipt(store, metadata, directory)
                archive = directory / 'snapshot.tar'
                store.download(receipt['snapshot']['id'], archive)
                if fingerprint(archive) != {k: receipt['snapshot'][k] for k in ('sha256', 'md5Checksum', 'size')}:
                    raise InvalidSnapshot('Downloaded archive checksum mismatch')
                with tarfile.open(str(archive), 'r:') as handle:
                    members = handle.getmembers()
                    names = [m.name for m in members]
                    if len(set(names)) != len(names) or any(not m.isfile() or Path(m.name).name != m.name for m in members):
                        raise InvalidSnapshot('Unsafe archive member')
                    if 'last.pt' not in names:
                        raise InvalidSnapshot('Archive lacks last.pt')
                    handle.extractall(str(run_dir))
                receipt['receipt_id'] = metadata['id']
                return receipt
        except (InvalidSnapshot, FileNotFoundError, json.JSONDecodeError, tarfile.TarError) as error:
            print('Snapshot epoch {} rejected: {}'.format(metadata['appProperties']['ilif_epoch'], error), flush=True)
    if receipts:
        raise InvalidSnapshot('Receipts exist but none has a valid restorable checkpoint')
    return None


def prune_confirmed(store, keep=2):
    """Keep two independently verified receipts/archives; never delete before commit."""
    if keep < 2:
        raise ValueError('At least two snapshots must be retained')
    records = sorted(store.receipts(), key=lambda m: int(m['appProperties']['ilif_epoch']), reverse=True)
    valid = []
    with tempfile.TemporaryDirectory(prefix='ilif-receipts-') as temporary:
        for metadata in records:
            try:
                valid.append((metadata, read_receipt(store, metadata, Path(temporary))))
            except (InvalidSnapshot, FileNotFoundError, json.JSONDecodeError):
                continue
    # API/permission failures propagate: do not silently treat them as corruption.
    protected_epochs = sorted({receipt['epoch'] for _, receipt in valid}, reverse=True)[:keep]
    for metadata, receipt in valid:
        if receipt['epoch'] in protected_epochs:
            continue
        store.delete(metadata['id'])
        store.delete(receipt['snapshot']['id'])
