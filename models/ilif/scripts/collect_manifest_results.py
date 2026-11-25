"""Download epoch-30 Drive snapshots, verify all bytes, retain only text evidence.

Uses the current TV2 folder, never moves/deletes files on Drive. Credentials are
read locally outside Git. No torch import or checkpoint unpickling is needed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from models.ilif.scripts.colab_durable import ROOT_FOLDER_ID, build_drive_service
from models.ilif.scripts.cross_client_drive import CrossClientDriveStore
from models.ilif.scripts.durable_checkpoints import fingerprint, read_receipt


def existing_folder(service, parent, name):
    escaped = name.replace('\\', '\\\\').replace("'", "\\'")
    files = service.files().list(q="'{}' in parents and name='{}' and mimeType='application/vnd.google-apps.folder' and trashed=false".format(parent, escaped),
                                fields='files(id)', pageSize=100).execute(num_retries=3).get('files', [])
    if len(files) != 1:
        raise ValueError('Expected one existing Drive folder: ' + name)
    return files[0]['id']


def collect_fold(store, fold, destination):
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Use an empty collection destination')
    records = [r for r in store.receipts() if r['appProperties']['ilif_epoch'] == '30']
    if len(records) != 1:
        raise ValueError('Expected one confirmed epoch-30 receipt for fold {}'.format(fold))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ilif-collect-', dir=str(destination.parent)) as tmp:
        work = Path(tmp)
        stage = work / 'text'
        stage.mkdir()
        receipt = read_receipt(store, records[0], stage)
        card = receipt['run_card']
        if not (receipt['epoch'] == card['completed_epoch'] == card['epochs'] == 30
                and card['fold'] == fold and card['status'] == 'completed'):
            raise ValueError('Snapshot is not a completed 30-epoch fold')
        archive = work / 'snapshot.tar'
        print('Downloading fold {} archive ({} bytes)'.format(fold, receipt['snapshot']['size']), flush=True)
        store.download(receipt['snapshot']['id'], archive)
        hashes = fingerprint(archive)
        if hashes != {k: receipt['snapshot'][k] for k in hashes}:
            raise ValueError('Archive checksum mismatch')
        extracted, names = {}, set()
        with tarfile.open(str(archive), 'r:') as handle:
            for member in handle:
                if not member.isfile() or Path(member.name).name != member.name or member.name in names:
                    raise ValueError('Unsafe snapshot member')
                names.add(member.name)
                if member.name.endswith(('.json', '.jsonl', '.yaml', '.log')):
                    if member.name in ('receipt.json', 'verified_snapshot.json') or member.size > 100 * 1024 * 1024:
                        raise ValueError('Reserved or oversized snapshot text member')
                    path = stage / member.name
                    with handle.extractfile(member) as source, path.open('wb') as target:
                        shutil.copyfileobj(source, target)
                    extracted[member.name] = dict(size=path.stat().st_size, sha256=fingerprint(path)['sha256'])
        required = ['ilif_fold{}.yaml'.format(fold), 'fold{}.jsonl'.format(fold), 'test_best.jsonl',
                    'dev_best.jsonl', 'evaluation.json', 'metrics_best.json', 'split_documents.json', 'run.log']
        if fold == 1:
            required.append('llm_subset.jsonl')
        if any(name not in extracted for name in required):
            raise ValueError('Completed snapshot lacks required result artifacts')
        if not {'last.pt', Path(card['best_checkpoint']).name}.issubset(names):
            raise ValueError('Completed snapshot lacks last/best checkpoint members')
        if json.loads((stage / 'ilif_fold{}.yaml'.format(fold)).read_text()) != card:
            raise ValueError('Archived run card differs from receipt')
        verification = dict(fold=fold, folder_id=store.folder_id, receipt_id=records[0]['id'],
                            receipt_fingerprint=fingerprint(stage / 'receipt.json'), snapshot=receipt['snapshot'],
                            verified_fingerprint=hashes, artifacts=extracted)
        (stage / 'verified_snapshot.json').write_text(json.dumps(verification, indent=2) + '\n')
        if destination.exists():
            destination.rmdir()  # it was checked empty; never overwrite evidence
        stage.rename(destination)
    print('Fold {}: complete archive SHA256/MD5/size verified.'.format(fold), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--oauth-file', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--run-name', default='manifest_v10_seed209')
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request

    def collect(fold):
        try:
            credentials = Credentials.from_authorized_user_file(str(args.oauth_file), scopes=['https://www.googleapis.com/auth/drive'])
            credentials.refresh(Request())
        except Exception:
            raise RuntimeError('Local Drive OAuth failed; renew the private credential file') from None
        service = build_drive_service(credentials)
        folder = ROOT_FOLDER_ID
        for name in ('checkpoints', 'ilif', 'manifest', 'fold{}'.format(fold), args.run_name):
            folder = existing_folder(service, folder, name)
        collect_fold(CrossClientDriveStore(service, folder), fold, args.output_dir / 'fold{}'.format(fold))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(collect, range(1, 6)))


if __name__ == '__main__':
    main()
