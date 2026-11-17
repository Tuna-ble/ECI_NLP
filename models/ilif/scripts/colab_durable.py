"""Colab-kernel supervisor: Drive API authentication/upload outside Python 3.7 env."""
from contextlib import contextmanager
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading

from models.ilif.scripts.durable_checkpoints import publish, restore_latest, prune_confirmed, upload_verified, fingerprint, read_receipt, InvalidSnapshot
from models.ilif.scripts.stream_command import run_logged

ROOT_FOLDER_ID = '1vpdqia0oi1Lxe4YRknL_SjfYEaHUSEQ_'
FIELDS = 'id,name,size,md5Checksum,parents,trashed,appProperties'
SNAPSHOT_BUDGET = 2 * 1024 ** 3  # Conservative estimate for iLIF last+best+artifacts.


def storage_budget(quota, required_bytes):
    if 'limit' not in quota:
        return None  # API reports unlimited storage.
    free = max(0, int(quota['limit']) - int(quota.get('usage', 0)))
    if free < required_bytes:
        raise RuntimeError('Drive storage: {:.2f} GiB free, {:.2f} GiB required. '
                           'Free storage before training/upload; do not reset the runtime if local checkpoints exist.'.format(
                               free / 1024 ** 3, required_bytes / 1024 ** 3))
    return free


def check_storage(service, required_bytes):
    quota = service.about().get(fields='storageQuota').execute(num_retries=3)['storageQuota']
    free = storage_budget(quota, required_bytes)
    print('Drive storage check: {}'.format('unlimited' if free is None else
          '{:.2f} GiB free; reserve {:.2f} GiB'.format(free / 1024 ** 3, required_bytes / 1024 ** 3)), flush=True)


def drive_service():
    from google.colab import auth
    import google.auth
    from googleapiclient.discovery import build
    import google_auth_httplib2
    import httplib2
    configure_gcloud_python()
    auth.authenticate_user()
    credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
    transport = google_auth_httplib2.AuthorizedHttp(credentials, http=httplib2.Http(timeout=60))
    return build('drive', 'v3', http=transport, cache_discovery=False)


def configure_gcloud_python():
    # Miniconda Python 3.7 is on PATH after env setup, but modern gcloud needs
    # a newer interpreter. Keep Google SDK on the host kernel Python.
    os.environ['CLOUDSDK_PYTHON'] = sys.executable
    result = subprocess.run(['gcloud', '--version'], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, universal_newlines=True)
    if result.returncode:
        raise RuntimeError('gcloud cannot start with kernel Python {} (exit {}):\n{}'.format(
            sys.executable, result.returncode, result.stderr))
    print('gcloud Python:', sys.executable, flush=True)


class DriveStore:
    def __init__(self, service, folder_id):
        self.service, self.folder_id = service, folder_id

    def metadata(self, file_id):
        try:
            return self.service.files().get(fileId=file_id, fields=FIELDS).execute(num_retries=3)
        except Exception as error:
            if getattr(getattr(error, 'resp', None), 'status', None) == 404:
                raise FileNotFoundError(file_id) from error
            raise

    def upload(self, path, kind, epoch):
        from googleapiclient.http import MediaFileUpload
        request = self.service.files().create(
            body=dict(name=path.name, parents=[self.folder_id],
                      appProperties=dict(ilif_kind=kind, ilif_epoch=str(epoch))),
            media_body=MediaFileUpload(str(path), mimetype='application/octet-stream',
                                      chunksize=16 * 1024 * 1024, resumable=True), fields=FIELDS)
        response = None
        last_percent = -10
        while response is None:
            status, response = request.next_chunk(num_retries=3)
            if status is not None:
                percent = int(status.progress() * 100)
                if percent >= last_percent + 10:
                    print('Drive API epoch {} {}: {}%'.format(epoch, kind, percent), flush=True)
                    last_percent = percent
        return response

    def download(self, file_id, path):
        from googleapiclient.http import MediaIoBaseDownload
        with path.open('wb') as handle:
            request = self.service.files().get_media(fileId=file_id)
            downloader = MediaIoBaseDownload(handle, request, chunksize=16 * 1024 * 1024)
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=3)

    def receipts(self):
        result, page = [], None
        while True:
            response = self.service.files().list(
                q="'{}' in parents and trashed=false and appProperties has {{ key='ilif_kind' and value='receipt' }}".format(self.folder_id),
                fields='nextPageToken,files({})'.format(FIELDS), pageToken=page, pageSize=100).execute(num_retries=3)
            result.extend(response.get('files', []))
            page = response.get('nextPageToken')
            if not page:
                return result

    def delete(self, file_id):
        metadata = self.metadata(file_id)
        if self.folder_id not in metadata.get('parents', []) or metadata.get('appProperties', {}).get('ilif_kind') not in ('snapshot', 'receipt', 'probe'):
            raise ValueError('Refusing to delete an artifact outside this managed run')
        # Only our old confirmed snapshots; permanent deletion avoids filling Drive trash/quota.
        self.service.files().delete(fileId=file_id).execute(num_retries=3)


def child_folder(service, parent, name):
    escaped = name.replace('\\', '\\\\').replace("'", "\\'")
    matches = service.files().list(
        q="'{}' in parents and name='{}' and mimeType='application/vnd.google-apps.folder' and trashed=false".format(parent, escaped),
        fields='files(id)', pageSize=100).execute(num_retries=3).get('files', [])
    if len(matches) > 1:
        raise ValueError('Ambiguous Drive folder: ' + name)
    if matches:
        return matches[0]['id']
    return service.files().create(body=dict(name=name, parents=[parent],
        mimeType='application/vnd.google-apps.folder'), fields='id').execute(num_retries=3)['id']


@contextmanager
def checkpoint_server(store, run_dir, key):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Never log authentication headers.

        def do_POST(self):
            if self.path != '/publish' or not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + key):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length < 1024:
                    raise ValueError('Invalid request length')
                epoch = int(json.loads(self.rfile.read(length))['epoch'])
                receipt = publish(store, run_dir, epoch)
                print('DURABLE epoch {}: Drive archive {} verified (size + server MD5); receipt {}'.format(
                    epoch, receipt['snapshot']['id'], receipt['receipt_id']), flush=True)
                try:
                    prune_confirmed(store, keep=2)
                except Exception as error:
                    print('Retention postponed: {}'.format(type(error).__name__), flush=True)
                payload = json.dumps(receipt).encode()
                self.send_response(200)
            except Exception as error:
                print('Drive checkpoint failed: {}: {}'.format(type(error).__name__, error), flush=True)
                payload = json.dumps(dict(error='Remote checkpoint was not confirmed; inspect supervisor output')).encode()
                self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass  # A committed snapshot is valid even if the worker was interrupted.

    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield 'http://127.0.0.1:{}/publish'.format(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def run(repo, python, data_dir, stop_after_epoch=1, run_name='repro_w2_seed209_durable_v2'):
    service = drive_service()
    root = service.files().get(fileId=ROOT_FOLDER_ID, fields='id,mimeType').execute()
    if root.get('mimeType') != 'application/vnd.google-apps.folder':
        raise ValueError('Expected the shared results folder')
    folder = ROOT_FOLDER_ID
    for name in ('checkpoints', 'ilif', 'fold1', run_name):
        folder = child_folder(service, folder, name)
    store = DriveStore(service, folder)
    # Verify list access before allocating GPU training work.
    records = store.receipts()
    retained_bytes, epochs = 0, set()
    with tempfile.TemporaryDirectory(prefix='ilif-quota-receipts-') as temporary:
        for metadata in sorted(records, key=lambda m: int(m['appProperties']['ilif_epoch']), reverse=True):
            try:
                receipt = read_receipt(store, metadata, Path(temporary))
            except (InvalidSnapshot, FileNotFoundError, json.JSONDecodeError):
                continue
            if receipt['epoch'] not in epochs:
                retained_bytes += int(receipt['snapshot']['size'])
                epochs.add(receipt['epoch'])
            if len(epochs) == 2:
                break
    # Need room for a new upload before pruning, not merely a 128-byte probe.
    check_storage(service, max(SNAPSHOT_BUDGET, 3 * SNAPSHOT_BUDGET - retained_bytes))
    with tempfile.TemporaryDirectory(prefix='ilif-drive-probe-') as temporary:
        probe = Path(temporary) / 'probe.bin'
        probe.write_bytes(secrets.token_bytes(128))
        uploaded = upload_verified(store, probe, 'probe', 0)
        downloaded = Path(temporary) / 'downloaded.bin'
        store.download(uploaded['id'], downloaded)
        if fingerprint(downloaded) != fingerprint(probe):
            raise ValueError('Drive API preflight readback failed')
        store.delete(uploaded['id'])
    print('Drive API preflight upload/checksum/download: PASS', flush=True)
    local_root = Path('/content/ilif_local_runs')
    local_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='session-', dir=str(local_root)))
    receipt = restore_latest(store, work)
    completed = 0 if receipt is None else receipt['epoch']
    if receipt is not None:
        card_path = next(work.glob('ilif_repro_fold*.yaml'))
        card = json.loads(card_path.read_text())
        card.update(durable_epoch=completed, durable_receipt=receipt['receipt_id'],
                    checkpoint=str(work / 'last.pt'), log=str(work / 'run.log'),
                    best_checkpoint=str(work / Path(card['best_checkpoint']).name))
        card_path.write_text(json.dumps(card, indent=2) + '\n')
    print('Drive folder: https://drive.google.com/drive/folders/' + folder, flush=True)
    print('Restored confirmed epoch:', completed, '| local work:', work, flush=True)
    if completed == 30 or (stop_after_epoch is not None and completed >= stop_after_epoch):
        print('Requested epoch already confirmed; set CHECK_RESUME_FIRST=False to continue.', flush=True)
        return dict(durable_epoch=completed, folder_id=folder, local_run=str(work))
    key = secrets.token_hex(32)
    with checkpoint_server(store, work, key) as endpoint:
        command = ['bash', 'models/ilif/scripts/run_reproduce.sh', '1', '209', str(work), '--local-checkpoints']
        if receipt is not None:
            command.append('--resume')
        if stop_after_epoch is not None:
            command += ['--stop-after-epoch', str(stop_after_epoch)]
        run_logged(command, work / 'supervisor.log', 'iLIF train + verified Drive snapshots', cwd=str(repo),
                   env_overrides=dict(ILIF_LOCAL_ROOT=str(local_root), ILIF_DURABILITY_URL=endpoint,
                                      ILIF_DURABILITY_KEY=key, ILIF_DATA_DIR=str(data_dir), ILIF_PYTHON=str(python)))
    # The worker only returns success after each epoch has a confirmed receipt.
    card = json.loads(next(work.glob('ilif_repro_fold*.yaml')).read_text())
    return dict(durable_epoch=card['durable_epoch'], folder_id=folder, local_run=str(work))


def retry_local_upload(local_run, folder_id, python):
    """Rescue a finished local epoch after an upload error, without retraining it."""
    from models.ilif.scripts.score_reproduce import score_run
    from models.ilif.scripts.run_reproduce import atomic_json
    work = Path(local_run).resolve()
    if Path('/content/ilif_local_runs') not in work.parents:
        raise ValueError('Recovery is restricted to the supervisor local staging directory')
    card_path = next(work.glob('ilif_repro_fold*.yaml'))
    original_text = card_path.read_text()
    card = json.loads(original_text)
    if not (work / 'last.pt').is_file():
        raise ValueError('Local last.pt is missing; do not fabricate a checkpoint')
    # Validate real torch state using the pinned training interpreter, on CPU.
    script = ('import torch,json,sys; c=torch.load(sys.argv[1],map_location="cpu"); '
              'assert all(k in c for k in ("model","optimizer","scheduler","rng","identity","progress")); '
              'print(json.dumps(c["progress"]))')
    progress = json.loads(subprocess.check_output([str(python), '-c', script, str(work / 'last.pt')],
                                                universal_newlines=True))
    if progress['completed_epoch'] != card['completed_epoch'] or progress['best_epoch'] != card['best_epoch']:
        raise ValueError('Local checkpoint and run card disagree')
    score_run(work, allow_partial=True)  # Also validate raw predictions, best metrics and test IDs.
    service = drive_service()
    store = DriveStore(service, folder_id)
    # Recovery uploads only one archive. Future training separately reserves two generations.
    size = sum(p.stat().st_size for p in work.iterdir() if p.is_file() and not p.name.endswith('.tmp'))
    check_storage(service, size + 1024 ** 2)
    for metadata in store.receipts():
        if int(metadata['appProperties']['ilif_epoch']) >= card['completed_epoch']:
            raise ValueError('Cloud already has a receipt at this epoch or later; restore from cloud instead')
    card['upload_recovery'] = dict(previous_status=card['status'], previous_error=card.get('error'))
    card['status'] = 'completed' if card['completed_epoch'] == card['epochs'] else 'paused'
    card.pop('error', None)
    atomic_json(card_path, card)
    try:
        receipt = publish(store, work, card['completed_epoch'])
    except BaseException:
        card_path.write_text(original_text)
        raise
    card.update(durable_epoch=receipt['epoch'], durable_receipt=receipt['receipt_id'])
    atomic_json(card_path, card)
    print('DURABLE recovered epoch {}: receipt {}'.format(receipt['epoch'], receipt['receipt_id']), flush=True)
    return receipt
