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

from models.ilif.scripts.durable_checkpoints import publish, restore_latest, prune_confirmed, upload_verified, fingerprint
from models.ilif.scripts.stream_command import run_logged

ROOT_FOLDER_ID = '1lK63fgYuxOn-9CXSiIRtGauPBSJe-x7M'
FIELDS = 'id,name,size,md5Checksum,parents,trashed,appProperties'


def build_drive_service(credentials):
    from googleapiclient.discovery import build
    from googleapiclient.http import build_http
    import google_auth_httplib2

    # Drive resumable uploads use 308 as an acknowledgement, not a redirect.
    # build_http configures httplib2 accordingly; a bare Http loses that fix.
    http = build_http()
    http.timeout = 60
    transport = google_auth_httplib2.AuthorizedHttp(credentials, http=http)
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
                _, done = downloader.next_chunk(num_retries=7)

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


def run(repo, python, data_dir, stop_after_epoch=1, run_name='repro_w2_seed209_durable_v2',
        service=None, local_root=None, data_variant='default', default_data_dir=None, store_factory=DriveStore, fold=1, timeout_seconds=None):
    if type(fold) is not int or fold not in range(1, 6):
        raise ValueError('Expected fold 1..5')
    if data_variant not in ('default', 'exist'):
        raise ValueError('Unknown data variant')
    if data_variant == 'exist' and (not default_data_dir or 'exist' not in run_name):
        raise ValueError('exist needs a separate run name and default data for preflight')
    if service is None:
        from google.colab import auth
        import google.auth
        configure_gcloud_python()
        auth.authenticate_user()
        credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
        service = build_drive_service(credentials)
    root = service.files().get(fileId=ROOT_FOLDER_ID, fields='id,mimeType').execute()
    if root.get('mimeType') != 'application/vnd.google-apps.folder':
        raise ValueError('Expected the shared results folder')
    folder = ROOT_FOLDER_ID
    for name in ('checkpoints', 'ilif', 'fold{}'.format(fold), run_name):
        folder = child_folder(service, folder, name)
    store = store_factory(service, folder)
    # Verify list access before allocating GPU training work.
    store.receipts()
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
    local_root = Path(local_root or '/content/ilif_local_runs')
    local_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='session-', dir=str(local_root)))
    receipt = restore_latest(store, work)
    completed = 0 if receipt is None else receipt['epoch']
    if receipt is not None:
        if receipt['run_card'].get('data_variant', 'default') != data_variant or receipt['run_card']['fold'] != fold:
            raise ValueError('Restored run has a different data variant')
        card_path = next(work.glob('ilif_repro_fold*.yaml'))
        card = json.loads(card_path.read_text())
        card.update(durable_epoch=completed, durable_receipt=receipt['receipt_id'],
                    checkpoint=str(work / 'last.pt'), log=str(work / 'run.log'),
                    best_checkpoint=str(work / Path(card['best_checkpoint']).name))
        card_path.write_text(json.dumps(card, indent=2) + '\n')
    print('Drive folder: https://drive.google.com/drive/folders/' + folder, flush=True)
    print('Restored confirmed epoch:', completed, '| local work:', work, flush=True)
    if completed == 30 or (stop_after_epoch is not None and completed >= stop_after_epoch):
        print('30 epochs already confirmed; skipping training.' if completed == 30 else
              'Requested pause epoch confirmed; remove the pause to continue.', flush=True)
        return dict(durable_epoch=completed, folder_id=folder, local_run=str(work))
    key = secrets.token_hex(32)
    with checkpoint_server(store, work, key) as endpoint:
        command = ['bash', 'models/ilif/scripts/run_reproduce.sh', str(fold), '209', str(work), '--local-checkpoints']
        if data_variant == 'exist':
            command += ['--data-variant', 'exist', '--default-cache-path', str(default_data_dir)]
        if receipt is not None:
            command.append('--resume')
        if stop_after_epoch is not None:
            command += ['--stop-after-epoch', str(stop_after_epoch)]
        limits = {}
        if timeout_seconds is not None:
            spent = sum(receipt['run_card']['time'].values()) * 60 if receipt else 0
            if spent >= timeout_seconds:
                raise TimeoutError('Fold already exceeded time limit; stop and report to TV4')
            limits['timeout_seconds'] = timeout_seconds - spent
        run_logged(command, work / 'supervisor.log', 'iLIF train + verified Drive snapshots', cwd=str(repo),
                   env_overrides=dict(ILIF_LOCAL_ROOT=str(local_root), ILIF_DURABILITY_URL=endpoint,
                                      ILIF_DURABILITY_KEY=key, ILIF_DATA_DIR=str(data_dir), ILIF_PYTHON=str(python)), **limits)
    # The worker only returns success after each epoch has a confirmed receipt.
    card = json.loads(next(work.glob('ilif_repro_fold*.yaml')).read_text())
    return dict(durable_epoch=card['durable_epoch'], folder_id=folder, local_run=str(work))
