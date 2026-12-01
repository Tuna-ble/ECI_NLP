"""Kaggle Secrets OAuth authentication + the shared verified Drive fold queue."""
import json
from pathlib import Path

from models.ilif.scripts.colab_durable import build_drive_service, ROOT_FOLDER_ID
from models.ilif.scripts.cross_client_drive import CrossClientDriveStore as DriveStore
from models.ilif.scripts.colab_manifest import run_all as verified_queue
from models.ilif.scripts.run_kaggle_manifest import stamp_features
from models.ilif.scripts.resume_colab_on_kaggle import prepare_features

DRIVE_SCOPE = 'https://www.googleapis.com/auth/drive'
OAUTH_SECRET = 'GOOGLE_DRIVE_OAUTH_JSON'


def get_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        value = UserSecretsClient().get_secret(name)
    except Exception:
        raise RuntimeError('Enable Kaggle Secret {} for this notebook'.format(name)) from None
    if not value:
        raise RuntimeError('Kaggle Secret {} is empty'.format(name))
    return value


def parse_credentials(payload):
    try:
        info = json.loads(payload)
    except (ValueError, TypeError):
        raise ValueError('Drive Secret must contain authorized-user OAuth JSON') from None
    if not isinstance(info, dict) or info.get('type') != 'authorized_user':
        raise ValueError('Use authorized-user OAuth credentials, not a service-account key')
    if any(not isinstance(info.get(k), str) or not info[k].strip()
           for k in ('client_id', 'client_secret', 'refresh_token')):
        raise ValueError('Drive OAuth JSON lacks refresh credentials')
    if info.get('token_uri', 'https://oauth2.googleapis.com/token') != 'https://oauth2.googleapis.com/token':
        raise ValueError('Unexpected OAuth token endpoint')
    if info.get('scopes') is not None and DRIVE_SCOPE not in info['scopes']:
        raise ValueError('Authorize Google Drive scope with the local helper')
    # Drop cached access tokens and unrelated input fields. Keep credentials in
    # host memory only, never in worker environment or notebook output.
    return {k: info[k] for k in ('client_id', 'client_secret', 'refresh_token')}


def connect_drive():
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    info = parse_credentials(get_secret(OAUTH_SECRET))
    credentials = Credentials.from_authorized_user_info(info, scopes=[DRIVE_SCOPE])
    try:
        credentials.refresh(Request())
    except Exception:
        raise RuntimeError('Google Drive OAuth refresh failed; renew the Kaggle Secret using the local authorization helper') from None
    return build_drive_service(credentials)


def require_existing_checkpoint(service, fold, run_name):
    """Read-only lookup: a typo must fail instead of silently starting epoch zero."""
    folder = ROOT_FOLDER_ID
    for name in ('checkpoints', 'ilif', 'manifest', 'fold{}'.format(fold), run_name):
        escaped = name.replace('\\', '\\\\').replace("'", "\\'")
        matches = service.files().list(
            q="'{}' in parents and name='{}' and mimeType='application/vnd.google-apps.folder' and trashed=false".format(folder, escaped),
            fields='files(id)', pageSize=100).execute(num_retries=3).get('files', [])
        if len(matches) != 1:
            raise ValueError('Expected one existing Colab folder: ' + name)
        folder = matches[0]['id']
    print('Continue existing run: https://drive.google.com/drive/folders/' + folder, flush=True)
    records = DriveStore(service, folder).receipts()
    if not records:
        raise ValueError('No confirmed Colab checkpoint for the first requested fold; refusing to train from epoch zero')


def run_all(repo, python, features_dir, account, folds=(1, 2, 3, 4, 5),
            check_resume_first=True, run_name='manifest_v10_seed209',
            verified_local_runs=None, continue_colab=True):
    folds = list(folds)
    if not folds or len(set(folds)) != len(folds) or any(type(k) is not int or k not in range(1, 6) for k in folds):
        raise ValueError('Choose unique folds from 1..5')
    if not run_name or (continue_colab and run_name.startswith('kaggle_')):
        raise ValueError('Use the original Colab run name, normally manifest_v10_seed209')
    if not continue_colab and not run_name.startswith('kaggle_'):
        raise ValueError('Separate Kaggle runs require a kaggle_ run name')
    service = connect_drive()
    if continue_colab:
        require_existing_checkpoint(service, folds[0], run_name)
        prepare_features(features_dir)
        module = 'models.ilif.scripts.resume_colab_on_kaggle'
    else:
        stamp_features(features_dir)
        module = 'models.ilif.scripts.run_kaggle_manifest'
    return verified_queue(repo=repo, python=python, features_dir=features_dir, account=account,
                          folds=folds, check_resume_first=check_resume_first, run_name=run_name,
                          verified_local_runs=verified_local_runs, service=service,
                          local_root=Path('/kaggle/working/ilif_manifest_runs'),
                          worker_module=module, require_first_checkpoint=continue_colab,
                          store_factory=DriveStore)
