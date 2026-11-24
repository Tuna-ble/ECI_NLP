"""Kaggle Secrets OAuth authentication + the shared verified Drive fold queue."""
import json
from pathlib import Path

from models.ilif.scripts.colab_durable import build_drive_service
from models.ilif.scripts.colab_manifest import run_all as verified_queue
from models.ilif.scripts.run_kaggle_manifest import stamp_features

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


def run_all(repo, python, features_dir, account, folds=(1, 2, 3, 4, 5),
            check_resume_first=True, run_name='kaggle_manifest_v10_seed209',
            verified_local_runs=None):
    if not run_name.startswith('kaggle_'):
        raise ValueError('Kaggle runs need a separate kaggle_ run name; do not resume a Colab fold here')
    stamp_features(features_dir)
    service = connect_drive()
    return verified_queue(repo=repo, python=python, features_dir=features_dir, account=account,
                          folds=folds, check_resume_first=check_resume_first, run_name=run_name,
                          verified_local_runs=verified_local_runs, service=service,
                          local_root=Path('/kaggle/working/ilif_manifest_runs'),
                          worker_module='models.ilif.scripts.run_kaggle_manifest')
