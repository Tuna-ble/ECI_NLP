"""Colab supervisor for manifest folds, using the TV2 Drive root."""
import json
import os
from pathlib import Path
import secrets
import tempfile

from models.ilif.scripts.colab_durable import (ROOT_FOLDER_ID, DriveStore, build_drive_service,
    child_folder, checkpoint_server, configure_gcloud_python)
from models.ilif.scripts.durable_checkpoints import fingerprint, restore_latest, upload_verified
from models.ilif.scripts.stream_command import run_logged


def connect_drive():
    from google.colab import auth
    import google.auth
    configure_gcloud_python()
    auth.authenticate_user()
    credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
    return build_drive_service(credentials)


def run(repo, python, features_dir, fold, account, stop_after_epoch=1,
        run_name='manifest_v10_seed209', service=None):
    if fold not in range(1, 6) or not account.strip():
        raise ValueError('Choose fold 1..5 and a non-secret account label')
    if service is None:
        service = connect_drive()
    root = service.files().get(fileId=ROOT_FOLDER_ID, fields='id,mimeType').execute()
    if root['mimeType'] != 'application/vnd.google-apps.folder':
        raise ValueError('Expected the current TV2 Drive results folder')
    folder = ROOT_FOLDER_ID
    for name in ('checkpoints', 'ilif', 'manifest', 'fold{}'.format(fold), run_name):
        folder = child_folder(service, folder, name)
    store = DriveStore(service, folder)
    store.receipts()
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / 'probe.bin'
        probe.write_bytes(secrets.token_bytes(128))
        remote = upload_verified(store, probe, 'probe', 0)
        target = Path(tmp) / 'readback.bin'
        store.download(remote['id'], target)
        if fingerprint(probe) != fingerprint(target):
            raise ValueError('Drive readback differs')
        store.delete(remote['id'])
    local_root = Path('/content/ilif_manifest_runs')
    local_root.mkdir(exist_ok=True, parents=True)
    work = Path(tempfile.mkdtemp(prefix='fold{}-'.format(fold), dir=str(local_root)))
    receipt = restore_latest(store, work)
    completed = receipt['epoch'] if receipt else 0
    print('Drive folder: https://drive.google.com/drive/folders/' + folder, flush=True)
    print('Restored epoch:', completed, '| local run:', work, flush=True)
    if completed == 30 or (stop_after_epoch is not None and completed >= stop_after_epoch):
        return dict(durable_epoch=completed, folder_id=folder, local_run=str(work))
    key = secrets.token_hex(32)
    with checkpoint_server(store, work, key) as endpoint:
        command = [str(python), '-u', '-m', 'models.ilif.scripts.run_manifest',
                   '--manifest', str(Path(repo) / 'data/manifest'), '--features-dir', str(features_dir),
                   '--fold', str(fold), '--account', account, '--output-dir', str(work)]
        if receipt:
            command.append('--resume')
        if stop_after_epoch is not None:
            command += ['--stop-after-epoch', str(stop_after_epoch)]
        run_logged(command, work / 'supervisor.log', 'iLIF manifest + verified Drive checkpoints', cwd=str(repo),
                   env_overrides=dict(ILIF_LOCAL_ROOT=str(local_root), ILIF_DURABILITY_URL=endpoint,
                                      ILIF_DURABILITY_KEY=key))
    card = json.loads((work / 'ilif_fold{}.yaml'.format(fold)).read_text())
    return dict(durable_epoch=card['durable_epoch'], folder_id=folder, local_run=str(work))


def run_all(repo, python, features_dir, account, folds=(1, 2, 3, 4, 5),
            check_resume_first=True, run_name='manifest_v10_seed209'):
    """Run sequentially; retrying the notebook restores each fold independently.

    The first fold's one-epoch preflight is followed automatically by a fresh
    Drive restore and continuation. Completed folds use run()'s existing
    verified restore/skip path. Any failure stops the queue before the next fold.
    """
    folds = list(folds)
    if not folds or len(set(folds)) != len(folds) or any(type(k) is not int or k not in range(1, 6) for k in folds):
        raise ValueError('Choose unique folds from 1..5')
    if not account.strip():
        raise ValueError('Provide a non-secret account label')
    service = connect_drive()
    results = []
    for index, fold in enumerate(folds):
        print('=== iLIF fold {} ({}/{}) ==='.format(fold, index + 1, len(folds)), flush=True)
        arguments = dict(repo=repo, python=python, features_dir=features_dir, fold=fold,
                         account=account, run_name=run_name, service=service)
        if index == 0 and check_resume_first:
            result = run(stop_after_epoch=1, **arguments)
            if not 1 <= result['durable_epoch'] <= 30:
                raise RuntimeError('Preflight did not confirm a valid epoch; queue stopped')
            if result['durable_epoch'] < 30:
                print('Preflight confirmed. Restoring from Drive and continuing automatically.', flush=True)
                result = run(stop_after_epoch=None, **arguments)
        else:
            result = run(stop_after_epoch=None, **arguments)
        if result['durable_epoch'] != 30:
            raise RuntimeError('Fold {} is incomplete; queue stopped before the next fold'.format(fold))
        results.append(dict(fold=fold, **result))
        print('Fold {}: 30 epochs confirmed on Drive.'.format(fold), flush=True)
    print('All requested folds completed: ' + ', '.join(map(str, folds)), flush=True)
    return results
