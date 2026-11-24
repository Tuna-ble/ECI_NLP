"""Colab supervisor for manifest folds, using the TV2 Drive root."""
import json
import os
from pathlib import Path
import secrets
import tempfile

from models.ilif.scripts.colab_durable import (ROOT_FOLDER_ID, DriveStore, build_drive_service,
    child_folder, checkpoint_server, configure_gcloud_python)
from models.ilif.scripts.durable_checkpoints import fingerprint, restore_latest, upload_verified, read_receipt
from models.ilif.scripts.stream_command import run_logged

LOCAL_ROOT = Path('/content/ilif_manifest_runs')


def connect_drive():
    from google.colab import auth
    import google.auth
    configure_gcloud_python()
    auth.authenticate_user()
    credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
    return build_drive_service(credentials)


def reuse_verified_restore(store, local_root, directory, fold):
    """Reuse an explicitly selected, already verified restore in this runtime.

    The user supplies the directory printed by an earlier successful restore.
    Recheck its card against the current confirmed receipt, without downloading
    the large archive again. The worker still checks checkpoint identity.
    """
    directory = Path(directory)
    if directory.is_symlink() or local_root.resolve() not in directory.resolve().parents:
        raise ValueError('Use the local run path printed by this supervisor')
    card = json.loads((directory / 'ilif_fold{}.yaml'.format(fold)).read_text())
    if card.get('fold') != fold or card.get('setting') != 'manifest':
        raise ValueError('Local restore belongs to a different fold/setting')
    records = sorted(store.receipts(), key=lambda r: int(r['appProperties']['ilif_epoch']), reverse=True)
    if not records:
        raise ValueError('Local restore has no confirmed Drive receipt')
    with tempfile.TemporaryDirectory() as tmp:
        receipt = read_receipt(store, records[0], Path(tmp))
    if receipt['epoch'] != card.get('completed_epoch'):
        raise ValueError('Local restore is not the latest confirmed epoch; restore from Drive')
    comparable = lambda c: {k:v for k,v in c.items() if k not in ('durable_epoch', 'durable_receipt')}
    if comparable(card) != comparable(receipt['run_card']):
        raise ValueError('Local card differs from the confirmed Drive receipt')
    for name in ('last.pt', Path(card['best_checkpoint']).name, 'dev_best.jsonl', 'metrics_best.json', 'split_documents.json'):
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError('Incomplete local restore: ' + name)
    print('Reusing the previously verified local restore; no snapshot re-download.', flush=True)
    return directory.resolve(), receipt


def run(repo, python, features_dir, fold, account, stop_after_epoch=1,
        run_name='manifest_v10_seed209', service=None, continue_after_preflight=False,
        verified_local_run=None, local_root=None,
        worker_module='models.ilif.scripts.run_manifest', require_checkpoint=False, store_factory=None):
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
    store = (DriveStore if store_factory is None else store_factory)(service, folder)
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
    local_root = LOCAL_ROOT if local_root is None else Path(local_root)
    local_root.mkdir(exist_ok=True, parents=True)
    if verified_local_run is not None:
        work, receipt = reuse_verified_restore(store, local_root, verified_local_run, fold)
    else:
        work = Path(tempfile.mkdtemp(prefix='fold{}-'.format(fold), dir=str(local_root)))
        receipt = restore_latest(store, work)
    if receipt is None and require_checkpoint:
        raise RuntimeError('No verified checkpoint restored; refusing to restart this fold at epoch zero')
    completed = receipt['epoch'] if receipt else 0
    print('Drive folder: https://drive.google.com/drive/folders/' + folder, flush=True)
    print('Restored epoch:', completed, '| local run:', work, flush=True)
    if completed == 30 or (not continue_after_preflight and stop_after_epoch is not None and completed >= stop_after_epoch):
        return dict(durable_epoch=completed, folder_id=folder, local_run=str(work))
    if continue_after_preflight and stop_after_epoch is not None and completed >= stop_after_epoch:
        stop_after_epoch = None
    key = secrets.token_hex(32)
    with checkpoint_server(store, work, key) as endpoint:
        command = [str(python), '-u', '-m', worker_module,
                   '--manifest', str(Path(repo) / 'data/manifest'), '--features-dir', str(features_dir),
                   '--fold', str(fold), '--account', account, '--output-dir', str(work)]
        if receipt:
            command.append('--resume')
        if stop_after_epoch is not None:
            command += ['--stop-after-epoch', str(stop_after_epoch)]
        run_logged(command, work / 'supervisor.log', 'iLIF manifest + verified Drive checkpoints', cwd=str(repo),
                   env_overrides=dict(ILIF_LOCAL_ROOT=str(local_root), ILIF_DURABILITY_URL=endpoint,
                                      ILIF_DURABILITY_KEY=key))
        if continue_after_preflight and stop_after_epoch is not None:
            card = json.loads((work / 'ilif_fold{}.yaml'.format(fold)).read_text())
            if card.get('durable_epoch') != stop_after_epoch:
                raise RuntimeError('Preflight did not confirm its epoch; queue stopped')
            print('Preflight confirmed. Continuing from the same verified local checkpoint.', flush=True)
            command = command[:command.index('--stop-after-epoch')]
            if '--resume' not in command:
                command.append('--resume')
            run_logged(command, work / 'supervisor.log', 'iLIF automatic continuation (no second download)', cwd=str(repo),
                       env_overrides=dict(ILIF_LOCAL_ROOT=str(local_root), ILIF_DURABILITY_URL=endpoint,
                                          ILIF_DURABILITY_KEY=key))
    card = json.loads((work / 'ilif_fold{}.yaml'.format(fold)).read_text())
    return dict(durable_epoch=card['durable_epoch'], folder_id=folder, local_run=str(work))


def run_all(repo, python, features_dir, account, folds=(1, 2, 3, 4, 5),
            check_resume_first=True, run_name='manifest_v10_seed209', verified_local_runs=None,
            service=None, local_root=None, worker_module='models.ilif.scripts.run_manifest',
            require_first_checkpoint=False, store_factory=None):
    """Run sequentially; retrying the notebook restores each fold independently.

    The first fold's one-epoch preflight is followed automatically by continuation
    in the same verified local staging directory. Completed folds use run()'s existing
    verified restore/skip path. Any failure stops the queue before the next fold.
    """
    folds = list(folds)
    if not folds or len(set(folds)) != len(folds) or any(type(k) is not int or k not in range(1, 6) for k in folds):
        raise ValueError('Choose unique folds from 1..5')
    if not account.strip():
        raise ValueError('Provide a non-secret account label')
    verified_local_runs = verified_local_runs or {}
    if set(verified_local_runs) - set(folds):
        raise ValueError('Local restore paths must belong to the requested folds')
    if service is None:
        service = connect_drive()
    results = []
    for index, fold in enumerate(folds):
        print('=== iLIF fold {} ({}/{}) ==='.format(fold, index + 1, len(folds)), flush=True)
        arguments = dict(repo=repo, python=python, features_dir=features_dir, fold=fold,
                         account=account, run_name=run_name, service=service)
        if local_root is not None:
            arguments['local_root'] = local_root
        if worker_module != 'models.ilif.scripts.run_manifest':
            arguments['worker_module'] = worker_module
        if index == 0 and require_first_checkpoint:
            arguments['require_checkpoint'] = True
        if store_factory is not None:
            arguments['store_factory'] = store_factory
        if fold in verified_local_runs:
            arguments['verified_local_run'] = verified_local_runs[fold]
        if index == 0 and check_resume_first:
            result = run(stop_after_epoch=1, continue_after_preflight=True, **arguments)
        else:
            result = run(stop_after_epoch=None, **arguments)
        if result['durable_epoch'] != 30:
            raise RuntimeError('Fold {} is incomplete; queue stopped before the next fold'.format(fold))
        results.append(dict(fold=fold, **result))
        print('Fold {}: 30 epochs confirmed on Drive.'.format(fold), flush=True)
    print('All requested folds completed: ' + ', '.join(map(str, folds)), flush=True)
    return results
