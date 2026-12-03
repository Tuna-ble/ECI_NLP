"""Sequential original-author fold queue on Kaggle, with verified Drive resume."""
import json
from pathlib import Path
import shutil

from models.ilif.scripts.colab_durable import run as run_durable
from models.ilif.scripts.cross_client_drive import CrossClientDriveStore
from models.ilif.scripts.kaggle_manifest import connect_drive
from models.ilif.scripts.stream_command import run_logged


def export_fold(work, destination, fold, variant):
    """Retain raw card for scoring, plus the requested handoff filename."""
    work, destination = Path(work), Path(destination)
    score = json.loads((work / 'existence_verified.json').read_text())
    if not score['complete'] or score['fold'] != fold:
        raise ValueError('Refusing to export an incomplete or wrong fold')
    if variant == 'exist':
        for metric in score['metrics'].values():
            if metric['existence'] != metric['upstream_direction_sensitive']:
                raise ValueError('Binary existence/upstream mismatch; report to TV4')
    raw_name = 'ilif_repro_fold{}.yaml'.format(fold)
    card = json.loads((work / raw_name).read_text())
    if card.get('data_variant', 'default') != variant:
        raise ValueError('Wrong data variant in result card')
    if card['hyperparameters']['no_of_classes'] != (2 if variant == 'exist' else 3):
        raise ValueError('Unexpected number of classes')
    destination.mkdir(parents=True, exist_ok=True)
    for name in (raw_name, 'split_documents.json', 'metrics_best.json',
                 'test_best.jsonl', 'existence_verified.json', 'run.log', 'preflight.json'):
        source = work / name
        if source.exists():
            shutil.copy2(source, destination / name)
    epochs = []
    for epoch in range(1, 31):
        source = work / 'epoch{}.metrics.json'.format(epoch)
        value = json.loads(source.read_text())
        epochs.append(dict(value, epoch=epoch))
        shutil.copy2(source, destination / source.name)
    (destination / 'epoch_metrics.json').write_text(json.dumps(epochs, indent=2) + '\n')
    if variant == 'exist':
        shutil.copy2(work / raw_name, destination / 'ilif_repro_exist_fold{}.yaml'.format(fold))
    return score


def run_all(repo, python, default_data_dir, exist_data_dir=None, variant='exist',
            folds=(2, 3, 4, 5), service=None, working_root='/kaggle/working'):
    folds = list(folds)
    if variant not in ('default', 'exist') or not folds or len(set(folds)) != len(folds):
        raise ValueError('Choose a data variant and unique folds')
    if any(type(k) is not int or k not in range(2, 6) for k in folds):
        raise ValueError('This continuation queue runs folds 2..5')
    if variant == 'exist' and exist_data_dir is None:
        raise ValueError('Author exist/ data directory is required')
    if service is None:
        service = connect_drive()
    local_root = Path(working_root) / 'ilif_reproduce_runs' / variant
    exports = Path(working_root) / 'ilif_reproduce_results' / variant
    results = []
    for fold in folds:
        run_name = 'repro_{}_fold{}_seed209'.format('exist' if variant == 'exist' else 'direction', fold)
        print('=== {} fold {}: 30 epochs, no epoch-1 pause ==='.format(variant, fold), flush=True)
        result = run_durable(
            repo=repo, python=python,
            data_dir=exist_data_dir if variant == 'exist' else default_data_dir,
            default_data_dir=default_data_dir, data_variant=variant, fold=fold,
            service=service, store_factory=CrossClientDriveStore,
            local_root=local_root, run_name=run_name,
            stop_after_epoch=None, timeout_seconds=3 * 60 * 60)
        if result['durable_epoch'] != 30:
            raise ValueError('Fold has not reached confirmed epoch 30')
        work = Path(result['local_run'])
        run_logged([str(python), '-u', '-m', 'models.ilif.scripts.score_reproduce', str(work),
                    '--output', str(work / 'existence_verified.json')],
                   work / 'scoring.log', 'Independent score fold {}'.format(fold), cwd=str(repo))
        stem = 'ilif_repro_{}fold{}'.format('exist_' if variant == 'exist' else '', fold)
        destination = exports / 'runs/evidence' / stem
        score = export_fold(work, destination, fold, variant)
        handoff = 'ilif_repro_{}fold{}.yaml'.format('exist_' if variant == 'exist' else '', fold)
        shutil.copy2(destination / handoff, exports / 'runs' / handoff)
        record = dict(result, fold=fold, data_variant=variant, export_dir=str(destination), score=score)
        (destination / 'drive_result.json').write_text(json.dumps(record, indent=2) + '\n')
        results.append(record)
        print('Fold {} complete; Drive https://drive.google.com/drive/folders/{}'.format(fold, result['folder_id']), flush=True)
    return results
