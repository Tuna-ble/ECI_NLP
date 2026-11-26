"""Validate five fully collected iLIF snapshots and install benchmark deliverables.

CPU/stdlib only. Checks raw probabilities, all pairs/splits/gold, dev/test metrics,
archived contract, source hashes at the actual run commit, and fold-1 subset.
No checkpoint tensors are loaded and no frozen manifest/shared scorer is changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from models.ilif.adapters.merge_labels import evaluate as raw_evaluate
from models.ilif.adapters.to_predictions import convert, read_jsonl, subset
from models.ilif.scripts.durable_checkpoints import fingerprint
from eval.eval import evaluate as contract_evaluate
from eval.validate_predictions import Manifest, validate_file


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def verify_sources(repo, card):
    commit = card['repo_commit']
    require(bool(re.fullmatch('[0-9a-f]{40}', commit)), 'Expected a full recorded Git commit')
    for name, digest in card['identity']['source_sha256'].items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts, 'Unsafe source path')
        source = subprocess.check_output(['git', 'show', commit + ':' + name], cwd=str(repo), stderr=subprocess.PIPE)
        require(hashlib.sha256(source).hexdigest() == digest, 'Recorded source differs at run commit: ' + name)
    session = (card.get('sessions') or [{}])[-1]
    if session.get('continuation_adapter_sha256'):
        source = subprocess.check_output(['git', 'show', commit + ':models/ilif/scripts/resume_colab_on_kaggle.py'],
                                         cwd=str(repo), stderr=subprocess.PIPE)
        require(hashlib.sha256(source).hexdigest() == session['continuation_adapter_sha256'],
                'Final-session continuation adapter differs at run commit')


def verify_fold(source, repo, fold, prediction_dir):
    source, repo = Path(source), Path(repo)
    manifest_dir = repo / 'data/manifest'
    verification, receipt = read(source / 'verified_snapshot.json'), read(source / 'receipt.json')
    card = read(source / 'ilif_fold{}.yaml'.format(fold))
    require(verification['fold'] == fold and receipt['epoch'] == card['completed_epoch'] == card['epochs'] == 30,
            'Expected a completed 30-epoch fold')
    require(card['status'] == 'completed' and card['fold'] == fold and card['seed'] == 209
            and card['model'] == 'ilif' and card['setting'] == 'manifest' and card['data'] == 'esc_v1.5', 'Run configuration mismatch')
    require(all(card['identity'][k] == value for k, value in [('fold', fold), ('seed', 209), ('epochs', 30)]),
            'Checkpoint/run-card configuration mismatch')
    require(receipt['run_card'] == card, 'Receipt/card mismatch')
    require(receipt['schema'] == 1 and receipt['folder_id'] == verification['folder_id'], 'Receipt folder/schema mismatch')
    require(verification['snapshot'] == receipt['snapshot'], 'Snapshot identity mismatch')
    require(verification['verified_fingerprint'] == {k: receipt['snapshot'][k] for k in ('sha256', 'md5Checksum', 'size')},
            'Snapshot did not pass full archive verification')
    require(fingerprint(source / 'receipt.json') == verification['receipt_fingerprint'], 'Collected receipt changed')
    required = {'ilif_fold{}.yaml'.format(fold), 'fold{}.jsonl'.format(fold), 'test_best.jsonl',
                'dev_best.jsonl', 'metrics_best.json', 'split_documents.json', 'evaluation.json', 'run.log'}
    if fold == 1:
        required.add('llm_subset.jsonl')
    require(required.issubset(verification['artifacts']), 'Required results lack artifact hashes')
    for name, expected in verification['artifacts'].items():
        require(Path(name).name == name, 'Unsafe artifact path')
        path = source / name
        require(path.stat().st_size == expected['size'] and fingerprint(path)['sha256'] == expected['sha256'],
                'Collected artifact changed: ' + name)
    provenance = card['identity']['provenance']
    for name, digest in provenance['manifest_sha256'].items():
        require(hashlib.sha256((manifest_dir / name).read_bytes()).hexdigest() == digest, 'Manifest differs: ' + name)
    documents = read_jsonl(manifest_dir / 'documents.jsonl')
    mapping = {d['doc_id']: dict(doc_id=d['doc_id'], events=[e['event_id'] for e in d['events']]) for d in documents}
    map_bytes = (json.dumps(mapping, ensure_ascii=False, indent=2) + '\n').encode()
    require(hashlib.sha256(map_bytes).hexdigest() == provenance['event_map_sha256'], 'Event/node map mismatch')
    splits = read(manifest_dir / 'splits.json')
    spec = next(s for s in splits['folds'] if s['fold'] == fold)
    expected_ids = dict(train=spec['train_docs'], test=spec['test_docs'],
                        dev=[d['doc_id'] for d in documents if str(d['topic']) in set(map(str, splits['dev_topics']))])
    require(read(source / 'split_documents.json') == expected_ids == card['identity']['splits'], 'Frozen split mismatch')
    verify_sources(repo, card)
    raw_test, raw_dev = read_jsonl(source / 'test_best.jsonl'), read_jsonl(source / 'dev_best.jsonl')
    for rows in (raw_test, raw_dev):
        require(bool(rows) and {r['epoch'] for r in rows} == {card['best_epoch']}, 'Predictions are not from best epoch')
        require(all(type(r['gold']) is int and r['gold'] in (0, 1) for r in rows), 'Expected binary manifest gold')
        require(all(len(r.get('probabilities', [])) == 2 for r in rows), 'Expected binary class probabilities')
        require(all(r['pred'] == max(range(2), key=lambda i: r['probabilities'][i]) for r in rows), 'Predicted class/probability mismatch')
    contract, stats = convert(raw_test, manifest_dir, fold, mapping, expected_ids['test'])
    convert(raw_dev, manifest_dir, fold, mapping, expected_ids['dev'])  # full dev coverage and gold
    require(contract == read_jsonl(source / 'fold{}.jsonl'.format(fold)), 'Archived contract differs from raw predictions')
    require(all(r['score'] is not None for r in contract), 'Benchmark score must contain causal probability')
    metrics = read(source / 'metrics_best.json')
    require(metrics['epoch'] == card['best_epoch'] and metrics['dev'] == raw_evaluate(raw_dev), 'Best dev metric mismatch')
    require(card['best_dev_f1'] == metrics['dev']['all']['existence']['f1'], 'Best-dev run-card mismatch')
    require(card['results']['test'] == raw_evaluate(raw_test), 'Raw test run-card metric mismatch')
    prediction_dir.mkdir(parents=True, exist_ok=True)
    target = prediction_dir / 'fold{}.jsonl'.format(fold)
    target.write_bytes((source / target.name).read_bytes())
    validation = validate_file(str(target), Manifest(str(manifest_dir)), model='ilif', split=fold)
    require(validation.n_errors == validation.n_warnings == 0, 'Shared validator reported errors/warnings')
    measured = contract_evaluate(str(prediction_dir), str(manifest_dir), [fold])
    require(measured == read(source / 'evaluation.json'), 'Shared evaluation differs from archive')
    for group in ('intra', 'inter', 'all'):
        counts = measured['micro'][group]
        raw = card['results']['test'][group]['existence']
        require(all(counts[k] == raw[k] for k in ('tp', 'fp', 'fn')), 'Raw/shared confusion counts differ')
    if fold == 1:
        expected_subset = subset(contract, manifest_dir)
        require(read_jsonl(source / 'llm_subset.jsonl') == expected_subset, 'llm_subset differs from fold 1')
        (prediction_dir / 'llm_subset.jsonl').write_bytes((source / 'llm_subset.jsonl').read_bytes())
    return dict(card=card, verification=verification, evaluation=measured)


def install(source_root, repo):
    source_root, repo = Path(source_root), Path(repo)
    with tempfile.TemporaryDirectory(prefix='ilif-import-') as tmp:
        predictions = Path(tmp) / 'ilif'
        records = [verify_fold(source_root / 'fold{}'.format(fold), repo, fold, predictions) for fold in range(1, 6)]
        preprocessing = read(repo / 'runs/evidence/ilif_manifest_preflight/v15_preprocessing.json')['provenance']
        stable = {k: v for k, v in preprocessing.items() if k != 'features_sha256'}
        require(all(r['card']['identity']['provenance'] == stable for r in records),
                'Run inputs differ from the independently checked v1.5 preprocessing')
        aggregate = contract_evaluate(str(predictions), str(repo / 'data/manifest'), [1, 2, 3, 4, 5])
        subset_result = contract_evaluate(str(predictions), str(repo / 'data/manifest'), ['llm_subset'])
        require(aggregate['n_missing_total'] == subset_result['n_missing_total'] == 0, 'Missing predictions')
        report = validate_file(str(predictions / 'llm_subset.jsonl'), Manifest(str(repo / 'data/manifest')), model='ilif', split='llm_subset')
        require(report.n_errors == report.n_warnings == 0, 'Subset validation failed')
        # Nothing is installed until all five folds pass. Existing raw evidence
        # must agree byte-for-byte when this command is repeated.
        for fold in range(1, 6):
            target = repo / 'runs/evidence/ilif_manifest' / 'fold{}'.format(fold)
            for item in (source_root / 'fold{}'.format(fold)).iterdir():
                require(item.is_file() and not item.is_symlink(), 'Unexpected collected artifact')
                if (target / item.name).exists():
                    require((target / item.name).read_bytes() == item.read_bytes(), 'Refusing to overwrite different historical evidence')
        for fold, result in enumerate(records, 1):
            source = source_root / 'fold{}'.format(fold)
            target = repo / 'runs/evidence/ilif_manifest' / source.name
            target.mkdir(parents=True, exist_ok=True)
            for item in source.iterdir():
                shutil.copyfile(str(item), str(target / item.name))
            card = dict(result['card'])
            v = result['verification']
            card['runtime_paths'] = {k: card[k] for k in ('checkpoint', 'best_checkpoint', 'log')}
            card['checkpoint'] = 'https://drive.google.com/file/d/{}/view'.format(v['snapshot']['id'])
            card['checkpoint_member'] = 'last.pt'
            card['best_checkpoint_member'] = Path(card['best_checkpoint']).name
            card['best_checkpoint'] = card['checkpoint']
            card['log'] = str((target / 'run.log').relative_to(repo))
            card['drive_run_folder'] = 'https://drive.google.com/drive/folders/' + v['folder_id']
            card['durable_epoch'], card['durable_receipt'] = 30, v['receipt_id']
            card['verification'] = str((target / 'verified_snapshot.json').relative_to(repo))
            write(repo / 'runs/ilif_fold{}.yaml'.format(fold), card)
        destination = repo / 'predictions/ilif'
        destination.mkdir(parents=True, exist_ok=True)
        for item in predictions.iterdir():
            shutil.copyfile(str(item), str(destination / item.name))
        write(repo / 'report/tables/ilif_manifest.json', aggregate)
        write(repo / 'report/tables/ilif_manifest_llm_subset.json', subset_result)
    return aggregate, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    aggregate, _ = install(args.input_dir, repo)
    print(json.dumps(aggregate['micro'], indent=2))


if __name__ == '__main__':
    main()
