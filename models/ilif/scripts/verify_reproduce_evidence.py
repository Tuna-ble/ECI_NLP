"""Verify a downloaded, extracted iLIF run against its receipt and pinned pickles.

This CPU audit does not deserialize model checkpoints or change training source.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from models.ilif.scripts.inspect_pickles import MetadataUnpickler
from models.ilif.scripts.prepare_data import variant_hashes
from models.ilif.scripts.score_reproduce import score_run
from models.ilif.adapters.merge_labels import evaluate


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(directory, receipt_path, archive_path, pickle_dir):
    import numpy as np

    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if (archive_path.stat().st_size != int(receipt['snapshot']['size']) or
            sha256(archive_path) != receipt['snapshot']['sha256']):
        raise ValueError('Archive does not match confirmed snapshot')
    card = json.loads((directory / 'ilif_repro_fold1.yaml').read_text(encoding='utf-8'))
    if card != receipt['run_card'] or receipt['epoch'] != 30:
        raise ValueError('Run card differs from receipt or epoch is not 30')
    if card['fold'] != 1 or card['seed'] != 209 or card['epochs'] != 30:
        raise ValueError('Unexpected fold/seed/epoch protocol')
    root = Path(__file__).resolve().parents[3]
    for name, expected in card['source_sha256'].items():
        if sha256(root / name) != expected:
            raise ValueError('Training source mismatch: ' + name)
    hashes = variant_hashes(card.get('data_variant', 'default'))
    classes = 2 if card.get('data_variant') == 'exist' else 3
    pools = {}
    for split in ('train', 'dev'):
        name = 'EventStoryLine_bert_intra_and_inter_' + split + '_features.pkl'
        path = pickle_dir / name
        if sha256(path) != hashes[name] or hashes[name] != card['data_sha256'][split]:
            raise ValueError('Pickle hash mismatch: ' + name)
        with path.open('rb') as handle:
            pools[split] = MetadataUnpickler(handle).load()
    split = json.loads((directory / 'split_documents.json').read_text(encoding='utf-8'))
    pool = pools['train']
    indices = np.arange(len(pool))
    np.random.RandomState(card['seed']).shuffle(indices)
    # sklearn KFold: first fold gets ceil(n / 5) shuffled indices, in index order.
    test_indices = sorted(int(i) for i in indices[:(len(pool) + 4) // 5])
    train_indices = sorted(set(range(len(pool))) - set(test_indices))
    expected_split = dict(train=[str(pool[i].doc_id) for i in train_indices],
                          test=[str(pool[i].doc_id) for i in test_indices],
                          dev=[str(d.doc_id) for d in pools['dev']],
                          train_indices=train_indices, test_indices=test_indices)
    if split != expected_split:
        raise ValueError('Split does not match original seed-209 KFold')
    expected = {}
    for i in test_indices:
        doc = pool[i]
        for pair, gold, kind in zip(doc.event_pairs, doc.target, doc.rel_type):
            key = (str(doc.doc_id), int(pair[0]), int(pair[1]))
            if key in expected:
                raise ValueError('Duplicate pickle candidate')
            expected[key] = (int(gold), 'inter' if kind else 'intra')
    confusion = Counter()
    for epoch in range(1, 31):
        path = directory / ('test_epoch{}.jsonl'.format(epoch))
        seen = set()
        rows = []
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = (row['doc_id'], row['node1'], row['node2'])
            if key in seen or expected.get(key) != (row['gold'], row['pair_type']):
                raise ValueError('Candidate/gold mismatch at epoch {}'.format(epoch))
            if row['epoch'] != epoch or row['fold'] != 1 or row['model'] != 'ilif':
                raise ValueError('Prediction identity mismatch')
            if type(row['pred']) is not int or row['pred'] not in range(classes):
                raise ValueError('Invalid raw prediction')
            seen.add(key)
            rows.append(row)
            if epoch == card['best_epoch']:
                confusion[(row['gold'], row['pred'])] += 1
        recorded_epoch = json.loads((directory / ('epoch{}.metrics.json'.format(epoch))).read_text())
        if evaluate(rows) != recorded_epoch['test']:
            raise ValueError('Recomputed epoch metrics mismatch at epoch {}'.format(epoch))
        if seen != set(expected):
            raise ValueError('Incomplete test coverage at epoch {}'.format(epoch))
    if sha256(directory / 'test_best.jsonl') != sha256(
            directory / ('test_epoch{}.jsonl'.format(card['best_epoch']))):
        raise ValueError('Best predictions are not from recorded best epoch')
    epoch_metrics = [json.loads((directory / ('epoch{}.metrics.json'.format(i))).read_text(
        encoding='utf-8')) for i in range(1, 31)]
    best = max(range(30), key=lambda i: (epoch_metrics[i]['upstream_valid'][3], i)) + 1
    if best != card['best_epoch']:
        raise ValueError('Best checkpoint was not selected by dev F1 (ties latest)')
    for metric in epoch_metrics:
        # The main scorer checks the best epoch against both recorded metrics.
        if metric['test']['all']['pairs'] != len(expected):
            raise ValueError('Epoch metric candidate count mismatch')
    score = score_run(directory)
    if receipt['metrics_best'] != json.loads((directory / 'metrics_best.json').read_text(encoding='utf-8')):
        raise ValueError('Receipt metrics differ from snapshot')
    return dict(score=score, checks=dict(archive_sha256=receipt['snapshot']['sha256'],
                archive_bytes=archive_path.stat().st_size, source_files=len(card['source_sha256']),
                pinned_pickles=2, epochs_candidate_gold_verified=30, epochs_metrics_recomputed=30,
                test_pairs=len(expected), split_documents={k: len(split[k]) for k in ('train', 'dev', 'test')},
                best_selected_by_dev=best),
                confusion_gold_rows_pred_columns=[[confusion[(g, p)] for p in range(classes)] for g in range(classes)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--pickle-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.run_dir, args.receipt, args.archive, args.pickle_dir)
    with args.output.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['checks'], indent=2))


if __name__ == '__main__':
    main()
