"""Score a completed raw iLIF run on CPU; never selects a checkpoint using test F1."""
import argparse
import hashlib
import json
from pathlib import Path

from models.ilif.adapters.merge_labels import evaluate


def score_run(directory, allow_partial=False):
    cards = list(directory.glob('ilif_repro_fold*.yaml'))
    if len(cards) != 1:
        raise ValueError('Expected exactly one JSON-format iLIF run card')
    card = json.loads(cards[0].read_text())
    complete = card.get('status') == 'completed' and card.get('completed_epoch') == card.get('epochs')
    if not complete and not allow_partial:
        raise ValueError('Run is incomplete; use --allow-partial only for a progress check')
    path = directory / 'test_best.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty predictions')
    if card.get('data_variant') == 'exist' and any(
            type(r.get(k)) is not int or r[k] not in (0, 1)
            for r in rows for k in ('gold', 'pred')):
        raise ValueError('Author exist run must contain binary gold/pred only')
    seen = set()
    for row in rows:
        if row['epoch'] != card['best_epoch'] or row['fold'] != card['fold'] or row['model'] != 'ilif':
            raise ValueError('Mixed epoch/fold/model in predictions')
        if row['pair_type'] not in ('intra', 'inter'):
            raise ValueError('Invalid pair_type')
        if row['node1'] == row['node2']:
            raise ValueError('Self pair')
        key = (row['doc_id'], *sorted((row['node1'], row['node2'])))
        if key in seen:
            raise ValueError('Duplicate unordered pair')
        seen.add(key)
    split = json.loads((directory / 'split_documents.json').read_text())
    if {row['doc_id'] for row in rows} != set(split['test']):
        raise ValueError('Prediction documents do not match original test split')
    if set(split['test']) & (set(split['train']) | set(split['dev'])):
        raise ValueError('Test overlaps train/dev')
    metrics = evaluate(rows)
    recorded = json.loads((directory / 'metrics_best.json').read_text())
    if recorded['epoch'] != card['best_epoch'] or recorded['test'] != metrics:
        raise ValueError('Recomputed metrics do not match recorded best epoch')
    for key, field in (('precision', 'p'), ('recall', 'r'), ('f1', 'f1')):
        if abs(metrics['all']['upstream_direction_sensitive'][key] - recorded['upstream_test'][field]) > 1e-8:
            raise ValueError('Recomputed direction-sensitive score differs from upstream')
    return dict(model='ilif', data=card['data'], setting=card['setting'], fold=card['fold'],
                status=card['status'], complete=complete, best_epoch=card['best_epoch'],
                completed_epoch=card['completed_epoch'], epochs=card['epochs'],
                predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                run_card_sha256=hashlib.sha256(cards[0].read_bytes()).hexdigest(),
                documents=len(split['test']), metrics=metrics,
                selection='Original upstream dev F1, not test F1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    result = score_run(args.run_dir, args.allow_partial)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print('Status: {} | best epoch: {}'.format(result['status'], result['best_epoch']))
    print('F1 (%): scope / existence / upstream direction-sensitive')
    for scope in ('intra', 'inter', 'all'):
        metric = result['metrics'][scope]
        print('{} / {:.4f} / {:.4f}'.format(scope, 100 * metric['existence']['f1'],
                                          100 * metric['upstream_direction_sensitive']['f1']))


if __name__ == '__main__':
    main()
