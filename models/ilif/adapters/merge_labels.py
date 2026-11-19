"""Evaluate raw three-class iLIF JSONL predictions using independent existence labels."""
import argparse
import json
from pathlib import Path


def evaluate(rows):
    result = {}
    for scope in ('intra', 'inter', 'all'):
        selected = [r for r in rows if scope == 'all' or r['pair_type'] == scope]
        metrics = {}
        for mode in ('existence', 'upstream_direction_sensitive'):
            tp = fp = fn = 0
            for row in selected:
                g, p = row['gold'], row['pred']
                if type(g) is not int or type(p) is not int or g not in (0, 1, 2) or p not in (0, 1, 2):
                    raise ValueError('gold and pred must be raw integer classes 0/1/2')
                gb = g != 0
                pb = p != 0 if mode == 'existence' else (p == g if gb else p != 0)
                tp += int(gb and pb)
                fp += int(not gb and pb)
                fn += int(gb and not pb)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            metrics[mode] = dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                                 f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        result[scope] = dict(pairs=len(selected), **metrics)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
    if not rows or any(r['pair_type'] not in ('intra', 'inter') for r in rows):
        raise ValueError('Expected nonempty predictions with intra/inter pair_type')
    args.output.write_text(json.dumps(evaluate(rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
