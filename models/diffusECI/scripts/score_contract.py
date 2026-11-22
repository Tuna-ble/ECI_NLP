"""P / R / F1 of the causal class on prediction-contract files (docs/contracts.md section 4).

Interim scorer, kept only for the reproduce (setting original): eval/eval.py is the shared scorer and takes gold from
the manifest on the test_docs of a manifest fold, so it cannot score the reproduce files (topics 37/41 or the KFold dev
docs, repo labels via --gold input). predict_fold.sh scores manifest runs with `python -m eval.eval`.
One unit = one unordered manifest pair (both directions of upstream already merged by adapters/to_predictions.py),
no smoothing, split by pair_type; on a manifest fold file it gives the same P/R/F1 as eval.py.

Usage (any Python 3.7+, standard library only):
  python models/diffusECI/scripts/score_contract.py <contract.jsonl> [more ...] [--json out.json]
"""
import argparse
import json


def prf(rows):
    tp = sum(1 for r in rows if r['gold'] == 1 and r['pred'] == 1)
    n_pred = sum(r['pred'] for r in rows)
    n_gold = sum(r['gold'] for r in rows)
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {'p': round(p, 4), 'r': round(r, 4), 'f1': round(f1, 4),
            'tp': tp, 'n_pred': n_pred, 'n_gold': n_gold, 'n': len(rows)}


def score(path):
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out = {'file': path, 'model': sorted({r['model'] for r in rows}), 'fold': sorted({r['fold'] for r in rows}),
           'docs': len({r['doc_id'] for r in rows}), 'all': prf(rows)}
    for t in ('intra', 'inter'):
        out[t] = prf([r for r in rows if r['pair_type'] == t])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('files', nargs='+')
    ap.add_argument('--json', default=None, help='also write the scores to this file')
    args = ap.parse_args()
    results = [score(p) for p in args.files]
    for s in results:
        print(f"{s['file']}  (model {','.join(s['model'])}, fold {s['fold']}, {s['docs']} docs)")
        print('  %-5s %7s %7s %7s %8s %7s %7s' % ('', 'P', 'R', 'F1', 'pairs', 'gold', 'pred'))
        for k in ('intra', 'inter', 'all'):
            m = s[k]
            print('  %-5s %7.4f %7.4f %7.4f %8d %7d %7d' % (k, m['p'], m['r'], m['f1'], m['n'], m['n_gold'], m['n_pred']))
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(results if len(results) > 1 else results[0], f, indent=1)


if __name__ == '__main__':
    main()
