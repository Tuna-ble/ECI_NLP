"""CPU test of adapters/to_predictions.py with synthetic predict_pairs.py output (no checkpoint needed).

1. setting manifest: one row per manifest pair of fold <k> test_docs (ids from from_manifest.load_manifest),
   pred = manifest label -> contract file must have every test pair once and F1 = 1.
2. setting original: rows built from the upstream reader on ESC (XML m_ids, repo direction, both directions
   for the 55 bidirectional pairs) for the test topics 37/41, pred = repo label -> mapped onto the manifest
   pairs of dev_topics; reports how many repo labels disagree with the manifest.
3. llm_subset cut from the fold-1 contract file of test 1.

Usage (repo root; needs bs4, lxml, scikit-learn, tqdm for part 2):
  ESC_DIR=.../annotated_data/v0.9 python models/diffusECI/scripts/test_to_predictions.py \
      --manifest data/checks/manifest_v0.9
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'adapters'))
sys.path.insert(0, str(HERE))

from from_manifest import load_manifest  # noqa: E402
from to_predictions import FIELDS, convert, llm_subset  # noqa: E402


def f1(rows):
    tp = sum(r['gold'] and r['pred'] for r in rows)
    p, g = sum(r['pred'] for r in rows), sum(r['gold'] for r in rows)
    return 2 * tp / (p + g) if p + g else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--fold', type=int, default=1)
    args = ap.parse_args()
    rng = random.Random(0)

    # 1. manifest setting
    folds, _ = load_manifest(args.manifest, args.fold)
    rows = []
    for d in folds['test']:
        for key, rel in d['relations'].items():
            e1, e2 = key.split('-')
            gold = int(rel != 'NoRel')
            if rng.random() < 0.5:   # direction must not matter
                e1, e2 = e2, e1
            rows.append({'doc_id': d['doc_id'], 'e1': e1, 'e2': e2, 'gold': gold, 'pred': gold,
                         'score': round(rng.random(), 3)})
    n_pairs = len(rows)
    pos = next(r for r in rows if r['gold'] == 1)   # same pair again, reverse direction, predicted negative
    rows.append(dict(pos, e1=pos['e2'], e2=pos['e1'], pred=0, score=0.0))
    out, stats = convert(rows, args.manifest, args.fold)
    assert all(tuple(r) == FIELDS for r in out) and len(out) == n_pairs and f1(out) == 1.0
    assert stats['merged_both_directions'] == 1
    assert all(int(r['e1'][1:]) < int(r['e2'][1:]) for r in out)
    print('[1] manifest setting OK:', json.dumps(stats))

    # 3. llm_subset from the fold file
    with open(Path(args.manifest) / 'splits.json', encoding='utf-8') as f:
        sub_fold = json.load(f)['llm_subset']['fold']
    if sub_fold == args.fold:
        sub, s = llm_subset(out, args.manifest)
        print('[3] llm_subset OK:', json.dumps(s))

    # 2. original setting (reproduce): XML m_ids, repo direction
    if not os.environ.get('ESC_DIR'):
        print('[2] skipped: set ESC_DIR to the ESC version of the manifest')
        return
    from check_from_manifest import repo_docs
    docs = repo_docs(os.environ['ESC_DIR'])
    rows = []
    for repo_id, d in docs.items():
        if repo_id.split('/')[0] not in ('37', '41'):
            continue
        for key, rel in d['relations'].items():
            m1, m2 = key.split('-')
            gold = int(rel != 'NoRel')
            rows.append({'doc_id': repo_id, 'e1': m1, 'e2': m2, 'gold': gold, 'pred': gold,
                         'score': round(rng.random(), 3)})
    out, stats = convert(rows, args.manifest, args.fold, cover='dev_topics', esc_dir=os.environ['ESC_DIR'])
    assert all(tuple(r) == FIELDS for r in out)
    print('[2] original setting OK:', json.dumps(stats))
    print(f"    F1 of a predictor equal to the repo labels, scored on manifest labels: {f1(out):.4f}")
    out, _ = convert(rows, args.manifest, args.fold, cover='dev_topics', esc_dir=os.environ['ESC_DIR'], gold='input')
    assert f1(out) == 1.0
    print('    with --gold input: F1 1.0 OK')


if __name__ == '__main__':
    main()
