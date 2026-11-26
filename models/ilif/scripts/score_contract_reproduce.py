"""Validate reproduction against independently exported pickle labels, then score.

Frozen files and shared eval code are never edited. A temporary manifest uses
the recorded original test documents and labels from the checked W2 pair export.
The report also shows frozen-manifest gold scores separately, never as reproduce.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from eval import eval as evaluator
from eval.validate_predictions import Manifest, validate_file
from models.ilif.adapters.to_predictions import read_jsonl, write_jsonl


def score(predictions, manifest, original_pairs, split_documents, fold=1):
    manifest = Path(manifest)
    docs = read_jsonl(manifest / 'documents.jsonl')
    spans = {d['doc_id']: {(e['sent_id'], e['token_start'], e['token_end']): e['event_id']
                          for e in d['events']} for d in docs}
    split = json.loads(Path(split_documents).read_text())
    expected_docs = {d if d in spans else d + 'ecbplus' for d in split['test']}
    if any(expected_docs & {d if d in spans else d + 'ecbplus' for d in split[name]} for name in ('train', 'dev')):
        raise ValueError('Original split overlaps')
    labels = {}
    export_docs = set()
    for row in read_jsonl(original_pairs):
        if row['split'] != 'test' or row['fold'] != fold:
            continue
        export_docs.add(row['doc_id'])
        events = sorted((spans[row['doc_id']][tuple(row[k + '_span'])] for k in ('e1', 'e2')),
                        key=lambda e: int(e[1:]))
        key = (row['doc_id'], *events)
        if key in labels:
            raise ValueError('Duplicate pair in independent label export')
        labels[key] = row['label']
    if export_docs != expected_docs:
        raise ValueError('Independent pair export differs from recorded original split')
    frozen = read_jsonl(manifest / 'pairs.jsonl')
    expected_pairs = {(p['doc_id'], p['e1'], p['e2']) for p in frozen if p['doc_id'] in expected_docs}
    if set(labels) != expected_pairs:
        raise ValueError('Original candidate set differs from manifest')
    rows = read_jsonl(predictions)
    result = {}
    with tempfile.TemporaryDirectory(prefix='ilif-repro-eval-') as directory:
        directory = Path(directory)
        man = directory / 'manifest'
        shutil.copytree(manifest, man)
        splits = json.loads((man / 'splits.json').read_text())
        next(f for f in splits['folds'] if f['fold'] == fold)['test_docs'] = sorted(expected_docs)
        (man / 'splits.json').write_text(json.dumps(splits))
        path = directory / 'predictions' / 'ilif' / ('fold{}.jsonl'.format(fold))
        changes = sum(labels[(p['doc_id'], p['e1'], p['e2'])] != p['label'] for p in frozen if p['doc_id'] in expected_docs)
        for source in ('original_pickle_gold', 'frozen_manifest_gold'):
            pairs = [dict(p, label=labels[(p['doc_id'], p['e1'], p['e2'])])
                     if source == 'original_pickle_gold' and p['doc_id'] in expected_docs else p for p in frozen]
            write_jsonl(man / 'pairs.jsonl', pairs)
            gold = {(p['doc_id'], p['e1'], p['e2']): p['label'] for p in pairs}
            selected = rows if source == 'original_pickle_gold' else [dict(r, gold=gold[(r['doc_id'], r['e1'], r['e2'])]) for r in rows]
            write_jsonl(path, selected)
            report = validate_file(str(path), Manifest(str(man)))
            if report.n_errors or report.n_warnings:
                raise ValueError('Reproduction validation failed: {} errors / {} warnings'.format(report.n_errors, report.n_warnings))
            result[source] = evaluator.evaluate(str(path.parent), str(man), [fold])
    return dict(setting='original', expected_documents=len(expected_docs), gold_disagreements=changes,
                validation='0 errors, 0 warnings against independent original split and label export', **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('data/checks/manifest_v0.9'))
    parser.add_argument('--original-pairs', type=Path, default=Path('data/checks/ilif_pairs_fold1.jsonl'))
    parser.add_argument('--split-documents', type=Path, default=Path('runs/evidence/ilif_repro_fold1/split_documents.json'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = score(args.predictions, args.manifest, args.original_pairs, args.split_documents)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    for name in ('original_pickle_gold', 'frozen_manifest_gold'):
        print(name)
        print(evaluator.format_table(report[name]))


if __name__ == '__main__':
    main()
