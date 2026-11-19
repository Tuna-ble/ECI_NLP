"""Normalize an existing sentence-aligned iLIF export against XML event anchors.

No torch needed. Gold labels, candidate set, fold and split are preserved.
For discontinuous XML events the bounding span includes gaps, while trigger
contains only annotated tokens as recorded by the manifest.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from models.ilif.adapters.export_pairs import xml_event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=None,
                        help='Original export seed, if known; metadata only (not inferred from pairs)')
    parser.add_argument('--documents', type=Path, default=Path('data/checks/manifest_v0.9/documents.jsonl'))
    args = parser.parse_args()
    documents = {d['doc_id']: d for d in map(json.loads, args.documents.read_text(encoding='utf-8').splitlines())}
    counts, changes, changed_events = Counter(), 0, set()
    folds = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding='utf-8') as source, args.output.open('x', encoding='utf-8', newline='\n') as destination:
        for line in source:
            row = json.loads(line)
            folds.add(row['fold'])
            for key in ('e1', 'e2'):
                old_span, old_trigger = row[key + '_span'], row[key + '_trigger']
                span, trigger = xml_event(old_span, documents[row['doc_id']])
                if span != old_span or trigger != old_trigger:
                    changed_events.add((row['doc_id'], *old_span))
                    changes += 1
                row[key + '_span'], row[key + '_trigger'] = span, trigger
            counts['pairs'] += 1
            if row['label']:
                counts['positive_' + ('intra' if row['e1_span'][0] == row['e2_span'][0] else 'inter')] += 1
            destination.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = dict(counts=counts, input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                   documents_sha256=hashlib.sha256(args.documents.read_bytes()).hexdigest(),
                   sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                   bytes=args.output.stat().st_size, changed_events=len(changed_events),
                   changed_event_occurrences=changes, seed=args.seed,
                   fold=next(iter(folds)) if len(folds) == 1 else None, folds=sorted(folds),
                   normalization='XML event identity by unique sentence/start; XML bounding span and trigger')
    with args.output.with_suffix('.summary.json').open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
