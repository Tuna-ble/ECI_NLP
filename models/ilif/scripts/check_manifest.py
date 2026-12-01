"""Compare manifest features with the independently checked W2 author-pair export."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

from models.ilif.adapters.to_predictions import read_jsonl


def compare(features_dir, manifest, author_pairs):
    features_dir, manifest, author_pairs = map(Path, (features_dir, manifest, author_pairs))
    provenance = json.loads((features_dir / 'provenance.json').read_text())
    for name, expected in provenance['manifest_sha256'].items():
        if hashlib.sha256((manifest / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Manifest changed after preprocessing: ' + name)
    if hashlib.sha256((features_dir / 'features.pkl').read_bytes()).hexdigest() != provenance['features_sha256']:
        raise ValueError('Generated pickle hash mismatch')
    with (features_dir / 'features.pkl').open('rb') as handle:
        features = pickle.load(handle)
    mapping = json.loads((features_dir / 'event_map.json').read_text())
    docs = {d['doc_id']: d for d in read_jsonl(manifest / 'documents.jsonl')}
    by_span = {d: {(e['sent_id'], e['token_start'], e['token_end']): e['event_id'] for e in x['events']} for d, x in docs.items()}
    original = {}
    for row in read_jsonl(author_pairs):
        events = sorted((by_span[row['doc_id']][tuple(row[k + '_span'])] for k in ('e1', 'e2')), key=lambda e: int(e[1:]))
        key = (row['doc_id'], *events)
        if key in original:
            raise ValueError('Duplicate independently exported pair')
        original[key] = row['label']
    generated = {}
    for doc in features:
        events = mapping[doc.doc_id]['events']
        if len(vars(doc)) != 13 or doc.enc_input_ids.shape != doc.enc_mask_ids.shape or doc.enc_input_ids.shape[1] != 105:
            raise ValueError('Invalid 13-field iLIF feature')
        if not len(doc.event_pairs) == len(doc.target) == len(doc.rel_type) == len(doc.t1_pos) == len(doc.t2_pos):
            raise ValueError('Feature pair arrays have different lengths')
        for (a, b), label in zip(doc.event_pairs, doc.target):
            key = (doc.doc_id, events[a], events[b])
            if key in generated:
                raise ValueError('Duplicate generated pair')
            generated[key] = label
    missing, extra = set(original) - set(generated), set(generated) - set(original)
    differing = [dict(doc_id=k[0], e1=k[1], e2=k[2], original=original[k], manifest=generated[k])
                 for k in sorted(set(original) & set(generated)) if original[k] != generated[k]]
    report = dict(pairs=len(generated), documents=len(features), missing=len(missing), extra=len(extra),
                  label_disagreements=len(differing), repo1_man0=sum(r['original'] == 1 for r in differing),
                  repo0_man1=sum(r['original'] == 0 for r in differing),
                  author_export_sha256=hashlib.sha256(author_pairs.read_bytes()).hexdigest(),
                  differences=differing, features_provenance=provenance)
    if missing or extra or len(differing) != 261 or report['repo1_man0'] != 67 or report['repo0_man1'] != 194:
        raise ValueError('v0.9 check differs from the G1 result; stop before v1.5 training: ' + json.dumps({k:v for k,v in report.items() if k not in ('differences','features_provenance')}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('data/checks/manifest_v0.9'))
    parser.add_argument('--author-pairs', type=Path, default=Path('data/checks/ilif_pairs_fold1.jsonl'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.features_dir, args.manifest, args.author_pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('differences', 'features_provenance')}, indent=2))


if __name__ == '__main__':
    main()
