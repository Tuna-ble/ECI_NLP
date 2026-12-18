"""Convert raw iLIF node predictions to the shared contract without guessing IDs.

Original runs require the trusted author pickles and their recorded split file.
Manifest runs require the event map emitted by from_manifest.py. Reproduction
uses input gold; frozen-manifest gold disagreements are counted explicitly.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

from models.ilif.adapters.export_pairs import align_document, event_spans, xml_event
from models.ilif.scripts.inspect_pickles import Feature
from models.ilif.scripts.prepare_data import HASHES


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)


def author_mapping(directory, manifest):
    """Use exactly the checked W2 WordPiece -> XML-anchor mapping."""
    import torch  # Required by the pinned, trusted author pickle tensors.
    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    documents = read_jsonl(Path(manifest) / 'documents.jsonl')
    setattr(sys.modules['__main__'], 'ESC_features', Feature)
    mapping, expected = {}, {}
    for name, digest in HASHES.items():
        path = Path(directory) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Untrusted author pickle: ' + name)
        with path.open('rb') as handle:
            features = pickle.load(handle)
        for feature in features:
            doc, sentences = align_document(feature, documents)
            spans = event_spans(feature, tokenizer)
            by_span = {(e['sent_id'], e['token_start'], e['token_end']): e['event_id'] for e in doc['events']}
            events = []
            for span, _ in spans:
                span, _ = xml_event([sentences[span[0]], span[1], span[2]], doc)
                events.append(by_span[tuple(span)])
            mapping[str(feature.doc_id)] = dict(doc_id=doc['doc_id'], events=events)
            for (a, b), gold, kind in zip(feature.event_pairs, feature.target, feature.rel_type):
                expected[(str(feature.doc_id), int(a), int(b))] = (int(gold), 'inter' if kind else 'intra')
    return mapping, expected


def convert(rows, manifest, fold, mapping, expected_docs, gold='manifest', expected_raw=None, *, model_id='ilif'):
    documents = set(expected_docs)
    if not rows or len(documents) != len(expected_docs):
        raise ValueError('Nonempty predictions and unique expected documents required')
    pairs = {(p['doc_id'], p['e1'], p['e2']): p for p in read_jsonl(Path(manifest) / 'pairs.jsonl')
             if p['doc_id'] in documents}
    if not pairs:
        raise ValueError('Expected split has no manifest pairs')
    result, disagreements = {}, 0
    for row in rows:
        if row.get('model') != model_id or row.get('fold') != fold:
            raise ValueError('Mixed model/fold in raw predictions')
        if any(type(row[k]) is not int or row[k] not in (0, 1, 2) for k in ('gold', 'pred')):
            raise ValueError('Raw gold/pred must be integer classes 0/1/2')
        doc = mapping[row['doc_id']]
        a, b = row['node1'], row['node2']
        if type(a) is not int or type(b) is not int or not 0 <= a < b < len(doc['events']):
            raise ValueError('Expected forward, distinct node indices')
        if expected_raw is not None and expected_raw.get((row['doc_id'], a, b)) != (row['gold'], row['pair_type']):
            raise ValueError('Raw candidate/gold/type differs from author pickle')
        e1, e2 = sorted((doc['events'][a], doc['events'][b]), key=lambda e: int(e[1:]))
        key = (doc['doc_id'], e1, e2)
        if key in result:
            raise ValueError('Duplicate unordered prediction: ' + str(key))
        if key not in pairs:
            raise ValueError('Prediction outside expected manifest split: ' + str(key))
        pair = pairs[key]
        if row['pair_type'] != pair['pair_type']:
            raise ValueError('pair_type mismatch: ' + str(key))
        input_gold = int(row['gold'] != 0)
        disagreements += input_gold != pair['label']
        score = None
        if 'probabilities' in row:
            probs = row['probabilities']
            if len(probs) not in (2, 3) or any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in probs) or abs(sum(probs) - 1) > 1e-5:
                raise ValueError('Invalid class probabilities')
            score = 1 - probs[0]
        result[key] = dict(doc_id=pair['doc_id'], e1=e1, e2=e2, pair_type=pair['pair_type'],
                           sent_dist=pair['sent_dist'], gold=pair['label'] if gold == 'manifest' else input_gold,
                           pred=int(row['pred'] != 0), score=score, model=model_id, fold=fold)
    if set(result) != set(pairs):
        raise ValueError('Incomplete expected split: {} pairs missing'.format(len(set(pairs) - set(result))))
    if gold == 'manifest' and disagreements:
        raise ValueError('Input gold differs from frozen manifest in {} pairs; use input gold only for original reproduction'.format(disagreements))
    epochs = {row.get('epoch') for row in rows}
    if len(epochs) != 1:
        raise ValueError('Mixed checkpoints/epochs in predictions')
    return list(result.values()), dict(pairs=len(result), documents=len(documents), gold_disagreements=disagreements,
                                      gold_source=gold)


def subset(rows, manifest):
    split = json.loads((Path(manifest) / 'splits.json').read_text())['llm_subset']
    docs = set(split['docs'])
    selected = [r for r in rows if r['doc_id'] in docs]
    if not selected or any(r['fold'] != split['fold'] for r in rows):
        raise ValueError('Subset must be cut from its complete source fold')
    pairs = {(p['doc_id'], p['e1'], p['e2']) for p in read_jsonl(Path(manifest) / 'pairs.jsonl') if p['doc_id'] in docs}
    keys = [(r['doc_id'], r['e1'], r['e2']) for r in selected]
    if len(keys) != len(set(keys)) or set(keys) != pairs:
        raise ValueError('Incomplete or duplicate llm_subset')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--author-pickles', type=Path)
    parser.add_argument('--features-dir', type=Path)
    parser.add_argument('--split-documents', type=Path)
    parser.add_argument('--gold', choices=['input', 'manifest'], default='manifest')
    parser.add_argument('--llm-subset', action='store_true')
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    if args.llm_subset:
        write_jsonl(args.out, subset(rows, args.manifest))
        return
    if bool(args.author_pickles) == bool(args.features_dir):
        parser.error('Choose --author-pickles or --features-dir')
    if args.author_pickles:
        if not args.split_documents or args.gold != 'input':
            parser.error('Original reproduction requires --split-documents and --gold input')
        mapping, expected = author_mapping(args.author_pickles, args.manifest)
        split = json.loads(args.split_documents.read_text())
        docs = [mapping[d]['doc_id'] for d in split['test']]
    else:
        provenance = json.loads((args.features_dir / 'provenance.json').read_text())
        for name, digest in provenance['manifest_sha256'].items():
            if hashlib.sha256((args.manifest / name).read_bytes()).hexdigest() != digest:
                raise ValueError('Features belong to a different manifest: ' + name)
        if hashlib.sha256((args.features_dir / 'event_map.json').read_bytes()).hexdigest() != provenance['event_map_sha256']:
            raise ValueError('Event map checksum mismatch')
        mapping = json.loads((args.features_dir / 'event_map.json').read_text())
        split = json.loads((args.manifest / 'splits.json').read_text())
        docs = next(f for f in split['folds'] if f['fold'] == args.fold)['test_docs']
        expected = None
        if args.gold != 'manifest':
            parser.error('Manifest runs require manifest gold')
    output, stats = convert(rows, args.manifest, args.fold, mapping, docs, args.gold, expected)
    write_jsonl(args.out, output)
    args.out.with_suffix('.summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
