"""Export trusted author pickles with ESC token coordinates in the iLIF environment."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import re
import sys
from models.ilif.scripts.inspect_pickles import Feature


def event_spans(doc, tokenizer):
    mapped = []
    for sentence, (start, end) in doc.node_event:
        sentence, start, end = int(sentence), int(start), int(end)
        # process_event.py stores sentence indices zero-based despite the source NPY being one-based.
        tokens = doc.sentences[sentence]
        boundaries = [1]  # BERT [CLS]
        for token in tokens:
            boundaries.append(boundaries[-1] + len(tokenizer.tokenize(token)))
        if start not in boundaries or end not in boundaries or end <= start:
            raise ValueError('Unaligned WordPiece event in {}: {}'.format(doc.doc_id, (sentence, start, end)))
        first, stop = boundaries.index(start), boundaries.index(end)
        mapped.append(([int(sentence), first, stop - 1], ' '.join(tokens[first:stop])))
    return mapped


def align_document(doc, documents):
    """Match ID and exact ESC token sequences; never assume a constant sentence offset."""
    raw_id = str(doc.doc_id)
    candidates = [d for d in documents if d['doc_id'] == raw_id or
                  re.fullmatch(re.escape(raw_id) + r'ecbplus(?:\.xml)?', d['doc_id'])]
    if len(candidates) != 1:
        raise ValueError('Expected one manifest document for {}: {}'.format(
            raw_id, [d['doc_id'] for d in candidates]))
    target = candidates[0]
    mapping = {}
    for source_sentence, tokens in enumerate(doc.sentences):
        # XML v0.9 contains U+FFFD artifacts absent from author pickle (e.g. 32_1).
        clean = lambda sequence: [token.replace('\ufffd', '') for token in sequence]
        matches = [i for i, sentence in enumerate(target['sentences']) if clean(sentence) == clean(tokens)]
        if len(matches) != 1:
            raise ValueError('Ambiguous/unmatched sentence {} in {}: {}'.format(
                source_sentence, raw_id, matches))
        mapping[source_sentence] = matches[0]
    if list(mapping.values()) != sorted(set(mapping.values())):
        raise ValueError('Sentence alignment is not strictly increasing for ' + raw_id)
    return target, mapping


def xml_event(span, document):
    """Resolve event identity by its unique sentence/start anchor, preserving XML trigger."""
    sentence, start, end = span
    candidates = [event for event in document['events']
                  if event['sent_id'] == sentence and event['token_start'] == start]
    if len(candidates) != 1:
        raise ValueError('Ambiguous event anchor {} in {}'.format(span, document['doc_id']))
    event = candidates[0]
    if end > event['token_end'] or end < start:
        raise ValueError('Pickle span extends beyond XML event: {}'.format(span))
    if end != event['token_end'] and end - start + 1 != len(event['trigger'].split()):
        raise ValueError('Unexpected discontinuous event encoding: {}'.format(span))
    return [sentence, start, event['token_end']], event['trigger']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--seed', type=int, default=209)
    parser.add_argument('--tokenizer', default='bert-base-uncased')
    parser.add_argument('--documents', type=Path,
                        default=Path('data/checks/manifest_v0.9/documents.jsonl'))
    args = parser.parse_args()
    manifest_docs = [json.loads(line) for line in args.documents.read_text(encoding='utf-8').splitlines() if line.strip()]
    from sklearn.model_selection import KFold
    from transformers import BertTokenizer
    import torch  # Required: node_event boundaries are scalar torch tensors in author pickles.
    setattr(sys.modules['__main__'], 'ESC_features', Feature)
    tokenizer = BertTokenizer.from_pretrained(args.tokenizer)
    datasets, hashes = {}, {}
    for split in ('train', 'dev'):
        path = args.cache_path / ('EventStoryLine_bert_intra_and_inter_' + split + '_features.pkl')
        with path.open('rb') as handle:
            datasets[split] = pickle.load(handle)
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    train, test = list(KFold(5, shuffle=True, random_state=args.seed).split(datasets['train']))[args.fold - 1]
    test = set(test.tolist())
    counts = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='\n') as handle:
        for pool, documents in datasets.items():
            for index, doc in enumerate(documents):
                split = 'dev' if pool == 'dev' else ('test' if index in test else 'train')
                spans = event_spans(doc, tokenizer)
                manifest_doc, sentence_map = align_document(doc, manifest_docs)
                spans = [xml_event([sentence_map[span[0]], span[1], span[2]], manifest_doc)
                         for span, trigger in spans]
                for (a, b), label, kind in zip(doc.event_pairs, doc.target, doc.rel_type):
                    row = dict(doc_id=manifest_doc['doc_id'], fold=args.fold, split=split,
                               e1_span=spans[a][0], e2_span=spans[b][0], e1_trigger=spans[a][1],
                               e2_trigger=spans[b][1], raw_label=int(label), label=int(label != 0), source=None)
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                    counts['pairs'] += 1
                    if label:
                        counts['positive_' + ('inter' if kind else 'intra')] += 1
    if (counts['positive_intra'], counts['positive_inter']) != (1751, 3727):
        raise ValueError('Unexpected positive counts: {}'.format(counts))
    summary = dict(counts=counts, pickle_sha256=hashes, seed=args.seed, fold=args.fold,
                   documents_sha256=hashlib.sha256(args.documents.read_bytes()).hexdigest(),
                   tokenizer=args.tokenizer, bytes=args.output.stat().st_size,
                   sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    with args.output.with_suffix('.summary.json').open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
