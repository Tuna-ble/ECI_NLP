"""Export trusted author pickles with ESC token coordinates in the iLIF environment."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--seed', type=int, default=209)
    parser.add_argument('--tokenizer', default='bert-base-uncased')
    args = parser.parse_args()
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
    with args.output.open('x') as handle:
        for pool, documents in datasets.items():
            for index, doc in enumerate(documents):
                split = 'dev' if pool == 'dev' else ('test' if index in test else 'train')
                spans = event_spans(doc, tokenizer)
                for (a, b), label, kind in zip(doc.event_pairs, doc.target, doc.rel_type):
                    row = dict(doc_id=str(doc.doc_id), fold=args.fold, split=split,
                               e1_span=spans[a][0], e2_span=spans[b][0], e1_trigger=spans[a][1],
                               e2_trigger=spans[b][1], raw_label=int(label), label=int(label != 0), source=None)
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                    counts['pairs'] += 1
                    if label:
                        counts['positive_' + ('inter' if kind else 'intra')] += 1
    if (counts['positive_intra'], counts['positive_inter']) != (1751, 3727):
        raise ValueError('Unexpected positive counts: {}'.format(counts))
    summary = dict(counts=counts, pickle_sha256=hashes, seed=args.seed, fold=args.fold,
                   tokenizer=args.tokenizer, bytes=args.output.stat().st_size,
                   sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
