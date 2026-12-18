"""Build all 13 iLIF feature fields and explicit manifest splits outside upstream.

Sentence inputs retain the author's 105-token window. A trigger touching the
truncated tail is an error, never a silently dropped event. Labels are NONE=0,
causal=1 because the frozen manifest specifies existence, not direction.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

from models.ilif.adapters.to_predictions import read_jsonl
from models.ilif.scripts.inspect_pickles import Feature


def uses_prefix_space(tokenizer):
    return type(tokenizer).__name__.startswith(('RobertaTokenizer', 'GPT2Tokenizer'))


def build_document(doc, pairs, tokenizer, max_length=105, prefix_space=None):
    import torch
    if prefix_space is None:
        prefix_space = uses_prefix_space(tokenizer)
    prefix = ' ' if prefix_space else ''
    encoding = 'BPE' if prefix_space else 'WordPiece'
    ids, masks, boundaries = [], [], []
    for tokens in doc['sentences']:
        pieces, bounds = [], [1]
        for token in tokens:
            encoded = tokenizer.encode(prefix + token, add_special_tokens=False)
            pieces.extend(encoded)
            bounds.append(len(pieces) + 1)
        full = tokenizer.encode(prefix + ' '.join(tokens), add_special_tokens=False)
        if pieces != full:
            raise ValueError('Per-token and sentence {} disagree in {}'.format(encoding, doc['doc_id']))
        text_ids = [tokenizer.cls_token_id] + pieces[:max_length - 2] + [tokenizer.sep_token_id]
        mask = [1] * len(text_ids)
        ids.append(text_ids + [tokenizer.pad_token_id] * (max_length - len(text_ids)))
        masks.append(mask + [0] * (max_length - len(mask)))
        boundaries.append(bounds)
    nodes, event_ids = [], []
    for event in doc['events']:
        sid, a, b = event['sent_id'], event['token_start'], event['token_end']
        if not 0 <= sid < len(boundaries) or not 0 <= a <= b < len(boundaries[sid]) - 1:
            raise ValueError('Invalid manifest span: ' + str(event))
        start, stop = boundaries[sid][a], boundaries[sid][b + 1]
        if start >= stop or stop > max_length - 1:
            raise ValueError('Event exceeds {}-token sentence input: {} {} {} [{}, {})'.format(
                max_length, doc['doc_id'], event['event_id'], encoding, start, stop))
        nodes.append([sid, [start, stop]])
        event_ids.append(event['event_id'])
    index = {event: i for i, event in enumerate(event_ids)}
    feature = Feature()
    feature.topic_id, feature.doc_id = str(doc['topic']), doc['doc_id']
    feature.enc_text = ' '.join(' '.join(s) for s in doc['sentences'])
    feature.enc_tokens = tokenizer.encode(feature.enc_text, add_special_tokens=False)
    feature.sentences = doc['sentences']
    feature.enc_input_ids = torch.tensor(ids, dtype=torch.long)
    feature.enc_mask_ids = torch.tensor(masks, dtype=torch.long)
    feature.node_event = nodes
    feature.event_pairs, feature.target, feature.rel_type = [], [], []
    for pair in pairs:
        a, b = index[pair['e1']], index[pair['e2']]
        if a >= b or pair['label'] not in (0, 1):
            raise ValueError('Invalid frozen manifest pair')
        kind = int(nodes[a][0] != nodes[b][0])
        if pair['pair_type'] != ('inter' if kind else 'intra'):
            raise ValueError('Manifest pair_type differs from event sentences')
        feature.event_pairs.append([a, b])
        feature.target.append(pair['label'])
        feature.rel_type.append(kind)
    feature.t1_pos = [a for a, b in feature.event_pairs]
    feature.t2_pos = [b for a, b in feature.event_pairs]
    return feature, dict(doc_id=doc['doc_id'], events=event_ids)


def build(manifest, output, tokenizer, prefix_space=None):
    if prefix_space is None:
        prefix_space = uses_prefix_space(tokenizer)
    manifest, output = Path(manifest), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    documents = read_jsonl(manifest / 'documents.jsonl')
    pairs = read_jsonl(manifest / 'pairs.jsonl')
    by_doc = {d['doc_id']: [] for d in documents}
    seen = set()
    for pair in pairs:
        key = (pair['doc_id'], pair['e1'], pair['e2'])
        if key in seen:
            raise ValueError('Duplicate manifest pair')
        seen.add(key)
        by_doc[pair['doc_id']].append(pair)
    features, mapping = [], {}
    for doc in documents:
        feature, entry = build_document(doc, by_doc[doc['doc_id']], tokenizer, prefix_space=prefix_space)
        features.append(feature)
        mapping[doc['doc_id']] = entry
    splits = json.loads((manifest / 'splits.json').read_text())
    dev = {d['doc_id'] for d in documents if d['topic'] in splits['dev_topics']}
    known = set(mapping)
    for fold in splits['folds']:
        train, test = set(fold['train_docs']), set(fold['test_docs'])
        if train & test or train & dev or test & dev or train | test | dev != known:
            raise ValueError('Invalid/overlapping manifest split')
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'features.pkl').open('wb') as handle:
        pickle.dump(features, handle, protocol=4)
    content = hashlib.sha256()
    for feature in features:
        fields = {key: value.tolist() if key in ('enc_input_ids', 'enc_mask_ids') else value
                  for key, value in vars(feature).items()}
        content.update(json.dumps(fields, sort_keys=True, ensure_ascii=False).encode())
    for name, value in [('event_map.json', mapping), ('splits.json', splits)]:
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    provenance = dict(manifest_sha256={name: hashlib.sha256((manifest / name).read_bytes()).hexdigest()
                     for name in ['documents.jsonl', 'pairs.jsonl', 'splits.json']},
                     features_sha256=hashlib.sha256((output / 'features.pkl').read_bytes()).hexdigest(),
                     features_content_sha256=content.hexdigest(),
                     event_map_sha256=hashlib.sha256((output / 'event_map.json').read_bytes()).hexdigest(),
                     tokenizer=tokenizer.name_or_path, vocab_sha256=hashlib.sha256(json.dumps(tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest(),
                     max_length=105, labels={'NONE': 0, 'causal': 1}, documents=len(features), pairs=len(pairs))
    if prefix_space:
        provenance['prefix_space'] = True
    (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tokenizer', default='bert-base-uncased')
    args = parser.parse_args()
    if args.tokenizer.startswith('bert-'):
        from transformers import BertTokenizer as Tokenizer
    else:
        from transformers import AutoTokenizer as Tokenizer
    print(json.dumps(build(args.manifest, args.output_dir, Tokenizer.from_pretrained(args.tokenizer)), indent=2))


if __name__ == '__main__':
    main()
