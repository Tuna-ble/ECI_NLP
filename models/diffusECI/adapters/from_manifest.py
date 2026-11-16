"""W3-TV1: feed the team manifest (docs/contracts.md sections 1-3) to upstream DiffusECI, setting `manifest`.

Upstream reads ESC XML + .tab itself (data_preparer.load) and splits with KFold. In the manifest setting the
documents, candidate pairs, labels and splits must come from data/manifest/ instead, so this adapter builds the
same in-memory structure that `load()` returns and swaps it in for `load` inside the data module. Nothing in
upstream/ is edited; tokenization, context window and training are the upstream code paths.

Structure built (what EREDataModule.transfrom / ECI_collate read, data_modules.py:36-93,145-170):
  doc = {'doc_id', 'doc_content',
         'sentences': {"<sent_id>": {'content', 'start_char', 'end_char', 'tokens', 'token_span', ...}},
         'events':    {"<event_id>": {'mention', 'start_char', 'end_char', 'sent_id'}},
         'relations': {"<e1>-<e2>": 'PRECONDITION' | 'NoRel'}}
  folds = {'0': {'train': [doc], 'dev': [doc]}, 'test': [doc]}   (one manifest fold per run, n_fold = 1)

Mapping decisions:
- Text: sentence content = tokens joined by one space, doc_content = sentences joined by one space; this is how
  the upstream XML reader builds them (data_reader.py:70-100), so the context window is the same string.
- Mention = tokens token_start..token_end of the event's sentence joined by spaces (= upstream mention).
- Label: manifest label 1 -> 'PRECONDITION', 0 -> 'NoRel' (constants.ESL_LABEL: both causal relations are
  class 0). The manifest has no direction, so the label sentence always uses the "'{e1}' causes '{e2}'"
  template with e1 = the earlier event; upstream uses the FALLING_ACTION template for half of the positives.
- One example per manifest pair (unordered, e1 before e2); upstream has 55 extra reverse-direction examples.
- Splits: train = fold.train_docs, dev = docs of splits.dev_topics, test = fold.test_docs.
- --intra / --inter only filter manifest pairs by pair_type (intra only, inter only, or both).

Usage (repo root):
  # summary of what the model will see, CPU only
  python models/diffusECI/adapters/from_manifest.py --manifest data/manifest --fold 1
  # training run: scripts/run_fold.sh calls this when MANIFEST_DIR is set
  python models/diffusECI/adapters/from_manifest.py --manifest data/manifest --fold 1 --run -- <main.py args>
"""
import argparse
import collections
import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / 'upstream'

POSITIVE, NEGATIVE = 'PRECONDITION', 'NoRel'


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def build_doc(mdoc, pairs):
    """Manifest document + its pairs -> upstream document dict."""
    sentences, offset = {}, 0
    for sid, toks in enumerate(mdoc['sentences']):
        content = ' '.join(toks)
        spans, pos = [], offset
        for t in toks:
            spans.append([pos, pos + len(t) - 1])   # inclusive end, like reader_utils.span_SENT_to_DOC
            pos += len(t) + 1
        sentences[str(sid)] = {'content': content, 'start_char': offset, 'end_char': offset + len(content),
                               'tokens': toks, 'token_span': spans,
                               'heads': [], 'deps': [], 'pos': []}   # not read by DiffusECI
        offset += len(content) + 1
    doc_content = ' '.join(s['content'] for s in sentences.values())

    events = {}
    for e in mdoc['events']:
        sent = sentences[str(e['sent_id'])]
        toks = sent['tokens']
        a, b = e['token_start'], e['token_end']
        mention = ' '.join(toks[a:b + 1])
        start = sent['start_char'] + len(' '.join(toks[:a])) + (1 if a > 0 else 0)
        assert doc_content[start:start + len(mention)] == mention, (mdoc['doc_id'], e['event_id'])
        events[e['event_id']] = {'mention': mention, 'start_char': start, 'end_char': start + len(mention),
                                 'sent_id': e['sent_id']}

    relations = {}
    for p in pairs:
        key = f"{p['e1']}-{p['e2']}"   # event ids are 'e<n>': no '-' inside, transfrom splits on '-'
        if key in relations:
            raise ValueError(f"duplicate pair {mdoc['doc_id']} {key}")
        relations[key] = POSITIVE if p['label'] == 1 else NEGATIVE
    return {'doc_id': mdoc['doc_id'], 'doc_content': doc_content, 'events': events,
            'sentences': sentences, 'relations': relations}


def load_manifest(manifest_dir, fold, intra=True, inter=True):
    """Return (folds, info): folds in the shape of data_preparer.load() for one manifest fold (1..5)."""
    manifest_dir = Path(manifest_dir)
    if not (intra or inter):
        raise ValueError('need intra and/or inter')
    keep = {t for t, on in (('intra', intra), ('inter', inter)) if on}
    mdocs = read_jsonl(manifest_dir / 'documents.jsonl')
    pairs_of = collections.defaultdict(list)
    for p in read_jsonl(manifest_dir / 'pairs.jsonl'):
        if p['pair_type'] in keep:
            pairs_of[p['doc_id']].append(p)
    with open(manifest_dir / 'splits.json', encoding='utf-8') as f:
        splits = json.load(f)
    f_ = next(x for x in splits['folds'] if x['fold'] == fold)

    docs = {d['doc_id']: build_doc(d, pairs_of.get(d['doc_id'], [])) for d in mdocs}
    topic = {d['doc_id']: d['topic'] for d in mdocs}
    dev_ids = [d['doc_id'] for d in mdocs if topic[d['doc_id']] in splits['dev_topics']]
    pick = lambda ids: [docs[i] for i in ids]
    folds = {'0': {'train': pick(f_['train_docs']), 'dev': pick(dev_ids)}, 'test': pick(f_['test_docs'])}
    info = {'manifest': str(manifest_dir), 'version': splits.get('version'), 'dataset': splits.get('dataset'),
            'fold': fold, 'pair_types': sorted(keep)}
    return folds, info


def summarize(folds):
    out = {}
    for name, ds in (('train', folds['0']['train']), ('dev', folds['0']['dev']), ('test', folds['test'])):
        c = collections.Counter()
        for d in ds:
            for key, rel in d['relations'].items():
                e1, e2 = key.split('-')
                kind = 'intra' if d['events'][e1]['sent_id'] == d['events'][e2]['sent_id'] else 'inter'
                c[f'{kind}_pairs'] += 1
                c[f'{kind}_pos'] += rel == POSITIVE
        out[name] = {'docs': len(ds), **dict(sorted(c.items()))}
    return out


def install(folds, info):
    """Make the upstream data module use `folds` instead of reading ESC (must run before main.py)."""
    sys.path.insert(0, str(UPSTREAM))
    from diffus_ie.data_modules import data_modules

    def load(dataset, load_fold=0, intra=True, inter=True):
        print(f"[from_manifest] {info['manifest']} v{info['version']} ({info['dataset']}), fold {info['fold']}, "
              f"pairs {info['pair_types']}: " + json.dumps(summarize(folds)))
        return folds
    data_modules.load = load


def main():
    argv = sys.argv[1:]
    rest = []
    if '--' in argv:
        i = argv.index('--')
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--manifest', required=True, help='folder with documents.jsonl, pairs.jsonl, splits.json')
    ap.add_argument('--fold', type=int, required=True, help='manifest fold 1..5')
    ap.add_argument('--run', action='store_true', help='run upstream main.py with the args after --')
    args = ap.parse_args(argv)

    intra = not rest or '--intra' in rest
    inter = not rest or '--inter' in rest
    folds, info = load_manifest(args.manifest, args.fold, intra=intra, inter=inter)
    if not args.run:
        print(json.dumps({**info, **summarize(folds)}, indent=1))
        return
    # main.py loops over n_fold (from config.ini) and asks the data module for fold i; this adapter serves one
    # manifest fold as upstream fold 0, so the config must say n_fold = 1 (run_fold.sh does).
    install(folds, info)
    sys.argv = [str(UPSTREAM / 'main.py')] + rest
    runpy.run_path(str(UPSTREAM / 'main.py'), run_name='__main__')


if __name__ == '__main__':
    main()
