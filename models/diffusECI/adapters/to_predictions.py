"""W3-TV1: convert scripts/predict_pairs.py output to the prediction contract (docs/contracts.md section 4).

    predictions/diffusECI/fold<k>.jsonl
    {"doc_id", "e1", "e2", "pair_type", "sent_dist", "gold", "pred", "score", "model", "fold"}
    one line per manifest pair of the fold's test_docs; e1 before e2; gold = manifest label.

Two inputs:
- setting manifest (predict_pairs.py --manifest): doc_id and e1 / e2 are already manifest ids.
- setting original (reproduce on ESC, predict_pairs.py without --manifest): doc_id is "37/37_1ecbplus" and
  e1 / e2 are XML m_ids. They are mapped to manifest event_ids through the XML token anchors
  (sentence, min / max number), the convention of build_manifest.py, so ESC_DIR must point at the ESC version
  the manifest was built from (e.g. data/checks/manifest_v0.9 with annotated_data/v0.9).

Pairs that upstream builds in both directions (55 on v0.9) are merged into the manifest's single unordered
pair (only A->B with B->A; the same ordered pair twice is an error): pred = 1 if either direction is predicted causal, score = max over directions (same rule as the
manifest label, contracts.md section 2). gold always comes from the manifest; the repo label is only used to
count disagreements (expected on v0.9 while manifest v0.1 does not read the .tab files), unless --gold input:
then gold is the repo label (OR over directions). Use --gold input to score the original-setting reproduce run
while manifest and repo labels differ: on manifest v0.1, predicting exactly the repo labels of topics 37/41
gives F1 0.62 against the manifest labels (scripts/test_to_predictions.py).

Which manifest pairs must be covered (--cover):
  fold_test   test_docs of --fold (default; the contract's fold<k>.jsonl)
  dev_topics  documents of splits.dev_topics (topics 37/41: the test set of the original v0.9 reproduce run)
  input       only the documents present in the input
Missing pairs are an error unless --allow-missing (eval.py would count them as pred = 0).

Usage (repo root, CPU, standard library only):
  python models/diffusECI/adapters/to_predictions.py --manifest data/manifest --fold 3 \
      --input <run>/predictions/test.jsonl --out predictions/diffusECI/fold3.jsonl
  python models/diffusECI/adapters/to_predictions.py --manifest data/manifest --fold 1 --llm-subset \
      --input predictions/diffusECI/fold1.jsonl --out predictions/diffusECI/llm_subset.jsonl
  ESC_DIR=.../annotated_data/v0.9 python models/diffusECI/adapters/to_predictions.py \
      --manifest data/checks/manifest_v0.9 --fold 1 --cover dev_topics \
      --input <repro run>/predictions/test.jsonl --out <repro run>/predictions/test_contract.jsonl
"""
import argparse
import collections
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

MODEL_ID = 'diffusECI'
FIELDS = ('doc_id', 'e1', 'e2', 'pair_type', 'sent_dist', 'gold', 'pred', 'score', 'model', 'fold')


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def xml_spans(path):
    """XML m_id -> (sentence, min number, max number) of its token anchors."""
    root = ET.parse(path).getroot()
    tok = {t.get('t_id'): (int(t.get('sentence')), int(t.get('number'))) for t in root.iter('token')}
    spans = {}
    for m in root.find('Markables'):
        anchors = [tok[a.get('t_id')] for a in m.findall('token_anchor')]
        if anchors:
            spans[m.get('m_id')] = (anchors[0][0], min(n for _, n in anchors), max(n for _, n in anchors))
    return spans


class IdMapper:
    """Maps input (doc_id, event id) to manifest ids; identity for manifest-setting input."""

    def __init__(self, man_events, esc_dir):
        self.man_events = man_events   # doc_id -> {(sent, start, end): event_id}
        self.esc_dir = esc_dir
        self.cache = {}

    def doc(self, doc_id):
        return doc_id.replace('\\', '/').split('/')[-1]

    def event(self, raw_doc_id, eid):
        doc_id = self.doc(raw_doc_id)
        if eid.startswith('e'):
            return eid
        if not self.esc_dir:
            sys.exit(f'input has XML m_ids ({raw_doc_id} {eid}): set ESC_DIR to the ESC version of the manifest')
        if raw_doc_id not in self.cache:
            rel = raw_doc_id.replace('\\', '/')
            if '/' not in rel:
                rel = f"{doc_id.split('_')[0]}/{doc_id}"
            spans = xml_spans(os.path.join(self.esc_dir, rel + '.xml.xml'))
            by_span = self.man_events[doc_id]
            self.cache[raw_doc_id] = {m: by_span.get(sp) for m, sp in spans.items()}
        out = self.cache[raw_doc_id].get(eid)
        if out is None:
            raise ValueError(f'{raw_doc_id} m_id {eid}: no manifest event with the same span')
        return out


def convert(rows, manifest_dir, fold, cover='fold_test', esc_dir=None, allow_missing=False, gold='manifest',
            model_id=MODEL_ID):
    manifest_dir = Path(manifest_dir)
    mdocs = read_jsonl(manifest_dir / 'documents.jsonl')
    man_events = {d['doc_id']: {(e['sent_id'], e['token_start'], e['token_end']): e['event_id']
                                for e in d['events']} for d in mdocs}
    with open(manifest_dir / 'splits.json', encoding='utf-8') as f:
        splits = json.load(f)
    topic = {d['doc_id']: d['topic'] for d in mdocs}
    mapper = IdMapper(man_events, esc_dir)

    # merge input rows onto unordered manifest pairs
    merged, stats = {}, collections.Counter()
    for r in rows:
        doc_id = mapper.doc(r['doc_id'])
        a, b = mapper.event(r['doc_id'], r['e1']), mapper.event(r['doc_id'], r['e2'])
        key = (doc_id, frozenset((a, b)))
        stats['input_rows'] += 1
        if key in merged:
            m = merged[key]
            # only the two opposite directions of one pair are merged; the same ordered pair twice (overlapping
            # shards, two inference runs in one --input) is an error, whatever its pred
            if (a, b) in m['dirs']:
                raise ValueError(f"duplicate prediction for {doc_id} {a}-{b} (same direction twice in the input)")
            m['dirs'].add((a, b))
            stats['merged_both_directions'] += 1
            m['pred'] = max(m['pred'], r['pred'])
            m['score'] = None if m['score'] is None or r.get('score') is None else max(m['score'], r['score'])
            m['repo_gold'] = max(m['repo_gold'], r.get('gold', 0))
        else:
            merged[key] = {'pred': int(r['pred']), 'score': r.get('score'), 'repo_gold': int(r.get('gold', 0)),
                           'dirs': {(a, b)}}

    if cover == 'fold_test':
        want = set(next(f for f in splits['folds'] if f['fold'] == fold)['test_docs'])
    elif cover == 'dev_topics':
        want = {d for d, t in topic.items() if t in splits['dev_topics']}
    else:
        want = {k[0] for k in merged}
    extra_docs = {k[0] for k in merged} - want
    if extra_docs:
        raise ValueError(f'input has {len(extra_docs)} documents outside --cover {cover}: {sorted(extra_docs)[:5]}')

    out, used = [], set()
    for p in read_jsonl(manifest_dir / 'pairs.jsonl'):
        if p['doc_id'] not in want:
            continue
        key = (p['doc_id'], frozenset((p['e1'], p['e2'])))
        m = merged.get(key)
        if m is None:
            stats['missing'] += 1
            if not allow_missing:
                raise ValueError(f"no prediction for manifest pair {p['doc_id']} {p['e1']}-{p['e2']}")
            continue
        used.add(key)
        stats[f"label_repo{m['repo_gold']}_manifest{p['label']}"] += 1
        score = None if m['score'] is None else round(float(m['score']), 6)
        out.append({'doc_id': p['doc_id'], 'e1': p['e1'], 'e2': p['e2'], 'pair_type': p['pair_type'],
                    'sent_dist': p['sent_dist'], 'gold': p['label'] if gold == 'manifest' else m['repo_gold'],
                    'pred': m['pred'], 'score': score,
                    'model': model_id, 'fold': fold})
    not_in_manifest = set(merged) - used
    if not_in_manifest:
        k = sorted(not_in_manifest, key=str)[0]
        raise ValueError(f'{len(not_in_manifest)} predicted pairs are not manifest pairs, e.g. {k[0]} {sorted(k[1])}')
    stats['output_rows'] = len(out)
    stats['docs'] = len({r['doc_id'] for r in out})
    return out, dict(stats)


def llm_subset(rows, manifest_dir):
    """contracts.md section 4: llm_subset.jsonl is cut from fold<llm_subset.fold>.jsonl."""
    with open(Path(manifest_dir) / 'splits.json', encoding='utf-8') as f:
        sub = json.load(f)['llm_subset']
    if any(tuple(r) != FIELDS for r in rows):
        raise ValueError('--llm-subset reads a contract fold file (output of this script without --llm-subset), '
                         'not predict_pairs.py output')
    docs = set(sub['docs'])
    if not docs:
        raise ValueError(f'llm_subset.docs is empty in {manifest_dir}/splits.json')
    out = [r for r in rows if r['doc_id'] in docs]
    if {r['doc_id'] for r in out} != docs:
        raise ValueError('input does not contain every llm_subset document')
    if any(r['fold'] != sub['fold'] for r in out):
        raise ValueError(f"llm_subset must come from fold{sub['fold']}.jsonl")
    return out, {'llm_subset_fold': sub['fold'], 'docs': len(docs), 'output_rows': len(out)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--fold', type=int, required=True, help='manifest fold 1..5 (written to the "fold" field)')
    ap.add_argument('--input', required=True, nargs='+', help='predict_pairs.py .jsonl file(s)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cover', choices=['fold_test', 'dev_topics', 'input'], default='fold_test')
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--model-id', choices=['diffusECI', 'roberta_base'], default=MODEL_ID,
                    help='contracts.md section 5; roberta_base = models/baselines/roberta_pair')
    ap.add_argument('--gold', choices=['manifest', 'input'], default='manifest',
                    help='input = keep the label of the input (repo label, both directions OR-ed); for the '
                         'original-setting reproduce while the manifest labels differ from the repo ones')
    ap.add_argument('--llm-subset', action='store_true',
                    help='input is a contract fold file; write the llm_subset documents only')
    args = ap.parse_args()

    rows = [r for path in args.input for r in read_jsonl(path)]
    if args.llm_subset:
        out, stats = llm_subset(rows, args.manifest)
    else:
        out, stats = convert(rows, args.manifest, args.fold, args.cover, os.environ.get('ESC_DIR'),
                             args.allow_missing, args.gold, args.model_id)
    assert all(tuple(r) == FIELDS for r in out)
    write_jsonl(args.out, out)
    print(json.dumps({'out': args.out, **stats}, indent=1))


if __name__ == '__main__':
    main()
