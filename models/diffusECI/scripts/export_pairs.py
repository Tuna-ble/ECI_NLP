"""W2-TV1-04: export the event pairs DiffusECI uses on ESC v0.9, in the pair-check format.

Format: sprint 2 (Block B, "pair export for checking"; docs/contracts.md section 9 without "source"):
  data/checks/diffusECI_pairs_fold<k>.jsonl
  {"doc_id", "fold", "split": "train"|"dev"|"test",
   "e1_span": [sent_id, token_start, token_end], "e2_span": [...],
   "e1_trigger", "e2_trigger", "label": 0|1, "raw_label": "<label string in the repo>",
   "source": "xml"|"tab"|null}
- source (sprint 2: DiffusECI must fill it): for label 1, "xml" if a causal PLOT_LINK (PRECONDITION /
  FALLING_ACTION) joins the two mentions in the CAT-XML file in either direction, else "tab" (the label comes
  only from the coreference-extended .tab file the reader also reads, data_reader.py:154-156); null for
  label 0. Same rule as the "source" field of the manifest (data/scripts/build_manifest.py).

How the pairs are obtained: the upstream code itself, nothing re-implemented.
- `data_preparer.load('ESL', intra=True, inter=True)` (the intra_inter setting of the fold-0 run) after
  random.seed(1741) as in main.py:59 -> same documents, relations and folds as training. The fold
  fingerprints (dev_md5) are checked against SETUP.md.
- One row per entry of `doc['relations']` (key "<m_id1>-<m_id2>", value = relation string), i.e. per
  training/test example of the repo. Direction is the repo's; pairs linked in both directions in the
  annotation therefore appear twice (55 pairs on v0.9, NOTES.md).
- label = 1 iff the repo maps raw_label to the causal class (constants.ESL_LABEL: PRECONDITION,
  FALLING_ACTION).

Spans follow the manifest convention (data/scripts/build_manifest.py on tv4/w1-data): sent_id = XML
`sentence`, token_start / token_end = min / max XML `number` of the mention's token anchors (inclusive).
The repo reads the same attributes (data_reader.py:68-82), so no offset conversion is needed. The
trigger is the repo's mention text (tokens from the first to the last anchor, joined by spaces).
doc_id: repo "1/1_1ecbplus" -> manifest "1_1ecbplus".
Fold k (1..5) = upstream fold k-1; split test = topics 37 and 41 (data_preparer.py:141).

Checks (exit with an error, nothing silently skipped): ESC_DIR must end in v0.9 or v1.5; the fold
fingerprints must match SETUP.md; the totals must match EXPECTED_STATS (counts at ESC commit 46edefe).

Usage (from the repo root; needs bs4, lxml, scikit-learn, tqdm; no GPU):
  ESC_DIR=.../EventStoryLine/annotated_data/v0.9 python models/diffusECI/scripts/export_pairs.py [--folds 1 ...]
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / 'upstream'
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(UPSTREAM))

# Fold fingerprints after patch P3 (SETUP.md), upstream fold index -> dev_md5. v0.9 and v1.5 have the
# same 258 file names, so the same split.
_DEV_MD5 = ['0373a1c920', 'afebff564f', '85f61273ad', 'eb48e70624', '3451713c9e']
EXPECTED_DEV_MD5 = {'v0.9': _DEV_MD5, 'v1.5': _DEV_MD5}
# Counts of the upstream reader at ESC commit 46edefe (PR #6; same causal pairs as manifest v0.2, PR #7).
# A difference means the upstream code or the ESC files changed.
EXPECTED_STATS = {
    'v0.9': {'docs': 258, 'test_docs': 25, 'examples': 70634, 'unordered_pairs': 70579,
             'pairs_in_both_directions': 55, 'causal_unordered_intra': 1764, 'causal_unordered_inter': 3841,
             # = causal_<type>_source_<src> of data/checks/manifest_v0.9/STATS.md
             'causal_unordered_intra_xml': 1588, 'causal_unordered_intra_tab': 176,
             'causal_unordered_inter_xml': 655, 'causal_unordered_inter_tab': 3186},
    'v1.5': {'docs': 258, 'test_docs': 25, 'examples': 66706, 'unordered_pairs': 66649,
             'pairs_in_both_directions': 57, 'causal_unordered_intra': 2089, 'causal_unordered_inter': 4195,
             'causal_unordered_intra_xml': 1908, 'causal_unordered_intra_tab': 181,
             'causal_unordered_inter_xml': 666, 'causal_unordered_inter_tab': 3529},
}
CAUSAL_RELTYPES = ('PRECONDITION', 'FALLING_ACTION')


def stub_missing(name, attrs):
    """data_preparer / reader_utils import `datasets` / `transformers` at module level but the reader
    path never uses them; stub them only when they are not installed (CPU-only machine)."""
    try:
        __import__(name)
    except ImportError:
        mod = types.ModuleType(name)
        for a in attrs:
            setattr(mod, a, None)
        sys.modules[name] = mod
        return True
    return False


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out-dir', default=str(REPO_ROOT / 'data' / 'checks'))
    ap.add_argument('--folds', type=int, nargs='+', default=[1, 2, 3, 4, 5], choices=range(1, 6),
                    metavar='{1..5}', help='plan numbering (= upstream fold k-1)')
    return ap.parse_args()


def doc_sort_key(repo_id):
    """'1/1_10ecbplus' -> (1, 10, '1_10ecbplus'): topic, then document number, like build_manifest.py."""
    name = repo_id.split('/')[-1]
    topic, rest = name.split('_', 1)
    num = ''.join(ch for ch in rest if ch.isdigit()) or '0'
    return int(topic), int(num), name


def xml_spans(path):
    """m_id -> (sent_id, token_start, token_end) from the XML token attributes."""
    root = ET.parse(path).getroot()
    tok = {t.get('t_id'): (int(t.get('sentence')), int(t.get('number'))) for t in root.iter('token')}
    spans = {}
    for m in root.find('Markables'):
        anchors = [tok[a.get('t_id')] for a in m.findall('token_anchor')]
        if not anchors:
            continue
        sents = {s for s, _ in anchors}
        nums = [n for _, n in anchors]
        spans[m.get('m_id')] = (sents, min(nums), max(nums))
    return spans


def xml_causal_pairs(path):
    """Unordered m_id pairs joined by a causal PLOT_LINK in the CAT-XML file (the "xml" source)."""
    root = ET.parse(path).getroot()
    relations = root.find('Relations')
    pairs = set()
    for r in (relations.findall('PLOT_LINK') if relations is not None else []):
        src, tgt = r.find('source'), r.find('target')
        if r.get('relType') in CAUSAL_RELTYPES and src is not None and tgt is not None:
            pairs.add(frozenset((src.get('m_id'), tgt.get('m_id'))))
    return pairs


def main():
    args = parse_args()
    esc_dir = os.environ.get('ESC_DIR')
    if not esc_dir:
        sys.exit('set ESC_DIR to .../EventStoryLine/annotated_data/v0.9')
    version = Path(esc_dir.rstrip('/\\')).name
    if version not in EXPECTED_DEV_MD5:
        sys.exit(f'ESC_DIR must end in one of {sorted(EXPECTED_DEV_MD5)} (got {version!r}): '
                 'no fold fingerprints to check the split against')
    os.environ.setdefault('DIFFUSECI_SKIP_TRANKIT', '1')
    stubs = [n for n, a in (('datasets', ['DatasetDict', 'Dataset']),
                            ('transformers', ['AutoModel', 'AutoTokenizer'])) if stub_missing(n, a)]
    if stubs:
        print(f'[export_pairs] stubbed unused imports: {stubs}')

    from diffus_ie.data_modules.constants import ESL_LABEL
    from diffus_ie.data_modules.data_preparer import load

    # Upstream builds doc_id with os.path.join and finds the test topics with '37/' in doc_id
    # (data_preparer.py:42,141). On Windows that join gives '37\\...', so use '/' like Linux.
    import posixpath
    from diffus_ie.data_modules import data_preparer
    if os.sep != '/':
        data_preparer.os = types.SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if not k.startswith('__')})
        data_preparer.os.path = types.SimpleNamespace(**{k: getattr(os.path, k) for k in dir(os.path)
                                                          if not k.startswith('__')})
        data_preparer.os.path.join = posixpath.join

    random.seed(1741)  # main.py:59 seed_everything(1741); load() only uses `random`
    folds = load(dataset='ESL', intra=True, inter=True)

    md5 = {}
    for k in range(5):
        ids = ','.join(sorted(d['doc_id'] for d in folds[str(k)]['dev']))
        md5[k] = hashlib.md5(ids.encode()).hexdigest()[:10]
    expected = EXPECTED_DEV_MD5[version]
    if [md5[k] for k in range(5)] != expected:
        sys.exit(f'dev_md5 {md5} differ from SETUP.md {expected}: split is not the one used for training')

    # Rows of every document, independent of the fold.
    docs = {d['doc_id']: d for d in folds['0']['train'] + folds['0']['dev'] + folds['test']}
    rows_of = {}
    stats = collections.Counter()
    unordered = collections.defaultdict(set)
    source_of = {}   # causal unordered pair -> "xml" | "tab" (direction does not change it)
    for repo_id, doc in docs.items():
        xml_path = os.path.join(esc_dir, repo_id + '.xml.xml')
        spans = xml_spans(xml_path)
        xml_causal = xml_causal_pairs(xml_path)
        rows = []
        for key, raw in doc['relations'].items():
            m1, m2 = key.split('-')
            out = []
            for m in (m1, m2):
                sents, a, b = spans[m]
                if len(sents) != 1:
                    raise RuntimeError(f'{repo_id} m_id={m}: mention spans several sentences {sents}')
                s = next(iter(sents))
                if s != int(doc['events'][m]['sent_id']):
                    raise RuntimeError(f'{repo_id} m_id={m}: XML sentence {s} != repo sent_id')
                out.append([s, a, b])
            label = 1 if ESL_LABEL[raw][0] == 0 else 0
            source = ('xml' if frozenset((m1, m2)) in xml_causal else 'tab') if label else None
            rows.append({'e1_span': out[0], 'e2_span': out[1],
                         'e1_trigger': doc['events'][m1]['mention'], 'e2_trigger': doc['events'][m2]['mention'],
                         'label': label, 'raw_label': raw, 'source': source})
            kind = 'intra' if out[0][0] == out[1][0] else 'inter'
            stats[f'examples_{kind}'] += 1
            stats[f'causal_examples_{kind}'] += label
            stats[f'raw_{raw}'] += 1
            unordered[(repo_id, frozenset((m1, m2)))].add(label)
            if label:
                source_of[(repo_id, frozenset((m1, m2)))] = source
        rows_of[repo_id] = rows

    pair_count = collections.Counter()
    for repo_id, doc in docs.items():
        for key in doc['relations']:
            m1, m2 = key.split('-')
            pair_count[(repo_id, frozenset((m1, m2)))] += 1
    both_dirs = sum(1 for c in pair_count.values() if c > 1)
    causal_unordered = collections.Counter()
    for (repo_id, pair), labels in unordered.items():
        m1, m2 = sorted(pair, key=int)
        kind = 'intra' if docs[repo_id]['events'][m1]['sent_id'] == docs[repo_id]['events'][m2]['sent_id'] else 'inter'
        causal_unordered[kind] += max(labels)
        if max(labels):
            causal_unordered[f'{kind}_{source_of[(repo_id, pair)]}'] += 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_of_test = {d['doc_id'] for d in folds['test']}
    for k in args.folds:
        f = folds[str(k - 1)]
        split = {d['doc_id']: 'train' for d in f['train']}
        split.update({d['doc_id']: 'dev' for d in f['dev']})
        split.update({d: 'test' for d in split_of_test})
        path = out_dir / f'diffusECI_pairs_fold{k}.jsonl'
        n = collections.Counter()
        with open(path, 'w', encoding='utf-8', newline='\n') as fh:
            for repo_id in sorted(docs, key=doc_sort_key):
                for r in rows_of[repo_id]:
                    row = collections.OrderedDict([('doc_id', repo_id.split('/')[-1]), ('fold', k),
                                                   ('split', split[repo_id])])
                    row.update(r)
                    fh.write(json.dumps(row, ensure_ascii=False) + '\n')
                    n[split[repo_id]] += 1
        print(f'[export_pairs] {path.name}: {sum(n.values())} rows {dict(n)}, dev_md5 {md5[k - 1]}')

    summary = {
        'esc': version, 'docs': len(docs), 'test_docs': len(split_of_test),
        'examples': sum(len(r) for r in rows_of.values()),
        'unordered_pairs': len(pair_count), 'pairs_in_both_directions': both_dirs,
        'causal_unordered_intra': causal_unordered['intra'], 'causal_unordered_inter': causal_unordered['inter'],
        **{f'causal_unordered_{t}_{s}': causal_unordered[f'{t}_{s}'] for t in ('intra', 'inter') for s in ('xml', 'tab')},
        **dict(sorted(stats.items())), 'dev_md5': [md5[k] for k in range(5)],
    }
    print(json.dumps(summary, indent=1))
    diff = {k: (summary[k], v) for k, v in EXPECTED_STATS[version].items() if summary[k] != v}
    if diff:
        sys.exit(f'counts differ from EXPECTED_STATS[{version!r}] (got, expected): {diff}')


if __name__ == '__main__':
    main()
