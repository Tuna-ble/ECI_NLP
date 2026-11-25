"""Check adapters/from_manifest.py against the upstream reader on the same ESC version (W3, manifest v0.9 check).

Runs the upstream example builder (EREDataModule.transfrom, taken verbatim from data_modules.py with ast, so no
torch / lightning / transformers needed) on
  (a) the documents produced by upstream data_preparer.load('ESL') from ESC XML + .tab, and
  (b) the documents produced by from_manifest.load_manifest() from a manifest built on the same ESC version,
and compares the examples pair by pair: context string given to RoBERTa, character offsets of both triggers,
mention text, and label class. Event ids are matched through the XML token anchors (sentence, min / max number),
the convention used by build_manifest.py.

The upstream reader itself imports torch and networkx (utils/reader_utils.py:5-6), so the environment needs them
(CPU torch is enough). transformers and datasets are replaced by empty stub modules when they are not installed.

Usage (repo root; needs torch (CPU), networkx, bs4, lxml, scikit-learn, tqdm):
  ESC_DIR=.../EventStoryLine/annotated_data/v0.9 python models/diffusECI/scripts/check_from_manifest.py \
      --manifest data/checks/manifest_v0.9 [--fold 1]
"""
import argparse
import ast
import collections
import importlib.machinery
import json
import os
import posixpath
import random
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / 'upstream'
sys.path.insert(0, str(UPSTREAM))
sys.path.insert(0, str(HERE.parent / 'adapters'))


def stub_missing(name, attrs):
    try:
        __import__(name)
    except ImportError:
        mod = types.ModuleType(name)
        # a spec, so that importlib.util.find_spec(name) (called by transformers for optional packages) works
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        for a in attrs:
            setattr(mod, a, None)
        sys.modules[name] = mod


def upstream_transfrom():
    """EREDataModule.transfrom from data_modules.py, compiled on its own (the module imports lightning)."""
    src = (UPSTREAM / 'diffus_ie' / 'data_modules' / 'data_modules.py').read_text(encoding='utf-8')
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == 'EREDataModule')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'transfrom')
    ns = {'tqdm': types.SimpleNamespace(tqdm=lambda x: x)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'data_modules.py', 'exec'), ns)
    fake_self = types.SimpleNamespace(tokenize=lambda text, s1, s2: (None, s1, s2))
    return lambda docs: ns['transfrom'](fake_self, docs)


def xml_spans(path):
    root = ET.parse(path).getroot()
    tok = {t.get('t_id'): (int(t.get('sentence')), int(t.get('number'))) for t in root.iter('token')}
    spans = {}
    for m in root.find('Markables'):
        anchors = [tok[a.get('t_id')] for a in m.findall('token_anchor')]
        if anchors:
            spans[m.get('m_id')] = (anchors[0][0], min(n for _, n in anchors), max(n for _, n in anchors))
    return spans


def repo_docs(esc_dir):
    os.environ.setdefault('DIFFUSECI_SKIP_TRANKIT', '1')
    stub_missing('datasets', ['DatasetDict', 'Dataset'])
    stub_missing('transformers', ['AutoModel', 'AutoTokenizer'])
    from diffus_ie.data_modules import data_preparer
    if os.sep != '/':   # upstream builds doc_id with os.path.join (see export_pairs.py)
        data_preparer.os = types.SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if not k.startswith('__')})
        data_preparer.os.path = types.SimpleNamespace(**{k: getattr(os.path, k) for k in dir(os.path)
                                                          if not k.startswith('__')})
        data_preparer.os.path.join = posixpath.join
    random.seed(1741)
    folds = data_preparer.load(dataset='ESL', intra=True, inter=True)
    return {d['doc_id']: d for d in folds['0']['train'] + folds['0']['dev'] + folds['test']}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--fold', type=int, default=1)
    ap.add_argument('--show', type=int, default=3, help='print this many examples of each mismatch kind')
    args = ap.parse_args()
    esc_dir = os.environ.get('ESC_DIR') or sys.exit('set ESC_DIR')

    from from_manifest import load_manifest, read_jsonl
    transfrom = upstream_transfrom()
    folds, info = load_manifest(args.manifest, args.fold)
    man_spans = {d['doc_id']: {(e['sent_id'], e['token_start'], e['token_end']): e['event_id'] for e in d['events']}
                 for d in read_jsonl(Path(args.manifest) / 'documents.jsonl')}
    man_docs = {d['doc_id']: d for d in folds['0']['train'] + folds['0']['dev'] + folds['test']}
    rep_docs = repo_docs(esc_dir)
    stats, shown = collections.Counter(), collections.Counter()

    def report(kind, msg):
        stats[kind] += 1
        if shown[kind] < args.show:
            shown[kind] += 1
            print(f'  [{kind}] {msg}')

    # split check: manifest train/dev/test cover the same documents as the repo
    if set(man_docs) != {r.split('/')[-1] for r in rep_docs}:
        report('doc_set', 'documents differ between manifest and repo')

    for repo_id, rdoc in sorted(rep_docs.items()):
        doc_id = repo_id.split('/')[-1]
        mdoc = man_docs[doc_id]
        # same sentence strings -> same context window
        rs = {k: v['content'] for k, v in rdoc['sentences'].items()}
        ms = {k: v['content'] for k, v in mdoc['sentences'].items()}
        if rs != ms:
            report('sentences', f'{doc_id}: sentence text differs')
        # m_id -> event_id through the span
        spans = xml_spans(os.path.join(esc_dir, repo_id + '.xml.xml'))
        ev_of_span = man_spans[doc_id]
        m2e = {m: ev_of_span.get(sp) for m, sp in spans.items() if m in rdoc['events']}
        if None in m2e.values():
            report('event_unmatched', f'{doc_id}: {[m for m, e in m2e.items() if e is None][:5]}')

        rex = transfrom([rdoc])
        mex = transfrom([mdoc])
        mkeys = list(mdoc['relations'])
        mby = {frozenset(k.split('-')): (k, x) for k, x in zip(mkeys, mex)}
        stats['manifest_examples'] += len(mex)
        seen = set()
        for rkey, rx in zip(rdoc['relations'], rex):
            stats['repo_examples'] += 1
            m1, m2 = rkey.split('-')
            pair = frozenset((m2e.get(m1), m2e.get(m2)))
            if pair in seen:
                stats['repo_reverse_duplicates'] += 1
                continue
            seen.add(pair)
            if pair not in mby:
                report('pair_missing_in_manifest', f'{doc_id} {rkey}')
                continue
            mkey, mx = mby[pair]
            swapped = mkey.split('-')[0] != m2e[m1]
            r = (rx['e1_start'], rx['e1_end'], rx['e2_start'], rx['e2_end'], rx['e1_mention'], rx['e2_mention'])
            if swapped:
                r = (r[2], r[3], r[0], r[1], r[5], r[4])
            m = (mx['e1_start'], mx['e1_end'], mx['e2_start'], mx['e2_end'], mx['e1_mention'], mx['e2_mention'])
            if rx['context'] != mx['context'] and swapped:
                # transfrom orders the context sentences by iterating a set of ints (data_modules.py:58-59);
                # with sentence ids >= the set's table size the order depends on insertion, i.e. on the pair
                # direction. Rebuild the manifest example in the repo's direction to separate this case.
                a, b = mkey.split('-')
                rev = transfrom([dict(mdoc, relations={f'{b}-{a}': mdoc['relations'][mkey]})])[0]
                rr = (rx['e1_start'], rx['e1_end'], rx['e2_start'], rx['e2_end'], rx['e1_mention'], rx['e2_mention'])
                mr = (rev['e1_start'], rev['e1_end'], rev['e2_start'], rev['e2_end'],
                      rev['e1_mention'], rev['e2_mention'])
                if rev['context'] == rx['context'] and rr == mr:
                    report('same_input_but_sentence_order_depends_on_direction', f'{doc_id} {rkey}/{mkey}')
                else:
                    report('context_differs', f'{doc_id} {rkey}/{mkey}')
            elif rx['context'] != mx['context']:
                report('context_differs', f'{doc_id} {rkey}/{mkey}')
            elif r != m:
                report('offsets_differ', f'{doc_id} {rkey}/{mkey}: repo {r} manifest {m}')
            else:
                stats['identical_input'] += 1
            stats['swapped_direction'] += swapped
            rl = int(rx['relation'] != 'NoRel')
            ml = int(mx['relation'] != 'NoRel')
            stats[f'label_repo{rl}_manifest{ml}'] += 1
        stats['manifest_pairs_not_in_repo'] += len(set(mby) - seen)

    print(json.dumps({**info, 'esc_dir': esc_dir, **dict(sorted(stats.items()))}, indent=1))


if __name__ == '__main__':
    main()
