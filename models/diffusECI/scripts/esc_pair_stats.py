"""Mô phỏng cách DiffusECI (data_reader.cat_xml_reader) tạo cặp trên ESC, không cần trankit.

Cách dùng: python esc_pair_stats.py <EventStoryLine_dir> <v0.9|v1.5>
Xem models/diffusECI/NOTES.md mục 8.
"""
import os, re, sys, glob
from collections import Counter
import xml.etree.ElementTree as ET

root, ver = sys.argv[1], sys.argv[2]
ann = os.path.join(root, 'annotated_data', ver)
tabdir = os.path.join(root, 'evaluation_format', 'full_corpus', ver, 'event_mentions_extended')

c = Counter()
for path in sorted(glob.glob(os.path.join(ann, '*', '*.xml'))):
    c['docs'] += 1
    tree = ET.parse(path).getroot()
    tok_sent = {int(t.get('t_id')): int(t.get('sentence')) for t in tree.iter('token')}
    events = {}  # m_id -> (span tuple, sent)
    mk = tree.find('Markables')
    for m in mk:
        if 'ACTION' in m.tag:
            span = [int(a.get('t_id')) for a in m.iter('token_anchor')]
            if span:
                events[int(m.get('m_id'))] = (tuple(span), tok_sent[span[0]])
    c['events'] += len(events)
    sent_ids = set(tok_sent.values())
    c['min_sent_id_0'] += (min(sent_ids) == 0)
    # intra: PLOT_LINK from XML
    plot = {}
    for r in tree.find('Relations'):
        if 'PLOT_LINK' in r.tag and r.get('relType', r.get('reltype', '')).strip():
            h = int(r.find('source').get('m_id')); t = int(r.find('target').get('m_id'))
            if h in events and t in events:
                plot[(h, t)] = r.get('relType', r.get('reltype'))
    und = {frozenset(k) for k in plot}
    c['plot_link_directed'] += len(plot)
    c['plot_link_unordered'] += len(und)
    c['plot_link_cross_sentence'] += sum(1 for k in und if len({events[e][1] for e in k}) > 1)
    c['plot_link_both_dirs'] += len(plot) - len(und)
    # extended .tab
    tab = os.path.join(tabdir, os.path.basename(os.path.dirname(path)), os.path.basename(path).replace('.xml.xml', '.tab'))
    if not os.path.exists(tab):
        c['missing_tab'] += 1; continue
    span2m = {v[0]: k for k, v in events.items()}
    directed, unmatched = {}, 0
    for line in open(tab, encoding='utf-8'):
        a, b, typ = line.strip().split('\t')[:3]
        h = span2m.get(tuple(int(x) for x in a.split('_')))
        t = span2m.get(tuple(int(x) for x in b.split('_')))
        c['tab_lines'] += 1
        c['tab_type_' + typ] += 1
        if h is None or t is None:
            unmatched += 1; continue
        if typ != 'null':
            directed[(h, t)] = typ
    c['tab_unmatched'] += unmatched
    und_t = {frozenset(k) for k in directed}
    c['tab_pos_directed'] += len(directed)
    c['tab_pos_both_dirs'] += len(directed) - len(und_t)
    for k in und_t:
        same = len({events[e][1] for e in k}) == 1
        c['tab_pos_intra' if same else 'tab_pos_inter'] += 1
    # candidate pair counts (all unordered pairs)
    ids = list(events)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            same = events[ids[i]][1] == events[ids[j]][1]
            c['cand_intra' if same else 'cand_inter'] += 1

for k in sorted(c):
    print(f'{k}: {c[k]}')


# ---- simulate cat_xml_reader relation_dict for each (intra, inter) mode ----
def simulate(intra, inter):
    s = Counter()
    for path in sorted(glob.glob(os.path.join(ann, '*', '*.xml'))):
        tree = ET.parse(path).getroot()
        tok_sent = {int(t.get('t_id')): int(t.get('sentence')) for t in tree.iter('token')}
        ev = {}
        for m in tree.find('Markables'):
            if 'ACTION' in m.tag:
                span = [int(a.get('t_id')) for a in m.iter('token_anchor')]
                if span:
                    ev[int(m.get('m_id'))] = (tuple(span), tok_sent[span[0]])
        rel = {}
        keys = list(ev)
        if intra:
            for r in tree.find('Relations'):
                if 'PLOT_LINK' in r.tag and (r.get('relType') or '').strip():
                    h = int(r.find('source').get('m_id')); t = int(r.find('target').get('m_id'))
                    if h in ev and t in ev:
                        rel[(h, t)] = r.get('relType')
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a, b = keys[i], keys[j]
                    if ev[a][1] == ev[b][1] and (a, b) not in rel and (b, a) not in rel:
                        rel[(a, b)] = 'NoRel'
        if inter:
            tab = os.path.join(tabdir, os.path.basename(os.path.dirname(path)), os.path.basename(path).replace('.xml.xml', '.tab'))
            span2m = {v[0]: k for k, v in ev.items()}
            if os.path.exists(tab):
                for line in open(tab, encoding='utf-8'):
                    x, y, typ = line.strip().split('\t')[:3]
                    h = span2m.get(tuple(int(q) for q in x.split('_')))
                    t = span2m.get(tuple(int(q) for q in y.split('_')))
                    if h is not None and t is not None and typ != 'null':
                        rel[(h, t)] = typ
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    a, b = keys[i], keys[j]
                    if ev[a][1] != ev[b][1] and (a, b) not in rel and (b, a) not in rel:
                        rel[(a, b)] = 'NoRel'
        und = Counter(frozenset(k) for k in rel)
        s['examples'] += len(rel)
        s['dup_pair_both_dirs'] += sum(1 for v in und.values() if v > 1)
        for k, v in rel.items():
            same = ev[k[0]][1] == ev[k[1]][1]
            s[('intra_' if same else 'inter_') + ('pos' if v != 'NoRel' else 'neg')] += 1
            if und[frozenset(k)] > 1 and v == 'NoRel':
                s['dup_with_norel'] += 1
    return s

for mode in [(True, False), (False, True), (True, True)]:
    print('mode intra=%s inter=%s:' % mode, dict(sorted(simulate(*mode).items())))
