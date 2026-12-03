"""Regenerate measured tables in report/sections/ilif.md from checked artifacts."""
import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path

from analysis.make_resource_table import load_card, validate
from analysis.slices import build_report
from eval import eval as evaluator
from models.ilif.scripts.summarize_reproduce_folds import load_runs


def table(headers, rows):
    def line(values):
        return '| ' + ' | '.join(str(v).replace('|', '\\|').replace('\n', ' ') for v in values) + ' |'
    return '\n'.join([line(headers), line(['---'] * len(headers))] + [line(r) for r in rows])


def generate(root):
    scopes = ('intra', 'inter', 'all')
    output = {}
    repro = []
    for binary, label, paper in [(True, 'Existence 2 lớp', (71.2, 59.1, 62.5)),
                                 (False, 'Direction 3 lớp', (60.0, 42.8, 47.8))]:
        runs = load_runs(root, binary)
        metric = 'existence' if binary else 'upstream_direction_sensitive'
        values = [[score['metrics'][s][metric]['f1'] * 100 for s in scopes] for _, score, _ in runs]
        repro.append([label + ' — công bố'] + ['{:.2f}'.format(x) for x in paper])
        repro.append([label + ' — nhóm, TB ± ĐLC'] + [
            '{:.2f} ± {:.2f}'.format(statistics.mean(v[i] for v in values),
                                   statistics.pstdev(v[i] for v in values)) for i in range(3)])
    output['reproduce'] = table(['Thiết lập / F1 (%)', 'Intra', 'Inter', 'All'], repro)
    output['reproduce'] += '\n\nTrung bình số học F1 qua năm fold; ĐLC tổng thể (`ddof=0`), khác micro benchmark.'
    pred, manifest = str(root / 'predictions/ilif'), str(root / 'data/manifest')
    benchmark = evaluator.evaluate(pred, manifest, [1, 2, 3, 4, 5])
    subset = evaluator.evaluate(pred, manifest, ['llm_subset'])
    for report, name in [(benchmark, 'ilif_manifest.json'), (subset, 'ilif_manifest_llm_subset.json')]:
        recorded = json.loads((root / 'report/tables' / name).read_text(encoding='utf-8'))
        if report['micro'] != recorded['micro'] or report['per_fold'] != recorded['per_fold']:
            raise ValueError('Shared evaluation differs from recorded report: ' + name)
    output['benchmark'] = table(['Phạm vi', 'Intra P/R/F1 (%)', 'Inter P/R/F1 (%)', 'All P/R/F1 (%)', 'Số cặp'], [
        [label] + [' / '.join('{:.2f}'.format(report['micro'][s][k]) for k in ('p', 'r', 'f1')) for s in scopes]
        + [report['micro']['all']['n_pairs']] for label, report in [('Micro 5 fold', benchmark), ('llm_subset', subset)]])
    f1s = [benchmark['per_fold'][str(i)]['all']['f1'] for i in range(1, 6)]
    output['benchmark'] += '\n\n' + table(['Fold'] + list(range(1, 6)) + ['TB ± ĐLC mẫu (n−1)'], [
        ['All F1 (%)'] + ['{:.2f}'.format(f) for f in f1s] + [
            '{:.2f} ± {:.2f}'.format(statistics.mean(f1s), statistics.stdev(f1s))]])
    cards = [load_card(root / 'runs/ilif_fold{}.yaml'.format(i)) for i in range(1, 6)]
    if any(validate(c) for c in cards):
        raise ValueError('Invalid benchmark run card')
    if len({(c['params']['total'], c['params']['trainable']) for c in cards}) != 1:
        raise ValueError('Parameter counts vary; review before summarizing')
    def interval(values, decimals=2):
        return ('{:.%df}–{:.%df}' % (decimals, decimals)).format(min(values), max(values))
    output['resources'] = table(['Phép đo benchmark, mỗi fold', 'Giá trị từ card'], [
        ['GPU', ', '.join(sorted({c['hardware']['gpu'] for c in cards}))],
        ['Tham số total / trainable', '{} / {}'.format(cards[0]['params']['total'], cards[0]['params']['trainable'])],
        ['Train (phút)', interval([c['time']['train_min'] for c in cards])],
        ['Một lượt infer test (giây)', interval([60 * c['time']['infer_min'] for c in cards])],
        ['Peak VRAM (GiB)', interval([c['peak_vram_gb'] for c in cards])]])
    with (root / 'analysis/annotations/ilif.csv').open(encoding='utf-8', newline='') as handle:
        annotations = list(csv.DictReader(handle))
    allowed = 'DIST IMPLICIT INDIRECT TEMPORAL COREF ITER_PROP LONG_DOC LABEL_NOISE OTHER'.split()
    if len(annotations) != 30 or any(not all(r.get(k, '').strip() for k in
            ('error_types', 'explanation', 'annotator')) for r in annotations):
        raise ValueError('Expected 30 completely annotated rows; merge W5-TV2-01 first')
    counts = Counter(t for r in annotations for t in r['error_types'].split(';'))
    if set(counts) - set(allowed):
        raise ValueError('Unknown error taxonomy code')
    def key(r):
        return tuple(r[k] for k in ('doc_id', 'e1', 'e2'))
    predictions = {key(r): r for r in map(json.loads, (root / 'predictions/ilif/llm_subset.jsonl').open(encoding='utf-8'))}
    for row in annotations:
        p = predictions[key(row)]
        if any(str(p[k]) != row[k] for k in ('pair_type', 'sent_dist', 'gold', 'pred')) or row['gold'] == row['pred']:
            raise ValueError('Annotation disagrees with predictions')
        labels = row['error_types'].split(';')
        if 'DIST' in labels and int(row['sent_dist']) < 6:
            raise ValueError('DIST requires sent_dist >= 6')
        if 'TEMPORAL' in labels and (row['gold'], row['pred']) != ('0', '1'):
            raise ValueError('TEMPORAL is restricted to false positives')
    fp = sum(r['gold'] == '0' and r['pred'] == '1' for r in annotations)
    intra = sum(r['pair_type'] == 'intra' for r in annotations)
    if fp != 15 or intra != 15:
        raise ValueError('Annotation sample balance changed')
    output['errors'] = 'Mẫu {} dòng: {} FP / {} FN; {} intra / {} inter.\n\n'.format(
        len(annotations), fp, len(annotations) - fp, intra, len(annotations) - intra)
    output['errors'] += table(['Mã taxonomy', 'Số dòng chứa mã'], [[t, counts[t]] for t in allowed])
    slices = build_report(pred, manifest, [1, 2, 3, 4, 5])['slices']
    output['errors'] += '\n\n' + table(['sent_dist, toàn bộ 5 fold', 'Số cặp', 'P (%)', 'R (%)', 'F1 (%)'], [
        [distance, m['n_pairs']] + ['{:.2f}'.format(m[k]) for k in ('p', 'r', 'f1')]
        for distance, m in slices['sent_dist'].items()])
    output['errors'] += '\n\n' + table(['Nguồn cặp dương, 5 fold', 'Số gold', 'Recall (%)'], [
        [name, m['n_gold'], '{:.2f}'.format(m['r'])] for name, m in slices['source'].items()])
    docs = {d['doc_id']: d for d in map(json.loads, (root / 'data/manifest/documents.jsonl').open(encoding='utf-8'))}
    # Manifest word tokens give a conservative lower bound on subwords; the guard may reject borderline documents.
    for row in annotations:
        if ('LONG_DOC' in row['error_types'].split(';')
                and sum(len(s) for s in docs[row['doc_id']]['sentences']) <= 512):
            raise ValueError('LONG_DOC requires more than 512 document tokens')
    chosen = [('3_10ecbplus', 'e29', 'e30'), ('1_14ecbplus', 'e2', 'e9'),
              ('5_1ecbplus', 'e2', 'e38'), ('1_10ecbplus', 'e20', 'e22'), ('4_5ecbplus', 'e6', 'e7')]
    by_key = {key(r): r for r in annotations}
    examples = []
    for doc_id, e1, e2 in chosen:
        row = by_key[(doc_id, e1, e2)]
        events = {e['event_id']: e for e in docs[doc_id]['events']}
        examples.append('- `{}` `{}/{}` ({} / {}; gold={}, pred={}; {}): {}'.format(
            doc_id, e1, e2, events[e1]['trigger'], events[e2]['trigger'], row['gold'], row['pred'],
            row['error_types'], row['explanation']))
    output['examples'] = '\n\n'.join(examples)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--check', action='store_true', help='fail if the generated blocks are stale')
    args = parser.parse_args()
    path = args.root / 'report/sections/ilif.md'
    original = path.read_text(encoding='utf-8')
    report = original
    for name, value in generate(args.root).items():
        start = '<!-- generated:{}:start -->'.format(name)
        end = '<!-- generated:{}:end -->'.format(name)
        if report.count(start) != 1 or report.count(end) != 1:
            raise ValueError('Missing or duplicate report marker: ' + name)
        before, remainder = report.split(start)
        _, after = remainder.split(end)
        report = before + start + '\n' + value + '\n' + end + after
    if args.check:
        if report != original:
            raise SystemExit('Report tables are stale; rerun without --check')
        print('OK: report tables match evidence, shared evaluation, run cards and annotations')
    else:
        path.write_text(report, encoding='utf-8')
        print('Updated ' + str(path))


if __name__ == '__main__':
    main()
