"""Generate W3-TV2-06 five-fold comparisons and checkpoint diagnostics."""
import argparse
import json
from pathlib import Path
import statistics

SCOPES = ('intra', 'inter', 'all')
COMMAND = '`python3 -m models.ilif.scripts.summarize_reproduce_folds`'


def load_runs(root, binary):
    runs = []
    for fold in range(1, 6):
        stem = 'ilif_repro_{}fold{}'.format('exist_' if binary else '', fold)
        card = json.loads((root / 'runs' / (stem + '.yaml')).read_text())
        if runs and (card['hyperparameters'] != runs[0][0]['hyperparameters']
                     or card['upstream_commit'] != runs[0][0]['upstream_commit']
                     or card['data_sha256'] != runs[0][0]['data_sha256']):
            raise ValueError('Configuration differs from fold 1: ' + stem)
        evidence = root / 'runs/evidence' / stem
        score = json.loads((evidence / 'existence_verified.json').read_text())
        audit = json.loads((evidence / 'audit.json').read_text())
        if (not score['complete'] or score['fold'] != fold or card['epochs'] != 30
                or card['seed'] != 209 or card['hyperparameters']['no_of_classes'] != (2 if binary else 3)):
            raise ValueError('Incomplete or incompatible run: ' + stem)
        if audit['checks'].get('epochs_metrics_recomputed', audit['checks']['epochs_candidate_gold_verified']) != 30:
            raise ValueError('Missing full audit: ' + stem)
        if card['results']['test'] != score['metrics']:
            raise ValueError('Card/scorer mismatch: ' + stem)
        if binary and any(m['existence'] != m['upstream_direction_sensitive'] for m in score['metrics'].values()):
            raise ValueError('Binary metric mismatch; report to TV4')
        individual = [evidence / 'epoch{}.metrics.json'.format(i) for i in range(1, 31)]
        aggregate = evidence / 'epoch_metrics.json'
        if aggregate.exists():
            epochs = json.loads(aggregate.read_text())
            if len(epochs) != 30 or [v['epoch'] for v in epochs] != list(range(1, 31)):
                raise ValueError('Incomplete epoch metrics: ' + stem)
            if all(p.exists() for p in individual):
                raw = [json.loads(p.read_text()) for p in individual]
                if epochs != [dict(value, epoch=i) for i, value in enumerate(raw, 1)]:
                    raise ValueError('Aggregated epoch metrics differ: ' + stem)
            elif fold != 1:
                raise ValueError('Missing original epoch files: ' + stem)
        else:
            epochs = [json.loads(p.read_text()) for p in individual]
        selected = max(range(30), key=lambda i: (epochs[i]['upstream_valid'][3], i)) + 1
        if selected != card['best_epoch']:
            raise ValueError('Checkpoint not chosen by dev: ' + stem)
        runs.append((card, score, epochs))
    return runs


def table(runs, paper, metric):
    values = [[s['metrics'][k][metric]['f1'] * 100 for k in SCOPES] for _, s, _ in runs]
    means = [statistics.mean(v[i] for v in values) for i in range(3)]
    stds = [statistics.pstdev(v[i] for v in values) for i in range(3)]
    lines = ['| Nguồn / thiết lập | Intra | Inter | Intra+Inter |', '| --- | ---: | ---: | ---: |',
             '| Công bố, trung bình 5 fold | ' + ' | '.join('{:.2f}'.format(x) for x in paper) + ' |']
    for i, row in enumerate(values, 1):
        lines.append('| Fold {} | {} |'.format(i, ' | '.join('{:.2f}'.format(x) for x in row)))
    lines.append('| Trung bình ± độ lệch chuẩn | ' + ' | '.join('{:.2f} ± {:.2f}'.format(m, s) for m, s in zip(means, stds)) + ' |')
    lines.append('| Trung bình − công bố (điểm F1) | ' + ' | '.join('{:+.2f}'.format(m-p) for m, p in zip(means, paper)) + ' |')
    lines += ['', 'Lệnh sinh bảng: ' + COMMAND + '. Trung bình số học F1 từng fold như upstream '
              '`main.py:233–247`; độ lệch chuẩn tổng thể (`ddof=0`), không phải micro qua fold.', '']
    return lines, means, values


def build(root):
    binary = load_runs(root, True)
    direction = load_runs(root, False)
    lines = ['## 3. Kết quả reproduce (F1, %)', '', '### Causality Direction — train 3 lớp', '']
    rows, _, _ = table(direction, (60.0, 42.8, 47.8), 'upstream_direction_sensitive')
    lines += rows + ['Nguồn: `runs/ilif_repro_fold<k>.yaml` và `runs/evidence/ilif_repro_fold<k>/`. '
                     'Fold 2–5 là phần tùy chọn của W3-TV2-06, đã chạy đủ và kiểm chứng.', '',
                     '### Causality Existence — train 2 lớp trên bộ exist/', '']
    rows, means, values = table(binary, (71.2, 59.1, 62.5), 'existence')
    lines += rows + ['Nguồn: `runs/ilif_repro_exist_fold<k>.yaml` và `runs/evidence/ilif_repro_exist_fold<k>/`. '
                     'Cả 5 fold đủ 30 epoch, chọn theo dev; existence trùng metric upstream ở cả ba phạm vi. '
                     'Run 3 lớp rồi gộp fold 1 ({:.2f}% all) khác thiết lập, chỉ tham khảo.'.format(
                         direction[0][1]['metrics']['all']['existence']['f1'] * 100), '',
                     '### Chọn epoch — phân tích chẩn đoán', '',
                     '| Thiết lập | Fold | Epoch theo dev | Test all F1 tại epoch dev (%) | Epoch test tốt nhất | Test all F1 cao nhất (%) | Chênh (điểm F1) |',
                     '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for label, runs, metric in [('Existence 2 lớp', binary, 'existence'), ('Direction 3 lớp', direction, 'upstream_direction_sensitive'), ('3 lớp gộp — chỉ tham khảo', direction, 'existence')]:
        for card, score, epochs in runs:
            best = max(range(30), key=lambda i: epochs[i]['test']['all'][metric]['f1'])
            actual = score['metrics']['all'][metric]['f1'] * 100
            oracle = epochs[best]['test']['all'][metric]['f1'] * 100
            lines.append('| {} | {} | {} | {:.2f} | {} | {:.2f} | {:+.2f} |'.format(label, card['fold'], card['best_epoch'], actual, best+1, oracle, oracle-actual))
    lines += ['', 'Lệnh sinh bảng: ' + COMMAND + '. Nguồn: `epoch_metrics.json` nếu có, '
              'đối chiếu với từng `epochN.metrics.json` còn lưu; Direction fold 1 giữ file gộp lịch sử. '
              'Epoch test cao nhất chỉ để chẩn đoán; '
              'không chọn lại checkpoint hoặc dùng số này làm kết quả reproduce. Nếu hòa test, liệt kê epoch đầu tiên.', '']
    fold_effect = ('1. **Số fold và seed. [Đã đo — W3-TV2-06]** Đủ 5 fold native KFold seed 209. '
                   'Fold 1 Existence trừ trung bình 5 fold (Intra/Inter/All): {} điểm F1. '
                   'Đã đo biến thiên qua fold bằng bảng mục 3; chưa đo nhiều seed. '
                   'Mỗi fold chạy riêng nên RNG khác CV tuần tự upstream; giữ nguyên giao thức, không sửa split.\n').format(
                       ' / '.join('{:+.2f}'.format(v-m) for v, m in zip(values[0], means)))
    return '\n'.join(lines), fold_effect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args()
    results, effect = build(args.root)
    path = args.root / 'report/sections/reproduce_ilif.md'
    report = path.read_text()
    start = report.index('## 3. Kết quả reproduce')
    end = report.index('### Dev existence bổ sung', start)
    report = report[:start] + results + '\n' + report[end:]
    start = report.index('1. **Số fold và seed.')
    end = report.index('2. **Thiết lập 3 lớp', start)
    report = report[:start] + effect + '\n' + report[end:]
    path.write_text(report)


if __name__ == '__main__':
    main()
