"""Generate the W3-TV2-07 same-fold comparison from verified evidence."""
import argparse
import json
from pathlib import Path


def summarize(default_card, binary_card, binary_score, preflight):
    old = json.loads(Path(default_card).read_text())
    new = json.loads(Path(binary_card).read_text())
    score = json.loads(Path(binary_score).read_text())
    check = json.loads(Path(preflight).read_text())
    if not score['complete'] or new['hyperparameters']['no_of_classes'] != 2:
        raise ValueError('Expected completed binary training')
    for key in ('fold', 'seed', 'epochs', 'upstream_commit'):
        if old[key] != new[key]:
            raise ValueError('Protocol mismatch: ' + key)
    differences = {k for k in old['hyperparameters'].keys() | new['hyperparameters'].keys()
                   if old['hyperparameters'].get(k) != new['hyperparameters'].get(k)}
    if differences != {'no_of_classes'}:
        raise ValueError('Unexpected hyperparameter differences')
    scopes = ('intra', 'inter', 'all')
    before = {k: old['results']['test'][k]['existence']['f1'] * 100 for k in scopes}
    after = {k: score['metrics'][k]['existence']['f1'] * 100 for k in scopes}
    paper = dict(zip(scopes, (71.2, 59.1, 62.5)))
    for k in scopes:
        if score['metrics'][k]['existence'] != score['metrics'][k]['upstream_direction_sensitive']:
            raise ValueError('Binary existence/upstream mismatch; report to TV4')
    lines = [
        '2. **Thiết lập 3 lớp so với 2 lớp. [Đã đo — W3-TV2-07]** '
        'Đối chứng dùng nguyên pickle tác giả `data/database/exist/` (nhãn 0/1), '
        '`--no_of_classes 2`, giữ seed, fold, cấu hình README và chọn checkpoint theo dev.',
        '',
        '| Thiết lập | Epoch chọn theo dev | Intra F1 (%) | Inter F1 (%) | Intra+Inter F1 (%) |',
        '| --- | ---: | ---: | ---: | ---: |',
        '| Công bố Existence, trung bình 5 fold | — | 71.20 | 59.10 | 62.50 |',
        '| 3 lớp rồi gộp, fold 1 | {} | {} |'.format(old['best_epoch'], ' | '.join('{:.2f}'.format(before[k]) for k in scopes)),
        '| 2 lớp, bộ exist/, fold 1 | {} | {} |'.format(new['best_epoch'], ' | '.join('{:.2f}'.format(after[k]) for k in scopes)),
        '| Chênh 2 lớp − 3 lớp (điểm F1) | — | {} |'.format(' | '.join('{:+.2f}'.format(after[k] - before[k]) for k in scopes)),
        '| Chênh 2 lớp − công bố (điểm F1) | — | {} |'.format(' | '.join('{:+.2f}'.format(after[k] - paper[k]) for k in scopes)),
        '',
        'Split native KFold seed 209 trùng tài liệu và thứ tự fold 1 mặc định: {} train / {} test / {} dev. '
        'So {} cặp không thứ tự: thêm {}, thiếu {}, khác nhãn nhị phân {}, khác loại cặp {}; '
        '{} cặp đảo thứ tự. Bộ exist/ giữ nguyên thứ tự cặp của tác giả, không sắp xếp lại đầu vào.'.format(
            *[len(check['split_documents'][k]) for k in ('train', 'test', 'dev')],
            *[check['comparison'][k] for k in ('pairs', 'added_pairs', 'missing_pairs', 'changed_binary_labels', 'changed_pair_types', 'reversed_pairs')]),
        '',
        'Đã kiểm đủ {} epoch, {} cặp test mỗi epoch; gold/pred chỉ thuộc 0/1. '
        'Existence và metric upstream trùng trên cả ba phạm vi. Best dev F1 = {:.2f}%, '
        'test all P/R/F1 = {:.2f}/{:.2f}/{:.2f}%. '.format(
            score['epochs'], score['metrics']['all']['pairs'], new['best_dev_f1'] * 100,
            *[score['metrics']['all']['existence'][k] * 100 for k in ('precision', 'recall', 'f1')]) +
        'Kết quả cho thấy khác thiết lập train 3 lớp rồi gộp và train trực tiếp bộ exist/ '
        'giải thích một phần chênh lệch trên fold 1. Đây là một fold, không phải trung bình 5 fold; '
        'khác số lớp và thứ tự đầu cặp thay đổi đồng thời, hai run chạy trên hai phiên/môi trường GPU, '
        'nên không quy toàn bộ mức tăng riêng cho số lớp.',
        '',
        'Nguồn: [run card](../../runs/ilif_repro_exist_fold1.yaml), '
        '[scorer độc lập](../../runs/evidence/ilif_repro_exist_fold1/existence_verified.json), '
        '[audit](../../runs/evidence/ilif_repro_exist_fold1/audit.json), '
        '[split/cặp/nhãn](../../runs/evidence/ilif_repro_exist_fold1/preflight.json). '
        'Bảng và số trong mục này sinh bởi `models.ilif.scripts.summarize_reproduce_exist`; '
        'lệnh tái sinh nằm trong README evidence.',
        '',
    ]
    return '\n'.join(lines).rstrip() + '\n'


def results_section(default_card, binary_card, binary_score):
    old = json.loads(Path(default_card).read_text())
    new = json.loads(Path(binary_card).read_text())
    score = json.loads(Path(binary_score).read_text())
    scopes = ('intra', 'inter', 'all')

    def row(label, values):
        return '| ' + label + ' | ' + ' | '.join('{:.2f}'.format(v) for v in values) + ' |'

    direction = [old['results']['test'][k]['upstream_direction_sensitive']['f1'] * 100 for k in scopes]
    existence = [score['metrics'][k]['existence']['f1'] * 100 for k in scopes]
    merged = [old['results']['test'][k]['existence']['f1'] * 100 for k in scopes]
    command = '`python3 -m models.ilif.scripts.summarize_reproduce_exist`'
    return '\n'.join([
        '## 3. Kết quả reproduce (F1, %)', '',
        '### Causality Direction — train 3 lớp', '',
        '| Nguồn / thiết lập | Intra | Inter | Intra+Inter |',
        '| --- | ---: | ---: | ---: |',
        row('Công bố Direction, trung bình 5 fold', (60.0, 42.8, 47.8)),
        row('3 lớp, fold 1, metric upstream nhạy chiều', direction), '',
        'Lệnh sinh bảng: ' + command + '. Nguồn: `runs/ilif_repro_fold1.yaml` '
        'và scorer độc lập của run ba lớp. Test checkpoint epoch {} được chọn theo dev; '
        'không so metric Direction với số công bố Existence.'.format(old['best_epoch']), '',
        '### Causality Existence — train 2 lớp trên bộ exist/', '',
        '| Nguồn / thiết lập | Intra | Inter | Intra+Inter |',
        '| --- | ---: | ---: | ---: |',
        row('Công bố Existence, trung bình 5 fold', (71.2, 59.1, 62.5)),
        row('2 lớp exist/, fold 1 — kết quả chính', existence),
        row('3 lớp rồi gộp, fold 1 — khác thiết lập, chỉ tham khảo', merged), '',
        'Lệnh sinh bảng: ' + command + '. Nguồn: `runs/ilif_repro_exist_fold1.yaml` '
        'và `runs/evidence/ilif_repro_exist_fold1/existence_verified.json`; dòng tham khảo '
        'lấy từ run card ba lớp. Cả hai run đủ 30 epoch, chọn checkpoint theo dev topic 37/41: '
        'epoch {} cho ba lớp, epoch {} cho hai lớp. Existence hai lớp trùng metric upstream. '
        'Số công bố là trung bình 5 fold; kết quả nhóm ở đây chỉ là fold 1, '
        'không phải micro qua 5 fold và không dùng để kết luận độ biến thiên qua fold.'.format(
            old['best_epoch'], new['best_epoch']), '',
    ]) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--default-card', type=Path, default=Path('runs/ilif_repro_fold1.yaml'))
    parser.add_argument('--binary-card', type=Path, default=Path('runs/ilif_repro_exist_fold1.yaml'))
    parser.add_argument('--evidence', type=Path, default=Path('runs/evidence/ilif_repro_exist_fold1'))
    parser.add_argument('--report', type=Path, default=Path('report/sections/reproduce_ilif.md'))
    args = parser.parse_args()
    text = summarize(args.default_card, args.binary_card, args.evidence / 'existence_verified.json', args.evidence / 'preflight.json')
    (args.evidence / 'comparison.md').write_text(text)
    report = args.report.read_text()
    heading = '2. **Thiết lập 3 lớp so với 2 lớp.'
    if heading not in report:
        heading = '2. **Ba lớp khi train rồi gộp existence.'
    start = report.index(heading)
    end = report.index('3. **Metric upstream', start)
    report = report[:start] + text + '\n' + report[end:]
    start = report.index('## 3. Kết quả reproduce')
    end = report.index('### Dev existence bổ sung', start)
    report = report[:start] + results_section(args.default_card, args.binary_card, args.evidence / 'existence_verified.json') + '\n' + report[end:]
    args.report.write_text(report)


if __name__ == '__main__':
    main()
