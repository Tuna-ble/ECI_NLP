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
        '2. **Ba lớp khi train rồi gộp existence. [Đã đo — W3-TV2-07]** '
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
    start = report.index('2. **Ba lớp khi train rồi gộp existence.')
    end = report.index('3. **Metric upstream', start)
    args.report.write_text(report[:start] + text + '\n' + report[end:])


if __name__ == '__main__':
    main()
