"""Regenerate the verified iLIF benchmark table and reproduce-gold crosscheck."""
from pathlib import Path

from models.ilif.adapters.to_predictions import read_jsonl
from models.ilif.scripts.import_manifest_results import read, require, write


def reproduce_crosscheck(repo):
    gate = read(repo / 'runs/evidence/ilif_manifest_preflight/v09_check.json')
    known = {(r['doc_id'], r['e1'], r['e2']): r for r in gate['differences']}
    pairs = {(r['doc_id'], r['e1'], r['e2']): r for r in read_jsonl(repo / 'data/checks/manifest_v0.9/pairs.jsonl')}
    rows = read_jsonl(repo / 'runs/evidence/ilif_repro_fold1/predictions/ilif/fold1.jsonl')
    actual = {(r['doc_id'], r['e1'], r['e2']): r for r in rows
              if r['gold'] != pairs[(r['doc_id'], r['e1'], r['e2'])]['label']}
    docs = {r['doc_id'] for r in rows}
    expected = {k: v for k, v in known.items() if k[0] in docs}
    require(actual.keys() == expected.keys() and len(actual) == 110 and len(known) == 261,
            'Reproduce label disagreement set changed')
    require(all(v['gold'] == known[k]['original'] and pairs[k]['label'] == known[k]['manifest'] for k, v in actual.items()),
            'Reproduce original/manifest labels differ from known check')
    result = dict(known_total=261, reproduce_test_pairs=len(rows), reproduce_test_documents=len(docs),
                  test_label_disagreements=110, known_differences_on_reproduce_test=len(expected), unexpected_differences=0,
                  author_export_sha256=gate['author_export_sha256'],
                  method='Exact (doc_id,e1,e2) set and original/manifest labels; no training or gold changes')
    write(repo / 'runs/evidence/ilif_manifest_preflight/repro_gold_crosscheck.json', result)


def summarize(repo):
    result = read(repo / 'report/tables/ilif_manifest.json')
    cards = [read(repo / 'runs/ilif_fold{}.yaml'.format(k)) for k in range(1, 6)]
    text = ['# iLIF — ESC v1.5, 5 fold (verified 25/11/2026)', '',
            'Manifest v1.0; split theo topic, dev 37/41; seed 209, 30 epoch; best theo dev existence F1 (hòa chọn sau).',
            'Đánh giá bằng `eval.eval`, cộng TP/FP/FN rồi tính micro; không lấy trung bình F1 từng fold.', '',
            '| Fold | Best epoch | Test pairs | F1 intra % | F1 inter % | F1 all % | Train min | Dev min | Test infer min | Peak VRAM GiB | Platform cuối |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for card in cards:
        k = card['fold']; m = result['per_fold'][str(k)]; t = card['time']
        text.append('| {} | {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {} |'.format(
            k, card['best_epoch'], m['all']['n_pairs'], m['intra']['f1'], m['inter']['f1'], m['all']['f1'],
            t['train_min'], t['dev_min'], t['infer_min'], card['peak_vram_gb'], card['hardware']['platform']))
    text += ['', '| Micro 5 fold | P % | R % | F1 % | TP | FP | FN | Pairs |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for group in ('intra', 'inter', 'all'):
        m = result['micro'][group]
        text.append('| {} | {:.2f} | {:.2f} | {:.2f} | {} | {} | {} | {} |'.format(group,m['p'],m['r'],m['f1'],m['tp'],m['fp'],m['fn'],m['n_pairs']))
    text += ['', '## Kiểm chứng và tài nguyên', '',
             '- Đã tải đủ năm archive epoch 30; SHA256/MD5/size khớp receipt và metadata server. Không load/unpickle checkpoint tensors.',
             '- Dự đoán raw được đổi lại bằng adapter rồi so từng dòng với contract đã lưu; gold/cặp/split/event map đúng manifest. Score là `1-P(NONE)`, không null.',
             '- Cả năm file fold và `llm_subset.jsonl` qua validator: 0 lỗi, 0 cảnh báo; không thiếu cặp. Subset trích đúng từ fold 1.',
             '- Metrics dev/test được tính lại từ raw; TP/FP/FN khớp scorer chung và evaluation trong archive. Source hashes được kiểm tại commit thực tế của từng run.',
             '- Card chuẩn hóa chỉ thay đường dẫn checkpoint/log thành nơi truy cập được và ghi ACK epoch 30; card nguyên byte trước ACK vẫn được giữ trong evidence.',
             '- Tất cả run dùng Tesla T4. Fold 1 chạy Colab; fold 2 bắt đầu trên Colab và tiếp tục Kaggle; fold 3–5 chạy Kaggle. Card/session lưu lịch sử và môi trường thực tế.',
             '- `train_min` và `dev_min` là thời gian tích lũy qua các phiên; `infer_min` chỉ lần suy luận test cuối. Không suy diễn tổng wall time hoặc gán toàn bộ fold 2 cho Kaggle.',
             '- Cấu hình phần cứng/params trong `runs/ilif_fold*.yaml`; bảng riêng ở `ilif_resources.md`. Không trộn số benchmark v1.5 với reproduce v0.9.', '',
             '## Tái kiểm', '', '```bash',
             'python3 -m models.ilif.scripts.import_manifest_results --input-dir /tmp/ilif-w3-completed',
             'python3 -m eval.validate_predictions predictions/ilif/*.jsonl --manifest data/manifest',
             'python3 -m eval.eval --pred predictions/ilif --manifest data/manifest --folds 1,2,3,4,5 --out /tmp/ilif_eval.json',
             'python3 -m eval.eval --pred predictions/ilif --manifest data/manifest --subset llm_subset --out /tmp/ilif_subset_eval.json',
             'python3 -m models.ilif.scripts.summarize_manifest_results', '```', '',
             'Để lấy lại evidence từ Drive, dùng `collect_manifest_results --oauth-file <file-riêng-ngoài-repo> --output-dir /tmp/ilif-w3-completed` trong môi trường có Google client đã dùng bởi notebook. Thư mục output phải trống; importer cần bản clone có đủ các commit thực tế của run để kiểm source hashes. Không đưa credential JSON vào repo/log/chat.', '',
             'Evidence: `runs/evidence/ilif_manifest/fold1..5/` giữ raw predictions, run log, card, receipt và bảng hash từng artifact. Binary last/best giữ trên Drive theo link trong card; việc thu thập chỉ đọc, không di chuyển/xóa dữ liệu Drive.', '',
             'Có AI hỗ trợ code, kiểm chứng CPU và báo cáo; TV2 thực thi 5 fold GPU trên Colab/Kaggle. Không chạy train mới khi thu thập kết quả.']
    path = repo / 'report/tables/ilif_manifest.md'
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write('\n'.join(text) + '\n')
    reproduce_crosscheck(repo)


if __name__ == '__main__':
    summarize(Path(__file__).resolve().parents[3])
