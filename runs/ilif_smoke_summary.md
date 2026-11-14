# Bằng chứng smoke test iLIF — W1-TV2-03

Nguồn: Drive ZIP người chạy cung cấp; chọn lần `smoke_20261113_165851`, không trộn hai lần chạy.

Colab Tesla T4, Python 3.7.16, BERT-base-uncased; fold 1, seed 209, 1 epoch, batch size 1.

| Chỉ số | Giá trị |
| --- | ---: |
| Train (phút) | 3.0688565519499993 |
| Test inference (phút; không gồm dev) | 0.4234895219000009 |
| Wall time (giây) | 271.488208829 |
| Peak VRAM (GiB, torch allocated) | 7.882505416870117 |
| Tham số tổng / trainable | 115393539 / 115393539 |
| train F1 (%) | 18.178939 |
| test F1 (%) | 28.270677 |
| valid F1 (%) | 24.922505 |

Các số thời gian/VRAM/tham số lấy nguyên từ run card; F1 trích từ log, quy đổi %.
Metric upstream nhạy chiều; dòng ‘5-Fold Avg’ chỉ tổng kết một fold đang chạy.

## Trích log gốc để dán vào PR

```text
2026-11-13 17:02:23,801 Epoch1: Train Loss 0.1684992015737319 R 0.14058290472691648 P 0.257168458781362 F 0.1817893903404592
2026-11-13 17:02:49,212 Epoch1: Test Loss 0.20227263820298175 R 0.2211764705882353 P 0.39166666666666666 F 0.2827067669172933 intra{'epoch': 1, 'p': 0.5945945945892379, 'r': 0.23999999999912727, 'f1': 0.34196891150558406} cross{'epoch': 1, 'p': 0.33062330623216635, 'r': 0.21217391304310926, 'f1': 0.2584745757944489}
2026-11-13 17:03:22,107 Epoch1: Valid Loss 0.08429051145911216 R 0.3688073394495413 P 0.18820224719101122 F 0.24922504649721017 intra{'epoch': 1, 'p': 0.48322147650682407, 'r': 0.40909090908858475, 'f1': 0.4430769225776474} cross{'epoch': 1, 'p': 0.1403699673556688, 'r': 0.34959349593401196, 'f1': 0.20031055859707259}
2026-11-13 17:03:22,108 Fold 1: R 0.2211764705882353 P 0.39166666666666666 F 0.2827067669172933 intra{'epoch': 1, 'p': 0.5945945945892379, 'r': 0.23999999999912727, 'f1': 0.34196891150558406} cross{'epoch': 1, 'p': 0.33062330623216635, 'r': 0.21217391304310926, 'f1': 0.2584745757944489}
[17:03:25] Train fold 1 / epoch 1: END — exit code 0, elapsed 274.0s
```

## Giới hạn truy vết

`repo_commit=null` là giá trị gốc: chạy từ ZIP không có Git HEAD. Không gán hash đoán vào lần chạy cũ.
Run card ghi đường dẫn checkpoint và status=completed sau torch.save; ZIP cung cấp không có epoch1.pt nên chưa kiểm hash/nạp lại checkpoint.
Log nguyên byte nằm trong evidence/ilif_smoke/; manifest.json ghi member ZIP và SHA256.

## Lệnh tái sinh

```bash
python -m models.ilif.scripts.import_smoke_evidence --archive <Drive-ZIP> --run smoke_20261113_165851 --session 20261113_165557_401530 --template-ref e3c3f29662b29ff75de0ac6448b6b1390137600d
```
