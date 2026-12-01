"""Score distribution and decision-threshold analysis for report section 3.1 (PR #38).

Reproduces, from files in the repo, every number of the "Phân bố `score` của cặp Inter" table and of points 2-5
in report/sections/reproduce_diffusECI.md section 3.1.

Part 1 (test, predictions/<model>/fold<k>.jsonl only): per fold and model, Inter AUC, median score of Inter gold
positives, FN at 0.5 (and how many have score < 0.1), Inter F1 at 0.5 and at the best threshold chosen ON TEST
(diagnostic only), pooled 5-fold best Inter threshold.

Part 2 (dev, --dev-dir): pairs_dev.jsonl of predict_pairs.py --split dev for the best checkpoint of each fold
(runs/evidence/diffusECI_dev_preds/fold<k>.pairs_dev.jsonl). Both directions are merged with
adapters/to_predictions.py (score = max), the threshold with the best dev Intra+Inter F1 is chosen (ties: closest to
0.5), then applied to test. Also one threshold per pair type, and dev Inter recall / median / AUC.

Thresholds are swept over 0.01..0.99 step 0.01, pred = score >= threshold. P/R/F1 are micro over the folds (TP, FP,
FN summed), in %, as eval/eval.py; at threshold 0.5 the script checks that it reproduces pred of the fold files.

    python -m models.diffusECI.scripts.score_threshold --dev-dir runs/evidence/diffusECI_dev_preds
    python -m models.diffusECI.scripts.score_threshold --no-dev          # part 1 only
"""
import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from models.diffusECI.adapters import to_predictions

FOLDS = (1, 2, 3, 4, 5)
MODELS = ('diffusECI', 'roberta_base')
GRID = [round(i / 100, 2) for i in range(1, 100)]
TYPES = ('intra', 'inter')
Row = Dict[str, object]


def read_jsonl(path: Path) -> List[Row]:
    """Read a .jsonl file into a list of dicts."""
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def counts(rows: Iterable[Row], threshold: float) -> Tuple[int, int, int]:
    """TP, FP, FN with pred = score >= threshold."""
    tp = fp = fn = 0
    for r in rows:
        pred = r['score'] >= threshold
        if pred and r['gold']:
            tp += 1
        elif pred:
            fp += 1
        elif r['gold']:
            fn += 1
    return tp, fp, fn


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """P, R, F1 in %, rounded to 2 decimals like eval/eval.py."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(100 * p, 2), round(100 * r, 2), round(100 * f, 2)


def micro(groups: Sequence[Sequence[Row]], thresholds: Sequence[float]) -> Tuple[float, float, float]:
    """Micro P/R/F1 over row groups, each group with its own threshold."""
    tot = [0, 0, 0]
    for rows, t in zip(groups, thresholds):
        for i, c in enumerate(counts(rows, t)):
            tot[i] += c
    return prf(*tot)


def best_threshold(rows: Sequence[Row]) -> Tuple[float, float]:
    """Threshold of the grid with the best F1 (exact, unrounded); ties -> closest to 0.5, then lower."""
    def key(t: float) -> Tuple[float, float, float]:
        tp, fp, fn = counts(rows, t)
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        return (-f1, abs(t - 0.5), t)
    t = min(GRID, key=key)
    return t, prf(*counts(rows, t))[2]


def auc(rows: Sequence[Row]) -> float:
    """P(score of a random gold positive > score of a random gold negative), ties count one half."""
    ranked = sorted(rows, key=lambda r: r['score'])
    pos = sum(1 for r in rows if r['gold'])
    neg = len(rows) - pos
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j]['score'] == ranked[i]['score']:
            j += 1
        mid = (i + 1 + j) / 2  # average 1-based rank of the tie block
        rank_sum += mid * sum(1 for r in ranked[i:j] if r['gold'])
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def inter(rows: Sequence[Row]) -> List[Row]:
    """Inter-sentence pairs only."""
    return [r for r in rows if r['pair_type'] == 'inter']


def describe(rows: Sequence[Row]) -> Dict[str, object]:
    """Inter-pair statistics of one fold file at threshold 0.5."""
    rows = inter(rows)
    pos = [r['score'] for r in rows if r['gold']]
    fn = [s for s in pos if s < 0.5]
    return {'auc': round(auc(rows), 3), 'median_pos': round(statistics.median(pos), 3),
            'recall_05': prf(*counts(rows, 0.5))[1], 'fn_05': len(fn), 'fn_below_01': sum(s < 0.1 for s in fn)}


def test_part(pred_root: Path) -> Dict[str, object]:
    """Part 1: score distribution on test and thresholds chosen on test (diagnostic)."""
    out = {}  # type: Dict[str, object]
    for model in MODELS:
        folds = {k: read_jsonl(pred_root / model / f'fold{k}.jsonl') for k in FOLDS}
        bad = sum(r['pred'] != int(r['score'] >= 0.5) for rows in folds.values() for r in rows)
        if bad:
            raise ValueError(f'{model}: {bad} rows with pred != (score >= 0.5)')
        per_fold = {}
        for k, rows in folds.items():
            t, f1 = best_threshold(inter(rows))
            tp, fp, fn = counts(inter(rows), t)
            per_fold[k] = dict(describe(rows), f1_inter_05=prf(*counts(inter(rows), 0.5))[2],
                               best_test_threshold=t, f1_inter_best=f1, prf_inter_best=prf(tp, fp, fn))
        pooled = [r for rows in folds.values() for r in inter(rows)]
        t, f1 = best_threshold(pooled)
        out[model] = {
            'folds': per_fold,
            'pooled_inter': {'pos_below_01': sum(r['gold'] and r['score'] < 0.1 for r in pooled),
                             'pos': sum(r['gold'] for r in pooled),
                             'neg_below_01': sum(not r['gold'] and r['score'] < 0.1 for r in pooled),
                             'neg': sum(not r['gold'] for r in pooled),
                             'f1_05': prf(*counts(pooled, 0.5))[2],
                             'best_test_threshold': t, 'f1_best': f1},
            'micro_all_05': micro(list(folds.values()), [0.5] * len(FOLDS)),
        }
    return out


def dev_part(pred_root: Path, dev_dir: Path, manifest: Path) -> Dict[str, object]:
    """Part 2: thresholds chosen on dev (DiffusECI-base), applied to test."""
    test = {k: read_jsonl(pred_root / 'diffusECI' / f'fold{k}.jsonl') for k in FOLDS}
    dev = {}
    for k in FOLDS:
        raw = read_jsonl(dev_dir / f'fold{k}.pairs_dev.jsonl')
        dev[k], _ = to_predictions.convert(raw, manifest, k, cover='dev_topics')
    per_fold, t_all, t_by_type = {}, [], []
    for k in FOLDS:
        t, dev_f1 = best_threshold(dev[k])
        by_type = {pt: best_threshold([r for r in dev[k] if r['pair_type'] == pt])[0] for pt in TYPES}
        t_all.append(t)
        t_by_type.append(by_type)
        per_fold[k] = {'dev_threshold': t, 'dev_f1_all': dev_f1, 'dev_thresholds_by_type': by_type,
                       'dev_inter': describe(dev[k]),
                       'test_f1_all_05': micro([test[k]], [0.5])[2],
                       'test_f1_all_dev_threshold': micro([test[k]], [t])[2]}
    split = []  # (rows, threshold) per fold and pair type
    for k, by_type in zip(FOLDS, t_by_type):
        split += [([r for r in test[k] if r['pair_type'] == pt], by_type[pt]) for pt in TYPES]
    return {'folds': per_fold,
            'test_micro_05': micro(list(test.values()), [0.5] * len(FOLDS)),
            'test_micro_dev_threshold': micro(list(test.values()), t_all),
            'test_micro_dev_threshold_by_type': micro([g for g, _ in split], [t for _, t in split])}


def main(argv: Optional[List[str]] = None) -> int:
    """Print the analysis as JSON (and optionally write it to --out)."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pred-root', type=Path, default=Path('predictions'))
    ap.add_argument('--manifest', type=Path, default=Path('data/manifest'))
    ap.add_argument('--dev-dir', type=Path, default=Path('runs/evidence/diffusECI_dev_preds'))
    ap.add_argument('--no-dev', action='store_true', help='part 1 only (no dev predictions needed)')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args(argv)
    result = {'test': test_part(args.pred_root)}
    if not args.no_dev:
        result['dev_threshold'] = dev_part(args.pred_root, args.dev_dir, args.manifest)
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.out:
        args.out.write_text(text + '\n', encoding='utf-8')
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
