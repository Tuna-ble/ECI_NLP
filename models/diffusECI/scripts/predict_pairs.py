"""Export per-pair predictions of a DiffusECI checkpoint in the original (upstream) setting.

Why this script exists:
- upstream only prints an aggregate F1 and its test loader shuffles (data_modules.py:203-212);
- the tokenized cache drops doc and event ids (data_modules.py:36-93, `transfrom`).
TV4 decided (2026-11-14) that Intra / Inter numbers come from filtering per-pair predictions of
the single intra_inter run by pair_type, so every prediction must keep its ids.

The examples are rebuilt with the upstream code itself: the same `load()` split
(data_preparer.py:126-159, seed 1741 like main.py:59) and `EREDataModule.transfrom`, called one
document at a time so that example k of a document belongs to relation key k of that document.
Inference repeats `DiffusIEModel.test_step` (trainer.py:271-296) under fp16 autocast like the
'16-mixed' Trainer, but keeps the probability of the causal class and never shuffles.

Usage (DiffusECI env, from the repo root):
  ESC_DIR=.../annotated_data/v0.9 python models/diffusECI/scripts/predict_pairs.py \
      --ckpt <run>/experiments/.../fold_0/epoch=4-hp_metric=0.61.ckpt --split test \
      --out <run>/predictions/test.jsonl
  # setting manifest (checkpoint trained through adapters/from_manifest.py): no ESC_DIR needed
  python models/diffusECI/scripts/predict_pairs.py --manifest data/manifest --fold 3 --ckpt ... --out ...
Writes <out> (one JSON line per example) and <out>.summary.json (P/R/F1 overall / intra / inter).
Convert <out> to the prediction contract (docs/contracts.md section 4) with adapters/to_predictions.py.
"""
import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / 'upstream'
sys.path.insert(0, str(UPSTREAM))

log = logging.getLogger('predict_pairs')

CAUSAL = 0  # ESL_LABEL (constants.py): FALLING_ACTION / PRECONDITION -> 0, NoRel -> 1


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ckpt', required=True, help='checkpoint saved by main.py (weights-only is enough)')
    ap.add_argument('--split', choices=['test', 'dev'], default='test',
                    help='test = topics 37/41; dev = KFold dev docs of --fold '
                         '(with --manifest: test = fold test_docs, dev = dev_topics)')
    ap.add_argument('--fold', type=int, default=0,
                    help='upstream fold index (0 = "fold 1" in the plan); with --manifest: manifest fold 1..5')
    ap.add_argument('--no-diffusion', action='store_true',
                    help='checkpoint of the RoBERTa baseline (BASELINE=roberta): predict without diffusion')
    ap.add_argument('--manifest', default=None,
                    help='manifest folder: rebuild documents and splits with adapters/from_manifest.py')
    ap.add_argument('--out', required=True, help='output .jsonl')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1741,
                    help='seed before inference: DDIM sampling starts from torch.rand latents (trainer.py:114)')
    ap.add_argument('--hf-cache', default=None, help='override HuggingFace cache dir stored in the checkpoint')
    ap.add_argument('--limit-docs', type=int, default=None, help='only the first N docs (quick check)')
    ap.add_argument('--cpu', action='store_true', help='force CPU (very slow; for debugging only)')
    return ap.parse_args()


def prf(gold, pred):
    """Standard P/R/F1 of the causal class (no smoothing), in [0, 1]."""
    tp = sum(1 for g, p in zip(gold, pred) if g == 1 and p == 1)
    n_pred = sum(pred)
    n_gold = sum(gold)
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {'p': p, 'r': r, 'f1': f1, 'tp': tp, 'n_pred': n_pred, 'n_gold': n_gold, 'n': len(gold)}


def repo_f1(gold, pred):
    """The metric upstream prints (trainer.py:121-136): +1 smoothing on tp, predictions and golds."""
    tp = sum(1 for g, p in zip(gold, pred) if g == 1 and p == 1) + 1
    n_pred = sum(pred) + 1
    n_gold = sum(gold) + 1
    p, r = tp / n_pred, tp / n_gold
    return 2 * p * r / (p + r)


def build_examples(dm, docs):
    """Upstream examples plus their ids, in upstream order."""
    examples, meta = [], []
    for doc in docs:
        keys = list(doc['relations'].keys())
        doc_examples = dm.transfrom([doc])
        if len(doc_examples) != len(keys):
            raise RuntimeError(f"{doc['doc_id']}: {len(doc_examples)} examples for {len(keys)} relations")
        for key, ex in zip(keys, doc_examples):
            eid1, eid2 = key.split('-')
            ev1, ev2 = doc['events'][eid1], doc['events'][eid2]
            if ex['e1_mention'] != ev1['mention'] or ex['e2_mention'] != ev2['mention']:
                raise RuntimeError(f"{doc['doc_id']} {key}: example does not match its relation key")
            s1, s2 = int(ev1['sent_id']), int(ev2['sent_id'])
            meta.append({
                'doc_id': doc['doc_id'],
                'e1': eid1, 'e2': eid2,                 # XML m_id (manifest: event_id), direction as built
                'e1_mention': ev1['mention'], 'e2_mention': ev2['mention'],
                'pair_type': 'intra' if s1 == s2 else 'inter',
                'sent_dist': abs(s2 - s1),
                'relation': ex['relation'],
            })
            examples.append(ex)
    return examples, meta


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if not args.manifest and not os.environ.get('ESC_DIR'):
        sys.exit('set ESC_DIR to .../EventStoryLine/annotated_data/<v0.9|v1.5>, or pass --manifest')
    os.environ.setdefault('DIFFUSECI_SKIP_TRANKIT', '1')  # same default as run_fold.sh (CHANGES.md P1)

    import torch
    import torch.nn.functional as F
    from einops import rearrange
    from pytorch_lightning import seed_everything
    from torch.utils.data import DataLoader
    from diffus_ie.data_modules.data_modules import EREDataModule
    from diffus_ie.data_modules.data_preparer import load
    from diffus_ie.models.trainer import DiffusIEModel

    t0 = time.time()
    log.info('loading checkpoint %s', args.ckpt)
    ckpt = torch.load(args.ckpt, map_location='cpu')
    params = ckpt['hyper_parameters']['params']
    if args.hf_cache:
        params.hf_cache = args.hf_cache
    params.batch_size = args.batch_size
    if params.data_name != 'ESL':
        sys.exit(f'only ESL is supported, checkpoint has {params.data_name}')
    if args.no_diffusion:   # same patch as training: use_diff = False (models/baselines/roberta_pair)
        sys.path.insert(0, str(HERE.parents[1] / 'baselines' / 'roberta_pair'))
        from no_diffusion import install
        install()   # patches DiffusIEModel in place
    model = DiffusIEModel(params)
    model.load_state_dict(ckpt['state_dict'])
    ckpt_epoch = ckpt.get('epoch')
    del ckpt
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    model.to(device).eval()
    log.info('model on %s, use_diff=%s, intra=%s, inter=%s, ckpt epoch=%s',
             device, model.use_diff, params.intra, params.inter, ckpt_epoch)

    if args.manifest:
        # Same documents / pairs / split as the training run through adapters/from_manifest.py.
        sys.path.insert(0, str(HERE.parent / 'adapters'))
        from from_manifest import load_manifest
        folds, info = load_manifest(args.manifest, args.fold, intra=params.intra, inter=params.inter)
        log.info('manifest %s v%s (%s), fold %d', args.manifest, info['version'], info['dataset'], args.fold)
        split_key = '0'
    else:
        # Same split as main.py: seed_everything(1741) then load() shuffles the non-test docs once.
        seed_everything(1741, workers=True)
        random.seed(1741)
        folds = load(dataset='ESL', intra=params.intra, inter=params.inter)
        split_key = str(args.fold)
    docs = folds['test'] if args.split == 'test' else folds[split_key]['dev']
    dev_md5 = hashlib.md5(','.join(sorted(d['doc_id'] for d in folds[split_key]['dev']))
                          .encode()).hexdigest()[:10]
    log.info('fold %d dev_md5 %s (must match the training log)', args.fold, dev_md5)
    if args.limit_docs:
        docs = docs[:args.limit_docs]

    dm = EREDataModule(params=params, fold=args.fold)
    examples, meta = build_examples(dm, docs)
    log.info('%s: %d docs, %d examples', args.split, len(docs), len(examples))

    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=False, collate_fn=dm.ECI_collate)
    seed_everything(args.seed, workers=True)
    scores, preds = [], []
    t1 = time.time()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                         enabled=device.type == 'cuda'):
        for b, (input_ids, attn_mask, _lid, _lmask, trigger_positions, _label) in enumerate(loader):
            input_ids, attn_mask = input_ids.to(device), attn_mask.to(device)
            pair_emb = model.compute_pair_emb(input_ids=input_ids, attn_mask=attn_mask,
                                              trigger_positions=trigger_positions)
            if model.use_diff:  # trainer.py:283-291
                latents = model.sample_label_emb(condition_emb=pair_emb)
                flat = rearrange(pair_emb, 'b l h -> b (l h)')
                presentation = model.proj(torch.cat([flat, latents[:, 0, :]], dim=-1))
            else:               # trainer.py:292-294
                presentation = rearrange(pair_emb, 'b l h -> b (l h)')
            prob = F.softmax(model.predictor(presentation).float(), dim=1)
            preds.extend(prob.argmax(dim=1).tolist())
            scores.extend(prob[:, CAUSAL].tolist())
            if b % 100 == 0:
                log.info('batch %d / %d', b, len(loader))
    infer_min = (time.time() - t1) / 60

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gold_all, pred_all, by_type = [], [], {'intra': ([], []), 'inter': ([], [])}
    with open(out, 'w', encoding='utf-8') as f:
        for m, label_idx, score in zip(meta, preds, scores):
            gold = 1 if dm.label_map[m['relation']][0] == CAUSAL else 0
            pred = 1 if label_idx == CAUSAL else 0
            row = dict(m, gold=gold, pred=pred, score=round(score, 6),
                       model='roberta_base' if args.no_diffusion else 'diffusECI', fold=args.fold, split=args.split)
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            gold_all.append(gold)
            pred_all.append(pred)
            by_type[m['pair_type']][0].append(gold)
            by_type[m['pair_type']][1].append(pred)

    summary = {
        'ckpt': str(args.ckpt), 'ckpt_epoch': ckpt_epoch, 'split': args.split, 'fold': args.fold,
        'esc_dir': os.environ.get('ESC_DIR'), 'manifest': args.manifest, 'dev_md5': dev_md5, 'seed': args.seed,
        'limit_docs': args.limit_docs, 'n_docs': len(docs), 'n_examples': len(examples),
        'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
        'infer_min': round(infer_min, 2), 'total_min': round((time.time() - t0) / 60, 2),
        'all': prf(gold_all, pred_all),
        'intra': prf(*by_type['intra']),
        'inter': prf(*by_type['inter']),
        'repo_metric_f1_all': repo_f1(gold_all, pred_all),
        'note': 'unit = upstream example (55 pairs appear in both directions on v0.9); '
                'P/R/F1 without smoothing; repo_metric_f1_all reproduces the +1-smoothed number main.py prints',
    }
    with open(str(out) + '.summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    log.info('wrote %s', out)
    for k in ('all', 'intra', 'inter'):
        s = summary[k]
        log.info('%-5s P %.4f R %.4f F1 %.4f (n=%d, gold=%d, pred=%d)',
                 k, s['p'], s['r'], s['f1'], s['n'], s['n_gold'], s['n_pred'])
    log.info('repo-style F1 (all, +1 smoothing): %.4f', summary['repo_metric_f1_all'])


if __name__ == '__main__':
    main()
