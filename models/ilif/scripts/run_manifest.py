"""Train one frozen manifest fold using upstream iLIF, with verified epoch resume.

No KFold, no upstream source changes, no test-based selection. Best is chosen
by independent existence F1 on the fixed topic dev set; ties select latest.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys
import time

from models.ilif.adapters.merge_labels import evaluate
from models.ilif.adapters.to_predictions import convert, read_jsonl, subset, write_jsonl
from models.ilif.scripts.prepare_data import COMMIT
from models.ilif.scripts.run_reproduce import atomic_json, atomic_save, confirm_remote_epoch, optimizer_groups, rng_state, restore_rng


def select_split(features, splits, mapping, fold):
    by_id = {d.doc_id: d for d in features}
    f = next(f for f in splits['folds'] if f['fold'] == fold)
    dev = [d.doc_id for d in features if str(d.topic_id) in {str(t) for t in splits['dev_topics']}]
    ids = dict(train=f['train_docs'], dev=dev, test=f['test_docs'])
    groups = [set(v) for v in ids.values()]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)) or set.union(*groups) != set(by_id) or set(mapping) != set(by_id):
        raise ValueError('Features/split overlap or coverage mismatch')
    return {name: [by_id[d] for d in ds] for name, ds in ids.items()}, ids


def infer(torch, model, dataset, args, fold, epoch):
    rows = []
    model.eval()
    with torch.no_grad():
        for doc in dataset.features:
            values = dataset.collate_fn([doc])
            inputs = dict(zip(('enc_input_ids', 'enc_mask_ids', 'node_event', 't1_pos', 't2_pos', 'target', 'rel_type', 'event_pairs'), values))
            for key in ('enc_input_ids', 'enc_mask_ids'):
                inputs[key] = inputs[key].to(args.device)
            _, logits = model(**inputs)
            probs = logits.softmax(-1).cpu().tolist()
            if len(probs) != len(doc.event_pairs):
                raise ValueError('Incomplete model output')
            for (a, b), gold, kind, probability in zip(doc.event_pairs, doc.target, doc.rel_type, probs):
                rows.append(dict(doc_id=doc.doc_id, node1=a, node2=b, gold=gold,
                                 pred=max(range(len(probability)), key=lambda i: probability[i]),
                                 probabilities=probability, pair_type='inter' if kind else 'intra',
                                 model='ilif', fold=fold, epoch=epoch))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(1, 6), required=True)
    parser.add_argument('--seed', type=int, default=209)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--account', required=True, help='Non-secret platform account label')
    cli = parser.parse_args()
    if cli.epochs != 30 or (cli.stop_after_epoch is not None and not 1 <= cli.stop_after_epoch <= cli.epochs):
        parser.error('Benchmark uses 30 epochs; use --stop-after-epoch for resume preflight')
    output = cli.output_dir.resolve()
    local = Path(os.environ.get('ILIF_LOCAL_ROOT', '/nonexistent')).resolve()
    if local not in output.parents or not os.environ.get('ILIF_DURABILITY_KEY') or not os.environ.get('ILIF_DURABILITY_URL'):
        parser.error('Launch using the Colab Drive API supervisor')
    if not (cli.manifest / 'VERSION').is_file() or (cli.manifest / 'VERSION').read_text().strip() != '1.0':
        parser.error('Benchmark requires frozen manifest v1.0')
    output.mkdir(parents=True, exist_ok=True)
    if not cli.resume and any(p.name != 'supervisor.log' for p in output.iterdir()):
        parser.error('New run directory must be empty')
    import numpy as np
    import torch
    import torch_geometric
    if sys.version_info[:2] != (3, 7) or torch.__version__ != '1.13.1+cu117' or torch_geometric.__version__ not in ('2.1.0', '2.1.0.post1') or not torch.cuda.is_available():
        raise RuntimeError('Use the pinned iLIF Python 3.7 / torch 1.13.1+cu117 / PyG 2.1.0 GPU environment')
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(str(output / 'run.log')), logging.StreamHandler()])
    provenance = json.loads((cli.features_dir / 'provenance.json').read_text())
    for name, digest in provenance['manifest_sha256'].items():
        if hashlib.sha256((cli.manifest / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen manifest differs from generated input: ' + name)
    for name, field in [('features.pkl', 'features_sha256'), ('event_map.json', 'event_map_sha256')]:
        if hashlib.sha256((cli.features_dir / name).read_bytes()).hexdigest() != provenance[field]:
            raise ValueError('Generated input changed: ' + name)
    with (cli.features_dir / 'features.pkl').open('rb') as handle:
        features = pickle.load(handle)
    mapping = json.loads((cli.features_dir / 'event_map.json').read_text())
    splits = json.loads((cli.manifest / 'splits.json').read_text())
    split, ids = select_split(features, splits, mapping, cli.fold)
    root = Path(__file__).resolve().parents[3]
    upstream = root / 'models/ilif/upstream'
    sys.path.insert(0, str(upstream))
    spec = importlib.util.spec_from_file_location('ilif_original', str(upstream / 'main.py'))
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    sys.argv = ['main.py', '--seed', str(cli.seed), '--epoch', '30', '--no_of_classes', '2', '--beta_intra', '0.3', '--beta_inter', '0.7']
    args = original.parse_args()
    args.device = torch.device('cuda')
    original.setup_seed(cli.seed)
    original.printlog = lambda message, printout=True: logging.info(message)
    from data.process_esc_csr import ESC_dataset
    from torch.utils.data import DataLoader, RandomSampler
    datasets = {name: ESC_dataset(value) for name, value in split.items()}
    train_loader = DataLoader(datasets['train'], batch_size=1, sampler=RandomSampler(datasets['train']), collate_fn=datasets['train'].collate_fn)
    model = original.MODEL_CLASSES['bert'][1](args).to(args.device)
    optimizer = original.AdamW(optimizer_groups(model, args), lr=args.lr, eps=args.adam_epsilon)
    steps = len(train_loader) * cli.epochs
    scheduler = original.get_linear_schedule_with_warmup(optimizer, num_warmup_steps=steps * args.warm_up_ratio, num_training_steps=steps)
    source_paths = list(upstream.rglob('*.py')) + [Path(__file__), root / 'models/ilif/adapters/from_manifest.py', root / 'models/ilif/adapters/to_predictions.py', root / 'models/ilif/adapters/merge_labels.py', root / 'models/ilif/scripts/run_reproduce.py', root / 'models/ilif/scripts/durable_checkpoints.py', root / 'eval/eval.py', root / 'eval/validate_predictions.py', root / 'common/pred_io.py']
    # Python tensor pickle bytes contain storage identities; compare semantic content
    # across regenerated inputs, while still checking each file's own integrity above.
    stable_provenance = {k: v for k, v in provenance.items() if k != 'features_sha256'}
    identity = dict(fold=cli.fold, seed=cli.seed, epochs=cli.epochs, splits=ids, provenance=stable_provenance,
                    hyperparameters={k:v for k,v in vars(args).items() if k not in ('device', 'cache_path')},
                    source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                    environment=dict(python=platform.python_version(), torch=torch.__version__, pyg=torch_geometric.__version__),
                    gpu=torch.cuda.get_device_name(0))
    card_path = output / 'ilif_fold{}.yaml'.format(cli.fold)
    card = json.loads(card_path.read_text()) if cli.resume else dict(
        model='ilif', setting='manifest', data='esc_v1.5', upstream_commit=COMMIT,
        fold=cli.fold, seed=cli.seed, epochs=30, completed_epoch=0, best_epoch=None, best_dev_f1=-1.0,
        time=dict(train_min=0.0, dev_min=0.0, infer_min=0.0), llm=None,
        notes='Binary existence training, frozen topic split. Best by independent dev F1, ties latest. Test inferred once after training. GPU allocated-memory peak in GiB; RAM is host capacity.')
    card.update(repo_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(root), universal_newlines=True).strip(),
                hardware=dict(gpu=identity['gpu'], ram_gb=os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024 ** 3,
                              platform='Colab', account=cli.account),
                params=dict(total=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)),
                backbone=args.model_name, batch=1, grad_accum=args.gradient_accumulation_steps,
                hyperparameters=identity['hyperparameters'],
                environment=identity['environment'], identity=identity, log=str(output / 'run.log'), checkpoint=str(output / 'last.pt'))
    if cli.resume:
        saved = torch.load(str(output / 'last.pt'), map_location='cpu')
        if saved['identity'] != identity:
            raise ValueError('Resume identity mismatch: source, data, split or environment changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        restore_rng(torch, np, saved['rng'])
        del saved
        card['best_checkpoint'] = str(output / Path(card['best_checkpoint']).name)
        if not Path(card['best_checkpoint']).is_file():
            raise ValueError('Restored snapshot lacks best weights')
        if cli.stop_after_epoch is not None and cli.stop_after_epoch <= card['completed_epoch']:
            raise ValueError('Requested pause epoch is already complete')
    atomic_json(output / 'split_documents.json', ids)
    torch.cuda.reset_peak_memory_stats()
    def timed(field, fn, *arguments):
        torch.cuda.synchronize()
        started = time.monotonic()
        value = fn(*arguments)
        torch.cuda.synchronize()
        card['time'][field] += (time.monotonic() - started) / 60
        return value
    session = dict(start=datetime.now(timezone.utc).isoformat(), resume=cli.resume)
    card.setdefault('sessions', []).append(session)
    for epoch in range(card['completed_epoch'] + 1, 31):
        card['status'] = 'running'
        model.zero_grad()
        timed('train_min', original.train_epoch, args, model, train_loader, optimizer, scheduler, epoch)
        dev_rows = timed('dev_min', infer, torch, model, datasets['dev'], args, cli.fold, epoch)
        metric = evaluate(dev_rows)['all']['existence']['f1']
        if metric >= card['best_dev_f1']:
            previous = card.get('best_checkpoint')
            best = output / 'best_epoch{}.pt'.format(epoch)
            atomic_save(torch, best, dict(model=model.state_dict(), identity=identity, epoch=epoch))
            card.update(best_epoch=epoch, best_dev_f1=metric, best_checkpoint=str(best))
            write_jsonl(output / 'dev_best.jsonl', dev_rows)
            atomic_json(output / 'metrics_best.json', dict(epoch=epoch, dev=evaluate(dev_rows)))
            if previous and Path(previous).name != best.name:
                (output / Path(previous).name).unlink()
        card['completed_epoch'] = epoch
        if epoch == 30:
            best = torch.load(card['best_checkpoint'], map_location='cpu')
            # Preserve the training state for last.pt; best is used only for final inference.
            final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best['model'])
            test_rows = timed('infer_min', infer, torch, model, datasets['test'], args, cli.fold, card['best_epoch'])
            write_jsonl(output / 'test_best.jsonl', test_rows)
            contract, stats = convert(test_rows, cli.manifest, cli.fold, mapping, ids['test'])
            path = output / 'predictions/ilif/fold{}.jsonl'.format(cli.fold)
            write_jsonl(path, contract)
            # Flat copies are included in the existing immutable snapshot format.
            write_jsonl(output / path.name, contract)
            from eval.validate_predictions import Manifest, validate_file
            from eval.eval import evaluate as eval_contract
            validation = validate_file(str(path), Manifest(str(cli.manifest)))
            if validation.n_errors or validation.n_warnings:
                raise ValueError('Final contract failed validation')
            atomic_json(output / 'evaluation.json', eval_contract(str(path.parent), str(cli.manifest), [cli.fold]))
            if cli.fold == splits['llm_subset']['fold']:
                write_jsonl(path.parent / 'llm_subset.jsonl', subset(contract, cli.manifest))
                write_jsonl(output / 'llm_subset.jsonl', subset(contract, cli.manifest))
            card['results'] = dict(test=evaluate(test_rows), contract_evaluation='evaluation.json')
            model.load_state_dict(final_state)
            del best, final_state
            card['status'] = 'completed'
        elif cli.stop_after_epoch is not None and epoch >= cli.stop_after_epoch:
            card['status'] = 'paused'
        card['peak_vram_gb'] = max(card.get('peak_vram_gb', 0), torch.cuda.max_memory_allocated() / 1024 ** 3)
        atomic_save(torch, output / 'last.pt', dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), rng=rng_state(torch, np), identity=identity))
        atomic_json(card_path, card)
        receipt = confirm_remote_epoch(epoch)
        card.update(durable_epoch=epoch, durable_receipt=receipt['receipt_id'])
        atomic_json(card_path, card)
        logging.info('Epoch %s durable; dev F1=%s; best=%s', epoch, metric, card['best_epoch'])
        if card['status'] in ('paused', 'completed'):
            break


if __name__ == '__main__':
    main()
