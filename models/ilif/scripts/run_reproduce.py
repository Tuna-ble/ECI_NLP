"""W2 original iLIF fold with epoch-boundary resume; upstream files remain untouched."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from urllib.request import Request, urlopen
from urllib.parse import urlparse

from models.ilif.adapters.merge_labels import evaluate
from models.ilif.scripts.prepare_data import COMMIT, variant_hashes


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def atomic_save(torch, path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def confirm_remote_epoch(epoch):
    endpoint = os.environ.get('ILIF_DURABILITY_URL', '')
    parsed = urlparse(endpoint)
    key = os.environ.get('ILIF_DURABILITY_KEY', '')
    if parsed.scheme != 'http' or parsed.hostname != '127.0.0.1' or parsed.path != '/publish' or not key:
        raise RuntimeError('Verified checkpoint supervisor is not configured')
    request = Request(endpoint, data=json.dumps(dict(epoch=epoch)).encode(),
                      headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST')
    with urlopen(request, timeout=3600) as response:
        receipt = json.load(response)
    if receipt.get('epoch') != epoch or not receipt.get('receipt_id'):
        raise RuntimeError('Invalid remote checkpoint acknowledgment')
    return receipt


def rng_state(torch, np):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(torch, np, state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def optimizer_groups(model, args):
    # Same six groups and order as upstream cross_validation.
    groups = []
    for name in ('pretrained_model', 'mlp', 'CGE'):
        for decay in (True, False):
            group = dict(params=[p for n, p in getattr(model, name).named_parameters()
                                 if (not any(k in n for k in ('bias', 'LayerNorm.bias', 'LayerNorm.weight'))) == decay],
                         weight_decay=args.weight_decay if decay else 0.0)
            if name == 'pretrained_model':
                group['lr'] = args.t_lr
            groups.append(group)
    return groups


def raw_rows(features, captured, fold, epoch):
    if len(features) != len(captured):
        raise ValueError('Test document count does not match captured model outputs')
    rows = []
    for doc, (gold, predictions) in zip(features, captured):
        if not (len(doc.event_pairs) == len(gold) == len(predictions) == len(doc.rel_type)):
            raise ValueError('Pair count mismatch: ' + str(doc.doc_id))
        if [int(g) for g in gold] != [int(g) for g in doc.target]:
            raise ValueError('Gold order mismatch: ' + str(doc.doc_id))
        for pair, g, p, kind in zip(doc.event_pairs, gold, predictions, doc.rel_type):
            rows.append(dict(doc_id=str(doc.doc_id), node1=int(pair[0]), node2=int(pair[1]),
                             gold=int(g), pred=int(p), pair_type='inter' if kind else 'intra',
                             model='ilif', fold=fold, epoch=epoch))
    return rows


def upstream_arguments(epochs, seed, cache_path, variant='default'):
    arguments = ['main.py', '--epoch', str(epochs), '--seed', str(seed),
                 '--cache_path', str(Path(cache_path).resolve()), '--beta_intra', '0.3', '--beta_inter', '0.7']
    if variant == 'exist':
        arguments.extend(['--no_of_classes', '2'])
    elif variant != 'default':
        raise ValueError('Unknown data variant')
    return arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-variant', choices=('default', 'exist'), default='default')
    parser.add_argument('--default-cache-path', type=Path, help='Required for exist preflight')
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--seed', type=int, default=209)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--cache-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--local-checkpoints', action='store_true', help='Local staging with mandatory Drive API confirmation')
    parser.add_argument('--stop-after-epoch', type=int, help='Pause for a resume check; scheduler still targets --epochs')
    cli = parser.parse_args()
    if cli.epochs < 1 or (cli.stop_after_epoch is not None and not 1 <= cli.stop_after_epoch <= cli.epochs):
        parser.error('Invalid epoch limit')
    if cli.data_variant == 'exist' and (cli.fold != 1 or cli.seed != 209 or cli.default_cache_path is None):
        parser.error('exist requires fold 1, seed 209 and --default-cache-path')
    output = cli.output_dir.resolve()
    if not os.environ.get('ECI_DRIVE_DIR'):
        parser.error('Set ECI_DRIVE_DIR')
    drive = Path(os.environ['ECI_DRIVE_DIR']).resolve()
    if not cli.local_checkpoints:
        parser.error('Use the verified Colab supervisor; direct DriveFS checkpoints are disabled')
    local_root = os.environ.get('ILIF_LOCAL_ROOT')
    if not local_root or Path(local_root).resolve() not in output.parents or drive in output.parents:
        parser.error('Checkpoints must be in the supervisor local staging directory, outside Drive mount')
    if not os.environ.get('ILIF_DURABILITY_URL') or not os.environ.get('ILIF_DURABILITY_KEY'):
        parser.error('Start via the verified checkpoint supervisor')
    if cli.resume:
        if not (output / 'last.pt').is_file():
            parser.error('--resume requires last.pt in the existing output-dir')
    else:
        output.mkdir(parents=True, exist_ok=True)
        if any(p.name != 'supervisor.log' for p in output.iterdir()):
            parser.error('New local run must be empty except supervisor.log')
    card_path = output / 'ilif_repro_fold{}.yaml'.format(cli.fold)
    card = json.loads(card_path.read_text()) if cli.resume and card_path.is_file() else dict(
        model='ilif', setting='original', data='esc_v0.9', upstream_commit=COMMIT,
        fold=cli.fold, seed=cli.seed, epochs=cli.epochs, completed_epoch=0,
        time=dict(train_min=0.0, infer_min=0.0, dev_min=0.0), sessions=[], llm=None,
        notes='Original three-class training, KFold over documents, best by upstream direction-sensitive dev F1 (ties latest). '
              'Test inference time is cumulative across all evaluated epochs. '
              'Raw IDs/node indices belong to pickle, not the W3 manifest prediction contract. '
              'Resume starts at the next durable epoch; interrupted partial epochs are replayed. '
              'Folds >1 run in isolation have different RNG state from sequential upstream CV.')
    if cli.data_variant == 'exist':
        card.update(data_variant='exist', notes=card['notes'].replace('Original three-class training', 'Author exist/ binary training'))
    card.update(status='running', log=str(output / 'run.log'))
    card.pop('error', None)
    session = dict(started_at=datetime.now(timezone.utc).isoformat(), resume=cli.resume)
    card['sessions'].append(session)
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(str(output / 'run.log')), logging.StreamHandler()])
    torch = None
    try:
        import numpy as np
        import torch
        import torch_geometric
        from torch.utils.data import DataLoader, Subset, RandomSampler, SequentialSampler
        if sys.version_info[:2] != (3, 7) or torch.__version__ != '1.13.1+cu117':
            raise RuntimeError('Use the pinned Python 3.7 / torch 1.13.1+cu117 environment')
        if torch_geometric.__version__ not in ('2.1.0', '2.1.0.post1') or not torch.cuda.is_available():
            raise RuntimeError('Expected PyG 2.1.0 and CUDA GPU')
        card['hardware'] = dict(gpu=torch.cuda.get_device_name(0), platform=platform.platform(),
                                ram_gb=os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024 ** 3)
        card['environment'] = dict(python=platform.python_version(), torch=torch.__version__,
                                   pyg=torch_geometric.__version__, cuda=torch.version.cuda)
        root = Path(__file__).resolve().parents[3]
        try:
            revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(root),
                                               stderr=subprocess.DEVNULL, universal_newlines=True).strip()
        except subprocess.CalledProcessError:
            revision = None
        session['repo_commit'] = revision
        card['repo_commit'] = revision
        paths = {split: cli.cache_path.resolve() / ('EventStoryLine_bert_intra_and_inter_' + split + '_features.pkl')
                 for split in ('train', 'dev')}
        hashes = {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in paths.items()}
        for split, path in paths.items():
            if hashes[split] != variant_hashes(cli.data_variant)[path.name]:
                raise ValueError('Expected pinned author variant pickle: ' + str(path))
        upstream = Path(__file__).resolve().parents[1] / 'upstream'
        sys.path.insert(0, str(upstream))
        spec = importlib.util.spec_from_file_location('ilif_upstream', str(upstream / 'main.py'))
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        setattr(sys.modules['__main__'], 'ESC_features', original.ESC_features)
        sys.argv = upstream_arguments(cli.epochs, cli.seed, cli.cache_path, cli.data_variant)
        if cli.data_variant == 'exist':
            from models.ilif.scripts.audit_reproduce_exist import audit
            preflight = audit(cli.default_cache_path, cli.cache_path,
                              root / 'runs/evidence/ilif_repro_fold1/split_documents.json')
            atomic_json(output / 'preflight.json', preflight)
        args = original.parse_args()
        args.device = torch.device('cuda')
        original.printlog = lambda message, printout=True: logging.info(message)
        original.setup_seed(args.seed)
        tokenizer = original.MODEL_CLASSES['bert'][2].from_pretrained(args.model_name, add_special_tokens=True)
        processor = original.ESC_processor(args, tokenizer, original.printlog)
        pool, dataset = processor.generate_dataloader('train')
        dev_features, dev_dataset = processor.generate_dataloader('dev')
        train_idx, test_idx = list(original.KFold(n_splits=5, shuffle=True, random_state=cli.seed).split(dataset))[cli.fold - 1]
        splits = dict(train=[str(pool[i].doc_id) for i in train_idx],
                      test=[str(pool[i].doc_id) for i in test_idx], dev=[str(d.doc_id) for d in dev_features],
                      train_indices=train_idx.tolist(), test_indices=test_idx.tolist())
        train_set, test_set = Subset(dataset, train_idx), Subset(dataset, test_idx)
        train_loader = DataLoader(train_set, batch_size=1, sampler=RandomSampler(train_set), collate_fn=dataset.collate_fn)
        test_loader = DataLoader(test_set, batch_size=1, sampler=SequentialSampler(test_set), collate_fn=dataset.collate_fn)
        dev_loader = DataLoader(dev_dataset, batch_size=1, sampler=SequentialSampler(dev_dataset), collate_fn=dev_dataset.collate_fn)
        model = original.MODEL_CLASSES['bert'][1](args).to(args.device)
        optimizer = original.AdamW(optimizer_groups(model, args), lr=args.lr, eps=args.adam_epsilon)
        total_steps = len(train_loader) * args.epoch
        scheduler = original.get_linear_schedule_with_warmup(optimizer,
                    num_warmup_steps=total_steps * args.warm_up_ratio, num_training_steps=total_steps)
        parameters = {k: v for k, v in vars(args).items() if k not in ('device', 'cache_path')}
        source_paths = sorted(upstream.rglob('*.py')) + [Path(__file__).resolve(),
                        root / 'models/ilif/adapters/merge_labels.py']
        identity = dict(fold=cli.fold, seed=cli.seed, hyperparameters=parameters, data_sha256=hashes,
                        environment=card['environment'], gpu=card['hardware']['gpu'],
                        source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                        splits=splits)
        progress = dict(completed_epoch=0, best_dev_f1=0.0, best_epoch=None, best_checkpoint=None)
        if cli.resume:
            saved = torch.load(str(output / 'last.pt'), map_location='cpu')
            if saved['identity'] != identity:
                raise ValueError('Resume identity mismatch: data/source/hyperparameters/split changed')
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            scheduler.load_state_dict(saved['scheduler'])
            progress = saved['progress']
            best_name = Path(progress['best_checkpoint']).name
            if not best_name.startswith('best_epoch') or not (output / best_name).is_file():
                raise ValueError('Restored snapshot lacks its best checkpoint')
            progress['best_checkpoint'] = str(output / best_name)
            if cli.stop_after_epoch is not None and cli.stop_after_epoch <= progress['completed_epoch']:
                raise ValueError('stop-after-epoch is already completed; remove it to continue')
            restore_rng(torch, np, saved['rng'])
            del saved
        else:
            atomic_json(output / 'split_documents.json', splits)
        card.update(hyperparameters=parameters, data_sha256=hashes,
                    source_sha256=identity['source_sha256'],
                    params=dict(total=sum(p.numel() for p in model.parameters()),
                                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)))
        torch.cuda.reset_peak_memory_stats()
        capture = {'active': None}
        transform = original.transfor3to2

        def capture_transform(gold, predicted):
            if capture['active'] is not None:
                capture['active'].append((list(gold), [int(p) for p in predicted]))
            return transform(gold, predicted)

        original.transfor3to2 = capture_transform

        def timed(fn, field, *positional):
            torch.cuda.synchronize()
            before = time.perf_counter()
            try:
                return fn(*positional)
            finally:
                torch.cuda.synchronize()
                card['time'][field] += (time.perf_counter() - before) / 60

        for epoch in range(progress['completed_epoch'] + 1, cli.epochs + 1):
            logging.info('Epoch %s/%s START', epoch, cli.epochs)
            model.zero_grad()
            train = timed(original.train_epoch, 'train_min', args, model, train_loader, optimizer, scheduler, epoch)
            model.eval()
            with torch.no_grad():
                capture['active'] = []
                test = timed(original.test_epoch, 'infer_min', args, model, test_loader, epoch)
                rows = raw_rows([pool[i] for i in test_idx], capture['active'], cli.fold, epoch)
                capture['active'] = None
                valid = timed(original.valid_epoch, 'dev_min', args, model, dev_loader, epoch)
            prediction_path = output / ('test_epoch{}.jsonl'.format(epoch))
            prediction_path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            previous_best = progress['best_checkpoint']
            if valid[3] >= progress['best_dev_f1']:
                best = output / 'best_epoch{}.pt'.format(epoch)
                atomic_save(torch, best, dict(model=model.state_dict(), epoch=epoch, identity=identity))
                progress.update(best_dev_f1=float(valid[3]), best_epoch=epoch, best_checkpoint=str(best))
                atomic_json(output / 'metrics_best.json', dict(epoch=epoch, test=evaluate(rows),
                            upstream_dev=dict(p=float(valid[2]), r=float(valid[1]), f1=float(valid[3])),
                            upstream_test=dict(p=float(test[5]), r=float(test[4]), f1=float(test[6]))))
                (output / 'test_best.jsonl').write_text(prediction_path.read_text())
            progress['completed_epoch'] = epoch
            atomic_save(torch, output / 'last.pt', dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), rng=rng_state(torch, np), identity=identity, progress=progress))
            # Retain the last full state and current best weights; obsolete best is now unreferenced.
            if previous_best and previous_best != progress['best_checkpoint']:
                old = Path(previous_best)
                if old.parent == output and old.name.startswith('best_epoch') and old.suffix == '.pt':
                    old.unlink()
            card.update(progress)
            card['checkpoint'] = str(output / 'last.pt')
            card['peak_vram_gb'] = max(card.get('peak_vram_gb', 0), torch.cuda.max_memory_allocated() / 1024 ** 3)
            atomic_json(output / ('epoch{}.metrics.json'.format(epoch)), dict(
                        upstream_train=[float(x) for x in train[:4]],
                        upstream_valid=[float(x) for x in valid[:4]], test=evaluate(rows)))
            card['status'] = ('completed' if epoch == cli.epochs else
                              'paused' if cli.stop_after_epoch is not None and epoch >= cli.stop_after_epoch else 'running')
            card['checkpoint_storage'] = 'local staging; resume authority is verified Drive API receipt'
            atomic_json(card_path, card)
            receipt = confirm_remote_epoch(epoch)
            card.update(durable_epoch=epoch, durable_receipt=receipt['receipt_id'])
            atomic_json(card_path, card)
            logging.info('Epoch %s DURABLE; dev F1 %.6f; best epoch %s; receipt %s',
                         epoch, valid[3], progress['best_epoch'], receipt['receipt_id'])
            if cli.stop_after_epoch is not None and epoch >= cli.stop_after_epoch:
                break
        card.update(progress)
        card['status'] = 'completed' if progress['completed_epoch'] == cli.epochs else 'paused'
    except BaseException as exc:
        card.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                    error='{}: {}'.format(type(exc).__name__, exc))
        logging.exception('Reproduce stopped')
        raise
    finally:
        if torch is not None and torch.cuda.is_available():
            card['peak_vram_gb'] = max(card.get('peak_vram_gb', 0), torch.cuda.max_memory_allocated() / 1024 ** 3)
        session.update(status=card['status'], wall_seconds=time.perf_counter() - started,
                       ended_at=datetime.now(timezone.utc).isoformat())
        atomic_json(card_path, card)


if __name__ == '__main__':
    main()
