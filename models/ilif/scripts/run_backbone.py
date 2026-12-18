"""Train one frozen ESC fold with a replacement iLIF encoder and local checkpoints."""
import argparse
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
from unittest.mock import patch

from common.pred_io import MODEL_IDS
from eval.eval import evaluate as evaluate_contract
from eval.validate_predictions import Manifest, validate_file
from models.ilif.adapters.merge_labels import evaluate
from models.ilif.adapters.to_predictions import convert, read_jsonl, subset, write_jsonl
from models.ilif.scripts.prepare_data import COMMIT
from models.ilif.scripts.run_manifest import select_split
from models.ilif.scripts.run_reproduce import (
    atomic_json, atomic_save, optimizer_groups, restore_rng, rng_state,
)

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / 'models/ilif/upstream'
EPOCHS = 30


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(1, 6), required=True)
    parser.add_argument('--backbone', default='roberta-base')
    parser.add_argument('--model-id', choices=MODEL_IDS, default='ilif_roberta')
    parser.add_argument('--seed', type=int, default=209)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--account', required=True, help='Non-secret platform account label')
    parser.add_argument('--platform', default='Kaggle')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true')
    mode.add_argument('--preflight', action='store_true')
    cli = parser.parse_args(argv)
    if not cli.preflight and cli.epochs != EPOCHS:
        parser.error('Benchmark requires 30 epochs')
    version = cli.manifest / 'VERSION'
    if not version.is_file() or version.read_text().strip() != '1.0':
        parser.error('Benchmark requires frozen manifest v1.0')
    cli.output_dir = cli.output_dir.resolve()
    if cli.resume and not (cli.output_dir / 'last.pt').is_file():
        parser.error('Resume requires last.pt in the output directory')
    if not (cli.preflight or cli.resume) and cli.output_dir.exists() and any(cli.output_dir.iterdir()):
        parser.error('Use an empty output directory or --resume')
    return cli


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(cli):
    directory = cli.features_dir
    provenance = json.loads((directory / 'provenance.json').read_text())
    if provenance['tokenizer'] != cli.backbone:
        raise ValueError('Feature tokenizer differs from --backbone')
    if cli.backbone == 'roberta-base' and provenance.get('prefix_space') is not True:
        raise ValueError('RoBERTa features require prefix_space')
    names = ('documents.jsonl', 'pairs.jsonl', 'splits.json')
    if provenance['manifest_sha256'] != {name: sha256(cli.manifest / name) for name in names}:
        raise ValueError('Frozen manifest differs from generated input')
    for name, field in [('features.pkl', 'features_sha256'), ('event_map.json', 'event_map_sha256')]:
        if sha256(directory / name) != provenance[field]:
            raise ValueError('Generated input changed: ' + name)
    with (directory / 'features.pkl').open('rb') as handle:
        features = pickle.load(handle)
    mapping = json.loads((directory / 'event_map.json').read_text(encoding='utf-8'))
    splits = json.loads((cli.manifest / 'splits.json').read_text(encoding='utf-8'))
    split, ids = select_split(features, splits, mapping, cli.fold)
    return split, ids, mapping, splits, provenance


def build_identity(cli, args, ids, provenance, environment):
    paths = sorted(UPSTREAM.rglob('*.py')) + [ROOT / name for name in (
        'models/ilif/scripts/run_backbone.py', 'models/ilif/scripts/run_manifest.py',
        'models/ilif/scripts/run_reproduce.py', 'models/ilif/scripts/prepare_data.py',
        'models/ilif/scripts/inspect_pickles.py', 'models/ilif/adapters/from_manifest.py',
        'models/ilif/adapters/to_predictions.py', 'models/ilif/adapters/merge_labels.py',
        'eval/eval.py', 'eval/validate_predictions.py', 'common/pred_io.py',
    )]
    # Tensor storage IDs in pickle bytes can change between identical feature builds.
    return dict(fold=cli.fold, seed=cli.seed, backbone=cli.backbone, model_id=cli.model_id,
                epochs=EPOCHS, splits=ids, environment=environment,
                provenance={k: v for k, v in provenance.items() if k != 'features_sha256'},
                hyperparameters={k: v for k, v in vars(args).items() if k not in ('device', 'cache_path')},
                source_sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in paths})


def build_card(cli, identity, params, ram_gb, repo_commit):
    environment = identity['environment']
    return dict(
        model=cli.model_id, setting='manifest', data='esc_v1.5', upstream_commit=COMMIT,
        repo_commit=repo_commit, fold=cli.fold, seed=cli.seed, epochs=EPOCHS, completed_epoch=0,
        best_epoch=None, best_dev_f1=-1.0, backbone=cli.backbone, batch=1,
        hyperparameters=identity['hyperparameters'], identity=identity, environment=environment,
        hardware=dict(gpu=environment['gpu'], ram_gb=ram_gb, platform=cli.platform, account=cli.account),
        time=dict(train_min=0.0, dev_min=0.0, infer_min=0.0), params=params, peak_vram_gb=0.0,
        checkpoint=str(cli.output_dir / 'last.pt'), log=str(cli.output_dir / 'run.log'),
        llm=None, status='running', results=None,
        notes=('iLIF upstream with {} encoder swapped in via AutoModel; only the encoder/tokenizer '
               'differ from runs/ilif_fold{}.yaml. Binary existence, frozen topic split, best by dev F1 '
               '(ties latest), test inferred once.').format(cli.backbone, cli.fold))


def upstream_arguments(cli):
    return ['main.py', '--seed', str(cli.seed), '--epoch', '30', '--no_of_classes', '2',
            '--beta_intra', '0.3', '--beta_inter', '0.7', '--model_name', cli.backbone]


def load_upstream(cli, torch):
    sys.path.insert(0, str(UPSTREAM))
    spec = importlib.util.spec_from_file_location('ilif_original', str(UPSTREAM / 'main.py'))
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    with patch.object(sys, 'argv', upstream_arguments(cli)):
        args = original.parse_args()
    args.device = torch.device('cuda')
    original.setup_seed(cli.seed)
    original.printlog = lambda message, printout=True: logging.info(message)
    return original, args


def build_model(original, args):
    from transformers import AutoModel

    with patch.object(sys.modules['model.model'], 'BertModel', AutoModel):
        model = original.MODEL_CLASSES['bert'][1](args)
    encoder = model.pretrained_model
    family = args.model_name.rsplit('/', 1)[-1].split('-')[0].lower()
    if type(encoder).__name__.lower() != family + 'model' or encoder.config.hidden_size != 768:
        raise ValueError('Expected a 768-dimensional {} encoder, got {} ({})'.format(
            family, type(encoder).__name__, encoder.config.hidden_size))
    return model.to(args.device)


def inputs_for(dataset, doc, device):
    keys = ('enc_input_ids', 'enc_mask_ids', 'node_event', 't1_pos', 't2_pos',
            'target', 'rel_type', 'event_pairs')
    inputs = dict(zip(keys, dataset.collate_fn([doc])))
    for key in keys[:2]:
        inputs[key] = inputs[key].to(device)
    return inputs


def preflight(torch, model, datasets, device, params):
    for name, count in [('train', 2), ('dev', 1)]:
        dataset = datasets[name]
        model.train(name == 'train')
        for index in range(count):
            model.zero_grad()
            loss, _ = model(**inputs_for(dataset, dataset[index], device))
            loss.backward()
    torch.cuda.synchronize()
    print(json.dumps(dict(params=params, peak_vram_gb=torch.cuda.max_memory_allocated() / 1024 ** 3)))


def infer(torch, model, dataset, device, cli, epoch):
    rows = []
    model.eval()
    with torch.no_grad():
        for doc in dataset.features:
            _, logits = model(**inputs_for(dataset, doc, device))
            probs = logits.softmax(-1).cpu().tolist()
            if len(probs) != len(doc.event_pairs):
                raise ValueError('Incomplete model output')
            for (a, b), gold, kind, probability in zip(doc.event_pairs, doc.target, doc.rel_type, probs):
                rows.append(dict(doc_id=doc.doc_id, node1=a, node2=b, gold=gold,
                                 pred=max(range(len(probability)), key=probability.__getitem__),
                                 probabilities=probability, pair_type='inter' if kind else 'intra',
                                 model=cli.model_id, fold=cli.fold, epoch=epoch))
    return rows


def export_predictions(cli, rows, mapping, ids, splits):
    contract, _ = convert(rows, cli.manifest, cli.fold, mapping, ids['test'], model_id=cli.model_id)
    directory = cli.output_dir / 'predictions' / cli.model_id
    paths = [directory / 'fold{}.jsonl'.format(cli.fold)]
    write_jsonl(paths[0], contract)
    if cli.fold == splits['llm_subset']['fold']:
        paths.append(directory / 'llm_subset.jsonl')
        write_jsonl(paths[-1], subset(contract, cli.manifest))
    manifest = Manifest(str(cli.manifest))
    for path in paths:
        report = validate_file(str(path), manifest)
        if report.n_errors or report.n_warnings:
            raise ValueError('Final contract failed validation: ' + str(path))
    scores = evaluate_contract(str(directory), str(cli.manifest), [cli.fold])
    atomic_json(cli.output_dir / 'evaluation.json', scores)
    return dict(test=evaluate(rows), contract_evaluation='evaluation.json')


def main(argv=None):
    cli = parse_args(argv)
    import numpy as np
    import torch
    import torch_geometric
    import transformers

    if (sys.version_info[:2] != (3, 7) or torch.__version__ != '1.13.1+cu117'
            or not torch_geometric.__version__.startswith('2.1.') or not torch.cuda.is_available()):
        raise RuntimeError('Use the pinned iLIF Python 3.7 / torch 1.13.1+cu117 / PyG 2.1.x GPU environment')
    environment = dict(python=platform.python_version(), torch=str(torch.__version__),
                       pyg=torch_geometric.__version__, transformers=transformers.__version__,
                       numpy=np.__version__, gpu=torch.cuda.get_device_name(0))
    run_fold(cli, torch, np, environment)


def run_fold(cli, torch, np, environment):
    split, ids, mapping, splits, provenance = load_inputs(cli)
    output = cli.output_dir
    handlers = [logging.StreamHandler()]
    if not cli.preflight:
        output.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(output / 'run.log')))
    logging.basicConfig(level=logging.INFO, handlers=handlers)
    with patch.object(sys, 'dont_write_bytecode', True):
        original, args = load_upstream(cli, torch)
    from data.process_esc_csr import ESC_dataset
    from torch.utils.data import DataLoader, RandomSampler

    datasets = {name: ESC_dataset(value) for name, value in split.items()}
    train_loader = DataLoader(datasets['train'], batch_size=1, sampler=RandomSampler(datasets['train']),
                              collate_fn=datasets['train'].collate_fn)
    model = build_model(original, args)
    params = dict(total=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    torch.cuda.reset_peak_memory_stats()
    if cli.preflight:
        preflight(torch, model, datasets, args.device, params)
        return
    optimizer = original.AdamW(optimizer_groups(model, args), lr=args.lr, eps=args.adam_epsilon)
    steps = len(train_loader) * EPOCHS
    scheduler = original.get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=steps * args.warm_up_ratio, num_training_steps=steps)
    identity = build_identity(cli, args, ids, provenance, environment)
    card_path = output / '{}_fold{}.yaml'.format(cli.model_id, cli.fold)
    last = output / 'last.pt'
    if cli.resume:
        saved = torch.load(str(last), map_location='cpu')
        if saved['identity'] != identity:
            raise ValueError('Resume identity mismatch: source, data, split, configuration or environment changed')
        # The checkpoint and its embedded progress are one atomic epoch boundary.
        card = saved['card']
        if not (output / Path(card['best_checkpoint']).name).is_file():
            raise ValueError('Missing best checkpoint')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        restore_rng(torch, np, saved['rng'])
        del saved
        logging.info('Resuming after epoch %s', card['completed_epoch'])
    else:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT),
                                           universal_newlines=True).strip()
        ram_gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024 ** 3
        card = build_card(cli, identity, params, ram_gb, revision)
        atomic_json(card_path, card)
    atomic_json(output / 'split_documents.json', ids)

    def timed(field, fn, *arguments):
        torch.cuda.synchronize()
        started = time.monotonic()
        value = fn(*arguments)
        torch.cuda.synchronize()
        card['time'][field] += (time.monotonic() - started) / 60
        card['peak_vram_gb'] = max(card['peak_vram_gb'], torch.cuda.max_memory_allocated() / 1024 ** 3)
        return value

    for epoch in range(card['completed_epoch'] + 1, EPOCHS + 1):
        model.zero_grad()
        timed('train_min', original.train_epoch, args, model, train_loader, optimizer, scheduler, epoch)
        dev_rows = timed('dev_min', infer, torch, model, datasets['dev'], args.device, cli, epoch)
        metric = evaluate(dev_rows)['all']['existence']['f1']
        previous = card.get('best_checkpoint')
        if metric >= card['best_dev_f1']:
            best = output / 'best_epoch{}.pt'.format(epoch)
            atomic_save(torch, best, dict(model=model.state_dict(), identity=identity, epoch=epoch,
                                          dev_rows=dev_rows))
            card.update(best_epoch=epoch, best_dev_f1=metric, best_checkpoint=str(best))
        card['completed_epoch'] = epoch
        atomic_save(torch, last, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                      scheduler=scheduler.state_dict(), rng=rng_state(torch, np),
                                      identity=identity, card=card))
        atomic_json(card_path, card)
        if previous and previous != card['best_checkpoint']:
            (output / Path(previous).name).unlink()
        logging.info('Epoch %s dev F1=%s best=%s', epoch, metric, card['best_epoch'])

    # last.pt retains the final training weights even if the best epoch was earlier.
    best = torch.load(str(output / Path(card['best_checkpoint']).name), map_location='cpu')
    if best['identity'] != identity or best['epoch'] != card['best_epoch']:
        raise ValueError('Best checkpoint mismatch')
    model.load_state_dict(best['model'])
    write_jsonl(output / 'dev_best.jsonl', best['dev_rows'])
    atomic_json(output / 'metrics_best.json', dict(epoch=best['epoch'], dev=evaluate(best['dev_rows'])))
    del best
    raw = output / 'test_best.jsonl'
    if cli.resume and raw.is_file():
        # A previous attempt may have stopped during validation or export.
        rows = read_jsonl(raw)
        if any(row['epoch'] != card['best_epoch'] for row in rows):
            raise ValueError('Saved test rows differ from the selected epoch')
        progress = json.loads(card_path.read_text())
        card['time']['infer_min'] = progress['time']['infer_min']
        card['peak_vram_gb'] = progress['peak_vram_gb']
    else:
        rows = timed('infer_min', infer, torch, model, datasets['test'], args.device, cli, card['best_epoch'])
        atomic_json(card_path, card)
        write_jsonl(raw, rows)
    card['results'] = export_predictions(cli, rows, mapping, ids, splits)
    card['status'] = 'completed'
    atomic_json(card_path, card)
    logging.info('Fold %s completed with best epoch %s', cli.fold, card['best_epoch'])


if __name__ == '__main__':
    main()
