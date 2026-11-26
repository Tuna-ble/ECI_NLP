"""Continue the original Colab manifest run on one Kaggle GPU.

Keep run_manifest.py byte-for-byte compatible with existing Colab checkpoints.
Only the restored identity's GPU name may change, in memory. The original worker
still compares every source, data, split, environment and hyperparameter field
before loading model/optimizer/scheduler/RNG states. Never rewrite Drive snapshots.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path


def prepare_features(features_dir):
    """Remove the old separate-Kaggle run marker from locally generated inputs."""
    path = Path(features_dir) / 'provenance.json'
    value = json.loads(path.read_text())
    if 'execution' in value:
        del value['execution']
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(value, indent=2) + '\n')
        temporary.replace(path)


def adapt_checkpoint(saved, card, gpu, device_count):
    """Allow GPU migration only; retain all other identity fields unchanged."""
    # The tensor checkpoint retains tuple-valued upstream args (metadata), while
    # the JSON run card represents those tuples as arrays. Normalize only this
    # card check, never the identity used by the original worker's comparison.
    if not isinstance(saved, dict) or json.loads(json.dumps(saved.get('identity'))) != card.get('identity'):
        raise ValueError('Restored checkpoint identity differs from its verified run card')
    identity = saved['identity']
    if not isinstance(identity, dict) or identity.get('provenance', {}).get('execution'):
        raise ValueError('Expected the original Colab manifest run, not a separate Kaggle run')
    if device_count != 1 or len(saved.get('rng', {}).get('cuda', [])) != 1:
        raise ValueError('Continuation requires exactly one visible GPU and one saved CUDA RNG state')
    for field in ('model', 'optimizer', 'scheduler', 'rng'):
        if field not in saved:
            raise ValueError('Missing full resume state: ' + field)
    # Copy the container/identity; model, optimizer, scheduler and RNG objects are
    # retained as loaded. The immutable archive and local last.pt are untouched.
    return dict(saved, identity=dict(identity, gpu=gpu))


@contextmanager
def continuation_context(worker, torch, output, fold, resume):
    original_load, original_json = torch.load, worker.atomic_json
    last = (output / 'last.pt').resolve()
    card_path = output / 'ilif_fold{}.yaml'.format(fold)
    card = json.loads(card_path.read_text()) if resume else None
    origin = {}
    adapter_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    gpu = torch.cuda.get_device_name(0)

    def load(path, *args, **kwargs):
        saved = original_load(path, *args, **kwargs)
        if isinstance(path, (str, Path)) and Path(path).resolve() == last:
            if not resume:
                raise ValueError('A new fold must not load last.pt')
            adapted = adapt_checkpoint(saved, card, gpu, torch.cuda.device_count())
            origin.update(platform=card['hardware']['platform'], gpu=saved['identity']['gpu'],
                          completed_epoch=card['completed_epoch'])
            print('Continuing confirmed epoch {}: {} / {} -> Kaggle / {}. '
                  'All non-GPU identity checks remain enabled.'.format(
                      card['completed_epoch'], origin['platform'], origin['gpu'], gpu), flush=True)
            return adapted
        return saved

    def write(path, value):
        if Path(path) == card_path:
            value['hardware']['platform'] = 'Kaggle'
            session = value['sessions'][-1]
            session.update(platform='Kaggle', gpu=gpu, continuation_adapter_sha256=adapter_hash)
            if resume:
                if not origin:
                    raise ValueError('Resume checkpoint was not validated before writing the run card')
                session['resumed_from'] = dict(origin)
        return original_json(path, value)

    torch.load, worker.atomic_json = load, write
    try:
        yield
    finally:
        torch.load, worker.atomic_json = original_load, original_json


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--resume', action='store_true')
    cli, _ = parser.parse_known_args()
    provenance = json.loads((cli.features_dir / 'provenance.json').read_text())
    if 'execution' in provenance:
        raise ValueError('Prepare Colab-compatible features with the Kaggle supervisor')
    import torch
    from models.ilif.scripts import run_manifest as worker
    with continuation_context(worker, torch, cli.output_dir.resolve(), cli.fold, cli.resume):
        worker.main()


if __name__ == '__main__':
    main()
