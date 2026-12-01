"""CPU test of no_diffusion.py on the real upstream DiffusIEModel (trainer.py / model.py), tiny encoder.

Needs the upstream pip versions (torch, pytorch-lightning 2.0.4, transformers 4.30.2, diffusers 0.18.2,
einops, scikit-learn); no GPU, no download: AutoModel.from_pretrained is replaced by a 1-layer RoBERTa.

1. control, upstream as is: encoder_warm_up = 1, 3 epochs -> the diffusion network must run (epochs 1-2
   and validation / test), i.e. the test can see diffusion being used;
2. with no_diffusion.install(): train 3 epochs, reload the best checkpoint with load_from_checkpoint, test ->
   the diffusion network must never run and use_diff must be False in every step.

Usage: python models/baselines/roberta_pair/test_no_diffusion.py
"""
import argparse
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
UPSTREAM = HERE.parents[1] / 'diffusECI' / 'upstream'
sys.path.insert(0, str(UPSTREAM))

import transformers  # noqa: E402
from transformers import RobertaConfig, RobertaModel  # noqa: E402

TINY = RobertaConfig(vocab_size=60, hidden_size=768, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=40)
transformers.AutoModel.from_pretrained = classmethod(lambda cls, *a, **k: RobertaModel(TINY))

import pytorch_lightning as pl  # noqa: E402
from diffus_ie.models import trainer as T  # noqa: E402


def params():
    return argparse.Namespace(
        data_name='ESL', model_name='roberta-base', hf_cache=None, block_type='in-context', diff_depth=1,
        num_labels=2, label_max_len=6, batch_size=4, diffusion_train_step=10, diffusion_inference_step=2,
        encoder_warm_up=1, use_diffusion=False, diff_lr=1e-4, encoder_lr=1e-4, head_lr=1e-4)


def data(n=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    items = []
    for i in range(n):
        items.append((torch.randint(3, 60, (12,), generator=g), torch.randint(3, 60, (6,), generator=g),
                      (1 + i % 5, 6 + i % 5), i % 2))

    def collate(batch):
        ids = torch.stack([b[0] for b in batch])
        lab_ids = torch.stack([b[1] for b in batch])
        return (ids, torch.ones_like(ids), lab_ids, torch.ones_like(lab_ids), [b[2] for b in batch],
                torch.tensor([b[3] for b in batch]))
    return DataLoader(items, batch_size=4, collate_fn=collate)


def spy(model, log):
    """Count calls of the diffusion network and record use_diff at every step."""
    model.model.register_forward_hook(lambda *a: log.__setitem__('diffusion_calls', log['diffusion_calls'] + 1))
    for name in ('training_step', 'validation_step', 'test_step'):
        orig = getattr(model, name)

        def wrapped(*a, _orig=orig, _name=name, **k):
            log.setdefault(_name, set()).add(model.use_diff)
            return _orig(*a, **k)
        setattr(model, name, wrapped)


def run(tag, tmp):
    pl.seed_everything(0)
    log = {'diffusion_calls': 0}
    model = T.DiffusIEModel(params=params())
    spy(model, log)
    ckpt = pl.callbacks.ModelCheckpoint(dirpath=tmp, monitor='hp_metric', mode='max', save_top_k=1)
    trainer = pl.Trainer(max_epochs=3, accelerator='cpu', logger=False, callbacks=[ckpt],
                         enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
    model.metric = lambda p, l, verbose=True: (0.5, 0.5, 0.5)   # tiny data: skip sklearn report
    trainer.fit(model, data(), data(seed=1))
    best = T.DiffusIEModel.load_from_checkpoint(ckpt.best_model_path, map_location='cpu')
    log['use_diff_after_load'] = best.use_diff
    spy(best, log)
    best.metric = model.metric
    trainer.test(best, data(seed=2), verbose=False)
    print(f'[{tag}]', {k: sorted(v) if isinstance(v, set) else v for k, v in log.items()})
    return log


def main():
    with tempfile.TemporaryDirectory() as tmp:
        ctrl = run('control: upstream', tmp + '/a')
        assert ctrl['diffusion_calls'] > 0 and True in ctrl['training_step'], 'control should use diffusion'
        import no_diffusion
        no_diffusion.install()
        base = run('baseline: no_diffusion', tmp + '/b')
    assert base['diffusion_calls'] == 0, 'diffusion network ran in the baseline'
    for k in ('training_step', 'validation_step', 'test_step'):
        assert base[k] == {False}, f'{k}: use_diff {base[k]}'
    assert base['use_diff_after_load'] is False
    print('OK: no diffusion in train / val / test, also after load_from_checkpoint')


if __name__ == '__main__':
    main()
