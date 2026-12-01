"""Run the patched upstream main.py with a toy model/datamodule to test P4 (resume + time budget).

usage: python test_resume.py <upstream_dir> <out_dir>      (env DIFFUSECI_TIME_BUDGET_MIN optional)
The toy model reuses the real on_save_checkpoint/on_load_checkpoint from trainer.py (via ast).
Fake dev F1 per epoch: F1_SEQ; best = epoch 1. Test reports which epoch the loaded weights come from.
P5: TOY_F1_SEQ=0.30,0.05 -> the toy applies the upstream rule (dev F1 < 0.1 stops training), main.py tests and
exits 4, also when the time budget stops the same epoch.
"""
import argparse, ast, configparser, os, sys, time, types
import torch, torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset

upstream, out_dir = sys.argv[1], sys.argv[2]
# env TOY_F1_SEQ (comma list) replaces it, e.g. 0.30,0.05 to test P5 (dev F1 < 0.1 -> early stop, exit 4)
F1_SEQ = [float(x) for x in os.environ.get('TOY_F1_SEQ', '0.30,0.90,0.40,0.50,0.20').split(',')]

# --- reuse the real P4 hooks from trainer.py
src = open(os.path.join(upstream, 'diffus_ie/models/trainer.py'), encoding='utf-8').read()
cls = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef) and n.name == 'DiffusIEModel')
hooks = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name in ('on_save_checkpoint', 'on_load_checkpoint')]
assert len(hooks) == 2, 'P4 hooks not found'
ns = {}
exec(compile(ast.Module(body=hooks, type_ignores=[]), 'trainer_hooks', 'exec'), ns)


class ToyModel(pl.LightningModule):
    def __init__(self, params, *a, **k):
        super().__init__()
        self.save_hyperparameters()
        self.lin = nn.Linear(2, 2)
        self.register_buffer('trained_epochs', torch.zeros(()))
        self.val_n = 0

    on_save_checkpoint = ns['on_save_checkpoint']
    on_load_checkpoint = ns['on_load_checkpoint']

    def training_step(self, batch, i):
        time.sleep(1.0)
        return self.lin(batch[0]).sum()

    def on_train_epoch_end(self):
        self.trained_epochs += 1

    def validation_step(self, batch, i):
        self.val_n += 1

    def on_validation_epoch_end(self):
        if self.val_n > 5:       # skip sanity check, like upstream (len(val_labels) > 5)
            F1 = F1_SEQ[self.current_epoch]
            self.log('hp_metric', F1)
            if not hasattr(self, 'val_result') or self.val_result[-1] < F1:
                self.val_result = (0.0, 0.0, F1)
            if F1 < 0.1:         # same rule and P5 attribute as trainer.py on_validation_epoch_end
                self.trainer.should_stop = True
                self.low_f1_stop = (self.trainer.current_epoch, F1)
            print(f"  [toy] epoch {self.current_epoch} dev F1 {F1}, best so far {self.val_result}")
        self.val_n = 0

    def test_step(self, batch, i):
        pass

    def on_test_epoch_end(self):
        self.result = (0.0, 0.0, float(self.trained_epochs))   # F1 := how many epochs the weights saw
        print(f"  [toy] test uses weights after {int(self.trained_epochs)} epoch(s)")

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), 1e-3)
        sch = torch.optim.lr_scheduler.StepLR(opt, 1)
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'interval': 'step'}}


class ToyDM(pl.LightningDataModule):
    def __init__(self, params, fold):
        super().__init__()
    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.randn(32, 2)), batch_size=8)
    def val_dataloader(self):      # 6 batches > 5, sanity check (3) < 5
        return DataLoader(TensorDataset(torch.randn(48, 2)), batch_size=8)
    test_dataloader = train_dataloader


# --- stub the heavy imports of main.py
def mod(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m
mod('optuna', trial=types.SimpleNamespace(Trial=object))
mod('optuna.integration', PyTorchLightningPruningCallback=object)
mod('arguments', create_argument_parser=None)
mod('diffus_ie'); mod('diffus_ie.data_modules'); mod('diffus_ie.models')
mod('diffus_ie.data_modules.data_modules', EREDataModule=ToyDM)
mod('diffus_ie.models.trainer', DiffusIEModel=ToyModel)
sys.path.insert(0, upstream)
import main  # noqa: E402

os.makedirs(out_dir, exist_ok=True)
cfg = os.path.join(out_dir, 'config.ini')
with open(cfg, 'w') as f:
    f.write('[ESL]\ndatasets = ESL\nseed = 1741\nn_fold = 1\nnum_labels = 2\n')
os.chdir(out_dir)
args = argparse.Namespace(data_name='ESL', config_file=cfg, output_dir=os.path.join(out_dir, 'exp'),
                          intra=True, inter=True, block_type='toy', num_epochs=4, encoder_warm_up=1,
                          devices=1, gradient_accumulation_steps=1, tuning=False, training=True,
                          testing=True, load_checkpoint=None)
main.run(args=args)
