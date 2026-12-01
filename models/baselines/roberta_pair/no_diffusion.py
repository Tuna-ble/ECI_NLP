"""W3-TV1-03: RoBERTa baseline = DiffusECI without the diffusion module (paper ablation "RoBERTa", Table 3).

The baseline is upstream DiffusECI's own non-diffusion branch: the trigger vectors h_e1, h_e2 of the last
encoder layer are concatenated and fed to the same two-layer MLP `predictor` (trainer.py:200-207 train,
231-233 val, 292-294 test). Upstream cannot run it on its own:
- trainer.py:33 sets `self.use_diff = True` after reading --use_diffusion (the flag has no effect), and
- on_train_epoch_start (trainer.py:138-142) switches diffusion on after --encoder_warm_up epochs, and
  load_from_checkpoint re-runs __init__, so test would use the (untrained) diffusion branch.
Removing trainer.py:33 is not an option: --use_diffusion is store_true with default False (arguments.py:31),
so every DiffusECI command (run_fold.sh does not pass it) would silently become the baseline.

So this wrapper patches DiffusIEModel in memory (upstream/ untouched) to keep use_diff = False in __init__
(hence also after load_from_checkpoint) and in every epoch, then runs the given script in the same process.
The diffusion module is still built (unused, no gradients; AdamW skips parameters without grad), so the
parameter count in the Lightning summary includes it; the run card must say so.

Usage:
  python models/baselines/roberta_pair/no_diffusion.py <script.py> [script args...]
  e.g. <script.py> = models/diffusECI/upstream/main.py or models/diffusECI/adapters/from_manifest.py;
  scripts/run_fold.sh does this when BASELINE=roberta.
"""
import runpy
import sys
from pathlib import Path

UPSTREAM = Path(__file__).resolve().parents[2] / 'diffusECI' / 'upstream'


def install():
    sys.path.insert(0, str(UPSTREAM))
    from diffus_ie.models.trainer import DiffusIEModel
    if getattr(DiffusIEModel, '_no_diffusion', False):
        return DiffusIEModel
    orig_init = DiffusIEModel.__init__

    # Same signature as the original (params, *args, **kwargs): save_hyperparameters() reads the init
    # arguments from the calling frames, and load_from_checkpoint calls cls(params=...) with them.
    def __init__(self, params, *args, **kwargs):
        orig_init(self, params, *args, **kwargs)
        self.use_diff = False

    def on_train_epoch_start(self):
        self.use_diff = False

    DiffusIEModel.__init__ = __init__
    DiffusIEModel.on_train_epoch_start = on_train_epoch_start
    DiffusIEModel._no_diffusion = True
    print('[roberta_pair] DiffusIEModel patched: use_diff = False in train / val / test (no diffusion)')
    return DiffusIEModel


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    script = sys.argv[1]
    install()
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
