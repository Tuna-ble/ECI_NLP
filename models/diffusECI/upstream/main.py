import argparse
import configparser
import gc
import glob
from pathlib import Path
import random
from typing import Dict
import optuna
from optuna.integration import PyTorchLightningPruningCallback
from pytorch_lightning import Trainer, seed_everything
import torch
import torch.nn as nn
import os
import sys
import time
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning import loggers as pl_loggers

from arguments import create_argument_parser
from diffus_ie.data_modules.data_modules import EREDataModule
from diffus_ie.models.trainer import DiffusIEModel

torch.backends.cuda.matmul.allow_tf32 = True
os.environ["TOKENIZERS_PARALLELISM"] = "false"


"""
TODO: Add EMA to stablize the training process
"""


class EpochTimeBudget(Callback):
    """patch P4: stop at an epoch boundary when the next epoch would not fit in the time budget.

    Budget (minutes) from env DIFFUSECI_TIME_BUDGET_MIN, counted from process start.
    The full-state last.ckpt of the finished epoch is saved, so rerunning continues from there.
    """
    def __init__(self, budget_min: float):
        self.budget_s = budget_min * 60
        self.t_epoch = None
        self.stopped = False

    def on_train_epoch_start(self, trainer, pl_module):
        self.t_epoch = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        last = time.time() - self.t_epoch          # includes the validation of this epoch
        used = time.time() - _T0
        if trainer.current_epoch + 1 < trainer.max_epochs and used + 1.1 * last > self.budget_s:
            trainer.should_stop = True
            self.stopped = True
            print(f"[resume] time budget: used {used/60:.0f} min, last epoch {last/60:.0f} min "
                  f"-> stop after epoch {trainer.current_epoch}")


_T0 = time.time()

def run(trial: optuna.trial.Trial = None, args = None):
    seed_everything(1741, workers=True)
    # Args configure
    args_config = configparser.ConfigParser(allow_no_value=False)
    args_config.read(args.config_file)
    job = args.data_name
    assert job in args_config
    if trial != None:
        # Tuning space
        config = {'num_epochs': trial.suggest_categorical('num_epochs', [20, 30, 50]),
                  'encoder_warm_up': trial.suggest_categorical('encoder_warm_up', [1, 3, 5, 10]),
                  'diffusion_train_step': trial.suggest_categorical('diffusion_train_step', [1000]),
                  'diffusion_inference_step': trial.suggest_categorical('diffusion_inference_step', [100]),
                  'block_type': trial.suggest_categorical('block_type', ["in-context", "adaLN-Zero"]), # 
                  'diff_depth': trial.suggest_categorical('diff_depth', [2, 4, 6, 8]),
                  'diff_lr': trial.suggest_categorical('diff_lr', [1e-6, 3e-6, 5e-6, 1e-5]),
                  'encoder_lr': trial.suggest_categorical('encoder_lr', [1e-6, 3e-6, 5e-6, 8e-6, 1e-5, 2e-5]),
                  'head_lr': trial.suggest_categorical('head_lr', [1e-5, 3e-5, 5e-5, 8e-5, 1e-4]),}
        
        print("Hyperparams: {}".format(config))
        config.update(dict(args_config.items(job)))
        args = vars(args)
        for key in config:
            if config[key] in ['True', 'False']:
                config[key] = True if config[key]=='True' else False
            if config[key] == 'None':
                config[key] = None
            if type(config[key]) == str:
                if config[key].isdigit():
                    config[key] = int(config[key])
            args[key] = config[key]
        args = argparse.Namespace(**args)
    else:
        args = dict(vars(args))
        job_config = dict(args_config.items(job))
        for key in job_config:
            if job_config[key] in ['True', 'False']:
                job_config[key] = True if job_config[key]=='True' else False
            if job_config[key] == 'None':
                job_config[key] = None
            if type(job_config[key]) == str:
                if job_config[key].isdigit():
                    job_config[key] = int(job_config[key])
        args.update(job_config)
        args = argparse.Namespace(**args)
    print(args)

    f1s = []
    ps = []
    rs = []
    early_stops = []   # patch P5: folds stopped by the upstream rule dev F1 < 0.1 (trainer.py)
    for i in range(int(args.n_fold)):
        print(f"TRAINING AND TESTING IN FOLD {i}: ")
        
        dm = EREDataModule(params=args, fold=i)
        model = DiffusIEModel(params=args)

        checkpoint_save_dir = os.path.join(
            args.output_dir,
            f'{args.data_name}'
            f'-intra_{args.intra}'
            f'-inter_{args.inter}'
            f'-block_type_{args.block_type}',
            f'fold_{i}')
        checkpoint_save_dir = Path(checkpoint_save_dir)
        checkpoint_save_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_callback = ModelCheckpoint(
                                    dirpath=checkpoint_save_dir,
                                    every_n_epochs=1,
                                    save_top_k=1,
                                    monitor='hp_metric',
                                    mode='max',
                                    filename='{epoch}-{hp_metric:.2f}', # this cannot contain slashes
                                    save_weights_only=True,  # patch P2: no optimizer state (RAM/Drive)
                                    )
        # patch P4: full-state checkpoint (optimizer, scheduler, epoch) after every epoch for resuming
        last_callback = ModelCheckpoint(dirpath=checkpoint_save_dir, save_last=True, save_top_k=0)
        budget_min = os.environ.get('DIFFUSECI_TIME_BUDGET_MIN')
        budget_callback = EpochTimeBudget(float(budget_min)) if budget_min else None
        lr_logger = LearningRateMonitor(logging_interval='step')
        tb_logger = pl_loggers.TensorBoardLogger(save_dir=checkpoint_save_dir)

        if trial != None:
            optuna_callback = PyTorchLightningPruningCallback(trial, monitor="hp_metric/f1_val")
            callbacks = [lr_logger, checkpoint_callback, optuna_callback,]
        else:
            callbacks = [lr_logger, checkpoint_callback, last_callback,]
            if budget_callback is not None:
                callbacks.append(budget_callback)

        if args.tuning or args.training:
            trainer = Trainer(
                logger=tb_logger,
                max_epochs=args.num_epochs + args.encoder_warm_up, 
                accelerator="auto" if torch.cuda.is_available() else "cpu", 
                devices=args.devices,
                precision='16-mixed',
                # strategy='ddp_find_unused_parameters_true',
                accumulate_grad_batches=args.gradient_accumulation_steps,
                num_sanity_val_steps=3, 
                check_val_every_n_epoch=1,
                callbacks = [*callbacks],
            )

            print("Training....")
            # patch P4: continue from last.ckpt of this run dir if it exists
            last_ckpt = checkpoint_save_dir / 'last.ckpt'
            resume_from = str(last_ckpt) if last_ckpt.exists() else None
            if resume_from:
                print(f"[resume] continuing from {resume_from}")
            trainer.fit(model, datamodule=dm, ckpt_path=resume_from)
            # patch P5: an early stop is an error, not a pause: test as upstream does, then exit 4 at the end
            low_f1 = getattr(model, 'low_f1_stop', None)
            if low_f1 is not None:
                # PATCH(TV1): P5, best dev F1 and best checkpoint (epoch=N-...) before the stop (TV4 2026-11-26)
                best_name = Path(checkpoint_callback.best_model_path).name
                best_epoch = best_name.split('-')[0].split('=')[-1] if best_name.startswith('epoch=') else best_name
                early_stops.append((i, *low_f1, model.val_result[-1], best_epoch))
            elif budget_callback is not None and budget_callback.stopped:
                print(f"[resume] PAUSED at epoch {trainer.current_epoch}/{trainer.max_epochs}: "
                      f"rerun the same command (same run dir) to continue")
                sys.exit(3)
            p, r, f1 = model.val_result

            if args.testing:
                best_checkpoint_path = checkpoint_callback.best_model_path
                # patch P2: after fit Lightning moves the model and Adam state to CPU RAM;
                # free them before loading the best checkpoint (Colab 12.7 GB RAM, exit 137).
                # dm.trainer still points to the trainer, so `del` alone frees nothing:
                # clear the optimizer state and drop that reference first.
                for opt in trainer.optimizers:
                    opt.state.clear()
                dm.trainer = None
                model.cpu()
                del trainer, model
                gc.collect()
                torch.cuda.empty_cache()
                model = DiffusIEModel.load_from_checkpoint(best_checkpoint_path, map_location=torch.device('cpu'))
                trainer = Trainer(
                    logger=tb_logger,
                    accelerator="auto" if torch.cuda.is_available() else "cpu",
                    devices=args.devices,
                    precision='16-mixed',
                    callbacks=[lr_logger,],
                )
                trainer.test(model, datamodule=dm)
                p, r, f1 = model.result

        if args.testing and not (args.training or args.tuning):
            assert args.load_checkpoint != None
            checkpoint = args.load_checkpoint
            model = DiffusIEModel.load_from_checkpoint(checkpoint, map_location=torch.device('cpu'))

            trainer = Trainer(
                logger=tb_logger,
                max_epochs=args.num_epochs, 
                accelerator="auto" if torch.cuda.is_available() else "cpu", 
                devices=1,
                precision='16-mixed',
                accumulate_grad_batches=args.gradient_accumulation_steps,
                num_sanity_val_steps=3, 
                check_val_every_n_epoch=2,
                callbacks = [lr_logger,],
            )

            print("Testing .....")
            trainer.test(model, datamodule=dm)
            p, r, f1 = model.result

        f1s.append(f1)
        ps.append(p)
        rs.append(r)
        print(f"RESULT IN FOLD {i}: ")
        print(f"F1: {f1}")
        print(f"P: {p}")
        print(f"R: {r}")
        # shutil.rmtree(f'{output_dir}')
    
    f1 = sum(f1s)/len(f1s)
    p = sum(ps)/len(ps)
    r = sum(rs)/len(rs)
    print(f"F1: {f1} - P: {p} - R: {r}")

    record_file_name = f'result_{args.data_name}_intra_{args.intra}_inter_{args.inter}.log'
    with open(record_file_name, 'a', encoding='utf-8') as f:
        f.write(f"Dataset: {args.data_name} (Intra: {args.intra}, Inter: {args.inter}) \n")
        f.write(f"Random_state: 1741\n")
        if trial != None:
            f.write(f"Hyperparams: \n {trial.params.items()}\n")
        else:
            f.write(f"Hyperparams: \n {args}\n")
        f.write(f"F1: {f1}  \n")
        f.write(f"P: {p} \n")
        f.write(f"R: {r} \n")
        f.write(f"{'--'*10} \n")

    if early_stops:   # patch P5
        for fold, epoch, dev_f1, best_f1, best_epoch in early_stops:
            # PATCH(TV1): P5, TV4 2026-11-26: not usable only when the best dev F1 < 0.1
            usable = (f"stopped early, result = best checkpoint (epoch {best_epoch}, dev F1 {best_f1:.4f})"
                      if best_f1 >= 0.1 else f"best dev F1 {best_f1:.4f} < 0.1: the result above is not usable")
            print(f"[early_stop] fold {fold}: dev F1 {dev_f1:.4f} < 0.1 at epoch {epoch}, "
                  f"training stopped by the upstream rule (trainer.py); {usable}")
        sys.exit(4)
    return f1

if __name__ == '__main__':
    # parse arguments
    args = create_argument_parser()
    if args.tuning:
        pruner = optuna.pruners.MedianPruner()
        func = lambda trial: run(trial=trial, args=args)

        study = optuna.create_study(direction="maximize", pruner=pruner)
        study.optimize(func, n_trials=50)

        print("Number of finished trials: {}".format(len(study.trials)))

        print("Best trial:")
        trial = study.best_trial

        print("  Value: {}".format(trial.value))

        print("  Params: ")
        for key, value in trial.params.items():
            print("    {}: {}".format(key, value))
    else:
        run(args=args)
