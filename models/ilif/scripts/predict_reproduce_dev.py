"""Supplemental CPU dev inference from trusted best weights; no training changes.

Uses BERT-base configuration and loads every checkpoint parameter strictly. The
two upstream CUDA-only allocations in CGE.group are placed on the input device
in memory. Report this as supplemental CPU inference, not original GPU output.
"""
import argparse
from argparse import Namespace
import hashlib
import importlib
import json
from pathlib import Path
import pickle
import sys
import time
from unittest.mock import patch

from models.ilif.adapters.merge_labels import evaluate
from models.ilif.scripts.inspect_pickles import Feature


def cpu_group(xs, beta_1, beta_2):
    import torch
    if len(xs) == 0:
        return None
    out = torch.stack(xs)
    if out.numel() == 0:
        return out.view(0, out.size(-1))
    n, d = out.shape[1:]
    final_out = torch.zeros(n, d, device=out.device)
    mask = torch.all(out[1] == 0, dim=1)
    final_out[mask] = out[0, mask]
    final_out[~mask] = out[0, ~mask] * beta_1 + out[1, ~mask] * beta_2
    return final_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dev-pickle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    import torch
    import torch_geometric
    import transformers
    from transformers import BertConfig, BertModel
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(str(args.checkpoint), map_location='cpu', weights_only=False)
    identity = checkpoint['identity']
    if hashlib.sha256(args.dev_pickle.read_bytes()).hexdigest() != identity['data_sha256']['dev']:
        raise ValueError('Dev pickle does not match checkpoint identity')
    root = Path(__file__).resolve().parents[3]
    for name, expected in identity['source_sha256'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Training source mismatch: ' + name)
    sys.path.insert(0, str(root / 'models/ilif/upstream'))
    cge = importlib.import_module('model.CGE')
    module = importlib.import_module('model.model')
    from data.process_esc_csr import ESC_dataset
    setattr(sys.modules['__main__'], 'ESC_features', Feature)
    with args.dev_pickle.open('rb') as handle:
        docs = pickle.load(handle)
    config = BertConfig()
    parameters = Namespace(**identity['hyperparameters'])
    parameters.device = torch.device('cpu')
    with patch.object(module.BertModel, 'from_pretrained', side_effect=lambda name: BertModel(config)):
        model = module.bertCSRModel(parameters)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    rows = []
    started = time.monotonic()
    with patch.object(cge, 'group', cpu_group), torch.no_grad():
        for i, doc in enumerate(docs, 1):
            batch = ESC_dataset([doc]).collate_fn([doc])
            inputs = dict(zip(('enc_input_ids', 'enc_mask_ids', 'node_event', 't1_pos',
                              't2_pos', 'target', 'rel_type', 'event_pairs'), batch))
            _, logits = model(**inputs)
            predictions = logits.argmax(-1).tolist()
            if len(predictions) != len(doc.event_pairs):
                raise ValueError('Incomplete dev predictions')
            for (a, b), gold, pred, kind in zip(doc.event_pairs, doc.target, predictions, doc.rel_type):
                rows.append(dict(doc_id=str(doc.doc_id), node1=int(a), node2=int(b),
                                 gold=int(gold), pred=int(pred), pair_type='inter' if kind else 'intra',
                                 model='ilif', fold=identity['fold'], epoch=checkpoint['epoch'], split='dev'))
            print('Dev {}/{}: {} | {:.1f}s'.format(i, len(docs), doc.doc_id, time.monotonic() - started), flush=True)
    with args.output.open('x', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')
    result = dict(epoch=checkpoint['epoch'], split='dev', documents=len(docs), metrics=evaluate(rows),
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  predictions_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                  environment=dict(python=sys.version.split()[0], torch=torch.__version__,
                                   pyg=torch_geometric.__version__, transformers=transformers.__version__),
                  device='cpu', bert_config=config.to_dict(), seconds=time.monotonic() - started,
                  method='Supplemental CPU inference; strict checkpoint load; CGE group CUDA allocations moved to input device in memory; no source edits')
    with args.output.with_suffix('.score.json').open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['metrics'], indent=2))


if __name__ == '__main__':
    main()
