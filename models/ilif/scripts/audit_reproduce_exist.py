"""Audit pinned binary pickles without remapping the author's KFold indices."""
import argparse
import hashlib
import json
from pathlib import Path

from models.ilif.scripts.inspect_pickles import MetadataUnpickler
from models.ilif.scripts.prepare_data import variant_hashes


def load(directory, variant):
    pools = {}
    for split in ('train', 'dev'):
        name = 'EventStoryLine_bert_intra_and_inter_{}_features.pkl'.format(split)
        path = Path(directory) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != variant_hashes(variant)[name]:
            raise ValueError('Pinned SHA256 mismatch: ' + str(path))
        with path.open('rb') as stream:
            pools[split] = MetadataUnpickler(stream).load()
    return pools


def candidates(doc, binary):
    if not len(doc.event_pairs) == len(doc.target) == len(doc.rel_type):
        raise ValueError('Pair array lengths differ')
    result = {}
    for pair, label, kind in zip(doc.event_pairs, doc.target, doc.rel_type):
        key = tuple(sorted(map(int, pair)))
        if key in result or label not in ((0, 1) if binary else (0, 1, 2)):
            raise ValueError('Duplicate pair or invalid label')
        result[key] = (int(label != 0), int(kind))
    return result


def kfold_indices(count, fold, seed=209):
    """Match sklearn KFold(shuffle=True), including uneven fold sizes."""
    import numpy as np
    if fold not in range(1, 6) or count < 5:
        raise ValueError('Expected fold 1..5 and at least five documents')
    indices = np.arange(count)
    np.random.RandomState(seed).shuffle(indices)
    sizes = [count // 5 + int(i < count % 5) for i in range(5)]
    start = sum(sizes[:fold - 1])
    test = sorted(map(int, indices[start:start + sizes[fold - 1]]))
    train = sorted(set(range(count)) - set(test))
    return train, test


def native_split(pools, fold):
    train, test = kfold_indices(len(pools['train']), fold)
    return dict(train=[str(pools['train'][i].doc_id) for i in train],
                test=[str(pools['train'][i].doc_id) for i in test],
                dev=[str(d.doc_id) for d in pools['dev']])


def audit(default_dir, exist_dir, reference_path, fold=1):
    default, exist = load(default_dir, 'default'), load(exist_dir, 'exist')
    reference = json.loads(Path(reference_path).read_text())
    split = native_split(exist, 1)
    if [len(split[k]) for k in ('train', 'test', 'dev')] != [186, 47, 25]:
        raise ValueError('Unexpected split counts; report to TV4')
    for key in split:
        if split[key] != reference[key]:
            raise ValueError('Native exist KFold differs from reference; stop and report to TV4: ' + key)
    totals = dict(added_pairs=0, missing_pairs=0, changed_binary_labels=0,
                  changed_pair_types=0, pairs=0, reversed_pairs=0)
    for part in ('train', 'dev'):
        if [str(d.doc_id) for d in default[part]] != [str(d.doc_id) for d in exist[part]]:
            raise ValueError('Author document order differs; report to TV4')
        for old, new in zip(default[part], exist[part]):
            if len(old.node_event) != len(new.node_event) or old.sentences != new.sentences:
                raise ValueError('Event counts or sentences differ')
            a, b = candidates(old, False), candidates(new, True)
            totals['added_pairs'] += len(b.keys() - a.keys())
            totals['missing_pairs'] += len(a.keys() - b.keys())
            totals['changed_binary_labels'] += sum(a[k][0] != b[k][0] for k in a.keys() & b.keys())
            totals['changed_pair_types'] += sum(a[k][1] != b[k][1] for k in a.keys() & b.keys())
            totals['pairs'] += len(b)
            totals['reversed_pairs'] += sum(x > y for x, y in new.event_pairs)
    split = native_split(exist, fold)
    if split != native_split(default, fold):
        raise ValueError('Native default/exist split differs; report to TV4')
    return dict(seed=209, fold=fold, split_documents=split, comparison=totals,
                data_sha256={v: variant_hashes(v) for v in ('default', 'exist')},
                mode='metadata_only_no_tensor_values')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--default-dir', type=Path, required=True)
    parser.add_argument('--exist-dir', type=Path, required=True)
    parser.add_argument('--reference-split', type=Path, default=Path('runs/evidence/ilif_repro_fold1/split_documents.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.default_dir, args.exist_dir, args.reference_split, args.fold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['comparison'], indent=2))


if __name__ == '__main__':
    main()
