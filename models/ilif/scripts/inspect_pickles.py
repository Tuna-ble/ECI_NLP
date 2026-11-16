"""Inspect pinned author pickles; metadata mode never loads tensor storage."""
import argparse
from collections import Counter, OrderedDict
import hashlib
import json
from itertools import combinations
from pathlib import Path
import pickle


class Feature:
    pass


class TensorMetadata:
    def __init__(self, shape):
        self.shape = shape


def skip_storage(payload):
    return None


def tensor_metadata(storage, offset, size, stride, requires_grad, hooks, *extra):
    return TensorMetadata(size)


class MetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {("__main__", "ESC_features"): Feature,
                   ("collections", "OrderedDict"): OrderedDict,
                   ("torch.storage", "_load_from_bytes"): skip_storage,
                   ("torch._utils", "_rebuild_tensor_v2"): tensor_metadata}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError("Unexpected global: {}.{}".format(module, name))
        return allowed[module, name]


def summarize(path, with_torch=False):
    if with_torch:
        import sys
        import torch  # noqa: F401
        setattr(sys.modules["__main__"], "ESC_features", Feature)
    with path.open("rb") as f:
        features = pickle.load(f) if with_torch else MetadataUnpickler(f).load()
    labels, types, positive_types = Counter(), Counter(), Counter()
    missing, duplicate, nonforward = 0, 0, 0
    for doc in features:
        assert len(doc.target) == len(doc.rel_type) == len(doc.event_pairs) == len(doc.t1_pos) == len(doc.t2_pos)
        labels.update(doc.target)
        types.update(doc.rel_type)
        positive_types.update(t for y, t in zip(doc.target, doc.rel_type) if y != 0)
        pairs = [tuple(pair) for pair in doc.event_pairs]
        assert set(tuple(sorted(pair)) for pair in pairs) == set(combinations(range(len(doc.node_event)), 2))
        missing += len(doc.node_event) * (len(doc.node_event) - 1) // 2 - len(pairs)
        duplicate += len(pairs) - len(set(pairs))
        nonforward += sum(a >= b for a, b in pairs)
    first = features[0]
    return {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "mode": "real_torch" if with_torch else "metadata_only_no_tensor_values",
            "documents": len(features), "topics": sorted(set(str(d.topic_id) for d in features)),
            "events": sum(len(d.node_event) for d in features), "labels": dict(labels),
            "pair_types": dict(types), "all_unordered_pairs_minus_stored": missing,
            "positive_pair_types": dict(positive_types),
            "duplicate_pairs": duplicate, "pairs_with_first_index_ge_second": nonforward,
            "fields": {key: type(value).__name__ for key, value in vars(first).items()},
            "first": {"topic_id": first.topic_id, "doc_id": first.doc_id,
                      "input_shape": list(first.enc_input_ids.shape),
                      "mask_shape": list(first.enc_mask_ids.shape),
                      "events": len(first.node_event), "pairs": len(first.event_pairs),
                      "sample_pairs": first.event_pairs[:5], "sample_labels": first.target[:5]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--with-torch", action="store_true", help="Load actual trusted tensors in the iLIF environment")
    args = parser.parse_args()
    print(json.dumps([summarize(path, args.with_torch) for path in args.paths], indent=2))


if __name__ == "__main__":
    main()
