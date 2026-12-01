"""Kaggle metadata adapter around the unchanged manifest training worker.

Training logic stays in run_manifest.py. The execution marker is part of its
existing provenance identity, so Kaggle resumes bind to this adapter's hash
and cannot silently consume a Colab snapshot. Only run-card platform metadata
is changed; no model/data/evaluation code is patched.
"""
import argparse
import hashlib
import json
from pathlib import Path


def execution_marker():
    return dict(platform='Kaggle',
                adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def stamp_features(features_dir):
    path = Path(features_dir) / 'provenance.json'
    provenance = json.loads(path.read_text())
    provenance['execution'] = execution_marker()
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(provenance, indent=2) + '\n')
    temporary.replace(path)


def record_platform(write_json):
    def write(path, value):
        if Path(path).name.startswith('ilif_fold') and Path(path).suffix == '.yaml':
            if value.get('identity', {}).get('provenance', {}).get('execution') != execution_marker():
                raise ValueError('Kaggle run identity lacks the execution adapter fingerprint')
            value['hardware']['platform'] = 'Kaggle'
        return write_json(path, value)
    return write


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--features-dir', type=Path, required=True)
    cli, _ = parser.parse_known_args()
    provenance = json.loads((cli.features_dir / 'provenance.json').read_text())
    if provenance.get('execution') != execution_marker():
        raise ValueError('Prepare/stamp Kaggle features with the Kaggle supervisor first')
    from models.ilif.scripts import run_manifest as worker
    original = worker.atomic_json
    worker.atomic_json = record_platform(original)
    try:
        worker.main()
    finally:
        worker.atomic_json = original


if __name__ == '__main__':
    main()
