"""Copy or download author pickles at the pinned commit, checking SHA256."""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request

COMMIT = "d89b0267051183da52d59ac5bb8d2b3fa775c8eb"
# Filled from the locally cloned, unmodified upstream blobs.
HASHES = {'EventStoryLine_bert_intra_and_inter_train_features.pkl': '792bd3f26b3565cfea427df3c1a3ad83c8a1a2ec0dba1feab101b5a9cee5e08f', 'EventStoryLine_bert_intra_and_inter_dev_features.pkl': '0c1392087b00d9bdda0d8fc3c04ac8856eb5af8ef71d94431f7a98f2b7621d4c'}


EXIST_HASHES = {
    'EventStoryLine_bert_intra_and_inter_train_features.pkl': '728c00c43f74c34a95883984c02e7a78d553be5186f9e83df8c954ed71a18999',
    'EventStoryLine_bert_intra_and_inter_dev_features.pkl': 'c128c11485793ba8095d1cf2b56abb665cb57c7cc60c0a0305b1672940eb057f'}


def variant_hashes(variant):
    return {'default': HASHES, 'exist': EXIST_HASHES}[variant]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-variant", choices=("default", "exist"), default="default")
    parser.add_argument("--local-upstream", type=Path)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, expected in variant_hashes(args.data_variant).items():
        relative = ("exist/" if args.data_variant == "exist" else "") + name
        target = output / name
        if not target.exists():
            temporary = target.with_suffix(".download")
            if args.local_upstream:
                shutil.copyfile(args.local_upstream / "data/database" / relative, temporary)
            else:
                url = "https://raw.githubusercontent.com/LchengC/iLIF/{}/data/database/{}".format(COMMIT, relative)
                with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as f:
                    shutil.copyfileobj(response, f)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                temporary.unlink()
                raise ValueError("SHA256 mismatch: " + name)
            temporary.replace(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError("SHA256 mismatch: " + str(target))
        print("Verified " + str(target))


if __name__ == "__main__":
    main()
