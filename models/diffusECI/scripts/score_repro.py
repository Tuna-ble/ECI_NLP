"""W3-TV1-01: validate and score a reproduce prediction file (setting original) with the shared eval/ tools.

The reproduce files (runs/evidence/diffusECI_repro_fold1/diffusECI_repro_{test,dev}.jsonl, written by
adapters/to_predictions.py --gold input) follow the contract row format of docs/contracts.md section 4, but they
cover the upstream split, not a manifest fold: test = topics 37/41 (the manifest's dev_topics), dev = the KFold dev
docs of upstream fold 0. eval/validate_predictions.py and eval/eval.py only accept the test_docs of a manifest fold,
so this script runs them unchanged on a temporary copy of the manifest whose fold <k> test_docs are the expected
documents (k = the file's `fold` field). Nothing in eval/ or in the manifest is modified.

The expected documents never come from the prediction file itself (a file missing whole documents would otherwise
shrink the gold set and still validate). --expect is required:
  dev_topics        documents of splits.dev_topics in --manifest (topics 37/41 = the reproduce test set);
                    test_docs = that list, so a missing document shows up as missing pairs (validation error)
  dev_md5:<hash>    the upstream KFold dev docs, known from the training log line "[ESL split] fold 0: ...
                    dev_md5 <hash>" (patch P3, data_preparer.py: md5 of the sorted "<topic>/<doc_id>" list, first
                    10 hex digits); the documents of the file must give exactly that hash

The copy keeps documents.jsonl and pairs.jsonl as they are, so validate_predictions still checks every row against
the manifest (pair exists, pair_type, sent_dist, gold = manifest label, one row per pair, every pair of the covered
documents present).

Usage (repo root, any Python 3.7+, standard library only):
  python models/diffusECI/scripts/score_repro.py runs/evidence/diffusECI_repro_fold1/diffusECI_repro_test.jsonl \
      --manifest data/checks/manifest_v0.9 --expect dev_topics [--out report.json]
  python models/diffusECI/scripts/score_repro.py runs/evidence/diffusECI_repro_fold1/diffusECI_repro_dev.jsonl \
      --manifest data/checks/manifest_v0.9 --expect dev_md5:0373a1c920
Exit code 1 if validation fails or the documents are not the expected ones.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, REPO)

from eval import eval as ev  # noqa: E402
from eval import validate_predictions as vp  # noqa: E402


def read_rows(path):
    with io.open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def dev_md5(doc_ids, topic):
    """Fingerprint of a document list as upstream prints it (data_preparer.py, patch P3)."""
    ids = ','.join(sorted('%s/%s' % (topic[d], d) for d in doc_ids))
    return hashlib.md5(ids.encode()).hexdigest()[:10]


def expected_docs(expect, file_docs, splits, topic, path):
    """Documents the file must cover, from a source independent of the predictions."""
    if expect == 'dev_topics':
        want = sorted(d for d, t in topic.items() if str(t) in {str(x) for x in splits['dev_topics']})
        extra = sorted(set(file_docs) - set(want))
        if extra:
            raise SystemExit('%s: %d documents outside dev_topics, e.g. %s' % (path, len(extra), extra[:3]))
        return want
    if expect.startswith('dev_md5:'):
        want_md5 = expect.split(':', 1)[1]
        got = dev_md5(file_docs, topic)
        if got != want_md5:
            raise SystemExit('%s: documents of the file (%d) give dev_md5 %s, expected %s (missing or extra documents)'
                             % (path, len(file_docs), got, want_md5))
        return sorted(file_docs)
    raise SystemExit('--expect must be dev_topics or dev_md5:<hash>, got %r' % expect)


def score(path, manifest_dir, expect, out=None):
    rows = read_rows(path)
    models = sorted({r['model'] for r in rows})
    folds = sorted({r['fold'] for r in rows})
    if len(models) != 1 or len(folds) != 1:
        raise SystemExit('%s: expected one model and one fold, got %s / %s' % (path, models, folds))
    model, fold = models[0], int(folds[0])
    file_docs = sorted({r['doc_id'] for r in rows})

    tmp = tempfile.mkdtemp(prefix='score_repro_')
    try:
        man = os.path.join(tmp, 'manifest')
        shutil.copytree(manifest_dir, man)
        splits_path = os.path.join(man, 'splits.json')
        with io.open(splits_path, encoding='utf-8') as f:
            splits = json.load(f)
        topic = {}
        with io.open(os.path.join(man, 'documents.jsonl'), encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    topic[d['doc_id']] = d['topic']
        unknown = [d for d in file_docs if d not in topic]
        if unknown:
            raise SystemExit('%s: %d documents not in %s, e.g. %s' % (path, len(unknown), manifest_dir, unknown[:3]))
        docs = expected_docs(expect, file_docs, splits, topic, path)
        target = [f for f in splits['folds'] if f['fold'] == fold]
        if len(target) != 1:
            raise SystemExit('%s: fold %d not found in %s/splits.json' % (path, fold, manifest_dir))
        target[0]['test_docs'] = docs
        with io.open(splits_path, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(splits, f, ensure_ascii=False)

        pred_dir = os.path.join(tmp, 'predictions', model)
        os.makedirs(pred_dir)
        shutil.copyfile(path, os.path.join(pred_dir, 'fold%d.jsonl' % fold))

        rep = vp.validate_file(os.path.join(pred_dir, 'fold%d.jsonl' % fold), vp.Manifest(man))
        print('%s: %d rows, %d docs, model %s, fold %d -> %d errors, %d warnings'
              % (path, len(rows), len(docs), model, fold, rep.n_errors, rep.n_warnings))
        if rep.n_errors or rep.n_warnings:
            return 1
        report = ev.evaluate(pred_dir, man, [fold])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    report['file'] = path.replace(os.sep, '/')
    report['manifest_dir'] = manifest_dir.replace(os.sep, '/')
    report['covered_docs'] = len(docs)
    report['expect'] = expect
    report['note'] = 'scored by eval/eval.py on a copy of the manifest whose fold %d test_docs = the expected docs' % fold
    print(ev.format_table(report))
    if out:
        with io.open(out, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write('\n')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('file', help='reproduce prediction file (contract rows)')
    ap.add_argument('--manifest', default=os.path.join('data', 'checks', 'manifest_v0.9'))
    ap.add_argument('--expect', required=True,
                    help='dev_topics | dev_md5:<hash> (documents the file must cover; see the module docstring)')
    ap.add_argument('--out', default=None, help='write the eval.py report (JSON) here')
    args = ap.parse_args()
    return score(args.file, args.manifest, args.expect, args.out)


if __name__ == '__main__':
    sys.exit(main())
