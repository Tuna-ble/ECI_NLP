"""CPU regression test of scripts/score_repro.py on the committed reproduce files (PR #16 review, TV2).

1. Full files: test with --expect dev_topics, dev with --expect dev_md5:0373a1c920 -> exit 0, F1 all 40.41 / 63.16.
2. A whole document removed from the file -> refused in both modes (the gold set must not shrink with the file).
3. Only one document kept -> refused.
4. A document outside the expected set added (dev_topics) -> refused.

Usage (repo root, standard library only):
  python models/diffusECI/scripts/test_score_repro.py
"""
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)

from score_repro import score  # noqa: E402

EVID = os.path.join(REPO, 'runs', 'evidence', 'diffusECI_repro_fold1')
MANIFEST = os.path.join(REPO, 'data', 'checks', 'manifest_v0.9')
CASES = [('test', 'dev_topics', 40.41), ('dev', 'dev_md5:0373a1c920', 63.16)]


def read(path):
    with io.open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write(rows, tmp, name):
    path = os.path.join(tmp, name)
    with io.open(path, 'w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    return path


def refused(path, expect):
    try:
        rc = score(path, MANIFEST, expect)
    except SystemExit:
        return True
    return rc != 0


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for split, expect, f1 in CASES:
            src = os.path.join(EVID, 'diffusECI_repro_%s.jsonl' % split)
            out = os.path.join(tmp, '%s.eval.json' % split)
            assert score(src, MANIFEST, expect, out) == 0, split
            with io.open(out, encoding='utf-8') as f:
                assert json.load(f)['micro']['all']['f1'] == f1, split
            print('[1] %s full file OK (F1 all %.2f)' % (split, f1))

            rows = read(src)
            docs = sorted({r['doc_id'] for r in rows})
            minus_one = write([r for r in rows if r['doc_id'] != docs[0]], tmp, '%s_minus_doc.jsonl' % split)
            assert refused(minus_one, expect), '%s: file without %s accepted' % (split, docs[0])
            print('[2] %s without document %s refused' % (split, docs[0]))

            only_one = write([r for r in rows if r['doc_id'] == docs[0]], tmp, '%s_one_doc.jsonl' % split)
            assert refused(only_one, expect), '%s: one-document file accepted' % split
            print('[3] %s with one document refused' % split)

        # 4. test file + rows of a document outside topics 37/41 (taken from the dev file)
        test_rows = read(os.path.join(EVID, 'diffusECI_repro_test.jsonl'))
        dev_rows = read(os.path.join(EVID, 'diffusECI_repro_dev.jsonl'))
        other = dev_rows[0]['doc_id']
        extra = write(test_rows + [r for r in dev_rows if r['doc_id'] == other], tmp, 'test_plus_doc.jsonl')
        assert refused(extra, 'dev_topics'), 'document outside dev_topics accepted'
        print('[4] test file with extra document %s refused' % other)
    print('OK')


if __name__ == '__main__':
    main()
