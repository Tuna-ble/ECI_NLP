"""Exercise the subset CLI on five test documents with distinct pair counts."""
import contextlib
import hashlib
import io
from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from common import manifest_io
from data.scripts import select_llm_subset as selector


class SubsetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        docs, pairs = [], []
        for i, name in enumerate("abcde"):
            events = [{"event_id": "e%d" % (k + 1), "sent_id": k // 2,
                       "token_start": k % 2, "token_end": k % 2, "trigger": "x"}
                      for k in range(i + 2)]
            docs.append({"doc_id": name, "topic": "1", "events": events,
                         "sentences": [["x", "x"]] * 3})
            for a, b in combinations(events, 2):
                dist = b["sent_id"] - a["sent_id"]
                pairs.append({"doc_id": name, "e1": a["event_id"], "e2": b["event_id"],
                              "pair_type": "inter" if dist else "intra",
                              "sent_dist": dist, "label": int(a["event_id"] == "e1")})
        ids = list("edcba")
        folds = [{"fold": k, "train_docs": [] if k == 1 else ids,
                  "test_docs": ids if k == 1 else []} for k in range(1, 6)]
        self.splits = {"version": "0.2", "dataset": "ESC v1.5", "dev_topics": [],
                       "folds": folds, "llm_subset": {"fold": 1, "docs": []}}
        manifest_io.write_jsonl(self.root / "documents.jsonl", docs)
        manifest_io.write_jsonl(self.root / "pairs.jsonl", pairs)
        manifest_io.write_json(self.root / "splits.json", self.splits)
        self.sums = self.root / "SHA256SUMS"
        self.sums.write_bytes(self.expected_sums())

    def expected_sums(self):
        return "".join("%s  %s\n" % (hashlib.sha256((self.root / n).read_bytes()).hexdigest(), n)
                       for n in ("documents.jsonl", "pairs.jsonl", "splits.json")).encode("ascii")

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.root.iterdir()}

    def cli(self, *args, price="0.10"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = selector.main(["--manifest", str(self.root), "--cost-per-pair-usd", price] + list(args))
        return status, out.getvalue()

    def test_exact_cap_and_first_overflow(self):
        # Seed 42 gives d,b,c,e,a with 10,3,6,15,1 pairs. At 1.40 the
        # last document would fit, but the first unaffordable one ends selection.
        for cap in ("1.30", "1.40"):
            status, table = self.cli("--cap-usd", cap, "--write")
            self.assertEqual(status, 0)
            self.assertEqual(manifest_io.load_splits(self.root)["llm_subset"]["docs"], ["d", "b"])
            self.assertEqual(table.splitlines()[1].split("\t")[1:8],
                             ["2", "13", "3", "10", "2", "4", "1.30"])

    def test_repeat_write_and_checksums(self):
        cmd = ("--cap-usd", "1.30", "--write")
        first = self.cli(*cmd)
        self.assertEqual(first[0], 0)
        saved = self.snapshot()
        self.assertEqual(self.cli(*cmd), first)
        self.assertEqual(saved, self.snapshot())
        expected = dict(self.splits, llm_subset={"fold": 1, "docs": ["d", "b"], "selection_seed": 42})
        self.assertEqual(manifest_io.load_splits(self.root), expected)
        self.assertEqual(self.sums.read_bytes(), self.expected_sums())

    def test_preview_only(self):
        before = self.snapshot()
        status, table = self.cli("--dry-run-caps", "0.50,1.30")
        self.assertEqual(status, 0)
        self.assertEqual([r.split("\t")[1] for r in table.splitlines()[1:]], ["0", "2", "5"])
        self.assertEqual(self.cli("--cap-usd", "1.30")[0], 0)
        self.assertEqual(self.snapshot(), before)

    def test_unaffordable_and_invalid_amounts(self):
        before = self.snapshot()
        for cap, price in [("0.9", "0.1"), ("0", "1"), ("1", "-1"), ("NaN", "1"), ("1", "Infinity")]:
            with self.subTest(cap=cap, price=price), self.assertLogs(level="ERROR"):
                self.assertEqual(self.cli("--cap-usd", cap, "--write", price=price)[0], 1)
        self.assertEqual(self.snapshot(), before)

    def test_restore_on_failed_post_write_validation(self):
        before = self.snapshot()
        with mock.patch.object(manifest_io, "validate_manifest", side_effect=[[], ["invalid subset"]]):
            with self.assertLogs(level="ERROR"):
                self.assertEqual(self.cli("--cap-usd", "2", "--write")[0], 1)
        self.assertEqual(self.snapshot(), before)

    def test_free_tier_uses_request_units(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = selector.main(["--manifest", str(self.root), "--max-requests", "85",
                                    "--requests-per-pair", "6.495", "--write"])
        self.assertEqual(status, 0)
        self.assertIn("estimated_requests", out.getvalue().splitlines()[0])
        self.assertEqual(out.getvalue().splitlines()[1].split("\t")[7], "84.435")
        self.assertEqual(manifest_io.load_splits(self.root)["llm_subset"]["docs"], ["d", "b"])
        self.assertEqual(self.sums.read_bytes(), self.expected_sums())
