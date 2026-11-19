"""Tests for the optional `source` field of pairs.jsonl in common/manifest_io.validate_pairs (docs/contracts.md 2).

    python -m unittest common.tests.test_manifest_io -v
"""
import unittest

from common import manifest_io

DOCS = [{"doc_id": "d1", "events": [{"event_id": "e1", "sent_id": 0}, {"event_id": "e2", "sent_id": 1}]}]


def _pair(label, **extra):
    p = {"doc_id": "d1", "e1": "e1", "e2": "e2", "pair_type": "inter", "sent_dist": 1, "label": label}
    p.update(extra)
    return p


class PairSourceTest(unittest.TestCase):

    def errors(self, pair):
        return manifest_io.validate_pairs([pair], DOCS)

    def test_label1_without_source_is_valid(self):
        self.assertEqual(self.errors(_pair(1)), [])

    def test_label1_with_xml_or_tab_is_valid(self):
        for src in ("xml", "tab"):
            self.assertEqual(self.errors(_pair(1, source=src)), [], src)

    def test_label1_with_other_source_is_invalid(self):
        for src in ("XML", "crowd", None, 1):
            self.assertEqual(len(self.errors(_pair(1, source=src))), 1, src)

    def test_label0_without_source_is_valid(self):
        self.assertEqual(self.errors(_pair(0)), [])

    def test_label0_with_any_source_is_invalid(self):
        for src in ("xml", "tab", None):
            self.assertEqual(len(self.errors(_pair(0, source=src))), 1, src)


if __name__ == "__main__":
    unittest.main()
