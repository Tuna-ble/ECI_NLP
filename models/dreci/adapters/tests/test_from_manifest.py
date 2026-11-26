"""Tests for the Manifest -> Shared Adapter Schema v1 conversion."""
import copy
import unittest
from pathlib import Path

from common import manifest_io
from models.dreci.adapters.from_manifest import (
    ManifestAdapterError,
    convert_manifest,
    from_manifest,
)

DOCS = [
    {
        "doc_id": "doc-a",
        "topic": "1",
        "sentences": [["Alpha", "same", "."], ["Beta", "same", "Gamma"]],
        "events": [
            {"event_id": "e1", "sent_id": 0, "token_start": 1, "token_end": 1, "trigger": "same"},
            {"event_id": "e2", "sent_id": 1, "token_start": 1, "token_end": 2, "trigger": "same Gamma"},
        ],
    },
    {
        "doc_id": "doc-b",
        "topic": "2",
        "sentences": [["Only", "sentence"]],
        "events": [],
    },
]
PAIRS = [
    {"doc_id": "doc-a", "e1": "e1", "e2": "e2", "pair_type": "inter", "sent_dist": 1, "label": 1, "source": "tab"},
]

class FromManifestTest(unittest.TestCase):
    def test_flatten_tokens_and_preserve_sentences(self):
        original = copy.deepcopy(DOCS)
        out = convert_manifest(DOCS, PAIRS)[0]
        self.assertEqual(out["words"], ["Alpha", "same", ".", "Beta", "same", "Gamma"])
        self.assertEqual(out["sentences"], DOCS[0]["sentences"])
        self.assertEqual(DOCS, original)  # adapter must not mutate inputs

    def test_sentence_offsets_and_inclusive_flat_spans(self):
        events = convert_manifest(DOCS, PAIRS)[0]["events"]
        self.assertEqual(events["e1"]["flat_start"], 1)
        self.assertEqual(events["e1"]["flat_end"], 1)
        self.assertEqual(events["e2"]["flat_start"], 4)
        self.assertEqual(events["e2"]["flat_end"], 5)
        self.assertEqual(events["e2"]["token_end"], 2)  # inclusive
        self.assertEqual(events["e2"]["trigger"], "same Gamma")

    def test_same_trigger_text_maps_by_manifest_span_not_search(self):
        # Repeated trigger text is represented at distinct positions; both spans
        # are retained from the manifest rather than rediscovered by string search.
        doc = copy.deepcopy(DOCS[0])
        doc["events"][0]["token_start"] = 1
        doc["events"][0]["token_end"] = 1
        doc["events"][1]["token_start"] = 1
        doc["events"][1]["token_end"] = 1
        doc["events"][1]["sent_id"] = 1
        doc["events"][1]["trigger"] = "same"
        pair = dict(PAIRS[0])
        result = convert_manifest([doc], [pair])[0]
        self.assertEqual(result["events"]["e1"]["flat_start"], 1)
        self.assertEqual(result["events"]["e2"]["flat_start"], 4)

    def test_trigger_text_mismatch_fails_alignment(self):
        doc = copy.deepcopy(DOCS[0])
        doc["events"][0]["trigger"] = "A phrase not present in token span"
        with self.assertRaisesRegex(ManifestAdapterError, "trigger endpoints mismatch"):
            convert_manifest([doc], [PAIRS[0]])

    def test_discontinuous_trigger_selects_only_trigger_tokens(self):
        doc = copy.deepcopy(DOCS[0])
        doc["sentences"][1] = ["Beta", "a", "Gamma"]
        doc["events"][1].update(token_start=0, token_end=2, trigger="Beta Gamma")
        converted = convert_manifest([doc], [PAIRS[0]])[0]
        event = converted["events"]["e2"]
        self.assertEqual(event["flat_span"], [3, 4, 5])
        self.assertEqual(event["trigger_token_indices"], [0, 2])
        self.assertEqual(event["flat_trigger_indices"], [3, 5])
        self.assertEqual(event["trigger_from_indices"], "Beta Gamma")
        self.assertEqual(event["trigger_from_span"], "Beta a Gamma")
        self.assertEqual(converted["pairs"][0]["events"][1], [3, 5])

    def test_ambiguous_trigger_alignment_fails_instead_of_guessing(self):
        doc = copy.deepcopy(DOCS[0])
        doc["sentences"][1] = ["Alpha", "Beta", "Beta", "Gamma"]
        doc["events"][1].update(token_start=0, token_end=3, trigger="Alpha Beta Gamma")
        # Both interior Beta tokens can match; bounding endpoints alone do not
        # disambiguate which source token was annotated.
        with self.assertRaisesRegex(ManifestAdapterError, "trigger alignment ambiguous"):
            convert_manifest([doc], [PAIRS[0]])


    def test_pair_order_fields_and_tri_label_default(self):
        doc = copy.deepcopy(DOCS[0])
        doc["events"].append({"event_id": "e3", "sent_id": 1, "token_start": 2, "token_end": 2, "trigger": "Gamma"})
        pairs = [dict(PAIRS[0]), dict(PAIRS[0], e1="e1", e2="e3", label=0)]
        pairs[1].pop("source")
        out = convert_manifest([doc], pairs)[0]["pairs"]
        self.assertEqual([(p["e1"], p["e2"]) for p in out], [("e1", "e2"), ("e1", "e3")])
        self.assertEqual(out[0]["label"], 1)
        self.assertEqual(out[0]["source"], "tab")
        self.assertIsNone(out[0]["tri_causal_label"])
        self.assertIsNone(out[1]["tri_causal_label"])

    def test_tri_causal_label_preserved_when_present(self):
        pair = dict(PAIRS[0], tri_causal_label=2)
        out = convert_manifest(DOCS, [pair])[0]["pairs"][0]
        self.assertEqual(out["tri_causal_label"], 2)

    def test_pair_order_preserved_with_multiple_documents_and_selection(self):
        doc = copy.deepcopy(DOCS[0])
        doc["events"].append({"event_id": "e3", "sent_id": 1, "token_start": 2, "token_end": 2, "trigger": "Gamma"})
        pairs = [
            dict(PAIRS[0], e1="e1", e2="e2"),
            dict(PAIRS[0], e1="e1", e2="e3", label=0),
        ]
        pairs[1].pop("source")
        out = convert_manifest([doc, DOCS[1]], pairs, doc_ids=["doc-b", "doc-a"], fold=1)
        self.assertEqual([d["doc_id"] for d in out], ["doc-b", "doc-a"])
        self.assertEqual(out[0]["pairs"], [])
        self.assertEqual(len(out[1]["pairs"]), 2)
        self.assertEqual(out[1]["metadata"], {"fold": 1})

    def test_invalid_pair_event_reference_fails(self):
        pair = dict(PAIRS[0], e2="e99")
        with self.assertRaisesRegex(ManifestAdapterError, "unknown event"):
            convert_manifest(DOCS, [pair])

    def test_invalid_sentence_and_token_spans_fail(self):
        for bad_event in (
            dict(DOCS[0]["events"][0], sent_id=8),
            dict(DOCS[0]["events"][0], token_start=-1),
            dict(DOCS[0]["events"][0], token_end=3),
            dict(DOCS[0]["events"][0], token_start=2, token_end=1),
        ):
            doc = copy.deepcopy(DOCS[0])
            doc["events"][0] = bad_event
            with self.subTest(bad_event=bad_event), self.assertRaises(ManifestAdapterError):
                convert_manifest([doc], [PAIRS[0]])

    def test_empty_document_without_events_or_pairs_is_valid(self):
        out = convert_manifest([DOCS[1]], [])[0]
        self.assertEqual(out["words"], ["Only", "sentence"])
        self.assertEqual(out["events"], {})
        self.assertEqual(out["pairs"], [])
        self.assertEqual(out["metadata"], {})

    def test_empty_sentence_list_is_accepted_consistently_with_manifest_validator(self):
        doc = copy.deepcopy(DOCS[1])
        doc["sentences"] = []
        out = convert_manifest([doc], [])[0]
        self.assertEqual(out["sentences"], [])
        self.assertEqual(out["words"], [])
        self.assertEqual(out["events"], {})

    def test_invalid_doc_selection_and_fold(self):
        with self.assertRaisesRegex(ManifestAdapterError, "unknown doc_ids"):
            convert_manifest(DOCS, PAIRS, doc_ids=["unknown"])
        with self.assertRaisesRegex(ManifestAdapterError, "duplicates"):
            convert_manifest(DOCS, PAIRS, doc_ids=["doc-a", "doc-a"])
        with self.assertRaisesRegex(ManifestAdapterError, "fold"):
            convert_manifest(DOCS, PAIRS, fold=6)


    def test_explorer_pairs_follow_explicit_document_order(self):
        from models.dreci.adapters.from_manifest import convert_manifest_to_explorer_pairs
        doc_a = copy.deepcopy(DOCS[0])
        doc_b = copy.deepcopy(DOCS[0])
        doc_b["doc_id"] = "doc-b"
        pair_a = dict(PAIRS[0], doc_id="doc-a")
        pair_b = dict(PAIRS[0], doc_id="doc-b")
        rows = convert_manifest_to_explorer_pairs([doc_a, doc_b], [pair_a, pair_b], doc_ids=["doc-b", "doc-a"])
        self.assertEqual([row["doc_id"] for row in rows], ["doc-b", "doc-a"])
        self.assertEqual([row["pair_id"] for row in rows], ["doc-b::e1::e2", "doc-a::e1::e2"])
        self.assertIn("words", rows[0])
        self.assertIn("events", rows[0])
        self.assertNotIn("sentences", rows[0])
        self.assertNotIn("document_events", rows[0])

    def test_explorer_pairs_reject_invalid_document_selection(self):
        from models.dreci.adapters.from_manifest import convert_manifest_to_explorer_pairs
        with self.assertRaisesRegex(ManifestAdapterError, "unknown doc_ids"):
            convert_manifest_to_explorer_pairs(DOCS, PAIRS, doc_ids=["missing-doc"])
        with self.assertRaisesRegex(ManifestAdapterError, "duplicates"):
            convert_manifest_to_explorer_pairs(DOCS, PAIRS, doc_ids=["doc-a", "doc-a"])

    def test_load_from_manifest_real_data_for_one_document(self):
        repo_root = Path(__file__).resolve().parents[4]
        manifest_dir = repo_root / "data" / "manifest"
        first_doc_id = manifest_io.load_documents(str(manifest_dir))[0]["doc_id"]
        converted = from_manifest(str(manifest_dir), doc_ids=[first_doc_id], fold=1)
        self.assertEqual(len(converted), 1)
        self.assertEqual(converted[0]["doc_id"], first_doc_id)
        self.assertEqual(converted[0]["metadata"], {"fold": 1})
        self.assertEqual(len(converted[0]["pairs"]), sum(1 for p in manifest_io.load_pairs(str(manifest_dir)) if p["doc_id"] == first_doc_id))

    def test_all_manifest_events_align_to_selected_trigger_tokens(self):
        repo_root = Path(__file__).resolve().parents[4]
        docs = manifest_io.load_documents(str(repo_root / "data" / "manifest"))
        from models.dreci.adapters.from_manifest import _flatten_document
        event_count = 0
        discontinuous_count = 0
        for doc in docs:
            _sentences, words, events = _flatten_document(doc)
            for event in events.values():
                self.assertEqual(
                    " ".join(words[i] for i in event["flat_trigger_indices"]),
                    event["trigger"],
                    msg=f"{doc['doc_id']}::{event['event_id']} trigger alignment",
                )
                event_count += 1
                if len(event["flat_trigger_indices"]) < len(event["flat_span"]):
                    discontinuous_count += 1
        self.assertEqual(event_count, 5188)
        self.assertEqual(discontinuous_count, 30)



if __name__ == "__main__":
    unittest.main()
