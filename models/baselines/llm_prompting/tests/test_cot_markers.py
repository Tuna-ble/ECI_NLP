import unittest

from models.baselines.llm_prompting.cot import mark_event_context


class CoTEventMarkerTests(unittest.TestCase):
    def test_contiguous_spans_are_marked(self):
        words = ["Rain", "caused", "flooding"]
        marked = mark_event_context(words, [[0], [2]])
        self.assertEqual(marked, "<source event> Rain </source event> caused <target event> flooding </target event>")

    def test_discontinuous_span_is_marked_segment_by_segment(self):
        words = ["Pulls", "the", "gun", "on", "officer"]
        marked = mark_event_context(words, [[0, 3], [4]])
        self.assertEqual(marked, "<source event> Pulls </source event> the gun <source event> on </source event> <target event> officer </target event>")

    def test_overlapping_events_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            mark_event_context(["same"], [[0], [0]])

    def test_out_of_range_index_rejected(self):
        with self.assertRaisesRegex(ValueError, "out of range"):
            mark_event_context(["one"], [[0], [1]])

if __name__ == "__main__":
    unittest.main()
