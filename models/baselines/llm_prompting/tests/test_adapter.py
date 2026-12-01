import unittest
from pathlib import Path
from models.baselines.llm_prompting.adapter import build_prompt_records, load_templates
from models.baselines.llm_prompting import vanilla, cot

class BaselineAdapterTests(unittest.TestCase):
    def test_shared_pair_records_produce_vanilla_and_cot(self):
        templates = {"vanilla": "Question: {source} causes {target}?", "cot": "Think: {source} -> {target}"}
        pair = {"pair_id": "doc::e1::e2", "doc_id": "doc", "events_id": ["e1", "e2"],
                "words": ["A", "caused", "B"], "events": [[0], [2]], "bi_causal_label": 1,
                "pair_type": "intra"}
        out = build_prompt_records([pair], templates)
        expected_vanilla_ctx = vanilla.mark_event_context(pair["words"], pair["events"])
        expected_cot_ctx = cot.mark_event_context(pair["words"], pair["events"])
        self.assertEqual(out["vanilla"][0]["source"], "A")
        self.assertEqual(out["cot"][0]["target"], "B")
        self.assertEqual(out["vanilla"][0]["prompt"], vanilla.build_prompt(expected_vanilla_ctx, "A", "B"))
        self.assertEqual(out["cot"][0]["prompt"], cot.build_reasoning_prompt(expected_cot_ctx, "A", "B"))
        self.assertEqual(out["vanilla"][0]["pair_id"], out["cot"][0]["pair_id"])

    def test_missing_event_span_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid event spans"):
            build_prompt_records([{"pair_id": "broken", "words": [], "events": [[], []]}],
                               {"vanilla": "{source} {target}", "cot": "{source} {target}"})



    def test_real_templates_build_prompts_matching_runners(self):
        pair = {
            "pair_id": "doc::e1::e2",
            "doc_id": "doc",
            "events_id": ["e1", "e2"],
            "words": ["Rain", "caused", "flooding"],
            "events": [[0], [2]],
            "bi_causal_label": 1,
            "pair_type": "intra",
        }

        out = build_prompt_records([pair], load_templates())
        marked_context = vanilla.mark_event_context(pair["words"], pair["events"])

        self.assertEqual(
            out["vanilla"][0]["prompt"],
            vanilla.build_prompt(marked_context, "Rain", "flooding"),
        )
        self.assertEqual(
            out["cot"][0]["prompt"],
            cot.build_reasoning_prompt(marked_context, "Rain", "flooding"),
        )

if __name__ == "__main__":
    unittest.main()
