import tempfile
import unittest

from common.llm_cache import LLMCache


class FakeResponse:
    class Choice:
        class Message:
            content = "Yes, X causes Y."

        message = Message()

    choices = [Choice()]

    class Usage:
        prompt_tokens = 20
        completion_tokens = 10

    usage = Usage()


class TestLLMCache(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache = LLMCache(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_cache_miss(self):
        call_count = [0]

        def fake_api():
            call_count[0] += 1
            return FakeResponse()

        result, hit, metadata = self.cache.cached_call(
            model="test-model",
            messages=[{"role": "user", "content": "Does X cause Y?"}],
            params={"temperature": 0},
            api_call=fake_api
        )

        self.assertFalse(hit)
        self.assertEqual(call_count[0], 1)
        self.assertEqual(result["content"], "Yes, X causes Y.")

    def test_cache_hit(self):
        call_count = [0]

        def fake_api():
            call_count[0] += 1
            return FakeResponse()

        messages = [
            {"role": "user", "content": "Does X cause Y?"}
        ]
        params = {"temperature": 0}

        result1, hit1, _ = self.cache.cached_call(
            "test-model", messages, params, fake_api
        )

        result2, hit2, _ = self.cache.cached_call(
            "test-model", messages, params, fake_api
        )

        self.assertFalse(hit1)
        self.assertTrue(hit2)
        self.assertEqual(call_count[0], 1)
        self.assertEqual(result1, result2)

    def test_different_prompt(self):
        call_count = [0]

        def fake_api():
            call_count[0] += 1
            return FakeResponse()

        self.cache.cached_call(
            "test-model",
            [{"role": "user", "content": "Question A"}],
            {"temperature": 0},
            fake_api
        )

        self.cache.cached_call(
            "test-model",
            [{"role": "user", "content": "Question B"}],
            {"temperature": 0},
            fake_api
        )

        self.assertEqual(call_count[0], 2)

    def test_different_parameters(self):
        call_count = [0]

        def fake_api():
            call_count[0] += 1
            return FakeResponse()

        messages = [
            {"role": "user", "content": "Does X cause Y?"}
        ]

        self.cache.cached_call(
            "test-model", messages,
            {"temperature": 0}, fake_api
        )

        self.cache.cached_call(
            "test-model", messages,
            {"temperature": 1}, fake_api
        )

        self.assertEqual(call_count[0], 2)

    def test_cache_persistence(self):
        def fake_api():
            return FakeResponse()

        messages = [{"role": "user", "content": "Question"}]
        params = {"temperature": 0}

        self.cache.cached_call(
            "test-model", messages, params, fake_api
        )

        # Create a new cache instance using the same temporary directory.
        cache2 = LLMCache(self.temp_dir.name)
        call_count = [0]

        def should_not_call_api():
            call_count[0] += 1
            return FakeResponse()

        result, hit, _ = cache2.cached_call(
            "test-model", messages, params, should_not_call_api
        )

        self.assertTrue(hit)
        self.assertEqual(call_count[0], 0)
        self.assertEqual(result["content"], "Yes, X causes Y.")


if __name__ == "__main__":
    unittest.main()
