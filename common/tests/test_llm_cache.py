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


def test_cache_miss(tmp_path):
    cache = LLMCache(str(tmp_path))
    call_count = [0]

    def fake_api():
        call_count[0] += 1
        return FakeResponse()

    result, hit, metadata = cache.cached_call(
        model="test-model",
        messages=[{"role": "user", "content": "Does X cause Y?"}],
        params={"temperature": 0},
        api_call=fake_api
    )

    assert hit is False
    assert call_count[0] == 1
    assert result["content"] == "Yes, X causes Y."


def test_cache_hit(tmp_path):
    cache = LLMCache(str(tmp_path))
    call_count = [0]

    def fake_api():
        call_count[0] += 1
        return FakeResponse()

    messages = [
        {"role": "user", "content": "Does X cause Y?"}
    ]
    params = {"temperature": 0}

    result1, hit1, _ = cache.cached_call(
        "test-model", messages, params, fake_api
    )

    result2, hit2, _ = cache.cached_call(
        "test-model", messages, params, fake_api
    )

    assert hit1 is False
    assert hit2 is True
    assert call_count[0] == 1
    assert result1 == result2


def test_different_prompt(tmp_path):
    cache = LLMCache(str(tmp_path))
    call_count = [0]

    def fake_api():
        call_count[0] += 1
        return FakeResponse()

    cache.cached_call(
        "test-model",
        [{"role": "user", "content": "Question A"}],
        {"temperature": 0},
        fake_api
    )

    cache.cached_call(
        "test-model",
        [{"role": "user", "content": "Question B"}],
        {"temperature": 0},
        fake_api
    )

    assert call_count[0] == 2


def test_different_parameters(tmp_path):
    cache = LLMCache(str(tmp_path))
    call_count = [0]

    def fake_api():
        call_count[0] += 1
        return FakeResponse()

    messages = [
        {"role": "user", "content": "Does X cause Y?"}
    ]

    cache.cached_call(
        "test-model", messages,
        {"temperature": 0}, fake_api
    )

    cache.cached_call(
        "test-model", messages,
        {"temperature": 1}, fake_api
    )

    assert call_count[0] == 2


def test_cache_persistence(tmp_path):
    cache1 = LLMCache(str(tmp_path))

    def fake_api():
        return FakeResponse()

    messages = [{"role": "user", "content": "Question"}]
    params = {"temperature": 0}

    cache1.cached_call(
        "test-model", messages, params, fake_api
    )

    cache2 = LLMCache(str(tmp_path))
    call_count = [0]

    def should_not_call_api():
        call_count[0] += 1
        return FakeResponse()

    result, hit, _ = cache2.cached_call(
        "test-model", messages, params, should_not_call_api
    )

    assert hit is True
    assert call_count[0] == 0
    assert result["content"] == "Yes, X causes Y."
