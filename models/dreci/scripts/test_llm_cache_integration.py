import os
from dotenv import load_dotenv
from openai import OpenAI
from common.llm_cache import LLMCache

load_dotenv()

provider = os.getenv("LLM_PROVIDER")
model = os.getenv("LLM_MODEL_NAME")

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL") or None
)

cache = LLMCache("api_cache/test")

messages = [
    {
        "role": "system",
        "content": "You are an NLP research assistant."
    },
    {
        "role": "user",
        "content": "Does a storm cause building damage?"
    }
]

params = {
    "temperature": 0,
    "max_tokens": 100
}


def api_call():
    return client.chat.completions.create(
        model=model,
        messages=messages,
        **params
    )


def test_cache_integration():
    cache_params = {
        "provider": provider,
        **params
    }

    result1, hit1, metadata1 = cache.cached_call(
        model=model,
        messages=messages,
        params=cache_params,
        api_call=api_call
    )

    result2, hit2, metadata2 = cache.cached_call(
        model=model,
        messages=messages,
        params=cache_params,
        api_call=api_call
    )

    print("First call:", "HIT" if hit1 else "MISS")
    print("Second call:", "HIT" if hit2 else "MISS")

    print("\nFirst response:", result1)
    print("Second response:", result2)

    assert hit1 is False
    assert hit2 is True
    assert result1 == result2

    print("\nALL TESTS PASSED")
