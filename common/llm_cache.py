import os
import json
import hashlib
import time
from pathlib import Path

class LLMCache:
    def __init__(self, cache_dir=None):
        if cache_dir is None:
            drive_dir = os.getenv("ECI_DRIVE_DIR")
            if not drive_dir:
                raise ValueError("ECI_DRIVE_DIR environment variable is not set")

            cache_dir = Path(drive_dir) / "api_cache" / "dreci"

        self.cache_dir = Path(cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)


    def make_key(self, model, messages, params):
        data = {"model": model, "messages": messages, "params": params}

        data_normalized = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

        data_hashCode = hashlib.sha256(data_normalized.encode("utf-8")).hexdigest()

        return data_hashCode

    def get(self, key):
        path = os.path.join(self.cache_dir, key + ".json")

        if not os.path.exists(path):
            return None

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data


    def put(self, key, response, input_tokens = 0, output_tokens = 0 ):
        path = os.path.join(self.cache_dir, key + ".json")

        data = {"response": response, "input_tokens": input_tokens, "output_tokens": output_tokens, "timestamp": time.time()}

        temp_path = path + ".tmp"

        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        os.replace(temp_path, path)
    def cached_call(self, model, messages, params, api_call):
        key = self.make_key(model, messages, params)

        cached = self.get(key)

        if cached is not None:
            metadata = {
                "input_tokens": cached.get("input_tokens", 0),
                "output_tokens": cached.get("output_tokens", 0)
            }
            return cached["response"], True, metadata

        response = api_call()


        result = {
            "content": response.choices[0].message.content,
            "model": getattr(response, "model", None)
        }

        usage = getattr(response, "usage", None)

        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0

        self.put(key, result, input_tokens, output_tokens)

        metadata = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        }

        return result, False, metadata