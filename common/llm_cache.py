import os
import json
import hashlib
import time

class LLMCache:
    def __init__(self, cache_dir = "api_cache"):
        self.cache_dir = cache_dir

        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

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


    def put(self, key, response, input_token = 0, output_token = 0 ):
        path = os.path.join(self.cache_dir, key + ".json")

        data = {"response": response, "input_token": input_token, "output_token": output_token, "timestamp": time.time()}

        temp_path = path + ".tmp"

        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        os.replace(temp_path, path)
    def cached_call(self, model, messages, params, api_call):
        key = self.make_key(model, messages, params)

        cached = self.get(key)

        if cached is not None:
            return cached["response"], True, cached

        response = api_call()

        result = {"content": response.choices[0].message.content}

        usage = getattr(response, "usage", None)

        input_token = getattr(usage, "prompt_tokens", 0) or 0

        output_token = getattr(usage, "completion_tokens", 0) or 0

        self.put(key, result, input_token, output_token)

        return result, False, {"input_tokens": input_token, "output_tokens": output_token}