import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model_name = os.getenv("LLM_MODEL_NAME")

if not api_key or not model_name:
    raise ValueError("Missing API key or model name")

client = OpenAI(
    api_key=api_key,
    base_url=base_url or None
)

response = client.chat.completions.create(
    model=model_name,
    messages=[
        {
            "role": "system",
            "content": "You are an NLP research assistant."
        },
        {
            "role": "user",
            "content": "Explain causal relation in one sentence."
        }
    ],
    temperature=0,
    max_tokens=100
)

print("Model:", response.model)
print("Response:", response.choices[0].message.content)
print("Usage:", response.usage)
