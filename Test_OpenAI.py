import os
from dotenv import load_dotenv

from llm_backends import get_openai_client

load_dotenv()
client = get_openai_client()
model = os.getenv("OPENAI_MODEL", "gpt-5.4")
kwargs = {
    "model": model,
    "messages": [{"role": "user", "content": "Dis 'OpenAI fonctionne'"}],
    "max_completion_tokens": 50,
}
if model.startswith("gpt-5") and os.getenv("OPENAI_REASONING_EFFORT"):
    kwargs["reasoning_effort"] = os.getenv("OPENAI_REASONING_EFFORT")

response = client.chat.completions.create(**kwargs)
print(response.choices[0].message.content)
