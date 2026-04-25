import os
from dotenv import load_dotenv

from llm_backends import get_anthropic_client

load_dotenv()
client = get_anthropic_client()
model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")

response = client.messages.create(
    model=model,
    max_tokens=50,
    messages=[{"role": "user", "content": "Dis 'Claude fonctionne'"}],
)
print(response.content[0].text)
