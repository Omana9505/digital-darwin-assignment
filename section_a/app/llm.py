"""OpenAI-compatible chat client (works with OpenAI, Ollama's /v1, vLLM, etc.) with a hard per-case call budget.
Env: LLM_BASE_URL (e.g. https://api.openai.com/v1 or http://localhost:11434/v1), LLM_API_KEY, LLM_MODEL.
If LLM_BASE_URL is empty or starts with 'mock', the offline mock LLM is used (for tests only)."""
import asyncio
import json
import os
import re
import urllib.error
import urllib.request

from app.mockllm import mock_reply


class LLMError(Exception):
    pass


class LLMBudgetExceeded(LLMError):
    pass


def extract_json(text: str):
    """First balanced JSON object in a model reply (handles ```json fences and <think> blocks)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


class LLM:
    def __init__(self, max_calls: int = 10):
        self.base = os.environ.get("LLM_BASE_URL", "").strip().rstrip("/")
        self.key = os.environ.get("LLM_API_KEY", "").strip()
        self.model = os.environ.get("LLM_MODEL", "").strip()
        self.mock = (not self.base) or self.base.lower().startswith("mock")
        self.max_calls = max_calls
        self.calls = 0

    @property
    def name(self) -> str:
        return "mock" if self.mock else self.model

    async def chat(self, system: str, user: str) -> str:
        if self.calls >= self.max_calls:
            raise LLMBudgetExceeded(f"LLM call budget of {self.max_calls} reached")
        self.calls += 1
        if self.mock:
            return mock_reply(system, user)
        return await asyncio.to_thread(self._http, system, user)

    def _http(self, system: str, user: str) -> str:
        body = {"model": self.model, "temperature": 0, "max_tokens": 1500,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            return data["choices"][0]["message"]["content"] or ""
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as e:
            raise LLMError(f"LLM request failed: {e}") from e
