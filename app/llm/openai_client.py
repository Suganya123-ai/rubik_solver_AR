"""OpenAI and Azure OpenAI (same chat-completions format)."""
from __future__ import annotations

import json
from collections.abc import Iterator

from app.llm.base import LLMClient, QAContext, chat_messages
from app.llm.http import post_json, stream_lines

MAX_TOKENS = 1200  # reasoning models spend part of this on thinking


class OpenAIClient(LLMClient):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", base_url: str = "https://api.openai.com/v1"):
        self.name = f"OpenAI ({model})"
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.model = model

    def _body(self, question: str, context: QAContext, stream: bool) -> dict:
        body = {"messages": chat_messages(question, context), "max_completion_tokens": MAX_TOKENS,
                "stream": stream}
        if self.model:
            body["model"] = self.model
        return body

    def complete(self, system: str, user: str) -> str:
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_completion_tokens": MAX_TOKENS}
        if self.model:
            body["model"] = self.model
        return (post_json(self.url, body, self.headers)["choices"][0]["message"].get("content") or "").strip()

    def ask(self, question: str, context: QAContext) -> str:
        r = post_json(self.url, self._body(question, context, False), self.headers)
        return (r["choices"][0]["message"].get("content") or "").strip()

    def stream(self, question: str, context: QAContext) -> Iterator[str]:
        for data in stream_lines(self.url, self._body(question, context, True), self.headers):
            if data == "[DONE]":
                break
            choices = json.loads(data).get("choices") or []
            delta = choices[0].get("delta", {}).get("content") if choices else None
            if delta:
                yield delta


class AzureOpenAIClient(OpenAIClient):
    def __init__(self, api_key: str, endpoint: str, deployment: str, api_version: str = "2024-12-01-preview"):
        self.name = f"Azure OpenAI ({deployment})"
        self.url = (f"{endpoint.rstrip('/')}/openai/deployments/{deployment}/chat/completions"
                    f"?api-version={api_version}")
        self.headers = {"api-key": api_key}
        self.model = ""  # the deployment picks the model
