"""Anthropic Claude (Messages API)."""
from __future__ import annotations

import json
from collections.abc import Iterator

from app.llm.base import SYSTEM_PROMPT, LLMClient, QAContext, user_prompt
from app.llm.http import post_json, stream_lines

URL = "https://api.anthropic.com/v1/messages"


class ClaudeClient(LLMClient):
    def __init__(self, api_key: str, model: str = "claude-sonnet-5-5"):
        self.name = f"Claude ({model})"
        self.model = model
        self.headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}

    def _body(self, question: str, context: QAContext, stream: bool) -> dict:
        return {"model": self.model, "max_tokens": 800, "system": SYSTEM_PROMPT, "stream": stream,
                "messages": [{"role": "user", "content": user_prompt(question, context)}]}

    def complete(self, system: str, user: str) -> str:
        r = post_json(URL, {"model": self.model, "max_tokens": 800, "system": system,
                            "messages": [{"role": "user", "content": user}]}, self.headers)
        return "".join(b.get("text", "") for b in r.get("content", [])).strip()

    def ask(self, question: str, context: QAContext) -> str:
        r = post_json(URL, self._body(question, context, False), self.headers)
        return "".join(b.get("text", "") for b in r.get("content", [])).strip()

    def stream(self, question: str, context: QAContext) -> Iterator[str]:
        for data in stream_lines(URL, self._body(question, context, True), self.headers):
            ev = json.loads(data)
            if ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                yield ev["delta"]["text"]
            elif ev.get("type") == "message_stop":
                break
