"""Local model through Ollama: works offline, no API key."""
from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterator

from app.llm.base import LLMClient, QAContext, chat_messages
from app.llm.http import post_json, stream_lines


class OllamaClient(LLMClient):
    def __init__(self, model: str = "qwen3:8b", url: str = "http://127.0.0.1:11434"):
        self.name = f"Ollama ({model}, offline)"
        self.model, self.url = model, url.rstrip("/")

    def available(self) -> bool:
        try:
            urllib.request.urlopen(self.url + "/api/tags", timeout=1)
            return True
        except OSError:
            return False

    def _body(self, question: str, context: QAContext, stream: bool) -> dict:
        return {"model": self.model, "messages": chat_messages(question, context), "stream": stream,
                "think": False}

    def complete(self, system: str, user: str) -> str:
        body = {"model": self.model, "stream": False, "think": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        return post_json(self.url + "/api/chat", body, {})["message"]["content"].strip()

    def ask(self, question: str, context: QAContext) -> str:
        return post_json(self.url + "/api/chat", self._body(question, context, False), {})["message"]["content"]

    def stream(self, question: str, context: QAContext) -> Iterator[str]:
        for line in stream_lines(self.url + "/api/chat", self._body(question, context, True), {}):
            msg = json.loads(line)
            if msg.get("message", {}).get("content"):
                yield msg["message"]["content"]
            if msg.get("done"):
                break
