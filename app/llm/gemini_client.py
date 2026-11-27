"""Google Gemini (generateContent REST API)."""
from __future__ import annotations

import json
from collections.abc import Iterator

from app.llm.base import SYSTEM_PROMPT, LLMClient, QAContext, user_prompt
from app.llm.http import post_json, stream_lines

BASE = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiClient(LLMClient):
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        self.name = f"Gemini ({model})"
        self.model = model
        self.headers = {"x-goog-api-key": api_key}

    def _body(self, question: str, context: QAContext) -> dict:
        return {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt(question, context)}]}]}

    @staticmethod
    def _text(r: dict) -> str:
        cands = r.get("candidates") or []
        parts = cands[0].get("content", {}).get("parts", []) if cands else []
        return "".join(p.get("text", "") for p in parts)

    def complete(self, system: str, user: str) -> str:
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}]}
        return self._text(post_json(f"{BASE}/{self.model}:generateContent", body, self.headers)).strip()

    def ask(self, question: str, context: QAContext) -> str:
        return self._text(post_json(f"{BASE}/{self.model}:generateContent", self._body(question, context),
                                    self.headers)).strip()

    def stream(self, question: str, context: QAContext) -> Iterator[str]:
        url = f"{BASE}/{self.model}:streamGenerateContent?alt=sse"
        for data in stream_lines(url, self._body(question, context), self.headers):
            text = self._text(json.loads(data))
            if text:
                yield text
