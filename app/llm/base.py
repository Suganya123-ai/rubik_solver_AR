"""LLM interface + grounded context. Providers plug in behind LLMClient."""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import InstrumentDef
from app.state import TrayState

SYSTEM_PROMPT = (
    "You are an assistant for a sterile processing (SPD) technician assembling a surgical instrument tray. "
    "Answer using the provided TOOL_KNOWLEDGE, TRAY_STATE and DOCUMENTS. When you use a document, cite it "
    "in square brackets, e.g. [POL-SPD-014 §3]. If they don't cover the question and GENERAL_ALLOWED is "
    "true, you may answer briefly from general knowledge, but then you MUST start the answer with "
    "'General knowledge (not from your documents):' and keep it cautious; never present general knowledge "
    "as hospital policy or as the instrument's IFU. If GENERAL_ALLOWED is false, say the information isn't "
    "in your documents. "
    "If the user says 'this tool', it means FOCUS_TOOL (the tool they clicked, or the one closest to the "
    "frame centre). If the answer is not in the provided data, or you are unsure, say so plainly. "
    "Answer in 1-3 short sentences, plain text, no markdown: the answer is read on AR glasses and may be "
    "spoken aloud. Slots and zones come from TRAY_STATE; instrument facts come from TOOL_KNOWLEDGE. "
    "This is a research prototype, not a clinical device."
)

# Where API keys may live besides the environment / project .env. The first file is shared with the
# user's other projects (Azure OpenAI); it is never copied into this repo.
KEY_FILES = [Path.home() / ".cube_tutor_llm.env"]


@dataclass
class QAContext:
    tray_state: dict[str, Any]
    tool_knowledge: dict[str, Any]
    focus_tool: dict[str, Any] | None
    documents: list[dict[str, str]] | None = None  # [{"cite": "POL-SPD-014 §3", "title":..., "text":...}]
    allow_general: bool = False

    def as_prompt(self) -> str:
        dump = lambda o: json.dumps(o, separators=(",", ":"), default=str)  # noqa: E731
        return (f"FOCUS_TOOL: {dump(self.focus_tool)}\n\nTRAY_STATE: {dump(self.tray_state)}\n\n"
                f"TOOL_KNOWLEDGE: {dump(self.tool_knowledge)}\n\nDOCUMENTS: {dump(self.documents or [])}\n\n"
                f"GENERAL_ALLOWED: {str(self.allow_general).lower()}")


def user_prompt(question: str, context: QAContext) -> str:
    return f"{context.as_prompt()}\n\nQUESTION: {question}"


def chat_messages(question: str, context: QAContext) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(question, context)}]


def build_context(state: TrayState, instruments: dict[str, InstrumentDef],
                  focus_tool_id: int | None, documents: list[dict[str, str]] | None = None,
                  allow_general: bool = False) -> QAContext:
    names = {t.name for t in state.tools} | {s.instrument for s in state.slots}
    d = state.to_dict()
    for t in d["tools"]:  # keep the prompt compact
        t.pop("display_name", None)
        t.pop("outline", None)
    focus = state.tool(focus_tool_id)
    return QAContext(
        tray_state=d,
        tool_knowledge={n: instruments[n].knowledge for n in sorted(names) if n in instruments},
        focus_tool=None if focus is None else {"id": focus.id, "name": focus.name,
                                               "status": focus.placement_status,
                                               "target_slot": focus.target_slot, "hint": focus.hint},
        documents=documents, allow_general=allow_general,
    )


class LLMClient(ABC):
    name = "LLM"

    @abstractmethod
    def ask(self, question: str, context: QAContext) -> str: ...

    def stream(self, question: str, context: QAContext) -> Iterator[str]:
        """Yields pieces of the answer. Providers that support streaming override this."""
        yield self.ask(question, context)

    def complete(self, system: str, user: str) -> str:
        """Plain completion with a custom system prompt (used by the agent). Not grounded by default."""
        raise NotImplementedError(f"{self.name} has no free-form completion")


def load_credentials() -> dict[str, str]:
    """API settings from the shared key files, overridden by the environment (incl. the project .env)."""
    keys = ("AZURE_OPENAI_", "OPENAI_", "ANTHROPIC_", "GEMINI_", "OLLAMA_")
    cfg: dict[str, str] = {}
    for path in KEY_FILES:
        if path.exists():
            for line in path.read_text().splitlines():
                k, sep, v = line.strip().partition("=")
                if sep and k.startswith(keys):
                    cfg[k] = v.strip().strip("'\"")
    cfg.update({k: v for k, v in os.environ.items() if k.startswith(keys) and v})
    return cfg


def create_llm(settings: dict) -> LLMClient:
    """provider: auto | azure | openai | claude | gemini | ollama | mock.

    auto = the first of those with credentials; then a running Ollama; else the offline mock.
    """
    llm = settings.get("llm", {})
    provider, model = llm.get("provider", "auto"), llm.get("model") or None
    c = load_credentials()

    def make(p: str) -> LLMClient | None:
        if p == "azure" and all(c.get(f"AZURE_OPENAI_{k}") for k in ("API_KEY", "ENDPOINT", "DEPLOYMENT")):
            from app.llm.openai_client import AzureOpenAIClient
            return AzureOpenAIClient(c["AZURE_OPENAI_API_KEY"], c["AZURE_OPENAI_ENDPOINT"],
                                     c["AZURE_OPENAI_DEPLOYMENT"],
                                     c.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"))
        if p == "openai" and c.get("OPENAI_API_KEY"):
            from app.llm.openai_client import OpenAIClient
            return OpenAIClient(c["OPENAI_API_KEY"], model or "gpt-4o-mini")
        if p == "claude" and c.get("ANTHROPIC_API_KEY"):
            from app.llm.claude_client import ClaudeClient
            return ClaudeClient(c["ANTHROPIC_API_KEY"], model or "claude-sonnet-5-5")
        if p == "gemini" and c.get("GEMINI_API_KEY"):
            from app.llm.gemini_client import GeminiClient
            return GeminiClient(c["GEMINI_API_KEY"], model or "gemini-2.5-flash")
        if p == "ollama":
            from app.llm.ollama_client import OllamaClient
            o = OllamaClient(model or c.get("OLLAMA_MODEL", "qwen3:8b"),
                             c.get("OLLAMA_URL", "http://127.0.0.1:11434"))
            return o if provider == "ollama" or o.available() else None
        if p == "mock":
            from app.llm.mock import MockLLM
            return MockLLM()
        return None

    known = ["azure", "openai", "claude", "gemini", "ollama", "mock"]
    if provider != "auto" and provider not in known:
        raise ValueError(f"Unknown LLM provider: {provider}")
    for p in known if provider == "auto" else [provider, "mock"]:
        client = make(p)
        if client is not None:
            return client
    raise AssertionError("unreachable: the mock always exists")
