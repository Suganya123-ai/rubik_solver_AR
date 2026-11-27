"""Append-only audit trail of everything the agent decided, proposed, or was told to do."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


class AuditLog:
    def __init__(self, directory: Path, session_id: str):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"audit_{session_id}.jsonl"
        self.entries: list[dict] = []

    def add(self, actor: str, action: str, **data) -> dict:
        e = {"t": datetime.now().isoformat(timespec="milliseconds"), "actor": actor, "action": action, **data}
        self.entries.append(e)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(e, default=str) + "\n")
        return e
