"""Case -> required trays, from the (mock) case schedule."""
from __future__ import annotations

from dataclasses import dataclass, field

import yaml

from app.config import CONFIG_DIR


@dataclass
class Case:
    id: str
    procedure: str
    room: str
    start: str
    surgeon: str
    trays: list[str]
    notes: str = ""
    extra: dict = field(default_factory=dict)


class Planner:
    def __init__(self, path=None):
        raw = yaml.safe_load(open(path or CONFIG_DIR / "mock" / "cases.yaml", encoding="utf-8"))["cases"]
        self.cases = {str(cid): Case(str(cid), c["procedure"], c.get("room", ""), str(c.get("start", "")),
                                     c.get("surgeon", ""), list(c["trays"]), c.get("notes", ""))
                      for cid, c in raw.items()}

    def case(self, case_id: str) -> Case | None:
        return self.cases.get(str(case_id).strip())
