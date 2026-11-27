"""MOCK sterile-storage lookup: same-type spares, allowed substitutes, loaners."""
from __future__ import annotations

import yaml

from app.config import CONFIG_DIR


class Inventory:
    def __init__(self, path=None):
        self.items = yaml.safe_load(open(path or CONFIG_DIR / "mock" / "inventory.yaml",
                                         encoding="utf-8"))["instruments"]

    def lookup(self, instrument: str) -> dict:
        it = self.items.get(instrument, {})
        return {"instrument": instrument, "on_shelf": it.get("on_shelf", 0), "location": it.get("location", "unknown"),
                "substitutes": it.get("substitutes", []), "loaner": it.get("loaner", "")}

    def take(self, instrument: str) -> None:
        if instrument in self.items and self.items[instrument].get("on_shelf", 0) > 0:
            self.items[instrument]["on_shelf"] -= 1
