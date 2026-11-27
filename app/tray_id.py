"""Tray identification from contents (weighted set matching, smoothed over frames).

Distinctive instruments (found in few trays) count more than common ones.
Container shape / OCR evidence can be added later as extra terms.
"""
from __future__ import annotations

from collections import Counter

from app.config import TrayDef


class TrayIdentifier:
    def __init__(self, trays: dict[str, TrayDef], smoothing: float = 0.85, min_tools: int = 2):
        self.trays = trays
        self.smoothing = smoothing
        self.min_tools = min_tools
        self.belief: dict[str, float] = {tid: 1 / len(trays) for tid in trays}
        in_trays = Counter(name for t in trays.values() for name in set(t.count_sheet))
        self.weight = {name: 1.0 / n for name, n in in_trays.items()}

    def score(self, names: list[str]) -> dict[str, float]:
        seen = Counter(names)
        scores = {}
        for tid, tray in self.trays.items():
            sheet = tray.count_sheet
            hit = sum(self.weight.get(n, 0) * min(c, sheet[n]) for n, c in seen.items() if n in sheet)
            foreign = sum(c for n, c in seen.items() if n not in sheet)
            possible = sum(self.weight[n] * c for n, c in sheet.items())
            scores[tid] = max(hit / possible - 0.1 * foreign, 0.0) + 1e-3
        total = sum(scores.values())
        return {tid: s / total for tid, s in scores.items()}

    def update(self, names: list[str]) -> dict:
        """Feed the instruments seen this frame. Returns the current best guess."""
        if len(names) >= self.min_tools:
            frame = self.score(names)
            a = self.smoothing
            self.belief = {tid: a * self.belief[tid] + (1 - a) * frame[tid] for tid in self.trays}
        best = max(self.belief, key=self.belief.get)
        return {"tray_id": best, "tray_name": self.trays[best].name,
                "confidence": round(self.belief[best], 2),
                "enough_evidence": len(names) >= self.min_tools}
