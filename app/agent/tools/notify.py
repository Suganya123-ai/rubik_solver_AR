"""MOCK notifications / work orders: recorded and shown, never sent anywhere."""
from __future__ import annotations

from datetime import datetime


class Notifier:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    def send(self, to: str, message: str) -> dict:
        n = {"t": datetime.now().isoformat(timespec="seconds"), "to": to, "message": message, "mock": True}
        self.sent.append(n)
        return n
