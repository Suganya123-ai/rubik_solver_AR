"""Instrument codes (UDI / DataMatrix / QR) as extra identification evidence (research doc §3.5).

Scans the picture about once a second in the background, assigns each code to the tool it sits on and
looks it up in the (mock) registry: a match confirms the visual identification, a mismatch raises a
check. Laser-etched codes are tiny: a close-up or a high-resolution camera is needed in practice.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import yaml

from app.config import CONFIG_DIR


def load_registry(path=None) -> dict[str, dict]:
    p = path or CONFIG_DIR / "mock" / "udi.yaml"
    return yaml.safe_load(open(p, encoding="utf-8"))["codes"] if p.exists() else {}


def read_codes(frame: np.ndarray) -> list[tuple[str, tuple[float, float]]]:
    """(text, centre in frame pixels) for every DataMatrix / QR / 1D code found."""
    import zxingcpp

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out = []
    for r in zxingcpp.read_barcodes(gray):
        pos = r.position
        pts = [(pos.top_left.x, pos.top_left.y), (pos.top_right.x, pos.top_right.y),
               (pos.bottom_right.x, pos.bottom_right.y), (pos.bottom_left.x, pos.bottom_left.y)]
        cx, cy = np.mean(pts, axis=0)
        out.append((r.text, (float(cx), float(cy))))
    return out


class CodeReader:
    def __init__(self, period_s: float = 1.0):
        self.registry = load_registry()
        self.period = period_s
        self.codes: list[tuple[str, tuple[float, float]]] = []
        self._t = 0.0
        self._busy = False
        try:
            import zxingcpp  # noqa: F401
            self.available = True
        except ImportError:
            self.available = False

    def submit(self, frame: np.ndarray) -> None:
        if not self.available or self._busy or time.monotonic() - self._t < self.period:
            return
        self._busy, self._t = True, time.monotonic()

        def run() -> None:
            try:
                self.codes = read_codes(frame)
            except Exception:  # noqa: BLE001
                self.codes = []
            finally:
                self._busy = False

        threading.Thread(target=run, daemon=True).start()

    def assign(self, tools, detections: dict) -> None:
        """Set tool.udi / tool.udi_match for tools that have a code on them."""
        for text, (x, y) in self.codes:
            for t in tools:
                det = detections.get(t.id)
                if det is None:
                    continue
                if det.mask is not None:
                    h, w = det.mask.shape
                    inside = 0 <= int(y) < h and 0 <= int(x) < w and det.mask[int(y), int(x)]
                    if not inside:  # small codes may sit just off the mask: allow the bbox
                        x1, y1, x2, y2 = det.bbox
                        inside = x1 <= x <= x2 and y1 <= y <= y2
                else:
                    x1, y1, x2, y2 = det.bbox
                    inside = x1 <= x <= x2 and y1 <= y <= y2
                if inside:
                    entry = self.registry.get(text)
                    t.udi = entry["serial"] if entry else text
                    t.udi_match = None if entry is None else entry["instrument"] == t.name
                    t.udi_instrument = entry["instrument"] if entry else ""
                    break
