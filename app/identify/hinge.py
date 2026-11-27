"""Open or closed? For ringed instruments and scissors (classifier trained on the MIT-licensed
hinged-state-classifier-crops dataset). IFU rule it serves: instruments must be sterilized in the open
position (ratchets unlocked) - Miltex/Padgett IFU p.2.
Runs in the background, at most once per `period_s` per tool, never blocking video.
"""
from __future__ import annotations

import threading
import time

import cv2

from app.defects.anomaly import masked_square_crop

HINGED_FAMILIES = {"ringed_clamps", "scissors"}


class HingeChecker:
    def __init__(self, weights: str, family: dict[str, str], period_s: float = 1.0, imgsz: int = 224):
        from ultralytics import YOLO

        from app.device import best_device
        self.model, self.family = YOLO(weights), family
        self.period, self.imgsz, self.device = period_s, imgsz, best_device()
        self.cache: dict[int, tuple[str, float]] = {}
        self._busy = False

    def applies(self, class_name: str) -> bool:
        return self.family.get(class_name) in HINGED_FAMILIES

    def state(self, det, frame) -> str:
        """'open' / 'closed' / '' (not checked yet or not a hinged instrument)."""
        if not self.applies(det.class_name):
            return ""
        state, t = self.cache.get(det.track_id, ("", 0.0))
        if time.monotonic() - t > self.period and not self._busy and det.mask is not None:
            self._busy = True
            crop, _ = masked_square_crop(frame, det.mask, det.bbox)
            crop = cv2.resize(crop, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA)

            def run(tid=det.track_id, img=crop):
                try:
                    r = self.model.predict(img, imgsz=self.imgsz, device=self.device, verbose=False)[0]
                    name, p = r.names[int(r.probs.top1)], float(r.probs.top1conf)
                    self.cache[tid] = (name if p >= 0.7 else "", time.monotonic())
                finally:
                    self._busy = False

            threading.Thread(target=run, daemon=True).start()
        return state
