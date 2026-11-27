"""Hand tracking (Google MediaPipe Hand Landmarker, 21 points per hand), as in the cube tutor.

Used to know which instrument is in the hand: fingers on a tool + the tool moving = picked up (app/hand_lock.py),
and whether a hand is still on a tool that was just put down.

Runs on the CPU on a 960-px-wide copy of the frame (~20 ms on an M1). Off if `hands.enabled` is false in
settings.yaml, or if the package or weights/hand_landmarker.task is missing (then skin colour is used instead).
"""
from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from app.config import ROOT

log = logging.getLogger("spd.hands")
MODEL = ROOT / "weights" / "hand_landmarker.task"
TIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, little finger tips
GRIP = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17]  # points that can touch what the hand holds
WIDTH = 960


class HandTracker:
    def __init__(self, model_path: str = str(MODEL), max_hands: int = 2):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path), running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands, min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4)
        self._lm = vision.HandLandmarker.create_from_options(opts)
        self._t0 = time.monotonic()
        self._last_ms = -1

    def detect(self, frame: np.ndarray) -> list[np.ndarray]:
        """BGR frame -> one (21, 2) array of pixel points per hand."""
        h, w = frame.shape[:2]
        s = WIDTH / w if w > WIDTH else 1.0
        small = cv2.resize(frame, (round(w * s), round(h * s))) if s < 1 else frame
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        ms = max(int((time.monotonic() - self._t0) * 1000), self._last_ms + 1)  # VIDEO mode: strictly increasing
        self._last_ms = ms
        res = self._lm.detect_for_video(img, ms)
        return [np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32) for lm in res.hand_landmarks]


def create_hand_tracker(settings: dict) -> HandTracker | None:
    if not settings.get("hands", {}).get("enabled", True):
        return None
    if not MODEL.exists():
        log.warning("hand tracking off: %s not found", MODEL)
        return None
    try:
        return HandTracker()
    except Exception as e:  # package missing or failed to load: fall back to skin colour
        log.warning("hand tracking off: %s", e)
        return None


def hand_on_mask(hands: list[np.ndarray], mask: np.ndarray | None, bbox, reach_px: float) -> bool:
    """True if a fingertip / grip point of any hand lies on the tool's mask or within reach_px of it."""
    if not hands:
        return False
    x1, y1, x2, y2 = bbox
    r = int(reach_px)
    for pts in hands:
        for x, y in pts[GRIP]:
            if not (x1 - r <= x <= x2 + r and y1 - r <= y <= y2 + r):
                continue
            if mask is None:
                return True
            h, w = mask.shape
            xi, yi = int(x), int(y)
            win = mask[max(yi - r, 0):min(yi + r + 1, h), max(xi - r, 0):min(xi + r + 1, w)]
            if win.size and win.any():
                return True
    return False


__all__ = ["HandTracker", "create_hand_tracker", "hand_on_mask", "TIPS", "GRIP"]
