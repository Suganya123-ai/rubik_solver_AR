"""Detector interface. Every detector (mock, YOLO, DEIMv2, gallery) returns Detections."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.state import Detection


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """frame: HxWx3 BGR. Returns the instruments found in it."""


def create_detector(settings: dict, instruments: dict) -> Detector:
    """detector.type: auto (trained weights if present, else mock) | yolo | mock."""
    from app.config import ROOT

    cfg = settings.get("detector", {})
    kind = cfg.get("type", "auto")
    weights = ROOT / cfg.get("weights", "weights/best.pt")
    if kind == "auto":
        kind = "yolo" if weights.exists() else "mock"
    if kind == "yolo":
        from app.detectors.yolo import YOLOAdapter
        fine = cfg.get("fine_weights", "weights/fine_cls.pt")
        return YOLOAdapter(str(weights), instruments, conf=cfg.get("confidence", 0.4), imgsz=cfg.get("imgsz", 1024),
                           fine_weights=str(ROOT / fine) if fine else None)
    if kind == "mock":
        from app.detectors.mock import MockDetector
        return MockDetector(instruments)
    raise ValueError(f"Unknown detector type: {kind}")
