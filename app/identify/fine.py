"""Second-stage look-alike classifier (cascade: detector -> classifier on a high-resolution crop).

The classifier's name replaces the detector's only when both are in the same family
(config/lookalike_groups.yaml) and the classifier is confident, or when the detector itself is unsure.
"""
from __future__ import annotations

import cv2
import numpy as np
import yaml

from app.config import CONFIG_DIR
from app.defects.anomaly import masked_square_crop


def load_groups() -> dict[str, str]:
    """instrument id -> family name."""
    raw = yaml.safe_load(open(CONFIG_DIR / "lookalike_groups.yaml", encoding="utf-8"))["groups"]
    return {name: fam for fam, names in raw.items() for name in names}


def decide(det_cls: str, det_conf: float, cls_name: str, cls_prob: float, family: dict[str, str],
           min_prob: float = 0.95, unsure_det: float = 0.4, sure_cls: float = 0.95) -> tuple[str, float]:
    # min_prob chosen on the validation split (public_v2): 0.95 fixed 8 and broke 1 of 1,083 test instruments
    """Cascade rule -> (final name, confidence)."""
    if cls_name == det_cls:
        return det_cls, max(det_conf, cls_prob)
    same_family = family.get(det_cls) is not None and family.get(det_cls) == family.get(cls_name)
    if (same_family and cls_prob >= min_prob) or (det_conf < unsure_det and cls_prob >= sure_cls):
        return cls_name, cls_prob
    return det_cls, det_conf


class FineClassifier:
    def __init__(self, weights: str, imgsz: int = 320):
        from ultralytics import YOLO

        from app.device import best_device
        self.model = YOLO(weights)
        self.imgsz, self.device = imgsz, best_device()
        self.family = load_groups()

    def crops(self, frame: np.ndarray, dets) -> list[np.ndarray]:
        out = []
        for d in dets:
            mask = d.mask if d.mask is not None else np.ones(frame.shape[:2], bool)
            crop, _ = masked_square_crop(frame, mask, d.bbox)
            out.append(cv2.resize(crop, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA))
        return out

    def classify(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        res = self.model.predict(crops, imgsz=self.imgsz, device=self.device, verbose=False)
        return [(r.names[int(r.probs.top1)], float(r.probs.top1conf)) for r in res]

    def refine(self, frame: np.ndarray, dets) -> None:
        """Update each detection's class_name / confidence in place."""
        for d, (name, prob) in zip(dets, self.classify(self.crops(frame, dets))):
            d.class_name, d.confidence = decide(d.class_name, d.confidence, name, prob, self.family)
