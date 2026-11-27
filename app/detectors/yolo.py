"""Trained YOLO segmentation model (Ultralytics) with ByteTrack IDs.

Train with training/train_yolo.py; the app loads detector.weights (default weights/best.pt).
Class names in the model are the instrument ids from config/instruments.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.config import InstrumentDef
from app.detectors.base import Detector
from app.device import best_device
from app.pose import estimate_pose
from app.state import Detection


class YOLOAdapter(Detector):
    draws_silhouette = False

    def __init__(self, weights: str, instruments: dict[str, InstrumentDef], conf: float = 0.4,
                 imgsz: int = 1024, fine_weights: str | None = None):
        from ultralytics import YOLO  # AGPL-3.0, imported lazily

        self.model = YOLO(weights)
        self.instruments = instruments
        self.conf, self.imgsz, self.device = conf, imgsz, best_device()
        self.fine = None
        if fine_weights:
            from pathlib import Path
            if Path(fine_weights).exists():
                from app.identify.fine import FineClassifier
                self.fine = FineClassifier(fine_weights)
        unknown = [n for n in self.model.names.values() if n not in instruments]
        if unknown:
            print(f"Warning: model classes not in config/instruments: {unknown}")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        # Masks at the model's resolution (not retina_masks): thresholded on the GPU, padding cut off, copied
        # across small, and enlarged to the frame only inside each tool's box. Same result, ~2x faster per frame
        # than full-resolution float masks for every tool (206 -> ~85 ms with 14 tools on an M1 Pro).
        r = self.model.track(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, persist=True,
                             tracker="bytetrack.yaml", retina_masks=False, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        h, w = frame.shape[:2]
        small, gain, top, left = None, 1.0, 0, 0
        if r.masks is not None:
            md = r.masks.data
            h1, w1 = md.shape[1:]
            gain = min(h1 / h, w1 / w)
            top, left = round((h1 - round(h * gain)) / 2 - 0.1), round((w1 - round(w * gain)) / 2 - 0.1)
            small = (md[:, top:top + round(h * gain), left:left + round(w * gain)] > 0.5).cpu().numpy()
        out = []
        for i, box in enumerate(r.boxes):
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            name = r.names[int(box.cls[0])]
            mask = None
            a, b, c, d = max(x1, 0), max(y1, 0), min(x2 + 1, w), min(y2 + 1, h)
            if small is not None and c > a and d > b:
                sm = small[i]
                sa, sb = int(a * gain), int(b * gain)
                sc, sd = min(int(np.ceil(c * gain)), sm.shape[1]), min(int(np.ceil(d * gain)), sm.shape[0])
                mask = np.zeros((h, w), bool)
                if sc > sa and sd > sb:
                    crop = sm[sb:sd, sa:sc].view(np.uint8)
                    big = cv2.resize(crop, (round((sc - sa) / gain), round((sd - sb) / gain)),
                                     interpolation=cv2.INTER_NEAREST) > 0
                    oy, ox = round(sb / gain), round(sa / gain)
                    y_hi, x_hi = min(oy + big.shape[0], h), min(ox + big.shape[1], w)
                    mask[oy:y_hi, ox:x_hi] = big[:y_hi - oy, :x_hi - ox]
                    mask[:, :a] = False  # keep it inside the box, as the model's own mask crop does
                    mask[:, c:] = False
                    mask[:b, :] = False
                    mask[d:, :] = False
            angle, directed = None, False
            if mask is not None:
                inst = self.instruments.get(name)
                pose = estimate_pose(mask[b:d, a:c], inst.tip_rule if inst else "handle_heavy")  # box only: same angle
                if pose:
                    angle, directed = pose
            tid = int(box.id[0]) if box.id is not None else 10_000 + i  # untracked: unique per frame
            out.append(Detection(track_id=tid, class_name=name, confidence=float(box.conf[0]),
                                 bbox=(x1, y1, x2, y2), mask=mask, crop=frame[max(y1, 0):y2, max(x1, 0):x2],
                                 angle_deg=angle, angle_directed=directed))
        if self.fine is not None and out:
            self.fine.refine(frame, out)  # second stage: re-check names on high-resolution crops
        return out
