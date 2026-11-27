"""Privacy rules from the research doc: no faces stored, limited retention.

Evidence photos are only taken on release; any face in them is blurred before saving. Logs, records
and audit trails older than `privacy.retention_days` are deleted at start-up.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2
import numpy as np

YUNET = "weights/face_detection_yunet_2023mar.onnx"  # OpenCV Zoo face detector, ~0.2 MB, downloads once
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
_FACES = None


def _detector():
    global _FACES
    if _FACES is None:
        from app.config import ROOT
        path = ROOT / YUNET
        if not path.exists():
            import urllib.request
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(YUNET_URL, path)
        _FACES = cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.7)
    return _FACES


def blur_faces(img: np.ndarray) -> tuple[np.ndarray, int]:
    """Returns (copy with faces pixelated, number of faces). -1 = the face check could not run."""
    out = img.copy()
    try:
        det = _detector()
        det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = det.detect(img)
    except Exception:  # noqa: BLE001 - offline first run etc.: say so rather than pretend
        return out, -1
    faces = [] if faces is None else faces
    for f in faces:
        x, y, w, h = (int(v) for v in f[:4])
        x0, y0 = max(x - w // 5, 0), max(y - h // 5, 0)
        x1, y1 = min(x + w * 6 // 5, img.shape[1]), min(y + h * 6 // 5, img.shape[0])
        roi = out[y0:y1, x0:x1]
        if roi.size:
            small = cv2.resize(roi, (max(roi.shape[1] // 16, 1), max(roi.shape[0] // 16, 1)))
            out[y0:y1, x0:x1] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    return out, len(faces)


def apply_retention(dirs: list[Path], days: float) -> int:
    """Delete files / record folders older than `days`. Returns how many were removed."""
    if days <= 0:
        return 0
    cutoff, removed = time.time() - days * 86400, 0
    for d in dirs:
        for p in d.glob("*") if d.exists() else []:
            if p.stat().st_mtime < cutoff:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
                removed += 1
    return removed
