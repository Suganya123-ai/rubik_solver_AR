"""Instrument identification by photo matching (brief §5A): DINOv2 embeddings + nearest neighbours.

Enrol an instrument by adding ~20-50 crops of it; no retraining. Used as a second opinion on the
detector's crops (look-alikes) and as the way to add new instrument types quickly.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL = "dinov2_vits14"  # ~85 MB, downloads once via torch.hub
SIZE = 224
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def square_crop(img: np.ndarray, box: list[float], mask: np.ndarray | None = None, pad: float = 0.08) -> np.ndarray:
    """Square crop around a box (keeps the instrument's shape); background greyed out if a mask is given."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    a, b = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    c, d = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
    crop = img[b:d, a:c].copy()
    if mask is not None:
        m = mask[b:d, a:c]
        crop[~m] = 128
    return crop


class Gallery:
    def __init__(self, device: str | None = None):
        import torch

        from app.device import best_device
        self.torch = torch
        self.device = device or best_device()
        self.model = torch.hub.load("facebookresearch/dinov2", MODEL, verbose=False).to(self.device).eval()
        self.vecs = np.zeros((0, self.model.embed_dim), np.float32)
        self.labels: list[str] = []

    def embed(self, crops: list[np.ndarray], batch: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(crops), batch):
            x = np.stack([(cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (SIZE, SIZE)) / 255.0 - MEAN) / STD
                          for c in crops[i:i + batch]]).transpose(0, 3, 1, 2).astype(np.float32)
            with self.torch.no_grad():
                v = self.model(self.torch.from_numpy(x).to(self.device)).cpu().numpy()
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, self.model.embed_dim), np.float32)

    def enroll(self, label: str, crops: list[np.ndarray]) -> None:
        self.vecs = np.concatenate([self.vecs, self.embed(crops)])
        self.labels += [label] * len(crops)

    def identify(self, crops: list[np.ndarray], k: int = 5) -> list[tuple[str, float]]:
        """Best label and its share of the k nearest neighbours' similarity."""
        if not self.labels or not crops:
            return []
        sims = self.embed(crops) @ self.vecs.T
        out = []
        for row in sims:
            top = np.argsort(-row)[:k]
            score: dict[str, float] = {}
            for j in top:
                score[self.labels[j]] = score.get(self.labels[j], 0.0) + float(row[j])
            best = max(score, key=score.get)
            out.append((best, score[best] / sum(score.values())))
        return out

    def save(self, path: Path) -> None:
        np.savez_compressed(path, vecs=self.vecs, labels=np.array(self.labels))

    def load(self, path: Path) -> None:
        d = np.load(path)
        self.vecs, self.labels = d["vecs"], d["labels"].tolist()
