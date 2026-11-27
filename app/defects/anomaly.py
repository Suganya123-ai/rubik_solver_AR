"""Unsupervised damage check (PatchCore / AnomalyDINO style), trained on GOOD instruments only.

For each instrument type we keep a memory bank of DINOv2 patch features from photos of good
instruments. A new crop is scored by how far its patches (inside the instrument mask) are from
anything in the bank: stains, corrosion, a bent or chipped tip look "unlike any good patch".
No defect photos are needed, which is the point (brief §8 Option A; Purdue approach in the research doc).
"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from app.defects.base import DefectChecker, DefectResult
from app.identify.gallery import MEAN, MODEL, STD
from app.state import Detection

ANOMALY_SIZE = 448  # finer than the identifier's 224 px: small stains need small patches
GRID = ANOMALY_SIZE // 14  # DINOv2 ViT-S/14 -> 32 x 32 patches
BANK_PER_CLASS = 20_000  # patch features kept per instrument type (random coreset)
THRESHOLD_PERCENTILE = 99  # of held-out good crops' scores; lower = more sensitive, more false alarms


def masked_square_crop(img: np.ndarray, mask: np.ndarray | None, box) -> tuple[np.ndarray, np.ndarray]:
    """Square crop around the instrument; returns (crop, mask crop). Background is greyed out."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.1
    a, b = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    c, d = int(min(cx + side / 2, w)), int(min(cy + side / 2, h))
    crop = img[b:d, a:c].copy()
    m = mask[b:d, a:c] if mask is not None else np.ones(crop.shape[:2], bool)
    crop[~m] = 128
    return crop, m


class PatchAnomaly:
    def __init__(self, device: str | None = None):
        import torch

        from app.device import best_device
        self.torch = torch
        self.device = device or best_device()
        self.model = torch.hub.load("facebookresearch/dinov2", MODEL, verbose=False).to(self.device).eval()
        self.banks: dict[str, np.ndarray] = {}
        self.thresholds: dict[str, float] = {}

    def patches(self, crops: list[np.ndarray], masks: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per crop: (patch features inside the mask [n, d], their grid positions [n, 2])."""
        x = np.stack([(cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (ANOMALY_SIZE, ANOMALY_SIZE)) / 255.0 - MEAN) / STD
                      for c in crops]).transpose(0, 3, 1, 2).astype(np.float32)
        with self.torch.no_grad():
            feats = self.model.forward_features(self.torch.from_numpy(x).to(self.device))["x_norm_patchtokens"]
        feats = self.torch.nn.functional.normalize(feats, dim=-1).cpu().numpy()  # [B, GRID*GRID, d]
        out = []
        for f, m in zip(feats, masks):
            g = cv2.resize(m.astype(np.uint8), (GRID, GRID), interpolation=cv2.INTER_AREA) > 0
            idx = np.flatnonzero(g.ravel())
            if len(idx) == 0:
                idx = np.arange(GRID * GRID)
            out.append((f[idx], np.stack([idx // GRID, idx % GRID], axis=1)))
        return out

    def fit(self, cls: str, crops: list[np.ndarray], masks: list[np.ndarray], holdout: float = 0.2,
            seed: int = 0) -> dict:
        """Memory bank from good crops; threshold from held-out good crops (no defect data needed)."""
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(crops))
        n_hold = max(int(len(crops) * holdout), 3)
        hold, train = order[:n_hold], order[n_hold:]
        feats = []
        for i in range(0, len(train), 32):
            batch = train[i:i + 32]
            feats += [f for f, _ in self.patches([crops[j] for j in batch], [masks[j] for j in batch])]
        bank = np.concatenate(feats)
        if len(bank) > BANK_PER_CLASS:
            bank = bank[rng.choice(len(bank), BANK_PER_CLASS, replace=False)]
        self.banks[cls] = bank.astype(np.float32)
        scores = [self.score(crops[j], masks[j], cls)[0] for j in hold]
        self.holdout_scores = getattr(self, "holdout_scores", {})
        self.holdout_scores[cls] = scores
        self.thresholds[cls] = float(np.percentile(scores, THRESHOLD_PERCENTILE) * 1.05)
        return {"bank": len(bank), "holdout": len(hold), "threshold": self.thresholds[cls],
                "holdout_mean": float(np.mean(scores))}

    def score(self, crop: np.ndarray, mask: np.ndarray, cls: str) -> tuple[float, np.ndarray]:
        """Anomaly score (mean of the 3 most unusual patches) and the per-patch distance map."""
        bank = self.banks[cls]
        (f, pos), = self.patches([crop], [mask])
        t = self.torch
        d = t.cdist(t.from_numpy(f).to(self.device), t.from_numpy(bank).to(self.device)).min(dim=1).values
        d = d.cpu().numpy()
        heat = np.zeros((GRID, GRID), np.float32)
        heat[pos[:, 0], pos[:, 1]] = d
        top = np.sort(d)[-5:]
        return float(top.mean()), heat

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{f"bank__{k}": v for k, v in self.banks.items()},
                            thresholds=np.array([[k, v] for k, v in self.thresholds.items()], dtype=object))

    def load(self, path: Path) -> None:
        d = np.load(path, allow_pickle=True)
        self.banks = {k[len("bank__"):]: d[k] for k in d.files if k.startswith("bank__")}
        self.thresholds = {str(k): float(v) for k, v in d["thresholds"]}


def where_on_tool(heat: np.ndarray, angle_deg: float | None, directed: bool) -> str:
    """'near the tip' / 'near the handle' / 'in the middle', from the hottest patch."""
    ys, xs = np.nonzero(heat)
    if len(xs) == 0 or angle_deg is None:
        return ""
    hy, hx = np.unravel_index(int(np.argmax(heat)), heat.shape)
    a = math.radians(angle_deg)
    axis = np.array([math.cos(a), -math.sin(a)])
    proj = (np.stack([xs, ys], 1) - [xs.mean(), ys.mean()]) @ axis
    p = (np.array([hx, hy]) - [xs.mean(), ys.mean()]) @ axis
    lo, hi = proj.min(), proj.max()
    rel = (p - lo) / max(hi - lo, 1e-6)  # 0 = handle end, 1 = tip end
    if not directed:
        return "near one end" if rel < 0.25 or rel > 0.75 else "in the middle"
    return "near the tip" if rel > 0.7 else "near the handle" if rel < 0.3 else "in the middle"


class AnomalyDefectChecker(DefectChecker):
    """Scores each tracked tool in the background (at most every `period_s`), never blocking video."""

    def __init__(self, path: Path, period_s: float = 2.0):
        self.model = PatchAnomaly()
        self.model.load(path)
        self.period = period_s
        self.cache: dict[int, tuple[DefectResult, float]] = {}
        self._busy = False
        self._lock = threading.Lock()

    def check(self, det: Detection) -> DefectResult:
        cls = det.class_name
        if cls not in self.model.banks or det.crop is None or det.mask is None:
            return DefectResult("not_checked")
        res, t = self.cache.get(det.track_id, (DefectResult("pending"), 0.0))
        if time.monotonic() - t > self.period and not self._busy:
            self._busy = True
            x1, y1, x2, y2 = det.bbox
            frame_crop = det.crop  # already cut to the bbox by the detector
            m = det.mask[max(y1, 0):max(y1, 0) + frame_crop.shape[0], max(x1, 0):max(x1, 0) + frame_crop.shape[1]]
            box = (0, 0, frame_crop.shape[1], frame_crop.shape[0])
            crop, cm = masked_square_crop(frame_crop, m, box)
            threading.Thread(target=self._run, args=(det.track_id, cls, crop, cm, det.angle_deg,
                                                     det.angle_directed), daemon=True).start()
        return res

    def _run(self, tid, cls, crop, mask, angle, directed) -> None:
        try:
            score, heat = self.model.score(crop, mask, cls)
            thr = self.model.thresholds[cls]
            if score > thr:
                where = where_on_tool(heat, angle, directed)
                res = DefectResult("defect", f"unusual surface {where}".strip(), score / thr)
            else:
                res = DefectResult("ok", "", score / thr)
            with self._lock:
                self.cache[tid] = (res, time.monotonic())
        finally:
            self._busy = False
