"""Fit the damage checker on GOOD instruments and measure it.

    python -m training.fit_anomaly --data public_v2        # -> weights/anomaly.npz

Memory bank per instrument type from training crops (masked to the instrument). Measured on held-out
good test crops (false alarms) and on SYNTHETIC damage applied to those test crops: a rust-coloured
stain, and a tip bent by warping. Real damaged instruments are needed for a real number.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from collections import defaultdict

import cv2
import numpy as np
import yaml

from app.config import ROOT
from app.defects.anomaly import PatchAnomaly, masked_square_crop
from training.common import DATASETS


def load_crops(data: str, split: str, per_class: int, seed: int = 0) -> dict[str, list]:
    meta = yaml.safe_load((DATASETS / data / "data.yaml").read_text())
    names = {int(k): v for k, v in meta["names"].items()}
    by_cls: dict[str, list] = defaultdict(list)
    files = sorted((DATASETS / data / "labels" / split).glob("*.txt"))
    random.Random(seed).shuffle(files)
    for lab in files:
        rows = [r.split() for r in lab.read_text().splitlines() if r.strip()]
        if len(rows) != 1:  # single-instrument photos only: clean crops
            continue
        cls = names[int(rows[0][0])]
        if len(by_cls[cls]) >= per_class:
            continue
        img = cv2.imread(str(DATASETS / data / "images" / split / (lab.stem + ".jpg")))
        h, w = img.shape[:2]
        pts = (np.array(rows[0][1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        by_cls[cls].append(masked_square_crop(img, mask.astype(bool), (x1, y1, x2, y2)))
    return by_cls


def stain(crop: np.ndarray, mask: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Rust-brown blotch on the instrument."""
    out = crop.copy()
    ys, xs = np.nonzero(mask)
    i = rng.randrange(len(xs))
    r = max(int(0.06 * max(crop.shape[:2])), 4)
    blob = np.zeros(mask.shape, np.uint8)
    cv2.ellipse(blob, (int(xs[i]), int(ys[i])), (r, int(r * 0.7)), rng.uniform(0, 180), 0, 360, 1, -1)
    sel = (blob > 0) & mask
    out[sel] = (0.35 * out[sel] + 0.65 * np.array([40, 70, 140])).astype(np.uint8)  # BGR rust
    return out, mask


def bend_tip(crop: np.ndarray, mask: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Bend the last 25% of the instrument (along its long axis) by 20-30 degrees."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    mean = pts.mean(0)
    _, vecs = np.linalg.eigh(np.cov((pts - mean).T))
    axis = vecs[:, -1]
    t = (pts - mean) @ axis
    cut = np.percentile(t, 75)
    pivot = mean + axis * cut
    ang = rng.choice((-1, 1)) * rng.uniform(20, 30)
    M = cv2.getRotationMatrix2D((float(pivot[0]), float(pivot[1])), ang, 1.0)
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    tip_zone = (((np.stack([xx, yy], -1) - mean) @ axis) > cut)
    tip_img = np.where(tip_zone[..., None] & mask[..., None], crop, 128).astype(np.uint8)
    tip_mask = (tip_zone & mask).astype(np.uint8)
    rot_img = cv2.warpAffine(tip_img, M, (w, h), borderValue=(128, 128, 128))
    rot_mask = cv2.warpAffine(tip_mask, M, (w, h)) > 0
    out = crop.copy()
    new_mask = mask & ~tip_zone
    out[tip_zone & mask] = 128
    out[rot_mask] = rot_img[rot_mask]
    return out, new_mask | rot_mask


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="public_v2")
    ap.add_argument("--train-per-class", type=int, default=120)
    ap.add_argument("--test-per-class", type=int, default=30)
    ap.add_argument("--min-crops", type=int, default=40)
    a = ap.parse_args()
    train = load_crops(a.data, "train", a.train_per_class)
    test = load_crops(a.data, "test", a.test_per_class)
    model = PatchAnomaly()
    rng = random.Random(1)
    totals = {"good": [0, 0], "stain": [0, 0], "bent tip": [0, 0]}  # [flagged, n]
    sens = {"good": 0, "stain": 0, "bent tip": 0}  # flagged at the sensitive threshold
    print(f"{'instrument':<28}{'good flagged':>14}{'stain found':>13}{'bent found':>12}")
    for cls in sorted(train):
        if len(train[cls]) < a.min_crops or not test.get(cls):
            continue
        crops, masks = zip(*train[cls])
        model.fit(cls, list(crops), list(masks))
        thr = model.thresholds[cls]
        thr_sens = float(np.percentile(model.holdout_scores[cls], 95))
        row = {}
        for kind, fn in (("good", None), ("stain", stain), ("bent tip", bend_tip)):
            flagged = 0
            for crop, mask in test[cls]:
                c, m = (crop, mask) if fn is None else fn(crop, mask, rng)
                s = model.score(c, m, cls)[0]
                flagged += s > thr
                sens[kind] += s > thr_sens
            row[kind] = (flagged, len(test[cls]))
            totals[kind][0] += flagged
            totals[kind][1] += len(test[cls])
        print(f"{cls:<28}{row['good'][0]:>8}/{row['good'][1]:<5}{row['stain'][0]:>7}/{row['stain'][1]:<5}"
              f"{row['bent tip'][0]:>6}/{row['bent tip'][1]:<5}")
    out = ROOT / "weights" / "anomaly.npz"
    out.parent.mkdir(exist_ok=True)
    model.save(out)
    g, s, b = totals["good"], totals["stain"], totals["bent tip"]
    print(f"\nFalse alarms on good instruments: {g[0]}/{g[1]} = {g[0] / max(g[1], 1):.1%}")
    print(f"Synthetic stains found: {s[0]}/{s[1]} = {s[0] / max(s[1], 1):.1%}")
    print(f"Synthetic bent tips found: {b[0]}/{b[1]} = {b[0] / max(b[1], 1):.1%}")
    n = max(g[1], 1)
    print(f"More sensitive threshold (95th percentile): false alarms {sens['good'] / n:.1%}, stains "
          f"{sens['stain'] / n:.1%}, bent tips {sens['bent tip'] / n:.1%}")
    print(f"Saved {out} ({len(model.banks)} instrument types)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
