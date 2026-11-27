"""Preview sheets to check labels by eye before trusting a dataset.

    python -m training.preview_labels hospi dental public    # -> data/previews/<name>_labels_grid.jpg

Each sheet shows random training images with their outlines and class names.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from app.config import ROOT
from training.common import DATASETS


def colour(i: int) -> tuple[int, int, int]:
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[i * 37 % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def draw(img_path: Path, label_path: Path, names: dict, size: tuple[int, int]) -> np.ndarray:
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    for line in label_path.read_text().splitlines() if label_path.exists() else []:
        v = line.split()
        c = int(v[0])
        pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        ov = img.copy()
        cv2.fillPoly(ov, [pts], colour(c))
        img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
        cv2.polylines(img, [pts], True, colour(c), 2)
        x, y = pts.min(axis=0)
        for col, th in (((0, 0, 0), 3), (colour(c), 1)):
            cv2.putText(img, names[c], (int(x), max(int(y) - 6, 14)), 0, 0.5, col, th)
    return cv2.resize(img, size)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "data" / "previews"
    out.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        root = DATASETS / ds
        names = {int(k): v for k, v in yaml.safe_load((root / "data.yaml").read_text())["names"].items()}
        imgs = sorted((root / "images" / a.split).glob("*.jpg"))
        picks = random.Random(a.seed).sample(imgs, min(a.n, len(imgs)))
        tiles = [draw(p, root / "labels" / a.split / (p.stem + ".txt"), names, (320, 240)) for p in picks]
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        path = out / f"{ds}_{a.split}_labels_grid.jpg"
        cv2.imwrite(str(path), sheet)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
