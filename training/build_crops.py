"""Crop every labelled instrument into a classification dataset (for the look-alike classifier).

    python -m training.build_crops --data public_v2      # -> data/datasets/public_v2_crops/{train,val,test}/<class>/

Square crops around each instrument outline (background greyed out), so the classifier sees only the
instrument at a higher resolution than the detector does: jaws, teeth, tips.
"""
from __future__ import annotations

import argparse
import shutil
import sys

import cv2
import numpy as np
import yaml

from app.defects.anomaly import masked_square_crop
from training.common import DATASETS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="public_v2")
    ap.add_argument("--size", type=int, default=320)
    a = ap.parse_args()
    src = DATASETS / a.data
    names = {int(k): v for k, v in yaml.safe_load((src / "data.yaml").read_text())["names"].items()}
    out = DATASETS / f"{a.data}_crops"
    if out.exists():
        shutil.rmtree(out)
    counts = {}
    for split in ("train", "val", "test"):
        for lab in sorted((src / "labels" / split).glob("*.txt")):
            img = cv2.imread(str(src / "images" / split / (lab.stem + ".jpg")))
            if img is None:
                continue
            h, w = img.shape[:2]
            for k, row in enumerate(r.split() for r in lab.read_text().splitlines() if r.strip()):
                pts = (np.array(row[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
                if len(pts) < 3:
                    continue
                mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(mask, [pts], 1)
                x1, y1 = pts.min(axis=0)
                x2, y2 = pts.max(axis=0)
                if (x2 - x1) * (y2 - y1) < 400:
                    continue
                crop, _ = masked_square_crop(img, mask.astype(bool), (x1, y1, x2, y2))
                crop = cv2.resize(crop, (a.size, a.size), interpolation=cv2.INTER_AREA)
                cls = names[int(row[0])]
                d = out / split / cls
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{lab.stem}_{k}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                counts[split] = counts.get(split, 0) + 1
    print(f"{out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
