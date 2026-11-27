"""Train the look-alike classifier (second stage) on instrument crops.

    python -m training.build_crops --data public_v2
    python -m training.train_classifier --data public_v2_crops      # -> weights/fine_cls.pt

The detector finds and outlines instruments; this classifier re-checks the name on a higher-resolution
crop (cascade as in arXiv 2602.01679). Used by the app when weights/fine_cls.pt exists.
"""
from __future__ import annotations

import argparse
import shutil
import sys

from app.config import ROOT
from app.device import best_device
from training.common import DATASETS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="public_v2_crops")
    ap.add_argument("--model", default="yolo26s-cls.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--name", default="fine_cls")
    a = ap.parse_args()
    from ultralytics import YOLO

    model = YOLO(a.model)
    model.train(data=str(DATASETS / a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=best_device(),
                project=str(ROOT / "runs" / "classify"), name=a.name, exist_ok=True, patience=10, workers=2,
                degrees=180, fliplr=0.5, flipud=0.5, scale=0.15, erasing=0.2, plots=True)
    best = ROOT / "runs" / "classify" / a.name / "weights" / "best.pt"
    shutil.copyfile(best, ROOT / "weights" / f"{a.name}.pt")
    print(f"Saved weights/{a.name}.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
