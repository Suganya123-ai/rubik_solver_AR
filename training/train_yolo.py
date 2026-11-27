"""Train the instrument segmentation model on the M1 GPU (mps), CUDA, or CPU.

    python -m training.train_yolo --data v1                 # ~1-4 h on an M1 Pro for ~2-3k images
    python -m training.train_yolo --data v2 --model weights/v1.pt --epochs 40   # fine-tune further

The best weights are copied to weights/<data>.pt and weights/best.pt (what the app loads).
Augmentation keeps sizes nearly real (scale 0.1): real size separates Kelly from mosquito.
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
    ap.add_argument("--data", default="v1", help="dataset name in data/datasets")
    ap.add_argument("--model", default="yolo26s-seg.pt", help="start weights (yolo26s-seg.pt, yolo11s-seg.pt, ...)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=1024, help="larger = finer jaw/tip detail, slower")
    ap.add_argument("--batch", type=int, default=8, help="images per step; 16 GB Macs: 8 at 640 px, 4 at 1024 px")
    ap.add_argument("--device", default=None, help="mps | cuda | cpu (default: best available)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-app", action="store_true",
                    help="don't copy to weights/best.pt (the model the app loads), e.g. for pre-training")
    ap.add_argument("--workers", type=int, default=2, help="data-loading processes (each costs RAM)")
    a = ap.parse_args()

    from ultralytics import YOLO

    data = DATASETS / a.data / "data.yaml"
    if not data.exists():
        sys.exit(f"{data} not found: run python -m training.build_dataset --name {a.data}")
    name = a.name or a.data
    model = YOLO(a.model)
    model.train(
        data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device or best_device(),
        project=str(ROOT / "runs" / "train"), name=name, exist_ok=True, patience=25, workers=a.workers,
        degrees=180, scale=0.1, translate=0.1, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10,
        cos_lr=True, plots=True,
    )
    best = ROOT / "runs" / "train" / name / "weights" / "best.pt"
    (ROOT / "weights").mkdir(exist_ok=True)
    shutil.copyfile(best, ROOT / "weights" / f"{name}.pt")
    if not a.no_app:
        shutil.copyfile(best, ROOT / "weights" / "best.pt")
    print(f"Saved weights/{name}.pt{'' if a.no_app else ' and weights/best.pt'}. "
          f"Next: python -m training.eval --weights weights/{name}.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
