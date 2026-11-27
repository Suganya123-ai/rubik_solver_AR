"""Turn the public HOSPI-Tools dataset (CC BY 4.0) into a YOLO-seg pre-training set.

    python -m training.import_hospi --per-class 200        # -> data/datasets/hospi

HOSPI-Tools: real steel instruments photographed in a hospital (Rodrigues et al., Univ. of Waikato;
zenodo.org/records/6796559). The small YOLOv5 version has boxes only, so outlines come from MobileSAM
prompted with each box. Classes are mapped to our instrument ids where they match; the others keep
their own names (they still teach the model what steel instruments look like).

Download first (~170 MB):
    curl -L -o data/public/hospi_small_yolov5.zip \
      "https://zenodo.org/records/6796559/files/HOSPI_Tools_small_yolov5.zip?download=1"
    unzip data/public/hospi_small_yolov5.zip -d data/public/hospi_small
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

from app.config import ROOT
from app.device import best_device
from training.common import DATASETS, mask_to_poly

SRC = ROOT / "data" / "public" / "hospi_small" / "HOSPI_Tools_small_yolov5"

# HOSPI class id -> our name (ours where it exists, otherwise a descriptive id)
CLASS_MAP = {
    0: "babcock_forceps", 1: "needle_holder", 2: "metzenbaum_scissors", 3: "babcock_forceps",
    4: "needle_holder", 5: "debakey_forceps", 6: "metzenbaum_scissors", 7: "allis_forceps",
    8: "bonney_forceps_non_toothed", 9: "bonney_forceps_toothed", 10: "mayo_scissors",
    11: "dressing_scissors", 12: "gillies_forceps_toothed", 13: "lahey_forceps", 14: "scalpel_handle_3",
    15: "scalpel_handle_4", 16: "sponge_forceps", 17: "crile_hemostat",
}
NAMES = sorted(set(CLASS_MAP.values()))


def read_boxes(label: Path, w: int, h: int) -> list[tuple[int, list[int]]]:
    out = []
    for line in label.read_text().splitlines():
        if line.strip():
            c, x, y, bw, bh = map(float, line.split())
            out.append((int(c), [int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w),
                                 int((y + bh / 2) * h)]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=200, help="train images per HOSPI class (val/test: 1/5)")
    ap.add_argument("--name", default="hospi")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not SRC.exists():
        sys.exit(f"{SRC} not found. See the download commands in: python -m training.import_hospi --help")

    from ultralytics import SAM

    sam = SAM("mobile_sam.pt")
    device = best_device()
    out = DATASETS / a.name
    if out.exists():
        shutil.rmtree(out)
    idx = {n: i for i, n in enumerate(NAMES)}
    rng = random.Random(a.seed)
    counts: dict[str, Counter] = defaultdict(Counter)
    for split, n_per in (("train", a.per_class), ("val", max(a.per_class // 5, 10)), ("test", max(a.per_class // 5, 10))):
        by_cls: dict[int, list[Path]] = defaultdict(list)
        for img in sorted((SRC / "images" / split).glob("*.jpg")):
            lab = SRC / "labels" / split / (img.stem + ".txt")
            if lab.exists():
                first = lab.read_text().split()
                if first:
                    by_cls[int(first[0])].append(img)
        picks = [p for c in sorted(by_cls) for p in rng.sample(by_cls[c], min(n_per, len(by_cls[c])))]
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for k, img_path in enumerate(picks):
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            boxes = read_boxes(SRC / "labels" / split / (img_path.stem + ".txt"), w, h)
            if not boxes:
                continue
            r = sam(img, bboxes=[b for _, b in boxes], device=device, verbose=False)[0]
            if r.masks is None:
                continue
            lines = []
            for (c, _), m in zip(boxes, r.masks.data.cpu().numpy()):
                poly = mask_to_poly(m > 0.5)
                if poly and c in CLASS_MAP:
                    pts = " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in poly)
                    lines.append(f"{idx[CLASS_MAP[c]]} {pts}")
                    counts[split][CLASS_MAP[c]] += 1
            if lines:
                shutil.copyfile(img_path, out / "images" / split / img_path.name)
                (out / "labels" / split / (img_path.stem + ".txt")).write_text("\n".join(lines))
            if k % 200 == 0:
                print(f"  {split}: {k}/{len(picks)}", flush=True)
    data = {"path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
            "names": dict(enumerate(NAMES)),
            "source": "HOSPI-Tools (CC BY 4.0), zenodo.org/records/6796559; outlines by MobileSAM from box labels"}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"\n{'class':<28}{'train':>7}{'val':>6}{'test':>6}")
    for n in NAMES:
        print(f"{n:<28}{counts['train'][n]:>7}{counts['val'][n]:>6}{counts['test'][n]:>6}")
    print(f"Saved {out}. Pre-train: python -m training.train_yolo --data {a.name} --imgsz 640")
    return 0


if __name__ == "__main__":
    sys.exit(main())
