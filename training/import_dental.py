"""Turn the Annotated Dental Instrument Dataset (CC BY 4.0) into a YOLO-seg set with sharp outlines.

    python -m training.import_dental            # -> data/datasets/dental

Source: data.mendeley.com/datasets/mh6zpc7y9g (Roboflow export "Dental Surgical Tools v3", YOLO26).
Top-down photos on white paper, 22 instrument types incl. Mayo-Hegar needle holder and straight artery
forceps (a hemostat): the hardest look-alike pair. Labels are rotated rectangles; MobileSAM, prompted
with each rectangle's box, gives the real outline.

Source label problem (found 2026-11-11): in 21% of labels the rectangle has collapsed into a line, in
55% of images. Single-instrument images with a broken label keep their class (still correct) and get
their outline from the instrument finder (YOLOE + MobileSAM); multi-instrument images with any broken
label are dropped. See data/previews/dental_original_labels_sample.jpg.

Download: the "Dental tools Datasets-Models.zip" file (~343 MB) from the page above, then
    unzip -j it "Dental tools Datasets/Dental Surgical Tools.v3i.yolo26.zip" -d data/public
    unzip "data/public/Dental Surgical Tools.v3i.yolo26.zip" -d data/public/dental
"""
from __future__ import annotations

import re
import shutil
import sys

import cv2
import numpy as np
import yaml

from app.config import ROOT
from app.device import best_device
from training.common import DATASETS, mask_to_poly

SRC = ROOT / "data" / "public" / "dental"
RENAME = {"Mayo Hegar needle holder": "needle_holder"}  # the one class that is exactly ours


def is_broken(pts: np.ndarray) -> bool:
    """A rotated rectangle collapsed into a line: (almost) no area for its length."""
    x, y = pts[:, 0], pts[:, 1]
    area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    span = np.ptp(pts, axis=0).max()
    return area < 0.005 * span * span


def our_name(name: str) -> str:
    return RENAME.get(name, re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_"))


def main() -> int:
    if not (SRC / "data.yaml").exists():
        sys.exit(f"{SRC} not found; see python -m training.import_dental --help")
    from ultralytics import SAM

    from training.autolabel import InstrumentFinder

    sam, device = SAM("mobile_sam.pt"), best_device()
    finder = InstrumentFinder()
    stats = {"kept": 0, "rescued": 0, "dropped": 0}
    src_names = yaml.safe_load((SRC / "data.yaml").read_text())["names"]
    names = sorted({our_name(n) for n in src_names})
    idx = {n: i for i, n in enumerate(names)}
    out = DATASETS / "dental"
    if out.exists():
        shutil.rmtree(out)
    for split, src_split in (("train", "train"), ("val", "valid"), ("test", "test")):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        imgs = sorted((SRC / src_split / "images").glob("*.jpg"))
        for k, img_path in enumerate(imgs):
            lab = SRC / src_split / "labels" / (img_path.stem + ".txt")
            if not lab.exists():
                continue
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            rows = [r.split() for r in lab.read_text().splitlines() if r.strip()]
            boxes, classes, broken = [], [], False
            for r in rows:
                pts = np.array(r[1:], float).reshape(-1, 2) * [w, h]
                broken |= is_broken(pts)
                boxes.append([*pts.min(axis=0).tolist(), *pts.max(axis=0).tolist()])
                classes.append(our_name(src_names[int(r[0])]))
            if not boxes:
                continue
            polys: list = []
            if not broken:
                res = sam(img, bboxes=boxes, device=device, verbose=False)[0]
                if res.masks is not None:
                    polys = [mask_to_poly(m > 0.5) for m in res.masks.data.cpu().numpy()]
                    stats["kept"] += 1
            elif len(rows) == 1:  # the class is right, only the shape is broken: let the finder outline it
                found = finder(img)
                if found:
                    polys = [max(found, key=lambda pc: pc[1])[0]]
                    stats["rescued"] += 1
            if not polys:
                stats["dropped"] += 1
                continue
            lines = []
            for cls, poly in zip(classes, polys):
                if poly:
                    lines.append(f"{idx[cls]} " + " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in poly))
            if lines:
                shutil.copyfile(img_path, out / "images" / split / img_path.name)
                (out / "labels" / split / (img_path.stem + ".txt")).write_text("\n".join(lines))
            if k % 300 == 0:
                print(f"  {split}: {k}/{len(imgs)}", flush=True)
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(names)),
        "source": "Annotated Dental Instrument Dataset (CC BY 4.0), data.mendeley.com/datasets/mh6zpc7y9g; "
                  "outlines by MobileSAM"}, sort_keys=False))
    print(f"Saved {out} ({len(names)} classes). Images: {stats['kept']} kept, {stats['rescued']} rescued "
          f"(broken label, outline from the finder), {stats['dropped']} dropped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
