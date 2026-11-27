"""Turn the Roboflow Universe exports in data/public/roboflow/ into one YOLO-seg set with sharp outlines.

    python -m training.import_roboflow          # -> data/datasets/roboflow

Sources (all openly licensed; see training/PUBLIC_DATA.md):
  suturing_kit     CC BY 4.0  universe.roboflow.com/practicum-ii-iii/suturing-kit-tools-final-2 (v2)  boxes
  surgical_subset  CC BY 4.0  universe.roboflow.com/surgical-instruments-ryzjp/surgical-subset (v10) polygons
  st_lab           MIT        universe.roboflow.com/st-lab/surgical-tools-yotlv (v2)                   boxes
Not used: ur5 (doedsum24/ur5-tazti) - rendered grey silhouettes, not photos.

Checked by eye first (data/previews/rf_*.jpg):
  - box labels -> MobileSAM outline prompted with the box (polygon labels are kept as they are);
  - a box covering most of the picture is a bad label -> image dropped;
  - an instrument the finder sees that no label covers (an unlabelled instrument) -> image dropped, or
    the model would learn to ignore it;
  - Roboflow's augmented copies (same photo, "<name>_jpg.rf.<hash>") -> one copy per photo is kept;
  - classes that don't say which instrument it is (BP Handle: #3 or #4?) or look mislabelled (st_lab's
    "Curved Needle holder" pictures are curved hemostats) -> images containing them are dropped.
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

SRC = ROOT / "data" / "public" / "roboflow"
DROP = None  # an image with this class is not used
RENAME = {
    "suturing_kit": {"needle_holder_mayo_hegar": "needle_holder", "mosquito_forceps": "mosquito_hemostat",
                     "straight_kelly_forceps": "kelly_hemostat", "curved_kelly_forceps": "kelly_hemostat",
                     "dissecting_forceps_with_teeth": "dissecting_forceps_toothed",
                     "dissecting_forceps_without_teeth": "dissecting_forceps_non_toothed"},
    "surgical_subset": {"adson forceps": "adson_forceps", "edna towel clamp": "towel_clip",
                        "mayo": "needle_holder",  # gold (carbide-jaw) rings, short jaws: Mayo-Hegar
                        "pean": "pean_hemostat"},
    "st_lab": {"BP Handle": DROP, "Curved Needle holder": DROP, "Babcock Tissue Forceps": "babcock_forceps",
               "Curved Mayo Scissors": "mayo_scissors", "Dressing Scissors": "dressing_scissors",
               "Mayo Metzenbum Scissors": "metzenbaum_scissors", "Mayo Needle Holder": "needle_holder",
               "Non-Toothed Dissector": "dissecting_forceps_non_toothed",
               "Toothed Dissector": "dissecting_forceps_toothed",
               "Right-Angled Needle Holder": "right_angle_needle_holder"},
}
SOURCES = {"suturing_kit": "Suturing Kit Tools (CC BY 4.0, practicum-ii-iii)",
           "surgical_subset": "surgical-subset (CC BY 4.0, surgical-instruments-ryzjp)",
           "st_lab": "Surgical Tools (MIT, st-lab)"}
FULL_FRAME = 0.8  # a box covering more than this share of the picture is a bad label
UNLABELLED_CONF = 0.35  # finder confidence for "there is an instrument here"


def our_name(src: str, name: str) -> str | None:
    if name in RENAME[src]:
        return RENAME[src][name]
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    from ultralytics import SAM

    from training.autolabel import InstrumentFinder

    sam, device = SAM("mobile_sam.pt"), best_device()
    finder = InstrumentFinder()
    rows_out: dict[str, list[tuple[str, str, object, list[str]]]] = {}  # split -> (src, name, img, lines)
    names: set[str] = set()
    stats = {k: 0 for k in ("kept", "augmented_copy", "ambiguous_class", "full_frame_box", "unlabelled_tool",
                            "no_outline")}
    for src in RENAME:
        meta = yaml.safe_load((SRC / src / "data.yaml").read_text())
        src_names = meta["names"]
        for split, src_split in (("train", "train"), ("val", "valid"), ("test", "test")):
            img_dir = SRC / src / src_split / "images"
            if not img_dir.exists():
                continue
            seen: set[str] = set()
            imgs = sorted(img_dir.glob("*.jpg"))
            for k, img_path in enumerate(imgs):
                if k % 200 == 0:
                    print(f"  {src} {split}: {k}/{len(imgs)}  {stats}", flush=True)
                base = re.sub(r"\.rf\..*$", "", img_path.stem)
                if base in seen:
                    stats["augmented_copy"] += 1
                    continue
                lab = SRC / src / src_split / "labels" / (img_path.stem + ".txt")
                rows = [r.split() for r in lab.read_text().splitlines() if r.strip()] if lab.exists() else []
                if not rows:
                    continue
                img = cv2.imread(str(img_path))
                h, w = img.shape[:2]
                classes, boxes, polys = [], [], []
                bad = None
                for r in rows:
                    cls = our_name(src, src_names[int(r[0])])
                    if cls is None:
                        bad = "ambiguous_class"
                        break
                    v = np.array(r[1:], float)
                    if len(v) == 4:  # box: cx cy w h
                        cx, cy, bw, bh = v * [w, h, w, h]
                        box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
                        poly = None
                    else:
                        pts = v.reshape(-1, 2) * [w, h]
                        box = [*pts.min(axis=0).tolist(), *pts.max(axis=0).tolist()]
                        poly = pts.tolist()
                    if (box[2] - box[0]) * (box[3] - box[1]) > FULL_FRAME * w * h:
                        bad = "full_frame_box"
                        break
                    classes.append(cls)
                    boxes.append(box)
                    polys.append(poly)
                if bad is None:
                    for fpoly, conf in finder(img):
                        if conf < UNLABELLED_CONF:
                            continue
                        fp = np.array(fpoly)
                        fbox = [*fp.min(axis=0).tolist(), *fp.max(axis=0).tolist()]
                        small = (fbox[2] - fbox[0]) * (fbox[3] - fbox[1]) < 0.002 * w * h
                        if not small and max(box_iou(fbox, b) for b in boxes) < 0.2:
                            bad = "unlabelled_tool"
                            break
                if bad:
                    stats[bad] += 1
                    continue
                need = [i for i, p in enumerate(polys) if p is None]
                if need:
                    res = sam(img, bboxes=[boxes[i] for i in need], device=device, verbose=False)[0]
                    masks = res.masks.data.cpu().numpy() if res.masks is not None else []
                    for i, m in zip(need, masks):
                        polys[i] = mask_to_poly(m > 0.5)
                if any(not p for p in polys):
                    stats["no_outline"] += 1
                    continue
                seen.add(base)
                names.update(classes)
                lines = [(c, " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in p)) for c, p in zip(classes, polys)]
                rows_out.setdefault(split, []).append((src, img_path, lines))
                stats["kept"] += 1
    out = DATASETS / "roboflow"
    if out.exists():
        shutil.rmtree(out)
    idx = {n: i for i, n in enumerate(sorted(names))}
    for split, items in rows_out.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for src, img_path, lines in items:
            stem = f"{src}_{img_path.stem}"
            shutil.copyfile(img_path, out / "images" / split / f"{stem}.jpg")
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(f"{idx[c]} {p}" for c, p in lines))
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(sorted(names))),
        "source": "Roboflow Universe: " + "; ".join(SOURCES.values()) + "; box outlines by MobileSAM"},
        sort_keys=False))
    print(f"Saved {out} ({len(names)} classes): {stats}")
    for split, items in rows_out.items():
        print(f"  {split}: {len(items)} images")
    return 0


if __name__ == "__main__":
    sys.exit(main())
