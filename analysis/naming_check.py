"""How many instruments in the fresh test (20 frames of the 24 Nov clip, never trained on) the app's model finds
and names correctly, counted instrument by instrument rather than as mAP.

    python -m analysis.naming_check [--weights weights/X.pt] [--conf 0.4]
    python -m analysis.naming_check --data data/datasets/prints_test     # any test set (training/make_test_set.py)

An instrument counts as found when a predicted mask overlaps its labelled outline with IoU >= 0.5; it is named
right when that prediction's class is the label's class. Extra predictions matching no label are false alarms.
Writes data/paper/naming_check.json (fresh test) or data/paper/naming_check_<test set>.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from app.config import ROOT, load_settings


def poly_mask(line: str, w: int, h: int) -> tuple[int, np.ndarray]:
    v = line.split()
    pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [pts], 1)
    return int(v[0]), m.astype(bool)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--data", default=str(ROOT / "data/datasets/fresh_test"))
    a = ap.parse_args()
    s = load_settings()["detector"]
    weights, conf = a.weights or s["weights"], a.conf or s.get("conf", 0.4)
    from ultralytics import YOLO
    model = YOLO(weights)
    names = model.names
    found = right = total = false_alarms = 0
    confusions = Counter()
    for img_path in sorted(glob.glob(f"{a.data}/images/*/*.jpg")):
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        lab = Path(img_path.replace("/images/", "/labels/")).with_suffix(".txt")
        gts = [poly_mask(l, w, h) for l in lab.read_text().splitlines() if l.strip()]
        r = model.predict(img, imgsz=s.get("imgsz", 1024), conf=conf, retina_masks=True, verbose=False)[0]
        preds = []
        if r.masks is not None:
            for c, m in zip(r.boxes.cls.cpu().numpy().astype(int), r.masks.data.cpu().numpy() > 0.5):
                preds.append((c, m))
        used = set()
        for gc, gm in gts:
            total += 1
            best, best_iou = None, 0.5
            for i, (pc, pm) in enumerate(preds):
                if i in used:
                    continue
                inter = np.logical_and(gm, pm).sum()
                iou = inter / max(1, np.logical_or(gm, pm).sum())
                if iou >= best_iou:
                    best, best_iou = i, iou
            if best is None:
                continue
            used.add(best)
            found += 1
            if preds[best][0] == gc:
                right += 1
            else:
                confusions[f"{names[gc]} -> {names[preds[best][0]]}"] += 1
        false_alarms += len(preds) - len(used)
    res = {"weights": weights, "conf": conf, "instruments": total, "found": found, "named_right": right,
           "false_alarms": false_alarms, "confusions": dict(confusions)}
    print(json.dumps(res, indent=1))
    tag = Path(a.data).name
    out = ROOT / "data" / "paper" / ("naming_check.json" if tag == "fresh_test" else f"naming_check_{tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
