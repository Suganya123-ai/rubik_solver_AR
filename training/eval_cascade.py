"""Does the look-alike classifier help? Detector alone vs detector + classifier, on held-out test photos.

    python -m training.eval_cascade --det weights/public_v2.pt --cls weights/fine_cls.pt --data public_v2
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from app.device import best_device
from app.identify.fine import FineClassifier, decide
from app.state import Detection
from training.common import DATASETS
from training.eval import iou, read_gt

PAIRS = [("bonney_forceps_toothed", "bonney_forceps_non_toothed"), ("scalpel_handle_3", "scalpel_handle_4"),
         ("mayo_scissors", "metzenbaum_scissors"), ("crile_hemostat", "needle_holder"),
         ("straight_artery_forceps", "needle_holder"), ("gillies_forceps_toothed", "bonney_forceps_toothed"),
         ("dissecting_forceps_toothed", "dissecting_forceps_non_toothed"), ("mosquito_hemostat", "kelly_hemostat")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--det", default="weights/public_v2.pt")
    ap.add_argument("--cls", default="weights/fine_cls.pt")
    ap.add_argument("--data", default="public_v2")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    from ultralytics import YOLO

    data = yaml.safe_load((DATASETS / a.data / "data.yaml").read_text())
    names = {int(k): v for k, v in data["names"].items()}
    det_model, fine, device = YOLO(a.det), FineClassifier(a.cls), best_device()
    img_dir = Path(data["path"]) / data["test"]
    lbl_dir = Path(str(img_dir).replace("/images/", "/labels/"))
    conf = {"detector": Counter(), "cascade": Counter()}
    n = 0
    for img_path in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt = read_gt(lbl_dir / (img_path.stem + ".txt"), w, h, names)
        r = det_model.predict(img, imgsz=a.imgsz, conf=0.35, device=device, verbose=False, retina_masks=True)[0]
        dets = []
        if r.masks is not None:
            for m, c, s, b in zip(r.masks.data.cpu().numpy(), r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                  r.boxes.xyxy.tolist()):
                dets.append(Detection(0, names[int(c)], float(s), tuple(int(v) for v in b), m > 0.5))
        fine_out = fine.classify(fine.crops(img, dets))
        for g_cls, g_mask in gt:
            best, j = max(((iou(g_mask, d.mask), k) for k, d in enumerate(dets)), default=(0, None))
            if j is None or best < 0.5:
                continue  # missed by the detector: the classifier can't help, same in both columns
            n += 1
            d = dets[j]
            conf["detector"][(g_cls, d.class_name)] += 1
            final, _ = decide(d.class_name, d.confidence, *fine_out[j], fine.family)
            conf["cascade"][(g_cls, final)] += 1
    print(f"{n} detected test instruments")
    for k, c in conf.items():
        right = sum(v for (t, p), v in c.items() if t == p)
        print(f"  {k:9}: named correctly {right}/{n} = {right / max(n, 1):.1%}")
    print("\nLook-alike pair mix-ups (detector -> cascade):")
    for x, y in PAIRS:
        tot = sum(v for (t, _), v in conf["detector"].items() if t in (x, y))
        d, c = (conf[k][(x, y)] + conf[k][(y, x)] for k in ("detector", "cascade"))
        print(f"  {x} / {y}: {d} -> {c} of {tot}")
    changed = Counter()
    for (t, p), v in conf["cascade"].items():
        changed[(t, p)] += v
    for (t, p), v in conf["detector"].items():
        changed[(t, p)] -= v
    print("\nWhere the cascade changed the outcome (truth -> name: change in count):")
    for (t, p), v in sorted(changed.items(), key=lambda kv: -abs(kv[1])):
        if v:
            print(f"  {t} -> {p}: {v:+d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
