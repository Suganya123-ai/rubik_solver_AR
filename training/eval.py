"""Measure accuracy on the held-out test sessions (real frames only).

    python -m training.eval --weights weights/v1.pt --data v1

Reports: mask/box mAP, per-class precision & recall, the confusion matrix (which instrument is
mistaken for which, plus missed and false detections), and the look-alike pairs from the brief.
Writes runs/eval/<weights>/report.md and report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from app.config import ROOT
from app.device import best_device
from training.common import DATASETS

LOOK_ALIKES = [("kelly_hemostat", "mosquito_hemostat"), ("mosquito_hemostat", "needle_holder"),
               ("kelly_hemostat", "needle_holder"), ("mayo_scissors", "metzenbaum_scissors")]
MISSED, FALSE = "(missed)", "(false detection)"


def read_gt(txt: Path, w: int, h: int, names: dict[int, str]) -> list[tuple[str, np.ndarray]]:
    out = []
    for line in txt.read_text().splitlines() if txt.exists() else []:
        v = line.split()
        pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).round().astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        out.append((names[int(v[0])], m.astype(bool)))
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    return float(inter / max(np.logical_or(a, b).sum(), 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--data", default="v1")
    ap.add_argument("--split", default="test", help="test (real held-out) or val")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5, help="mask overlap needed to count as the same instrument")
    a = ap.parse_args()

    from ultralytics import YOLO

    data_yaml = DATASETS / a.data / "data.yaml"
    data = yaml.safe_load(data_yaml.read_text())
    if a.split not in data:
        sys.exit(f"Dataset {a.data} has no '{a.split}' split (record a --kind test session).")
    names = {int(k): v for k, v in data["names"].items()}
    model = YOLO(a.weights)
    device = best_device()
    run_name = f"{Path(a.weights).stem}_on_{a.data}"
    m = None  # Ultralytics' mAP compares class numbers: only meaningful when model and dataset list the same classes
    if dict(model.names) == names:
        m = model.val(data=str(data_yaml), split=a.split, imgsz=a.imgsz, device=device, plots=True,
                      project=str(ROOT / "runs" / "eval"), name=run_name, exist_ok=True, verbose=False)

    conf: Counter = Counter()  # (truth, predicted)
    img_dir = Path(data["path"]) / data[a.split]
    lbl_dir = Path(str(img_dir).replace("/images/", "/labels/"))
    for img_path in sorted(img_dir.glob("*.jpg")):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt = read_gt(lbl_dir / (img_path.stem + ".txt"), w, h, names)
        r = model.predict(img, imgsz=a.imgsz, conf=a.conf, device=device, verbose=False, retina_masks=True)[0]
        preds = []
        if r.masks is not None:
            preds = [(model.names[int(c)], mk > 0.5) for mk, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.tolist())]
        used = set()
        for g_cls, g_mask in gt:
            best, best_j = 0.0, None
            for j, (_, p_mask) in enumerate(preds):
                if j not in used:
                    v = iou(g_mask, p_mask)
                    if v > best:
                        best, best_j = v, j
            if best_j is not None and best >= a.iou:
                used.add(best_j)
                conf[(g_cls, preds[best_j][0])] += 1
            else:
                conf[(g_cls, MISSED)] += 1
        for j, (p_cls, _) in enumerate(preds):
            if j not in used:
                conf[(FALSE, p_cls)] += 1

    classes = [n for n in names.values() if any(n in k for k in conf)]
    rows = []
    for c in classes:
        tp = conf[(c, c)]
        n_true = sum(v for (t, _), v in conf.items() if t == c)
        n_pred = sum(v for (_, p), v in conf.items() if p == c)
        rows.append({"class": c, "instances": n_true, "precision": round(tp / n_pred, 3) if n_pred else None,
                     "recall": round(tp / n_true, 3) if n_true else None})
    total_true = sum(v for (t, _), v in conf.items() if t != FALSE)
    correct = sum(conf[(c, c)] for c in classes)
    pairs = [{"pair": f"{x} / {y}", "confused": conf[(x, y)] + conf[(y, x)],
              "of": sum(v for (t, _), v in conf.items() if t in (x, y))} for x, y in LOOK_ALIKES]
    report = {"weights": a.weights, "data": a.data, "split": a.split,
              "mask_mAP50": round(m.seg.map50, 4) if m else None,
              "mask_mAP50_95": round(m.seg.map, 4) if m else None, "box_mAP50": round(m.box.map50, 4) if m else None,
              "instance_accuracy": round(correct / total_true, 4) if total_true else None,
              "per_class": rows, "look_alikes": pairs,
              "confusion": [{"truth": t, "predicted": p, "count": v} for (t, p), v in sorted(conf.items())]}

    out = ROOT / "runs" / "eval" / run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    md = [f"# Evaluation: {a.weights} on {a.data} {a.split}", "",
          f"- Instruments found with the right name: **{report['instance_accuracy']:.1%}** of {total_true}"
          if total_true else "- No ground-truth instruments", f"- Mask mAP50: {report['mask_mAP50']}, "
          f"mAP50-95: {report['mask_mAP50_95']}", "", "| Instrument | n | Precision | Recall |", "|---|---|---|---|"]
    md += [f"| {r['class']} | {r['instances']} | {r['precision']} | {r['recall']} |" for r in rows]
    md += ["", "| Look-alike pair | Confused | Of |", "|---|---|---|"]
    md += [f"| {p['pair']} | {p['confused']} | {p['of']} |" for p in pairs]
    md += ["", "Confusion (truth → predicted, mistakes only):", ""]
    md += [f"- {t} → {p}: {v}" for (t, p), v in sorted(conf.items(), key=lambda kv: -kv[1]) if t != p]
    (out / "report.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nSaved {out / 'report.md'} (+ Ultralytics plots incl. confusion_matrix.png)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
