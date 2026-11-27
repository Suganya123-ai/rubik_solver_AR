"""Propose instrument outlines for captured frames, so review is mostly pressing Accept.

    python -m training.autolabel                       # every session that has no labels yet
    python -m training.autolabel --session <name>      # one session (re-run with --overwrite)
    python -m training.autolabel --model weights/best.pt   # mixed/test sessions: use a trained model
    python -m training.autolabel --propose yoloe       # force the zero-shot instrument finder

How outlines are found (--propose auto: single sessions use the empty mat, mixed/test use YOLOE):
  * YOLOE zero-shot "instrument finder" (prompts like "metal tool"; on HOSPI-Tools it found 99% of
    instruments) + MobileSAM for a sharp outline. Handles overlaps and hands. Class = "unknown":
    you name each outline in the review tool (number keys).
  * against the empty mat: each frame is compared with the `empty` session recorded with the same
    camera + lighting (median background), then cleaned up. Skin-coloured pixels (hands) are removed.
  * with --model: a trained YOLO-seg model proposes outlines *and* classes (the pseudo-label loop).
Classes: `single` sessions get their one class automatically; others get the model's guess or "unknown".
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from training.common import SessionMeta, frames, label_path, mask_to_poly, save_label, sessions

UNKNOWN = "unknown"
FINDER_PROMPTS = ["scissors", "tweezers", "knife", "pliers", "tool", "metal tool"]


class InstrumentFinder:
    """Class-agnostic: YOLOE text prompts find instruments, MobileSAM outlines each box."""

    def __init__(self, conf: float = 0.1):
        from ultralytics import SAM, YOLOE

        from app.device import best_device
        self.device, self.conf = best_device(), conf
        self.yoloe = YOLOE("yoloe-26s-seg.pt")
        self.yoloe.set_classes(FINDER_PROMPTS)
        self.sam = SAM("mobile_sam.pt")

    def __call__(self, img: np.ndarray) -> list[tuple[list[list[float]], float]]:
        r = self.yoloe.predict(img, conf=self.conf, device=self.device, agnostic_nms=True, verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return []
        boxes = r.boxes.xyxy.cpu().numpy().tolist()
        s = self.sam(img, bboxes=boxes, device=self.device, verbose=False)[0]
        out = []
        for m, conf in zip(s.masks.data.cpu().numpy() if s.masks is not None else [], r.boxes.conf.tolist()):
            poly = mask_to_poly(m > 0.5)
            if poly:
                out.append((poly, float(conf)))
        return out


def background_for(meta: SessionMeta) -> np.ndarray | None:
    """Median of the matching empty session's frames (same camera, then same lighting, newest first)."""
    empties = [m for m in sessions("empty") if m.camera == meta.camera and m.frame_size == meta.frame_size]
    empties.sort(key=lambda m: (m.lighting == meta.lighting, m.created), reverse=True)
    for m in empties:
        imgs = [cv2.imread(str(p)) for p in frames(m.session)[:25]]
        imgs = [i for i in imgs if i is not None]
        if imgs:
            return np.median(np.stack(imgs), axis=0).astype(np.uint8)
    return None


def foreground_masks(frame: np.ndarray, bg: np.ndarray, thresh: float = 22.0,
                     min_area_frac: float = 0.0006, lightness: float = 0.45) -> list[np.ndarray]:
    """Instrument masks = pixels that differ from the empty mat, split into connected parts."""
    f = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(cv2.GaussianBlur(bg, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    d = np.abs(f - b)
    # lightness counts less than colour: shadows mostly change lightness, steel on a coloured mat changes colour.
    # Grey 3D prints on the white parts of the mat differ mostly in lightness: raise `lightness` for them (~0.8)
    diff = np.sqrt((lightness * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    fg = (diff > thresh).astype(np.uint8)
    # also catch bright highlights and very dark parts that the colour test can miss
    fg |= (np.abs(f[..., 0] - b[..., 0]) > 3 * thresh).astype(np.uint8)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, (0, 48, 60), (25, 200, 255)) > 0
    fg[skin] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    min_area = min_area_frac * fg.size
    return [lab == i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]


def label_session(meta: SessionMeta, model=None, overwrite: bool = False, thresh: float = 22.0,
                  finder: "InstrumentFinder | None" = None, lightness: float = 0.45) -> tuple[int, int]:
    bg = None if model is not None or finder is not None else background_for(meta)
    if model is None and finder is None and bg is None:
        print(f"  {meta.session}: no matching empty session (record one with --kind empty) - skipped")
        return 0, 0
    cls = meta.classes[0] if meta.kind == "single" and meta.classes else None
    done = instances = 0
    for path in frames(meta.session):
        if label_path(meta.session, path).exists() and not overwrite:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        insts = []
        if model is not None:
            r = model.predict(img, imgsz=1280, conf=0.25, verbose=False, retina_masks=True)[0]
            if r.masks is not None:
                for m, c, s in zip(r.masks.data.cpu().numpy(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    poly = mask_to_poly(m > 0.5)
                    if poly:
                        insts.append({"cls": cls or r.names[int(c)], "poly": poly, "src": "model",
                                      "score": round(float(s), 3)})
        elif finder is not None:
            for poly, score in finder(img):
                insts.append({"cls": cls or UNKNOWN, "poly": poly, "src": "finder", "score": round(score, 3)})
        else:
            for m in foreground_masks(img, bg, thresh, lightness=lightness):
                poly = mask_to_poly(m)
                if poly:
                    insts.append({"cls": cls or UNKNOWN, "poly": poly, "src": "auto"})
        save_label(meta.session, path, {"status": "auto", "instances": insts})
        done += 1
        instances += len(insts)
    return done, instances


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session")
    ap.add_argument("--model", help="YOLO-seg weights for model-based proposals")
    ap.add_argument("--overwrite", action="store_true", help="replace existing labels (incl. reviewed ones!)")
    ap.add_argument("--thresh", type=float, default=22.0, help="colour difference vs the empty mat")
    ap.add_argument("--lightness", type=float, default=0.45,
                    help="weight of brightness changes vs colour changes (0.45 paper kit; ~0.8 for grey 3D prints)")
    ap.add_argument("--propose", choices=("auto", "mat", "yoloe"), default="auto",
                    help="auto: empty-mat comparison for single sessions, YOLOE finder for mixed/test")
    a = ap.parse_args()
    model = None
    if a.model:
        from ultralytics import YOLO
        model = YOLO(a.model)
    todo = [SessionMeta.load(a.session)] if a.session else [m for m in sessions() if m.kind != "empty"]
    if not todo:
        print("No sessions yet: record some with python -m training.capture")
    finder = None
    for meta in todo:
        use_finder = model is None and (a.propose == "yoloe" or (a.propose == "auto" and meta.kind != "single"))
        if use_finder and finder is None:
            finder = InstrumentFinder()
        n, k = label_session(meta, model, a.overwrite, a.thresh, finder if use_finder else None, a.lightness)
        if n:
            print(f"  {meta.session}: {n} frames, {k} outlines proposed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
