"""Label new single-tool clips: model outlines (any name -> the clip's class) + bright paper on the mat the model
missed (difference from today's empty mat, warped by the mat homography). usage: label_new_single.py weights empty_session sessions..."""
import sys; sys.path.insert(0, ".")
import cv2, numpy as np
from ultralytics import YOLO
from app.config import load_trays
from app.tray_finder import MatMatcher
from training.common import SessionMeta, frames, load_label, save_label, mask_to_poly, poly_to_mask
model = YOLO(sys.argv[1]); empty = sys.argv[2]
mm = MatMatcher(load_trays()["basic_general_surgery"])
bg = np.median(np.stack([cv2.imread(str(p)) for p in frames(empty)]), axis=0).astype(np.uint8)
bq = mm.find(bg); assert bq is not None
import json, pathlib
for sess in sys.argv[3:]:
    cls = json.load(open(f"data/captures/{sess}/meta.json"))["classes"][0]
    nm = nd = nf = 0
    for p in frames(sess):
        img = cv2.imread(str(p)); h, w = img.shape[:2]
        lab = {"status": "auto", "instances": []}
        have = np.zeros((h, w), bool)
        r = model.predict(img, imgsz=1024, conf=0.45, verbose=False, retina_masks=True)[0]
        for k in range(len(r.boxes)):
            m = r.masks.data[k].cpu().numpy() > 0.5
            if m.shape != (h, w): m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if m.sum() < 800 or (m & have).sum() > 0.5 * m.sum(): continue
            poly = mask_to_poly(m)
            if poly:
                lab["instances"].append({"cls": cls, "poly": poly, "src": "v4new",
                                         "pred": r.names[int(r.boxes.cls[k])], "score": round(float(r.boxes.conf[k]), 3)})
                have |= m; nm += 1
        q = mm.find(img)
        if q is not None:
            H = cv2.getPerspectiveTransform(bq.astype(np.float32), q.astype(np.float32))
            wb = cv2.warpPerspective(bg, H, (w, h))
            inside = np.zeros((h, w), np.uint8); cv2.fillPoly(inside, [q.astype(np.int32)], 1)
            inside = cv2.erode(inside, np.ones((15, 15), np.uint8))
            fL = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)[..., 0].astype(np.int16)
            bL = cv2.cvtColor(cv2.GaussianBlur(wb, (5, 5), 0), cv2.COLOR_BGR2LAB)[..., 0].astype(np.int16)
            base = cv2.medianBlur(fL.astype(np.uint8), 101).astype(np.int16)  # local lighting baseline
            fg = (((fL - bL) > 28) & ((fL - base) > 20)).astype(np.uint8) & inside
            skin = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (0, 40, 50), (25, 210, 255))
            fg[cv2.dilate(skin, np.ones((15, 15), np.uint8)) > 0] = 0
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            lines = cv2.dilate(((bL - cv2.medianBlur(bL.astype(np.uint8), 31).astype(np.int16)) > 20).astype(np.uint8),
                               np.ones((13, 13), np.uint8))
            hv = cv2.dilate(have.astype(np.uint8), np.ones((15, 15), np.uint8))
            n, cc, st, _ = cv2.connectedComponentsWithStats(fg, 8)
            for k in range(1, n):
                x, y, bw, bh, a = st[k]
                if a < 500 or max(bw, bh) < 70: continue
                comp = cc == k
                if (hv[comp] > 0).mean() > 0.3 or (lines[comp] > 0).mean() > 0.3: continue
                (_, _), (rw, rh), _ = cv2.minAreaRect(np.column_stack(np.nonzero(comp)[::-1]).astype(np.float32))
                if a / max(rw, rh, 1) < 8: continue
                poly = mask_to_poly(comp)
                if poly:
                    lab["instances"].append({"cls": cls, "poly": poly, "src": "matdiff"}); nd += 1
        if lab["instances"]:
            lab["status"] = "reviewed"; nf += 1
        save_label(sess, p, lab)
    print(f"{sess[16:]:36s} frames labelled {nf:3d}/{len(frames(sess))}  model outlines {nm}  mat-diff outlines {nd}", flush=True)
