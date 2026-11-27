"""Single-tool clips hold one instrument type only: outlines the model finds there that are not labelled yet
get the clip's class (adds hand-held and missed frames)."""
import sys, json; sys.path.insert(0, ".")
import cv2, numpy as np
from ultralytics import YOLO
from training.common import sessions, frames, load_label, save_label, mask_to_poly, poly_to_mask
model = YOLO(sys.argv[1])
tot_new = tot_rev = 0
for meta in sessions("single"):
    cls = meta.classes[0]; new = rev = 0
    for p in frames(meta.session):
        lab = load_label(meta.session, p) or {"status": "auto", "instances": []}
        lab["instances"] = [i for i in lab["instances"] if i.get("src") != "v3"]  # idempotent
        img = cv2.imread(str(p)); h, w = img.shape[:2]
        have = np.zeros((h, w), bool)
        for i in lab["instances"]: have |= poly_to_mask(i["poly"], (h, w)).astype(bool)
        r = model.predict(img, imgsz=1024, conf=0.5, verbose=False, retina_masks=True)[0]
        added = 0
        for k in range(len(r.boxes)):
            m = r.masks.data[k].cpu().numpy() > 0.5
            if m.shape != (h, w): m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if m.sum() < 800 or (m & have).sum() > 0.3 * m.sum(): continue
            poly = mask_to_poly(m)
            if poly:
                lab["instances"].append({"cls": cls, "poly": poly, "src": "v3", "score": round(float(r.boxes.conf[k]), 3)})
                have |= m; added += 1
        if added:
            new += added
            if lab.get("status") != "reviewed": lab["status"] = "reviewed"; rev += 1
        save_label(meta.session, p, lab)
    print(f"{meta.session[16:]:40s} +{new:3d} outlines, {rev:3d} frames newly usable", flush=True)
    tot_new += new; tot_rev += rev
print("total", tot_new, "outlines,", tot_rev, "frames")
