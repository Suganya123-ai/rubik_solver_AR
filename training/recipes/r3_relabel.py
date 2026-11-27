"""Round 3: with the best model so far, add outlines it now finds in ALL single-tool clips (the clip's class is
certain). Filters: tiny bits at the picture edge, and outlines far longer than the tool (hand merged in)."""
import sys, json; sys.path.insert(0, ".")
import cv2, numpy as np, yaml
from ultralytics import YOLO
from app.config import load_trays
from app.tray_finder import MatMatcher
from training.common import sessions, frames, load_label, save_label, mask_to_poly, poly_to_mask
model = YOLO(sys.argv[1])
tray = load_trays()["basic_general_surgery"]; mm = MatMatcher(tray); tw, th = tray.size_mm
dst = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
tot_new = tot_rev = 0
for meta in sessions("single"):
    cls = meta.classes[0]
    nominal = float(yaml.safe_load(open(f"config/instruments/{cls}.yaml")).get("length_mm", 150))
    new = rev = cut = 0
    for p in frames(meta.session):
        lab = load_label(meta.session, p) or {"status": "auto", "instances": []}
        lab["instances"] = [i for i in lab["instances"] if i.get("src") != "r3"]  # idempotent
        img = cv2.imread(str(p)); h, w = img.shape[:2]
        have = np.zeros((h, w), bool)
        for i in lab["instances"]: have |= poly_to_mask(i["poly"], (h, w)).astype(bool)
        r = model.predict(img, imgsz=1024, conf=0.5, verbose=False, retina_masks=True)[0]
        H = None; added = 0
        for k in range(len(r.boxes)):
            m = r.masks.data[k].cpu().numpy() > 0.5
            if m.shape != (h, w): m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if m.sum() < 800 or (m & have).sum() > 0.3 * m.sum(): continue
            poly = mask_to_poly(m)
            if not poly: continue
            pts = np.array(poly, np.float32)
            edge = pts[:, 0].min() < 3 or pts[:, 1].min() < 3 or pts[:, 0].max() > w - 4 or pts[:, 1].max() > h - 4
            if edge and cv2.contourArea(pts) < 6000: cut += 1; continue
            if H is None:
                q = mm.find(img); H = cv2.getPerspectiveTransform(q.astype(np.float32), dst) if q is not None else False
            if H is not False:
                mp = cv2.perspectiveTransform(pts[None], H)[0]; c = mp.mean(0)
                if 0 < c[0] < tw and 0 < c[1] < th:
                    (_, _), (a, b), _ = cv2.minAreaRect(mp)
                    if max(a, b) > 1.3 * nominal: cut += 1; continue
            lab["instances"].append({"cls": cls, "poly": poly, "src": "r3", "score": round(float(r.boxes.conf[k]), 3)})
            have |= m; added += 1
        if added:
            new += added
            if lab.get("status") != "reviewed": lab["status"] = "reviewed"; rev += 1
        save_label(meta.session, p, lab)
    print(f"{meta.session[16:]:40s} +{new:3d} outlines, {rev:3d} frames newly usable, {cut} rejected", flush=True)
    tot_new += new; tot_rev += rev
print("total", tot_new, "outlines,", tot_rev, "frames")
