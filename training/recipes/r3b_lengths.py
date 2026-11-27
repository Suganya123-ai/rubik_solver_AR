"""Outline quality without model-drawn references: measured length (mm, via the mat homography) vs the printed length."""
import sys, glob; sys.path.insert(0, ".")
import cv2, numpy as np, yaml
from ultralytics import YOLO
from app.config import load_trays
from app.tray_finder import MatMatcher
tray = load_trays()["basic_general_surgery"]; mm = MatMatcher(tray); tw, th = tray.size_mm
dst = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
imgs = sorted(glob.glob("data/datasets/fresh_test/images/val/*")) + sorted(glob.glob("data/datasets/paper_v3/images/val/*"))
Hs = {}
for p in imgs:
    q = mm.find(cv2.imread(p)); Hs[p] = cv2.getPerspectiveTransform(q.astype(np.float32), dst) if q is not None else None
imgs = [p for p in imgs if Hs[p] is not None]
print(len(imgs), "frames with the mat found")
nom = {}
for w in sys.argv[1:]:
    m = YOLO(w); errs = []
    for p in imgs:
        r = m.predict(p, imgsz=1024, conf=0.4, verbose=False, retina_masks=True)[0]
        for k in range(len(r.boxes)):
            name = r.names[int(r.boxes.cls[k])]
            if name not in nom:
                try: nom[name] = float(yaml.safe_load(open(f"config/instruments/{name}.yaml"))["length_mm"])
                except Exception: nom[name] = None
            if not nom[name]: continue
            msk = r.masks.data[k].cpu().numpy().astype(np.uint8)
            cs, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs: continue
            c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
            if c[:, 0].min() < 3 or c[:, 1].min() < 3 or c[:, 0].max() > msk.shape[1] - 4 or c[:, 1].max() > msk.shape[0] - 4: continue
            mp = cv2.perspectiveTransform(c[None], Hs[p])[0]; ctr = mp.mean(0)
            if not (0 < ctr[0] < tw and 0 < ctr[1] < th): continue
            (_, _), (a, b), _ = cv2.minAreaRect(mp); errs.append(max(a, b) - nom[name])
    e = np.array(errs); ae = np.abs(e)
    print(f"{w:30s} n={len(e):4d}  median |err| {np.median(ae):5.1f} mm  mean err {e.mean():+6.1f}  within 10mm {np.mean(ae <= 10):.0%}  within 20mm {np.mean(ae <= 20):.0%}", flush=True)
