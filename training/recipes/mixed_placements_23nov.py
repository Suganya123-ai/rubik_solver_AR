"""Group detections in the mixed session into placements (same spot, same size) and render one top-down crop each."""
import sys, pickle; sys.path.insert(0, ".")
import cv2, numpy as np
from collections import Counter
from ultralytics import YOLO
from app.config import load_trays
from app.tray_finder import MatMatcher
from training.common import sessions, frames
tray = load_trays()["basic_general_surgery"]; mm = MatMatcher(tray); tw, th = tray.size_mm
model = YOLO("weights/paper_v2.pt")
import os; meta = [m for m in sessions() if m.session == os.environ["SESSION"]][0]
PX = 3.0
dets, cl = [], []  # det: frame, mask, conf, name, center, L, W
for fi, p in enumerate(frames(meta.session)):
    img = cv2.imread(str(p)); q = mm.find(img)
    if q is None: continue
    Hm = cv2.getPerspectiveTransform(np.float32([[0,0],[tw,0],[tw,th],[0,th]]), q); Hi = np.linalg.inv(Hm)
    r = model.predict(img, imgsz=1024, conf=0.25, verbose=False, retina_masks=True)[0]
    kept = []
    for k in np.argsort(-r.boxes.conf.cpu().numpy()):
        m = (r.masks.data[k].cpu().numpy() > 0.5)
        if m.sum() < 300: continue
        if any((m & o).sum() / min(m.sum(), o.sum()) > 0.5 for o in kept): continue  # duplicate outline
        kept.append(m)
        ys, xs = np.nonzero(m)
        pts = cv2.perspectiveTransform(np.float32(np.column_stack([xs, ys]))[:, None], Hi).reshape(-1, 2)
        inside = ((pts[:,0] > -5) & (pts[:,0] < tw+5) & (pts[:,1] > -5) & (pts[:,1] < th+5)).mean()
        (cx, cy), (w, h), a = cv2.minAreaRect(pts.astype(np.float32))
        d = dict(frame=str(p), fi=fi, k=int(k), conf=float(r.boxes.conf[k]), name=r.names[int(r.boxes.cls[k])],
                 c=np.array([cx, cy]), L=max(w, h), W=min(w, h), inside=inside, idx=len(dets))
        # placement: same spot and size as an existing one
        best = None
        for c in cl:
            if np.linalg.norm(c["c"] - d["c"]) < 12 and abs(c["L"] / d["L"] - 1) < 0.1 and abs(c["W"] / max(d["W"],1) - 1) < 0.25:
                best = c; break
        if inside < 0.9: best = None; d["offmat"] = True
        if best is None:
            best = dict(id=len(cl), c=d["c"], L=d["L"], W=d["W"], members=[]); cl.append(best)
        best["members"].append(d)
        if d["conf"] > max(x["conf"] for x in best["members"][:-1] or [d]) or len(best["members"]) == 1:
            best["warp"] = cv2.warpPerspective(img, np.array([[PX,0,0],[0,PX,0],[0,0,1]]) @ Hi, (int(tw*PX), int(th*PX)))
            best["bestd"] = d
    print(fi, len(kept), flush=True) if fi % 30 == 0 else None
big = [c for c in cl if len(c["members"]) >= 3 and not c["bestd"].get("offmat")]
print(len(cl), "placements,", len(big), "with >=3 frames and on the mat")
tiles = []
for c in big:
    d = c["bestd"]; x, y = d["c"] * PX; r = int(max(d["L"], 60) * PX / 2 + 15)
    W = cv2.copyMakeBorder(c["warp"], r, r, r, r, cv2.BORDER_CONSTANT)
    t = cv2.resize(W[int(y):int(y)+2*r, int(x):int(x)+2*r], (260, 260))
    votes = Counter(m["name"] for m in c["members"]).most_common(1)[0][0]
    t = cv2.copyMakeBorder(t, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255,255,255))
    cv2.putText(t, f"#{c['id']} {d['L']:.0f}x{d['W']:.0f}mm n={len(c['members'])}", (4, 18), 0, 0.55, (0,0,200), 2)
    cv2.putText(t, f"@({d['c'][0]:.0f},{d['c'][1]:.0f}) {votes[:14]}", (4, 38), 0, 0.5, (0,0,0), 1)
    tiles.append(t)
while len(tiles) % 6: tiles.append(np.full_like(tiles[0], 255))
rows = [np.hstack(tiles[i:i+6]) for i in range(0, len(tiles), 6)]
for j in range(0, len(rows), 4): cv2.imwrite(f"{sys.argv[1]}_{j//4}.jpg", np.vstack(rows[j:j+4]))
pickle.dump([{k: v for k, v in c.items() if k != "warp"} for c in cl], open(sys.argv[1] + ".pkl", "wb"))
