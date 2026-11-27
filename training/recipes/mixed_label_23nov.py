"""Label the mixed session from hand-named placements (see pl_*.jpg). A frame is kept only if every tool is named."""
import sys, pickle; sys.path.insert(0, ".")
import cv2, numpy as np
from ultralytics import YOLO
from app.config import load_trays
from app.tray_finder import MatMatcher
from training.common import sessions, frames, save_label, mask_to_poly
NAME = {0: "kelly_hemostat", 2: "kelly_hemostat", 87: "kelly_hemostat",
        1: "needle_holder", 32: "needle_holder", 76: "needle_holder", 105: "needle_holder",
        3: "mayo_scissors", 27: "mayo_scissors", 95: "mayo_scissors",
        10: "metzenbaum_scissors", 25: "metzenbaum_scissors",
        4: "scalpel_handle_3", 5: "adson_forceps", 9: "army_navy_retractor",
        6: "towel_clip", 12: "towel_clip", 16: "towel_clip", 28: "towel_clip", 7: "towel_clip", 13: "towel_clip", 14: "towel_clip", 15: "towel_clip",
        8: "mosquito_hemostat", 11: "mosquito_hemostat", 46: "mosquito_hemostat", 59: "mosquito_hemostat", 77: "mosquito_hemostat"}
cl = pickle.load(open(sys.argv[1], "rb"))
who = {}
for c in cl:
    for m in c["members"]: who[(m["frame"], m["k"])] = c["id"]
tray = load_trays()["basic_general_surgery"]; mm = MatMatcher(tray)
model = YOLO("weights/paper_v2.pt")
import os; meta = [m for m in sessions() if m.session == os.environ["SESSION"]][0]
emp = sessions("empty")[0]
bg = np.median(np.stack([cv2.imread(str(p)) for p in frames(emp.session)]), axis=0).astype(np.uint8); bq = mm.find(bg)
st = dict(kept=0, nomat=0, unnamed=0, missed=0); per = {}
for p in frames(meta.session):
    img = cv2.imread(str(p)); q = mm.find(img)
    if q is None:
        st["nomat"] += 1; save_label(meta.session, p, {"status": "rejected", "instances": []}); continue
    r = model.predict(img, imgsz=1024, conf=0.25, verbose=False, retina_masks=True)[0]
    insts, ok, cover = [], True, np.zeros(img.shape[:2], np.uint8)
    for k in range(len(r.boxes)):
        m = r.masks.data[k].cpu().numpy() > 0.5
        cover |= m.astype(np.uint8)
        pid = who.get((str(p), k))
        if pid is None: continue                      # duplicate outline / tiny
        if pid in NAME:
            poly = mask_to_poly(m)
            if poly: insts.append({"cls": NAME[pid], "poly": poly, "src": "placement", "placement": pid})
        elif float(r.boxes.conf[k]) >= 0.35:
            ok = False; st["unnamed"] += 1; break
    if ok:  # paper on the mat that no outline covers = a tool the model missed
        H = cv2.getPerspectiveTransform(bq, q); wb = cv2.warpPerspective(bg, H, (img.shape[1], img.shape[0]))
        inside = np.zeros(img.shape[:2], np.uint8); cv2.fillPoly(inside, [q.astype(np.int32)], 1)
        inside = cv2.erode(inside, np.ones((15, 15), np.uint8))
        fL = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB)[..., 0].astype(np.int16)
        bL = cv2.cvtColor(cv2.GaussianBlur(wb, (5, 5), 0), cv2.COLOR_BGR2LAB)[..., 0].astype(np.int16)
        diff = fL - bL  # local baseline: overall brightness / glare changes since the empty shot cancel out
        base = cv2.medianBlur(np.clip(diff + 128, 0, 255).astype(np.uint8), 101).astype(np.int16) - 128
        fg = ((diff - base) > 28).astype(np.uint8) & inside
        skin = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (0, 40, 50), (25, 210, 255))
        fg[cv2.dilate(skin, np.ones((15, 15), np.uint8)) > 0] = 0
        fg[cv2.dilate(cover, np.ones((21, 21), np.uint8)) > 0] = 0
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        lines = cv2.dilate(((bL - cv2.medianBlur(bL.astype(np.uint8), 31).astype(np.int16)) > 20).astype(np.uint8), np.ones((13, 13), np.uint8))
        n, cc, s2, _ = cv2.connectedComponentsWithStats(fg, 8)
        for j in range(1, n):
            if s2[j][4] > 800 and (lines[cc == j] > 0).mean() < 0.3: ok = False; st["missed"] += 1; break
    if ok and insts:
        st["kept"] += 1; save_label(meta.session, p, {"status": "reviewed", "instances": insts})
        for i in insts: per[i["cls"]] = per.get(i["cls"], 0) + 1
    else:
        save_label(meta.session, p, {"status": "rejected", "instances": insts})
print(st); print(per)
