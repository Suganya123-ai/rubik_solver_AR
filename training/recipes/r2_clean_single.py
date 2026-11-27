"""Remove static clutter (same off-mat spot in >25% of frames) and outlines far too long for the clip's tool."""
import sys; sys.path.insert(0, ".")
import cv2, numpy as np
from app.config import load_trays
from app.tray_finder import MatMatcher
from training.common import frames, load_label, save_label
tray = load_trays()["basic_general_surgery"]; mm = MatMatcher(tray); tw, th = tray.size_mm
dst = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
MAXLEN = {"crile_hemostat": 165, "mosquito_hemostat": 150, "metzenbaum_scissors": 170, "minnesota_retractor": 185}
for sess in sys.argv[1:]:
    cls = next(c for c in MAXLEN if c in sess)
    items = []  # (frame, idx, centroid, length_mm or None, on_mat)
    fl = frames(sess); labs = {p: load_label(sess, p) for p in fl}
    for p in fl:
        lab = labs[p]
        if not lab or not lab["instances"]: continue
        q = mm.find(cv2.imread(str(p)))
        H = cv2.getPerspectiveTransform(q.astype(np.float32), dst) if q is not None else None
        for k, i in enumerate(lab["instances"]):
            pts = np.array(i["poly"], np.float32); c = pts.mean(0); L = None; on = False
            if H is not None:
                mp = cv2.perspectiveTransform(pts[None], H)[0]; cm = mp.mean(0)
                on = 0 < cm[0] < tw and 0 < cm[1] < th
                (_, _), (a, b), _ = cv2.minAreaRect(mp); L = max(a, b)
            items.append((p, k, c, L, on))
    drop = set()
    n = len(fl)
    for p, k, c, L, on in items:
        same = sum(1 for p2, k2, c2, _, _ in items if p2 != p and np.linalg.norm(c2 - c) < 20)
        if not on and same > 0.25 * n: drop.add((p, k))
        if L is not None and on and L > MAXLEN[cls]: drop.add((p, k))
    lost = 0
    for p in fl:
        lab = labs[p]
        if not lab or not lab["instances"]: continue
        keep = [i for k, i in enumerate(lab["instances"]) if (p, k) not in drop]
        if len(keep) != len(lab["instances"]):
            lab["instances"] = keep
            if not keep: lab["status"] = "rejected"; lost += 1
            save_label(sess, p, lab)
    print(f"{sess[16:]:36s} removed {len(drop)} outlines ({lost} frames left with none)")
