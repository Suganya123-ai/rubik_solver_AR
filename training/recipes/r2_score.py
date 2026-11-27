"""Score candidate models on: clean held-back frames (paper_v3 val), degraded copies of them, and the fresh test
(tonight's tray clip, never trained on) clean + motion blur + dark. Pick the best, point the app at it."""
import sys, os, re, glob, shutil; sys.path.insert(0, ".")
import cv2, numpy as np
from pathlib import Path
from ultralytics import YOLO
R = os.environ["ROBUST_DIR"]
rng = np.random.default_rng(0)
def motion(f):
    k = np.zeros((21, 21)); k[10, :] = 1 / 21
    return cv2.filter2D(f, -1, cv2.warpAffine(k, cv2.getRotationMatrix2D((10, 10), 30, 1), (21, 21)))
def blur(f): return cv2.GaussianBlur(f, (0, 0), 3.5)
def dark(f):
    g = np.clip(f.astype(np.float32) * 0.55 + rng.normal(0, 14, f.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 30])[1], 1)
def make(src, name, fn):
    d = f"{R}/{name}"
    if os.path.exists(f"{d}/data.yaml"): return f"{d}/data.yaml"
    os.makedirs(f"{d}/images/val", exist_ok=True)
    shutil.copytree(f"{src}/labels/val", f"{d}/labels/val", dirs_exist_ok=True)
    for p in glob.glob(f"{src}/images/val/*"):
        cv2.imwrite(f"{d}/images/val/{os.path.basename(p)}", fn(cv2.imread(p)) if fn else cv2.imread(p))
    y = open(f"{src}/data.yaml").read(); y = re.sub(r"(?m)^path: .*$", f"path: {d}", y).replace("train: images/train", "train: images/val")
    open(f"{d}/data.yaml", "w").write(y); return f"{d}/data.yaml"
V3, FT = "data/datasets/paper_v3", "data/datasets/fresh_test"
SETS = {"clean": f"{V3}/data.yaml", "blur": make(V3, "v3_blur", blur), "motion": make(V3, "v3_motion", motion),
        "dark": make(V3, "v3_dark", dark), "fresh": f"{FT}/data.yaml", "fresh_motion": make(FT, "ft_motion", motion),
        "fresh_dark": make(FT, "ft_dark", dark)}
cands = [w for w in sys.argv[1:] if Path(w).exists()]
res = {}
for w in cands:
    m = YOLO(w); res[w] = {}
    for k, d in SETS.items():
        r = m.val(data=d, imgsz=1024, batch=4, plots=False, verbose=False)
        res[w][k] = (r.seg.map50, r.seg.map, r.box.map)
    print(w, "  ".join(f"{k} {v[0]:.3f}" for k, v in res[w].items()), flush=True)
    c = res[w]["clean"]; print(f"    {w} clean: mask50 {c[0]:.3f}  mask50-95 {c[1]:.3f}  box50-95 {c[2]:.3f}", flush=True)
print("(mask mAP50 shown; overall score uses mask mAP50-95)")
# Gate (set 24 Nov 04:45, before round 3 results): a model must not find/name tools worse on clean frames (mask mAP50)
# nor place them worse (box mAP50-95) than v4. Strict-outline mask mAP50-95 still counts in the overall score but
# doesn't gate: most clean val outlines were drawn by earlier models (placement/v3), and measured tool lengths vs
# the printed sizes are equally good for all models (round3b/lengths.py).
b = res["weights/paper_v4.pt"]["clean"]
def score(w):
    r = res[w]; hard = np.mean([r[k][1] for k in ("blur", "motion", "dark", "fresh_motion", "fresh_dark")])
    return (r["clean"][1] + r["fresh"][1] + hard) / 3
ok = [w for w in cands if res[w]["clean"][0] >= b[0] - 0.01 and res[w]["clean"][2] >= b[2] - 0.01]
best = max(ok, key=score)
for w in cands: print(f"  {w}: overall {score(w):.3f}{'  (clean worse than v4: not allowed)' if w not in ok else ''}")
s = Path("config/settings.yaml"); t = s.read_text()
t = re.sub(r"(?m)^  weights: weights/\S+\.pt .*$",
           f"  weights: {best}    # picked on clean + hard + fresh-test frames (others: paper_v4 .. v6m, averaged soups)", t)
s.write_text(t); print("APP NOW USES", best)
