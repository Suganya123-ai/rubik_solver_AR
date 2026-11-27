"""Degrade the held-back frames in several ways and score a model on each. usage: robust.py weights.pt"""
import sys, glob, os, shutil; sys.path.insert(0, ".")
import cv2, numpy as np
from ultralytics import YOLO
SRC = "data/datasets/paper_v3"; OUT = os.environ.get("ROBUST_DIR", "/tmp/robust")
rng = np.random.default_rng(0)
def low(f):   # bad camera: 1/3 resolution
    h, w = f.shape[:2]; return cv2.resize(cv2.resize(f, (w//3, h//3), interpolation=cv2.INTER_AREA), (w, h))
def blur(f):  return cv2.GaussianBlur(f, (0, 0), 3.5)
def motion(f):
    k = np.zeros((21, 21)); k[10, :] = 1 / 21; M = cv2.getRotationMatrix2D((10, 10), 30, 1)
    return cv2.filter2D(f, -1, cv2.warpAffine(k, M, (21, 21)))
def noisy(f):
    g = np.clip(f.astype(np.float32) * 0.55 + rng.normal(0, 14, f.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 30])[1], 1)
KINDS = {"clean": lambda f: f, "low_res_1/3": low, "blur": blur, "motion_blur": motion, "dark_noisy_jpeg": noisy}
m = YOLO(sys.argv[1])
for name, fn in KINDS.items():
    d = f"{OUT}/{name.replace('/', '_')}"
    if not os.path.exists(f"{d}/data.yaml"):
        os.makedirs(f"{d}/images/val", exist_ok=True)
        shutil.copytree(f"{SRC}/labels/val", f"{d}/labels/val", dirs_exist_ok=True)
        for p in glob.glob(f"{SRC}/images/val/*"):
            cv2.imwrite(f"{d}/images/val/{os.path.basename(p)}", fn(cv2.imread(p)))
        y = open(f"{SRC}/data.yaml").read().replace(f"path: {os.path.abspath(SRC)}", f"path: {d}")
        y = y.replace("train: images/train", "train: images/val")
        open(f"{d}/data.yaml", "w").write(y)
    r = m.val(data=f"{d}/data.yaml", imgsz=1024, batch=4, verbose=False, plots=False)
    print(f"RESULT {name:18s} mask mAP50 {r.seg.map50:.3f}  mAP50-95 {r.seg.map:.3f}  box mAP50 {r.box.map50:.3f}", flush=True)
