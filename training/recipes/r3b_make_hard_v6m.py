"""paper_v6m = paper_v6 with 30% of training pictures made hard (polish round: win back clean accuracy, keep robustness).
Validation stays clean (paper_v3 val) so models stay comparable."""
import glob, os, shutil
import cv2, numpy as np
SRC, DST = "data/datasets/paper_v6", "data/datasets/paper_v6m"
rng = np.random.default_rng(11)
def motion(f):
    L = int(rng.integers(7, 33)); k = np.zeros((L, L), np.float32); k[L // 2, :] = 1
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - .5, L / 2 - .5), float(rng.uniform(0, 180)), 1), (L, L))
    return cv2.filter2D(f, -1, k / max(k.sum(), 1e-6))
def focus(f): return cv2.GaussianBlur(f, (0, 0), float(rng.uniform(1.5, 4.5)))
def dark(f):
    g = f.astype(np.float32) * rng.uniform(0.4, 0.8) + rng.normal(0, rng.uniform(5, 18), f.shape)
    g = np.clip(g, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 60))])[1], 1)
def low(f):
    h, w = f.shape[:2]; s = rng.uniform(0.25, 0.5)
    return cv2.resize(cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), (w, h))
OPS = [motion, focus, dark, low]
P = [0.35, 0.2, 0.3, 0.15]
os.makedirs(f"{DST}/images/train", exist_ok=True); os.makedirs(f"{DST}/labels", exist_ok=True)
shutil.copytree(f"{SRC}/labels/train", f"{DST}/labels/train", dirs_exist_ok=True)
shutil.copytree(f"{SRC}/labels/val", f"{DST}/labels/val", dirs_exist_ok=True)
if not os.path.exists(f"{DST}/images/val"):
    os.symlink(os.path.abspath(f"{SRC}/images/val"), f"{DST}/images/val")
n = hard = 0
for p in sorted(glob.glob(f"{SRC}/images/train/*")):
    out = f"{DST}/images/train/{os.path.basename(p)}"; n += 1
    if rng.random() < 0.3:
        f = cv2.imread(p)
        k = rng.choice(len(OPS), p=P); f = OPS[k](f)
        if rng.random() < 0.25:  # sometimes two problems at once (moving tool in poor light)
            f = OPS[rng.choice(len(OPS), p=P)](f)
        cv2.imwrite(out, f, [cv2.IMWRITE_JPEG_QUALITY, 92]); hard += 1
    elif not os.path.exists(out):
        os.symlink(os.path.abspath(p), out)
y = open(f"{SRC}/data.yaml").read().replace(os.path.abspath(SRC), os.path.abspath(DST))
open(f"{DST}/data.yaml", "w").write(y)
print(f"paper_v6m: {n} training pictures, {hard} made hard")
