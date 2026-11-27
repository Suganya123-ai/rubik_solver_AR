"""Fresh test set: the held-out last 40% of tonight's tray clip (status "test"), in YOLO format, plus degraded copies."""
import sys, os, shutil, yaml; sys.path.insert(0, ".")
import cv2, numpy as np
from training.common import frames, load_label
SESS = "20261124_003637_mixed_basic_general_surgery"; OUT = "data/datasets/fresh_test"
names = yaml.safe_load(open("data/datasets/paper_v3/data.yaml"))["names"]; idx = {v: k for k, v in names.items()}
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(f"{OUT}/images/val"); os.makedirs(f"{OUT}/labels/val")
n = inst = 0
for p in frames(SESS):
    lab = load_label(SESS, p)
    if not lab or lab.get("status") != "test": continue
    img = cv2.imread(str(p)); h, w = img.shape[:2]
    lines = []
    for i in lab["instances"]:
        pts = np.array(i["poly"], float); pts[:, 0] /= w; pts[:, 1] /= h
        lines.append(f"{idx[i['cls']]} " + " ".join(f"{v:.5f}" for v in pts.clip(0, 1).ravel()))
    shutil.copyfile(p, f"{OUT}/images/val/{p.name}")
    open(f"{OUT}/labels/val/{p.stem}.txt", "w").write("\n".join(lines) + "\n"); n += 1; inst += len(lines)
yaml.safe_dump({"path": os.path.abspath(OUT), "train": "images/val", "val": "images/val", "names": names},
               open(f"{OUT}/data.yaml", "w"), sort_keys=False)
print(f"fresh_test: {n} frames, {inst} instruments")
