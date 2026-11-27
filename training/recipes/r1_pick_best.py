"""Score candidate models on the same held-back frames (paper_v3 val) and point the app at the best one."""
import re, sys
from pathlib import Path
from ultralytics import YOLO
data = "data/datasets/paper_v3/data.yaml"
res = {}
for w in ["weights/paper_v2.pt", "weights/paper_v3.pt", "weights/paper_v4.pt"]:
    if not Path(w).exists(): continue
    m = YOLO(w).val(data=data, imgsz=1024, batch=4, split="val", plots=False, verbose=False)
    res[w] = (m.seg.map, m.seg.map50, m.box.map50)
    print(f"{w}: mask mAP50-95 {m.seg.map:.3f}  mask mAP50 {m.seg.map50:.3f}  box mAP50 {m.box.map50:.3f}", flush=True)
best = max(res, key=lambda w: res[w][0])
s = Path("config/settings.yaml"); t = s.read_text()
t = re.sub(r"(?m)^  weights: weights/paper_v\d\.pt .*$",
           f"  weights: {best}    # picked overnight on held-back frames (others: weights/paper_v2.pt, paper_v3, paper_v4)", t)
s.write_text(t)
print("APP NOW USES", best)
