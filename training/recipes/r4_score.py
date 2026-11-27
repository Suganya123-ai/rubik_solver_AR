"""Round 4 selection (rule written 24 Nov ~22:45, before any round-4 results). Baseline = the model the app uses now.

Scores (mask mAP; same sets as round 3, plus held_test):
  clean        paper_v3 val (129 held-back frames)            blur / motion / dark: degraded copies of them
  fresh        20 frames of the 24 Nov clip never trained on   fresh_motion / fresh_dark: degraded copies
  held_test    200 scenes of tools in a real hand / overlapping, built only from material training never sees
  overall_real = (clean + fresh + mean(blur, motion, dark, fresh_motion, fresh_dark)) / 3, on mask mAP50-95

A candidate may replace the baseline only if
  guards:  clean mask50 >= base - 0.005, clean box50-95 >= base - 0.01, fresh mask50 >= base - 0.005,
           fresh_motion and fresh_dark mask50 >= base - 0.01
  and better: overall_real >= base + 0.003, or (overall_real >= base - 0.002 and held_test mask50-95 >= base + 0.02)
Among those, the highest overall_real + 0.25 * held_test mask50-95 wins. None: the app keeps its model.
"""
import os, re, sys
sys.path.insert(0, ".")
import numpy as np
from pathlib import Path
from ultralytics import YOLO

R = os.environ["ROBUST_DIR"]
SETS = {"clean": "data/datasets/paper_v3/data.yaml", "blur": f"{R}/v3_blur/data.yaml",
        "motion": f"{R}/v3_motion/data.yaml", "dark": f"{R}/v3_dark/data.yaml",
        "fresh": "data/datasets/fresh_test/data.yaml", "fresh_motion": f"{R}/ft_motion/data.yaml",
        "fresh_dark": f"{R}/ft_dark/data.yaml", "held": "data/datasets/held_test/data.yaml"}
settings = Path("config/settings.yaml")
base_w = re.search(r"(?m)^  weights: (\S+\.pt)", settings.read_text()).group(1)
cands = [base_w] + [w for w in sys.argv[1:] if Path(w).exists() and w != base_w]
res = {}
for w in cands:
    m = YOLO(w)
    res[w] = {k: (lambda r: (r.seg.map50, r.seg.map, r.box.map))(
        m.val(data=d, imgsz=1024, batch=4, plots=False, verbose=False)) for k, d in SETS.items()}
    r = res[w]
    print(w, "  ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in r.items()), flush=True)


def overall(w):
    r = res[w]
    hard = np.mean([r[k][1] for k in ("blur", "motion", "dark", "fresh_motion", "fresh_dark")])
    return (r["clean"][1] + r["fresh"][1] + hard) / 3


b = res[base_w]
print(f"\nbaseline {base_w}: overall_real {overall(base_w):.4f}  held mAP50-95 {b['held'][1]:.4f}")
ok = []
for w in cands[1:]:
    r = res[w]
    guards = {"clean mask50": r["clean"][0] >= b["clean"][0] - 0.005,
              "clean box50-95": r["clean"][2] >= b["clean"][2] - 0.01,
              "fresh mask50": r["fresh"][0] >= b["fresh"][0] - 0.005,
              "fresh_motion": r["fresh_motion"][0] >= b["fresh_motion"][0] - 0.01,
              "fresh_dark": r["fresh_dark"][0] >= b["fresh_dark"][0] - 0.01}
    better = (overall(w) >= overall(base_w) + 0.003 or
              (overall(w) >= overall(base_w) - 0.002 and r["held"][1] >= b["held"][1] + 0.02))
    failed = [k for k, v in guards.items() if not v]
    verdict = "OK" if not failed and better else ("worse on " + ", ".join(failed) if failed else "not better")
    print(f"  {w}: overall_real {overall(w):.4f} ({overall(w) - overall(base_w):+.4f})  held {r['held'][1]:.4f} "
          f"({r['held'][1] - b['held'][1]:+.4f})  -> {verdict}")
    if verdict == "OK":
        ok.append(w)
if ok:
    best = max(ok, key=lambda w: overall(w) + 0.25 * res[w]["held"][1])
    t = settings.read_text()
    t = re.sub(r"(?m)^  weights: \S+\.pt.*$",
               f"  weights: {best}    # round 4 (24-25 Nov): better than {base_w} on real + hand-held tests", t)
    settings.write_text(t)
    print("APP NOW USES", best)
else:
    print("APP KEEPS", base_w, "(no candidate was better)")
