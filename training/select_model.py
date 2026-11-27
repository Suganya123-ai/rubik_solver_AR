"""Score candidate models and switch the app to one only if it passes the selection rule (paper, Section 4.4).

    python -m training.select_model weights/A.pt weights/B.pt            # score + verdicts, app unchanged
    python -m training.select_model weights/A.pt weights/B.pt --switch   # ... and switch to the winner, if any
    python -m training.select_model --report weights/paper_v4.pt weights/soup_v4_v7a_08.pt --json data/paper/detector_scores.json

Test sets (mask mAP; data/datasets/...):
  clean         paper_v3 val, 129 held-back frames         blur / motion / dark: degraded copies (robust/v3_*)
  fresh         20 frames of the 24 Nov clip never trained on   fresh_motion / fresh_dark: degraded copies (robust/ft_*)
  held          200 scenes of tools in a real hand / overlapping, built only from material training never sees
  prints        (optional) frames of the 3D-printed instruments, once recorded and checked: data/datasets/prints_test
  overall_real = (clean + fresh + mean(blur, motion, dark, fresh_motion, fresh_dark)) / 3, on mask mAP50-95

Rule (written before the round-4 results, 24 Nov): a candidate may replace the app's model only if
  guards:  clean mask50 >= base - 0.005, clean box50-95 >= base - 0.01, fresh mask50 >= base - 0.005,
           fresh_motion and fresh_dark mask50 >= base - 0.01, and prints mask50 >= base - 0.005 when that set exists
  better:  overall_real >= base + 0.003, or (overall_real >= base - 0.002 and held mask50-95 >= base + 0.02),
           or (prints set exists, overall_real >= base - 0.002 and prints mask50-95 >= base + 0.02)
Among those, the highest overall_real + 0.25 * held mask50-95 (+ 0.25 * prints mask50-95) wins.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from app.config import ROOT

DS = ROOT / "data" / "datasets"
SETS = {"clean": DS / "paper_v3/data.yaml", "blur": DS / "robust/v3_blur/data.yaml",
        "motion": DS / "robust/v3_motion/data.yaml", "dark": DS / "robust/v3_dark/data.yaml",
        "fresh": DS / "fresh_test/data.yaml", "fresh_motion": DS / "robust/ft_motion/data.yaml",
        "fresh_dark": DS / "robust/ft_dark/data.yaml", "held": DS / "held_test/data.yaml",
        "prints": DS / "prints_test/data.yaml"}
SETTINGS = ROOT / "config" / "settings.yaml"


def score(weights: str, per_class: bool = False) -> dict:
    from ultralytics import YOLO
    m = YOLO(weights)
    out = {}
    for k, d in SETS.items():
        if not d.exists():
            continue
        r = m.val(data=str(d), imgsz=1024, batch=4, plots=False, verbose=False)
        out[k] = {"mask50": round(float(r.seg.map50), 4), "mask50_95": round(float(r.seg.map), 4),
                  "box50_95": round(float(r.box.map), 4)}
        if per_class:
            names = r.names
            out[k]["per_class_mask50"] = {names[int(c)]: round(float(ap), 4)
                                          for c, ap in zip(r.seg.ap_class_index, r.seg.ap50)}
    return out


def overall(r: dict) -> float:
    hard = np.mean([r[k]["mask50_95"] for k in ("blur", "motion", "dark", "fresh_motion", "fresh_dark")])
    return float((r["clean"]["mask50_95"] + r["fresh"]["mask50_95"] + hard) / 3)


def verdict(r: dict, b: dict) -> str:
    guards = {"clean mask50": r["clean"]["mask50"] >= b["clean"]["mask50"] - 0.005,
              "clean box50-95": r["clean"]["box50_95"] >= b["clean"]["box50_95"] - 0.01,
              "fresh mask50": r["fresh"]["mask50"] >= b["fresh"]["mask50"] - 0.005,
              "fresh_motion": r["fresh_motion"]["mask50"] >= b["fresh_motion"]["mask50"] - 0.01,
              "fresh_dark": r["fresh_dark"]["mask50"] >= b["fresh_dark"]["mask50"] - 0.01}
    if "prints" in r and "prints" in b:
        guards["prints mask50"] = r["prints"]["mask50"] >= b["prints"]["mask50"] - 0.005
    level = overall(r) >= overall(b) - 0.002
    better = (overall(r) >= overall(b) + 0.003 or (level and r["held"]["mask50_95"] >= b["held"]["mask50_95"] + 0.02)
              or ("prints" in r and "prints" in b and level
                  and r["prints"]["mask50_95"] >= b["prints"]["mask50_95"] + 0.02))
    failed = [k for k, v in guards.items() if not v]
    return "OK" if not failed and better else ("worse on " + ", ".join(failed) if failed else "not better")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--switch", action="store_true", help="switch config/settings.yaml to the winner")
    ap.add_argument("--report", action="store_true", help="only score the given models (no baseline, no verdicts)")
    ap.add_argument("--per-class", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    base_w = re.search(r"(?m)^  weights: (\S+\.pt)", SETTINGS.read_text()).group(1)
    models = a.candidates if a.report else [base_w] + [w for w in a.candidates if w != base_w]
    res = {}
    for w in models:
        if not (ROOT / w).exists() and not Path(w).exists():
            print("missing", w); continue
        res[w] = score(w, a.per_class)
        print(w, "  ".join(f"{k} {v['mask50']:.3f}/{v['mask50_95']:.3f}" for k, v in res[w].items()),
              f" overall_real {overall(res[w]):.4f}", flush=True)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({w: dict(r, overall_real=round(overall(r), 4)) for w, r in res.items()}, indent=1))
        print("wrote", a.json)
    if a.report:
        return 0
    b = res[base_w]
    ok = []
    for w in models[1:]:
        v = verdict(res[w], b)
        print(f"  {w}: overall_real {overall(res[w]):.4f} ({overall(res[w]) - overall(b):+.4f})  "
              f"held {res[w]['held']['mask50_95']:.4f} -> {v}")
        if v == "OK":
            ok.append(w)
    if not ok:
        print("APP KEEPS", base_w, "(no candidate passed the rule)")
        return 0

    def rank(w):
        r = res[w]
        return overall(r) + 0.25 * r["held"]["mask50_95"] + (0.25 * r["prints"]["mask50_95"] if "prints" in r else 0)
    best = max(ok, key=rank)
    if a.switch:
        t = re.sub(r"(?m)^  weights: \S+\.pt.*$", f"  weights: {best}    # passed training/select_model.py vs {base_w}",
                   SETTINGS.read_text())
        SETTINGS.write_text(t)
        print("APP NOW USES", best)
    else:
        print("BEST", best, "(run again with --switch to use it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
