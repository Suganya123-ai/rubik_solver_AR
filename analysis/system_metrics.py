"""System measurements for the paper, on the recorded 24 Nov mixed clip, with the app's current model and settings.

    python -m analysis.system_metrics                 # -> data/paper/system_metrics.json (+ printed summary)
    python -m analysis.system_metrics --clip <capture folder name>

Measures (nothing here changes the app's settings or its remembered tray position):
  speed        median time per frame of the detector, the hand tracker, the whole pipeline and one mat match,
               on the Mac GPU (MPS), frames 60-99 of the clip, after 3 warm-up frames
  tray         how far the drawn tray outline moves from its resting place while camera and mat stand still
               (the clip was recorded that way): per frame, the largest corner deviation from the median corners,
               at the camera's 1920x1080 and at 960x540 (a lower-resolution camera)
  guide        the clip replayed in guided mode, one frame per 1.5 s of simulated time: how often the current
               step went backwards in the slot order, and which slots ended "done"
  hands        the same replay with hand tracking: pipeline time per frame and the slots done
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from app.config import ROOT, load_instruments, load_settings, load_trays

CLIP = "20261124_003637_mixed_basic_general_surgery"


class _Clock:
    """Simulated monotonic clock for replays (one recorded frame every 1.5 s)."""
    def __init__(self):
        self.t = 0.0

    def install(self, *modules):
        clock = self

        class FakeTime:
            monotonic = staticmethod(lambda: clock.t)

            def __getattr__(self, k):
                return getattr(time, k)
        for m in modules:
            m.time = FakeTime()


def _settings():
    s = copy.deepcopy(load_settings())
    s.setdefault("layout", {})["remember_tray"] = None  # never overwrite the saved tray position
    return s


def _pipeline(s, trays, inst):
    from app.defects.base import create_defect_checker
    from app.detectors.base import create_detector
    from app.pipeline import Pipeline
    det = create_detector(s, inst)
    return Pipeline(s, trays, inst, det, create_defect_checker(s, det)), det


def speed(files, s, trays, inst) -> dict:
    from app.tray_finder import MatMatcher
    pipe, det = _pipeline(s, trays, inst)
    frames = [cv2.imread(f) for f in files[60:100]]
    for fr in frames[:3]:
        pipe.process(fr)
    t = {"detector_ms": [], "hands_ms": [], "pipeline_ms": [], "mat_match_ms": []}
    for fr in frames:
        t0 = time.perf_counter(); det.detect(fr); t["detector_ms"].append(time.perf_counter() - t0)
        if pipe.hands is not None:
            t0 = time.perf_counter(); pipe.hands.detect(fr); t["hands_ms"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); pipe.process(fr); t["pipeline_ms"].append(time.perf_counter() - t0)
    mm = MatMatcher(trays["basic_general_surgery"])
    for fr in frames[:15]:
        t0 = time.perf_counter(); mm.find(fr); t["mat_match_ms"].append(time.perf_counter() - t0)
    out = {k: round(1000 * float(np.median(v)), 1) for k, v in t.items() if v}
    out["frames"] = len(frames)
    out["device"] = str(getattr(getattr(det, "model", None), "device", "?"))
    out["imgsz"] = s["detector"].get("imgsz")
    return out


def tray(files, trays) -> dict:
    from app.tray_finder import TrayFinder
    t = trays["basic_general_surgery"]
    out = {}
    for label, size in (("1080p", None), ("540p", (960, 540))):
        tf = TrayFinder(t.size_mm[0] / t.size_mm[1], tray=t, every_n=1, outline_fallback=False)
        cs = []
        for f in files:
            fr = cv2.imread(f)
            fr = cv2.resize(fr, size) if size else fr
            c = tf.update(fr)
            if c is not None:
                cs.append(np.asarray(c, float) * (1920 / fr.shape[1]))
        if not cs:
            out[label] = {"found_frames": 0, "frames": len(files)}
            continue
        cs = np.stack(cs)
        dev = np.abs(cs - np.median(cs, axis=0)).max(axis=(1, 2))
        out[label] = {"frames": len(files), "found_frames": len(cs),
                      "median_px": round(float(np.median(dev)), 2), "p95_px": round(float(np.percentile(dev, 95)), 2),
                      "max_px": round(float(dev.max()), 2), "frames_over_10px": int((dev > 10).sum())}
    return out


def replay(files, s, trays, inst, hands: bool) -> dict:
    import app.pipeline as P
    import app.tray_finder as TF
    clock = _Clock()
    clock.install(P, TF)
    s = copy.deepcopy(s)
    s.setdefault("hands", {})["enabled"] = hands
    pipe, _ = _pipeline(s, trays, inst)
    pipe.set_mode("guided")
    order = [sl.id for sl in pipe.tray.slots]
    steps, t_proc, said = [], [], 0
    for i, f in enumerate(files):
        clock.t = i * 1.5
        fr = cv2.imread(f)
        t0 = time.perf_counter(); st = pipe.process(fr); t_proc.append(time.perf_counter() - t0)
        cur = getattr(pipe.guide, "current", None)
        steps.append(cur)
        said += bool(getattr(st, "focus_say", None))
    idx = [order.index(x) for x in steps if x in order]
    back = sum(1 for a, b in zip(idx, idx[1:]) if b < a)
    return {"frames": len(files), "simulated_s": round(1.5 * len(files), 1), "step_went_back": back,
            "slots_done": sorted(pipe.guide.done), "slots_total": len(order), "spoken_prompts": said,
            "pipeline_ms_median": round(1000 * float(np.median(t_proc[5:])), 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default=CLIP)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "paper" / "system_metrics.json")
    ap.add_argument("--only", nargs="*", choices=("speed", "tray", "guide", "hands"))
    a = ap.parse_args()
    files = sorted(glob.glob(str(ROOT / "data" / "captures" / a.clip / "frames" / "*.jpg")))
    if not files:
        print("no frames for", a.clip); return 1
    s, trays, inst = _settings(), load_trays(), load_instruments()
    res = {"clip": a.clip, "frames": len(files), "weights": s["detector"].get("weights"),
           "measured": time.strftime("%Y-%m-%d %H:%M")}
    todo = a.only or ["speed", "tray", "guide", "hands"]
    if "speed" in todo:
        res["speed"] = speed(files, s, trays, inst); print("speed", res["speed"], flush=True)
    if "tray" in todo:
        res["tray"] = tray(files, trays); print("tray", res["tray"], flush=True)
    if "guide" in todo:
        res["guide"] = replay(files, s, trays, inst, hands=False); print("guide", res["guide"], flush=True)
    if "hands" in todo:
        res["hands"] = replay(files, s, trays, inst, hands=True); print("hands", res["hands"], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
