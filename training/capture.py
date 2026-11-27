"""Record frames for training.

    python -m training.capture --kind empty  --lighting desk              # 10 s of the empty mat
    python -m training.capture --kind single --cls kelly_hemostat --lighting desk
    python -m training.capture --kind mixed  --tray basic_general_surgery --lighting desk
    python -m training.capture --kind test   --tray oral_surgery --lighting window   # held out, never trained on

Keys in the preview: SPACE pause/resume · Q finish.
Frames are saved only when the picture changed, so move/rotate/flip the instruments every few seconds.
Record an `empty` clip first for every camera position + lighting: auto-labelling compares against it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from app.capture import apply_flip
from app.config import ROOT, load_instruments, load_settings, load_trays
from training.common import KINDS, SessionMeta

TIPS = {
    "empty": "Empty mat only: no instruments, no hands. 10 seconds is enough.",
    "single": "Only this ONE instrument type on the mat (1-4 pieces, not touching). Every few seconds: move, "
              "rotate, flip over, open/close the ratchet, slide partly out of view. Hands out of view when possible.",
    "mixed": "A realistic tray: many types, overlaps, wrong zones, hands placing tools. Change the layout often.",
    "test": "Held-out test set: a DIFFERENT day or lighting than training. Never used for training.",
}


def main() -> int:
    instruments, trays = load_instruments(), load_trays()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=KINDS, required=True)
    ap.add_argument("--cls", choices=sorted(instruments), metavar="CLS",
                    help="instrument id (single sessions): " + ", ".join(sorted(instruments)))
    ap.add_argument("--tray", default="", choices=["", *trays], help="tray id (mixed/test sessions)")
    ap.add_argument("--lighting", default="default", help="free text, e.g. desk, window, ringlight")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--flip", choices=("none", "horizontal", "vertical", "both"), default=None,
                    help="un-mirror the picture (default from settings.yaml camera.flip) - use the same as the app")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=float, default=2.0, help="max frames saved per second")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until Q)")
    ap.add_argument("--min-change", type=float, default=4.0, help="skip frames that changed less (mean abs diff)")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    if a.kind == "single" and not a.cls:
        sys.exit("--kind single needs --cls (see --help for the ids)")
    if a.kind == "empty" and not a.seconds:
        a.seconds = 10

    flip = a.flip or load_settings().get("camera", {}).get("flip", "none")
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(a.camera, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    ok, frame = False, None
    for _ in range(160):  # an iPhone (Continuity Camera) needs a few seconds
        ok, frame = cap.read()
        frame = apply_flip(frame, flip) if ok else frame
        if ok:
            break
        time.sleep(0.05)
    if not ok:
        sys.exit("Could not read from the camera (index / macOS camera permission?)")

    name = a.cls if a.kind == "single" else (a.tray or a.kind)
    session = f"{datetime.now():%Y%m%d_%H%M%S}_{a.kind}_{name}"
    calib = ROOT / "data" / "calibration.json"
    meta = SessionMeta(session=session, kind=a.kind, classes=[a.cls] if a.cls else [], lighting=a.lighting,
                       camera=str(a.camera), tray=a.tray, notes=a.notes,
                       frame_size=[frame.shape[1], frame.shape[0]],
                       calibration=json.loads(calib.read_text()).get("corners") if calib.exists() else None)
    meta.save()
    out = meta.dir / "frames"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Session {session}\n{TIPS[a.kind]}\nSPACE pause · Q finish")

    saved, paused, last_t, last_small = 0, False, 0.0, None
    t0 = time.monotonic()
    while True:
        ok, frame = cap.read()
        frame = apply_flip(frame, flip) if ok else frame
        if not ok:
            continue
        now = time.monotonic()
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        changed = last_small is None or float(np.abs(small - last_small).mean()) >= a.min_change
        if not paused and now - last_t >= 1 / a.fps and (changed or a.kind == "empty"):
            cv2.imwrite(str(out / f"{saved:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved, last_t, last_small = saved + 1, now, small
        view = cv2.resize(frame, (960, int(960 * frame.shape[0] / frame.shape[1])))
        status = "PAUSED" if paused else f"REC {saved} frames"
        cv2.putText(view, f"{status} | {a.kind} {name} | {now - t0:.0f}s", (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255) if not paused else (0, 200, 255), 2)
        cv2.imshow("capture", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or (a.seconds and now - t0 >= a.seconds):
            break
        if key == ord(" "):
            paused = not paused
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} frames to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
