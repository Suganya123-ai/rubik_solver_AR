"""Record working sessions as training data (research doc: "record sessions as egocentric video to build
your own dataset from day 1"). Only with the technician's consent, always with a visible REC indicator.
Frames go to data/captures/<session>/ as a `mixed` session, so autolabel -> review -> train use them as-is.
Faces are blurred before saving.
"""
from __future__ import annotations

import json
import time
from datetime import datetime

import cv2
import numpy as np

from app.privacy import blur_faces


class SessionRecorder:
    def __init__(self, fps: float = 2.0, min_change: float = 4.0):
        self.fps, self.min_change = fps, min_change
        self.dir = None
        self.saved = 0
        self._last_t = 0.0
        self._last_small = None

    @property
    def active(self) -> bool:
        return self.dir is not None

    def start(self, tray: str, technician: str, calibration) -> str:
        from training.common import SessionMeta
        name = f"{datetime.now():%Y%m%d_%H%M%S}_mixed_{tray}_app"
        meta = SessionMeta(session=name, kind="mixed", tray=tray, lighting="app", camera="app",
                           notes=f"recorded in the app with consent of {technician}",
                           calibration=None if calibration is None else np.asarray(calibration).tolist())
        meta.save()
        self.dir = meta.dir
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self.saved, self._last_small = 0, None
        return name

    def stop(self) -> None:
        if self.dir is not None:
            meta = json.loads((self.dir / "meta.json").read_text())
            meta["frames_saved"] = self.saved
            (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        self.dir = None

    def add(self, frame: np.ndarray) -> None:
        if self.dir is None:
            return
        now = time.monotonic()
        if now - self._last_t < 1 / self.fps:
            return
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        if self._last_small is not None and float(np.abs(small - self._last_small).mean()) < self.min_change:
            return
        if self.saved == 0:  # the first frame fixes the size recorded in the session's meta
            meta = json.loads((self.dir / "meta.json").read_text())
            meta["frame_size"] = [frame.shape[1], frame.shape[0]]
            (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
        cv2.imwrite(str(self.dir / "frames" / f"{self.saved:05d}.jpg"), blur_faces(frame)[0],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.saved += 1
        self._last_t, self._last_small = now, small
