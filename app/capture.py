"""Frame sources. The webcam runs on a QThread so the UI never freezes.

FrameSource is the seam for other cameras later (XREAL Eye, a phone, a video file).
"""
from __future__ import annotations

import sys
import time
from abc import ABC, abstractmethod

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal


class FrameSource(ABC):
    @abstractmethod
    def open(self) -> bool: ...

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Next BGR frame, or None on failure."""

    def close(self) -> None:
        pass


FLIPS = {"none": None, "horizontal": 1, "vertical": 0, "both": -1}  # cv2.flip codes; "both" = rotate 180°


def apply_flip(frame: np.ndarray, flip: str) -> np.ndarray:
    code = FLIPS.get(flip or "none")
    return frame if code is None or frame is None else cv2.flip(frame, code)


class WebcamSource(FrameSource):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, flip: str = "none"):
        self.index, self.width, self.height, self.flip = index, width, height, flip
        self.cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(self.index, backend)
        if not self.cap.isOpened():
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        for _ in range(160):  # macOS cameras return empty frames first; an iPhone (Continuity) needs a few seconds
            ok, _ = self.cap.read()
            if ok:
                return True
            time.sleep(0.05)
        return False

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read() if self.cap else (False, None)
        return apply_flip(frame, self.flip) if ok else None

    def close(self) -> None:
        if self.cap:
            self.cap.release()


class SyntheticSource(FrameSource):
    """A plain bench background, for demos without a camera."""

    def __init__(self, width: int = 1280, height: int = 720):
        rng = np.random.default_rng(0)
        base = np.full((height, width, 3), (58, 62, 66), np.uint8)
        noise = rng.normal(0, 4, (height, width, 1)).astype(np.int16)
        self.frame = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def open(self) -> bool:
        return True

    def read(self) -> np.ndarray | None:
        time.sleep(1 / 30)
        return self.frame


class FileSource(FrameSource):
    """Replays a folder of images (e.g. data/captures/<session>/frames) or a video file, looping."""

    def __init__(self, path: str, fps: float = 15.0):
        from pathlib import Path

        self.path, self.fps = Path(path), fps
        self.images = sorted(self.path.glob("*.jpg")) + sorted(self.path.glob("*.png")) if self.path.is_dir() else []
        self.cap: cv2.VideoCapture | None = None
        self.i = 0

    def open(self) -> bool:
        if self.images:
            return True
        self.cap = cv2.VideoCapture(str(self.path))
        return self.cap.isOpened()

    def read(self) -> np.ndarray | None:
        time.sleep(1 / self.fps)
        if self.images:
            frame = cv2.imread(str(self.images[self.i % len(self.images)]))
            self.i += 1
            return frame
        ok, frame = self.cap.read()
        if not ok:  # loop the video
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self.cap:
            self.cap.release()


class FrameGrabber(QThread):
    frame_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, source: FrameSource):
        super().__init__()
        self.source = source
        self._running = True

    def run(self) -> None:
        if not self.source.open():
            self.failed.emit("Could not open the camera (check index / macOS camera permission).")
            return
        misses, reopens = 0, 0
        while self._running:
            frame = self.source.read()
            if frame is None and getattr(self.source, "patient", False):
                continue  # e.g. the Beam Pro bridge: frames start when the phone connects, and may pause
            if frame is None:
                misses += 1
                if misses > 250:  # ~5 s without frames (a phone camera over Wi-Fi can stall briefly)
                    if reopens < 3:  # reconnect before giving up
                        reopens, misses = reopens + 1, 0
                        self.source.close()
                        time.sleep(1.0)
                        if self.source.open():
                            continue
                    self.failed.emit("Camera stopped sending frames.")
                    break
                time.sleep(0.02)
                continue
            reopens = 0
            misses = 0
            self.frame_ready.emit(frame)
        self.source.close()

    def stop(self) -> None:
        self._running = False
        self.wait(2000)
