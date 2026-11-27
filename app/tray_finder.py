"""Find and follow the tray in the picture without markers (brief §5A).

Two methods, best first:
  1. Printed mat: we know exactly what the printed mat looks like (training/make_mat.py), so its printed
     details (labels, zone borders) are matched to the camera picture (SIFT + RANSAC homography). Accurate
     and robust to hands and instruments covering parts of it.
  2. Outline: the largest convex four-cornered outline with the tray's side ratio (for real trays without
     a printed design).
Corners are smoothed over frames; a sudden jump is only accepted when seen several times in a row, and if
the tray is briefly lost the last good corners are kept. Once the printed mat has been found, the outline
method is no longer used (on the paper kit it finds the white sheet around the mat, ~125 px off).
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def find_quad(frame: np.ndarray, aspect: float, min_area_frac: float = 0.12,
              aspect_tol: float = 0.35) -> np.ndarray | None:
    """Corners (TL, TR, BR, BL) of the best tray-like quadrilateral, in frame pixels, or None."""
    h, w = frame.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(frame, (int(w * scale), int(h * scale)))
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    min_area = min_area_frac * small.shape[0] * small.shape[1]
    k = max(5, int(0.035 * min(small.shape[:2])) | 1)
    opener = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    for c in contours:
        if cv2.contourArea(cv2.convexHull(c)) < min_area:
            continue
        # fill the region, then open it: thin things touching the edge (instruments, fingers) are removed
        region = np.zeros(small.shape[:2], np.uint8)
        cv2.drawContours(region, [c], -1, 1, -1)
        region = cv2.morphologyEx(region, cv2.MORPH_OPEN, opener)
        parts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not parts:
            continue
        hull = cv2.convexHull(max(parts, key=cv2.contourArea))
        area = cv2.contourArea(hull)
        if area < min_area or area <= best_area:
            continue
        quad = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
        if len(quad) != 4:
            continue
        q = order_corners(quad)
        top, bottom = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
        left, right = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
        ratio = (top + bottom) / max(left + right, 1e-6)
        if abs(ratio / aspect - 1) > aspect_tol:
            continue
        best, best_area = _refine(q, c, k), area
    return None if best is None else best / scale


def _refine(q: np.ndarray, contour: np.ndarray, band: float) -> np.ndarray:
    """Sharpen corners: fit a robust line to the edge points along each side, intersect neighbours."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        ab = b - a
        L = np.linalg.norm(ab)
        if L < 1:
            return q
        t = ((pts - a) @ ab) / (L * L)
        rel = pts - a
        dist = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / L
        side = pts[(t > 0.1) & (t < 0.9) & (dist < band)]  # middle of the side only: corners are rounded
        if len(side) < 5:
            return q
        vx, vy, x0, y0 = cv2.fitLine(side, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):  # corner i is between side i-1 and side i
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-6:
            return q
        u = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
        out.append(p1 + u * d1)
    out = np.array(out, np.float32)
    return out if np.abs(out - q).max() < 3 * band else q


class MatMatcher:
    """Finds the printed mat by matching its printed details (SIFT features + RANSAC homography)."""

    WORK_WIDTH = 1920  # frames are matched at this width: smaller camera pictures are enlarged first
    # (matched points on the paper mat, 24 Nov clip: 34 at 1280 px, 90 at 1920; a 960x540 camera 25 -> 63 enlarged)
    MIN_INLIERS = 25

    def __init__(self, tray, px_per_mm: float = 2.5):
        from training.make_mat import PX_PER_MM, render

        self.size_mm = tray.size_mm
        self.sift = cv2.SIFT_create(nfeatures=2500)
        self.templates = []  # (keypoints in mm, descriptors) for each print colour
        for bg in ("blue", "white"):
            img = render(tray, bg)
            img = cv2.resize(img, None, fx=px_per_mm / PX_PER_MM, fy=px_per_mm / PX_PER_MM, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for blur in (0.0, 1.5, 3.0):  # blurred copies too: a slightly soft camera picture still matches
                g = cv2.GaussianBlur(gray, (0, 0), blur) if blur else gray
                kp, des = self.sift.detectAndCompute(g, None)
                if des is not None and len(kp) > 20:
                    self.templates.append((np.float32([k.pt for k in kp]) / px_per_mm, des))
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.last_inliers = 0

    def find(self, frame: np.ndarray) -> np.ndarray | None:
        """Corners (TL, TR, BR, BL) of the mat in frame pixels, or None."""
        h, w = frame.shape[:2]
        scale = self.WORK_WIDTH / w
        small = (frame if abs(scale - 1) < 0.05 else
                 cv2.resize(frame, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA))
        kp, des = self.sift.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
        if des is None or len(kp) < self.MIN_INLIERS:
            return None
        frame_pts = np.float32([k.pt for k in kp]) / scale
        best, best_n = None, 0
        for mm_pts, tdes in self.templates:
            pairs = self.matcher.knnMatch(tdes, des, k=2)
            good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
            if len(good) < self.MIN_INLIERS:
                continue
            src = mm_pts[[m.queryIdx for m in good]]
            dst = frame_pts[[m.trainIdx for m in good]]
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            n = int(inl.sum()) if inl is not None else 0
            if H is not None and n > best_n:
                best, best_n = H, n
        self.last_inliers = best_n
        if best is None or best_n < self.MIN_INLIERS:
            return None
        tw, th = self.size_mm
        q = cv2.perspectiveTransform(np.float32([[[0, 0]], [[tw, 0]], [[tw, th]], [[0, th]]]), best).reshape(4, 2)
        if not cv2.isContourConvex(q.astype(np.float32)) or cv2.contourArea(q) < 0.02 * h * w:
            return None
        return q.astype(np.float32)


class TrayFinder:
    """Follows the tray every few frames: printed-mat matching first, outline as the fallback."""

    def __init__(self, aspect: float, alpha: float = 0.5, every_n: int = 2, max_lost: int = 90,
                 tray=None, use_mat: bool = True, outline_fallback: bool = True, remember: str | None = None,
                 moving_camera: bool = False):
        self.aspect, self.alpha, self.every_n, self.max_lost = aspect, alpha, every_n, max_lost
        self.outline_fallback = outline_fallback
        # head-mounted camera (the glasses' own, via the Beam Pro): the mat moves in the picture all the time,
        # so match on every frame and follow each good fit at once; nothing is remembered between sessions
        self.moving_camera = moving_camera
        self.remember = None if moving_camera else remember  # last sure position of the mat (fixed setups)
        self.tray_id = getattr(tray, "id", None)
        self.last_fit_t = 0.0  # when the printed mat was last matched
        self._saved_t = 0.0
        self._snap = False  # next good fit is taken at once (T key: search afresh)
        self.corners: np.ndarray | None = None
        self.method = ""
        self._n = 0
        self.lost = 0
        self._jump: list[np.ndarray] = []
        self._recent: deque = deque(maxlen=5)  # last accepted printed-mat fits (median = shown corners)
        self._inliers: deque = deque(maxlen=15)  # matched points of recent fits
        self._raw: deque = deque(maxlen=3)  # recent usable fits, to tell real movement from an odd fit
        self.mat_seen = False  # once the printed mat has been found, the outline fallback is never used
        self.recheck_s = 0.5  # update_async: how often to re-match the mat once it has been found
        self.mat = None
        if tray is not None and use_mat:
            try:
                self.mat = MatMatcher(tray)
            except Exception:  # noqa: BLE001 - no SIFT / no template: the outline method still works
                self.mat = None
        self._load()

    # ---- remembered position (camera and mat taped down: start where it was) ----------------------------
    def _load(self) -> None:
        import json
        from pathlib import Path
        if not self.remember or not Path(self.remember).exists():
            return
        try:
            d = json.loads(Path(self.remember).read_text()).get(self.tray_id or "")
        except (OSError, ValueError):
            return
        if d and d.get("corners"):
            self.saved = (tuple(d["frame_size"]), np.float32(d["corners"]))
            self.corners, self.method, self.mat_seen = self.saved[1].copy(), "remembered", True
            self._recent.append(self.corners)

    def _save(self, frame_shape) -> None:
        import json
        import time
        from pathlib import Path
        if not self.remember or self.corners is None or time.monotonic() - self._saved_t < 10:
            return
        self._saved_t = time.monotonic()
        path = Path(self.remember)
        try:
            data = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError):
            data = {}
        data[self.tray_id or ""] = {"frame_size": [int(frame_shape[1]), int(frame_shape[0])],
                                    "corners": np.round(self.corners, 1).tolist()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1))

    def search_afresh(self) -> None:
        """T key: take the next good printed-mat fit at once (e.g. after moving the camera)."""
        self._snap = True
        self._raw.clear()

    @property
    def status(self) -> str:
        import time
        if self.method in ("printed mat", "remembered"):
            ago = time.monotonic() - self.last_fit_t if self.last_fit_t else None
            n = self.mat.last_inliers if self.mat else 0
            if ago is None:
                return "Tray: remembered position (mat not matched yet)"
            return f"Tray: printed mat · {n} pts" + (f" · last match {ago:.0f} s ago" if ago > 3 else "")
        if self.method == "outline":
            return "Tray: paper outline (mat not matched)"
        return "Tray: looking for the printed mat - keep the whole mat in view"

    def _fit_saved_to(self, frame) -> None:
        saved = getattr(self, "saved", None)
        if saved is not None and self.method == "remembered":
            (sw, sh), c = saved
            h, w = frame.shape[:2]
            if (sw, sh) != (w, h):
                self.corners = c * np.float32([w / sw, h / sh])
            self.saved = None

    def update_async(self, frame: np.ndarray) -> np.ndarray | None:
        """Like update(), but the search runs on a background thread so video never waits for it.
        Returns the latest corners immediately."""
        import threading
        import time

        self._fit_saved_to(frame)
        now = time.monotonic()
        # once the printed mat is found, twice a second is plenty (a full-HD match takes ~0.2 s of CPU that
        # the detector and the hand tracker need); until then, search continuously
        if self.mat_seen and not self.moving_camera and now - getattr(self, "_started", 0.0) < self.recheck_s:
            return self.corners
        if not getattr(self, "_busy", False):
            self._busy = True
            self._started = now

            def run() -> None:
                try:
                    self._step(frame)
                finally:
                    self._busy = False

            threading.Thread(target=run, daemon=True).start()
        return self.corners

    def update(self, frame: np.ndarray) -> np.ndarray | None:
        """Call every frame; returns the smoothed corners (or None until the tray is first found)."""
        self._n += 1
        if self._n % self.every_n:
            return self.corners
        return self._step(frame)

    def _step(self, frame: np.ndarray) -> np.ndarray | None:
        self._frame_shape = frame.shape
        q, method = (self.mat.find(frame), "printed mat") if self.mat else (None, "")
        if q is not None:
            return self._mat_step(q)
        if self.mat_seen or not self.outline_fallback:  # the mat was hidden (hand, glare, soft focus) this time:
            self.lost += 1  # keep it where it was. The outline fallback would find the paper sheet around the
            return self.corners  # mat, ~125 px off, and drag the overlay
        q, method = find_quad(frame, self.aspect), "outline"
        if q is None:
            self.lost += 1
            if self.lost > self.max_lost:
                self.corners, self.method = None, ""
            return self.corners
        self.lost = 0
        jump = 0.12 * max(frame.shape[:2])
        if self.corners is None:
            self.corners, self.method = q, method
        elif np.abs(q - self.corners).max() > jump:
            # a big jump: real (tray moved fast) only if the next sightings agree
            self._jump.append(q)
            if len(self._jump) >= 2 and np.abs(self._jump[-1] - self._jump[-2]).max() < jump / 2:
                self.corners, self.method, self._jump = q, method, []
        else:
            self._jump = []
            move = np.abs(q - self.corners).max()
            if method == "printed mat":  # precise: follow motion tightly, smooth only sub-pixel jitter
                a = 0.9 if move > 2 else 0.5
            else:  # outline: noisier corners, smooth more
                a = self.alpha if move > 6 else 0.25
            self.corners = self.corners + a * (q - self.corners)
            self.method = method
        return self.corners

    def _mat_step(self, q: np.ndarray) -> np.ndarray:
        """Printed-mat fits are precise but jitter a few px, and a hand over the mat can bend some. Fits much
        weaker than usual (< half the recent median of matched points) are dropped. A move of more than 8 px is
        followed when the last 3 fits agree (< 25 px apart); standing still, the median of the last 5 is shown."""
        import time
        self.lost = 0
        self.last_fit_t = time.monotonic()
        n = getattr(self.mat, "last_inliers", 0)
        typical = float(np.median(self._inliers)) if self._inliers else 0.0
        self._inliers.append(n)
        self._raw.append(q)
        if self.corners is None or not self.mat_seen or (self._snap and n >= 40):
            self._snap = False
            self.corners, self.method, self.mat_seen = q, "printed mat", True
            self._recent.clear()
            self._recent.append(q)
            return self.corners
        if n < 0.5 * typical:
            self._raw.pop()  # a weak fit (hand over much of the mat): not used at all
            return self.corners
        if self.moving_camera:  # follow the head at once (a light blend against single-fit jitter)
            self.corners = (0.3 * self.corners + 0.7 * q).astype(np.float32)
            self.method = "printed mat"
            return self.corners
        if np.abs(q - self.corners).max() > 8:  # moved? only when the last 3 fits agree (< 25 px)
            last = list(self._raw)[-3:]
            if len(last) < 3 or max(np.abs(a - b).max() for a in last for b in last) > 25:
                return self.corners
            # moving: follow
            self._recent.clear()
            self._recent.append(q)
            self.corners = q
        else:  # still: show the median of the last fits
            self._recent.append(q)
            self.corners = np.median(np.stack(self._recent), axis=0).astype(np.float32)
        self.method = "printed mat"
        if n >= 40 and len(self._recent) >= 3:  # a sure, steady position: remember it for next time
            self._save(self._frame_shape)
        return self.corners

    @property
    def found(self) -> bool:
        return self.corners is not None
