"""Tray geometry: tray millimetres <-> frame pixels, calibration and zone lookup.

Angles: image space and tray space both use "counter-clockwise as seen on
screen, 0 = pointing right", so 90 = pointing toward the top of the tray.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from app.config import TrayDef
from app.state import Detection

DEFAULT_TRAY_HEIGHT_FRAC = 0.72  # uncalibrated: tray fills this much of the frame height
DEFAULT_TRAY_WIDTH_FRAC = 0.62


def normalize_angle(a: float) -> float:
    """Wrap to (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def estimate_angle_from_mask(mask: np.ndarray) -> float | None:
    """Long-axis angle of a mask (image space). Undirected: tip vs handle unknown."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return None
    step = max(len(xs) // 5000, 1)  # subsample big masks; PCA only needs the spread
    pts = np.stack([xs[::step], ys[::step]], axis=1).astype(np.float32)
    mean = pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((pts - mean).T))
    vx, vy = vecs[:, -1]  # principal axis
    return math.degrees(math.atan2(-vy, vx))


class TrayLayout:
    def __init__(self, tray: TrayDef, frame_size: tuple[int, int] = (1280, 720)):
        self.tray = tray
        self.frame_size = frame_size
        self.calibrated_corners: np.ndarray | None = None  # TL, TR, BR, BL in pixels
        self.box_centre = False  # True: real masks are located by their box centre (see locate)
        self._zone_map: np.ndarray | None = None
        self._update()

    # ---- setup -------------------------------------------------------------
    def set_tray(self, tray: TrayDef) -> None:
        self.tray = tray
        self._update()

    def set_frame_size(self, w: int, h: int) -> None:
        if (w, h) == self.frame_size:
            return
        if self.calibrated_corners is not None:  # keep calibration across resolution changes
            ow, oh = self.frame_size
            self.calibrated_corners = self.calibrated_corners * np.array([w / ow, h / oh], np.float32)
        self.frame_size = (w, h)
        self._update()

    def set_corners(self, corners_px: list[tuple[float, float]]) -> None:
        """Calibration: the 4 tray corners clicked in order TL, TR, BR, BL."""
        self.calibrated_corners = np.array(corners_px, np.float32).reshape(4, 2)
        self._update()

    def reset_calibration(self) -> None:
        self.calibrated_corners = None
        self._update()

    @property
    def is_calibrated(self) -> bool:
        return self.calibrated_corners is not None

    def default_corners(self) -> np.ndarray:
        fw, fh = self.frame_size
        tw, th = self.tray.size_mm
        scale = min(fh * DEFAULT_TRAY_HEIGHT_FRAC / th, fw * DEFAULT_TRAY_WIDTH_FRAC / tw)
        w, h = tw * scale, th * scale
        x0, y0 = (fw - w) / 2, (fh - h) / 2
        return np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], np.float32)

    def corners_px(self) -> np.ndarray:
        return self.calibrated_corners if self.calibrated_corners is not None else self.default_corners()

    def _update(self) -> None:
        tw, th = self.tray.size_mm
        mm = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], np.float32)
        self.H = cv2.getPerspectiveTransform(mm, self.corners_px())
        self.H_inv = np.linalg.inv(self.H)
        self._zone_map = None

    # ---- persistence -------------------------------------------------------
    def save_calibration(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"frame_size": list(self.frame_size),
                "corners": None if self.calibrated_corners is None else self.calibrated_corners.tolist()}
        path.write_text(json.dumps(data, indent=2))

    def load_calibration(self, path: Path) -> bool:
        if not path.exists():
            return False
        data = json.loads(path.read_text())
        if not data.get("corners"):
            return False
        self.frame_size = tuple(data["frame_size"])
        self.set_corners(data["corners"])
        return True

    # ---- transforms --------------------------------------------------------
    @staticmethod
    def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, H).reshape(-1, 2)

    def mm_to_px(self, pts) -> np.ndarray:
        return self._apply(self.H, pts)

    def px_to_mm(self, pts) -> np.ndarray:
        return self._apply(self.H_inv, pts)

    def px_per_mm(self) -> float:
        c = np.array(self.tray.size_mm, np.float32) / 2
        a, b = self.mm_to_px([c, c + [10, 0]])
        return float(np.linalg.norm(b - a) / 10)

    def image_angle_to_tray(self, center_px: tuple[float, float], angle_deg: float) -> float:
        rad = math.radians(angle_deg)
        p0 = np.array(center_px, np.float32)
        p1 = p0 + 30 * np.array([math.cos(rad), -math.sin(rad)], np.float32)
        m0, m1 = self.px_to_mm([p0, p1])
        return math.degrees(math.atan2(-(m1[1] - m0[1]), m1[0] - m0[0]))

    def tray_angle_to_image(self, center_mm: tuple[float, float], angle_deg: float) -> float:
        rad = math.radians(angle_deg)
        m0 = np.array(center_mm, np.float32)
        m1 = m0 + 10 * np.array([math.cos(rad), -math.sin(rad)], np.float32)
        p0, p1 = self.mm_to_px([m0, m1])
        return math.degrees(math.atan2(-(p1[1] - p0[1]), p1[0] - p0[0]))

    # ---- zones -------------------------------------------------------------
    def zone_polygon_px(self, zone_id: str) -> np.ndarray:
        x, y, w, h = self.tray.zones[zone_id].rect
        return self.mm_to_px([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])

    def _zone_label_map(self) -> tuple[np.ndarray, list[str]]:
        ids = list(self.tray.zones)
        if self._zone_map is None:
            fw, fh = self.frame_size
            zmap = np.zeros((fh, fw), np.uint8)
            for i, zid in enumerate(ids, start=1):
                cv2.fillPoly(zmap, [self.zone_polygon_px(zid).round().astype(np.int32)], i)
            self._zone_map = zmap
        return self._zone_map, ids

    def locate(self, det: Detection) -> tuple[tuple[float, float], str | None, float | None]:
        """Return (centre in tray mm, zone id or None, angle in tray space or None).

        Zone = the zone holding most of the mask area; bbox centre if no mask.
        """
        x1, y1, x2, y2 = det.bbox
        center_px = ((x1 + x2) / 2, (y1 + y2) / 2)
        zone: str | None = None
        h, w = det.mask.shape if det.mask is not None else (0, 0)
        bx1, by1 = max(int(x1), 0), max(int(y1), 0)
        bx2, by2 = min(int(x2) + 1, w), min(int(y2) + 1, h)
        sub = det.mask[by1:by2, bx1:bx2] if det.mask is not None else None  # only the tool's box: much faster
        if sub is not None and sub.size and sub.any():
            # Real instruments: centre of the outline's min-area rectangle = the middle of the instrument along
            # its length. The centre of mass is pulled 20-30 mm toward the heavy ring handles of clamps and
            # scissors (median error on placed paper tools 24 -> 11 mm). The mock tools' drawn silhouettes are
            # centred on their centre of mass, so they keep it (box_centre False).
            cnts = (cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                    if self.box_centre else None)
            if cnts:
                (rx, ry), _, _ = cv2.minAreaRect(np.vstack(cnts))
                center_px = (float(rx) + bx1, float(ry) + by1)
            else:
                ys, xs = np.nonzero(sub)
                center_px = (float(xs.mean()) + bx1, float(ys.mean()) + by1)
            zmap, ids = self._zone_label_map()
            if zmap.shape == det.mask.shape:
                counts = np.bincount(zmap[by1:by2, bx1:bx2][sub], minlength=len(ids) + 1)
                counts[0] = 0
                if counts.max() > 0:
                    zone = ids[int(counts.argmax()) - 1]
        cx, cy = self.px_to_mm([center_px])[0]
        if zone is None:
            z = self.tray.zone_at(float(cx), float(cy))
            zone = z.id if z else None

        angle = det.angle_deg
        if angle is None and sub is not None and sub.size:
            angle = estimate_angle_from_mask(sub)
        tray_angle = None if angle is None else self.image_angle_to_tray(center_px, angle)
        return (float(cx), float(cy)), zone, tray_angle
