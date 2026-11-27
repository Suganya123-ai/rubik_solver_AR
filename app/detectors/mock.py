"""MockDetector: fake instruments you drag around with the mouse.

Tools live in tray millimetres, so they stay on the tray when it is
re-calibrated. detect() renders them into pixel boxes + masks exactly like a
real segmentation model would report them.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np

from app.config import InstrumentDef, TrayDef
from app.detectors.base import Detector
from app.layout import TrayLayout
from app.shapes import silhouette
from app.state import Detection


@dataclass
class MockTool:
    id: int
    name: str
    x: float  # tray mm
    y: float
    angle: float  # tray space, 90 = tips toward the top of the tray
    confidence: float
    damage: str = ""  # demo only: e.g. "bent tip"; reported by MockDefectChecker
    closed: bool = False  # demo only: ratchet closed (press C)


class MockDetector(Detector):
    draws_silhouette = True  # the HUD draws the ideal shape, not the mask outline

    def __init__(self, instruments: dict[str, InstrumentDef], seed: int | None = None):
        self.instruments = instruments
        self.layout: TrayLayout | None = None  # set by the pipeline
        self.held_id: int | None = None  # the tool being dragged (= in hand) in the demo
        self.tools: list[MockTool] = []
        self._next_id = 1
        self.rng = random.Random(seed)

    # ---- editing -----------------------------------------------------------
    def add(self, name: str, x: float, y: float, angle: float = 90.0) -> int:
        tool = MockTool(self._next_id, name, x, y, angle, round(self.rng.uniform(0.86, 0.97), 2))
        self._next_id += 1
        self.tools.append(tool)
        return tool.id

    def get(self, tool_id: int) -> MockTool | None:
        return next((t for t in self.tools if t.id == tool_id), None)

    def remove(self, tool_id: int) -> None:
        self.tools = [t for t in self.tools if t.id != tool_id]

    def clear(self) -> None:
        self.tools = []

    def bring_to_front(self, tool_id: int) -> None:
        t = self.get(tool_id)
        if t:
            self.tools.remove(t)
            self.tools.append(t)

    def parts_px(self, tool: MockTool) -> list[tuple[np.ndarray, bool]]:
        assert self.layout is not None
        inst = self.instruments[tool.name]
        return [(self.layout.mm_to_px(p.pts), p.hole) for p in silhouette(inst, (tool.x, tool.y), tool.angle)]

    def hit_test(self, px: float, py: float) -> int | None:
        """Topmost tool under a frame-pixel point (with a few pixels of slack)."""
        for tool in reversed(self.tools):
            for pts, hole in self.parts_px(tool):
                if not hole and cv2.pointPolygonTest(pts.astype(np.float32), (px, py), True) > -6:
                    return tool.id
        return None

    # ---- demo scenes -------------------------------------------------------
    def lay_out_bench(self, tray: TrayDef) -> None:
        """Every instrument on the count sheet, scattered on the bench beside the tray."""
        self.clear()
        names = [s.instrument for s in sorted(tray.slots, key=lambda s: s.order)]
        self.rng.shuffle(names)
        tw, th = tray.size_mm
        # bench width visible beside the tray (tools cut off by the frame edge get a wrong centroid)
        bench, y_min, y_max = 150.0, -40.0, th + 40.0
        if self.layout is not None:
            (x0, y0), (x1, _), (_, y1) = self.layout.corners_px()[:3]
            fw, fh = self.layout.frame_size
            ppm = self.layout.px_per_mm()
            bench = min(x0, fw - x1) / ppm - 6
            y_min, y_max = -y0 / ppm + 4, th + (fh - y1) / ppm - 4
        left = names[: (len(names) + 1) // 2]
        right = names[(len(names) + 1) // 2:]
        for side, group in ((-1, left), (1, right)):
            step = th / max(len(group), 1)
            for i, name in enumerate(group):
                gap = 8 + self.rng.uniform(0, 6)
                base, jitter = self.rng.choice((0, 180)), self.rng.uniform(-10, 10)
                for tilt in (0, 20, 35, 50, 65, 80):  # tilt long tools until they fit on the bench
                    angle = base + jitter + (tilt if base == 0 else -tilt)
                    xs = np.concatenate([p.pts[:, 0] for p in silhouette(self.instruments[name], (0, 0), angle)])
                    if xs.max() - xs.min() + gap <= bench:
                        break
                # place the whole silhouette just off the tray edge
                x = -xs.max() - gap if side < 0 else tw - xs.min() + gap
                ys = np.concatenate([p.pts[:, 1] for p in silhouette(self.instruments[name], (0, 0), angle)])
                y = min(max(step * (i + 0.5), y_min - ys.min()), y_max - ys.max())  # stay inside the frame
                self.add(name, x, y, angle)

    def fill_correctly(self, tray: TrayDef, noise_mm: float = 3, noise_deg: float = 4) -> None:
        self.clear()
        for s in sorted(tray.slots, key=lambda s: s.order):
            self.add(s.instrument, s.center_mm[0] + self.rng.uniform(-noise_mm, noise_mm),
                     s.center_mm[1] + self.rng.uniform(-noise_mm, noise_mm),
                     s.angle_deg + self.rng.uniform(-noise_deg, noise_deg))

    def messy_tray(self, tray: TrayDef, other_instruments: list[str]) -> None:
        """A partly wrong tray for the fix-up demo: 2 swapped, 1 rotated, 1 missing, 1 extra."""
        self.fill_correctly(tray)
        tools = list(self.tools)
        self.rng.shuffle(tools)
        missing, rotated, *movers = tools
        self.remove(missing.id)
        rotated.angle += self.rng.choice((-1, 1)) * 45
        rotated.x += 8
        moved = 0
        for t in movers:  # move two tools into a zone where they don't belong
            own = next(s.zone for s in tray.slots if s.instrument == t.name)
            others = [z for z in tray.zones.values() if z.id != own]
            if not others or moved == 2:
                break
            z = self.rng.choice(others)
            zx, zy, zw, zh = z.rect
            t.x, t.y = zx + zw / 2 + self.rng.uniform(-5, 5), zy + zh / 2 + self.rng.uniform(-10, 10)
            t.angle = self.rng.uniform(60, 120)
            moved += 1
        extras = [n for n in other_instruments if n not in tray.count_sheet] or list(tray.count_sheet)
        tw, th = tray.size_mm
        self.add(self.rng.choice(extras), tw * 0.5, th * 0.5, 30)

    # ---- Detector ----------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.layout is None:
            return []
        h, w = frame.shape[:2]
        out = []
        for tool in self.tools:
            parts = self.parts_px(tool)
            solid = [p.round().astype(np.int32) for p, hole in parts if not hole]
            allpts = np.concatenate(solid)
            x1, y1 = allpts.min(axis=0)
            x2, y2 = allpts.max(axis=0)
            if x2 < 0 or y2 < 0 or x1 >= w or y1 >= h:
                continue  # outside the camera view
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, solid, 1)
            holes = [p.round().astype(np.int32) for p, hole in parts if hole]
            if holes:
                cv2.fillPoly(mask, holes, 0)
            img_angle = self.layout.tray_angle_to_image((tool.x, tool.y), tool.angle)
            bx1, by1, bx2, by2 = max(int(x1), 0), max(int(y1), 0), min(int(x2), w), min(int(y2), h)
            out.append(Detection(track_id=tool.id, class_name=tool.name, confidence=tool.confidence,
                                 bbox=(int(x1), int(y1), int(x2), int(y2)), mask=mask.astype(bool),
                                 crop=frame[by1:by2, bx1:bx2], angle_deg=img_angle, angle_directed=True))
        return out
