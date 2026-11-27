"""Instrument silhouettes in tray millimetres.

Used to draw ghost outlines in slots and to render mock tools. Each part is a
polygon; `hole=True` parts (finger rings) are cut out when drawn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.config import InstrumentDef


@dataclass
class Part:
    pts: np.ndarray  # Nx2, tray mm
    hole: bool = False


def _circle(u: float, v: float, r: float, n: int = 18, reverse: bool = False) -> list[tuple[float, float]]:
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False)
    if reverse:
        angles = angles[::-1]
    return [(u + r * math.cos(a), v + r * math.sin(a)) for a in angles]


def _local_parts(shape: str, L: float, W: float) -> list[tuple[list[tuple[float, float]], bool]]:
    """Parts in local coords: u along the tool (handle -L/2 -> tip +L/2), v across."""
    h0, h1 = -L / 2, L / 2
    parts: list[tuple[list[tuple[float, float]], bool]] = []
    if shape in ("ringed", "scissors", "clip"):
        r = W * 0.24
        joint = h0 + L * (0.5 if shape == "scissors" else 0.45 if shape == "ringed" else 0.55)
        t = max(W * 0.06, 1.5)
        for s in (-1, 1):
            cv = s * (W / 2 - r)
            parts.append((_circle(h0 + r, cv, r), False))
            parts.append((_circle(h0 + r, cv, r * 0.6, reverse=True), True))
            parts.append(([(h0 + 1.6 * r, cv - t), (h0 + 1.6 * r, cv + t), (joint, s * t + t * 0.3),
                           (joint, s * t - t * 0.3)], False))
        jw = {"ringed": W * 0.09, "scissors": W * 0.13, "clip": W * 0.16}[shape]
        tip_w = 1.0 if shape != "clip" else 0.5
        parts.append(([(joint - 4, -jw), (joint + 4, -jw * 1.1), (h1, -tip_w), (h1, tip_w),
                       (joint + 4, jw * 1.1), (joint - 4, jw)], False))
    elif shape == "forceps":
        for s in (-1, 1):
            parts.append(([(h0, s * W / 2), (h0, s * (W / 2 - 3.5)), (h1, s * 0.4), (h1, s * 1.6)], False))
    elif shape == "scalpel":
        parts.append(([(h0, -W / 2), (h1 - 28, -W / 2), (h1 - 24, -W * 0.22), (h1, -W * 0.22),
                       (h1, W * 0.22), (h1 - 24, W * 0.22), (h1 - 28, W / 2), (h0, W / 2)], False))
    elif shape == "double_blade":
        b = W * 0.28
        parts.append(([(h0, -b), (h1, -b), (h1, b), (h0, b)], False))
        parts.append(([(h1 - 9, -b), (h1, -b), (h1, W * 0.75), (h1 - 9, W * 0.75)], False))
        parts.append(([(h0, b), (h0 + 7, b), (h0 + 7, -W * 0.6), (h0, -W * 0.6)], False))
    elif shape == "elevator":
        b = W * 0.3
        parts.append(([(h0 + W / 2, -b), (h1 - 14, -b), (h1 - 10, -W / 2), (h1, 0), (h1 - 10, W / 2),
                       (h1 - 14, b), (h0 + W / 2, b)], False))
        parts.append((_circle(h0 + W / 2, 0, W / 2), False))
    elif shape == "mirror":
        parts.append(([(h0, -3), (h1 - W + 2, -1.5), (h1 - W + 2, 1.5), (h0, 3)], False))
        parts.append((_circle(h1 - W / 2, 0, W / 2), False))
    elif shape == "probe":
        parts.append(([(h0, -W / 2), (h1 - 14, -1.2), (h1 - 14, 1.2), (h0, W / 2)], False))
        parts.append(([(h1 - 14, -1.2), (h1 - 3, -1.5), (h1, 4), (h1 - 2, 5), (h1 - 5, 0.5), (h1 - 14, 1.2)], False))
    else:  # flat
        parts.append(([(h0, -W / 2), (h1, -W / 2), (h1, W / 2), (h0, W / 2)], False))
    return parts


def _area_centroid(pts: np.ndarray) -> tuple[float, np.ndarray]:
    x, y = pts[:, 0], pts[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = cross.sum() / 2
    if abs(area) < 1e-9:
        return 0.0, pts.mean(axis=0)
    return abs(area), np.array([((x + xn) * cross).sum(), ((y + yn) * cross).sum()]) / (6 * area)


def _centered_parts(shape: str, L: float, W: float) -> list[tuple[np.ndarray, bool]]:
    """Local parts shifted so the origin is the area centroid, i.e. where a
    segmentation mask's centroid would be. Slot centres mean the same point."""
    parts = [(np.array(p, dtype=float), hole) for p, hole in _local_parts(shape, L, W)]
    total, acc = 0.0, np.zeros(2)
    for pts, hole in parts:
        area, c = _area_centroid(pts)
        sign = -1 if hole else 1
        total += sign * area
        acc += sign * area * c
    if total > 0:
        shift = acc / total
        parts = [(pts - shift, hole) for pts, hole in parts]
    return parts


def silhouette(inst: InstrumentDef, center_mm: tuple[float, float], angle_deg: float) -> list[Part]:
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), -math.sin(a)])  # along the tool, toward the tip (y down)
    n = np.array([math.sin(a), math.cos(a)])  # across
    c = np.array(center_mm, dtype=float)
    return [Part(c + uv[:, :1] * d + uv[:, 1:] * n, hole)
            for uv, hole in _centered_parts(inst.shape, inst.length_mm, inst.width_mm)]


def tip_point(inst: InstrumentDef, center_mm: tuple[float, float], angle_deg: float) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array(center_mm) + inst.length_mm / 2 * np.array([math.cos(a), -math.sin(a)])
