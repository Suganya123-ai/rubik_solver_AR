"""Instrument orientation from a segmentation mask.

The long axis comes from PCA of the mask pixels. Which end is the tip comes from where the mass
sits along that axis: for most instruments the handle end (finger rings, wide grip) is heavier,
so the tip is the lighter end. Per-instrument `tip_rule` in config/instruments:
  handle_heavy (default) · tip_heavy (e.g. mouth mirror: the round head is at the tip)
  symmetric (double-ended tools: only the axis matters)
"""
from __future__ import annotations

import math

import numpy as np

MIN_SKEW = 0.03  # mass offset (fraction of length) needed to trust the tip direction


def estimate_pose(mask: np.ndarray, tip_rule: str = "handle_heavy") -> tuple[float, bool] | None:
    """Returns (image-space angle pointing handle -> tip, directed?) or None."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    step = max(len(xs) // 6000, 1)
    pts = np.stack([xs[::step], ys[::step]], axis=1).astype(np.float32)
    mean = pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((pts - mean).T))
    axis = vecs[:, -1]
    t = (pts - mean) @ axis  # position of each pixel along the axis
    lo, hi = float(t.min()), float(t.max())
    length = max(hi - lo, 1.0)
    offset = (0.0 - (lo + hi) / 2) / length  # mass centre relative to the middle of the extent
    directed = tip_rule != "symmetric" and abs(offset) >= MIN_SKEW
    # offset < 0: mass sits toward `lo`. handle_heavy -> the handle is at lo, the tip toward +axis.
    toward_plus = offset < 0 if tip_rule != "tip_heavy" else offset > 0
    vx, vy = (axis if toward_plus else -axis)
    return math.degrees(math.atan2(-vy, vx)), directed
