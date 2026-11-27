"""Real-size check: measure each instrument's length in mm on the calibrated tray and compare with the
nominal lengths in config/instruments. A "Kelly" that measures like a mosquito gets a note.
Nominal lengths are catalogue values: replace them with your own instruments' measured lengths.
"""
from __future__ import annotations

import numpy as np

from app.config import InstrumentDef
from app.layout import TrayLayout


def length_mm(mask: np.ndarray, bbox, layout: TrayLayout) -> float | None:
    """Length along the instrument's long axis, in tray millimetres (perspective-correct)."""
    x1, y1, x2, y2 = (int(v) for v in bbox)
    sub = mask[max(y1, 0):y2 + 1, max(x1, 0):x2 + 1]
    ys, xs = np.nonzero(sub)
    if len(xs) < 20:
        return None
    pts = np.stack([xs + max(x1, 0), ys + max(y1, 0)], 1).astype(np.float32)
    step = max(len(pts) // 4000, 1)
    pts = pts[::step]
    mean = pts.mean(0)
    _, vecs = np.linalg.eigh(np.cov((pts - mean).T))
    axis = vecs[:, -1]
    t = (pts - mean) @ axis
    ends = np.stack([mean + axis * t.min(), mean + axis * t.max()])
    a, b = layout.px_to_mm(ends)
    return float(np.linalg.norm(a - b))


def size_note(name: str, measured: float | None, instruments: dict[str, InstrumentDef], family: dict[str, str],
              tol_own: float = 0.06) -> str:
    """'' if the size fits. A note when the length is > tol_own off the expected size AND at least twice as
    close to a same-family look-alike whose size differs by >= 10 % (Kelly 140 vs mosquito 125 mm: yes;
    Kelly 140 vs needle holder 150 mm: too close - on the paper kit single readings wobble by that much)."""
    inst = instruments.get(name)
    if measured is None or inst is None:
        return ""
    own_err = abs(measured - inst.length_mm) / inst.length_mm
    if own_err <= tol_own:
        return ""
    fam = family.get(name)
    errs = [(abs(measured - o.length_mm) / o.length_mm, o) for o in instruments.values()
            if o.id != name and family.get(o.id) == fam
            and abs(o.length_mm - inst.length_mm) / inst.length_mm >= 0.10]  # sizes too close to tell apart
    if errs:
        e = min(err for err, _ in errs)
        tied = sorted({o.name for err, o in errs if err - e < 1e-9})  # look-alikes of the same length
        if e <= own_err / 2:
            L = next(o.length_mm for err, o in errs if err - e < 1e-9)
            return f"size {measured:.0f} mm fits a {' or '.join(tied)} ({L:.0f} mm) better"
    if own_err > 0.2:
        return f"size {measured:.0f} mm doesn't match ({inst.length_mm:.0f} mm expected)"
    return ""

