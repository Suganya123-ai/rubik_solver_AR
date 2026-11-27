"""Print a tray mat at real size (zone borders + labels), tiled over A4 sheets.

    python -m training.make_mat --tray basic_general_surgery          # -> data/mats/<tray>.pdf + .png
    python -m training.make_mat --tray oral_surgery --background white

Print at 100% / "actual size" (no fit-to-page), trim along the grey cut lines, tape the sheets together.
A matte blue background gives steel the best contrast; `white` saves ink (lay it on a blue towel instead
of using it as the background). No instrument outlines are printed on purpose: the model could learn
to "see" printed silhouettes as instruments.
"""
from __future__ import annotations

import argparse
import math
import sys

import cv2
import numpy as np
from PIL import Image

from app.config import ROOT, load_trays

PX_PER_MM = 10  # 254 dpi
A4 = (210, 297)
MARGIN = 10  # mm unprintable border on each page


def hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def render(tray, background: str) -> np.ndarray:
    w, h = (int(v * PX_PER_MM) for v in tray.size_mm)
    bg = (150, 95, 45) if background == "blue" else (255, 255, 255)  # BGR
    line = (255, 255, 255) if background == "blue" else (40, 40, 40)
    img = np.full((h, w, 3), bg, np.uint8)
    for z in tray.zones.values():
        x, y, zw, zh = (int(v * PX_PER_MM) for v in z.rect)
        cv2.rectangle(img, (x + 20, y + 20), (x + zw - 20, y + zh - 20), hex_bgr(z.color), 25)
        cv2.putText(img, f"{z.label}  {z.name}", (x + 60, y + 130), cv2.FONT_HERSHEY_DUPLEX, 3.2, line, 6, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), line, 30)
    cv2.putText(img, f"{tray.name}  ({tray.size_mm[0]:.0f} x {tray.size_mm[1]:.0f} mm)", (60, h - 60),
                cv2.FONT_HERSHEY_DUPLEX, 2.0, line, 4, cv2.LINE_AA)
    return img


def tile(img: np.ndarray) -> list[Image.Image]:
    """Split into A4 portrait pages; each tile keeps a printable margin and grey cut lines."""
    tw, th = (A4[0] - 2 * MARGIN) * PX_PER_MM, (A4[1] - 2 * MARGIN) * PX_PER_MM
    h, w = img.shape[:2]
    pages = []
    cols, rows = math.ceil(w / tw), math.ceil(h / th)
    for r in range(rows):
        for c in range(cols):
            page = np.full((A4[1] * PX_PER_MM, A4[0] * PX_PER_MM, 3), 255, np.uint8)
            part = img[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            y0, x0 = MARGIN * PX_PER_MM, MARGIN * PX_PER_MM
            page[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = part
            cv2.rectangle(page, (x0 - 1, y0 - 1), (x0 + part.shape[1], y0 + part.shape[0]), (160, 160, 160), 2)
            cv2.putText(page, f"row {r + 1}/{rows}  col {c + 1}/{cols}", (x0, y0 - 20), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (120, 120, 120), 2)
            pages.append(Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)))
    return pages


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    trays = load_trays()
    ap.add_argument("--tray", choices=list(trays), required=True)
    ap.add_argument("--background", choices=("blue", "white"), default="blue")
    a = ap.parse_args()
    img = render(trays[a.tray], a.background)
    out = ROOT / "data" / "mats"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{a.tray}.png"), img)
    pages = tile(img)
    pages[0].save(out / f"{a.tray}.pdf", save_all=True, append_images=pages[1:], resolution=PX_PER_MM * 25.4)
    print(f"{out / (a.tray + '.pdf')}: {len(pages)} A4 pages. Print at 100% (actual size).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
