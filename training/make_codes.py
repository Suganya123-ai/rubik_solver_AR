"""Print DataMatrix labels for the mock instrument registry (config/mock/udi.yaml).

    python -m training.make_codes          # -> data/codes/labels.pdf (A4, ~14 mm wide codes with captions)

Stick a label on each demo instrument (flat part of the handle) to demo code reading.
"""
from __future__ import annotations

import sys

import cv2
import numpy as np
from PIL import Image

from app.config import ROOT
from app.udi import load_registry

PX_PER_MM = 10


def main() -> int:
    import zxingcpp

    reg = load_registry()
    page = np.full((297 * PX_PER_MM, 210 * PX_PER_MM), 255, np.uint8)
    size, gap, x0, y0 = 14 * PX_PER_MM, 26 * PX_PER_MM, 15 * PX_PER_MM, 15 * PX_PER_MM
    for i, (code, entry) in enumerate(reg.items()):
        img = np.asarray(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(code, zxingcpp.BarcodeFormat.DataMatrix), scale=8))
        k = max(size // img.shape[1], 1)  # whole pixels per module, keeps the code's (rectangular) shape
        img = cv2.resize(img, (img.shape[1] * k, img.shape[0] * k), interpolation=cv2.INTER_NEAREST)
        h, w = img.shape
        r, c = divmod(i, 6)
        x, y = x0 + c * (size + gap // 2), y0 + r * (size + gap)
        page[y:y + h, x:x + w] = img  # the page is white, which gives the quiet zone around the code
        cv2.putText(page, entry["serial"], (x, y + h + 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
        cv2.putText(page, entry["instrument"][:16], (x, y + h + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    out = ROOT / "data" / "codes"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(page).save(out / "labels.pdf", resolution=PX_PER_MM * 25.4)
    cv2.imwrite(str(out / "labels.png"), page)
    print(f"{out / 'labels.pdf'}: {len(reg)} codes. Print at 100% (actual size).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
