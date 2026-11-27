"""How well does photo matching name instruments it was never trained on? (HOSPI-Tools test set)

    python -m training.gallery_eval --shots 30

Enrols `shots` crops per instrument type from HOSPI train, names every HOSPI test crop, reports accuracy
overall and for the look-alike pairs.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict

import cv2

from app.identify.gallery import Gallery, square_crop
from training.import_hospi import CLASS_MAP, SRC

PAIRS = [("mayo_scissors", "metzenbaum_scissors"), ("scalpel_handle_3", "scalpel_handle_4"),
         ("bonney_forceps_toothed", "bonney_forceps_non_toothed"), ("crile_hemostat", "needle_holder"),
         ("mayo_scissors", "dressing_scissors")]


def crops(split: str) -> dict[str, list]:
    out = defaultdict(list)
    for lab in sorted((SRC / "labels" / split).glob("*.txt")):
        rows = [r.split() for r in lab.read_text().splitlines() if r.strip()]
        if len(rows) != 1:
            continue
        img = cv2.imread(str(SRC / "images" / split / (lab.stem + ".jpg")))
        h, w = img.shape[:2]
        c, x, y, bw, bh = map(float, rows[0])
        box = [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]
        out[CLASS_MAP[int(c)]].append(square_crop(img, box))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", type=int, default=30)
    ap.add_argument("--test-per-class", type=int, default=60)
    a = ap.parse_args()
    rng = random.Random(0)
    g = Gallery()
    for cls, cs in sorted(crops("train").items()):
        g.enroll(cls, rng.sample(cs, min(a.shots, len(cs))))
    conf: Counter = Counter()
    for cls, cs in sorted(crops("test").items()):
        for pred, _ in g.identify(rng.sample(cs, min(a.test_per_class, len(cs)))):
            conf[(cls, pred)] += 1
    total = sum(conf.values())
    correct = sum(v for (t, p), v in conf.items() if t == p)
    print(f"Photo matching with {a.shots} photos per instrument, {len({t for t, _ in conf})} types: "
          f"{correct}/{total} = {correct / total:.1%} named correctly")
    for x, y in PAIRS:
        n = sum(v for (t, _), v in conf.items() if t in (x, y))
        mixed = conf[(x, y)] + conf[(y, x)]
        print(f"  {x} vs {y}: confused {mixed} of {n}")
    for (t, p), v in sorted(conf.items(), key=lambda kv: -kv[1]):
        if t != p and v >= 2:
            print(f"  mistake: {t} -> {p}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
