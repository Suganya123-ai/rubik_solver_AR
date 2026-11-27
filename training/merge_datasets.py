"""Merge YOLO-seg datasets into one, unifying class names (same name = same class).

    python -m training.merge_datasets --out public hospi dental
"""
from __future__ import annotations

import argparse
import shutil
import sys

import yaml

from training.common import DATASETS


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("sources", nargs="+")
    a = ap.parse_args()
    metas = {s: yaml.safe_load((DATASETS / s / "data.yaml").read_text()) for s in a.sources}
    names = sorted({n for m in metas.values() for n in m["names"].values()})
    idx = {n: i for i, n in enumerate(names)}
    out = DATASETS / a.out
    if out.exists():
        shutil.rmtree(out)
    for s, m in metas.items():
        remap = {int(k): idx[v] for k, v in m["names"].items()}
        for split in ("train", "val", "test"):
            src_img = DATASETS / s / "images" / split
            if not src_img.exists():
                continue
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            for img in src_img.glob("*.jpg"):
                lab = DATASETS / s / "labels" / split / (img.stem + ".txt")
                lines = [f"{remap[int(r.split()[0])]} {r.split(' ', 1)[1]}" for r in lab.read_text().splitlines() if r.strip()]
                shutil.copyfile(img, out / "images" / split / f"{s}_{img.name}")
                (out / "labels" / split / f"{s}_{img.stem}.txt").write_text("\n".join(lines))
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(names)), "source": " + ".join(m.get("source", s) for s, m in metas.items())},
        sort_keys=False))
    print(f"Saved {out}: {len(names)} classes from {', '.join(a.sources)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
