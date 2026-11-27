"""After copying data/ to a new machine or folder: point every dataset at its new place.

    python -m tools.fix_dataset_paths            # fix
    python -m tools.fix_dataset_paths --check    # only report what is wrong

Each data/datasets/**/data.yaml stores its folder as an absolute `path:` (Ultralytics needs it), and the older
round datasets (paper_v5h ... paper_v7) contain absolute symbolic links. Both still point at the old machine
after a copy. This rewrites `path:` and re-points links that lead into an old .../data/datasets/ folder.
(tools/pack_handover.sh copies links as real files, so after that only `path:` needs fixing.)
"""
from __future__ import annotations

import argparse
import os
import sys

import yaml

from app.config import ROOT

DATASETS = ROOT / "data" / "datasets"
MARK = "/data/datasets/"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not DATASETS.exists():
        print(f"{DATASETS} does not exist: copy the handover data first (see docs/HANDOVER.md)")
        return 1
    yamls = fixed = links = relinked = broken = 0
    for y in sorted(DATASETS.rglob("data.yaml")):
        yamls += 1
        d = yaml.safe_load(y.read_text())
        if d.get("path") != str(y.parent):
            fixed += 1
            if not a.check:
                d["path"] = str(y.parent)
                y.write_text(yaml.safe_dump(d, sort_keys=False))
    for dirpath, dirnames, filenames in os.walk(DATASETS):
        for n in dirnames + filenames:
            p = os.path.join(dirpath, n)
            if not os.path.islink(p):
                continue
            links += 1
            t = os.readlink(p)
            if os.path.exists(p):
                continue
            if MARK in t:
                new = str(DATASETS) + "/" + t.split(MARK, 1)[1]
                if os.path.exists(new):
                    relinked += 1
                    if not a.check:
                        os.unlink(p)
                        os.symlink(new, p)
                    continue
            broken += 1
    verb = "need fixing" if a.check else "fixed"
    print(f"{yamls} data.yaml files, {fixed} {verb}; {links} links, {relinked} {verb}, {broken} broken (target missing)")
    if broken:
        print("Broken links: that dataset was copied without the one it links into. Copy it with links followed "
              "(rsync -aL) or rebuild it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
