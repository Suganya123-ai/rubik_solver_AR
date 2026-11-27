"""Make a stand-alone test set (like fresh_test) that training/select_model.py and training/eval.py can score.

    python -m training.make_test_set --data prints_v1 --out prints_test          # the `test` split of a built dataset
    python -m training.make_test_set --sessions <session> [<session> ...] --out prints_test   # reviewed frames of sessions

The 3D-print round: record the held-out clip with `--kind test` (tools/record_prints.sh, step 4), review every frame
of it by hand, build the dataset, then run the first form. select_model.py picks data/datasets/prints_test up by
itself. Never train on these frames.
"""
from __future__ import annotations

import argparse
import shutil
import sys

import yaml

from training.build_dataset import _write
from training.common import DATASETS, class_names, frames, load_label


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", help="built dataset whose `test` split becomes the test set")
    ap.add_argument("--sessions", nargs="+", help="... or these sessions' labelled frames")
    ap.add_argument("--status", nargs="+", default=["reviewed", "test"], help="label statuses to use (--sessions)")
    a = ap.parse_args()
    if bool(a.data) == bool(a.sessions):
        ap.error("give either --data or --sessions")

    out = DATASETS / a.out
    if out.exists():
        shutil.rmtree(out)
    names = class_names()
    n = inst = 0
    if a.data:
        src = DATASETS / a.data
        imgs = sorted((src / "images" / "test").glob("*.jpg"))
        if not imgs:
            print(f"{src} has no test split: record a session with --kind test, review it, rebuild the dataset")
            return 1
        names = list(yaml.safe_load((src / "data.yaml").read_text())["names"].values())
        for p in imgs:
            for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
                (out / sub / "val").mkdir(parents=True, exist_ok=True)
                f = src / sub / "test" / (p.stem + ext)
                if f.exists():
                    shutil.copyfile(f, out / sub / "val" / (p.stem + ext))
            lbl = src / "labels" / "test" / f"{p.stem}.txt"
            inst += len(lbl.read_text().split("\n")) if lbl.exists() and lbl.read_text().strip() else 0
            n += 1
    else:
        idx = {c: i for i, c in enumerate(names)}
        for s in a.sessions:
            for p in frames(s):
                lb = load_label(s, p)
                if not lb or lb.get("status") not in a.status:
                    continue
                insts = [i for i in lb["instances"] if i["cls"] in idx]
                _write(out, "val", f"{s}_{p.stem}", p, insts, idx)
                n += 1
                inst += len(insts)
        if not n:
            print("No labelled frames with status", a.status)
            return 1
    data = {"path": str(out), "train": "images/val", "val": "images/val", "names": dict(enumerate(names))}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"{out}: {n} frames, {inst} instruments")
    if n < 20:
        print("Fewer than 20 frames: scores will be noisy. Record a longer test clip if you can.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
