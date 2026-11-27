"""Get a built dataset ready for a fine-tuning round, the way the app's current model was made (rounds 1-4).

    python -m training.prepare_round --data prints_v1 --out prints_v1h
    python -m training.prepare_round --data prints_v1 --out prints_v1h --include paper_v7:synthheld_ --hard 0.3

Steps (each can be switched off):
  1. --exclude-val paper_v3   drop training pictures that are in paper_v3's validation split. That split is the
                              "clean" test set of training/select_model.py; build_dataset re-splits every time, so
                              without this some of those frames would end up in training.
  2. --oversample-mixed 8     real full-tray frames (mixed sessions) are used 8 times: there are few of them and they
                              are the hardest (overlaps, hands).
  3. --include DATASET:PREFIX add the training pictures of another dataset whose names start with PREFIX, e.g.
                              paper_v7:synthheld_ = the 1,600 scenes of tools in real hands from round 4.
  4. --hard 0.3               30% of the training pictures get a camera problem (motion blur, focus blur,
                              dark + noise + JPEG, low resolution; a quarter of them two at once). This is what made
                              the model robust to a moving head-worn camera. Validation stays clean.
Pictures are hard-linked where possible (no extra disk space, nothing that breaks when the folder is copied).
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

from training.common import DATASETS


def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src.resolve(), dst)
    except OSError:
        shutil.copyfile(src, dst)


def _motion(f, rng):
    n = int(rng.integers(7, 33))
    k = np.zeros((n, n), np.float32)
    k[n // 2, :] = 1
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((n / 2 - .5, n / 2 - .5), float(rng.uniform(0, 180)), 1), (n, n))
    return cv2.filter2D(f, -1, k / max(k.sum(), 1e-6))


def _focus(f, rng):
    return cv2.GaussianBlur(f, (0, 0), float(rng.uniform(1.5, 4.5)))


def _dark(f, rng):
    g = f.astype(np.float32) * rng.uniform(0.4, 0.8) + rng.normal(0, rng.uniform(5, 18), f.shape)
    g = np.clip(g, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 60))])[1], 1)


def _low(f, rng):
    h, w = f.shape[:2]
    s = rng.uniform(0.25, 0.5)
    return cv2.resize(cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), (w, h))


OPS, P = [_motion, _focus, _dark, _low], [0.35, 0.2, 0.3, 0.15]  # same mix as rounds 3b and 4


def harden(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = OPS[rng.choice(len(OPS), p=P)](img, rng)
    if rng.random() < 0.25:  # sometimes two problems at once (a moving tool in poor light)
        img = OPS[rng.choice(len(OPS), p=P)](img, rng)
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset built by training.build_dataset (data/datasets/<name>)")
    ap.add_argument("--out", required=True, help="name of the prepared dataset")
    ap.add_argument("--exclude-val", default="paper_v3", help="'' = keep everything")
    ap.add_argument("--oversample-mixed", type=int, default=8)
    ap.add_argument("--include", action="append", default=[], metavar="DATASET:PREFIX")
    ap.add_argument("--hard", type=float, default=0.3, help="share of training pictures made hard (0 = none)")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    src, out = DATASETS / a.data, DATASETS / a.out
    if not (src / "data.yaml").exists():
        print(f"No dataset {src}: build it first (python -m training.build_dataset --name {a.data})")
        return 1
    if out.exists():
        shutil.rmtree(out)
    excl: set[str] = set()
    if a.exclude_val:
        v = DATASETS / a.exclude_val / "images" / "val"
        if v.exists():
            excl = {p.name for p in v.iterdir()}
        else:
            print(f"warning: {v} not found, nothing excluded (select_model's clean score may be optimistic)")
    rng = np.random.default_rng(a.seed)

    # (split, image, label, new stem)
    items: list[tuple[str, Path, Path, str]] = []
    removed = mixed = 0
    for split in ("train", "val", "test"):
        for p in sorted((src / "images" / split).glob("*.jpg")):
            lbl = src / "labels" / split / f"{p.stem}.txt"
            if split == "train" and p.name in excl:
                removed += 1
                continue
            reps = a.oversample_mixed if split == "train" and "_mixed_" in p.name else 1
            mixed += reps > 1
            items += [(split, p, lbl, p.stem if r == 0 else f"{p.stem}_rep{r}") for r in range(max(reps, 1))]
    added = 0
    for spec in a.include:
        name, _, prefix = spec.partition(":")
        d = DATASETS / name / "images" / "train"
        if not d.exists():
            print(f"warning: {d} not found, --include {spec} skipped")
            continue
        for p in sorted(d.glob(f"{prefix}*.jpg")):
            items.append(("train", p, DATASETS / name / "labels" / "train" / f"{p.stem}.txt", f"{name}_{p.stem}"))
            added += 1

    hard = 0
    for split, p, lbl, stem in items:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        dst = out / "images" / split / f"{stem}.jpg"
        img = cv2.imread(str(p)) if split == "train" and rng.random() < a.hard else None
        if img is not None:
            cv2.imwrite(str(dst), harden(img, rng), [cv2.IMWRITE_JPEG_QUALITY, 92])
            hard += 1
        else:
            _link(p, dst)
        if lbl.exists():
            shutil.copyfile(lbl, out / "labels" / split / f"{stem}.txt")

    data = yaml.safe_load((src / "data.yaml").read_text())
    data["path"] = str(out)
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    n = {s: len(list((out / "images" / s).glob("*.jpg"))) for s in ("train", "val", "test") if (out / "images" / s).exists()}
    print(f"{a.out}: {n}; removed {removed} {a.exclude_val or '-'} val frames from train, {mixed} mixed frames "
          f"x{a.oversample_mixed}, {added} pictures included, {hard} made hard")
    return 0


if __name__ == "__main__":
    sys.exit(main())
