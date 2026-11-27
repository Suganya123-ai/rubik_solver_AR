"""Turn reviewed labels into a YOLO-seg dataset, plus cut-and-paste practice scenes.

    python -m training.build_dataset --name v1 --synthetic 1500

Splits (no frame leaks between them):
  test  = every `test` session (recorded on another day / lighting) - only for measuring accuracy
  val   = ~15% of each training session, taken as whole blocks of consecutive frames
  train = the rest + synthetic scenes
Synthetic scenes: instrument cut-outs from reviewed frames, rotated (never resized: real size is a
clue for look-alikes) and pasted onto empty-mat frames, with overlaps. Labels are exact.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from training.common import DATASETS, SessionMeta, class_names, frames, load_label, mask_to_poly, poly_to_mask, sessions

BLOCK = 10  # frames per val block (neighbouring frames look alike: keep them on one side)


def _yolo_line(cls_idx: int, poly: list[list[float]], w: int, h: int) -> str:
    pts = " ".join(f"{min(max(x / w, 0), 1):.5f} {min(max(y / h, 0), 1):.5f}" for x, y in poly)
    return f"{cls_idx} {pts}"


def _write(out: Path, split: str, name: str, img: np.ndarray | Path, insts: list[dict], idx: dict[str, int]) -> None:
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    dst = out / "images" / split / f"{name}.jpg"
    if isinstance(img, Path):
        shutil.copyfile(img, dst)
        h, w = cv2.imread(str(img)).shape[:2]
    else:
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        h, w = img.shape[:2]
    lines = [_yolo_line(idx[i["cls"]], i["poly"], w, h) for i in insts if i["cls"] in idx]
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))


def reviewed(meta: SessionMeta) -> list[tuple[Path, dict]]:
    out = []
    for p in frames(meta.session):
        lb = load_label(meta.session, p)
        if lb and lb.get("status") == "reviewed":
            out.append((p, lb))
    return out


# ---- synthetic cut-and-paste ----------------------------------------------------------------
def collect_cutouts(items: list[tuple[Path, dict]], max_per_class: int = 400, seed: int = 0) -> dict[str, list]:
    rng = random.Random(seed)
    by_cls: dict[str, list] = {}
    rng.shuffle(items)
    for path, lb in items:
        img = None
        for inst in lb["instances"]:
            if len(by_cls.setdefault(inst["cls"], [])) >= max_per_class:
                continue
            img = cv2.imread(str(path)) if img is None else img
            h, w = img.shape[:2]
            m = poly_to_mask(inst["poly"], (h, w))
            ys, xs = np.nonzero(m)
            if len(xs) < 200 or xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1:
                continue  # skip tiny or cut-off instruments
            x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            crop, cm = img[y1:y2, x1:x2], m[y1:y2, x1:x2]
            skin = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (0, 48, 60), (25, 200, 255)) > 0
            if (skin & (cm > 0)).sum() > 0.04 * cm.sum():
                continue  # held in a hand: pasting fingers would teach "skin = instrument"
            by_cls[inst["cls"]].append((crop.copy(), cm.copy()))
    for cls, cuts in by_cls.items():  # lifted tools look bigger (closer to the camera): keep real-size ones
        sizes = [max(c[1].shape) for c in cuts]
        if sizes:
            med = float(np.median(sizes))
            by_cls[cls] = [c for c, sz in zip(cuts, sizes) if 0.8 * med <= sz <= 1.25 * med]
    return by_cls


def _rotate(crop: np.ndarray, mask: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = mask.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    c = cv2.warpAffine(crop, M, (nw, nh), flags=cv2.INTER_LINEAR)
    m = cv2.warpAffine(mask.astype(np.uint8), M, (nw, nh), flags=cv2.INTER_NEAREST) > 0
    return c, m


def synth_scene(bg: np.ndarray, cutouts: dict[str, list], rng: random.Random, n_min: int = 4,
                n_max: int = 12) -> tuple[np.ndarray, list[dict]]:
    img = bg.copy()
    h, w = img.shape[:2]
    gain = rng.uniform(0.85, 1.15)
    placed: list[tuple[str, np.ndarray]] = []
    classes = [c for c, v in cutouts.items() if v]
    for _ in range(rng.randint(n_min, n_max)):
        cls = rng.choice(classes)  # uniform over classes = balanced data
        crop, mask = rng.choice(cutouts[cls])
        crop, mask = _rotate(crop, mask, rng.uniform(0, 360))
        ch, cw = mask.shape
        if ch >= h or cw >= w:
            continue
        x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
        full = np.zeros((h, w), bool)
        full[y:y + ch, x:x + cw] = mask
        region = img[y:y + ch, x:x + cw]
        piece = np.clip(crop.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        region[mask] = piece[mask]
        placed = [(c, m & ~full) for c, m in placed]  # the new tool hides what's under it
        placed.append((cls, full))
    insts = []
    for cls, m in placed:
        if m.sum() < 300:
            continue
        poly = mask_to_poly(m)
        if poly:
            insts.append({"cls": cls, "poly": poly})
    img = cv2.GaussianBlur(img, (3, 3), 0) if rng.random() < 0.3 else img
    return img, insts


# ---- main -----------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v1")
    ap.add_argument("--synthetic", type=int, default=1500, help="number of cut-and-paste scenes")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    names = class_names()
    idx = {n: i for i, n in enumerate(names)}
    out = DATASETS / a.name
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(a.seed)
    counts: dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}
    nimg: Counter = Counter()
    train_items: list[tuple[Path, dict]] = []

    for meta in sessions():
        if meta.kind == "empty":
            continue
        items = reviewed(meta)
        nblocks = (len(items) + BLOCK - 1) // BLOCK
        val_blocks = {b for b in range(nblocks) if random.Random(f"{meta.session}:{b}").random() < a.val_frac}
        if nblocks and len(val_blocks) > max(1, nblocks // 4):  # a short session never goes (mostly) to val
            val_blocks = set(sorted(val_blocks)[:max(1, nblocks // 4)])
        if nblocks == 1:
            val_blocks = set()
        for k, (path, lb) in enumerate(items):
            if meta.kind == "test":
                split = "test"
            else:
                split = "val" if k // BLOCK in val_blocks else "train"
            _write(out, split, f"{meta.session}_{path.stem}", path, lb["instances"], idx)
            nimg[split] += 1
            counts[split].update(i["cls"] for i in lb["instances"])
            if split == "train":
                train_items.append((path, lb))

    if a.synthetic and train_items:
        cutouts = collect_cutouts(list(train_items), seed=a.seed)
        bgs = [cv2.imread(str(p)) for m in sessions("empty") for p in frames(m.session)[:10]]
        bgs = [b for b in bgs if b is not None]
        if bgs and cutouts:
            for k in range(a.synthetic):
                img, insts = synth_scene(rng.choice(bgs), cutouts, rng)
                _write(out, "train", f"synth_{k:05d}", img, insts, idx)
                nimg["train"] += 1
                counts["train"].update(i["cls"] for i in insts)
        else:
            print("No empty-mat frames or cut-outs: skipped synthetic scenes")

    if not nimg["val"] and nimg["train"]:  # tiny datasets: borrow a few train images for val
        for p in sorted((out / "images" / "train").glob("*.jpg"))[:max(1, nimg["train"] // 10)]:
            for sub, ext in (("images", ".jpg"), ("labels", ".txt")):
                (out / sub / "val").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(out / sub / "train" / (p.stem + ext), out / sub / "val" / (p.stem + ext))
            nimg["val"] += 1
    data = {"path": str(out), "train": "images/train", "val": "images/val", "names": dict(enumerate(names))}
    if nimg["test"]:
        data["test"] = "images/test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    print(f"Dataset {out}")
    print(f"{'class':<24}{'train':>8}{'val':>8}{'test':>8}")
    for n in names:
        print(f"{n:<24}{counts['train'][n]:>8}{counts['val'][n]:>8}{counts['test'][n]:>8}")
    print(f"{'images':<24}{nimg['train']:>8}{nimg['val']:>8}{nimg['test']:>8}")
    low = [n for n in names if 0 < counts["train"][n] < 150]
    if low:
        print("Fewer than 150 training examples:", ", ".join(low))
    if not nimg["test"]:
        print("No test session yet: record one with --kind test before trusting accuracy numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
