"""paper_v7 = paper_v6m + synthetic scenes of what went wrong live on 24 Nov:
  - a tool held in a real hand: closer to the camera (bigger), slightly tilted, sometimes motion-blurred, partly
    hidden by fingers (hands cut out of the recordings with MediaPipe + skin colour);
  - tools overlapping each other (e.g. the two towel clamps in the Draping section).
Plus held_test: the same kind of scenes built ONLY from material training never sees (tool cut-outs from the
validation frames, hands from the fresh-test part of the 24 Nov clip, other empty-mat frames) - an honest
check of the new cases. Validation stays clean (paper_v3 val) so models stay comparable."""
import glob, os, random, shutil, sys
sys.path.insert(0, ".")
import cv2, numpy as np
import yaml
from training.common import mask_to_poly

R = random.Random(7)
SRC, DST, TEST = "data/datasets/paper_v6m", "data/datasets/paper_v7", "data/datasets/held_test"
NAMES = yaml.safe_load(open(f"{SRC}/data.yaml"))["names"]
N_TRAIN, N_TEST = 1600, 200
FRESH = "20261124_003637_mixed_basic_general_surgery"


def read_yolo(lbl, w, h):
    out = []
    for line in open(lbl).read().split("\n"):
        v = line.split()
        if len(v) >= 7:
            poly = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
            out.append((NAMES[int(v[0])], poly))
    return out


def skin(img):
    return cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (0, 48, 60), (25, 200, 255)) > 0


def tool_cutouts(img_paths, lbl_dir, per_class=150):
    by = {}
    paths = list(img_paths)
    R.shuffle(paths)
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        lbl = f"{lbl_dir}/{stem}.txt"
        if not os.path.exists(lbl):
            continue
        img = None
        for cls, poly in read_yolo(lbl, 1920, 1080):
            if len(by.setdefault(cls, [])) >= per_class:
                continue
            img = cv2.imread(p) if img is None else img
            if img is None or img.shape[:2] != (1080, 1920):
                break
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [poly], 1)
            ys, xs = np.nonzero(m)
            if len(xs) < 400 or xs.min() <= 1 or ys.min() <= 1 or xs.max() >= 1918 or ys.max() >= 1078:
                continue
            x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            crop, cm = img[y1:y2, x1:x2].copy(), m[y1:y2, x1:x2] > 0
            if (skin(crop) & cm).sum() > 0.04 * cm.sum():
                continue  # already in a hand
            by[cls].append((crop, cm))
    return {k: v for k, v in by.items() if v}


BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def hand_cutouts(frame_paths, limit=250):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="weights/hand_landmarker.task"),
        running_mode=vision.RunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=0.5))
    out = []
    paths = list(frame_paths)
    R.shuffle(paths)
    for p in paths:
        if len(out) >= limit:
            break
        img = cv2.imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        for pts in res.hand_landmarks:
            P = np.array([[q.x * w, q.y * h] for q in pts], np.float32)
            # the hand's own shape from its joints (not a hull: that takes in the floor, the mat and whatever
            # paper tool the hand holds): palm polygon + thick lines along each finger
            palm = float(np.linalg.norm(P[5] - P[17]))
            if palm < 20:
                continue
            region = np.zeros((h, w), np.uint8)
            cv2.fillPoly(region, [P[[0, 1, 2, 5, 9, 13, 17]].astype(np.int32)], 1)
            th = max(int(0.32 * palm), 6)
            for a, b in BONES:
                cv2.line(region, tuple(P[a].astype(int)), tuple(P[b].astype(int)), 1, th)
            for k in (4, 8, 12, 16, 20):
                cv2.circle(region, tuple(P[k].astype(int)), th // 2, 1, -1)
            m = (region > 0) & skin(img)
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
            if n < 2:
                continue
            k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m = lab == k
            area = int(m.sum())
            ys, xs = np.nonzero(m)
            if area < 3000 or area > 120000 or area < 0.45 * (region > 0).sum():
                continue  # tiny, or the joints' shape is mostly not skin (bad landmarks / glove of paper)
            x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            grip = (P[4] + P[8]) / 2 - [x1, y1]
            out.append((img[y1:y2, x1:x2].copy(), m[y1:y2, x1:x2], grip))
    return out


def warp_tool(crop, mask, scale, tilt):
    h, w = mask.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = tilt * np.float32([[R.uniform(-1, 1) * w, R.uniform(-1, 1) * h] for _ in range(4)])
    dst = (src + j) * scale
    dst -= dst.min(0)
    W, H = int(dst[:, 0].max()) + 2, int(dst[:, 1].max()) + 2
    M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    c = cv2.warpPerspective(crop, M, (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpPerspective(mask.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    return c, m


def rotate(crop, mask, angle):
    h, w = mask.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return (cv2.warpAffine(crop, M, (nw, nh)), cv2.warpAffine(mask.astype(np.uint8), M, (nw, nh),
                                                              flags=cv2.INTER_NEAREST) > 0)


def motion(crop):
    L = R.randint(5, 21)
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - .5, L / 2 - .5), R.uniform(0, 180), 1), (L, L))
    return cv2.filter2D(crop, -1, k / max(k.sum(), 1e-6))


def paste(img, crop, mask, x, y):
    h, w = img.shape[:2]
    ch, cw = mask.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + cw, w), min(y + ch, h)
    if x1 <= x0 or y1 <= y0:
        return None
    sub = mask[y0 - y:y1 - y, x0 - x:x1 - x]
    img[y0:y1, x0:x1][sub] = crop[y0 - y:y1 - y, x0 - x:x1 - x][sub]
    full = np.zeros((h, w), bool)
    full[y0:y1, x0:x1] = sub
    return full


def scene(bg, tools, hands):
    img = bg.copy()
    h, w = img.shape[:2]
    placed = []  # (cls, mask, original area)
    classes = list(tools)

    def add(cls, crop, mask, x, y):
        full = paste(img, crop, mask, x, y)
        if full is None:
            return
        for i, (c, m, a) in enumerate(placed):
            placed[i] = (c, m & ~full, a)  # the new one lies on top
        placed.append((cls, full, int(full.sum())))
        return full

    for _ in range(R.randint(3, 8)):  # tools lying around (on the mat or the floor)
        cls = R.choice(classes)
        crop, mask = rotate(*R.choice(tools[cls]), R.uniform(0, 360))
        add(cls, crop, mask, R.randint(-20, w - mask.shape[1] + 20), R.randint(-20, h - mask.shape[0] + 20))
    if placed and R.random() < 0.5:  # an overlapping neighbour (often the same kind, like the two towel clamps)
        cls0, m0, _ = R.choice(placed)
        ys, xs = np.nonzero(m0)
        if len(xs):
            cls = cls0 if R.random() < 0.5 else R.choice(classes)
            crop, mask = rotate(*R.choice(tools[cls]), R.uniform(0, 360))
            i = R.randrange(len(xs))
            add(cls, crop, mask, xs[i] - mask.shape[1] // 2 + R.randint(-40, 40),
                ys[i] - mask.shape[0] // 2 + R.randint(-40, 40))
    for _ in range(R.choice((1, 1, 2))):  # held in a hand
        cls = R.choice(classes)
        s = R.uniform(1.05, 1.4)
        crop, mask = rotate(*R.choice(tools[cls]), R.uniform(0, 360))
        crop, mask = warp_tool(crop, mask, s, R.uniform(0.0, 0.08))
        if R.random() < 0.5:
            crop = motion(crop)
        x, y = R.randint(0, max(w - mask.shape[1], 1)), R.randint(0, max(h - mask.shape[0], 1))
        full = add(cls, crop, mask, x, y)
        if full is None or not hands:
            continue
        hc, hm, grip = R.choice(hands)
        hs = s * R.uniform(0.9, 1.1)
        hc = cv2.resize(hc, None, fx=hs, fy=hs)
        hm = cv2.resize(hm.astype(np.uint8), (hc.shape[1], hc.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        grip = grip * hs
        ys, xs = np.nonzero(full)
        i = R.randrange(len(xs))
        hx, hy = int(xs[i] - grip[0]), int(ys[i] - grip[1])
        hand = paste(img, hc, hm, hx, hy)
        if hand is not None:
            placed[:] = [(c, m & ~hand, a) for c, m, a in placed]
    insts = []
    for cls, m, a in placed:
        if m.sum() < 400 or m.sum() < 0.25 * a:
            continue  # mostly hidden: no label
        poly = mask_to_poly(m)
        if poly:
            insts.append((cls, poly))
    if R.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), R.uniform(0.6, 1.5))
    return img, insts


def write(out, split, name, img, insts):
    os.makedirs(f"{out}/images/{split}", exist_ok=True)
    os.makedirs(f"{out}/labels/{split}", exist_ok=True)
    h, w = img.shape[:2]
    cv2.imwrite(f"{out}/images/{split}/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    idx = {n: i for i, n in NAMES.items()}
    with open(f"{out}/labels/{split}/{name}.txt", "w") as f:
        for cls, poly in insts:
            f.write(f"{idx[cls]} " + " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in poly) + "\n")


def main():
    # training material: real (not made-hard, not synthetic) training frames, hands from all but the fresh clip
    real_train = [p for p in glob.glob(f"{SRC}/images/train/*.jpg")
                  if os.path.islink(p) and not os.path.basename(p).startswith("synth")]
    tools_tr = tool_cutouts(real_train, f"{SRC}/labels/train")
    caps = sorted(glob.glob("data/captures/*/frames/*.jpg"))
    hands_tr = hand_cutouts([p for p in caps if FRESH not in p])
    fresh = sorted(glob.glob(f"data/captures/{FRESH}/frames/*.jpg"))
    hands_te = hand_cutouts(fresh[74:], limit=60)
    val_imgs = glob.glob(f"{SRC}/images/val/*.jpg")
    tools_te = tool_cutouts(val_imgs, f"{SRC}/labels/val", per_class=40)
    empt = sorted(glob.glob("data/captures/*empty*/frames/*.jpg"))
    e24 = [p for p in empt if "20261124" in p]
    bg_tr = [cv2.imread(p) for p in [p for p in empt if "20261122" in p] + e24[:10]]
    bg_te = [cv2.imread(p) for p in e24[10:]]
    print(f"cut-outs: train {sum(map(len, tools_tr.values()))} in {len(tools_tr)} classes, "
          f"test {sum(map(len, tools_te.values()))} in {len(tools_te)} classes; hands: train {len(hands_tr)}, "
          f"test {len(hands_te)}; backgrounds: train {len(bg_tr)}, test {len(bg_te)}", flush=True)

    # paper_v7 = paper_v6m (links) + the new scenes
    if os.path.exists(DST):
        shutil.rmtree(DST)
    os.makedirs(f"{DST}/images/train")
    for p in glob.glob(f"{SRC}/images/train/*"):
        os.symlink(os.path.realpath(p), f"{DST}/images/train/{os.path.basename(p)}")
    shutil.copytree(f"{SRC}/labels/train", f"{DST}/labels/train")
    shutil.copytree(f"{SRC}/labels/val", f"{DST}/labels/val")
    os.symlink(os.path.realpath(f"{SRC}/images/val"), f"{DST}/images/val")
    for k in range(N_TRAIN):
        img, insts = scene(R.choice(bg_tr), tools_tr, hands_tr)
        write(DST, "train", f"synthheld_{k:05d}", img, insts)
    y = open(f"{SRC}/data.yaml").read().replace(os.path.abspath(SRC), os.path.abspath(DST))
    open(f"{DST}/data.yaml", "w").write(y)

    if os.path.exists(TEST):
        shutil.rmtree(TEST)
    for k in range(N_TEST):
        img, insts = scene(R.choice(bg_te), tools_te, hands_te)
        write(TEST, "val", f"held_{k:04d}", img, insts)
    y = open(f"{SRC}/data.yaml").read().replace(os.path.abspath(SRC), os.path.abspath(TEST))
    y = y.replace("train: images/train", "train: images/val")
    open(f"{TEST}/data.yaml", "w").write(y)
    print(f"paper_v7: {len(os.listdir(f'{DST}/images/train'))} training pictures ({N_TRAIN} new); held_test: {N_TEST}")


if __name__ == "__main__":
    main()
