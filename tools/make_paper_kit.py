"""Paper stand-in kit: true-size photo cut-outs of every tray instrument + the tray mats, on A4.

    python -m tools.make_paper_kit --photos <dir>                                  # both demo trays
    python -m tools.make_paper_kit --photos <dir> --trays minor_general_set --out SPD_Paper_Kit_Minor_General

picks.json  {instrument_id: commons file title, "_stand_in": [ids whose photo shows a similar instrument]}
meta.json   {title: {file, page, lic, artist}}
boxes.json  {instrument_id: [x0, y0, x1, y1]}  box around the instrument in that photo (pixels)

Each instrument is cut out of its photo with MobileSAM (prompted with the box), turned so its long side runs
up the page, and scaled so its length equals the real length in config/instruments (300 dpi). Cut lines are
drawn 1 mm outside the outline. The tray mats come from training.make_mat (same design the app tracks).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.config import CONFIG_DIR, ROOT, load_instruments, load_trays

DPI = 300
PX_MM = DPI / 25.4
A4 = (210, 297)
MARGIN = 10
TRAYS = ("basic_general_surgery", "oral_surgery")
MAX_LEN = 255  # mm; longer instruments are printed in two halves that are glued together


def detector_classes() -> set[str]:
    import yaml
    f = ROOT / "data" / "datasets" / "public_v3" / "data.yaml"
    names = yaml.safe_load(f.read_text())["names"] if f.exists() else {}
    return set(names.values() if isinstance(names, dict) else names)


def split_long(p: Image.Image) -> list[Image.Image]:
    """Two halves, each with a dashed join edge, for a piece taller than a sheet allows."""
    h = p.height // 2
    halves = [p.crop((0, 0, p.width, h)), p.crop((0, h, p.width, p.height))]
    out = []
    for i, q in enumerate(halves):
        q = q.copy()
        d = ImageDraw.Draw(q)
        y = q.height - 3 if i == 0 else 2
        for x in range(0, q.width, 24):
            d.line([(x, y), (x + 12, y)], fill=(220, 0, 0), width=5)
        out.append(q)
    return out


def font(size_mm: float, bold: bool = False):
    px = int(size_mm * PX_MM)
    for f in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
              "/Library/Fonts/Arial.ttf"):
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            pass
    return ImageFont.load_default()


def cutout(img: np.ndarray, box, sam, device, length_mm: float) -> tuple[np.ndarray, np.ndarray, float]:
    """-> (BGR crop at true size with the long side vertical, outline mask, scale)."""
    if isinstance(box, dict):  # SAM prompted with points on the instrument ("pos") and on the background ("neg")
        pts = box["pos"] + box.get("neg", [])
        labels = [1] * len(box["pos"]) + [0] * len(box.get("neg", []))
        res = sam(img, points=[pts], labels=[labels], device=device, verbose=False)[0]
        m = (res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8)
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    elif box == "white":  # instrument on a plain white background: everything clearly darker than white
        m = (img.min(axis=2) < 225).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    else:
        res = sam(img, bboxes=[box], device=device, verbose=False)[0]
        m = (res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8)
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 2:  # keep the biggest piece (drop specks)
        m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    ys, xs = np.nonzero(m)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    ang = np.degrees(np.arctan2(vt[0, 1], vt[0, 0]))  # long axis angle
    rot = ang - 90  # make the long axis vertical
    h, w = m.shape
    diag = int(np.hypot(h, w)) + 4
    M = cv2.getRotationMatrix2D((float(mean[0]), float(mean[1])), rot, 1.0)
    M[:, 2] += [diag / 2 - mean[0], diag / 2 - mean[1]]
    rgb = cv2.warpAffine(img, M, (diag, diag), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    mm = cv2.warpAffine(m * 255, M, (diag, diag), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(mm > 127)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb, mm = rgb[y0:y1, x0:x1], mm[y0:y1, x0:x1]
    s = length_mm * PX_MM / rgb.shape[0]
    size = (max(1, round(rgb.shape[1] * s)), round(length_mm * PX_MM))
    rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    mm = cv2.resize(mm, size, interpolation=cv2.INTER_LINEAR)
    return rgb, mm, s


def render_piece(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Instrument on white, a thin grey cut line 1 mm outside its outline."""
    pad = int(8 * PX_MM)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))  # drop the background fringe
    rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    mask = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    a = (cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255)[..., None]
    out = (rgb * a + 255 * (1 - a)).astype(np.uint8)
    k = int(1 * PX_MM) * 2 + 1
    grown = cv2.dilate((mask > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 3, k * 3)))
    cs, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (150, 150, 150), 3, cv2.LINE_AA)
    ys, xs = np.nonzero(grown)
    m = 4
    out = out[max(0, ys.min() - m):ys.max() + m, max(0, xs.min() - m):xs.max() + m]
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def ruler(d: ImageDraw.ImageDraw, x: int, y: int, mm: int = 100):
    d.line([(x, y), (x + mm * PX_MM, y)], fill="black", width=4)
    for i in range(mm + 1):
        L = 4 if i % 10 == 0 else (2.5 if i % 5 == 0 else 1.5)
        X = x + i * PX_MM
        d.line([(X, y), (X, y - L * PX_MM)], fill="black", width=3 if i % 10 == 0 else 2)
        if i % 10 == 0:
            d.text((X, y + 1 * PX_MM), str(i // 10), fill="black", font=font(2.5), anchor="mt")
    d.text((x + mm * PX_MM + 2 * PX_MM, y), "cm  (must measure exactly 10 cm)", fill="black", font=font(3), anchor="lm")


def page() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (round(A4[0] * PX_MM), round(A4[1] * PX_MM)), "white")
    return im, ImageDraw.Draw(im)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", required=True, type=Path)
    ap.add_argument("--trays", nargs="+", default=list(TRAYS))
    ap.add_argument("--out", default="SPD_Paper_Kit")
    ap.add_argument("--extras", nargs="*", default=[],
                    help="extra pieces not in a tray slot: 'instrument:variant:count' (spares, substitutes)")
    a = ap.parse_args()
    from ultralytics import SAM

    from app.device import best_device
    from training.make_mat import render as render_mat

    picks = json.loads((a.photos / "picks.json").read_text())
    meta = json.loads((a.photos / "meta.json").read_text())
    boxes = json.loads((a.photos / "boxes.json").read_text())
    insts, trays = load_instruments(), load_trays()
    stand_in = set(picks.pop("_stand_in", []))
    known = detector_classes()
    NOT_DETECTED = {i for i in insts if i not in known}

    # one key per printed kind: (instrument, variant, length); a slot can carry its own size and variant
    count: dict[tuple[str, str, float], int] = {}
    for t in a.trays:
        for sl in trays[t].slots:
            key = (sl.instrument, sl.variant, sl.length_mm or insts[sl.instrument].length_mm)
            count[key] = count.get(key, 0) + 1
    for e in a.extras:  # 'instrument:variant:count[:photo variant]'
        iid, variant, n, *photo = e.split(":")
        if photo:
            picks[f"{iid}|{variant}"] = picks[pick_key := f"{iid}|{photo[0]}"]
            boxes[f"{iid}|{variant}"] = boxes[pick_key]
            if pick_key in stand_in:
                stand_in.add(f"{iid}|{variant}")
        key = (iid, variant, insts[iid].length_mm)
        count[key] = count.get(key, 0) + int(n)
    sam, device = SAM("mobile_sam.pt"), best_device()

    def pick(iid: str, variant: str) -> str:  # a variant may have its own photo ("mayo_scissors|curved")
        return f"{iid}|{variant}" if f"{iid}|{variant}" in picks else iid

    def label(key) -> str:
        iid, variant, L = key
        if (iid, variant) == ("towel_clip", "non-perforating"):  # a different clamp, not a Backhaus
            return "Non-perforating towel clamp"
        return insts[iid].name + (f" ({variant})" if variant else "")

    pieces = []  # (key, copy, Image, part note)
    for key in sorted(count, key=lambda k: -k[2]):
        iid, variant, L = key
        inst, pk = insts[iid], pick(iid, variant)
        img = cv2.imread(str(a.photos / meta[picks[pk]]["file"]))
        rgb, mask, s = cutout(img, boxes[pk], sam, device, L)
        print(f"  {label(key):45s} {L:.0f} x {rgb.shape[1] / PX_MM:.0f} mm, photo detail {DPI / s:.0f} dpi")
        piece = render_piece(rgb, mask)
        parts = split_long(piece) if L > MAX_LEN else [piece]
        for k in range(count[key]):
            for j, q in enumerate(parts):
                pieces.append((key, k + 1, q, "" if len(parts) == 1 else f"  part {j + 1}/2, join at red edge"))

    pages = []
    # cover: instructions + ruler + checklist
    im, d = page()
    x0, y = int(MARGIN * PX_MM), int(MARGIN * PX_MM)
    d.text((x0, y), "SPD Copilot - paper instrument kit", fill="black", font=font(7, True)); y += int(11 * PX_MM)
    lines = [
        "1. Print at ACTUAL SIZE / 100% (never 'fit to page'). Matte paper, best quality.",
        "2. Check the ruler below with a real ruler: it must be exactly 10 cm.",
        "3. Glue the instrument pages onto thin card, then cut along the grey line.",
        "4. Tray mats (last pages): cut each sheet on its grey border, butt the edges, tape on the back.",
        "   The ring holes of clamps and scissors do not need to be cut out.",
        "5. Lay the cut-outs in the tray slots and run the app.",
        "",
        "Accuracy numbers must come from real steel instruments, not from these prints.",
        "Marked *: the detector is not trained on this instrument yet (no open training data);",
        "it is printed so the tray layout is complete, but the app will not recognise it.",
        "Marked (stand-in): no open photo of the exact model exists; a similar instrument at the right size.",
        "Instruments longer than 25 cm come in two halves: cut both, then tape them at the red dashed edge.",
    ]
    for t in lines:
        d.text((x0, y), t, fill="black", font=font(3.4)); y += int(5.5 * PX_MM)
    y += int(8 * PX_MM)
    ruler(d, x0, y); y += int(16 * PX_MM)
    d.text((x0, y), "Pieces: " + " + ".join(trays[t].name for t in a.trays), fill="black", font=font(4.5, True)); y += int(8 * PX_MM)
    rows = sorted(count, key=lambda k: (insts[k[0]].name, k[2], k[1]))
    fs = 3.4 if len(rows) <= 30 else 2.6
    for key in rows:
        iid = key[0]
        tag = (" *" if iid in NOT_DETECTED else "") + ("  (stand-in)" if pick(iid, key[1]) in stand_in else "")
        if y > (A4[1] - MARGIN - 6) * PX_MM:  # checklist continues on the next page
            pages.append(im)
            im, d = page()
            y = int(MARGIN * PX_MM)
        d.text((x0, y), f"[  ]  {count[key]} x  {label(key)}  -  {key[2]:.0f} mm{tag}", fill="black", font=font(fs))
        y += int(fs * 1.6 * PX_MM)
    pages.append(im)

    # instruments: bottom-left skyline packing, each piece upright or on its side, its label underneath
    W, H = round((A4[0] - 2 * MARGIN) * PX_MM), round((A4[1] - 2 * MARGIN) * PX_MM)
    gap, label_h, min_w = int(3 * PX_MM), int(8 * PX_MM), int(32 * PX_MM)
    step = int(2 * PX_MM)

    def block(p: Image.Image, side: bool) -> tuple[Image.Image, int, int]:
        q = p.rotate(90, expand=True, fillcolor="white") if side else p
        return q, max(q.width, min_w) + gap, q.height + label_h + gap

    todo = sorted(pieces, key=lambda t: (-t[2].width * t[2].height, t[0], t[1], t[3]))
    while todo:
        im, d = page()
        placed: list[tuple[int, int, int, int]] = []
        left = []
        for key, k, p, part in todo:
            best = None
            for side in (False, True):
                q, bw, bh = block(p, side)
                if bw > W + gap:
                    continue
                for x in range(0, W - bw + gap + 1, step):
                    y = max([ry + rh for rx, ry, rw, rh in placed if rx < x + bw and x < rx + rw], default=0)
                    if y + bh <= H + gap and (best is None or (y + bh, x) < (best[1] + best[4], best[0])):
                        best = (x, y, q, bw, bh)
            if best is None:
                left.append((key, k, p, part))
                continue
            x, y, q, bw, bh = best
            placed.append((x, y, bw, bh))
            X, Y = round(MARGIN * PX_MM) + x, round(MARGIN * PX_MM) + y
            im.paste(q, (X + (bw - gap - q.width) // 2, Y))
            cx = X + (bw - gap) // 2
            d.text((cx, Y + q.height + 0.5 * PX_MM), label(key) + (" *" if key[0] in NOT_DETECTED else ""),
                   fill="black", font=font(2.4, True), anchor="mt")
            d.text((cx, Y + q.height + 4 * PX_MM), f"{key[2]:.0f} mm  ({k}/{count[key]}){part}", fill="dimgray",
                   font=font(2.2), anchor="mt")
        if len(left) == len(todo):
            raise SystemExit(f"cannot fit {label(left[0][0])} on a page")
        pages.append(im)
        todo = left

    # tray mats: landscape tiles (277 x 190 mm), turned onto portrait A4; tray top edge on the right
    for t in a.trays:
        mat = Image.fromarray(cv2.cvtColor(render_mat(trays[t], "blue"), cv2.COLOR_BGR2RGB))
        k = PX_MM / 10  # make_mat draws at 10 px/mm
        mat = mat.resize((round(mat.width * k), round(mat.height * k)))
        tw, th = round(277 * PX_MM), round(190 * PX_MM)
        cols, rows = -(-mat.width // tw), -(-mat.height // th)
        n = 0
        for r in range(rows):
            for c in range(cols):
                n += 1
                part = mat.crop((c * tw, r * th, min(mat.width, (c + 1) * tw), min(mat.height, (r + 1) * th)))
                part = part.rotate(-90, expand=True)  # tray top -> right side of the sheet
                im, d = page()
                X, Y = round(MARGIN * PX_MM), round(MARGIN * PX_MM)
                im.paste(part, (X, Y))
                d.rectangle([X - 2, Y - 2, X + part.width + 1, Y + part.height + 1], outline=(150, 150, 150), width=3)
                d.text((X, Y - 2 * PX_MM), f"{trays[t].name}  -  sheet {n}/{rows * cols}:  row {r + 1}/{rows}, "
                       f"column {c + 1}/{cols}   (tray top edge is on the RIGHT of this sheet)",
                       fill="dimgray", font=font(2.8), anchor="lb")
                pages.append(im)

    # credits (CC BY / BY-SA require attribution)
    im, d = page()
    y = int(MARGIN * PX_MM)
    d.text((x0, y), "Photo credits (Wikimedia Commons)", fill="black", font=font(5, True)); y += int(9 * PX_MM)
    d.text((x0, y), "Photos were cut out, rotated and scaled to true size. Licences as stated on each file page.",
           fill="black", font=font(3)); y += int(8 * PX_MM)
    by_title: dict[str, list[str]] = {}
    for key in count:
        t = picks[pick(key[0], key[1])]
        if label(key) not in by_title.setdefault(t, []):
            by_title[t].append(label(key))
    for t, names in by_title.items():
        m = meta[t]
        for s in (", ".join(names), f"{t[5:]}  -  {m['artist'] or 'unknown'}  -  {m['lic']}", m["page"]):
            d.text((x0, y), s[:120], fill="black", font=font(2.8, s is not m["page"] and s == ", ".join(names)))
            y += int(4.5 * PX_MM)
        y += int(2 * PX_MM)
    pages.append(im)

    out = ROOT / "data" / "paper_kit"
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / f"{a.out}.pdf"
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=DPI)
    cols = 7
    tw, th = pages[0].width // 8, pages[0].height // 8
    sheet = Image.new("RGB", (cols * (tw + 6), -(-len(pages) // cols) * (th + 6)), "gray")
    for i, pg in enumerate(pages):
        sheet.paste(pg.resize((tw, th)), ((i % cols) * (tw + 6), (i // cols) * (th + 6)))
    sheet.save(out / f"{a.out}_preview.jpg", quality=85)
    print(f"Saved {pdf}: {len(pages)} A4 pages (+ preview.jpg)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
