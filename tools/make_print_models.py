"""3D-printable models of the study-kit instruments, traced from the paper kit's true-size photo cut-outs.

    python -m tools.make_print_models                  # the 11 instruments of the pilot study -> data/print_models/
    python -m tools.make_print_models --thickness 3.5  # thicker

Each instrument's top-view outline is traced from its piece in the paper kit PDF (a real instrument photo, cut
out and scaled so its length equals the catalogue length in config/instruments, printed at 300 dpi). So a print
has the same outline and size as the paper cut-out and the slot drawn on the mat. The finger rings and the gaps
between jaws stay open. The outline grows by 0.25 mm per side so thin tips are printable, and the model is a
flat extrusion (default 3 mm): no supports, no hinge to fail - every model prints flat in one piece.

Every model is checked before it is written: closed and solid (watertight, consistent faces, positive volume),
one piece, no neck thinner than 1 mm (it would snap or not print), length within 2 % of the catalogue size, and
fits a 220 x 220 mm bed (the Army-Navy, 215 mm, goes diagonally on smaller beds).

These are physical stand-ins for the guidance study (shape and size), not instruments: no hinges, no edges,
not sterilisable.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from app.config import ROOT, load_instruments

PDF = ROOT / "data" / "paper_kit" / "SPD_Paper_Kit_Basic_and_Oral.pdf"
DPI = 300
PX = DPI / 25.4  # pixels per mm
# where each instrument's piece is in the kit PDF (page, piece centre in mm from the page's top-left)
PIECES = {
    "scalpel_handle_3": (6, (73.8, 18.2)), "kelly_hemostat": (3, (81.3, 49.4)),
    "mosquito_hemostat": (5, (73.7, 92.5)), "mayo_scissors": (4, (86.7, 179.4)),
    "metzenbaum_scissors": (2, (83.8, 237.0)), "adson_forceps": (5, (71.3, 245.6)),
    "needle_holder": (2, (86.3, 52.0)), "towel_clip": (3, (66.2, 229.6)),
    "army_navy_retractor": (4, (33.9, 121.7)), "crile_hemostat": (5, (81.2, 33.4)),
    "minnesota_retractor": (2, (181.9, 89.2)),
}
STUDY_COUNT = {"kelly_hemostat": 2, "mosquito_hemostat": 2, "towel_clip": 2}  # on the count sheet twice
DISTRACTORS = {"crile_hemostat", "minnesota_retractor"}
GROW = 0.25  # mm per side
MIN_NECK = 1.0  # mm


def render_page(page: int) -> np.ndarray:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(PDF))
    img = pdf[page - 1].render(scale=DPI / 72).to_pil()
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def find_piece(page_img: np.ndarray, center_mm) -> tuple[int, int, int, int]:
    ink = (page_img.min(axis=2) < 235).astype(np.uint8)
    blob = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(blob)
    cx, cy = center_mm[0] * PX, center_mm[1] * PX
    best = min((k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] > 40 * PX * PX),
               key=lambda k: math.hypot(cen[k][0] - cx, cen[k][1] - cy))
    x, y, w, h = (int(v) for v in st[best, :4])
    return x, y, w, h


def instrument_mask(piece: np.ndarray) -> np.ndarray:
    """The instrument inside its grey cut line: photo pixels, steel highlights filled, ring openings kept."""
    ink = (piece.min(axis=2) < 235).astype(np.uint8)
    cnts, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    region = np.zeros_like(ink)
    cv2.drawContours(region, [max(cnts, key=cv2.contourArea)], -1, 1, -1)  # inside the cut line
    inner = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.6 * PX) | 1,) * 2))  # minus the line
    m = ((piece.min(axis=2) < 238) & (inner > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)  # the instrument (drop specks)
    # holes: keep the real openings (finger rings, gaps between jaws) - plain white paper in the kit (the photo's
    # background was cut away), mean >= 253, std <= 3; fill glints on the steel - slightly grey and textured
    # (mean <= 251, std >= 3.8 on every piece checked) - and anything under 12 mm2
    inv = (1 - m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv)
    h, w = m.shape
    white = piece.min(axis=2)
    for k in range(1, n):
        x, y, bw, bh, a = st[k]
        if x == 0 or y == 0 or x + bw == w or y + bh == h:
            continue  # outside the instrument
        px = white[lab == k]
        if a < 12 * PX * PX or px.mean() < 253 or px.std() > 3:
            m[lab == k] = 1
    return m


def to_polygon(mask: np.ndarray):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    shells = []
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1 or len(c) < 3:
            continue  # holes are collected with their shell
        shell = c.reshape(-1, 2) / PX
        holes = []
        j = hier[0][i][2]
        while j != -1:
            if len(cnts[j]) >= 3:
                holes.append(cnts[j].reshape(-1, 2) / PX)
            j = hier[0][j][0]
        shells.append(Polygon(shell, holes).buffer(0))
    geom = unary_union(shells)
    geom = geom.simplify(0.08, preserve_topology=True)
    return max(geom.geoms, key=lambda g: g.area) if hasattr(geom, "geoms") else geom


def align_long_axis(poly, mask: np.ndarray):
    """Main (PCA) axis along X - the axis the paper kit scaled to the catalogue length - starting at the
    origin (how it lies on the print bed)."""
    from shapely import affinity
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(np.float64) / PX
    _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    angle = math.atan2(vt[0, 1], vt[0, 0])
    poly = affinity.rotate(poly, -math.degrees(angle), origin=tuple(pts.mean(0)))
    x0, y0, _, _ = poly.bounds
    return affinity.translate(poly, -x0, -y0)


def check(iid: str, poly, mesh, nominal: float) -> list[str]:
    problems = []
    x0, y0, x1, y1 = poly.bounds
    length = x1 - x0
    if abs(length - nominal) > 0.02 * nominal + 2 * GROW:
        problems.append(f"length {length:.1f} mm vs catalogue {nominal:.0f} mm")
    if not (mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0):
        problems.append("mesh not closed/solid")
    if (mesh.area_faces < 1e-6).any():
        problems.append("degenerate (zero-area) triangles")
    if len(mesh.split(only_watertight=False)) != 1:
        problems.append("more than one piece")
    neck = poly.buffer(-MIN_NECK / 2)
    if hasattr(neck, "geoms") and sum(g.area > 1.0 for g in neck.geoms) > 1:
        problems.append(f"a neck thinner than {MIN_NECK} mm (would snap)")
    if max(length, y1 - y0) > 220 * math.sqrt(2) or min(length, y1 - y0) > 220:
        problems.append("does not fit a 220 x 220 mm bed")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="instrument ids (default: the 11 of the pilot study)")
    ap.add_argument("--thickness", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "print_models")
    a = ap.parse_args()
    import shapely
    import trimesh

    insts = load_instruments()
    a.out.mkdir(parents=True, exist_ok=True)
    pages: dict[int, np.ndarray] = {}
    report, failed = [], 0
    for iid in a.ids or list(PIECES):
        page, center = PIECES[iid]
        img = pages.setdefault(page, render_page(page))
        x, y, w, h = find_piece(img, center)
        m = instrument_mask(img[y:y + h, x:x + w])
        poly = align_long_axis(to_polygon(m), m)
        poly = poly.buffer(GROW, join_style=1).buffer(0)  # thin tips printable
        # snap to a 0.01 mm grid: no near-duplicate points, so no hair-thin (zero-area) triangles in the mesh
        poly = shapely.set_precision(poly, 0.01).buffer(0).simplify(0.02, preserve_topology=True)
        if hasattr(poly, "geoms"):
            poly = max(poly.geoms, key=lambda g: g.area)
        mesh = trimesh.creation.extrude_polygon(poly, a.thickness)
        mesh.merge_vertices()
        nominal = insts[iid].length_mm
        problems = check(iid, poly, mesh, nominal + 2 * GROW)
        x0, y0, x1, y1 = poly.bounds
        path = a.out / f"{iid}.stl"
        if problems:
            failed += 1
            print(f"  FAILED {iid}: {'; '.join(problems)}")
            continue
        mesh.export(path)
        holes = len(poly.interiors)
        report.append({"id": iid, "name": insts[iid].name, "length_mm": round(x1 - x0, 1),
                       "width_mm": round(y1 - y0, 1), "thickness_mm": a.thickness, "catalogue_mm": nominal,
                       "openings": holes, "volume_cm3": round(mesh.volume / 1000, 1),
                       "print_count": STUDY_COUNT.get(iid, 1), "distractor": iid in DISTRACTORS,
                       "file": path.name})
        print(f"  {path.relative_to(ROOT)}  {insts[iid].name}: {x1 - x0:.1f} x {y1 - y0:.1f} x {a.thickness:.1f} mm "
              f"(catalogue {nominal:.0f} mm), {holes} openings, {mesh.volume / 1000:.1f} cm3, watertight")
    (a.out / "models.json").write_text(json.dumps(report, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
