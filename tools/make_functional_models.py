"""Working 3D-printable models of the study-kit instruments: scissors that open and shear, hemostats and
needle holder with clamping serrated jaws and a clicking ratchet, spring forceps, at true size.

    python -m tools.make_functional_models            # all 11 -> data/print_models_functional/

Outlines: traced from the paper kit's true-size instrument photos (tools/make_print_models.py), so every
model has the real instrument's shape and size and fits its slot on the mat.

Hinged instruments (scissors, hemostats, needle holder, towel clamp) are two halves joined by a lap joint,
as real ones are: each half is half-thickness (2 mm) where they overlap and full thickness (4 mm) elsewhere,
with an M3 screw through the pivot (M3 x 8 + nylon-insert lock nut sets the tension).
  - scissors: the blades are half-thickness all along, one above the other, so they shear past each other;
  - hemostats / needle holder / towel clamp: the jaws are full thickness and meet edge to edge, with
    interlocking serrations; near the rings a ratchet like a real one: two blocks that overlap one above the
    other with sawtooth ridges between them - squeezing the rings clicks it shut (the shanks flex a little
    out of plane), it holds against opening, and it lets go when the rings are twisted sideways.
  The joint's surroundings are cut back so the halves swing through their opening range without touching
  (checked by simulating the motion).
Adson forceps: spring tweezers - two arms joined at the back, printed on their side, the width profile from
the photo. Scalpel handle, Army-Navy and Minnesota retractors: solid one-piece models.

Every part prints flat, without supports: half B of each hinged instrument is stored upside down (its lap
face on the bed); all ridges face up.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from app.config import ROOT, load_instruments

T = 4.0  # full thickness (mm)
H = T / 2  # each half at the lap joint
GAP = 0.3  # between the two halves in the plane (mm)
RING_GROW = 0.8  # finger rings grown outward (mm): no ring wall under ~2.5 mm
SCREW_A = 3.3  # M3 clearance holes (both halves; nut on the outside)
SCREW_B = 3.3

INSTR = {
    "kelly_hemostat": dict(kind="clamp", pivot=90, open=30),
    "mosquito_hemostat": dict(kind="clamp", pivot=79, open=30),
    "crile_hemostat": dict(kind="clamp", pivot=69, open=30),
    "needle_holder": dict(kind="clamp", pivot=121, open=25),
    "towel_clip": dict(kind="clamp", pivot=72, open=35, serrate=False),
    "mayo_scissors": dict(kind="scissors", pivot=96, open=40),
    "metzenbaum_scissors": dict(kind="scissors", pivot=97, open=40),
    "adson_forceps": dict(kind="tweezers"),
    "army_navy_retractor": dict(kind="profile", depth=14.0),
    "minnesota_retractor": dict(kind="flat", thickness=2.5),
    "scalpel_handle_3": dict(kind="flat", thickness=2.8),
}


# ---- outline ------------------------------------------------------------------------------------------
def outline(iid: str) -> Polygon:
    """True-size top-view outline from the paper kit, long axis along X, from x = 0, centred on y = 0;
    for ringed instruments the rings on the left."""
    from tools.make_print_models import PIECES, align_long_axis, find_piece, instrument_mask, render_page, to_polygon
    page, center = PIECES[iid]
    img = render_page(page)
    x, y, w, h = find_piece(img, center)
    m = instrument_mask(img[y:y + h, x:x + w])
    U = align_long_axis(to_polygon(m), m).buffer(0.15).buffer(0)
    rings = [Polygon(i) for i in U.interiors if Polygon(i).area > 120]
    x0, y0, x1, y1 = U.bounds
    if rings and np.mean([r.centroid.x for r in rings]) > (x0 + x1) / 2:
        U = affinity.scale(U, -1, 1, origin=((x0 + x1) / 2, (y0 + y1) / 2))
    x0, y0, x1, y1 = U.bounds
    return affinity.translate(U, -x0, -(y0 + y1) / 2)


def column(U, x: float):
    """Vertical cross-section of U at x: list of (y_lo, y_hi) strips."""
    _, y0, _, y1 = U.bounds
    seg = U.intersection(LineString([(x, y0 - 5), (x, y1 + 5)]))
    parts = list(seg.geoms) if hasattr(seg, "geoms") else ([seg] if not seg.is_empty else [])
    return sorted((p.bounds[1], p.bounds[3]) for p in parts if p.length > 0)


# ---- hinged instruments: the two halves in 2D, per layer ------------------------------------------------
def design_hinged(iid: str, cfg: dict) -> dict:
    U = outline(iid)
    x0, ymin, x1, ymax = U.bounds
    xp = float(cfg["pivot"])
    col = column(U, xp)
    yp = (col[0][0] + col[-1][1]) / 2
    width = col[-1][1] - col[0][0]
    R = max(4.5, min(7.5, width / 2 + 0.8))
    P = (xp, yp)

    # the split: a horizontal line through the pivot on the handle side, the jaws' midline beyond it;
    # serrated (interlocking teeth) where the closed jaws touch
    pts = [(-10.0, yp), (xp, yp)]
    xs = np.arange(xp + 0.5, x1 + 0.01, 0.5)
    mids = []
    for x in xs:
        c = column(U, x)
        mids.append((c[0][0] + c[-1][1]) / 2 if c else (mids[-1] if mids else yp))
    mids = np.convolve(np.pad(mids, 4, mode="edge"), np.ones(9) / 9, mode="valid")
    serrate = cfg.get("serrate", True) and cfg["kind"] == "clamp"
    for k, (x, ym) in enumerate(zip(xs, mids)):
        one = len(column(U, x)) == 1
        dz = (0.35 if k % 2 else -0.35) if (serrate and one and x > xp + R + 3) else 0.0
        pts.append((x, ym + dz))
    pts.append((x1 + 10, pts[-1][1]))
    split = LineString(pts)
    cut = split.buffer(GAP / 2, cap_style=2, join_style=2)
    slit = LineString([(xp, ymin - 10), (xp, ymax + 10)]).buffer(GAP / 2, cap_style=2)
    above = Polygon(list(split.coords) + [(x1 + 10, ymax + 50), (-10, ymax + 50)]).buffer(0)
    left = box(-20, ymin - 60, xp, ymax + 60)
    right = box(xp, ymin - 60, x1 + 20, ymax + 60)
    pieces = U.difference(cut).difference(slit)
    up, lo = pieces.intersection(above), pieces.difference(above)
    disk = Point(P).buffer(R, 96)
    ring = Point(P).buffer(R + GAP, 96)

    if cfg["kind"] == "scissors":
        blade = U.intersection(right).difference(slit)
        a_handle, b_handle = up.intersection(left), lo.intersection(left)
        A = {"L": unary_union([a_handle, disk, blade]), "U": a_handle.difference(ring)}
        B = {"U": unary_union([b_handle, disk, blade]), "L": b_handle.difference(ring)}
    else:
        a_reg = unary_union([up.intersection(left), lo.intersection(right)])
        b_reg = unary_union([lo.intersection(left), up.intersection(right)])
        A = {"L": unary_union([a_reg, disk]), "U": a_reg.difference(ring)}
        B = {"U": unary_union([b_reg, disk]), "L": b_reg.difference(ring)}

    # swing clearance: cut from A whatever B sweeps through near the joint while opening (and a little
    # past closed), per layer
    angles = np.radians(np.linspace(-3, cfg["open"], 44))
    near = Point(P).buffer(R + 16)
    for band in ("L", "U"):
        sweep = unary_union([affinity.rotate(B[band].intersection(near), a, origin=P, use_radians=True)
                             for a in angles])
        A[band] = A[band].difference(sweep.buffer(GAP).intersection(near))
    for d in (A, B):
        for band in d:
            d[band] = _largest_parts(d[band])
    # finger rings: slim ones (mosquito, Crile: walls 1-1.6 mm in the photo) would crack in plastic. Grow the
    # rings outward by RING_GROW (the finger holes keep their size), away from the middle line and the other half
    length = U.bounds[2]
    holes = [Polygon(i) for i in U.interiors if Polygon(i).area > 120 and Polygon(i).bounds[2] < 0.45 * length]
    if holes:
        ring_end = max(h.bounds[2] for h in holes) + 2
        zone = box(-5, ymin - 20, ring_end, ymax + 20).difference(box(-5, yp - 3, ring_end, yp + 3))
        finger = unary_union(holes)
        for d, other in ((A, B), (B, A)):
            for band in d:
                parts = list(d[band].geoms) if hasattr(d[band], "geoms") else [d[band]]
                grow = unary_union([Polygon(q.exterior).buffer(RING_GROW) for q in parts]).intersection(zone)
                grow = grow.difference(finger).difference(unary_union(list(other.values())).buffer(GAP))
                d[band] = unary_union([d[band], grow])
    # nothing may print in mid-air: A prints as it is (lower layer on the bed), so its upper layer must lie
    # on its lower one; B prints upside down, so its lower layer must lie on its upper one. 0.02 mm inside,
    # so the two layers never share a wall (clean, manifold files)
    A["U"] = _largest_parts(A["U"].intersection(A["L"].buffer(-0.02)))
    B["L"] = _largest_parts(B["L"].intersection(B["U"].buffer(-0.02)))
    info = {"pivot": P, "R": R, "U": U, "split": split}
    if cfg["kind"] == "clamp":
        info["ratchet"] = ratchet_site(U, A, B, P, R)
    return {"A": A, "B": B, "info": info}


def _largest_parts(g, min_area: float = 2.0):
    parts = list(g.geoms) if hasattr(g, "geoms") else [g]
    keep = [p for p in parts if p.area >= min_area]
    return unary_union(keep) if keep else g


# ---- ratchet ------------------------------------------------------------------------------------------
PITCH, TOOTH = 1.8, 1.0  # sawtooth pitch and height (mm): big enough to survive printer error
RATCHET_W = 4.5  # block width along the instrument (mm)
RATCHET_PLAY = 0.1  # between the meshed teeth (mm)


def ratchet_site(U, A, B, P, R):
    """Where the ratchet goes: just past the rings, where the shanks are single strips with room between."""
    length = U.bounds[2]
    rings = [Polygon(i) for i in U.interiors if Polygon(i).area > 120 and Polygon(i).bounds[2] < 0.45 * length]
    x_start = max(r.bounds[2] for r in rings) + 1 if rings else 20  # finger rings: big openings near the end
    a_all, b_all = unary_union([A["U"], A["L"]]), unary_union([B["U"], B["L"]])
    for x in np.arange(x_start, P[0] - R - 15, 0.5):
        xs = np.arange(x - 0.5, x + RATCHET_W + 0.51, 0.25)
        cols_a, cols_b = [column(a_all, xx) for xx in xs], [column(b_all, xx) for xx in xs]
        if all(len(c) == 1 for c in cols_a + cols_b):
            # A's shank's lower edge and B's shank's upper edge all across the block (they may curve):
            # the nearest points keep the other half's block clear, the furthest let each block reach into
            # its own shank everywhere
            a_lo_edge = [c[0][0] for c in cols_a]
            b_hi_edge = [c[0][1] for c in cols_b]
            gap = min(a_lo_edge) - max(b_hi_edge)
            if gap >= 2 * PITCH + 1.4:  # room for B's teeth (more room = more teeth and clicks)
                return {"x": float(x), "y_a": float(min(a_lo_edge)), "y_a_far": float(max(a_lo_edge)),
                        "y_b": float(max(b_hi_edge)), "y_b_far": float(min(b_hi_edge)), "gap": float(gap)}
    return None


def ratchet_blocks(site):
    """A's block (lower layer, teeth up) hangs down from A's shank; B's block (upper layer, teeth down)
    rises from B's shank. Printed closed = the deepest of three clicks."""
    x, ya, yb = site["x"], site["y_a"], site["y_b"]
    # B's teeth (3, or 2 where that leaves room for more clicks) and where they sit: midway between the shanks
    # like the two tabs of a real ratchet when there is room, else pushed up to A's shank. Most clicks wins
    # (up to 3), then more of B's teeth (a firmer hold), then the midway look.
    best = None
    for nb in (3, 2):
        for top in (min(ya - 0.6, (ya + yb) / 2 + (nb + 2) * PITCH / 2), ya - 0.6):
            y_b0 = top - nb * PITCH  # lowest tooth line of B's block
            if y_b0 < yb + 0.6:
                continue
            k = min(2, int(math.floor((y_b0 - (yb + 0.6)) / PITCH + 1e-9)))  # A's extra teeth = further clicks
            score = (k, nb, top < ya - 0.6)
            if best is None or score > best[0]:
                best = (score, nb, top, y_b0, k)
    _, nb, y_top_b, y_b0, k = best
    a_lo = y_b0 - k * PITCH  # A's block reaches down to here (clear of B's shank)
    # each block reaches 0.5 mm into its own shank all across (to the shank edge's furthest point)
    block_a = box(x, a_lo - 0.05, x + RATCHET_W, site.get("y_a_far", ya) + 0.5)
    r_clicks = k + 1
    block_b = box(x, site.get("y_b_far", yb) - 0.5, x + RATCHET_W, y_top_b + 0.05)  # 0.05 past the teeth
    return block_a, block_b, {"y_b0": y_b0, "a_lo": a_lo, "y_top_b": y_top_b, "clicks": r_clicks}


# ---- 3D ---------------------------------------------------------------------------------------------
def _cs(poly):
    from manifold3d import CrossSection, FillRule
    polys = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
    loops = []
    for p in polys:
        if p.is_empty:
            continue
        loops.append(np.asarray(p.exterior.coords[:-1], dtype=np.float64))
        loops += [np.asarray(i.coords[:-1], dtype=np.float64) for i in p.interiors]
    return CrossSection(loops, FillRule.EvenOdd)


def prism(poly, z0: float, z1: float):
    """poly raised from z0 to z1. Snapped to a 0.001 mm grid first: boolean leftovers (corners a millionth
    of a mm apart) would otherwise become one point in the STL and leave a bad edge."""
    import shapely
    from manifold3d import Manifold
    poly = shapely.set_precision(poly, 0.001).buffer(0)
    return Manifold.extrude(_cs(poly), z1 - z0).translate((0, 0, z0))


def sawtooth(x0: float, y0: float, y1: float, width: float, z_base: float, up: bool):
    """Ridges across Y between y0..y1 (whole pitches from y0), running along X.
    up=True (A's block, teeth pointing +z): each tooth rises over a pitch toward +y, then drops vertically.
    up=False (B's block, teeth pointing -z): the complement - a vertical step at the start of each pitch, then
    a slope back - so the two mesh. B sliding toward +y relative to A rides up the slopes (click); toward -y
    the vertical faces meet (locked). A thin base reaches into the block so they join."""
    from manifold3d import Manifold
    n = int(round((y1 - y0) / PITCH))
    ye = y0 + n * PITCH
    sgn = 1.0 if up else -1.0
    pts = [(y0, -0.3 * sgn)]
    for k in range(n):
        y = y0 + k * PITCH
        pts += [(y, 0.0), (y + PITCH, TOOTH * sgn)] if up else [(y, TOOTH * sgn), (y + PITCH, 0.0)]
    pts += [(ye, 0.0), (ye, -0.3 * sgn)]
    prof = Polygon(pts).buffer(0)
    m = Manifold.extrude(_cs(prof), width)  # (y, h, w)
    # (y, h, w) -> (x, y, z) = (x0 + w, y, z_base + h): a rotation (no mirror)
    return m.transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, z_base]], dtype=np.float64))


def build_hinged(d: dict, cfg: dict):
    from manifold3d import Manifold
    A, B, info = d["A"], d["B"], d["info"]
    P = info["pivot"]
    a = prism(A["L"], 0, H) + prism(A["U"], H - 0.1, T)  # layers overlap 0.1 mm: one solid, no shared face
    b = prism(B["U"], H, T) + prism(B["L"], 0, H + 0.1)
    site = info.get("ratchet")
    if site:
        block_a, block_b, r = ratchet_blocks(site)
        x = site["x"]
        a += prism(block_a, 0, H - TOOTH / 2)
        a += sawtooth(x + 0.05, r["a_lo"], r["y_top_b"], RATCHET_W - 0.1, H - TOOTH / 2, up=True)
        b += prism(block_b, H + TOOTH / 2 + RATCHET_PLAY, T)
        b += sawtooth(x + 0.05, r["y_b0"], r["y_top_b"], RATCHET_W - 0.1, H + TOOTH / 2 + RATCHET_PLAY, up=False)
    hole = Manifold.cylinder(T + 2, SCREW_A / 2, SCREW_A / 2, 48).translate((P[0], P[1], -1))
    a, b = a - hole, b - hole
    return a, b


def to_trimesh(m):
    import trimesh
    mesh = m.to_mesh()
    # as the solid library made it (already closed): merging "near" vertices would collapse thin features
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3], faces=np.asarray(mesh.tri_verts),
                           process=False)


def flip_for_print(m):
    """Upside down (180 deg about X): the upper-layer lap face goes on the bed."""
    return m.rotate((180, 0, 0)).translate((0, 0, T))


__all__ = ["INSTR", "outline", "design_hinged", "build_hinged", "prism", "to_trimesh", "flip_for_print"]


# ---- spring forceps (Adson) ----------------------------------------------------------------------------
ARM = 1.8  # arm thickness (mm)
TIP_GAP = 7.0  # between the tips when relaxed (mm)
JOIN = 18.0  # length of the joined back (mm)


def build_tweezers(U):
    """Two springy arms joined at the back, lying on their side: the side view (arms) is drawn in X-Y and
    raised to the instrument's width, which follows the photo's top-view outline. Prints on its side."""
    from manifold3d import CrossSection, Manifold
    x0, y0, x1, y1 = U.bounds
    L = x1 - x0
    xs = np.linspace(0, L, 241)
    widths = []
    for x in xs:
        c = column(U, min(max(x, 0.3), L - 0.3))
        widths.append(c[-1][1] - c[0][0] if c else 0.0)
    widths = np.array(widths)
    if widths[: len(xs) // 4].mean() < widths[-len(xs) // 4:].mean():  # the wide back end at x = 0
        widths = widths[::-1]
    widths = np.maximum(widths, 1.6)
    # side view: separation between the arms grows from 0 (joined back) to TIP_GAP, smoothly
    s = np.where(xs < JOIN, 0.0, TIP_GAP * np.sin(np.clip((xs - JOIN) / (0.75 * (L - JOIN)), 0, 1) * np.pi / 2))
    upper = [(x, s_ / 2 + ARM) for x, s_ in zip(xs, s)] + [(x, s_ / 2) for x, s_ in zip(xs[::-1], s[::-1])]
    lower = [(x, -s_ / 2) for x, s_ in zip(xs, s)] + [(x, -s_ / 2 - ARM) for x, s_ in zip(xs[::-1], s[::-1])]
    side = unary_union([Polygon(upper).buffer(0), Polygon(lower).buffer(0),
                        box(0, -ARM, JOIN, ARM)])  # the joined back is solid
    arms = Manifold.extrude(_cs(side), float(widths.max()) + 1)
    # height profile: z from 0 up to the photo's width at each x (bottom flat on the bed)
    prof = Polygon([(x, 0) for x in xs] + [(x, w) for x, w in zip(xs[::-1], widths[::-1])]).buffer(0)
    tall = Manifold.extrude(_cs(prof), 40).translate((0, 0, -20))  # in (x, z) plane, extruded along +z
    tall = tall.transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=np.float64))  # (x,z,y)->(x,y,z)
    return arms ^ tall


# ---- solid one-piece models -----------------------------------------------------------------------------
def build_profile(U, depth: float):
    """A side-view outline (Army-Navy: the blades bent at both ends) raised to the blade width."""
    return prism(U, 0, depth)


def build_flat(U, thickness: float):
    return prism(U, 0, thickness)


# ---- checks ---------------------------------------------------------------------------------------------
def rotate_about(m, P, deg: float):
    return m.translate((-P[0], -P[1], 0)).rotate((0, 0, deg)).translate((P[0], P[1], 0))


def check_solid(m, name: str) -> list[str]:
    p = []
    if m.status().name != "NoError" or m.volume() <= 0:
        p.append(f"{name}: not a valid solid")
    if len(m.decompose()) != 1:
        p.append(f"{name}: {len(m.decompose())} separate pieces")
    mesh = to_trimesh(m)
    if not (mesh.is_watertight and mesh.is_winding_consistent):
        p.append(f"{name}: mesh not closed")
    # as a slicer reads the STL: corners joined only where exactly identical (float32) - every edge must
    # belong to exactly two triangles
    v, inv = np.unique(np.asarray(mesh.vertices, dtype=np.float32), axis=0, return_inverse=True)
    f = inv.reshape(-1)[mesh.faces]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    if (c != 2).any():
        p.append(f"{name}: {(c == 1).sum()} open / {(c > 2).sum()} non-manifold edges in the STL")
    return p


def check_hinged(a, b, d, cfg) -> tuple[list[str], dict]:
    """Swing B through its range and look for collisions; test the ratchet: meshed when closed, locked
    against opening, released when the rings are twisted apart."""
    from manifold3d import Manifold
    P = d["info"]["pivot"]
    problems, report = [], {}
    for half in ("A", "B"):  # no section thinner than 1.6 mm (4 lines of a 0.4 mm nozzle): nothing fragile
        for band, g in d[half].items():
            n0 = len([q for q in (g.geoms if hasattr(g, "geoms") else [g]) if q.area > 1])
            th = g.buffer(-0.8)
            if len([q for q in (th.geoms if hasattr(th, "geoms") else [th]) if q.area > 1]) > n0:
                problems.append(f"half {half}: a section under 1.6 mm wide")
    a_body = prism(d["A"]["L"], 0, H) + prism(d["A"]["U"], H, T)
    b_body = prism(d["B"]["U"], H, T) + prism(d["B"]["L"], 0, H)
    worst = 0.0
    for deg in np.arange(0, cfg["open"] + 0.01, 2.0):  # closed -> fully open (jaws / rings stop it closing further)
        v = (a_body ^ rotate_about(b_body, P, deg)).volume()
        worst = max(worst, v)
        if v > 0.05:
            problems.append(f"halves collide at {deg:.0f} deg ({v:.2f} mm3)")
            break
    report["opens_to_deg"] = cfg["open"] if not problems else None
    # printer error: printed 0.15 mm too big all round, it must still swing open freely (jaws touch at 0 deg)
    g = 0.15
    a_big = prism(d["A"]["L"].buffer(g), 0, H) + prism(d["A"]["U"].buffer(g), H - 0.1, T)
    b_big = prism(d["B"]["U"].buffer(g), H, T) + prism(d["B"]["L"].buffer(g), 0, H + 0.1)
    for deg in np.arange(1, cfg["open"] + 0.01, 1.0):
        if (a_big ^ rotate_about(b_big, P, deg)).volume() > 0.05:
            problems.append(f"printed 0.15 mm oversize, the halves rub at {deg:.0f} deg")
            break
    site = d["info"].get("ratchet")
    if site:
        r = site["x"]
        dist = math.hypot(P[0] - (site["x"] + RATCHET_W / 2), P[1] - (site["y_a"] + site["y_b"]) / 2)
        step = math.degrees(PITCH / dist)  # one click
        closed = (a ^ b).volume()
        opened = (a ^ rotate_about(b, P, step * 0.5)).volume()  # pulled half a tooth open
        click2 = (a ^ rotate_about(b, P, step)).volume()
        lifted = b.translate((0, 0, TOOTH + RATCHET_PLAY + 0.05))
        released = max((a ^ rotate_about(lifted, P, deg)).volume() for deg in np.arange(0, 6.01, 0.5))
        # printer error: how tall is the locking face? Pulled open by 0.15 mm (the moment a lock takes the load),
        # how far must the teeth be lifted before they slip past?
        pull = math.degrees(0.15 / dist)
        lo, hi = 0.0, TOOTH + RATCHET_PLAY + 0.1
        for _ in range(14):
            mid = (lo + hi) / 2
            if (a ^ rotate_about(b.translate((0, 0, mid)), P, pull)).volume() > 0.001:
                lo = mid
            else:
                hi = mid
        face = lo
        report["locking_face_mm"] = round(face, 2)
        if face - 0.2 < 0.4:  # teeth printed 0.2 mm short must still leave 0.4 mm of locking face
            problems.append(f"ratchet: locking face {face:.2f} mm - would slip if the teeth print 0.2 mm short")
        _, _, rr = ratchet_blocks(site)
        report["ratchet"] = {"clicks": rr["clicks"], "click_deg": round(step, 2), "locked_overlap_mm3": round(opened, 2)}
        if closed > 0.05:
            problems.append(f"ratchet: parts overlap when closed ({closed:.2f} mm3)")
        if opened < 0.5:
            problems.append("ratchet: does not lock")
        if click2 > 0.4:
            problems.append(f"ratchet: second click doesn't seat ({click2:.2f} mm3)")
        if released > 0.05:
            problems.append(f"ratchet: doesn't release when twisted ({released:.2f} mm3)")
    return problems, report


# ---- main -----------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "print_models_functional")
    a = ap.parse_args()
    insts = load_instruments()
    a.out.mkdir(parents=True, exist_ok=True)
    report, failed = [], 0
    for iid in a.ids or list(INSTR):
        cfg = INSTR[iid]
        problems, parts, extra = [], {}, {}
        if cfg["kind"] in ("clamp", "scissors"):
            d = design_hinged(iid, cfg)
            ma, mb = build_hinged(d, cfg)
            problems += check_solid(ma, "half A") + check_solid(mb, "half B")
            p2, extra = check_hinged(ma, mb, d, cfg)
            problems += p2
            parts = {f"{iid}_A.stl": ma, f"{iid}_B.stl": flip_for_print(mb)}
            length = d["info"]["U"].bounds[2]
            extra["pivot_mm_from_rings"] = round(d["info"]["pivot"][0], 1)
        else:
            U = outline(iid)
            length = U.bounds[2]
            if cfg["kind"] == "tweezers":
                m = build_tweezers(U)
            elif cfg["kind"] == "profile":
                m = build_profile(U, cfg["depth"])
            else:
                m = build_flat(U, cfg["thickness"])
            problems += check_solid(m, "model")
            parts = {f"{iid}.stl": m}
        nominal = insts[iid].length_mm
        if abs(length - nominal) > 0.02 * nominal + 0.6:
            problems.append(f"length {length:.1f} mm vs catalogue {nominal:.0f} mm")
        for name, m in parts.items():
            bb = m.bounding_box()
            if abs(bb[2]) > 1e-6:
                problems.append(f"{name}: not flat on the bed (z min {bb[2]:.2f})")
        if problems:
            failed += 1
            print(f"  FAILED {iid}: {'; '.join(problems)}")
            continue
        files = []
        for name, m in parts.items():
            to_trimesh(m).export(a.out / name)
            bb = m.bounding_box()
            files.append({"file": name, "size_mm": [round(bb[3] - bb[0], 1), round(bb[4] - bb[1], 1),
                                                    round(bb[5] - bb[2], 1)], "volume_cm3": round(m.volume() / 1000, 2)})
        report.append({"id": iid, "name": insts[iid].name, "kind": cfg["kind"], "length_mm": round(length, 1),
                       "catalogue_mm": nominal, "files": files, **extra})
        print(f"  {iid}: {cfg['kind']}, {length:.1f} mm (catalogue {nominal:.0f}), "
              + ", ".join(f"{f['file']} {f['size_mm'][0]}x{f['size_mm'][1]}x{f['size_mm'][2]}" for f in files)
              + (f"; opens {extra.get('opens_to_deg')} deg" if "opens_to_deg" in extra else "")
              + (f"; ratchet {extra['ratchet']['clicks']} clicks" if "ratchet" in extra else ""))
    (a.out / "models.json").write_text(json.dumps(report, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
