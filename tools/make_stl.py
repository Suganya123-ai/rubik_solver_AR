"""Printable stand-ins: each instrument's tray silhouette (the same outline the app draws in its slot),
extruded into a flat STL for a 3D printer.

    python -m tools.make_stl                       # flat (non-hinged) instruments of both demo trays
    python -m tools.make_stl --all                 # every instrument in those trays, hinged ones too
    python -m tools.make_stl scalpel_handle_3      # just these

-> data/stl/<instrument>.stl (mm). Print flat, no supports, 0.2 mm layers, silver/grey PLA.

These are rehearsal props for the layout/guidance demo: true length and width, so slots and the size
check line up. They are NOT what the trained detector learned (steel, reflections, hinges); the real
instruments still need to be bought for detection accuracy.
"""
from __future__ import annotations

import argparse
import sys

import yaml

from app.config import CONFIG_DIR, ROOT, load_instruments
from app.shapes import _centered_parts

TRAYS = ("basic_general_surgery", "oral_surgery")
HINGED = {"ringed", "scissors", "clip"}
THICKNESS = {"scalpel": 4.0, "double_blade": 2.5, "elevator": 4.0, "mirror": 4.0, "probe": 3.5, "forceps": 2.5}


def outline(shape: str, L: float, W: float):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    solid, holes = [], []
    for pts, hole in _centered_parts(shape, L, W):
        (holes if hole else solid).append(Polygon(pts).buffer(0))
    geom = unary_union(solid)
    if holes:
        geom = geom.difference(unary_union(holes))
    # thin tips are fragile in plastic: give every part at least ~2 mm of width
    return geom.buffer(0.6, join_style=2).buffer(-0.2, join_style=2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--all", action="store_true", help="include hinged instruments (flat props only)")
    a = ap.parse_args()
    import trimesh

    insts = load_instruments()
    ids = a.ids or sorted({s["instrument"] for t in TRAYS
                           for s in yaml.safe_load((CONFIG_DIR / "trays" / f"{t}.yaml").read_text())["slots"]})
    out = ROOT / "data" / "stl"
    out.mkdir(parents=True, exist_ok=True)
    for iid in ids:
        inst = insts[iid]
        if inst.shape in HINGED and not (a.all or a.ids):
            continue
        geom = outline(inst.shape, inst.length_mm, inst.width_mm)
        h = THICKNESS.get(inst.shape, 3.0)
        polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        mesh = trimesh.util.concatenate([trimesh.creation.extrude_polygon(p, h) for p in polys])
        path = out / f"{iid}.stl"
        mesh.export(path)
        x, y, _ = mesh.extents
        print(f"  {path.relative_to(ROOT)}  {inst.name}: {x:.0f} x {y:.0f} x {h:.1f} mm, "
              f"watertight={mesh.is_watertight}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
