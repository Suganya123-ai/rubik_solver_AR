"""Figures for the IEEE paper (docs/paper/main.tex), all from project data.

    python -m docs.paper.make_figures            # -> docs/paper/figures/*.pdf / *.png

hud.png          the guidance overlay drawn by the app's own painter on a recorded frame (laptop view and the
                 glasses view), after replaying the 24 Nov session in guided mode with a simulated clock
architecture.pdf system diagram
handlock.pdf     hand lock / guided step diagram (thresholds as in app/focus.py)
robustness.pdf   mask mAP50 per test set, clean-trained vs deployed model (data/paper/detector_scores.json)
printed.pdf      the printed Kelly hemostat (closed / opened) and its ratchet section, from its real design\ncube.png         the Rubik's cube tutor through the XREAL Eye camera, with the corners it detected (concept paper)
"""
from __future__ import annotations

import copy
import glob
import json
import sys
import time

import cv2
import numpy as np

from app.config import ROOT, load_instruments, load_settings, load_trays

OUT = ROOT / "docs" / "paper" / "figures"
CLIP = ROOT / "data" / "captures" / "20261124_003637_mixed_basic_general_surgery" / "frames"
HUD_FRAME = 86  # a carried Metzenbaum scissors with its arrow to C2


def hud(frame_idx: int = HUD_FRAME) -> None:
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QGuiApplication, QImage, QPainter, QTransform
    QGuiApplication.instance() or QGuiApplication([])
    import app.pipeline as P
    import app.tray_finder as TF
    from app.defects.base import create_defect_checker
    from app.detectors.base import create_detector
    from app.pipeline import Pipeline
    from app.ui.overlay_painter import HudContext, HudStyle, paint_hud

    clock = [0.0]

    class FakeTime:
        monotonic = staticmethod(lambda: clock[0])

        def __getattr__(self, k):
            return getattr(time, k)
    P.time = TF.time = FakeTime()
    s = copy.deepcopy(load_settings())
    s["layout"]["remember_tray"] = None
    trays, inst = load_trays(), load_instruments()
    det = create_detector(s, inst)
    pipe = Pipeline(s, trays, inst, det, create_defect_checker(s, det))
    pipe.set_mode("guided")
    files = sorted(glob.glob(str(CLIP / "*.jpg")))
    st = frame = None
    for i, f in enumerate(files[:frame_idx + 1]):
        clock[0] = i * 1.5
        frame = cv2.imread(f)
        st = pipe.process(frame)
    print("frame", frame_idx, st.focus_kind, st.focus_text)
    x0, y0, cw, ch = 560, 180, 1280, 800  # around the mat; the instruction bar is drawn at the bottom
    panels = []
    for glasses in (False, True):
        bg = np.zeros_like(frame[y0:y0 + ch, x0:x0 + cw]) if glasses else frame[y0:y0 + ch, x0:x0 + cw].copy()
        img = QImage(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB).data, cw, ch, 3 * cw, QImage.Format_RGB888).copy()
        p = QPainter(img)
        t = QTransform()
        t.translate(-x0, -y0)
        ctx = HudContext(state=st, layout=pipe.layout, tray=pipe.tray, instruments=inst, transform=t,
                         rect=QRectF(0, 0, cw, ch), style=HudStyle(glasses=glasses), now=clock[0])
        paint_hud(p, ctx)
        p.end()
        a = np.frombuffer(img.constBits(), np.uint8).reshape(ch, img.bytesPerLine())[:, :3 * cw].reshape(ch, cw, 3)
        panels.append(cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
    gap = np.full((ch, 16, 3), 255, np.uint8)
    cv2.imwrite(str(OUT / "hud.png"), np.hstack([panels[0], gap, panels[1]]))


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6})
    return plt


def _box(ax, x, y, w, h, title, lines=(), accent=False, dashed=False):
    """A rounded box; text is placed in points below its top edge so it never collides at any figure size."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#dbe8f7" if accent else "white", ec="#1f5fa8" if accent else "#555555",
                                lw=1.1 if accent else 0.7, ls="--" if dashed else "-"))
    ax.annotate(title, (x + w / 2, y + h), xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                fontsize=6.6, fontweight="bold")
    for k, line in enumerate(lines):
        ax.annotate(line, (x + w / 2, y + h), xytext=(0, -12.5 - 7.6 * k), textcoords="offset points",
                    ha="center", va="top", fontsize=6.0, color="#333333")


def _arrow(ax, x1, y1, x2, y2, label=None, lx=0.08, ly=0.0, ha="left", dashed=False):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#555555", mutation_scale=7,
                                ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha=ha, va="center", fontsize=6, color="#333333",
                style="italic")


def architecture() -> None:
    plt = _mpl()
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 9.0)
    ax.axis("off")
    _box(ax, 0.3, 7.9, 4.6, 1.05, "XREAL Eye camera", ["on glasses, via Beam Pro"])
    _box(ax, 5.6, 7.9, 4.6, 1.05, "Overhead camera", ["development and results"], dashed=True)
    ax.add_patch(FancyBboxPatch((0.15, 2.35), 10.2, 4.75, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="#f2f2f2", ec="#777777", lw=0.7))
    ax.annotate("Laptop pipeline, 97 ms per frame", (0.4, 7.1), xytext=(0, -4), textcoords="offset points",
                va="top", fontsize=6.6, fontweight="bold")
    _box(ax, 0.35, 4.45, 3.15, 1.75, "Registration", ["SIFT + RANSAC", "pixels \u2194 tray mm"])
    _box(ax, 3.68, 4.45, 3.15, 1.75, "Detection", ["YOLO26s-seg", "tracking, pose"])
    _box(ax, 7.01, 4.45, 3.15, 1.75, "Hand tracking", ["MediaPipe", "runs in parallel"])
    _box(ax, 0.35, 2.5, 9.8, 1.5, "Hand lock and one-step guide",
         ["follows the instrument in the hand;", "advances only when it rests in its slot"], accent=True)
    _box(ax, 0.15, 0.1, 3.2, 1.6, "Glasses", ["XREAL One Pro", "3DoF display"])
    _box(ax, 3.65, 0.1, 3.2, 1.6, "Copilot agent", ["speech, cited", "answers, records"])
    _box(ax, 7.15, 0.1, 3.2, 1.6, "Session log", ["timestamped", "events"])
    _arrow(ax, 2.6, 7.9, 2.6, 7.1, "frames over Wi-Fi")
    _arrow(ax, 7.9, 7.9, 7.9, 7.1, "frames", dashed=True)
    for x in (1.92, 5.25, 8.58):
        _arrow(ax, x, 4.45, x, 4.0)
    for x in (1.75, 5.25, 8.75):
        _arrow(ax, x, 2.5, x, 1.7)
    fig.savefig(OUT / "architecture.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def handlock() -> None:
    plt = _mpl()
    from matplotlib.patches import Polygon
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 9.4)
    ax.axis("off")
    _box(ax, 0.2, 7.9, 4.8, 1.4, "On the bench", ["focus: next step in tray order"])
    _box(ax, 0.2, 5.3, 4.8, 1.55, "In the hand", ["name and target slot frozen;", "arrow follows the instrument"])
    ax.add_patch(Polygon([(2.6, 4.45), (4.3, 3.6), (2.6, 2.75), (0.9, 3.6)], closed=True, fc="white",
                         ec="#555555", lw=0.7))
    ax.text(2.6, 3.6, "In its slot?", ha="center", va="center", fontsize=7)
    _box(ax, 5.7, 2.85, 4.6, 1.55, "Correction, said once", ["“slide up about 40 mm”;", "stays the focus"])
    _box(ax, 0.2, 0.15, 4.8, 1.55, "Slot done", ["guide moves on;", "reopens if gone for 3 s"], accent=True)
    _arrow(ax, 2.6, 7.9, 2.6, 6.85, "fingers on it, moved ≥ 12 mm", lx=0.12)
    _arrow(ax, 2.6, 5.3, 2.6, 4.45, "still (< 6 mm), no hand, 0.8 s", lx=0.12)
    _arrow(ax, 2.6, 2.75, 2.6, 1.7, "yes: within 30 mm, 20°", lx=0.12)
    _arrow(ax, 4.3, 3.6, 5.7, 3.6)
    ax.text(5.0, 3.78, "no", ha="center", fontsize=6, style="italic", color="#333333")
    ax.annotate("", xy=(5.0, 6.1), xytext=(8.0, 4.4),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#555555", mutation_scale=7,
                                connectionstyle="angle,angleA=90,angleB=0,rad=0", shrinkA=0, shrinkB=0))
    ax.text(8.1, 5.6, "picked up again", fontsize=6, style="italic", color="#333333")
    fig.savefig(OUT / "handlock.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def robustness() -> None:
    plt = _mpl()
    d = json.loads((ROOT / "data" / "paper" / "detector_scores.json").read_text())
    base, dep = d["weights/paper_v4.pt"], d["weights/soup_v4_v7a_08.pt"]
    sets = [("clean", "Clean"), ("blur", "Blurred"), ("motion", "Motion-blurred"), ("dark", "Dark, noisy"),
            ("fresh", "Fresh clip"), ("fresh_motion", "Fresh, motion-blurred"), ("fresh_dark", "Fresh, dark"),
            ("held", "Hand-held (synthetic)")]
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    for i, (k, name) in enumerate(sets):
        y = len(sets) - 1 - i
        a, b = base[k]["mask50"], dep[k]["mask50"]
        ax.plot([a, b], [y, y], color="#bbbbbb", lw=1.6, zorder=1)
        ax.scatter([a], [y], s=16, color="#9a9a9a", zorder=2, label="Clean-trained (paper_v4)" if i == 0 else None)
        ax.scatter([b], [y], s=16, color="#1f5fa8", zorder=3, label="Deployed (averaged)" if i == 0 else None)
        ax.text(a - 0.02, y, f"{a:.3f}", ha="right", va="center", fontsize=6, color="#555555")
        ax.text(b + 0.02, y, f"{b:.3f}", ha="left", va="center", fontsize=6, color="#1f5fa8", fontweight="bold")
    ax.set_yticks(range(len(sets)))
    ax.set_yticklabels([n for _, n in sets][::-1])
    ax.set_xlim(0.3, 1.1)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Mask mAP50")
    ax.grid(axis="x", lw=0.4, color="#e0e0e0")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=6.3,
              handletextpad=0.3, columnspacing=1.2)
    fig.savefig(OUT / "robustness.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def printed() -> None:
    """The printed Kelly hemostat from its real design (tools/make_functional_models.py): the two halves closed
    and opened, and a cross-section of the ratchet teeth closed and pulled half a tooth open."""
    plt = _mpl()
    from shapely import affinity
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    from tools import make_functional_models as F

    cfg = F.INSTR["kelly_hemostat"]
    d = F.design_hinged("kelly_hemostat", cfg)
    A = unary_union(list(d["A"].values()))
    B = unary_union(list(d["B"].values()))
    P = d["info"]["pivot"]
    opened = min((affinity.rotate(B, s * cfg["open"], origin=tuple(P)) for s in (1, -1)),
                 key=lambda g: g.intersection(A).area)

    def fill(ax, g, color, alpha=0.85):
        for q in (g.geoms if hasattr(g, "geoms") else [g]):
            xs, ys = q.exterior.xy
            ax.fill(xs, ys, color=color, alpha=alpha, lw=0)
            for hole in q.interiors:
                hx, hy = hole.xy
                ax.fill(hx, hy, color="white", lw=0)

    # ratchet section: A's teeth point up, B's complementary teeth point down (pitch, tooth height as built)
    pitch, tooth, play, n = F.PITCH, F.TOOTH, 0.1, 4
    pts = [(0, -1.4)] + [pt for k in range(n) for pt in ((k * pitch, 0.0), ((k + 1) * pitch, tooth))]
    pts += [(n * pitch, 0.0), (n * pitch, -1.4)]
    a_sec = Polygon(pts).buffer(0)
    b_sec = box(0.0, -0.2, n * pitch, tooth + 1.3).difference(a_sec.buffer(play)).difference(
        box(-1, -2, n * pitch + 1, 0.0))
    b_sec = affinity.translate(b_sec, 0, play)
    pulled = affinity.translate(b_sec, -pitch / 2, 0)

    fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.55), gridspec_kw={"height_ratios": [1.15, 1]})
    blue, orange = "#3f7fc4", "#d98a2b"
    from shapely.ops import unary_union as _u
    bx0, by0, bx1, by1 = _u([A, B, opened]).bounds
    for ax, bg, title in ((axs[0][0], B, "(a) closed, as printed"),
                          (axs[0][1], opened, f"(b) opened {cfg['open']}\u00b0, no contact")):
        fill(ax, A, blue)
        fill(ax, bg, orange)
        ax.plot(*P, marker="+", color="black", ms=5, mew=0.8)
        ax.set_title(title, fontsize=6.6)
        ax.set_aspect("equal")
        ax.set_xlim(bx0 - 2, bx1 + 2)
        ax.set_ylim(by0 - 2, by1 + 2)
        ax.axis("off")
    for ax, bsec, title in ((axs[1][0], b_sec, "(c) ratchet section, closed"),
                            (axs[1][1], pulled, "(d) pulled half a tooth open")):
        fill(ax, a_sec, blue)
        fill(ax, bsec, orange, 0.75)
        clash = a_sec.intersection(bsec)
        if clash.area > 0.01:
            fill(ax, clash, "#d62728", 1.0)
        ax.set_title(title, fontsize=6.6)
        ax.set_aspect("equal")
        ax.set_xlim(-1.4, n * pitch + 0.8)
        ax.set_ylim(-1.5, tooth + 1.5)
        ax.tick_params(labelsize=5.5, length=2)
        ax.set_xlabel("mm", fontsize=5.8, labelpad=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.8)
    fig.savefig(OUT / "printed.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def cube(scan: str = "2026-10-13/130820") -> None:
    """The Rubik's cube tutor as the XREAL Eye on the glasses saw it: the two views of one scan, with the cube
    corners the tutor detected (saved in that scan's scan.jsonl) and the 3x3 sticker grid they imply. Cropped
    around the cube so nothing personal in the room is shown."""
    import numpy as np
    from pathlib import Path as _P
    d = _P.home() / "rubik_solver_AR_glasses" / "data" / "scans" / scan
    rec = {r["view"]: r for r in (json.loads(x) for x in (d / "scan.jsonl").read_text().splitlines() if x.strip())}
    panels = []
    for v in (1, 2):
        img = cv2.imread(str(d / f"view{v}.jpg"))
        k = np.array(rec[v]["keypoints"], float)
        quads = ([0, 1, 2, 3], [0, 3, 4, 5], [0, 5, 6, 1])
        for q in quads:
            P = k[q]
            for i in range(4):
                s = i / 3
                thick = 2 if i in (0, 3) else 1
                a, b = P[0] + (P[1] - P[0]) * s, P[3] + (P[2] - P[3]) * s
                cv2.line(img, tuple(int(c) for c in a), tuple(int(c) for c in b), (255, 229, 0), thick, cv2.LINE_AA)
                a, b = P[0] + (P[3] - P[0]) * s, P[1] + (P[2] - P[1]) * s
                cv2.line(img, tuple(int(c) for c in a), tuple(int(c) for c in b), (255, 229, 0), thick, cv2.LINE_AA)
        for p in k:
            cv2.circle(img, (int(p[0]), int(p[1])), 4, (0, 255, 255), -1, cv2.LINE_AA)
        x0, y0 = k.min(0)
        x1, y1 = k.max(0)
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.85
        h, w = img.shape[:2]
        xa, xb = int(max(0, cx - half * 1.2)), int(min(w, cx + half * 1.2))
        ya, yb = int(max(0, cy - half * 0.9)), int(min(h, cy + half * 0.9))
        panels.append(cv2.resize(img[ya:yb, xa:xb], (480, int(480 * (yb - ya) / (xb - xa)))))
    hh = min(p.shape[0] for p in panels)
    panels = [p[:hh] for p in panels]
    gap = np.full((hh, 12, 3), 255, np.uint8)
    cv2.imwrite(str(OUT / "cube.png"), np.hstack([panels[0], gap, panels[1]]))


def cube_moves(times=(20.0, 41.9, 178.3)) -> None:
    """Three moments of the Rubik's cube tutor guiding moves, from the screen recording of 12 Oct 2026 (laptop
    view): green turn arrow on the real cube, animated 3D cube beside it, tracked hands, instruction bar.
    Cropped below the chin (no face)."""
    import numpy as np
    from pathlib import Path as _P
    src = next((_P.home() / "Desktop" / "rubiks").glob("Screen Recording 2026-10-12*.mov"))
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    panels = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, fr = cap.read()
        if not ok:
            raise SystemExit(f"could not read {t} s of {src.name}")
        h, w = fr.shape[:2]
        crop = fr[int(0.15 * h):int(0.97 * h), int(0.12 * w):int(0.88 * w)]
        panels.append(cv2.resize(crop, (900, int(900 * crop.shape[0] / crop.shape[1]))))
    gap = np.full((panels[0].shape[0], 14, 3), 255, np.uint8)
    row = [panels[0]]
    for p_ in panels[1:]:
        row += [gap, p_]
    cv2.imwrite(str(OUT / "cube_moves.jpg"), np.hstack(row), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["architecture", "handlock", "robustness", "printed", "hud", "cube", "cube_moves"]
    for name in todo:
        globals()[name]()
        print("made", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
