"""Draws the HUD from a TrayState. Shared by laptop and glasses views.

Thin on purpose: no decisions are made here, it only renders what the pipeline
produced (zones, ghost slots, tools, arrows, the current instruction).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF, QTransform

from app.config import InstrumentDef, TrayDef
from app.layout import TrayLayout
from app.shapes import silhouette
from app.state import (CORRECT, EXTRA, MISALIGNED, OFF_TRAY, SLOT_COVERED, SLOT_FILLED, SLOT_MISALIGNED, SLOT_WRONG_TOOL,
                       SPARE, WRONG_ZONE, TrayState)

GREEN = QColor("#3ddc84")
RED = QColor("#ff4d4d")
AMBER = QColor("#ffb020")
CYAN = QColor("#3ec5ff")
MAGENTA = QColor("#ff4fd8")
WHITE = QColor("#ffffff")
GREY = QColor("#9aa0a6")

STATUS_COLOR = {CORRECT: GREEN, MISALIGNED: AMBER, WRONG_ZONE: RED, EXTRA: RED,
                OFF_TRAY: QColor("#dfe3e8"), SPARE: GREY}
FOCUS_COLOR = {"carry": CYAN, "ready": GREEN, "spare": AMBER, "aside": CYAN, "fix": AMBER,
               "first_fix": AMBER, "lost": CYAN, "step": CYAN, "other": AMBER, "wait": AMBER}
MODE_LABEL = {"free": "Check mode", "guided": "Guided setup", "fixup": "Fix-up mode"}
DISCLAIMER = "Research prototype - not a clinical device"
FONT_FAMILIES = ["Helvetica Neue", "Helvetica", "Arial", "Segoe UI", "DejaVu Sans"]


@dataclass
class HudStyle:
    glasses: bool = False

    @property
    def k(self) -> float:  # line/font scale
        return 1.7 if self.glasses else 1.0

    @property
    def zone_fill_alpha(self) -> int:
        return 0 if self.glasses else 38


@dataclass
class HudContext:
    state: TrayState | None
    layout: TrayLayout
    tray: TrayDef
    instruments: dict[str, InstrumentDef]
    transform: QTransform  # frame pixels -> widget
    rect: QRectF  # widget rect
    style: HudStyle
    now: float
    selected_id: int | None = None
    fps: float = 0.0
    recording: str = ""  # e.g. "REC 01:23 · P07 · C"
    calibration_points: list[tuple[float, float]] | None = None
    notice: str = ""
    answer: str = ""
    case_line: str = ""  # Copilot: "Case 4471 · OR 3 · assembling"
    pending: str = ""  # Copilot: action waiting for the technician's confirmation
    alert: str = ""  # Copilot: proactive alert
    voice: str = ""  # listening | transcribing
    procedure_step: str = ""  # a step procedure (work order) is running: no tray overlay, show this step


def _with_alpha(c: QColor, a: int) -> QColor:
    c = QColor(c)
    c.setAlpha(a)
    return c


def _font(px: float, bold: bool = False) -> QFont:
    f = QFont()
    f.setFamilies(FONT_FAMILIES)
    f.setPixelSize(max(int(px), 8))
    f.setBold(bold)
    return f


def _map(ctx: HudContext, pts_mm) -> list[QPointF]:
    return [ctx.transform.map(QPointF(float(x), float(y))) for x, y in ctx.layout.mm_to_px(pts_mm)]


def _shape_path(ctx: HudContext, inst: InstrumentDef, center, angle) -> QPainterPath:
    path = QPainterPath()
    path.setFillRule(Qt.WindingFill)
    for part in silhouette(inst, center, angle):
        path.addPolygon(QPolygonF(_map(ctx, part.pts)))
        path.closeSubpath()
    return path


def label(p: QPainter, pos: QPointF, text: str, color: QColor, px: float, *, bold: bool = False,
          anchor: str = "center", bg: int = 175, max_width: float | None = None) -> QRectF:
    p.setFont(_font(px, bold))
    flags = Qt.TextWordWrap | Qt.AlignLeft | Qt.TextDontClip
    fm = QFontMetricsF(p.font())
    natural = max(fm.horizontalAdvance(line) for line in text.split("\n")) + 4  # slack: no surprise wraps
    w = min(natural, max_width) if max_width else natural
    br = fm.boundingRect(QRectF(0, 0, w, 100_000), flags, text)
    pad = px * 0.35
    r = QRectF(0, 0, max(br.width(), w) + 2 * pad, br.height() + 2 * pad)
    if anchor == "center":
        r.moveCenter(pos)
    elif anchor == "bottom":
        r.moveCenter(QPointF(pos.x(), pos.y() - r.height() / 2))
    elif anchor == "topleft":
        r.moveTopLeft(pos)
    elif anchor == "topright":
        r.moveTopRight(pos)
    dev = p.device()  # keep the label on screen
    r.moveLeft(min(max(r.left(), 2), dev.width() - r.width() - 2))
    r.moveTop(min(max(r.top(), 2), dev.height() - r.height() - 2))
    if bg:
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, bg))
        p.drawRoundedRect(r, pad, pad)
    p.setPen(color)
    p.drawText(r.adjusted(pad, pad, -pad, -pad), flags, text)
    return r


def _arrow(p: QPainter, a: QPointF, b: QPointF, color: QColor, width: float) -> None:
    dx, dy = b.x() - a.x(), b.y() - a.y()
    d = math.hypot(dx, dy)
    if d < 30:
        return
    ux, uy = dx / d, dy / d
    a = QPointF(a.x() + ux * 14, a.y() + uy * 14)
    b = QPointF(b.x() - ux * 10, b.y() - uy * 10)
    pen = QPen(color, width, Qt.SolidLine, Qt.RoundCap)
    p.setPen(pen)
    p.drawLine(a, QPointF(b.x() - ux * width * 3, b.y() - uy * width * 3))
    head = width * 5
    left = QPointF(b.x() - ux * head - uy * head * 0.6, b.y() - uy * head + ux * head * 0.6)
    right = QPointF(b.x() - ux * head + uy * head * 0.6, b.y() - uy * head - ux * head * 0.6)
    p.setPen(Qt.NoPen)
    p.setBrush(color)
    p.drawPolygon(QPolygonF([b, left, right]))


def focus_of(st: TrayState, selected_id: int | None = None):
    """One thing at a time, like the cube solver: the tool being placed (picked up, and kept until it is put
    down in its slot - app/focus.py), else the tool in the hand, else the tool the user clicked, else the next
    step (guided / fix-up), else the first correction (check mode)."""
    if st.focus_kind:
        return st.tool(st.focus_id), st.focus_slot, None
    held = max((t for t in st.tools if t.held), key=lambda t: t.confidence, default=None)
    if held is not None:
        slot = held.target_slot if held.placement_status != CORRECT else None
        return held, slot, None
    sel = next((t for t in st.tools if t.id == selected_id), None)
    if sel is not None:
        return sel, (sel.target_slot if sel.placement_status != CORRECT else None), None
    step = st.next_step or (st.corrections[0] if st.corrections else None)
    if step is None:
        return None, None, None
    tool = next((t for t in st.tools if t.id == step.tool_id), None)
    return tool, step.slot_id, step


def paint_hud(p: QPainter, ctx: HudContext) -> None:
    p.setRenderHint(QPainter.Antialiasing)
    k = ctx.style.k
    tray, st = ctx.tray, ctx.state
    if ctx.procedure_step:  # e.g. lockout/tagout: the tray layout doesn't apply
        _chrome(p, ctx)
        return

    # Tray outline and zones: thin lines only (the zone names are printed on the mat)
    tw, th = tray.size_mm
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(_with_alpha(WHITE, 170), 2 * k))
    p.drawPolygon(QPolygonF(_map(ctx, [(0, 0), (tw, 0), (tw, th), (0, th)])))
    for z in tray.zones.values():
        x, y, w, h = z.rect
        p.setPen(QPen(_with_alpha(QColor(z.color), 110), 1.2 * k))
        p.drawPolygon(QPolygonF(_map(ctx, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])))

    if st is None:
        _chrome(p, ctx)
        return

    ftool, fslot, _ = focus_of(st, ctx.selected_id)
    fid = ftool.id if ftool else None
    pulse = 0.5 + 0.5 * math.sin(ctx.now * 5)

    # Slots: the focus slot glows; filled slots disappear; the rest stay as a faint template, no text
    for s in st.slots:
        inst = ctx.instruments.get(s.instrument)
        if inst is None or (s.status == SLOT_FILLED and s.id != fslot):
            continue
        path = _shape_path(ctx, inst, s.center_mm, s.angle_deg)
        if s.id == fslot:
            p.setBrush(_with_alpha(CYAN, int(50 + 90 * pulse)))
            p.setPen(QPen(CYAN, 3 * k))
        elif s.status == SLOT_COVERED:  # approved exception, e.g. a substitute instrument
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(_with_alpha(GREEN, 120), 1.2 * k, Qt.DashDotLine))
        else:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(_with_alpha(WHITE, 70 if ctx.style.glasses else 95), 1.1 * k, Qt.DashLine))
        p.drawPath(path)
        if s.id == fslot:
            a = math.radians(s.angle_deg)
            end = (s.center_mm[0] - math.cos(a) * (inst.length_mm / 2 + 10),
                   s.center_mm[1] + math.sin(a) * (inst.length_mm / 2 + 10))
            label(p, _map(ctx, [end])[0], f"{s.id} {s.display_name}", CYAN, 13 * k, bold=True, bg=170)

    # Tools: only the focus tool gets a fill, a label and an arrow
    slots = {s.id: s for s in st.slots}
    for t in st.tools:
        inst = ctx.instruments.get(t.name)
        if inst is None or t.position_mm is None:
            continue
        angle = t.angle_deg if t.angle_deg is not None else 90
        col = STATUS_COLOR.get(t.placement_status, WHITE)
        if t.outline:  # trained detector: the real mask outline
            path = QPainterPath()
            path.addPolygon(QPolygonF([ctx.transform.map(QPointF(x, y)) for x, y in t.outline]))
            path.closeSubpath()
        else:
            path = _shape_path(ctx, inst, t.position_mm, angle)
        focus = t.id == fid
        if focus:
            col = CYAN if t.held or t.placement_status in (OFF_TRAY, SPARE) else col
            p.setBrush(_with_alpha(col, 150 if ctx.style.glasses else 80) if t.outline
                       else _with_alpha(col, 200))
            p.setPen(QPen(col, 3 * k))
        elif t.placement_status == CORRECT:  # done: a quiet green line, nothing else
            p.setBrush(Qt.NoBrush if t.outline else _with_alpha(GREEN, 120))
            p.setPen(QPen(_with_alpha(GREEN, 170), 1.4 * k))
        else:
            p.setBrush(Qt.NoBrush if t.outline else _with_alpha(col, 110))
            p.setPen(QPen(_with_alpha(col, 150), 1.4 * k))
        p.drawPath(path)
        if t.defect_status == "defect":  # possible damage: dashed outline; the reason only on the focus tool
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(MAGENTA, (3 if focus else 1.6) * k, Qt.DashLine))
            p.drawPath(path)
        if not focus:
            continue
        top = path.boundingRect().top()
        c = _map(ctx, [t.position_mm])[0]
        text = t.display_name
        if t.placement_status in (MISALIGNED, WRONG_ZONE, EXTRA) and t.hint and not t.held:
            text += f"\n{t.hint}"
        if t.hinge == "closed":
            text += "\n⚠ closed: open the ratchet"
        if t.size_note:
            text += f"\n⚠ {t.size_note}"
        if t.defect_status == "defect":
            text += f"\n⚠ INSPECT{': ' + t.defect_reason if t.defect_reason else ''}"
        if t.udi:
            text += f"\nUDI {t.udi} " + ("✓" if t.udi_match else "≠ check!" if t.udi_match is False else "?")
        label(p, QPointF(c.x(), top - 4), text, col, 13 * k, bold=True, anchor="bottom", max_width=260 * k)
        if fslot and fslot in slots and t.placement_status != CORRECT:
            a, b = _map(ctx, [t.position_mm, slots[fslot].center_mm])
            _arrow(p, a, b, CYAN, 3.4 * k)

    if ftool is None and st.focus_pos_mm and fslot and fslot in slots:  # tool hidden in the hand
        a, b = _map(ctx, [st.focus_pos_mm, slots[fslot].center_mm])
        _arrow(p, a, b, CYAN, 3.4 * k)
    if st.hands_px and not ctx.style.glasses:  # laptop view: show that the hands are tracked
        p.setPen(Qt.NoPen)
        p.setBrush(_with_alpha(CYAN, 150))
        for pts in st.hands_px:
            for i in (4, 8, 12, 16, 20):
                p.drawEllipse(ctx.transform.map(QPointF(*pts[i])), 4 * k, 4 * k)

    _chrome(p, ctx)


def _chrome(p: QPainter, ctx: HudContext) -> None:
    """Banner, instruction bar, disclaimer, recording indicator, calibration."""
    k, r, st = ctx.style.k, ctx.rect, ctx.state
    m = 10 * k

    # Top-left: tray + mode + progress
    if st is not None:
        head = (ctx.case_line if ctx.procedure_step else
                f"{st.tray_name}  ·  {MODE_LABEL.get(st.mode, st.mode)}  ·  {st.progress[0]}/{st.progress[1]}")
        label(p, QPointF(r.left() + m, r.top() + m), head, WHITE, 15 * k, bold=True, anchor="topleft")
        if ctx.case_line and not ctx.procedure_step:
            label(p, QPointF(r.left() + m, r.top() + m + 32 * k), ctx.case_line, CYAN, 12.5 * k, bold=True,
                  anchor="topleft")
        g = st.tray_guess
        if g and g["enough_evidence"] and g["tray_id"] != st.tray_id and g["confidence"] > 0.6:
            label(p, QPointF(r.left() + m, r.top() + m + 58 * k),
                  f"Contents look like: {g['tray_name']} ({g['confidence']:.0%})", AMBER, 12 * k, anchor="topleft")

    # Top-right: recording + fps
    right = r.right() - m
    y = r.top() + m
    if ctx.recording:
        on = int(ctx.now * 2) % 2 == 0
        rr = label(p, QPointF(right, y), f"● {ctx.recording}", RED if on else _with_alpha(RED, 140), 14 * k,
                   bold=True, anchor="topright")
        y = rr.bottom() + 4
    if ctx.voice:
        rr = label(p, QPointF(right, y), "🎤 Listening… (release to send)" if ctx.voice == "listening"
                   else "🎤 Understanding…", RED if ctx.voice == "listening" else AMBER, 15 * k, bold=True,
                   anchor="topright")
        y = rr.bottom() + 4
    if ctx.fps and not ctx.style.glasses:
        rr = label(p, QPointF(right, y), f"{ctx.fps:.0f} fps", GREY, 11, anchor="topright")
        y = rr.bottom() + 3
    if st is not None and st.tray_status and not ctx.style.glasses:  # how the tray is being followed
        ok = "printed mat ·" in st.tray_status and "ago" not in st.tray_status
        label(p, QPointF(right, y), st.tray_status + ("" if ok else "  (T: search again)"), GREY if ok else AMBER,
              11, anchor="topright")
    if ctx.notice:
        label(p, QPointF(r.left() + m, r.top() + m + 84 * k), ctx.notice, AMBER, 11 * k, anchor="topleft")

    # Bottom: instruction bar
    lines: list[tuple[str, QColor]] = []
    held = None if st is None else max((t for t in st.tools if t.held), key=lambda t: t.confidence, default=None)
    locked = st is not None and bool(st.focus_text)
    carrying = st is not None and st.focus_kind in ("carry", "ready", "spare")
    if ctx.alert and held is None and not carrying:  # while a tool is in the hand, only its instruction is shown
        lines.append(("⚠ " + ctx.alert, AMBER))
    if ctx.pending:
        lines.append((f"CONFIRM?  {ctx.pending}  Say 'confirm' or 'cancel'.", AMBER))
    if ctx.procedure_step and not ctx.pending:
        lines.append((ctx.procedure_step, CYAN))
    if locked and not ctx.pending:  # the tool being placed, until it is in its slot
        lines.append((st.focus_text, FOCUS_COLOR.get(st.focus_kind, CYAN)))
    elif held is not None and not ctx.pending:  # like the cube solver: what's in your hand and where it goes
        if held.placement_status == CORRECT:
            lines.append((f"✋ {held.display_name} - in place ({held.target_slot}) ✓", GREEN))
        elif held.target_slot:
            where = held.hint if held.placement_status in (OFF_TRAY, WRONG_ZONE) else f"→ {held.target_slot}: {held.hint}"
            lines.append((f"✋ In your hand: {held.display_name}  {where}", CYAN))
        elif held.hint:  # in the tray, but its slot is already claimed
            lines.append((f"✋ In your hand: {held.display_name} - {held.hint}", AMBER))
        else:
            lines.append((f"✋ In your hand: {held.display_name} - not needed in this tray, keep it on the side",
                          AMBER))
    elif st is not None and not ctx.pending:
        step = st.next_step or (st.corrections[0] if st.corrections else None)
        if step:  # one instruction at a time, the same one the overlay highlights
            lines.append((step.text, CYAN))
        elif st.complete:
            lines.append(("✓ Tray complete - matches the count sheet", GREEN))
    if ctx.answer:
        lines.append((ctx.answer, WHITE))
    y = r.bottom() - m
    for text, col in reversed(lines):
        rr = label(p, QPointF(r.center().x(), y), text, col, (17 if col is not WHITE or not ctx.answer else 14) * k,
                   bold=col is not WHITE, anchor="bottom", bg=200, max_width=r.width() - 4 * m)
        y = rr.top() - 6
    label(p, QPointF(right, y - 2), DISCLAIMER, _with_alpha(WHITE, 150), 10 * k, anchor="topright", bg=90)

    # Calibration overlay
    if ctx.calibration_points is not None:
        names = ["top-left", "top-right", "bottom-right", "bottom-left"]
        n = len(ctx.calibration_points)
        pts = [ctx.transform.map(QPointF(x, y)) for x, y in ctx.calibration_points]
        p.setPen(QPen(AMBER, 2))
        for i, q in enumerate(pts):
            p.setBrush(AMBER)
            p.drawEllipse(q, 6, 6)
            if i:
                p.drawLine(pts[i - 1], q)
        if n < 4:
            label(p, r.center(), f"CALIBRATION: click the tray's {names[n]} corner ({n + 1}/4)\nEsc to cancel",
                  AMBER, 18, bold=True)


def frame_transform(frame_w: int, frame_h: int, widget_w: float, widget_h: float) -> QTransform:
    """Letterboxed fit of the frame into the widget."""
    s = min(widget_w / frame_w, widget_h / frame_h)
    ox, oy = (widget_w - frame_w * s) / 2, (widget_h - frame_h * s) / 2
    return QTransform(s, 0, 0, s, ox, oy)


__all__ = ["HudContext", "HudStyle", "paint_hud", "frame_transform", "focus_of"]
