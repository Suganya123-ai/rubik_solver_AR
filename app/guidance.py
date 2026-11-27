"""Placement guidance: matches tools to slots and builds the TrayState.

Pure logic, no Qt and no drawing, so it can be unit-tested and reused by a
future AR client.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from app.config import InstrumentDef, TrayDef
from app.layout import normalize_angle
from app.state import (CORRECT, EXTRA, MISALIGNED, OFF_TRAY, SLOT_COVERED, SLOT_EMPTY, SLOT_FILLED, SLOT_MISALIGNED,
                       SLOT_WRONG_TOOL, SPARE, WRONG_ZONE, Detection, SlotState, Step, ToolState, TrayState)

MODES = ("free", "guided", "fixup")


@dataclass
class LocatedTool:
    det: Detection
    pos_mm: tuple[float, float]
    zone: str | None
    angle_deg: float | None  # tray space
    angle_tol: float | None = None  # this tool's rotation tolerance (None = the engine's)


def tips_phrase(angle_deg: float) -> str:
    a = angle_deg % 360
    if 45 <= a < 135:
        return "tips up"
    if 135 <= a < 225:
        return "tips left"
    if 225 <= a < 315:
        return "tips down"
    return "tips right"


def angle_error(tool_angle: float, slot_angle: float, directed: bool) -> float:
    err = normalize_angle(tool_angle - slot_angle)
    if not directed:  # only the axis is known: 180 degrees apart counts as aligned
        if err > 90:
            err -= 180
        elif err <= -90:
            err += 180
    return err


def where_on_tray(tray, x: float, y: float) -> str:
    """Plain place on the tray, as the printed mat reads (its title at the bottom): 'top-right corner', 'centre'…"""
    w, h = tray.size_mm
    col = ("left", "middle", "right")[min(2, max(0, int(3 * x / w)))]
    row = ("top", "middle", "bottom")[min(2, max(0, int(3 * y / h)))]
    if row == col == "middle":
        return "centre"
    if row == "middle":
        return f"middle of the {col} side"
    if col == "middle":
        return f"{row} middle"
    return f"{row}-{col} corner"


def _round5(v: float) -> int:
    return int(5 * round(abs(v) / 5))


class GuidanceEngine:
    def __init__(self, instruments: dict[str, InstrumentDef], position_tolerance_mm: float = 15,
                 angle_tolerance_deg: float = 20, occupied_radius_mm: float = 18):
        self.instruments = instruments
        self.pos_tol = position_tolerance_mm
        self.angle_tol = angle_tolerance_deg
        self.occupied_radius = occupied_radius_mm

    def display_name(self, class_name: str) -> str:
        inst = self.instruments.get(class_name)
        return inst.name if inst else class_name.replace("_", " ")

    # ---- hints -------------------------------------------------------------
    def move_hint(self, dx_needed: float, dy_needed: float) -> str:
        parts = []
        if abs(dx_needed) > self.pos_tol / 2:
            parts.append(f"slide {'right' if dx_needed > 0 else 'left'} ~{_round5(dx_needed)} mm")
        if abs(dy_needed) > self.pos_tol / 2:
            parts.append(f"slide {'down' if dy_needed > 0 else 'up'} ~{_round5(dy_needed)} mm")
        return " · ".join(parts)

    def rotate_hint(self, err: float | None, slot_angle: float, directed: bool, tol: float | None = None) -> str:
        if err is None or abs(err) <= (tol or self.angle_tol):
            return ""
        if directed and abs(err) > 135:
            return f"turn it around ({tips_phrase(slot_angle)})"
        return f"rotate ~{_round5(err)}° {'clockwise' if err > 0 else 'counter-clockwise'}"

    def target_label(self, tray: TrayDef, slot_id: str) -> str:
        slot = next(s for s in tray.slots if s.id == slot_id)
        zone = tray.zones[slot.zone]
        return (f"→ {where_on_tray(tray, *slot.center_mm)} of the tray ({slot.id}, {zone.name} zone), "
                f"{tips_phrase(slot.angle_deg)}")

    # ---- main --------------------------------------------------------------
    def evaluate(self, tray: TrayDef, tools: list[LocatedTool], mode: str = "free",
                 covered: set[str] | frozenset[str] = frozenset(),
                 prefer: dict[int, str] | None = None) -> TrayState:
        """covered = slot ids whose gap is an approved exception (they count as done).
        prefer = {tool id: slot id}: a held tool keeps the slot it was given when picked up."""
        on_tray = {t.det.track_id: tray.contains(*t.pos_mm) for t in tools}
        assignment: dict[int, str] = {}  # tool id -> slot id
        slot_tool: dict[str, LocatedTool] = {}

        def dist(t: LocatedTool, s) -> float:
            return math.dist(t.pos_mm, s.center_mm)

        for tid, sid in (prefer or {}).items():
            t = next((x for x in tools if x.det.track_id == tid), None)
            s = next((x for x in tray.slots if x.id == sid), None)
            if t is not None and s is not None and s.instrument == t.det.class_name:
                assignment[tid] = sid
                slot_tool[sid] = t
        for instrument in tray.count_sheet:
            slots = [s for s in tray.slots if s.instrument == instrument]
            same = [t for t in tools if t.det.class_name == instrument]
            # Tools on the tray claim the nearest slots first, then tools on the bench.
            for group in ([t for t in same if on_tray[t.det.track_id]],
                          [t for t in same if not on_tray[t.det.track_id]]):
                pairs = sorted(((dist(t, s), t, s) for t in group for s in slots), key=lambda p: p[0])
                for _, t, s in pairs:
                    if t.det.track_id in assignment or s.id in slot_tool:
                        continue
                    assignment[t.det.track_id] = s.id
                    slot_tool[s.id] = t

        tool_states: list[ToolState] = []
        for t in tools:
            tid, name = t.det.track_id, t.det.class_name
            slot = next((s for s in tray.slots if s.id == assignment.get(tid)), None)
            zone = t.zone if on_tray[tid] else None
            ts = ToolState(id=tid, name=name, display_name=self.display_name(name),
                           confidence=round(t.det.confidence, 3), position_mm=_r(t.pos_mm),
                           angle_deg=None if t.angle_deg is None else round(t.angle_deg, 1),
                           current_zone=zone, expected_zone=slot.zone if slot else None,
                           target_slot=slot.id if slot else None, placement_status=SPARE,
                           correctly_placed=False)
            if slot is None:
                ts.placement_status = EXTRA if on_tray[tid] else SPARE
                if on_tray[tid]:
                    ts.hint = ("Extra - remove from tray" if name in tray.count_sheet
                               else "Not on this tray's count sheet - remove")
                elif name in tray.count_sheet:  # in the tray, but every slot for it is already claimed
                    taken = ", ".join(s.id for s in tray.slots if s.instrument == name)
                    ts.hint = f"slot {taken} already has one"
            else:
                dx, dy = slot.center_mm[0] - t.pos_mm[0], slot.center_mm[1] - t.pos_mm[1]
                ts.position_error_mm = round(math.hypot(dx, dy), 1)
                err = None if t.angle_deg is None else angle_error(t.angle_deg, slot.angle_deg,
                                                                    t.det.angle_directed)
                ts.angle_error_deg = None if err is None else round(err, 1)
                if not on_tray[tid]:
                    ts.placement_status = OFF_TRAY
                    ts.hint = self.target_label(tray, slot.id)
                elif zone != slot.zone:
                    ts.placement_status = WRONG_ZONE
                    ts.hint = self.target_label(tray, slot.id)
                elif ts.position_error_mm > self.pos_tol or (err is not None and abs(err) > (t.angle_tol or self.angle_tol)):
                    ts.placement_status = MISALIGNED
                    ts.hint = " · ".join(h for h in (self.move_hint(dx, dy) if ts.position_error_mm > self.pos_tol else "",
                                                     self.rotate_hint(err, slot.angle_deg, t.det.angle_directed,
                                                                      t.angle_tol)) if h)
                else:
                    ts.placement_status = CORRECT
                    ts.correctly_placed = True
                    ts.hint = f"✓ {slot.id}"
            tool_states.append(ts)

        by_id = {ts.id: ts for ts in tool_states}
        slot_states: list[SlotState] = []
        for s in sorted(tray.slots, key=lambda s: s.order):
            t = slot_tool.get(s.id)
            status, tool_id = SLOT_EMPTY, None
            if t is not None:
                st = by_id[t.det.track_id].placement_status
                if st == CORRECT:
                    status, tool_id = SLOT_FILLED, t.det.track_id
                elif st == MISALIGNED:
                    status, tool_id = SLOT_MISALIGNED, t.det.track_id
            if status == SLOT_EMPTY:
                for other in tools:
                    if (on_tray[other.det.track_id] and other is not t
                            and math.dist(other.pos_mm, s.center_mm) < self.occupied_radius):
                        status, tool_id = SLOT_WRONG_TOOL, other.det.track_id
                        break
            if status == SLOT_EMPTY and s.id in covered:
                status = SLOT_COVERED
            slot_states.append(SlotState(s.id, s.instrument, self.display_name(s.instrument), s.zone,
                                         s.center_mm, s.angle_deg, s.order, status, tool_id))

        present = Counter(ts.name for ts in tool_states if ts.placement_status not in (OFF_TRAY, SPARE))
        covered_n = Counter(s.instrument for s in slot_states if s.status == SLOT_COVERED)
        missing = [n for n, c in tray.count_sheet.items() for _ in range(c - present.get(n, 0) - covered_n[n])]
        extra = [ts.name for ts in tool_states if ts.placement_status == EXTRA]

        state = TrayState(tray_id=tray.id, tray_name=tray.name, mode=mode, tools=tool_states,
                          slots=slot_states, missing_tools=missing, extra_tools=extra)
        filled = sum(s.status in (SLOT_FILLED, SLOT_COVERED) for s in slot_states)
        state.progress = (filled, len(slot_states))
        state.complete = filled == len(slot_states) and not extra
        state.corrections = self._corrections(tray, state)
        state.next_step = self._next_step(tray, state, mode)
        return state

    # ---- steps -------------------------------------------------------------
    def slot_step(self, tray: TrayDef, state: TrayState, slot: SlotState, index: int, total: int) -> Step:
        tool = next((t for t in state.tools if t.target_slot == slot.id), None)
        zone = tray.zones[slot.zone].name
        tips = tips_phrase(slot.angle_deg)
        if tool and tool.placement_status == MISALIGNED:
            kind, text = "align", f"Adjust the {slot.display_name} in {slot.id}: {tool.hint}"
        elif tool and tool.placement_status == WRONG_ZONE:
            kind, text = "move", f"Move the {slot.display_name} to slot {slot.id} ({zone} zone), {tips}"
        else:
            kind, text = "place", f"Place the {slot.display_name} in slot {slot.id} ({zone} zone), {tips}"
        return Step(index, total, slot.id, tool.id if tool else None, slot.instrument,
                    f"Step {index} of {total}: {text}", kind)

    def _remove_step(self, tool: ToolState, index: int, total: int) -> Step:
        return Step(index, total, None, tool.id, tool.name,
                    f"Step {index} of {total}: Remove the extra {tool.display_name} from the tray", "remove")

    def _corrections(self, tray: TrayDef, state: TrayState) -> list[Step]:
        """Fix-up order: wrong-zone tools, then misaligned, then extras, then missing."""
        slots = {s.id: s for s in state.slots}
        wrong = [slots[t.target_slot] for t in state.tools if t.placement_status == WRONG_ZONE]
        misaligned = [s for s in state.slots if s.status == SLOT_MISALIGNED]
        extras = [t for t in state.tools if t.placement_status == EXTRA]
        done = {s.id for s in wrong + misaligned}
        missing = [s for s in state.slots if s.status in (SLOT_EMPTY, SLOT_WRONG_TOOL) and s.id not in done]
        total = len(wrong) + len(misaligned) + len(extras) + len(missing)
        steps: list[Step] = []
        for s in wrong + misaligned:
            steps.append(self.slot_step(tray, state, s, len(steps) + 1, total))
        for t in extras:
            steps.append(self._remove_step(t, len(steps) + 1, total))
        for s in missing:
            steps.append(self.slot_step(tray, state, s, len(steps) + 1, total))
        return steps

    def _next_step(self, tray: TrayDef, state: TrayState, mode: str) -> Step | None:
        if mode == "fixup":
            return state.corrections[0] if state.corrections else None
        if mode != "guided":
            return None
        total = len(state.slots)
        for i, s in enumerate(state.slots, start=1):  # slots are sorted by order
            if s.status not in (SLOT_FILLED, SLOT_COVERED):
                return self.slot_step(tray, state, s, i, total)
        extra = next((t for t in state.tools if t.placement_status == EXTRA), None)
        return self._remove_step(extra, total, total) if extra else None


def _r(p: tuple[float, float]) -> tuple[float, float]:
    return (round(p[0], 1), round(p[1], 1))
