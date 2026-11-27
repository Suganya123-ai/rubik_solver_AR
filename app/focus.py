"""One instrument at a time.

HandLock (before the tray is evaluated) - which tool is in the hand:
  Fingers on a tool and the tool moves (or disappears under the fingers) = picked up. From then on that tool is
  followed by where it and the hand are, not by the tracker's id or the detector's name for it: its name is
  frozen to what it was called while lying flat (paper tools lifted off the mat get renamed), and its target
  slot is fixed when it is picked up (no flipping between B1 and B2). The pipeline renames the detection to the
  frozen name, so every check that follows agrees on what it is.

Guide (after) - what to show and say:
  While a tool is held, everything is about that tool until it has been put down in its slot and left there
  (in place, still, no hand on it). Hovering over the slot doesn't count. Put down wrong: the correction is
  shown and spoken; picking up another tool then gets "first finish the ...". Nothing in the hand: in guided
  mode the next step in order. Slots, once done, stay done through flicker; one only comes back after its tool
  has been gone for 3 s, and then after the current tool.
Pure logic (no Qt); app/pipeline.py feeds it every frame.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from app.state import (CORRECT, EXTRA, MISALIGNED, OFF_TRAY, SLOT_COVERED, SLOT_FILLED, SLOT_WRONG_TOOL, SPARE,
                       WRONG_ZONE, SlotState, Step, ToolState, TrayState)

WRONG_ON_TRAY = (MISALIGNED, WRONG_ZONE, EXTRA)


def join_say(parts: list[str]) -> str:
    """Several spoken lines as one utterance, each ending as a sentence."""
    return " ".join(p if p.rstrip().endswith((".", "!", "?")) else p.rstrip() + "." for p in parts if p)


def spoken(text: str) -> str:
    """Instruction text -> something a speech engine reads naturally."""
    for a, b in (("✋ ", ""), ("✓", ""), ("→ ", ""), ("→", ""), (" · ", ", "), ("~", "about "),
                 ("°", " degrees"), (" mm", " millimetres"), (" - ", ", ")):
        text = text.replace(a, b)
    return " ".join(text.split())


def fix_text(t: ToolState) -> tuple[str, str]:
    """-> (shown, spoken) correction for a tool lying in the wrong place on the tray."""
    if t.placement_status == MISALIGNED:
        return (f"Not yet - {t.display_name} in {t.target_slot}: {t.hint}",
                f"Not quite. {t.hint[:1].upper() + t.hint[1:]}.")
    if t.placement_status == WRONG_ZONE:
        where = t.hint.lstrip("→ ")
        return (f"Wrong section - {t.display_name} → {where}",
                f"Wrong section. The {t.display_name} goes to the {where}.")
    return f"{t.display_name}: {t.hint}", f"The {t.display_name} doesn't belong here. {t.hint}."  # EXTRA


# ---- which tool is in the hand ---------------------------------------------------------------------------
@dataclass
class Held:
    name: str  # frozen when it was picked up
    slot: str | None  # fixed target slot (None: not needed / every slot for it is filled)
    det_id: int | None  # the detection that is this tool this frame (None: hidden in the hand)
    pos: tuple[float, float]  # mm: the tool, or the hand while the tool is hidden
    in_hand: bool
    since: float
    seen_t: float
    status: str = ""  # its placement status last frame (set by Guide)
    rename: bool = True  # in the hand / just moved: use the frozen name. At rest: the detector's own name


class HandLock:
    PICK_MM = 12.0  # fingers on it and moved this far = picked up
    CONTACT_S = 0.12  # fingers on it at least this long first
    FOLLOW_MM = 150.0  # the held tool can't jump further than this between frames
    HAND_MM = 200.0  # a hidden tool is "in the hand" if a hand is this close to where it was
    LOST_S = 8.0  # neither tool nor hand seen this long: let go of the lock

    def __init__(self):
        self.reset()

    REST_S = 0.6  # lying still, no hand on it, this long = at rest: the detector's name is trusted again
    PILE_S = 0.7  # a tool at rest this long is not the one being carried (picked-up tools are re-found among
    # the others, never among tools lying still in the pile next to the hand)

    def reset(self) -> None:
        self.held: Held | None = None
        self.other: str | None = None  # another tool picked up while the held one still lies wrong
        self._contact: dict[int, tuple[float, tuple[float, float], str]] = {}  # id -> (since, pos, name then)
        self._rest: deque[tuple[float, tuple[float, float], str]] = deque()  # (time, pos, name) of untouched tools
        self._first_seen: dict[int, float] = {}
        self._last_seen: dict[int, float] = {}
        self._rest_since: dict[int, float] = {}
        self._still_since: dict[int, float] = {}  # not moving (touched or not): tools lying in the pile

    def release(self) -> None:
        self.held, self.other = None, None

    def pre(self, located: list, hand_on: dict[int, bool], hands_mm: list[np.ndarray], now: float,
            slot_for: Callable[[str, tuple[float, float]], str | None],
            moving: dict[int, bool] | None = None) -> Held | None:
        moving = moving or {}
        by_id = {lt.det.track_id: lt for lt in located}
        for lt in located:
            tid = lt.det.track_id
            self._first_seen.setdefault(tid, now)
            self._last_seen[tid] = now
            if moving.get(tid):
                self._still_since.pop(tid, None)
            else:
                self._still_since.setdefault(tid, now)
            if hand_on.get(tid) or moving.get(tid):
                self._rest_since.pop(tid, None)
            else:  # lying untouched: remember what it is called (before a hand gets to it)
                self._rest_since.setdefault(tid, now)
                self._rest.append((now, lt.pos_mm, lt.det.class_name))
        while self._rest and now - self._rest[0][0] > 3.0:
            self._rest.popleft()
        for tid in [k for k, t in self._last_seen.items() if now - t > 3.0]:
            for d in (self._first_seen, self._last_seen, self._rest_since, self._still_since):
                d.pop(tid, None)
        for tid, on in hand_on.items():
            if on and tid not in self._contact and tid in by_id:
                lt = by_id[tid]
                own = now - self._first_seen[tid] >= 0.5  # seen long enough: its own (voted) name
                name = lt.det.class_name if own else self._rest_name(lt.pos_mm, lt.det.class_name)
                self._contact[tid] = (now, lt.pos_mm, name)
        for tid in [k for k, (t0, p0, _) in self._contact.items()
                    if (k in by_id and not hand_on.get(k)) or (k not in by_id and now - t0 > 1.5)]:
            self._contact.pop(tid)

        if self.held is not None:
            self._follow(by_id, hand_on, hands_mm, now)
            self._at_rest(by_id, now, slot_for)

        self.other = None
        for tid, (t0, p0, name0) in self._contact.items():
            if self.held is not None and tid == self.held.det_id:
                continue
            lt = by_id.get(tid)
            moved = lt is not None and math.dist(lt.pos_mm, p0) >= self.PICK_MM
            vanished = lt is None and _near_hand(hands_mm, p0, 100.0)
            if not (moved or vanished) or now - t0 < self.CONTACT_S:
                continue
            if self.held is not None and self.held.status not in (OFF_TRAY, SPARE, CORRECT) \
                    and not self.held.in_hand:
                self.other = name0  # the held one still lies wrong on the tray: finish that first
                continue
            pos = lt.pos_mm if lt is not None else p0
            self.held = Held(name0, slot_for(name0, p0), tid if lt is not None else None, pos, True, now, now)
            self._contact.clear()  # these touches belonged to the pickup (incl. the tool's own older ids)
            break
        return self.held

    def _rest_name(self, pos, current: str) -> str:
        """A track that only just appeared: the name of the untouched tool seen closest to this spot lately."""
        near = [(math.dist(p, pos), n) for t, p, n in self._rest if math.dist(p, pos) < 15]
        return min(near)[1] if near else current

    def _at_rest(self, by_id, now: float, slot_for) -> None:
        """Put down and left alone: the detector reads a tool lying flat far better than one in the air, so its
        name wins again (and the target slot follows it)."""
        h = self.held
        if h is None or h.det_id is None or h.det_id not in by_id:
            if h is not None:
                h.rename = h.det_id is None
            return
        rest = now - self._rest_since.get(h.det_id, now)
        h.rename = rest < self.REST_S
        name = by_id[h.det_id].det.class_name
        if not h.rename and name != h.name:
            h.name, h.slot = name, slot_for(name, by_id[h.det_id].pos_mm)

    def _follow(self, by_id, hand_on, hands_mm, now: float) -> None:
        h = self.held
        lt = by_id.get(h.det_id) if h.det_id is not None else None
        if lt is not None and math.dist(lt.pos_mm, h.pos) > self.FOLLOW_MM:
            lt = None  # the tracker gave this id to something else
        if lt is None:  # find it again by where it is: something under the fingers first, then nearby -
            # but never a tool that has been lying still (the pile the hand reaches past)
            def free(x) -> bool:  # not lying still in the pile (a finger brushing it doesn't change that)
                return now - self._still_since.get(x.det.track_id, now) < self.PILE_S
            touched = [x for x in by_id.values() if hand_on.get(x.det.track_id) and free(x)
                       and math.dist(x.pos_mm, h.pos) < self.FOLLOW_MM * 1.6]
            near = [x for x in by_id.values() if free(x) and math.dist(x.pos_mm, h.pos) < 60]
            pool = touched or near
            lt = min(pool, key=lambda x: math.dist(x.pos_mm, h.pos)) if pool else None
        if lt is not None:
            h.det_id, h.pos, h.seen_t = lt.det.track_id, lt.pos_mm, now
            h.in_hand = bool(hand_on.get(lt.det.track_id))
            return
        h.det_id = None  # hidden in the fingers? then it is where the hand is
        hand = _nearest_hand_point(hands_mm, h.pos, self.HAND_MM)
        if hand is not None:
            h.pos, h.seen_t, h.in_hand = hand, now, True
        elif now - h.seen_t > self.LOST_S:
            self.release()


def _near_hand(hands_mm: list[np.ndarray], pos, radius: float) -> bool:
    return _nearest_hand_point(hands_mm, pos, radius) is not None


def _nearest_hand_point(hands_mm: list[np.ndarray], pos, radius: float):
    best, bd = None, radius
    for pts in hands_mm:
        grip = (pts[4] + pts[8]) / 2  # between thumb and index finger tips
        d = math.dist(grip, pos)
        if d < bd:
            best, bd = (float(grip[0]), float(grip[1])), d
    return best


# ---- what to show and say ----------------------------------------------------------------------------------
class Guide:
    def __init__(self, display: Callable[[str], str] = lambda n: n.replace("_", " ").capitalize(),
                 settle_s: float = 0.8, still_mm: float = 6.0, undo_s: float = 3.0, long_still_s: float = 6.0):
        self.display = display
        self.settle_s, self.still_mm, self.undo_s, self.long_still_s = settle_s, still_mm, undo_s, long_still_s
        self.reset()

    def reset(self) -> None:
        self.done: set[str] = set()
        self.current: str | None = None  # guided mode: the next slot in order
        self.placed = False  # the held tool was just placed (the pipeline then releases the hand lock)
        self._hist: dict[int, deque] = {}  # tool id -> (time, pos, in place?, moving, hand on it)
        self._undone_since: dict[str, float] = {}
        self._told: set = set()  # corrections already spoken for this put-down
        self._told_other: str | None = None

    def slot_for(self, slots: list[SlotState], name: str, pos) -> str | None:
        """Target for a tool just picked up: the slot it was lifted out of, else the first free one in order."""
        mine = [s for s in slots if s.instrument == name and s.status != SLOT_COVERED]
        lifted = [s for s in mine if math.dist(s.center_mm, pos) < 30]
        if lifted:
            self.done.discard(lifted[0].id)
            return lifted[0].id
        free = [s for s in mine if s.id not in self.done]
        return free[0].id if free else None

    def update(self, state: TrayState, touch: dict[int, tuple[bool, bool]], now: float,
               step_for: Callable[[SlotState, int, int], Step], held: Held | None = None,
               other: str | None = None, suggest: bool = True) -> None:
        slots = {s.id: s for s in state.slots}
        order = list(state.slots)  # guided order
        say: list[str] = []
        self.placed = False
        self._record(state, touch, now)
        if held is not None and held.slot in self.done and held.in_hand:
            self.done.discard(held.slot)  # lifted back out of its slot

        # 1) slots done / undone (sticky)
        for s in order:
            if s.status == SLOT_COVERED:
                self.done.add(s.id)
                continue
            t = state.tool(s.tool_id) if s.status == SLOT_FILLED else None
            if t is not None and self._settled(t.id, now):
                self._undone_since.pop(s.id, None)
                if s.id not in self.done:
                    self.done.add(s.id)
                    if held is not None and (t.id == held.det_id or (held.det_id is None and t.name == held.name)):
                        say.append(f"{t.display_name} placed in {s.id}.")
                        self.placed = True
                    elif held is None and self.current and s.instrument == slots[self.current].instrument:
                        say.append(f"{t.display_name} placed in {s.id}.")
            elif s.id in self.done:
                if s.status == SLOT_FILLED:
                    self._undone_since.pop(s.id, None)
                elif now - self._undone_since.setdefault(s.id, now) > self.undo_s:
                    self.done.discard(s.id)
                    self._undone_since.pop(s.id, None)
        if self.placed:
            held = None

        # 2) guided mode: the next step in order, kept until it is done
        announced = False
        if suggest and (self.current not in slots or self.current in self.done):
            prev, self.current = self.current, next((s.id for s in order if s.id not in self.done), None)
            self._told.clear()
            if self.current is not None and held is None:
                s = slots[self.current]
                text = step_for(s, order.index(s) + 1, len(order)).text.split(": ", 1)[-1]
                say.append(("Next: " if prev is not None or say else "") + text)
                announced = True
        elif not suggest:
            self.current = None
        if suggest:
            state.progress = (sum(s.id in self.done for s in order), len(order))
            if self.current is None and held is None:
                state.complete = not state.extra_tools
        step = None
        if self.current is not None:
            s = slots[self.current]
            step = step_for(s, order.index(s) + 1, len(order))
            state.next_step = step
        elif suggest:
            state.next_step = None

        # 3) focus: the held tool, else the next step
        kind = text = ""
        fslot, fid, fpos = None, None, None
        if held is not None:
            kind, text, fslot, fid, fpos = self._held_focus(state, held, other, now, say)
        elif step is not None:
            kind, text, fslot, fid = self._step_focus(state, slots[self.current], step, announced)
        state.focus_id, state.focus_slot, state.focus_kind, state.focus_text = fid, fslot, kind, text
        state.focus_pos_mm = fpos
        state.focus_say = spoken(join_say(say)) if say else ""

    # ---- helpers -------------------------------------------------------------------------------------
    def _held_focus(self, state: TrayState, held: Held, other: str | None, now: float, say: list[str]):
        t = state.tool(held.det_id) if held.det_id is not None else None
        name = self.display(held.name)
        slot = held.slot
        if t is None:  # hidden in the hand: point from the hand
            where = f"→ {slot}" if slot else "- not needed in this tray, keep it on the side"
            return "carry", f"✋ In your hand: {name}  {where}", slot, None, held.pos
        held.status = t.placement_status
        st = t.placement_status
        if held.in_hand:
            t.held = True
            self._told.discard(t.id)
            self._told_other = None
            if slot is None:
                hint = t.hint or "not needed in this tray, keep it on the side"
                return "spare", f"✋ In your hand: {name} - {hint}", None, t.id, None
            if st == CORRECT:
                return "ready", f"✋ {name} - right over {slot} ✓ put it down", slot, t.id, None
            if st in (OFF_TRAY, WRONG_ZONE):
                return "carry", f"✋ In your hand: {name}  {t.hint}", slot, t.id, None
            return "carry", f"✋ In your hand: {name}  → {slot}: {t.hint}", slot, t.id, None
        if st == CORRECT:
            return "ready", f"✓ {name} in {slot}", slot, t.id, None
        if st in WRONG_ON_TRAY:
            text, speech = fix_text(t)
            if other is not None:
                if self._told_other != other:
                    self._told_other = other
                    say.append(f"First finish the {name}. {speech}")
                return "first_fix", f"First finish: {text}", slot, t.id, None
            if t.id not in self._told and self._settled(t.id, now, need_in_place=False):
                self._told.add(t.id)
                say.append(speech)
            return "fix", text, slot, t.id, None
        if slot is None:  # not needed here and put back off the tray
            return "spare", f"{name} - not needed in this tray, keep it on the side", None, t.id, None
        return "aside", f"{name} {t.hint}", slot, t.id, None

    def _step_focus(self, state: TrayState, s: SlotState, step: Step, announced: bool):
        same = [t for t in state.tools if t.name == s.instrument and t.position_mm is not None
                and not (t.placement_status == CORRECT and t.target_slot in self.done)]
        free = {x.id for x in state.slots if x.instrument == s.instrument and x.id not in self.done}
        pool = [t for t in same if t.target_slot in free] or same
        tool = min(pool, key=lambda t: math.dist(t.position_mm, s.center_mm), default=None)
        if tool is not None and tool.placement_status in WRONG_ON_TRAY:
            if announced:
                self._told.add(tool.id)  # the announced step already says how to fix it
            text, _ = fix_text(tool)
            return "fix", text, s.id, tool.id
        note = " - first take out what's lying in it" if s.status == SLOT_WRONG_TOOL else ""
        return "step", step.text + note, s.id, tool.id if tool else None

    def _record(self, state: TrayState, touch: dict[int, tuple[bool, bool]], now: float) -> None:
        seen = set()
        for t in state.tools:
            if t.position_mm is None:
                continue
            seen.add(t.id)
            moving, hand = touch.get(t.id, (False, False))
            h = self._hist.setdefault(t.id, deque())
            h.append((now, t.position_mm, t.placement_status == CORRECT, moving, hand))
            while h and now - h[0][0] > self.long_still_s + 0.5:
                h.popleft()
        for k in [k for k in self._hist if k not in seen]:
            self._hist.pop(k)

    def _settled(self, tool_id: int, now: float, need_in_place: bool = True) -> bool:
        """Left alone: still (< still_mm) and no hand on it for settle_s, or still and not moving for
        long_still_s (a hand or skin seen by mistake can't block it forever)."""
        h = self._hist.get(tool_id)
        if not h:
            return False
        last = h[-1]

        def calm(span: float, hand_ok: bool) -> bool:
            if now - h[0][0] < span * 0.95:
                return False
            win = [e for e in h if now - e[0] <= span]
            if any(e[3] for e in win) if hand_ok else any(e[4] for e in win):
                return False
            if max(math.dist(e[1], last[1]) for e in win) > self.still_mm:
                return False
            return not need_in_place or sum(e[2] for e in win) >= 0.8 * len(win)

        return calm(self.settle_s, False) or calm(self.long_still_s, True)


__all__ = ["Guide", "HandLock", "Held", "fix_text", "join_say", "spoken"]
