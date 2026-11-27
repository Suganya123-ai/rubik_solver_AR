"""Frame -> detections -> tray layout -> guidance -> TrayState. No Qt here."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from app.config import InstrumentDef, TrayDef
from app.defects.base import DefectChecker
from app.detectors.base import Detector
from app.focus import Guide, HandLock
from app.guidance import MODES, GuidanceEngine, LocatedTool
from app.hands import create_hand_tracker, hand_on_mask
from app.layout import TrayLayout
from app.state import CORRECT, OFF_TRAY, SPARE, TrayState
from app.tracking import TrackSmoother
from app.tray_finder import TrayFinder
from app.size_check import length_mm, size_note
from app.udi import CodeReader
from app.tray_id import TrayIdentifier


class Pipeline:
    def __init__(self, settings: dict, trays: dict[str, TrayDef], instruments: dict[str, InstrumentDef],
                 detector: Detector, defect_checker: DefectChecker):
        self.trays, self.instruments = trays, instruments
        self.detector, self.defects = detector, defect_checker
        g = settings.get("guidance", {})
        self.engine = GuidanceEngine(instruments, g.get("position_tolerance_mm", 15),
                                     g.get("angle_tolerance_deg", 20), g.get("occupied_radius_mm", 18))
        default = settings.get("tray", {}).get("default")
        self.tray = trays.get(default) or next(iter(trays.values()))
        self.layout = TrayLayout(self.tray)
        self.identifier = TrayIdentifier(trays)
        self.mode = g.get("start_mode", "free") if g.get("start_mode", "free") in MODES else "free"
        self.covered_slots: set[str] = set()  # approved exceptions, set by the Copilot
        self.inspected_ok: set[int] = set()  # tool ids a person inspected and cleared
        self.auto_find = bool(settings.get("layout", {}).get("auto_find", False))
        self._layout_cfg = settings.get("layout", {})
        self.moving_camera = False
        self._tracks: dict[int, deque] = {}
        self.hand_lock = HandLock()  # which tool is in the hand (app/focus.py)
        self._last_slots = None
        self._notes: dict[int, deque] = {}  # recent size-check results per tool
        self.guide = Guide(self.engine.display_name)  # one tool at a time, until it is really placed
        self.codes = CodeReader()
        from app.identify.fine import load_groups
        self.family = load_groups()
        self.hinge = None
        hinge_w = settings.get("detector", {}).get("hinge_weights", "weights/hinge_cls.pt")
        from app.config import ROOT
        if not getattr(detector, "draws_silhouette", False) and hinge_w and (ROOT / hinge_w).exists():
            from app.identify.hinge import HingeChecker
            self.hinge = HingeChecker(str(ROOT / hinge_w), self.family)  # instrument codes (UDI / DataMatrix), checked in the background
        self.finder = self._new_finder()
        self.real = not getattr(detector, "draws_silhouette", False)
        self.layout.box_centre = self.real  # where a real tool's position is read (app/layout.py)
        self.smoother = TrackSmoother(settings.get("detector", {}).get("smoothing_frames", 8))
        dcfg = settings.get("detector", {})
        self.size_warnings = bool(dcfg.get("size_warnings", True))
        self.out_of_tray = dict(dcfg.get("out_of_tray_names") or {})
        self.hands = create_hand_tracker(settings) if self.real else None  # MediaPipe; None = skin colour
        from concurrent.futures import ThreadPoolExecutor
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hands")  # one thread: MediaPipe likes that
        if hasattr(detector, "layout"):
            detector.layout = self.layout

    def _new_finder(self) -> TrayFinder:
        from app.config import ROOT
        lay = self._layout_cfg
        return TrayFinder(self.tray.size_mm[0] / self.tray.size_mm[1], tray=self.tray,
                          outline_fallback=bool(lay.get("outline_fallback", True)),
                          remember=str(ROOT / lay["remember_tray"]) if lay.get("remember_tray") else None,
                          moving_camera=self.moving_camera)

    def set_moving_camera(self, moving: bool) -> None:
        """The glasses' own camera (head-mounted) instead of a fixed overhead one: the tray finder follows
        every frame and remembers nothing."""
        if moving != self.moving_camera:
            self.moving_camera = moving
            self.finder = self._new_finder()

    def search_tray_afresh(self) -> None:
        self.finder.search_afresh()

    def set_tray(self, tray_id: str) -> None:
        self.tray = self.trays[tray_id]
        self.finder = self._new_finder()
        self.covered_slots.clear()
        self.hand_lock.reset()
        self.guide.reset()
        self.layout.set_tray(self.tray)

    def set_mode(self, mode: str) -> None:
        assert mode in MODES
        if mode != self.mode:
            self.hand_lock.reset()
            self.guide.reset()
        self.mode = mode

    def process(self, frame: np.ndarray) -> TrayState:
        h, w = frame.shape[:2]
        self.layout.set_frame_size(w, h)
        if self.auto_find:  # markerless: follow the tray outline in the picture
            corners = self.finder.update_async(frame)  # search runs in the background
            if corners is not None:
                self.layout.set_corners(corners)
        # the hand tracker (CPU) runs alongside the detector (GPU)
        hands_job = self._pool.submit(self.hands.detect, frame) if self.hands is not None else None
        dets = self.detector.detect(frame)
        if self.real:
            dets = self.smoother.update(dets)
            if self.out_of_tray:  # known mix-ups with instruments that aren't on this bench
                sheet = self.tray.count_sheet
                dets = [replace(d, class_name=self.out_of_tray[d.class_name])
                        if d.class_name in self.out_of_tray and d.class_name not in sheet else d for d in dets]
        overlapping = _overlapping(dets) if self.real else set()
        located = []
        for d in dets:
            lt = LocatedTool(d, *self.layout.locate(d))
            if d.track_id in overlapping:  # touching a neighbour: its outline (so its angle) may be cut
                lt = LocatedTool(lt.det, lt.pos_mm, lt.zone, lt.angle_deg, TOUCHING_ANGLE_TOL)
            located.append(lt)
        now = time.monotonic()
        hands = hands_job.result() if hands_job is not None else []
        hands_mm = [np.asarray(self.layout.px_to_mm(pts), dtype=np.float32) for pts in hands]
        hand_on = {lt.det.track_id: self._hand_on(lt.det, hands, frame) for lt in located}
        moving = {lt.det.track_id: self._moving(lt.det.track_id, lt.pos_mm, now) for lt in located}
        self._prune_tracks(set(moving))

        # which tool is in the hand: followed by position, with the name it had before it was picked up
        held = self.hand_lock.pre(located, hand_on, hands_mm, now,
                                  lambda name, pos: self.guide.slot_for(self._slot_states(), name, pos), moving)
        prefer = {}
        if held is not None and held.det_id is not None:
            if held.rename:  # in the hand: the frozen name (lifted paper gets misread)
                located = [LocatedTool(replace(lt.det, class_name=held.name), lt.pos_mm, lt.zone, lt.angle_deg,
                                   lt.angle_tol) if lt.det.track_id == held.det_id else lt for lt in located]
            if held.slot:  # its target slot stays fixed (used only if the name matches the slot)
                prefer[held.det_id] = held.slot
        dets = [lt.det for lt in located]
        state = self.engine.evaluate(self.tray, located, self.mode, frozenset(self.covered_slots), prefer=prefer)
        state.hands_px = [pts.round(1).tolist() for pts in hands]
        state.tray_status = self.finder.status if self.auto_find and self.real else ""
        by_id = {d.track_id: d for d in dets}
        touch: dict[int, tuple[bool, bool]] = {}
        for t in state.tools:
            det = by_id[t.id]
            res = self.defects.check(det)
            t.defect_status, t.defect_reason = res.status, res.reason
            if res.status == "defect" and t.id in self.inspected_ok:
                t.defect_status = "inspected_ok"  # a person looked and cleared it
            if self.real and det.mask is not None:
                t.outline = _outline(det.mask, det.bbox)
                t.length_mm = length_mm(det.mask, det.bbox, self.layout)
                note = (size_note(t.name, t.length_mm, self.instruments, self.family)
                        if self.size_warnings and t.id not in overlapping else "")
                seen = self._notes.setdefault(t.id, deque(maxlen=10))
                seen.append(bool(note) and not hand_on.get(t.id))
                # single readings wobble (false on ~7 % of correctly named paper tools): only a steady warning
                t.size_note = note if note and len(seen) == 10 and sum(seen) >= 8 else ""
            touch[t.id] = (moving.get(t.id, False), hand_on.get(t.id, False))
            t.held = touch[t.id][1] and t.placement_status != CORRECT  # the held tool: set by the guide
            if not self.real:  # mock demo: the tool's own flag
                mt = self.detector.get(t.id)
                if mt is not None and self.family.get(t.name) in ("ringed_clamps", "scissors"):
                    t.hinge = "closed" if mt.closed else "open"
            elif self.hinge is not None:
                t.hinge = self.hinge.state(det, frame)
        if self.real and self.auto_find and self.finder.corners is None:  # no idea where the tray is: don't judge
            state.focus_kind, state.focus_text = "wait", "Looking for the tray mat - keep the whole mat in view and in focus"
            state.next_step = None
        else:
            self.guide.update(state, touch, now, lambda s, i, n: self.engine.slot_step(self.tray, state, s, i, n),
                              held=held, other=self.hand_lock.other, suggest=self.mode == "guided")
        if self.guide.placed:
            self.hand_lock.release()
        self._last_slots = state.slots
        if self.real or self.codes.codes:
            self.codes.submit(frame)
            self.codes.assign(state.tools, by_id)
        state.tray_guess = self.identifier.update(
            [t.name for t in state.tools if t.placement_status not in (OFF_TRAY, SPARE)])
        return state

    def _slot_states(self):
        """Slots with their status as of the last evaluation (for choosing a picked-up tool's target)."""
        from app.state import SLOT_EMPTY, SlotState
        last = {s.id: s for s in (self._last_slots or [])}
        return [last.get(s.id) or SlotState(s.id, s.instrument, self.engine.display_name(s.instrument), s.zone,
                                            s.center_mm, s.angle_deg, s.order, SLOT_EMPTY, None)
                for s in sorted(self.tray.slots, key=lambda s: s.order)]

    def _moving(self, tid: int, pos, now: float) -> bool:
        """Moved more than 8 mm in the last 0.7 s."""
        tr = self._tracks.setdefault(tid, deque(maxlen=30))
        tr.append((now, *pos))
        while tr and now - tr[0][0] > 0.7:
            tr.popleft()
        return len(tr) >= 2 and math.dist(tr[0][1:], tr[-1][1:]) > 8

    def _hand_on(self, det, hands: list[np.ndarray], frame: np.ndarray) -> bool:
        """A hand is on this tool: MediaPipe fingers on/next to its outline (else skin colour touching it).
        Dragging a mock tool counts as a hand on it."""
        if getattr(self.detector, "held_id", None) == det.track_id:
            return True
        if not self.real:
            return False
        h, w = frame.shape[:2]
        if self.hands is not None:
            return hand_on_mask(hands, det.mask, det.bbox, reach_px=30 * w / 1920)
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        pad = int(0.15 * max(x2 - x1, y2 - y1))
        ys, xs = slice(max(y1 - pad, 0), min(y2 + pad, h)), slice(max(x1 - pad, 0), min(x2 + pad, w))
        roi = frame[ys, xs]
        if roi.size == 0:
            return False
        skin = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (0, 48, 60), (25, 200, 255)) > 0
        if det.mask is None:
            return float(skin.mean()) > 0.06
        # skin must touch the tool itself (a band around its outline), not just be somewhere near it
        tool = det.mask[ys, xs].astype(np.uint8)
        band = (cv2.dilate(tool, np.ones((25, 25), np.uint8)) > 0) & (tool == 0)
        n = int(band.sum())
        return n > 0 and float(skin[band].sum()) / n > 0.12

    def _prune_tracks(self, seen: set[int]) -> None:
        now = time.monotonic()
        for k in [k for k, tr in self._tracks.items() if k not in seen and (not tr or now - tr[-1][0] > 2)]:
            self._tracks.pop(k)
            self._notes.pop(k, None)

    def focus_tool(self, state: TrayState, selected_id: int | None) -> int | None:
        """'This tool' = the selected tool, else the one closest to the frame centre."""
        if state.tool(selected_id):
            return selected_id
        if state.tool(state.focus_id):  # the tool being placed
            return state.focus_id
        fw, fh = self.layout.frame_size
        cx, cy = self.layout.px_to_mm([(fw / 2, fh / 2)])[0]
        tools = [t for t in state.tools if t.position_mm]
        if not tools:
            return None
        return min(tools, key=lambda t: math.dist(t.position_mm, (cx, cy))).id


TOUCHING_ANGLE_TOL = 35.0  # rotation tolerance for a tool touching a neighbour (20 otherwise)


def _overlapping(dets) -> set[int]:
    """Track ids of tools whose outline touches another tool's (within 3 px), e.g. the two towel clamps in the
    Draping section. Overlapping pixels go to one of them, so the other's outline is cut: its angle and length
    are less sure (rotation tolerance 35 instead of 20 deg, no size warning)."""
    out: set[int] = set()
    k = np.ones((7, 7), np.uint8)
    for i, a in enumerate(dets):
        for b in dets[i + 1:]:
            if a.mask is None or b.mask is None:
                continue
            x1, y1 = max(a.bbox[0], b.bbox[0]) - 3, max(a.bbox[1], b.bbox[1]) - 3
            x2, y2 = min(a.bbox[2], b.bbox[2]) + 4, min(a.bbox[3], b.bbox[3]) + 4
            if x2 <= x1 or y2 <= y1:
                continue
            x1, y1 = max(int(x1), 0), max(int(y1), 0)
            ma = a.mask[y1:int(y2), x1:int(x2)]
            mb = b.mask[y1:int(y2), x1:int(x2)]
            if ma.any() and mb.any() and (cv2.dilate(ma.view(np.uint8), k) & mb.view(np.uint8)).any():
                out.update((a.track_id, b.track_id))
    return out


def _outline(mask: np.ndarray, bbox=None) -> list[list[float]] | None:
    x0 = y0 = 0
    if bbox is not None:  # trace inside the tool's box only (same outline, much less work)
        h, w = mask.shape
        x0, y0 = max(int(bbox[0]) - 2, 0), max(int(bbox[1]) - 2, 0)
        mask = mask[y0:min(int(bbox[3]) + 3, h), x0:min(int(bbox[2]) + 3, w)]
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 2.0, True).reshape(-1, 2) + (x0, y0)
    return c.astype(float).tolist() if len(c) >= 3 else None
