"""Session logger: one JSONL file per app session, one line per event.

EventTracker turns the per-frame TrayState stream into discrete, debounced
events (a status must hold for `stable_frames` frames before it is logged).
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from app.state import CORRECT, EXTRA, MISALIGNED, WRONG_ZONE, TrayState


class SessionLogger:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = directory / f"session_{self.session_id}.jsonl"
        self.t0 = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self._f = open(self.path, "a", encoding="utf-8")

    def log(self, event: str, **data: Any) -> dict[str, Any]:
        rec = {"t": datetime.now().isoformat(timespec="milliseconds"),
               "t_rel_s": round(time.monotonic() - self.t0, 3), "event": event, **data}
        self.events.append(rec)
        self._f.write(json.dumps(rec, default=str) + "\n")
        self._f.flush()
        return rec

    def close(self) -> None:
        self._f.close()


class EventTracker:
    def __init__(self, logger: SessionLogger, stable_frames: int = 8):
        self.logger = logger
        self.stable_frames = stable_frames
        self._pending: dict[int, tuple[str, int]] = {}  # tool id -> (status, frames seen)
        self._logged: dict[int, str] = {}
        self._was_wrong: set[int] = set()
        self._last_step: str | None = None
        self._complete = False
        self._tray_guess: str | None = None

    def reset(self) -> None:
        self._pending.clear()
        self._logged.clear()
        self._was_wrong.clear()
        self._last_step = None
        self._complete = False

    def update(self, state: TrayState) -> None:
        seen = set()
        for t in state.tools:
            seen.add(t.id)
            if t.held:  # still in the hand (e.g. passing over its slot): not a placement yet
                self._pending.pop(t.id, None)
                continue
            status, n = self._pending.get(t.id, (t.placement_status, 0))
            n = n + 1 if status == t.placement_status else 1
            self._pending[t.id] = (t.placement_status, n)
            if n == self.stable_frames and self._logged.get(t.id) != t.placement_status:
                self._on_status(t, self._logged.get(t.id))
                self._logged[t.id] = t.placement_status
        for gone in set(self._pending) - seen:
            self._pending.pop(gone)
            if self._logged.pop(gone, None) is not None:
                self.logger.log("tool_left_view", tool_id=gone)

        step = state.next_step
        key = None if step is None else f"{step.slot_id}:{step.kind}:{step.tool_id}"
        if key != self._last_step and step is not None:
            self.logger.log("guidance_step_shown", step=step.index, total=step.total, slot=step.slot_id,
                            instrument=step.instrument, kind=step.kind, text=step.text)
        self._last_step = key

        if state.complete and not self._complete:
            self.logger.log("tray_complete", tray=state.tray_id, progress=list(state.progress))
        elif not state.complete and self._complete:
            self.logger.log("tray_incomplete_again", tray=state.tray_id, progress=list(state.progress))
        self._complete = state.complete

        g = state.tray_guess
        if g and g["enough_evidence"] and g["confidence"] >= 0.6 and g["tray_id"] != self._tray_guess:
            self._tray_guess = g["tray_id"]
            self.logger.log("tray_identified", tray=g["tray_id"], confidence=g["confidence"])

    def _on_status(self, t, previous: str | None) -> None:
        data = {"tool_id": t.id, "instrument": t.name, "slot": t.target_slot, "zone": t.current_zone,
                "from": previous, "to": t.placement_status}
        if t.placement_status == CORRECT:
            self.logger.log("instrument_placed_correct", **data)
            if t.id in self._was_wrong:
                self.logger.log("correction", **data)
                self._was_wrong.discard(t.id)
        elif t.placement_status == WRONG_ZONE:
            self._was_wrong.add(t.id)
            self.logger.log("instrument_placed_wrong_zone", expected_zone=t.expected_zone, **data)
        elif t.placement_status == MISALIGNED:
            self._was_wrong.add(t.id)
            self.logger.log("instrument_misaligned", position_error_mm=t.position_error_mm,
                            angle_error_deg=t.angle_error_deg, **data)
        elif t.placement_status == EXTRA:
            self.logger.log("extra_instrument_on_tray", **data)
        else:
            self.logger.log("tool_status", **data)
