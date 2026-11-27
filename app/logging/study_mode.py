"""Study mode: participant + condition, start/stop timing, CSV export for the paper."""
from __future__ import annotations

import csv
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.logging.session_log import SessionLogger
from app.state import MISALIGNED, WRONG_ZONE, TrayState

CONDITIONS = {
    "A": "A - Manual baseline (paper count sheet)",
    "B": "B - Fixed-station verification (check only)",
    "C": "C - AR guidance (XREAL glasses)",
}
# During A and B trials the participant gets no guidance: no outlines, steps, alerts or speech.
# The camera still tracks the tray so the outcome is measured the same way in every condition.
BLIND_CONDITIONS = ("A", "B")

SUMMARY_FIELDS = [
    "session_id", "trial", "participant", "condition", "tray", "start", "duration_s", "completed",
    "time_to_complete_s", "placements_correct", "placements_wrong_zone", "misaligned_events",
    "corrections", "extras_flagged", "guidance_steps_shown", "questions_asked",
    "final_correct", "final_missing", "final_extra", "final_misplaced", "final_misaligned", "station_checks",
]


def station_report(state: TrayState, display=lambda n: n.replace("_", " ")) -> list[str]:
    """Condition B, a fixed verification station: says what is wrong, never where things go or how to fix it."""
    s = state.summary
    lines = [f"Station check: {s['correct']} of {s['expected']} in place"]
    if state.missing_tools:
        lines.append("Missing: " + ", ".join(display(n) + (f" x{k}" if k > 1 else "")
                                             for n, k in Counter(state.missing_tools).items()))
    wrong = [t.display_name for t in state.tools if t.placement_status == WRONG_ZONE]
    if wrong:
        lines.append("In the wrong section: " + ", ".join(wrong))
    loose = [t.display_name for t in state.tools if t.placement_status == MISALIGNED]
    if loose:
        lines.append("Not seated in its slot: " + ", ".join(loose))
    if state.extra_tools:
        lines.append("Not on this tray's count sheet: " + ", ".join(display(n) for n in state.extra_tools))
    if len(lines) == 1:
        lines.append("All instruments present and in place" if state.complete else "No problems found")
    return lines


@dataclass
class Trial:
    participant: str
    condition: str
    tray: str
    start_index: int
    t_start: float = field(default_factory=time.monotonic)
    number: int = 1


class StudyMode:
    def __init__(self, logger: SessionLogger, directory: Path):
        self.logger = logger
        self.directory = directory
        self.trial: Trial | None = None
        self.last_trial_events: list[dict[str, Any]] = []
        self._count = 0

    @property
    def running(self) -> bool:
        return self.trial is not None

    def elapsed(self) -> float:
        return time.monotonic() - self.trial.t_start if self.trial else 0.0

    def start(self, participant: str, condition: str, tray: str) -> None:
        self._count += 1
        self.trial = Trial(participant, condition, tray, len(self.logger.events), number=self._count)
        self.logger.log("study_start", participant=participant, condition=condition, tray=tray,
                        trial=self._count)

    def stop(self, final_state: TrayState) -> dict[str, Any]:
        assert self.trial is not None
        tr = self.trial
        s = final_state.summary
        self.logger.log("study_stop", participant=tr.participant, condition=tr.condition,
                        duration_s=round(self.elapsed(), 2), complete=final_state.complete,
                        final_summary=s)
        events = self.logger.events[tr.start_index:]
        count = lambda name: sum(e["event"] == name for e in events)  # noqa: E731
        done = next((e for e in events if e["event"] == "tray_complete"), None)
        row = {
            "session_id": self.logger.session_id, "trial": tr.number, "participant": tr.participant,
            "condition": tr.condition, "tray": tr.tray, "start": events[0]["t"],
            "duration_s": round(self.elapsed(), 2), "completed": final_state.complete,
            "time_to_complete_s": round(done["t_rel_s"] - events[0]["t_rel_s"], 2) if done else "",
            "placements_correct": count("instrument_placed_correct"),
            "placements_wrong_zone": count("instrument_placed_wrong_zone"),
            "misaligned_events": count("instrument_misaligned"), "corrections": count("correction"),
            "extras_flagged": count("extra_instrument_on_tray"),
            # A/B trials compute steps but never show them
            "guidance_steps_shown": 0 if tr.condition in BLIND_CONDITIONS else count("guidance_step_shown"),
            "questions_asked": count("question"),
            "final_correct": s["correct"], "final_missing": s["missing"], "final_extra": s["extra"],
            "final_misplaced": s["misplaced"], "final_misaligned": s["misaligned"],
            "station_checks": count("station_check"),
        }
        path = self.directory / "study_summary.csv"
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        self.last_trial_events = events
        self.trial = None
        return row

    def export_events_csv(self) -> Path | None:
        """Events of the last finished trial (or the whole session) as CSV."""
        events = self.last_trial_events or self.logger.events
        if not events:
            return None
        path = self.directory / f"events_{self.logger.session_id}_trial{self._count}.csv"
        keys = ["t", "t_rel_s", "event"] + sorted({k for e in events for k in e} - {"t", "t_rel_s", "event"})
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(events)
        return path
