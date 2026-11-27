"""Release checks. The agent never releases a tray on its own: every consequential action needs a
human confirmation, and release is blocked while anything below is unresolved."""
from __future__ import annotations

from app.state import CORRECT, EXTRA, OFF_TRAY, SPARE, TrayState

MIN_CONFIDENCE = 0.6  # every instrument on the tray must be recognised at least this surely
MIN_TRAY_ID = 0.6


def release_blockers(state: TrayState, expected_tray: str, covered_slots: set[str]) -> list[str]:
    """Reasons the tray may not be released yet (empty list = OK to ask for sign-off)."""
    reasons = []
    if state.tray_id != expected_tray:
        reasons.append(f"The selected tray ({state.tray_name}) is not the case's tray.")
    g = state.tray_guess
    if g and g.get("enough_evidence") and g["tray_id"] != expected_tray and g["confidence"] >= MIN_TRAY_ID:
        reasons.append(f"The contents look like {g['tray_name']}, not the case's tray.")
    open_slots = [s for s in state.slots if s.status not in ("filled", "covered") and s.id not in covered_slots]
    if open_slots:
        reasons.append(f"{len(open_slots)} slot(s) not filled: " + ", ".join(f"{s.id} {s.display_name}" for s in open_slots))
    extras = [t for t in state.tools if t.placement_status == EXTRA]
    if extras:
        reasons.append("Extra instrument(s) on the tray: " + ", ".join(t.display_name for t in extras))
    unsure = [t for t in state.tools if t.placement_status not in (OFF_TRAY, SPARE) and t.confidence < MIN_CONFIDENCE]
    if unsure:
        reasons.append("Low recognition confidence, check by eye: " +
                       ", ".join(f"{t.display_name} ({t.confidence:.0%})" for t in unsure))
    closed = [t for t in state.tools if t.hinge == "closed" and t.placement_status not in (OFF_TRAY, SPARE)]
    if closed:
        reasons.append("Closed (sterilize in the open position, ratchets unlocked): " +
                       ", ".join(t.display_name for t in closed) + " [IFU-MILTEX-EXAMPLE p.2]")
    damaged = [t for t in state.tools if t.defect_status == "defect"]
    if damaged:
        reasons.append("Flagged for inspection (possible damage): " + ", ".join(
            f"{t.display_name}{' - ' + t.defect_reason if t.defect_reason else ''}" for t in damaged))
    wrong = [t for t in state.tools if t.target_slot and t.placement_status not in (CORRECT, OFF_TRAY, SPARE, EXTRA)]
    if wrong:
        reasons.append("Not in place yet: " + ", ".join(t.display_name for t in wrong))
    return reasons
