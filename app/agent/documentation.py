"""Assembly record: what was built, when, by whom, every exception, with image evidence."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from app.state import TrayState


def write_record(directory: Path, *, case, tray_name: str, technician: str, started: datetime | None,
                 state: TrayState, exceptions: list[dict], alerts: list[dict], notifications: list[dict],
                 signoff: dict, frame: np.ndarray | None, metrics: dict | None = None) -> Path:
    now = datetime.now()
    case_id = case.id if case else "adhoc"
    out = directory / f"{case_id}_{now:%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    faces = 0
    if frame is not None:
        from app.privacy import blur_faces
        frame, faces = blur_faces(frame)  # no faces stored (privacy rule)
        cv2.imwrite(str(out / "evidence.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    instruments = [{"slot": s.id, "instrument": s.display_name, "status": s.status} for s in state.slots]
    rec = {
        "case": None if case is None else {"id": case.id, "procedure": case.procedure, "room": case.room,
                                           "start": case.start, "surgeon": case.surgeon},
        "tray": tray_name, "technician": technician,
        "started": started.isoformat(timespec="seconds") if started else None,
        "finished": now.isoformat(timespec="seconds"),
        "duration_s": round((now - started).total_seconds(), 1) if started else None,
        "instruments": instruments, "exceptions": exceptions, "alerts": alerts, "notifications": notifications,
        "signoff": signoff, "metrics": metrics or {},
        "evidence_image": "evidence.jpg" if frame is not None else None, "faces_blurred": faces,
        "disclaimer": "Research prototype, not a clinical device. Case, inventory and approvals are mocked.",
    }
    (out / "record.json").write_text(json.dumps(rec, indent=2, default=str))
    md = [f"# Assembly record: {tray_name}", "",
          f"- Case: {case.id} - {case.procedure}, {case.room} {case.start}" if case else "- Case: ad hoc",
          f"- Technician: {technician}", f"- Started: {rec['started']} · Finished: {rec['finished']}"
          f" · Duration: {rec['duration_s']} s", f"- Sign-off: {signoff.get('by')} at {signoff.get('t')} "
          f"({signoff.get('method')})" + (f' - said: "{signoff["said"]}"' if signoff.get("said") else ""),
          "", "| Slot | Instrument | Status |", "|---|---|---|"]
    md += [f"| {i['slot']} | {i['instrument']} | {i['status']} |" for i in instruments]
    if metrics:
        md += ["", "## Metrics", ""] + [f"- {k.replace('_', ' ')}: {v}" for k, v in metrics.items()]
    md += ["", "## Exceptions", ""] + ([f"- {e['kind']}: {e['detail']} ({e.get('approved_by', '')})"
                                       for e in exceptions] or ["- none"])
    md += ["", "## Notifications (mock)", ""] + ([f"- {n['t']} to {n['to']}: {n['message']}" for n in notifications]
                                                 or ["- none"])
    if frame is not None:
        md += ["", "![evidence](evidence.jpg)"]
    md += ["", f"_{rec['disclaimer']}_"]
    (out / "record.md").write_text("\n".join(md))
    return out
