"""Expert knowledge capture (research doc §7.1): turn what an expert did in a session into a draft
work instruction. Uses ONLY the session's recorded events (order of placements or steps, spoken narration,
alerts, exceptions), so every line traces back to something that happened. Draft for review, not final.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

KEEP = {"case_started", "work_order_started", "instrument_placed_correct", "instrument_placed_wrong_zone",
        "correction", "agent_alert", "agent_command", "voice_heard", "procedure_step_done", "defect_cleared",
        "instrument_removed_for_repair", "inventory_lookup", "tray_released", "permit_closed", "question"}

SYSTEM = (
    "You write work instructions for sterile processing / maintenance technicians. Use ONLY the session log "
    "you are given: what the expert did, in order, what they said, and what went wrong. Do not add steps, "
    "tools or rules that are not in the log; if something is unclear write 'confirm with the expert'. "
    "Format in Markdown: a title, Purpose (1 line), Tools/instruments, numbered Steps (short imperative "
    "sentences, with the check that proves each step), Warnings (from alerts, corrections and exceptions), "
    "and a final line 'Draft generated from session <id> - review before use.'"
)


def session_digest(events: list[dict], since: str = "") -> list[dict]:
    out = []
    for e in events:
        if e.get("t", "") < since or e.get("event") not in KEEP:
            continue
        d = {k: v for k, v in e.items() if k in ("t", "event", "instrument", "slot", "zone", "text", "question",
                                                   "reply", "step", "expected_zone", "tray", "case", "work_order")}
        out.append(d)
    return out[-400:]


def draft_instruction(llm, events: list[dict], since: str, session_id: str, out_dir: Path) -> tuple[Path, str]:
    digest = session_digest(events, since)
    try:
        text = llm.complete(SYSTEM, f"Session {session_id} log (JSON lines):\n" +
                            "\n".join(json.dumps(e, default=str) for e in digest))
        source = llm.name
    except Exception:  # noqa: BLE001 - offline: a plain ordered list straight from the log
        steps = [e for e in digest if e["event"] in ("instrument_placed_correct", "procedure_step_done")]
        lines = [f"{i}. {e.get('instrument') or e.get('step')}" + (f" -> slot {e['slot']}" if e.get("slot") else "")
                 for i, e in enumerate(steps, 1)]
        warns = [f"- {e.get('text')}" for e in digest if e["event"] == "agent_alert"]
        text = "\n".join([f"# Work instruction (offline draft) - session {session_id}", "", "## Steps", *lines,
                          "", "## Warnings", *(warns or ["- none recorded"]), "",
                          f"Draft generated from session {session_id} - review before use."])
        source = "offline template"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"work_instruction_{datetime.now():%Y%m%d_%H%M%S}.md"
    path.write_text(text + f"\n\n<!-- drafted by {source} from {len(digest)} logged events -->\n")
    return path, source
