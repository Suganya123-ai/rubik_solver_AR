"""SPD Copilot: deterministic tray-build procedure + LLM for understanding and explaining.

Stages: idle -> assembling -> awaiting_signoff -> released. The procedure can't be skipped: the LLM
only maps what the technician says to one of the ALLOWED tools below, and every consequential
action (substitution, notification, release) waits for the technician to say "confirm".
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from app.agent.audit_log import AuditLog
from app.agent.documentation import write_record
from app.agent.planner import Case, Planner
from app.agent.procedure import StepRunner, VisualCheck, load_procedures, load_work_orders
from app.agent.rag import PolicyIndex
from app.agent.safety_gate import release_blockers
from app.agent.tools.inventory import Inventory
from app.agent.tools.notify import Notifier
from app.config import InstrumentDef, TrayDef
from app.llm.base import LLMClient
from app.state import EXTRA, SLOT_FILLED, WRONG_ZONE, TrayState

TOOLS = {
    "start_case": "Load a case from the schedule and start building its tray. args: {case_id}",
    "start_work_order": "Start the step procedure of a work order (e.g. lockout/tagout). args: {wo_id}",
    "step_done": "The technician says the current procedure step is done.",
    "skip_step": "The technician wants to skip a procedure step.",
    "next_step": "Say what to do next.",
    "status": "Summarise progress: placed, missing, extra, exceptions.",
    "lookup_inventory": "An instrument is missing or needed: look up spares/substitutes. args: {instrument}",
    "search_policy": "Answer a question about rules/policy/IFU (substitution, release, handling). args: {query}",
    "sign_off": "The technician says the tray is done / wants to release or sign it.",
    "inspected_ok": "The technician inspected a flagged instrument and says it is fine.",
    "damaged": "The technician confirms an instrument is damaged and must be replaced.",
    "confirm": "The technician confirms the pending action (yes / confirm / approve).",
    "cancel": "The technician cancels the pending action (no / cancel).",
    "draft_instruction": "Write / draft a work instruction or SOP from what was just done.",
    "answer": "Any other question about the instruments or the tray (uses, where something goes, ...).",
}
ALERT_GAP_S = 5.0  # min seconds between spoken alerts
SAME_TEXT_S = 180.0  # an identical alert line is shown at most once in this time
HELD_REPEAT_S = 20.0  # same pickup message at most this often
ALERT_REPEAT_S = 25.0  # the same alert is not repeated within this time
WRONG_ZONE_HOLD_S = 1.5  # a tool must sit in the wrong zone this long before an alert


@dataclass
class Pending:
    action: str
    args: dict
    prompt: str


@dataclass
class AgentReply:
    text: str
    kind: str = "command"  # command | qa (stream a grounded answer instead)
    citations: list[str] = field(default_factory=list)
    tool: str = ""


class Orchestrator:
    def __init__(self, *, trays: dict[str, TrayDef], instruments: dict[str, InstrumentDef], llm: LLMClient,
                 log: Callable[..., dict], audit: AuditLog, records_dir: Path,
                 set_tray: Callable[[str], None], set_mode: Callable[[str], None],
                 get_frame: Callable[[], object], covered_slots: set[str] | None = None,
                 inspected_ok: set[int] | None = None, get_events: Callable[[], list] | None = None):
        self.trays, self.instruments, self.llm = trays, instruments, llm
        self.log, self.audit, self.records_dir = log, audit, records_dir
        self.set_tray, self.set_mode, self.get_frame = set_tray, set_mode, get_frame
        self.planner, self.inventory, self.notifier = Planner(), Inventory(), Notifier()
        self.procedures, self.work_orders = load_procedures(), load_work_orders()
        self.visual = VisualCheck()
        self._shared_covered = covered_slots  # the pipeline's set: exceptions count as done in guidance
        self._inspected_ok = inspected_ok if inspected_ok is not None else set()  # pipeline's set
        self.get_events = get_events or (lambda: [])
        self._source, self._said = "typed", ""
        self.policy = PolicyIndex()
        self.lock = threading.RLock()
        self.technician = "technician"
        self.last_record: Path | None = None
        self.last_instruction: Path | None = None
        self._job_started: datetime | None = None
        self._reset()

    def _reset(self) -> None:
        self.stage = "idle"
        self.runner: StepRunner | None = None  # active step procedure (work order), else tray build
        self.case: Case | None = None
        self.tray_queue: list[str] = []
        self.exceptions: list[dict] = []
        self.covered_slots: set[str] = set()
        if getattr(self, "_shared_covered", None) is not None:
            self._shared_covered.clear()
        self.pending: Pending | None = None
        self.started: datetime | None = None
        self.alerts: list[dict] = []
        self._alert_t: dict[str, float] = {}
        self._last_alert = 0.0
        self._wrong_since: dict[int, float] = {}
        self._was_held: dict[int, bool] = {}

    # ---- understanding ------------------------------------------------------------------
    def interpret(self, text: str) -> tuple[str, dict]:
        t = text.lower().strip()
        if re.search(r"\b(write|draft|create|make|generate)\b.*\b(instruction|sop|procedure|guide|how-?to)\b", t):
            return "draft_instruction", {}
        if m := re.search(r"\b(start|begin|load|open)\b.*?\b(work ?order|wo|lockout|loto|permit|job)\b\D*(\d+)", t):
            return "start_work_order", {"wo_id": m.group(3)}
        if self.runner is not None and not self.pending:
            if re.search(r"\bskip\b", t):
                return "skip_step", {}
            if re.search(r"\b(close|sign)\b.*\b(permit|off|it)\b|\brelease\b", t):
                return "sign_off", {}
            if re.search(r"^(done|finished|complete|completed|ok,? done|step done)\b|\b(is|it'?s|step) "
                         r"(done|complete)\b|\bzero energy\b|\bdone anyway\b", t):
                return "step_done", {}
        if m := re.search(r"\b(start|begin|load|open|set ?up|build)\b.*?\bcase\s*#?\s*(\d+)", t):
            return "start_case", {"case_id": m.group(2)}
        if self.pending and re.match(r"(yes|yeah|confirm|confirmed|approve|go ahead|do it|ok|okay|sure)\b", t):
            return "confirm", {}
        if self.pending and re.match(r"(no|nope|cancel|stop|never ?mind|don'?t)\b", t):
            return "cancel", {}
        if re.search(r"\b(it'?s|looks|is) (fine|ok|okay|good)\b|\bfalse alarm\b|\bno damage\b|\binspected\b", t):
            return "inspected_ok", {}
        if re.search(r"\b(damaged|broken|bent|defective|replace it|remove it|take it out)\b", t):
            return "damaged", {"instrument": self.find_instrument(t)}
        if re.search(r"\b(substitut|swap|instead|can i use|allowed|permitted|policy|rule|ifu)\w*", t):
            return "search_policy", {"query": text}
        if re.search(r"\b(sign[ -]?off|release|tray (is )?(done|complete|ready|finished)|i'?m (done|finished))\b", t):
            return "sign_off", {}
        if re.search(r"\b(missing|can'?t find|cannot find|don'?t have|do not have|lost|out of|no more|spare|"
                     r"in stock|available|inventory|replacement)\b", t):
            return "lookup_inventory", {"instrument": self.find_instrument(t)}
        if re.search(r"\b(status|progress|how many|what'?s left|summary)\b", t):
            return "status", {}
        if re.search(r"\b(next|what now|what do i do)\b", t):
            return "next_step", {}
        planned = self._llm_plan(text)
        return planned or ("answer", {"question": text})

    def _llm_plan(self, text: str) -> tuple[str, dict] | None:
        """Let the LLM choose among the allowed tools (JSON only). None if no real LLM."""
        system = ("You route a sterile-processing technician's request to exactly one tool. Reply with JSON only: "
                  '{"tool": "<name>", "args": {...}}. Tools:\n' + "\n".join(f"- {k}: {v}" for k, v in TOOLS.items())
                  + f"\nInstrument ids: {', '.join(sorted(self.instruments))}. Pending action: "
                  f"{self.pending.action if self.pending else 'none'}.")
        try:
            raw = self.llm.complete(system, text)
        except (NotImplementedError, Exception):  # noqa: BLE001 - mock or network trouble: fall back
            return None
        m = re.search(r"\{.*\}", raw or "", re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
        except ValueError:
            return None
        tool = d.get("tool")
        if tool not in TOOLS:
            return None
        args = d.get("args") or {}
        if tool == "lookup_inventory" and args.get("instrument") not in self.instruments:
            args["instrument"] = self.find_instrument(text.lower())
        self.audit.add("llm", "routed", text=text, tool=tool, args=args)
        return tool, args

    def find_instrument(self, t: str, state: TrayState | None = None) -> str | None:
        best, best_len = None, 0
        for iid, inst in self.instruments.items():
            for name in [iid.replace("_", " "), inst.name.lower(), *[a.lower() for a in inst.aliases]]:
                if name and name in t and len(name) > best_len:
                    best, best_len = iid, len(name)
        return best

    # ---- acting ---------------------------------------------------------------------------
    def handle(self, text: str, state: TrayState | None, focus: str | None = None,
               source: str = "typed") -> AgentReply:
        with self.lock:
            self._source, self._said = source, text
            tool, args = self.interpret(text)
            if tool == "answer":
                args = {"question": text}
            self.audit.add("technician", "said", text=text, tool=tool, args=args)
            reply = getattr(self, f"_t_{tool}")(state, focus=focus, **args)
            reply.tool = tool
            self.audit.add("agent", "replied", tool=tool, text=reply.text, citations=reply.citations,
                           pending=self.pending.action if self.pending else None)
            return reply

    def _cover(self, slot: str) -> None:
        self.covered_slots.add(slot)
        if self._shared_covered is not None:
            self._shared_covered.add(slot)

    def _t_start_case(self, state, case_id=None, **_) -> AgentReply:
        case = self.planner.case(case_id or "")
        if case is None:
            return AgentReply(f"There is no case {case_id} in today's schedule. Known: "
                              + ", ".join(self.planner.cases) + ".")
        self._reset()
        self.case, self.tray_queue = case, list(case.trays)
        self.started = self._job_started = datetime.now()
        tray = self.trays[self.tray_queue[0]]
        self.set_tray(tray.id)
        self.set_mode("guided")
        self.stage = "assembling"
        self.log("case_started", case=case.id, tray=tray.id)
        first = min(tray.slots, key=lambda s: s.order)
        more = f" Then: {', '.join(self.trays[t].name for t in self.tray_queue[1:])}." if len(self.tray_queue) > 1 else ""
        note = f" Note: {case.notes}" if case.notes else ""
        return AgentReply(f"Case {case.id}: {case.procedure}, {case.room} at {case.start}. Building the {tray.name} "
                          f"({len(tray.slots)} instruments).{more}{note} First: the "
                          f"{self.instruments[first.instrument].name} in slot {first.id}.")

    def _t_start_work_order(self, state, wo_id=None, **_) -> AgentReply:
        wo = self.work_orders.get(str(wo_id or "").strip())
        if wo is None:
            return AgentReply(f"There is no work order {wo_id}. Known: " + ", ".join(self.work_orders) + ".")
        proc = self.procedures[wo.procedure]
        self._reset()
        self.runner = StepRunner(proc, wo, self.records_dir)
        self._job_started = self.runner.started
        self.stage = "assembling"
        self.log("work_order_started", work_order=wo.id, procedure=proc.id)
        return AgentReply(f"Work order {wo.id}: {wo.title}, {wo.location}. Procedure: {proc.name}, "
                          f"{len(proc.steps)} steps, in order. {self.runner.step_text()}",
                          citations=[f"{proc.doc} §3"])

    def _t_step_done(self, state, **_) -> AgentReply:
        r = self.runner
        if r is None or r.finished:
            return AgentReply("No procedure step is open.")
        s = r.current
        cite = [f"{r.proc.doc} {s.cite}"] if s.cite else []
        said = self._said.lower()
        if s.verify_phrase and s.verify_phrase not in said:
            return AgentReply(f"This step needs an explicit verification. Say: '{s.verify_phrase} verified'.",
                              citations=cite)
        seen = self.visual(self.get_frame(), s.expect) if s.expect else None
        missing = [o for o, ok in (seen or {}).items() if not ok]
        if missing and "anyway" not in said:
            return AgentReply(f"I can't see the {' and the '.join(missing)} in the picture. Show it to the camera "
                              f"and say 'done' again, or say 'done anyway' if it is there.", citations=cite)
        rec = r.complete(self._said, self.get_frame(), seen)
        self.log("procedure_step_done", step=rec.step, seen=seen, evidence=rec.evidence)
        check = ""
        if seen:
            check = " Camera check: " + ", ".join(f"{o} {'seen' if ok else 'not seen'}" for o, ok in seen.items()) + "."
        return AgentReply(f"Recorded.{check} {r.step_text()}", citations=cite)

    def _t_draft_instruction(self, state, **_) -> AgentReply:
        from app.agent.knowledge import draft_instruction
        since = self._job_started.isoformat(timespec="milliseconds") if self._job_started else ""
        out = self.last_record or (self.records_dir / "instructions")
        path, source = draft_instruction(self.llm, self.get_events(), since, self.audit.path.stem, out)
        self.last_instruction = path
        self.log("instruction_drafted", path=str(path), source=source)
        return AgentReply(f"Draft work instruction written from this session's log ({source}): {path.name}. "
                          f"It's a draft: an expert must review it before use.")

    def _t_skip_step(self, state, **_) -> AgentReply:
        r = self.runner
        if r is None or r.finished:
            return AgentReply("There is no step to skip.")
        self.audit.add("safety_gate", "refused_skip", step=r.current.id)
        return AgentReply(f"Steps can't be skipped or done out of order. {r.step_text()}",
                          citations=[f"{r.proc.doc} §3"])

    def _t_next_step(self, state, **_) -> AgentReply:
        if self.runner is not None:
            return AgentReply(self.runner.step_text())
        if state is None:
            return AgentReply("No camera picture yet.")
        if self.stage == "idle":
            return AgentReply("No case loaded. Say for example: start tray for case 4471.")
        for s in state.slots:
            if s.status not in (SLOT_FILLED, "covered"):
                return AgentReply(f"Place the {s.display_name} in slot {s.id} "
                                  f"({self.trays[state.tray_id].zones[s.zone].name} zone).")
        extra = next((t for t in state.tools if t.placement_status == EXTRA), None)
        if extra:
            return AgentReply(f"Remove the extra {extra.display_name} from the tray.")
        return AgentReply("Every slot is done. Say 'sign off' to verify and release the tray.")

    def _t_status(self, state, **_) -> AgentReply:
        if self.runner is not None:
            r = self.runner
            return AgentReply(f"{len(r.records)} of {len(r.proc.steps)} steps done. {r.step_text()}")
        if state is None:
            return AgentReply("No camera picture yet.")
        s = state.summary
        exc = f" Exceptions: {len(self.exceptions)}." if self.exceptions else ""
        return AgentReply(f"{state.progress[0]} of {state.progress[1]} slots correct, {s['missing']} missing, "
                          f"{s['misplaced']} in the wrong zone, {s['extra']} extra.{exc}")

    def _open_slot(self, state, instrument) -> str | None:
        if state is None:
            return None
        return next((s.id for s in state.slots if s.instrument == instrument and s.status != SLOT_FILLED
                     and s.id not in self.covered_slots), None)

    def _t_lookup_inventory(self, state, instrument=None, focus=None, **_) -> AgentReply:
        if instrument is None and state is not None:  # "it's missing" -> the first missing instrument
            instrument = state.missing_tools[0] if state.missing_tools else focus
        if instrument not in self.instruments:
            return AgentReply("Which instrument? For example: I can't find the Kelly hemostat.")
        name = self.instruments[instrument].name
        info = self.inventory.lookup(instrument)
        slot = self._open_slot(state, instrument)
        self.log("inventory_lookup", instrument=instrument, result=info)
        if info["on_shelf"] > 0:
            self.exceptions.append({"kind": "replacement", "slot": slot, "instrument": instrument,
                                    "detail": f"Same-type spare {name} from {info['location']}",
                                    "approved_by": "not required (POL-SPD-014 §2)"})
            self.inventory.take(instrument)
            return AgentReply(f"{info['on_shelf']} spare {name} on the shelf at {info['location']}. A same-type "
                              f"replacement needs no approval; take one and place it in slot {slot or 'its slot'}.",
                              citations=["POL-SPD-014 §2"])
        if info["substitutes"]:
            sub = info["substitutes"][0]
            self.pending = Pending("approve_substitution", {"instrument": instrument, "slot": slot, "substitute": sub},
                                   f"Request supervisor approval to use the {sub['name']} for slot {slot}?")
            return AgentReply(f"No spare {name} on the shelf. Allowed substitute: {sub['name']} ({sub['location']}, "
                              f"{sub['on_shelf']} available). A substitution needs supervisor approval. "
                              f"Say 'confirm' to request it.", citations=["POL-SPD-014 §3"])
        loaner = f" {info['loaner']}." if info["loaner"] else ""
        self.pending = Pending("notify_hold", {"instrument": instrument, "slot": slot},
                               f"Notify the supervisor that the tray is held for a missing {name}?")
        return AgentReply(f"No spare {name} and no allowed substitute.{loaner} The tray is held until the "
                          f"supervisor decides. Say 'confirm' to notify the supervisor.",
                          citations=["POL-SPD-014 §4", "POL-SPD-014 §5"])

    def _t_search_policy(self, state, query="", **_) -> AgentReply:
        if self.pending and self.pending.action == "approve_substitution":
            query += " substitution with a different instrument approval"
        hits = self.policy.search(query, k=4)
        if not hits:
            return AgentReply("I found nothing about that in the policy and IFU documents.")
        cites = [p.citation for p, _ in hits]
        passages = "\n\n".join(f"[{p.citation}] {p.title}: {p.text}" for p, _ in hits)
        situation = ""
        if self.pending and self.pending.action == "approve_substitution":
            p = self.pending.args
            situation = (f"\nSituation: no spare {self.instruments[p['instrument']].name}; the proposed substitute is "
                         f"the {p['substitute']['name']}.")
        system = ("Answer the sterile-processing technician's question using ONLY these passages. Apply each rule "
                  "exactly as written: do not generalise a rule beyond the instruments it names. Cite the passage "
                  "ids in square brackets, e.g. [POL-SPD-014 §3]. If the passages don't answer it, say so. "
                  "1-3 short sentences, plain text." + situation + "\n\n" + passages)
        try:
            text = self.llm.complete(system, query).strip()
        except (NotImplementedError, Exception):  # noqa: BLE001 - offline: quote the two best passages
            text = " ".join(f"{p.text.split(chr(10))[0].lstrip('- ')} [{p.citation}]" for p, _ in hits[:2])
        self.log("policy_answer", query=query, citations=cites)
        return AgentReply(text, citations=cites)

    def _flagged(self, state, instrument: str | None = None, focus: str | None = None):
        tools = [t for t in (state.tools if state else []) if t.defect_status == "defect"]
        for want in (instrument, focus):
            match = [t for t in tools if t.name == want]
            if match:
                return match[0]
        return tools[0] if tools else None

    def _t_inspected_ok(self, state, focus=None, **_) -> AgentReply:
        t = self._flagged(state, focus=focus)
        if t is None:
            return AgentReply("No instrument is flagged for inspection right now.")
        self._inspected_ok.add(t.id)
        self.exceptions.append({"kind": "inspected", "slot": t.target_slot, "instrument": t.name,
                                "detail": f"{t.display_name} flagged ({t.defect_reason or 'possible damage'}); "
                                          f"inspected by {self.technician}: OK",
                                "approved_by": f"{self.technician} (visual inspection)"})
        self.log("defect_cleared", tool_id=t.id, instrument=t.name, reason=t.defect_reason)
        return AgentReply(f"Noted: the {t.display_name} was inspected and is fine. Recorded on the assembly record.",
                          citations=["POL-SPD-007 §2"])

    def _t_damaged(self, state, instrument=None, focus=None, **_) -> AgentReply:
        t = self._flagged(state, instrument, focus)
        name = t.name if t else (instrument or focus)
        if name not in self.instruments:
            return AgentReply("Which instrument is damaged?")
        disp = self.instruments[name].name
        self.notifier.send("Instrument repair", f"Work order: {disp} removed from service "
                           f"({t.defect_reason if t and t.defect_reason else 'damage reported'}), case "
                           f"{self.case.id if self.case else '-'}")
        self.exceptions.append({"kind": "removed_for_repair", "slot": t.target_slot if t else None,
                                "instrument": name, "detail": f"{disp} removed for repair",
                                "approved_by": f"{self.technician}"})
        self.log("instrument_removed_for_repair", instrument=name)
        nxt = self._t_lookup_inventory(state, instrument=name)
        return AgentReply(f"Take the {disp} out of the tray; a repair work order is created (mock). " + nxt.text,
                          citations=["POL-SPD-007 §2", *nxt.citations])

    def _t_sign_off(self, state, **_) -> AgentReply:
        if self.runner is not None:
            r = self.runner
            if not r.finished:
                left = len(r.proc.steps) - len(r.records)
                return AgentReply(f"Can't close yet: {left} step(s) left. {r.step_text()}",
                                  citations=[f"{r.proc.doc} §3"])
            self.stage = "awaiting_signoff"
            self.pending = Pending("close_permit", {}, f"Sign and close the permit for work order {r.wo.id}?")
            return AgentReply(f"All {len(r.proc.steps)} steps are recorded. Say 'confirm' to sign and close the "
                              f"permit.", citations=[f"{r.proc.doc} §8"])
        if state is None:
            return AgentReply("No camera picture yet.")
        expected = self.tray_queue[0] if self.tray_queue else state.tray_id
        blockers = release_blockers(state, expected, self.covered_slots)
        self.audit.add("safety_gate", "checked", blockers=blockers)
        if blockers:
            return AgentReply("Not ready to release: " + " ".join(blockers), citations=["POL-SPD-007 §4"])
        self.stage = "awaiting_signoff"
        n_exc = f" with {len(self.exceptions)} documented exception(s)" if self.exceptions else ""
        dest = f" to {self.case.room}" if self.case else ""
        self.pending = Pending("release", {}, f"Sign and release the {state.tray_name}{dest}?")
        return AgentReply(f"All {len(state.slots)} slots verified{n_exc}. Say 'confirm' to sign the assembly "
                          f"record and release the tray{dest}.", citations=["POL-SPD-007 §4"])

    def _t_confirm(self, state, **_) -> AgentReply:
        p = self.pending
        if p is None:
            return AgentReply("There is nothing to confirm.")
        self.pending = None
        self.audit.add("technician", "confirmed", pending_action=p.action, args=p.args)
        if p.action == "approve_substitution":
            sub, slot, inst = p.args["substitute"], p.args["slot"], p.args["instrument"]
            self.notifier.send("SPD shift supervisor", f"Substitution request: {sub['name']} for "
                               f"{self.instruments[inst].name} (slot {slot}), case {self.case.id if self.case else '-'}")
            self.exceptions.append({"kind": "substitution", "slot": slot, "instrument": inst,
                                    "detail": f"{sub['name']} instead of {self.instruments[inst].name}",
                                    "approved_by": "SPD supervisor (mock auto-approval)"})
            if slot:
                self._cover(slot)
            return AgentReply(f"Supervisor approval received (mock). Place the {sub['name']} in slot {slot}; it is "
                              f"recorded as a substitution and the slot counts as done.", citations=["POL-SPD-014 §3"])
        if p.action == "notify_hold":
            inst, slot = p.args["instrument"], p.args["slot"]
            self.notifier.send("SPD shift supervisor", f"Tray held: no {self.instruments[inst].name} available "
                               f"(slot {slot}), case {self.case.id if self.case else '-'}")
            self.exceptions.append({"kind": "held_incomplete", "slot": slot, "instrument": inst,
                                    "detail": f"No {self.instruments[inst].name} available",
                                    "approved_by": "SPD supervisor (mock): release incomplete, surgical team informed"})
            if slot:
                self._cover(slot)
            return AgentReply("Supervisor notified (mock). Mock decision: release incomplete with the surgical team "
                              "informed; the slot is recorded as an exception.", citations=["POL-SPD-014 §5"])
        if p.action == "release":
            return self._release(state)
        if p.action == "close_permit":
            r = self.runner
            signoff = {"by": self.technician, "t": datetime.now().isoformat(timespec="seconds"),
                       "method": "voice sign-off" if self._source == "voice" else "typed confirmation",
                       "said": self._said}
            self.notifier.send("Control room", f"Permit for work order {r.wo.id} closed; {r.wo.equipment} restored")
            self.last_record = r.write_record(signoff, self.notifier.sent)
            self.log("permit_closed", work_order=r.wo.id, record=str(self.last_record))
            self.audit.add("technician", "signed_off", record=str(self.last_record))
            self.runner, self.stage = None, "released"
            return AgentReply(f"Signed by {self.technician}; permit for work order {r.wo.id} closed. Record saved.")
        return AgentReply("Done.")

    def _t_cancel(self, state, **_) -> AgentReply:
        if self.pending is None:
            return AgentReply("There is nothing to cancel.")
        self.audit.add("technician", "cancelled", pending_action=self.pending.action)
        self.pending = None
        if self.stage == "awaiting_signoff":
            self.stage = "assembling"
        return AgentReply("Cancelled.")

    def _t_answer(self, state, question="", **_) -> AgentReply:
        return AgentReply(question, kind="qa")

    def _release(self, state) -> AgentReply:
        signoff = {"by": self.technician, "t": datetime.now().isoformat(timespec="seconds"),
                   "method": "voice sign-off" if self._source == "voice" else "typed confirmation",
                   "said": self._said}
        dest = self.case.room if self.case else "the OR"
        self.notifier.send(dest, f"Tray {state.tray_name} released for case {self.case.id if self.case else '-'}")
        self.last_record = write_record(self.records_dir, case=self.case, tray_name=state.tray_name,
                                        technician=self.technician, started=self.started, state=state,
                                        exceptions=self.exceptions, alerts=self.alerts,
                                        notifications=self.notifier.sent, signoff=signoff, frame=self.get_frame(),
                                        metrics=self._metrics())
        self.log("tray_released", case=self.case.id if self.case else None, tray=state.tray_id,
                 record=str(self.last_record), exceptions=len(self.exceptions))
        self.audit.add("technician", "signed_off", record=str(self.last_record))
        self.stage = "released"
        self.set_mode("free")
        self.tray_queue = self.tray_queue[1:]
        nxt = ""
        if self.tray_queue:  # the case needs another tray
            tray = self.trays[self.tray_queue[0]]
            self.set_tray(tray.id)
            self.stage, self.covered_slots, self.started = "assembling", set(), datetime.now()
            self.set_mode("guided")
            nxt = f" Next tray for this case: {tray.name}."
        return AgentReply(f"Signed by {self.technician} and released to {dest}. Assembly record saved.{nxt}")

    def _metrics(self) -> dict:
        """Per-tray numbers for the record (brief §9 / research doc metrics)."""
        t0 = self.started.isoformat(timespec="milliseconds") if self.started else ""
        ev = [e for e in self.get_events() if e.get("t", "") >= t0]
        count = lambda name: sum(e.get("event") == name for e in ev)  # noqa: E731
        return {
            "time_to_release_s": round((datetime.now() - self.started).total_seconds(), 1) if self.started else None,
            "placed_correctly": count("instrument_placed_correct"),
            "wrong_zone_placements": count("instrument_placed_wrong_zone"),
            "corrections": count("correction"),
            "alerts": len(self.alerts),
            "questions": count("question") + count("agent_command"),
            "flagged_for_damage": sum(1 for a in self.alerts if a["key"].startswith("defect")),
            "flags_cleared_on_inspection": sum(e["kind"] == "inspected" for e in self.exceptions),
            "missing_handled": sum(e["kind"] in ("substitution", "held_incomplete", "replacement")
                                   for e in self.exceptions),
        }

    # ---- watching the tray ----------------------------------------------------------------
    def on_state(self, state: TrayState) -> str | None:
        """Called every frame. Returns a proactive alert to show/speak, rate-limited, or None."""
        with self.lock:
            if self.runner is not None:
                return None
            now = time.monotonic()
            for t in state.tools:
                if state.focus_kind and t.id != state.focus_id:
                    continue  # another tool/step is being placed: the focus lock says what to do (app/focus.py)
                if t.held and not self._was_held.get(t.id):
                    self._was_held[t.id] = True
                    if t.target_slot and t.placement_status != "correct":
                        zone = self.trays[state.tray_id].zones[next(s.zone for s in state.slots if s.id == t.target_slot)]
                        from app.guidance import tips_phrase
                        slot = next(s for s in state.slots if s.id == t.target_slot)
                        msg = f"{t.display_name}: slot {t.target_slot}, {zone.name} zone, {tips_phrase(slot.angle_deg)}."
                    elif t.placement_status == "spare" and t.hint:  # in the tray, its slot is already claimed
                        msg = f"{t.display_name}: {t.hint}."
                    elif t.placement_status in ("spare", "extra"):
                        msg = f"The {t.display_name} isn't needed in this tray."
                    else:
                        msg = ""
                    # keyed by the message, not the track id: a flickering detection gets new ids and would
                    # otherwise repeat the same line; the same pickup message is shown again only after a pause
                    if msg and now - self._alert_t.get(f"held:{msg}", -1e9) >= HELD_REPEAT_S:
                        self._last_alert = 0.0  # a pickup is answered right away
                        a = self._alert(f"held:{msg}", msg, now)
                        if a:
                            return a
                elif not t.held:
                    self._was_held.pop(t.id, None)
            if self.stage not in ("assembling", "awaiting_signoff"):
                return None
            if self.stage == "awaiting_signoff" and self.pending and self.pending.action == "release":
                if release_blockers(state, self.tray_queue[0] if self.tray_queue else state.tray_id, self.covered_slots):
                    self.pending, self.stage = None, "assembling"
                    return self._alert("changed", "The tray changed after verification: sign-off cancelled.", now)
            for t in state.tools:
                if t.udi_match is False:
                    other = self.instruments.get(t.udi_instrument)
                    a = self._alert(f"udi{t.id}{t.udi}", f"Code {t.udi} is registered as a "
                                    f"{other.name if other else t.udi_instrument}, but this looks like a "
                                    f"{t.display_name}. Check the instrument.", now)
                    if a:
                        return a
            for t in state.tools:
                if t.defect_status == "defect":
                    where = f" ({t.defect_reason})" if t.defect_reason else ""
                    alert = self._alert(f"defect{t.id}", f"The {t.display_name} may be damaged{where}. Inspect "
                                        f"it: say 'it's fine' or 'it's damaged'.", now)
                    if alert:
                        return alert
            for t in state.tools:
                if t.placement_status == WRONG_ZONE:
                    since = self._wrong_since.setdefault(t.id, now)
                    if now - since >= WRONG_ZONE_HOLD_S:
                        zone = self.trays[state.tray_id].zones.get(t.current_zone or "")
                        return self._alert(f"wz{t.id}{t.current_zone}", f"The {t.display_name} is in the "
                                           f"{zone.name if zone else 'wrong'} zone. It belongs in slot {t.target_slot}.", now)
                else:
                    self._wrong_since.pop(t.id, None)
            if state.complete and not any(a["key"] == "complete" for a in self.alerts[-3:]):
                return self._alert("complete", "All instruments are in place. Say 'sign off' when you're ready.", now)
            return None

    def _alert(self, key: str, text: str, now: float) -> str | None:
        if now - self._last_alert < ALERT_GAP_S or now - self._alert_t.get(key, -1e9) < ALERT_REPEAT_S:
            return None
        if now - self._alert_t.get("text:" + text, -1e9) < SAME_TEXT_S:  # identical line shown recently
            return None
        self._alert_t["text:" + text] = now
        self._last_alert, self._alert_t[key] = now, now
        self.alerts.append({"key": key, "text": text, "t": datetime.now().isoformat(timespec="seconds")})
        self.log("agent_alert", text=text)
        return text
