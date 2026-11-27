import numpy as np
import pytest

from app.agent.audit_log import AuditLog
from app.agent.orchestrator import Orchestrator
from app.agent.rag import PolicyIndex
from app.config import load_instruments, load_settings, load_trays
from app.defects.stub import StubDefectChecker
from app.detectors.mock import MockDetector
from app.llm.mock import MockLLM
from app.pipeline import Pipeline

FRAME = np.zeros((1080, 1920, 3), np.uint8)


@pytest.fixture
def world(tmp_path):
    trays, inst = load_trays(), load_instruments()
    det = MockDetector(inst, seed=7)
    p = Pipeline(load_settings(), trays, inst, det, StubDefectChecker())
    events = []
    agent = Orchestrator(trays=trays, instruments=inst, llm=MockLLM(),
                         log=lambda e, **d: events.append(e) or d, audit=AuditLog(tmp_path, "t"),
                         records_dir=tmp_path / "records", set_tray=p.set_tray, set_mode=p.set_mode,
                         get_frame=lambda: FRAME, covered_slots=p.covered_slots)
    return p, det, agent, events


def say(world, text):
    p, _, agent, _ = world
    return agent.handle(text, p.process(FRAME))


def test_demo_story_with_substitution(world):
    p, det, agent, events = world
    r = say(world, "start tray for case 4471")
    assert r.tool == "start_case" and p.tray.id == "basic_general_surgery" and p.mode == "guided"
    det.fill_correctly(p.tray)
    det.remove(next(t for t in det.tools if t.name == "kelly_hemostat").id)
    assert "not filled" in say(world, "sign off").text  # safety gate blocks the release
    r = say(world, "I can't find the Kelly hemostat")
    assert r.tool == "lookup_inventory" and agent.pending.action == "approve_substitution"
    assert "POL-SPD-014 §3" in r.citations
    r = say(world, "can I substitute?")
    assert r.tool == "search_policy" and r.citations[0] == "POL-SPD-014 §3"
    say(world, "confirm")
    st = p.process(FRAME)
    covered = [s for s in st.slots if s.status == "covered"]
    assert len(covered) == 1 and st.complete and not st.missing_tools  # the exception counts as done
    assert "verified" in say(world, "sign off").text and agent.pending.action == "release"
    say(world, "yes")
    assert agent.stage == "released" and (agent.last_record / "record.json").exists()
    assert (agent.last_record / "evidence.jpg").exists() and "tray_released" in events


def test_no_release_without_confirmation(world):
    p, det, agent, _ = world
    say(world, "start tray for case 4471")
    det.fill_correctly(p.tray)
    say(world, "sign off")
    say(world, "cancel")
    assert agent.stage == "assembling" and agent.last_record is None


def test_tray_change_after_verification_cancels_signoff(world):
    p, det, agent, _ = world
    say(world, "start tray for case 4471")
    det.fill_correctly(p.tray)
    say(world, "sign off")
    det.remove(det.tools[0].id)
    agent.on_state(p.process(FRAME))
    assert agent.pending is None and agent.stage == "assembling"


def test_unknown_case_and_sharps_never_substituted(world):
    assert "no case" in say(world, "start tray for case 9999").text.lower()
    hits = [p.citation for p, _ in PolicyIndex().search("can I substitute the scalpel handle sharps", 2)]
    assert "POL-SPD-014 §4" in hits


@pytest.fixture
def world2(tmp_path):
    from app.defects.mock import MockDefectChecker
    trays, inst = load_trays(), load_instruments()
    det = MockDetector(inst, seed=7)
    p = Pipeline(load_settings(), trays, inst, det, MockDefectChecker(det))
    agent = Orchestrator(trays=trays, instruments=inst, llm=MockLLM(), log=lambda e, **d: d,
                         audit=AuditLog(tmp_path, "t"), records_dir=tmp_path / "records", set_tray=p.set_tray,
                         set_mode=p.set_mode, get_frame=lambda: FRAME, covered_slots=p.covered_slots,
                         inspected_ok=p.inspected_ok)
    agent.visual = lambda frame, objects: {o: False for o in objects}  # camera sees nothing
    return p, det, agent


def test_damaged_tool_blocks_release_until_inspected(world2):
    p, det, agent = world2
    agent.handle("start tray for case 4471", p.process(FRAME))
    det.fill_correctly(p.tray)
    det.tools[3].damage = "bent tip"
    assert p.process(FRAME).tools[3].defect_status == "defect"
    assert "may be damaged" in (agent.on_state(p.process(FRAME)) or "")
    assert "inspection" in agent.handle("sign off", p.process(FRAME)).text
    agent.handle("I checked it, it's fine", p.process(FRAME))
    assert p.process(FRAME).tools[3].defect_status == "inspected_ok"
    assert "verified" in agent.handle("sign off", p.process(FRAME)).text


def test_damaged_tool_goes_to_repair_and_inventory(world2):
    p, det, agent = world2
    agent.handle("start tray for case 4471", p.process(FRAME))
    det.fill_correctly(p.tray)
    det.tools[0].damage = "bent tip"
    r = agent.handle("it's damaged", p.process(FRAME))
    assert r.tool == "damaged" and any(n["to"] == "Instrument repair" for n in agent.notifier.sent)


def test_lockout_procedure_in_order_with_evidence(world2):
    p, _, agent = world2
    say = lambda t: agent.handle(t, p.process(FRAME))  # noqa: E731
    assert "Step 1 of 8" in say("start lockout for work order 7781").text
    assert "can't be skipped" in say("skip this step").text
    for _ in range(3):
        say("done")
    assert "can't see the padlock" in say("done").text  # step 4 expects a padlock and a tag
    say("done anyway")
    say("done")
    assert "verification" in say("done").text  # step 6 needs the explicit phrase
    say("zero energy verified")
    assert "Can't close" in say("close the permit").text
    say("done"), say("done")
    say("close the permit")
    say("confirm")
    rec = agent.last_record
    assert (rec / "record.md").exists() and (rec / "step4_lock.jpg").exists()
    assert "padlock ✗" in (rec / "record.md").read_text()


def test_work_instruction_offline_from_log(world2, tmp_path):
    p, det, agent = world2
    events = [{"t": "2099-01-01T00:00:0" + str(i), "event": "instrument_placed_correct", "instrument": n, "slot": s}
              for i, (n, s) in enumerate([("army_navy_retractor", "G1"), ("kelly_hemostat", "B1")])]
    agent.get_events = lambda: events
    r = agent.handle("write the work instruction", p.process(FRAME))
    text = agent.last_instruction.read_text()
    assert r.tool == "draft_instruction" and "army_navy_retractor -> slot G1" in text and "review before use" in text


def test_closed_ringed_instrument_blocks_release(world2):
    p, det, agent = world2
    agent.handle("start tray for case 4471", p.process(FRAME))
    det.fill_correctly(p.tray)
    kelly = next(t for t in det.tools if t.name == "kelly_hemostat")
    kelly.closed = True
    r = agent.handle("sign off", p.process(FRAME))
    assert "open position" in r.text and "IFU-MILTEX-EXAMPLE p.2" in r.text
    kelly.closed = False
    assert "verified" in agent.handle("sign off", p.process(FRAME)).text
