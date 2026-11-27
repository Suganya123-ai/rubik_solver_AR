import json

import numpy as np

from app.config import load_instruments, load_settings, load_trays
from app.defects.stub import StubDefectChecker
from app.detectors.mock import MockDetector
from app.llm.base import build_context
from app.llm.mock import MockLLM
from app.logging.session_log import EventTracker, SessionLogger
from app.logging.study_mode import StudyMode
from app.pipeline import Pipeline

FRAME = np.zeros((720, 1280, 3), np.uint8)


def make():
    inst = load_instruments()
    det = MockDetector(inst, seed=5)
    return Pipeline(load_settings(), load_trays(), inst, det, StubDefectChecker()), det, inst


def test_mock_llm_grounded_answer():
    p, det, inst = make()
    det.fill_correctly(p.tray)
    st = p.process(FRAME)
    needle = next(t for t in st.tools if t.name == "needle_holder")
    ctx = build_context(st, inst, needle.id)
    answer = MockLLM().ask("what is this used for?", ctx)
    assert "needle" in answer.lower()
    assert "already in place" in MockLLM().ask("where does this go?", ctx)
    json.dumps(ctx.tray_state)  # context must be serialisable for real providers


def test_logger_and_study(tmp_path):
    p, det, _ = make()
    logger = SessionLogger(tmp_path)
    tracker = EventTracker(logger, stable_frames=2)
    study = StudyMode(logger, tmp_path)
    det.lay_out_bench(p.tray)
    study.start("P01", "C", p.tray.id)
    for _ in range(3):
        tracker.update(p.process(FRAME))
    det.fill_correctly(p.tray)
    for _ in range(3):
        st = p.process(FRAME)
        tracker.update(st)
    row = study.stop(st)
    logger.close()
    assert row["completed"] is True and row["placements_correct"] == len(p.tray.slots)
    assert (tmp_path / "study_summary.csv").exists()
    assert study.export_events_csv().exists()
    events = [json.loads(line)["event"] for line in logger.path.read_text().splitlines()]
    assert "tray_complete" in events and "study_stop" in events


def test_provider_selection_without_network(monkeypatch):
    import pytest

    from app.llm import base

    monkeypatch.setattr(base, "KEY_FILES", [])
    for k in list(base.os.environ):
        if k.startswith(("AZURE_OPENAI_", "OPENAI_", "ANTHROPIC_", "GEMINI_")):
            monkeypatch.delenv(k)
    assert base.create_llm({"llm": {"provider": "mock"}}).name.startswith("Offline")
    assert base.create_llm({"llm": {"provider": "claude"}}).name.startswith("Offline")  # no key -> mock
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert base.create_llm({"llm": {"provider": "claude"}}).name.startswith("Claude")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "d")
    assert base.create_llm({"llm": {"provider": "auto"}}).name.startswith("Azure")
    with pytest.raises(ValueError):
        base.create_llm({"llm": {"provider": "nope"}})


def test_prompt_is_grounded_and_compact():
    from app.llm.base import SYSTEM_PROMPT, chat_messages

    p, det, inst = make()
    det.messy_tray(p.tray, list(inst))
    st = p.process(FRAME)
    msgs = chat_messages("where does this go?", build_context(st, inst, st.tools[0].id))
    assert "TOOL_KNOWLEDGE, TRAY_STATE and DOCUMENTS" in SYSTEM_PROMPT
    assert "General knowledge (not from your documents):" in SYSTEM_PROMPT  # always labelled
    assert "TOOL_KNOWLEDGE:" in msgs[1]["content"] and "QUESTION: where does this go?" in msgs[1]["content"]
    assert len(msgs[1]["content"]) < 40_000


def test_station_check_lists_problems_only(tmp_path):
    from app.logging.study_mode import BLIND_CONDITIONS, station_report
    p, det, _ = make()
    logger = SessionLogger(tmp_path)
    study = StudyMode(logger, tmp_path)
    study.start("P02", "B", p.tray.id)
    assert "B" in BLIND_CONDITIONS and "C" not in BLIND_CONDITIONS
    det.lay_out_bench(p.tray)
    lines = station_report(p.process(FRAME), lambda n: n.replace("_", " "))
    assert lines[0].startswith("Station check: 0 of") and lines[1].startswith("Missing: ")
    assert not any("goes" in line or "move" in line.lower() for line in lines)  # no guidance
    logger.log("station_check", lines=lines)
    det.fill_correctly(p.tray)
    st = p.process(FRAME)
    assert station_report(st)[1] == "All instruments present and in place"
    row = study.stop(st)
    assert row["station_checks"] == 1 and row["condition"] == "B"
