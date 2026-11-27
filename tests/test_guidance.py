import time

import numpy as np
import pytest

from app.config import load_instruments, load_settings, load_trays
from app.defects.stub import StubDefectChecker
from app.detectors.mock import MockDetector
from app.guidance import angle_error
from app.pipeline import Pipeline

FRAME = np.zeros((720, 1280, 3), np.uint8)


@pytest.fixture
def setup():
    trays, inst = load_trays(), load_instruments()
    det = MockDetector(inst, seed=3)
    return Pipeline(load_settings(), trays, inst, det, StubDefectChecker()), det


def test_trays_are_consistent():
    inst = load_instruments()
    for tray in load_trays().values():
        assert len({s.id for s in tray.slots}) == len(tray.slots)
        assert sorted(s.order for s in tray.slots) == list(range(1, len(tray.slots) + 1))
        for s in tray.slots:
            assert s.instrument in inst
            assert tray.zone_at(*s.center_mm).id == s.zone, f"{tray.id}:{s.id} not inside its zone"


def test_filled_tray_is_complete(setup):
    p, det = setup
    p.set_mode("free")  # raw check (guided mode waits until each tool has been left in place)
    for tid in p.trays:
        if max(p.trays[tid].size_mm) > 800:  # too big for one overhead view (e.g. a multi-level procurement set)
            continue
        p.set_tray(tid)
        det.fill_correctly(p.tray)
        st = p.process(FRAME)
        assert st.complete and st.progress[0] == len(p.tray.slots)
        assert not st.missing_tools and not st.extra_tools


def test_wrong_zone_misaligned_missing_extra(setup):
    p, det = setup
    det.fill_correctly(p.tray, noise_mm=0, noise_deg=0)
    kelly = next(t for t in det.tools if t.name == "kelly_hemostat")
    kelly.x, kelly.y = 95, 80  # into the cutting zone
    needle = next(t for t in det.tools if t.name == "needle_holder")
    needle.angle += 60  # rotated in place
    det.remove(next(t for t in det.tools if t.name == "scalpel_handle_3").id)
    det.add("dental_mirror", 240, 240, 90)  # not on this tray
    st = p.process(FRAME)
    by = {t.id: t for t in st.tools}
    assert by[kelly.id].placement_status == "wrong_zone" and by[kelly.id].current_zone == "cutting"
    assert by[needle.id].placement_status == "misaligned" and "clockwise" in by[needle.id].hint
    assert st.missing_tools == ["scalpel_handle_3"]
    assert st.extra_tools == ["dental_mirror"]
    assert not st.complete


def test_guided_mode_advances(setup):
    p, det = setup
    p.set_mode("guided")
    det.lay_out_bench(p.tray)
    st = p.process(FRAME)
    first = st.next_step
    assert first.index == 1 and first.slot_id == "G1"
    slot = next(s for s in p.tray.slots if s.id == "G1")
    tool = next(t for t in det.tools if t.name == slot.instrument)
    tool.x, tool.y, tool.angle = *slot.center_mm, slot.angle_deg
    st = p.process(FRAME)
    assert st.next_step.index == 1  # just arrived: the step stays until the tool has been left there
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.5:
        st = p.process(FRAME)
        time.sleep(0.05)
    assert st.next_step.index == 2 and st.progress[0] == 1


def test_fixup_order(setup):
    p, det = setup
    p.set_mode("fixup")
    det.messy_tray(p.tray, list(det.instruments))
    kinds = [c.kind for c in p.process(FRAME).corrections]
    order = {"move": 0, "align": 1, "remove": 2, "place": 3}
    assert kinds == sorted(kinds, key=order.get)


def test_tray_identification(setup):
    p, det = setup
    det.fill_correctly(p.trays["oral_surgery"])
    for _ in range(30):
        st = p.process(FRAME)
    assert st.tray_guess["tray_id"] == "oral_surgery"


def test_angle_error_undirected():
    assert angle_error(270, 90, directed=True) == 180
    assert angle_error(270, 90, directed=False) == 0
    assert angle_error(100, 90, directed=True) == 10


def test_touching_tools_get_a_looser_rotation_check(setup):
    from app.guidance import LocatedTool
    from app.pipeline import TOUCHING_ANGLE_TOL, _overlapping
    from app.state import CORRECT, MISALIGNED, Detection
    p, _ = setup
    a, b, c = (np.zeros((100, 200), bool) for _ in range(3))
    a[10:60, 10:50] = True
    b[10:60, 52:90] = True  # 2 px gap: touching
    c[10:60, 150:190] = True  # far away
    dets = [Detection(1, "towel_clip", 0.9, (10, 10, 49, 59), a), Detection(2, "towel_clip", 0.9, (52, 10, 89, 59), b),
            Detection(3, "kelly_hemostat", 0.9, (150, 10, 189, 59), c)]
    assert _overlapping(dets) == {1, 2}
    slot = next(s for s in p.tray.slots if s.id == "G1")
    det = Detection(7, slot.instrument, 0.9, (0, 0, 1, 1))
    turned = slot.angle_deg + 25  # 25 deg off: too much on its own, fine when touching a neighbour
    for tol, want in ((None, MISALIGNED), (TOUCHING_ANGLE_TOL, CORRECT)):
        st = p.engine.evaluate(p.tray, [LocatedTool(det, slot.center_mm, slot.zone, turned, tol)])
        assert st.tool(7).placement_status == want
