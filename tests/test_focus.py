"""One instrument at a time: which tool is in the hand (HandLock) and what the guide shows and says (Guide)."""
import numpy as np

from app.focus import Guide, HandLock, Held, spoken
from app.guidance import LocatedTool
from app.state import (CORRECT, MISALIGNED, OFF_TRAY, SLOT_EMPTY, SLOT_FILLED, Detection, SlotState, Step,
                       ToolState, TrayState)

SLOTS = [("B1", "kelly_hemostat", (60.0, 240.0)), ("B2", "kelly_hemostat", (110.0, 240.0)),
         ("C1", "mayo_scissors", (200.0, 100.0))]


# ---- HandLock ------------------------------------------------------------------------------------------
def lt(tid, name, pos):
    return LocatedTool(Detection(tid, name, 0.9, (0, 0, 10, 10)), pos, None, 90.0)


def hand_at(x, y):
    pts = np.zeros((21, 2), np.float32)
    pts[:] = (x, y)
    return pts


def slot_for(name, pos):
    return {"kelly_hemostat": "B1", "mayo_scissors": "C1"}.get(name)


def test_fingers_on_a_tool_and_it_moves_is_a_pickup():
    hl = HandLock()
    assert hl.pre([lt(1, "kelly_hemostat", (-50.0, 100.0))], {1: True}, [hand_at(-50, 100)], 0.0, slot_for) is None
    h = hl.pre([lt(1, "kelly_hemostat", (-30.0, 100.0))], {1: True}, [hand_at(-30, 100)], 0.2, slot_for)
    assert h is not None and h.name == "kelly_hemostat" and h.slot == "B1" and h.det_id == 1 and h.in_hand


def test_a_hand_passing_over_a_tool_that_doesnt_move_is_not_a_pickup():
    hl = HandLock()
    for i in range(10):
        h = hl.pre([lt(1, "kelly_hemostat", (60.0, 240.0))], {1: True}, [hand_at(60, 240)], 0.1 * i, slot_for)
    assert h is None


def test_name_is_frozen_from_before_the_pickup():
    hl = HandLock()
    for i in range(10):  # lying on the bench, recognised as a Kelly
        hl.pre([lt(1, "kelly_hemostat", (-50.0, 100.0))], {}, [], 0.1 * i, slot_for)
    # fingers arrive, the lifted paper is now read as a Crile, and the tracker gives it a new id
    hl.pre([lt(7, "crile_hemostat", (-50.0, 101.0))], {7: True}, [hand_at(-50, 100)], 1.0, slot_for)
    h = hl.pre([lt(7, "crile_hemostat", (-20.0, 110.0))], {7: True}, [hand_at(-20, 110)], 1.2, slot_for)
    assert h.name == "kelly_hemostat" and h.slot == "B1"


def test_follows_the_tool_through_new_ids_and_when_hidden_in_the_hand():
    hl = HandLock()
    hl.pre([lt(1, "kelly_hemostat", (-50.0, 100.0))], {1: True}, [hand_at(-50, 100)], 0.0, slot_for)
    hl.pre([lt(1, "kelly_hemostat", (-30.0, 100.0))], {1: True}, [hand_at(-30, 100)], 0.2, slot_for)
    other_tool = lt(2, "mayo_scissors", (300.0, 300.0))
    h = hl.pre([lt(9, "metzenbaum_scissors", (0.0, 120.0)), other_tool], {9: True}, [hand_at(0, 120)], 0.3,
               slot_for)
    assert h.det_id == 9 and h.name == "kelly_hemostat"
    h = hl.pre([other_tool], {}, [hand_at(40, 160)], 0.4, slot_for)  # gone from the detections, hand still there
    assert h.det_id is None and h.in_hand and h.pos == (40.0, 160.0)
    h = hl.pre([other_tool], {}, [], 9.0, slot_for)  # nothing for a long time: let go
    assert h is None


def test_no_switch_while_the_held_tool_lies_wrong_on_the_tray():
    hl = HandLock()
    hl.pre([lt(1, "kelly_hemostat", (-50.0, 100.0))], {1: True}, [hand_at(-50, 100)], 0.0, slot_for)
    hl.pre([lt(1, "kelly_hemostat", (-30.0, 100.0))], {1: True}, [hand_at(-30, 100)], 0.2, slot_for)
    hl.held.status, hl.held.in_hand = MISALIGNED, False
    kelly_down = lt(1, "kelly_hemostat", (60.0, 280.0))
    hl.pre([kelly_down, lt(2, "mayo_scissors", (300.0, 300.0))], {2: True}, [hand_at(300, 300)], 1.0, slot_for)
    h = hl.pre([kelly_down, lt(2, "mayo_scissors", (280.0, 300.0))], {2: True}, [hand_at(280, 300)], 1.2, slot_for)
    assert h.name == "kelly_hemostat" and hl.other == "mayo_scissors"
    hl.held.status = OFF_TRAY  # put back on the bench instead: the new pickup takes over
    h = hl.pre([kelly_down, lt(2, "mayo_scissors", (260.0, 300.0))], {2: True}, [hand_at(260, 300)], 1.4, slot_for)
    assert h.name == "mayo_scissors"


# ---- Guide ---------------------------------------------------------------------------------------------
HAND, MOVING, FREE = (False, True), (True, False), (False, False)


def tool(tid, name="kelly_hemostat", status=CORRECT, slot="B1", pos=(60.0, 240.0), hint=""):
    if not hint:
        hint = {OFF_TRAY: "→ bottom-left corner of the tray (B1, Clamping zone), tips up",
                MISALIGNED: "slide left ~30 mm", CORRECT: f"✓ {slot}"}.get(status, "")
    return ToolState(id=tid, name=name, display_name=name.replace("_", " ").capitalize(), confidence=0.9,
                     position_mm=pos, angle_deg=90, current_zone=None, expected_zone=None, target_slot=slot,
                     placement_status=status, correctly_placed=status == CORRECT, hint=hint)


def step_for(s, i, n):
    return Step(i, n, s.id, None, s.instrument, f"Step {i} of {n}: Place the {s.display_name} in slot {s.id}", "place")


def gframe(g, now, *tools_touch, held=None, other=None, suggest=True):
    tools = [t for t, _ in tools_touch]
    slots = []
    for order, (sid, inst, c) in enumerate(SLOTS, start=1):
        t = next((t for t in tools if t.target_slot == sid and t.placement_status == CORRECT), None)
        slots.append(SlotState(sid, inst, inst.replace("_", " ").capitalize(), "clamping", c, 90.0, order,
                               SLOT_FILLED if t else SLOT_EMPTY, t.id if t else None))
    st = TrayState(tray_id="basic", tray_name="Basic", mode="guided", tools=tools, slots=slots)
    g.update(st, {t.id: touch for t, touch in tools_touch}, now, step_for, held=held, other=other, suggest=suggest)
    return st


def held_kelly(det_id=1, in_hand=True, slot="B1"):
    return Held("kelly_hemostat", slot, det_id, (60.0, 240.0), in_hand, 0.0, 0.0)


def test_guide_announces_the_first_step():
    st = gframe(Guide(), 0.0)
    assert st.focus_say == "Place the Kelly hemostat in slot B1." and st.focus_slot == "B1"


def test_held_over_its_slot_never_counts_as_placed():
    g = Guide()
    h = held_kelly()
    for i in range(50):  # 5 s right over B1, hand on it
        st = gframe(g, 0.1 * i, (tool(1), HAND), held=h)
        assert not g.placed and "B1" not in g.done
    assert st.focus_kind == "ready" and "put it down" in st.focus_text and st.progress == (0, 3)


def test_held_put_down_and_let_go_is_placed_then_the_next_step():
    g = Guide()
    h = held_kelly()
    gframe(g, 0.0, (tool(1), HAND), held=h)
    h.in_hand = False
    says, placed = [], False
    for i in range(15):
        st = gframe(g, 0.1 + 0.1 * i, (tool(1), FREE), held=None if placed else h)
        says.append(st.focus_say)
        placed = placed or g.placed
    assert placed and "Kelly hemostat placed in B1. Next: Place the Kelly hemostat in slot B2." in says
    assert g.current == "B2"


def test_jittery_hover_without_a_hand_seen_is_not_a_placement():
    g = Guide()
    for i in range(30):
        x = 60.0 + (5 if i % 2 else -5)
        gframe(g, 0.1 * i, (tool(1, pos=(x, 240.0)), FREE))
    assert g.current == "B1" and not g.done


def test_held_put_down_wrong_gets_the_correction_once_then_first_finish():
    g = Guide()
    h = held_kelly(in_hand=False)
    wrong = tool(1, status=MISALIGNED, pos=(60.0, 270.0))
    says = [gframe(g, 0.1 * i, (wrong, FREE), held=h).focus_say for i in range(20)]
    assert [s for s in says if s and "Not quite" in s] == ["Not quite. Slide left about 30 millimetres."]
    st = gframe(g, 2.1, (wrong, FREE), held=h, other="mayo_scissors")
    assert st.focus_kind == "first_fix" and st.focus_say.startswith("First finish the Kelly hemostat")
    st = gframe(g, 2.2, (wrong, FREE), held=h, other="mayo_scissors")
    assert st.focus_kind == "first_fix" and not st.focus_say


def test_hidden_in_the_hand_points_from_the_hand():
    g = Guide()
    h = Held("kelly_hemostat", "B1", None, (-20.0, 150.0), True, 0.0, 0.0)
    st = gframe(g, 0.0, held=h)
    assert st.focus_kind == "carry" and st.focus_slot == "B1" and st.focus_pos_mm == (-20.0, 150.0)


def test_flicker_of_a_placed_tool_doesnt_pull_the_guide_back():
    g = Guide()
    for i in range(12):
        gframe(g, 0.1 * i, (tool(1), FREE))
    assert g.current == "B2"
    for i in range(10):  # B1 reads 31 mm off for a second
        st = gframe(g, 1.2 + 0.1 * i, (tool(1, status=MISALIGNED), FREE))
        assert g.current == "B2" and st.focus_slot == "B2" and "B1" in g.done


def test_a_removed_tool_comes_back_only_after_the_current_step():
    g = Guide()
    for i in range(12):
        gframe(g, 0.1 * i, (tool(1), FREE))
    for i in range(40):  # the B1 Kelly is gone for 4 s
        gframe(g, 1.2 + 0.1 * i, (tool(2, status=OFF_TRAY, slot="B2", pos=(-50.0, 100.0)), FREE))
    assert "B1" not in g.done and g.current == "B2"
    for i in range(12):
        gframe(g, 5.3 + 0.1 * i, (tool(2, slot="B2", pos=(110.0, 240.0)), FREE))
    assert g.done == {"B2"} and g.current == "B1"


def test_check_mode_only_focuses_on_the_held_tool():
    g = Guide()
    st = gframe(g, 0.0, (tool(1, status=OFF_TRAY, pos=(-50.0, 100.0)), FREE), suggest=False)
    assert st.focus_kind == "" and st.next_step is None
    st = gframe(g, 0.1, (tool(1, status=OFF_TRAY, pos=(-40.0, 100.0)), HAND), held=held_kelly(), suggest=False)
    assert st.focus_kind == "carry" and st.focus_slot == "B1"


def test_spoken_text():
    assert spoken("✋ Kelly → B2: slide left ~30 mm · rotate ~20° clockwise") == \
        "Kelly B2: slide left about 30 millimetres, rotate about 20 degrees clockwise"


# ---- the detector's name at rest, sizes, and the pile ---------------------------------------------------
def test_at_rest_the_detectors_name_wins_again():
    hl = HandLock()
    hl.pre([lt(1, "needle_holder", (-50.0, 100.0))], {1: True}, [hand_at(-50, 100)], 0.0, slot_for)
    h = hl.pre([lt(1, "needle_holder", (-30.0, 100.0))], {1: True}, [hand_at(-30, 100)], 0.2, slot_for)
    assert h.name == "needle_holder" and h.rename
    # put down nearby and left alone: read as a Kelly lying flat
    for i in range(10):
        h = hl.pre([lt(1, "kelly_hemostat", (0.0, 150.0))], {}, [], 0.4 + 0.1 * i, slot_for)
    assert h.name == "kelly_hemostat" and h.slot == "B1" and not h.rename


def test_the_carried_tool_is_never_swapped_for_one_lying_in_the_pile():
    hl = HandLock()
    pile = lt(5, "needle_holder", (0.0, 110.0))
    for i in range(10):  # the needle holder has been lying in the pile
        hl.pre([lt(1, "mosquito_hemostat", (-50.0, 100.0)), pile], {}, [], 0.1 * i, slot_for)
    hl.pre([lt(1, "mosquito_hemostat", (-50.0, 100.0)), pile], {1: True}, [hand_at(-50, 100)], 1.0, slot_for)
    hl.pre([lt(1, "mosquito_hemostat", (-30.0, 100.0)), pile], {1: True}, [hand_at(-30, 100)], 1.2, slot_for)
    # the mosquito vanishes under the fingers right next to the pile, the fingers brush the needle holder
    h = hl.pre([pile], {5: True}, [hand_at(-5, 108)], 1.3, slot_for)
    assert h.name == "mosquito_hemostat" and h.det_id is None

