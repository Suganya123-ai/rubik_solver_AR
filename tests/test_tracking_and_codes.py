import time
import cv2
import numpy as np

from app.config import load_instruments, load_settings, load_trays
from app.defects.mock import MockDefectChecker
from app.detectors.mock import MockDetector
from app.pipeline import Pipeline
from app.tray_finder import MatMatcher, TrayFinder
from training.make_mat import render

FRAME = np.zeros((1080, 1920, 3), np.uint8)


def mat_scene(tray, dst):
    mat = cv2.resize(render(tray, "blue"), (960, 640))
    f = np.full((1080, 1920, 3), (60, 80, 100), np.uint8)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [960, 0], [960, 640], [0, 640]]), np.float32(dst))
    inside = cv2.warpPerspective(np.ones((640, 960), np.uint8), M, (1920, 1080)) > 0
    f[inside] = cv2.warpPerspective(mat, M, (1920, 1080))[inside]
    return f


def test_printed_mat_found_precisely():
    tray = load_trays()["basic_general_surgery"]
    dst = np.float32([[400, 200], [1350, 260], [1300, 900], [430, 850]])
    q = MatMatcher(tray).find(mat_scene(tray, dst))
    assert q is not None and np.abs(q - dst).max() < 6


def test_tray_followed_while_moving():
    tray = load_trays()["basic_general_surgery"]
    tf = TrayFinder(1.5, tray=tray, every_n=1)
    errs = []
    for k in range(20):
        c = np.float32([700 + 12 * k, 540])
        dst = np.float32([[-450, -300], [450, -300], [450, 300], [-450, 300]]) + c
        q = tf.update(mat_scene(tray, dst))
        if k > 2:
            errs.append(np.abs(q - dst).max())
    assert np.median(errs) < 6


def test_picked_up_tool_is_held_and_gets_its_slot():
    trays, inst = load_trays(), load_instruments()
    det = MockDetector(inst, seed=1)
    p = Pipeline(load_settings(), trays, inst, det, MockDefectChecker(det))
    det.lay_out_bench(p.tray)
    kelly = next(t for t in det.tools if t.name == "kelly_hemostat")
    det.held_id = kelly.id
    t = p.process(FRAME).tool(kelly.id)
    assert t.held and t.target_slot in ("B1", "B2")
    time.sleep(0.15)  # fingers on it a moment...
    kelly.x += 30  # ...and it moves: picked up, and the guide stays on it
    st = p.process(FRAME)
    assert p.hand_lock.held is not None and p.hand_lock.held.name == "kelly_hemostat"
    assert st.focus_id == kelly.id and st.focus_kind == "carry"


def test_datamatrix_codes_read_and_matched():
    import zxingcpp

    from app.udi import CodeReader, read_codes
    img = np.asarray(zxingcpp.write_barcode_to_image(
        zxingcpp.create_barcode("SPD-KH-0001", zxingcpp.BarcodeFormat.DataMatrix), scale=1))
    img = cv2.resize(img, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    frame = np.full((1080, 1920, 3), 255, np.uint8)
    frame[500:500 + img.shape[0], 900:900 + img.shape[1]] = img[..., None]
    codes = read_codes(frame)
    assert [c for c, _ in codes] == ["SPD-KH-0001"]

    class T:  # a detected tool lying under the code
        id, name, udi, udi_match, udi_instrument = 1, "mosquito_hemostat", "", None, ""

    class D:
        mask, bbox = None, (850, 450, 1200, 600)
    r = CodeReader()
    r.codes = codes
    r.assign([T], {1: D})
    assert T.udi == "KH-0001" and T.udi_match is False  # the code says Kelly, the camera says mosquito


def test_recorder_saves_changing_frames(tmp_path, monkeypatch):
    import training.common as common
    monkeypatch.setattr(common, "CAPTURES", tmp_path)
    from app.recorder import SessionRecorder
    r = SessionRecorder(fps=1000)
    r.start("basic_general_surgery", "tester", None)
    for k in range(3):
        r.add(np.full((240, 320, 3), 40 * k, np.uint8))
    r.add(np.full((240, 320, 3), 80, np.uint8))  # unchanged picture: skipped
    saved = list((r.dir / "frames").glob("*.jpg"))
    r.stop()
    assert len(saved) == 3


def test_size_check_flags_a_mosquito_called_kelly():
    import cv2 as _cv2

    from app.identify.fine import load_groups
    from app.layout import TrayLayout
    from app.size_check import length_mm, size_note
    trays, inst = load_trays(), load_instruments()
    lay = TrayLayout(trays["basic_general_surgery"], (1920, 1080))
    ppm = lay.px_per_mm()
    mask = np.zeros((1080, 1920), np.uint8)
    L = 125 * ppm  # a 125 mm instrument (mosquito size)
    _cv2.rectangle(mask, (600, 500), (int(600 + L), 520), 1, -1)
    m = length_mm(mask.astype(bool), (600, 500, int(600 + L), 520), lay)
    assert abs(m - 125) < 3
    assert "Mosquito" in size_note("kelly_hemostat", m, inst, load_groups())
    assert size_note("mosquito_hemostat", m, inst, load_groups()) == ""


def test_cascade_rule_only_changes_names_within_a_family():
    from app.identify.fine import decide, load_groups
    fam = load_groups()
    assert decide("kelly_hemostat", 0.8, "mosquito_hemostat", 0.97, fam)[0] == "mosquito_hemostat"
    assert decide("kelly_hemostat", 0.8, "mosquito_hemostat", 0.9, fam)[0] == "kelly_hemostat"  # not sure enough
    assert decide("kelly_hemostat", 0.8, "mayo_scissors", 0.95, fam)[0] == "kelly_hemostat"
    assert decide("kelly_hemostat", 0.3, "mayo_scissors", 0.95, fam)[0] == "mayo_scissors"  # detector unsure


def test_size_check_quiet_for_normal_variation():
    from app.identify.fine import load_groups
    from app.size_check import size_note
    inst = load_instruments()
    assert size_note("kelly_hemostat", 137, inst, load_groups()) == ""  # 2% off: fine
    assert "Kelly" in size_note("mosquito_hemostat", 141, inst, load_groups())


def test_tray_position_is_remembered_and_kept_when_the_mat_cant_be_matched(tmp_path):
    tray = load_trays()["basic_general_surgery"]
    dst = np.float32([[-450, -300], [450, -300], [450, 300], [-450, 300]]) + np.float32([900, 540])
    path = str(tmp_path / "tray_position.json")
    tf = TrayFinder(1.5, tray=tray, every_n=1, outline_fallback=False, remember=path)
    for _ in range(5):
        tf.update(mat_scene(tray, dst))
    assert tf.method == "printed mat" and np.abs(tf.corners - dst).max() < 6
    # next start: a soft picture where the mat can't be matched -> the remembered position, not the paper outline
    tf2 = TrayFinder(1.5, tray=tray, every_n=1, outline_fallback=False, remember=path)
    soft = cv2.GaussianBlur(mat_scene(tray, dst), (0, 0), 8)
    for _ in range(3):
        c = tf2.update(soft)
    assert tf2.method == "remembered" and np.abs(c - dst).max() < 6


def test_no_outline_fallback_means_no_made_up_tray():
    tray = load_trays()["basic_general_surgery"]
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    cv2.rectangle(frame, (300, 200), (1500, 1000), (240, 240, 240), -1)  # a white sheet, no printed mat
    tf = TrayFinder(1.5, tray=tray, every_n=1, outline_fallback=False)
    for _ in range(3):
        assert tf.update(frame) is None
    assert "looking" in tf.status


def test_head_mounted_camera_follows_at_once():
    tray = load_trays()["basic_general_surgery"]
    tf = TrayFinder(1.5, tray=tray, every_n=1, outline_fallback=False, moving_camera=True, remember="/nonexistent")
    assert tf.remember is None
    base = np.float32([[-450, -300], [450, -300], [450, 300], [-450, 300]])
    tf.update(mat_scene(tray, base + np.float32([900, 540])))
    moved = base + np.float32([980, 560])  # the head turned: 80 px in one frame
    c = tf.update(mat_scene(tray, moved))
    assert np.abs(c - moved).max() < 30  # followed in the same frame (a fixed camera would wait for 3 fits)
