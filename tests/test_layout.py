import numpy as np

from app.config import load_trays
from app.layout import TrayLayout, estimate_angle_from_mask, normalize_angle


def tray():
    return load_trays()["basic_general_surgery"]


def test_mm_px_round_trip():
    lay = TrayLayout(tray())
    pts = np.array([[0, 0], [480, 320], [123.4, 56.7]], np.float32)
    assert np.allclose(lay.px_to_mm(lay.mm_to_px(pts)), pts, atol=1e-2)


def test_calibration_maps_corners():
    lay = TrayLayout(tray())
    corners = [(100, 80), (1100, 120), (1050, 690), (130, 650)]
    lay.set_corners(corners)
    assert np.allclose(lay.mm_to_px([(0, 0), (480, 0), (480, 320), (0, 320)]), corners, atol=1e-2)


def test_angle_conversion_round_trip():
    lay = TrayLayout(tray())
    lay.set_corners([(100, 80), (1100, 120), (1050, 690), (130, 650)])
    img = lay.tray_angle_to_image((200, 150), 90)
    assert abs(normalize_angle(lay.image_angle_to_tray(tuple(lay.mm_to_px([(200, 150)])[0]), img) - 90)) < 0.5


def test_mask_angle_horizontal_bar():
    m = np.zeros((100, 200), bool)
    m[45:55, 20:180] = True
    a = estimate_angle_from_mask(m)
    assert min(abs(normalize_angle(a)), abs(normalize_angle(a - 180))) < 1


def test_tray_finder_on_a_warped_mat():
    import cv2

    from app.tray_finder import find_quad
    from training.make_mat import render
    t = tray()
    mat = cv2.resize(render(t, "blue"), (960, 640))
    table = np.full((1080, 1920, 3), (60, 80, 100), np.uint8)
    dst = np.float32([[500, 220], [1420, 260], [1380, 900], [540, 860]])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [960, 0], [960, 640], [0, 640]]), dst)
    warped = cv2.warpPerspective(mat, M, (1920, 1080))
    inside = cv2.warpPerspective(np.ones((640, 960), np.uint8), M, (1920, 1080)) > 0
    table[inside] = warped[inside]
    q = find_quad(table, t.size_mm[0] / t.size_mm[1])
    assert q is not None and np.abs(q - dst).max() < 25
