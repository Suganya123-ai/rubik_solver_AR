"""Record the 5-minute demo story as videos (backup for live demos).

    python -m tools.record_demo            # -> data/demo/demo_laptop.mp4 + demo_glasses.mp4

Drives the real app (mock instruments on a printed mat that moves slightly, real LLM answers) through:
case start -> guided placement with picked-up tools -> wrong-zone alert -> missing Kelly -> substitute
+ cited policy -> damaged tool -> sign-off -> question -> work instruction -> lockout/tagout steps.
Each step gets a caption. Runs off-screen; takes ~4 minutes.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from app.config import ROOT, load_instruments, load_settings, load_trays
from app.ui.controller import Controller
from app.ui.glasses_window import GlassesWindow
from app.ui.laptop_window import LaptopWindow
from training.make_mat import render

OUT = ROOT / "data" / "demo"
FPS = 8


def mat_frames(n: int = 240) -> str:
    """The printed mat on a table, drifting and turning slightly (as a handheld or bumped tray would)."""
    d = tempfile.mkdtemp()
    tray = load_trays()["basic_general_surgery"]
    mat = cv2.resize(render(tray, "blue"), (960, 640))
    for k in range(n):
        a = np.deg2rad(4 * np.sin(k / 40)); c = np.float32([960 + 40 * np.sin(k / 55), 560 + 20 * np.sin(k / 35)])
        R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        dst = (np.float32([[-480, -320], [480, -320], [480, 320], [-480, 320]]) @ R.T) + c
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [960, 0], [960, 640], [0, 640]]), dst)
        f = np.clip(np.random.default_rng(k).normal((62, 78, 96), 8, (1080, 1920, 3)), 0, 255).astype(np.uint8)
        inside = cv2.warpPerspective(np.ones((640, 960), np.uint8), M, (1920, 1080)) > 0
        f[inside] = cv2.warpPerspective(mat, M, (1920, 1080))[inside]
        cv2.imwrite(f"{d}/{k:04d}.jpg", f)
    return d


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    s = load_settings()
    s["logging"]["dir"] = tempfile.mkdtemp()
    s["detector"]["type"] = "mock"
    s.setdefault("voice", {})["enabled"] = False  # recording needs no microphone (and avoids loading PyAV)
    c = Controller(s, load_trays(), load_instruments(), source=mat_frames())
    c.agent.technician = "J. Tech (demo)"
    w, g = LaptopWindow(c), GlassesWindow(c)
    w.resize(1600, 900)
    g.resize(1280, 720)
    w.show()
    g.show()
    c.start()
    writers = {"laptop": None, "glasses": None}
    written = {"laptop": 0, "glasses": 0}
    caption = {"text": ""}
    t_start = time.monotonic()

    def grab() -> None:
        due = int((time.monotonic() - t_start) * FPS) + 1  # frames the video should have by now (real time)
        for name, win in (("laptop", w), ("glasses", g)):
            img = win.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
            arr = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[:, :img.width(), :3].copy()
            if caption["text"]:
                h = arr.shape[0]
                cv2.rectangle(arr, (0, h - 46), (arr.shape[1], h), (20, 20, 20), -1)
                cv2.putText(arr, caption["text"], (16, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            if writers[name] is None:
                writers[name] = cv2.VideoWriter(str(OUT / f"demo_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                                                (arr.shape[1], arr.shape[0]))
            while written[name] < due:  # repeat the frame if grabbing fell behind, so playback is real time
                writers[name].write(arr)
                written[name] += 1

    timer = QTimer(interval=1000 // FPS, timeout=grab)
    timer.start()

    def say(text: str, cap: str | None = None):
        def f():
            caption["text"] = cap or f'Technician: "{text}"'
            w._send(text)
        return f

    def note(text: str):
        return lambda: caption.update(text=text)

    def move(name: str, slot_id: str, secs: float = 1.6, index: int = 0):
        """Animate a mock tool from the bench into its slot (it counts as 'in hand' while moving)."""
        def f():
            tool = [t for t in c.mock.tools if t.name == name][index]
            slot = next(s for s in c.tray.slots if s.id == slot_id)
            x0, y0, a0 = tool.x, tool.y, tool.angle
            t0 = time.monotonic()
            c.mock.held_id = tool.id

            def stepper():
                u = min((time.monotonic() - t0) / secs, 1.0)
                e = u * u * (3 - 2 * u)
                tool.x, tool.y = x0 + (slot.center_mm[0] - x0) * e, y0 + (slot.center_mm[1] - y0) * e
                tool.angle = a0 + (((slot.angle_deg - a0 + 180) % 360) - 180) * e
                if u >= 1:
                    c.mock.held_id = None
                    st.stop()
            st = QTimer(interval=40, timeout=stepper)
            st.start()
            f.timer = st
        return f

    def misplace():
        tool = next(t for t in c.mock.tools if t.name == "needle_holder")
        tool.x, tool.y, tool.angle = 100, 240, 90

    def fix_needle():
        tool = next(t for t in c.mock.tools if t.name == "needle_holder")
        tool.x, tool.y, tool.angle = 275, 80, 90

    def fill_rest_but_one_kelly():
        placed = {t.id for t in c.mock.tools if any(abs(t.x - s.center_mm[0]) < 2 and abs(t.y - s.center_mm[1]) < 2 for s in c.tray.slots)}
        free = [s for s in c.tray.slots if not any(abs(t.x - s.center_mm[0]) < 2 and abs(t.y - s.center_mm[1]) < 2 for t in c.mock.tools)]
        for s in free:
            tool = next((t for t in c.mock.tools if t.name == s.instrument and t.id not in placed), None)
            if tool is None:
                continue
            if s.id == "B2":  # this Kelly is "missing": take it away
                c.mock.remove(tool.id)
                continue
            tool.x, tool.y, tool.angle = *s.center_mm, s.angle_deg
            placed.add(tool.id)

    def damage():
        tool = next(t for t in c.mock.tools if t.name == "mayo_scissors")
        c.select(tool.id)
        c.toggle_damage("unusual surface near the tip")

    steps = [
        (1.0, note("SPD Copilot - research prototype. Mock instruments on a printed tray mat (the mat moves: the overlay follows).")),
        (5.0, say("start tray for case 4471")),
        (6.0, lambda: c.scene("bench")),
        (9.0, note("Guided setup: the next slot pulses. A picked-up tool shows where it goes (and says it).")),
        (10.0, move("army_navy_retractor", "G1")),
        (14.0, move("kelly_hemostat", "B1")),
        (18.0, move("mosquito_hemostat", "B3")),
        (22.0, move("mosquito_hemostat", "B4", index=1)),
        (26.0, note("A tool in the wrong zone: the Copilot speaks up on its own.")),
        (26.5, misplace),
        (33.0, fix_needle),
        (34.0, fill_rest_but_one_kelly),
        (36.0, note("One Kelly hemostat is missing.")),
        (39.0, say("I can't find the Kelly hemostat")),
        (47.0, say("can I substitute?")),
        (58.0, say("confirm")),
        (64.0, note("Damage check: a suspicious instrument blocks release until a person inspects it.")),
        (64.5, damage),
        (71.0, say("sign off")),
        (78.0, say("I checked the scissors, it's fine")),
        (84.0, say("sign off")),
        (91.0, say("confirm")),
        (98.0, note("Questions are answered from the instrument files and real manufacturer IFUs, with citations.")),
        (99.0, lambda: c.select(next(t for t in c.mock.tools if t.name == "needle_holder").id)),
        (100.0, say("Can I clean this with saline?")),
        (112.0, say("what is this used for?")),
        (124.0, say("write the work instruction for this tray")),
        (140.0, note("Same agent core, second procedure: lockout/tagout (platform).")),
        (141.0, say("start lockout for work order 7781")),
        (149.0, say("done")),
        (154.0, say("skip the shutdown step")),
        (160.0, say("done")),
        (165.0, say("can I remove someone else's lock?")),
        (178.0, note("End of demo. Records: assembly record, permit record, audit log, work instruction draft.")),
        (183.0, app.quit),
    ]
    for t, fn in steps:
        QTimer.singleShot(int(t * 1000), fn)
    QTimer.singleShot(240_000, app.quit)
    app.exec()
    timer.stop()
    for v in writers.values():
        if v is not None:
            v.release()
    c.shutdown()
    print(f"Saved {OUT / 'demo_laptop.mp4'} and {OUT / 'demo_glasses.mp4'}")
    if c.agent.last_record:
        print("Last record:", c.agent.last_record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
