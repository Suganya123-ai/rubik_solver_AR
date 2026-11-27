"""Surgical Tray Organizer: real-time surgical tray assistant (research prototype).

    python main.py                    # laptop mode, default webcam
    python main.py --mode glasses     # full-screen HUD on the XREAL One Pro
    python main.py --no-camera        # synthetic bench, no webcam needed
    python main.py --source data/captures/<session>/frames   # replay a recording through the model
    python main.py --source bridge    # the XREAL glasses' camera via the Beam Pro app (android_bridge/)
"""
from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv
from PySide6.QtWidgets import QApplication

from app.config import load_instruments, load_settings, load_trays
from app.ui.controller import Controller


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("laptop", "glasses"), default="laptop")
    ap.add_argument("--camera", type=int, default=None, help="webcam index (default from settings.yaml)")
    ap.add_argument("--flip", choices=("none", "horizontal", "vertical", "both"),
                    help="un-mirror the camera picture (default from settings.yaml camera.flip)")
    ap.add_argument("--no-camera", action="store_true", help="use a synthetic bench instead of a webcam")
    ap.add_argument("--source", help="replay a folder of frames or a video file instead of the camera; "
                                     "'bridge' = the glasses' camera through the Beam Pro (android_bridge/)")
    ap.add_argument("--detector", choices=("auto", "yolo", "mock"), help="override detector.type")
    ap.add_argument("--weights", help="override detector.weights")
    ap.add_argument("--serve", action="store_true", help="stream TrayState on ws://<laptop>:8765/state")
    ap.add_argument("--tray", default=None, help="tray id, e.g. oral_surgery")
    ap.add_argument("--scene", choices=("bench", "messy", "correct", "clear"), default="bench",
                    help="initial mock-tool layout")
    args = ap.parse_args()

    load_dotenv()
    settings = load_settings()
    trays, instruments = load_trays(), load_instruments()
    if args.flip:
        settings.setdefault("camera", {})["flip"] = args.flip
    if args.tray:
        settings.setdefault("tray", {})["default"] = args.tray
    if args.detector:
        settings.setdefault("detector", {})["type"] = args.detector
    if args.weights:
        settings.setdefault("detector", {})["weights"] = args.weights

    app = QApplication(sys.argv)
    app.setApplicationName("Surgical Tray Organizer")
    ctrl = Controller(settings, trays, instruments, use_camera=not args.no_camera, camera_index=args.camera,
                      source=args.source, serve=args.serve)
    if ctrl.mock:
        ctrl.scene(args.scene)

    if args.mode == "glasses":
        from app.ui.glasses_window import GlassesWindow
        win = GlassesWindow(ctrl, standalone=True)
        win.show_on_glasses()
    else:
        from app.ui.laptop_window import LaptopWindow
        win = LaptopWindow(ctrl)
        win.show()

    ctrl.start()
    code = app.exec()
    ctrl.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
