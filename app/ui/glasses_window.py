"""Glasses mode for the XREAL One Pro: full-screen on the glasses display,
black background (black = transparent on the see-through lenses), large HUD.

Keys: hold SPACE to talk · V camera on/off · G guided · F fix-up · N check mode · B kit on bench (mock)
      K station check (study condition B) · T find the tray mat afresh
      F11 full-screen · Esc close
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QVBoxLayout, QWidget

from app.ui.controller import Controller
from app.ui.overlay_painter import HudStyle
from app.ui.video_view import VideoView


class GlassesWindow(QWidget):
    def __init__(self, ctrl: Controller, standalone: bool = False):
        super().__init__()
        self.ctrl, self.standalone = ctrl, standalone
        self.setWindowTitle("Surgical Tray Organizer - Glasses")
        self.setStyleSheet("background: black;")
        g = ctrl.settings.get("glasses", {})
        self.view = VideoView(ctrl, HudStyle(glasses=True))
        self.view.show_camera = bool(g.get("show_camera", True))
        self.view.camera_dim = float(g.get("camera_dim", 0.45))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)
        # keep the pulse animation running even if frames stall
        self._timer = QTimer(self, interval=100, timeout=self.view.update)
        self._timer.start()

    def show_on_glasses(self) -> None:
        screens = QGuiApplication.screens()
        primary = QGuiApplication.primaryScreen()
        others = [s for s in screens if s is not primary]
        if others:  # the XREAL One Pro shows up as an external monitor
            screen = others[0]
            self.setScreen(screen)
            self.setGeometry(screen.geometry())
            self.showFullScreen()
        else:
            self.resize(1280, 720)
            self.show()

    def keyReleaseEvent(self, e) -> None:
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.ctrl.talk_stop()

    def keyPressEvent(self, e) -> None:
        key = e.key()
        if key == Qt.Key_Space:
            if not e.isAutoRepeat():
                self.ctrl.talk_start()
        elif key == Qt.Key_Escape:
            if self.ctrl.calibration_points is not None:
                self.ctrl.cancel_calibration()
            elif self.isFullScreen() and not self.standalone:
                self.close()
            elif self.isFullScreen():
                self.showNormal()
            else:
                self.close()
        elif key == Qt.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif key == Qt.Key_V:
            self.view.show_camera = not self.view.show_camera
        elif key == Qt.Key_G:
            self.ctrl.set_mode("guided")
        elif key == Qt.Key_F:
            self.ctrl.set_mode("fixup")
        elif key == Qt.Key_N:
            self.ctrl.set_mode("free")
        elif key == Qt.Key_B:
            self.ctrl.scene("bench")
        else:
            self.view.keyPressEvent(e)
