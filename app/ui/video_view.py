"""Camera image + HUD overlay. Mouse: drag mock tools, scroll to rotate,
right-click to flip, click to select ("this tool"), and calibration clicks."""
from __future__ import annotations

import time

import cv2
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QWidget

from app.ui.controller import Controller
from app.ui.overlay_painter import HudContext, HudStyle, frame_transform, paint_hud


class VideoView(QWidget):
    def __init__(self, ctrl: Controller, style: HudStyle, parent=None):
        super().__init__(parent)
        self.ctrl, self.style = ctrl, style
        self.show_camera = True
        self.camera_dim = 1.0
        self._drag: tuple[int, float, float] | None = None  # tool id, offset mm
        self.setMouseTracking(False)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(480, 270)
        ctrl.updated.connect(self.update)

    def _transform(self):
        fw, fh = self.ctrl.pipeline.layout.frame_size
        return frame_transform(fw, fh, self.width(), self.height())

    def _to_frame(self, pos: QPointF) -> tuple[float, float]:
        inv, _ = self._transform().inverted()
        q = inv.map(pos)
        return q.x(), q.y()

    # ---- painting ---------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        tr = self._transform()
        frame = self.ctrl.frame
        if frame is not None and self.show_camera:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
            p.setTransform(tr)
            p.drawImage(0, 0, img)
            if self.camera_dim < 1:
                p.fillRect(QRectF(0, 0, w, h), QColor(0, 0, 0, int(255 * (1 - self.camera_dim))))
            p.resetTransform()
        c = self.ctrl
        if c.blind:  # study condition A/B: nothing that guides
            self._paint_blind(p)
            p.end()
            return
        ctx = HudContext(state=c.state, layout=c.pipeline.layout, tray=c.tray, instruments=c.instruments,
                         transform=tr, rect=QRectF(self.rect()), style=self.style, now=time.monotonic(),
                         selected_id=c.selected_id, fps=c.fps, recording=c.recording_label(),
                         calibration_points=c.calibration_points, notice=c.notice,
                         answer=c.last_answer if self.style.glasses else "", case_line=c.case_line(),
                         pending=c.agent.pending.prompt if c.agent.pending else "", alert=c.alert_text,
                         voice=c.voice_status,
                         procedure_step=c.agent.runner.step_text() if c.agent.runner else "")
        paint_hud(p, ctx)
        p.end()

    def _paint_blind(self, p: QPainter) -> None:
        """Study condition A or B: recording line only, plus the station check (B) right after it is asked for."""
        c, tr = self.ctrl, self.ctrl.study.trial
        k = max(self.height() / 720, 0.75)
        p.setRenderHint(QPainter.Antialiasing)
        f = QFont()
        f.setPixelSize(int(15 * k))
        p.setFont(f)
        top = QRectF(16 * k, 8 * k, self.width() - 32 * k, 30 * k)
        p.setPen(QColor(255, 90, 90))
        p.drawText(top, Qt.AlignRight | Qt.AlignVCenter, f"● {c.recording_label()}")
        p.setPen(QColor(230, 230, 230))
        what = "paper count sheet" if tr.condition == "A" else "station check on request (K)"
        p.drawText(top, Qt.AlignLeft | Qt.AlignVCenter, f"Condition {tr.condition} · {what} · no guidance shown")
        if not c.check_lines:
            return
        lines = c.check_lines
        good = len(lines) == 2 and lines[1].startswith(("All instruments", "No problems"))
        accent = QColor(80, 220, 120) if good else QColor(255, 190, 60)
        head, body = QFont(), QFont()
        head.setPixelSize(int(26 * k))
        head.setBold(True)
        body.setPixelSize(int(21 * k))
        w = min(self.width() - 40 * k, 960 * k)
        inner = int(w - 56 * k)
        heights = []
        for i, line in enumerate(lines):
            p.setFont(head if i == 0 else body)
            heights.append(p.fontMetrics().boundingRect(QRect(0, 0, inner, 10000), Qt.TextWordWrap, line).height()
                           + 10 * k)
        box = QRectF((self.width() - w) / 2, (self.height() - sum(heights) - 40 * k) / 2, w, sum(heights) + 40 * k)
        p.setPen(QPen(accent, 3 * k))
        p.setBrush(QColor(12, 16, 24, 230))
        p.drawRoundedRect(box, 14 * k, 14 * k)
        y = box.top() + 20 * k
        for i, (line, h) in enumerate(zip(lines, heights)):
            p.setFont(head if i == 0 else body)
            p.setPen(accent if i == 0 else QColor(238, 238, 238))
            p.drawText(QRectF(box.left() + 28 * k, y, inner, h), Qt.AlignLeft | Qt.AlignVCenter | Qt.TextWordWrap, line)
            y += h

    # ---- mouse ------------------------------------------------------------------
    def mousePressEvent(self, e: QMouseEvent) -> None:
        x, y = self._to_frame(e.position())
        c = self.ctrl
        if c.calibration_points is not None:
            if e.button() == Qt.LeftButton:
                c.add_calibration_point(x, y)
            return
        hit = c.mock.hit_test(x, y) if c.mock else None
        c.select(hit)
        if hit is None or not c.mock:
            return
        tool = c.mock.get(hit)
        c.mock.bring_to_front(hit)
        if e.button() == Qt.RightButton:
            tool.angle = (tool.angle + 180) % 360
            return
        mx, my = c.pipeline.layout.px_to_mm([(x, y)])[0]
        self._drag = (hit, tool.x - mx, tool.y - my)
        c.mock.held_id = hit

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        c = self.ctrl
        if self._drag is None or not c.mock:
            return
        tid, ox, oy = self._drag
        tool = c.mock.get(tid)
        if tool is None:
            return
        mx, my = c.pipeline.layout.px_to_mm([self._to_frame(e.position())])[0]
        tool.x, tool.y = float(mx + ox), float(my + oy)

    def mouseReleaseEvent(self, _e: QMouseEvent) -> None:
        self._drag = None
        if self.ctrl.mock:
            self.ctrl.mock.held_id = None

    def wheelEvent(self, e: QWheelEvent) -> None:
        c = self.ctrl
        if not c.mock:
            return
        x, y = self._to_frame(e.position())
        tid = c.mock.hit_test(x, y) or c.selected_id
        tool = c.mock.get(tid) if tid else None
        if tool is None:
            return
        step = 2 if e.modifiers() & Qt.ShiftModifier else 10
        tool.angle = (tool.angle + (step if e.angleDelta().y() > 0 else -step)) % 360
        e.accept()

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.ctrl.remove_selected()
        elif e.key() == Qt.Key_X:
            self.ctrl.toggle_damage()
        elif e.key() == Qt.Key_C:
            self.ctrl.toggle_closed()
        elif e.key() == Qt.Key_K:
            self.ctrl.station_check()
        elif e.key() == Qt.Key_T:  # search for the tray mat afresh (after moving the camera)
            self.ctrl.pipeline.search_tray_afresh()
        elif e.key() == Qt.Key_Escape and self.ctrl.calibration_points is not None:
            self.ctrl.cancel_calibration()
        else:
            super().keyPressEvent(e)
