"""Review and correct auto-labels, fast.

    python -m training.review

Keys:  SPACE/Enter accept frame + next   ·  ←/→ previous/next   ·  R reject frame (not used)
       click an outline to select it     ·  1-9 set its class (numbers shown in the class list)
       Delete remove the selected outline  ·  drag with Shift (or B, then drag) to add an outline in a box
       U jump to the next frame not yet reviewed
"""
from __future__ import annotations

import sys

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from app.config import load_instruments, load_trays
from app.ui.overlay_painter import frame_transform
from training.autolabel import UNKNOWN
from training.common import SessionMeta, frames, load_label, mask_to_poly, save_label, sessions


def _color(name: str) -> QColor:
    if name == UNKNOWN:
        return QColor("#ff4d4d")
    h = (hash(name) % 360 + 360) % 360
    return QColor.fromHsv(h, 200, 255)


def grabcut_box(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> list[list[float]] | None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(min(x1, x2), 0), max(min(y1, y2), 0), min(max(x1, x2), w - 1), min(max(y1, y2), h - 1)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, (x1, y1, x2 - x1, y2 - y1), bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n < 2:
        return None
    return mask_to_poly(lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


_SAM = None


def segment_box(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> list[list[float]] | None:
    """Outline of the instrument inside a box: MobileSAM (sharp on thin tips and rings), else GrabCut."""
    global _SAM
    try:
        from ultralytics import SAM

        from app.device import best_device
        if _SAM is None:
            _SAM = SAM("mobile_sam.pt")
        box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        r = _SAM(img, bboxes=[box], device=best_device(), verbose=False)[0]
        if r.masks is not None:
            return mask_to_poly(r.masks.data[0].cpu().numpy() > 0.5)
    except Exception:  # noqa: BLE001 - no ultralytics / weights: fall back
        pass
    return grabcut_box(img, x1, y1, x2, y2)


class Canvas(QWidget):
    def __init__(self, win: "ReviewWindow"):
        super().__init__()
        self.win = win
        self.setMinimumSize(800, 450)
        self.setFocusPolicy(Qt.StrongFocus)
        self.box_mode = False
        self._drag: tuple[QPointF, QPointF] | None = None

    def _tr(self):
        h, w = self.win.img.shape[:2]
        return frame_transform(w, h, self.width(), self.height())

    def _to_img(self, pos: QPointF) -> tuple[float, float]:
        inv, _ = self._tr().inverted()
        q = inv.map(pos)
        return q.x(), q.y()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(20, 20, 20))
        if self.win.img is None:
            return
        tr = self._tr()
        rgb = cv2.cvtColor(self.win.img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        p.setTransform(tr)
        p.drawImage(0, 0, QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888))
        p.resetTransform()
        p.setRenderHint(QPainter.Antialiasing)
        for i, inst in enumerate(self.win.label["instances"]):
            col = _color(inst["cls"])
            poly = QPolygonF([tr.map(QPointF(x, y)) for x, y in inst["poly"]])
            sel = i == self.win.selected
            fill = QColor(col)
            fill.setAlpha(110 if sel else 55)
            p.setBrush(fill)
            p.setPen(QPen(QColor("white") if sel else col, 3 if sel else 1.5))
            p.drawPolygon(poly)
            r = poly.boundingRect()
            text = self.win.short(inst["cls"])
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            tw = p.fontMetrics().horizontalAdvance(text) + 8
            p.drawRect(QRectF(r.left(), r.top() - 18, tw, 17))
            p.setPen(col)
            p.drawText(QPointF(r.left() + 4, r.top() - 5), text)
        if self._drag:
            p.setPen(QPen(QColor("#3ec5ff"), 2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(self._drag[0], self._drag[1]).normalized())
        status = self.win.label.get("status", "auto")
        p.setPen(QColor("#3ddc84") if status == "reviewed" else QColor("#ff4d4d") if status == "rejected"
                 else QColor("#ffb020"))
        p.drawText(QPointF(10, 20), status.upper() + ("   [box mode: drag a box]" if self.box_mode else ""))
        p.end()

    def mousePressEvent(self, e) -> None:
        if self.win.img is None:
            return
        if self.box_mode or e.modifiers() & Qt.ShiftModifier:
            self._drag = (e.position(), e.position())
            return
        x, y = self._to_img(e.position())
        hits = [(cv2.contourArea(np.array(inst["poly"], np.float32)), i)
                for i, inst in enumerate(self.win.label["instances"])
                if cv2.pointPolygonTest(np.array(inst["poly"], np.float32), (x, y), False) >= 0]
        self.win.selected = min(hits)[1] if hits else None
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if self._drag:
            self._drag = (self._drag[0], e.position())
            self.update()

    def mouseReleaseEvent(self, e) -> None:
        if not self._drag:
            return
        (x1, y1), (x2, y2) = self._to_img(self._drag[0]), self._to_img(e.position())
        self._drag, self.box_mode = None, False
        poly = segment_box(self.win.img, int(x1), int(y1), int(x2), int(y2))
        if poly:
            self.win.label["instances"].append({"cls": self.win.default_class(), "poly": poly, "src": "human"})
            self.win.selected = len(self.win.label["instances"]) - 1
            self.win.dirty = True
        self.update()

    def keyPressEvent(self, e) -> None:
        self.win.handle_key(e)


class ReviewWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Label review")
        self.resize(1500, 900)
        self.instruments = load_instruments()
        self.trays = load_trays()
        self.img: np.ndarray | None = None
        self.label: dict = {"instances": []}
        self.selected: int | None = None
        self.dirty = False
        self.paths = []
        self.idx = 0

        self.canvas = Canvas(self)
        side = QWidget()
        sl = QVBoxLayout(side)
        self.session_box = QComboBox()
        self.session_box.currentIndexChanged.connect(self.load_session)
        sl.addWidget(QLabel("Session"))
        sl.addWidget(self.session_box)
        self.info = QLabel()
        self.info.setWordWrap(True)
        sl.addWidget(self.info)
        sl.addWidget(QLabel("Class (click, or press its number)"))
        self.class_list = QListWidget()
        self.class_list.itemClicked.connect(lambda it: self.set_class(it.data(Qt.UserRole)))
        sl.addWidget(self.class_list, 1)
        for text, fn in (("Accept + next  [Space]", self.accept), ("Reject frame  [R]", self.reject),
                         ("Add outline by box  [B]", self.box_mode), ("Next unreviewed  [U]", self.next_unreviewed),
                         ("Accept ALL remaining in this session", self.accept_all)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            sl.addWidget(b)
        help_ = QLabel(__doc__.split("Keys:")[1])
        help_.setStyleSheet("color:#888; font-size:11px")
        help_.setWordWrap(True)
        sl.addWidget(help_)
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.addWidget(self.canvas, 4)
        lay.addWidget(side, 1)
        self.setCentralWidget(w)

        for m in sessions():
            if m.kind != "empty":
                self.session_box.addItem(f"{m.session}  ({len(frames(m.session))} frames)", m.session)
        if self.session_box.count() == 0:
            self.info.setText("No sessions yet. Record with: python -m training.capture")

    # ---- data ---------------------------------------------------------------------
    def short(self, cls: str) -> str:
        return self.instruments[cls].name if cls in self.instruments else cls

    def load_session(self) -> None:
        self.save_if_dirty()
        self.meta = SessionMeta.load(self.session_box.currentData())
        self.paths = frames(self.meta.session)
        # the session's own classes first (numbered), then everything else
        first = list(self.meta.classes)
        if self.meta.tray in self.trays:
            first += [n for n in sorted(self.trays[self.meta.tray].count_sheet) if n not in first]
        rest = [n for n in sorted(self.instruments) if n not in first]
        self.class_list.clear()
        for i, n in enumerate(first + rest + [UNKNOWN]):
            it = QListWidgetItem(f"{i + 1}  {self.short(n)}" if i < 9 else f"    {self.short(n)}")
            it.setData(Qt.UserRole, n)
            it.setForeground(_color(n))
            self.class_list.addItem(it)
        self.idx = 0
        self.next_unreviewed(from_start=True)

    def show_frame(self, i: int) -> None:
        self.save_if_dirty()
        if not self.paths:
            return
        self.idx = max(0, min(i, len(self.paths) - 1))
        self.img = cv2.imread(str(self.paths[self.idx]))
        self.label = load_label(self.meta.session, self.paths[self.idx]) or {"status": "auto", "instances": []}
        self.selected = None
        self.dirty = False
        self.update_info()
        self.canvas.update()
        self.canvas.setFocus()

    def update_info(self) -> None:
        labels = [load_label(self.meta.session, p) or {} for p in self.paths]
        reviewed = sum(lb.get("status") == "reviewed" for lb in labels)
        rejected = sum(lb.get("status") == "rejected" for lb in labels)
        unknown = sum(i["cls"] == UNKNOWN for i in self.label["instances"])
        self.info.setText(f"<b>{self.meta.kind}</b> · {self.meta.lighting}<br>Frame {self.idx + 1}/{len(self.paths)}"
                          f"<br>Reviewed {reviewed} · rejected {rejected} · left {len(self.paths) - reviewed - rejected}"
                          + (f"<br><span style='color:#ff4d4d'>{unknown} outline(s) still 'unknown'</span>"
                             if unknown else ""))

    def save_if_dirty(self) -> None:
        if self.dirty and self.paths:
            save_label(self.meta.session, self.paths[self.idx], self.label)
            self.dirty = False

    def default_class(self) -> str:
        it = self.class_list.currentItem()
        if it:
            return it.data(Qt.UserRole)
        return self.meta.classes[0] if self.meta.classes else UNKNOWN

    # ---- actions -------------------------------------------------------------------
    def set_class(self, cls: str) -> None:
        if self.selected is not None:
            self.label["instances"][self.selected]["cls"] = cls
            self.label["instances"][self.selected]["src"] = "human"
            self.dirty = True
            self.update_info()
            self.canvas.update()

    def accept(self) -> None:
        if any(i["cls"] == UNKNOWN for i in self.label["instances"]):
            QMessageBox.warning(self, "Unknown class", "Give every outline a class (or delete it) first.")
            return
        self.label["status"] = "reviewed"
        self.dirty = True
        self.show_frame(self.idx + 1)

    def reject(self) -> None:
        self.label["status"] = "rejected"
        self.dirty = True
        self.show_frame(self.idx + 1)

    def box_mode(self) -> None:
        self.canvas.box_mode = True
        self.canvas.update()
        self.canvas.setFocus()

    def next_unreviewed(self, from_start: bool = False) -> None:
        self.save_if_dirty()
        start = 0 if from_start else self.idx + 1
        for i in list(range(start, len(self.paths))) + list(range(0, start)):
            lb = load_label(self.meta.session, self.paths[i])
            if not lb or lb.get("status") == "auto":
                self.show_frame(i)
                return
        self.show_frame(0 if from_start else self.idx)

    def accept_all(self) -> None:
        self.save_if_dirty()
        left = [p for p in self.paths if (load_label(self.meta.session, p) or {}).get("status") in (None, "auto")]
        bad = [p for p in left if not load_label(self.meta.session, p)
               or any(i["cls"] == UNKNOWN for i in load_label(self.meta.session, p)["instances"])]
        if bad:
            QMessageBox.warning(self, "Not possible", f"{len(bad)} frames have no labels or 'unknown' outlines.")
            return
        if QMessageBox.question(self, "Accept all",
                                f"Mark {len(left)} unreviewed frames as reviewed without looking at them?\n"
                                "Only do this for single-type sessions whose outlines you spot-checked.") \
                != QMessageBox.Yes:
            return
        for p in left:
            lb = load_label(self.meta.session, p)
            lb["status"] = "reviewed"
            lb["bulk"] = True
            save_label(self.meta.session, p, lb)
        self.show_frame(self.idx)

    def handle_key(self, e) -> None:
        k = e.key()
        if k in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.accept()
        elif k in (Qt.Key_Right, Qt.Key_D):
            self.show_frame(self.idx + 1)
        elif k in (Qt.Key_Left, Qt.Key_A):
            self.show_frame(self.idx - 1)
        elif k == Qt.Key_R:
            self.reject()
        elif k == Qt.Key_U:
            self.next_unreviewed()
        elif k == Qt.Key_B:
            self.box_mode()
        elif k in (Qt.Key_Delete, Qt.Key_Backspace) and self.selected is not None:
            self.label["instances"].pop(self.selected)
            self.selected, self.dirty = None, True
            self.update_info()
            self.canvas.update()
        elif Qt.Key_1 <= k <= Qt.Key_9:
            i = k - Qt.Key_1
            if i < self.class_list.count():
                self.set_class(self.class_list.item(i).data(Qt.UserRole))

    def closeEvent(self, e) -> None:
        self.save_if_dirty()
        super().closeEvent(e)


def main() -> int:
    app = QApplication(sys.argv)
    w = ReviewWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
