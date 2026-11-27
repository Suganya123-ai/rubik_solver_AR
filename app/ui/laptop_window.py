"""Laptop mode: video + HUD on the left, developer/study controls on the right."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QBrush, QColor, QDesktopServices
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPlainTextEdit, QPushButton, QRadioButton, QSplitter, QTabWidget, QTextEdit,
                               QVBoxLayout, QWidget)

from app.logging.study_mode import CONDITIONS
from app.state import CORRECT, EXTRA, MISALIGNED, OFF_TRAY, SPARE, WRONG_ZONE
from app.ui.controller import Controller
from app.ui.glasses_window import GlassesWindow
from app.ui.overlay_painter import DISCLAIMER, HudStyle
from app.ui.video_view import VideoView

STATUS_TEXT = {CORRECT: ("✓ correct", "#3ddc84"), MISALIGNED: ("◐ misaligned", "#ffb020"),
               WRONG_ZONE: ("✗ wrong zone", "#ff4d4d"), EXTRA: ("✗ extra", "#ff4d4d"),
               OFF_TRAY: ("· on bench", "#c7ccd1"), SPARE: ("· not needed", "#9aa0a6")}


class LaptopWindow(QMainWindow):
    def __init__(self, ctrl: Controller):
        super().__init__()
        self.ctrl = ctrl
        self.glasses: GlassesWindow | None = None
        self.setWindowTitle("Surgical Tray Organizer - Laptop  (" + DISCLAIMER + ")")
        self.resize(1500, 860)

        self.view = VideoView(ctrl, HudStyle(glasses=False))
        side = QWidget()
        side_l = QVBoxLayout(side)
        tabs = QTabWidget()
        tabs.addTab(self._copilot_tab(), "Copilot")
        tabs.addTab(self._setup_tab(), "Setup")
        tabs.addTab(self._status_tab(), "Status")
        tabs.addTab(self._json_tab(), "TrayState JSON")
        tabs.addTab(self._study_tab(), "Study")
        side_l.addWidget(tabs, 3)
        side_l.addWidget(self._ask_box(), 2)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view)
        split.addWidget(side)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1080, 420])
        self.setCentralWidget(split)

        self._panel_timer = QTimer(self, interval=250, timeout=self._refresh_panels)
        self._panel_timer.start()

    # ---- tabs -------------------------------------------------------------------
    def _setup_tab(self) -> QWidget:
        c = self.ctrl
        w = QWidget()
        lay = QVBoxLayout(w)

        tray_box = QGroupBox("Tray")
        f = QFormLayout(tray_box)
        self.tray_combo = QComboBox()
        for tid, t in c.trays.items():
            self.tray_combo.addItem(t.name, tid)
        self.tray_combo.setCurrentIndex(self.tray_combo.findData(c.tray.id))
        self.tray_combo.currentIndexChanged.connect(lambda _: c.set_tray(self.tray_combo.currentData()))
        f.addRow("Tray:", self.tray_combo)
        mode_row = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        for mode, text in (("free", "Check"), ("guided", "Guided setup"), ("fixup", "Fix-up")):
            rb = QRadioButton(text)
            rb.setProperty("mode", mode)
            rb.setChecked(mode == c.pipeline.mode)
            self.mode_group.addButton(rb)
            mode_row.addWidget(rb)
        self.mode_group.buttonClicked.connect(lambda b: c.set_mode(b.property("mode")))
        f.addRow("Mode:", mode_row)
        cal_row = QHBoxLayout()
        cal = QPushButton("Calibrate (click 4 corners)")
        cal.clicked.connect(lambda: (c.start_calibration(), self.view.setFocus()))
        reset = QPushButton("Reset")
        reset.clicked.connect(c.reset_calibration)
        cal_row.addWidget(cal)
        cal_row.addWidget(reset)
        f.addRow("Calibration:", cal_row)
        self.auto_find = QCheckBox("Find tray automatically (no markers)")
        self.auto_find.setChecked(c.pipeline.auto_find)
        self.auto_find.toggled.connect(lambda on: setattr(c.pipeline, "auto_find", on))
        self.find_label = QLabel()
        self.find_label.setStyleSheet("color:#888")
        f.addRow(self.auto_find)
        f.addRow(self.find_label)
        lay.addWidget(tray_box)

        mock_box = QGroupBox("Mock tools (no trained model yet)" if c.mock else "Detector")
        m = QVBoxLayout(mock_box)
        if c.mock is None:
            m.addWidget(QLabel(f"Trained model: {c.settings['detector'].get('weights')}"))
        else:
            scenes = QHBoxLayout()
            for kind, text in (("bench", "Kit on bench"), ("messy", "Messy tray"),
                               ("correct", "Fill correctly"), ("clear", "Clear")):
                b = QPushButton(text)
                b.clicked.connect(lambda _=False, k=kind: c.scene(k))
                scenes.addWidget(b)
            m.addLayout(scenes)
            add_row = QHBoxLayout()
            self.inst_combo = QComboBox()
            for iid, inst in sorted(c.instruments.items(), key=lambda kv: kv[1].name):
                self.inst_combo.addItem(inst.name, iid)
            add = QPushButton("Add")
            add.clicked.connect(lambda: c.add_mock_tool(self.inst_combo.currentData()))
            rm = QPushButton("Remove selected")
            rm.clicked.connect(c.remove_selected)
            dmg = QPushButton("Damage (X)")
            dmg.setToolTip("Demo: mark the selected tool as damaged (bent tip), or clear it")
            dmg.clicked.connect(lambda: c.toggle_damage())
            add_row.addWidget(self.inst_combo, 1)
            add_row.addWidget(add)
            add_row.addWidget(rm)
            add_row.addWidget(dmg)
            m.addLayout(add_row)
            help_ = QLabel("Drag a tool to move it · scroll to rotate (Shift = fine) · "
                           "right-click flips it · Delete removes · X marks damaged · C closes the ratchet · click selects \"this tool\"")
            help_.setWordWrap(True)
            help_.setStyleSheet("color: #888;")
            m.addWidget(help_)
        lay.addWidget(mock_box)

        out_box = QGroupBox("Output")
        o = QVBoxLayout(out_box)
        gbtn = QPushButton("Open glasses view (XREAL One Pro)")
        gbtn.clicked.connect(self.open_glasses)
        o.addWidget(gbtn)
        self.consent = QCheckBox("Technician consents to recording for training data")
        self.rec = QCheckBox("● Record this session for training (frames, faces blurred)")
        self.rec.setEnabled(False)
        self.consent.toggled.connect(lambda on: (self.rec.setEnabled(on), on or self.rec.setChecked(False)))
        self.rec.toggled.connect(lambda on: c.toggle_recording(on))
        o.addWidget(self.consent)
        o.addWidget(self.rec)
        speak = QCheckBox("Speak step instructions (text-to-speech)")
        speak.setEnabled(c.speaker.available)
        speak.toggled.connect(lambda on: setattr(c.speaker, "enabled", on))
        o.addWidget(speak)
        lay.addWidget(out_box)
        lay.addStretch(1)
        return w

    def _copilot_tab(self) -> QWidget:
        c = self.ctrl
        w = QWidget()
        lay = QVBoxLayout(w)
        f = QFormLayout()
        self.tech = QLineEdit(c.agent.technician)
        self.tech.textChanged.connect(lambda t: setattr(c.agent, "technician", t.strip() or "technician"))
        f.addRow("Technician:", self.tech)
        row = QHBoxLayout()
        self.case_combo = QComboBox()
        for cid, case in c.agent.planner.cases.items():
            self.case_combo.addItem(f"{cid}  {case.procedure} ({case.room} {case.start})", cid)
        start = QPushButton("Start")
        start.clicked.connect(lambda: self._send(f"start tray for case {self.case_combo.currentData()}"))
        row.addWidget(self.case_combo, 1)
        row.addWidget(start)
        f.addRow("Case:", row)
        wrow = QHBoxLayout()
        self.wo_combo = QComboBox()
        for wid, wo in c.agent.work_orders.items():
            self.wo_combo.addItem(f"{wid}  {wo.title}", wid)
        wstart = QPushButton("Start")
        wstart.clicked.connect(lambda: self._send(f"start work order {self.wo_combo.currentData()}"))
        wrow.addWidget(self.wo_combo, 1)
        wrow.addWidget(wstart)
        f.addRow("Work order:", wrow)
        lay.addLayout(f)
        self.stage_label = QLabel()
        self.stage_label.setWordWrap(True)
        self.stage_label.setTextFormat(Qt.RichText)
        lay.addWidget(self.stage_label)
        prow = QHBoxLayout()
        self.confirm_btn = QPushButton("Confirm")
        self.confirm_btn.clicked.connect(lambda: self._send("confirm"))
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(lambda: self._send("cancel"))
        signoff = QPushButton("Sign off / release")
        signoff.clicked.connect(lambda: self._send("sign off"))
        for b in (self.confirm_btn, self.cancel_btn, signoff):
            prow.addWidget(b)
        lay.addLayout(prow)
        lay.addWidget(QLabel("Exceptions · alerts · notifications (mock)"))
        self.agent_log = QListWidget()
        lay.addWidget(self.agent_log, 1)
        rrow = QHBoxLayout()
        rec = QPushButton("Open last record")
        rec.clicked.connect(self._open_record)
        draft = QPushButton("Draft work instruction")
        draft.setToolTip("Knowledge capture: write a work instruction from what was done in this job")
        draft.clicked.connect(lambda: self._send("write the work instruction"))
        rrow.addWidget(rec)
        rrow.addWidget(draft)
        lay.addLayout(rrow)
        c.agent_alert.connect(lambda t: self._agent_item(f"⚠ {t}", "#ffb020"))
        return w

    def _send(self, text: str) -> None:
        self._q = text
        self.answer.setPlainText(f"Q: {text}\n\n…")
        self.ctrl.command(text)

    def _agent_item(self, text: str, color: str) -> None:
        it = QListWidgetItem(text)
        it.setForeground(QBrush(QColor(color)))
        self.agent_log.insertItem(0, it)

    def _open_record(self) -> None:
        path = self.ctrl.agent.last_record
        if path is None:
            QMessageBox.information(self, "Assembly record", "No tray released yet in this session.")
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path / "record.md")))

    def _status_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextFormat(Qt.RichText)
        lay.addWidget(self.summary_label)
        self.tool_list = QListWidget()
        self.tool_list.itemClicked.connect(lambda it: self.ctrl.select(it.data(Qt.UserRole)))
        lay.addWidget(self.tool_list, 1)
        guess_row = QHBoxLayout()
        self.guess_label = QLabel()
        self.guess_label.setWordWrap(True)
        self.use_guess = QPushButton("Use this tray")
        self.use_guess.clicked.connect(self._use_guess)
        guess_row.addWidget(self.guess_label, 1)
        guess_row.addWidget(self.use_guess)
        lay.addLayout(guess_row)
        return w

    def _json_tab(self) -> QWidget:
        self.json_view = QPlainTextEdit(readOnly=True)
        self.json_view.setStyleSheet("font-family: Menlo, monospace; font-size: 11px;")
        return self.json_view

    def _study_tab(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.participant = QLineEdit(placeholderText="e.g. P07")
        f.addRow("Participant ID:", self.participant)
        self.condition = QComboBox()
        for key, text in CONDITIONS.items():
            self.condition.addItem(text, key)
        self.condition.setCurrentIndex(2)
        f.addRow("Condition:", self.condition)
        self.study_btn = QPushButton("Start trial")
        self.study_btn.clicked.connect(self._toggle_study)
        f.addRow(self.study_btn)
        check = QPushButton("Station check (condition B) · K")
        check.setToolTip("A fixed verification station: lists missing / wrong items, no guidance")
        check.clicked.connect(self.ctrl.station_check)
        f.addRow(check)
        export = QPushButton("Export events CSV")
        export.clicked.connect(self._export)
        f.addRow(export)
        self.study_label = QLabel(f"Session log: {self.ctrl.logger.path.name}")
        self.study_label.setWordWrap(True)
        f.addRow(self.study_label)
        return w

    def _ask_box(self) -> QWidget:
        box = QGroupBox(f"Copilot: ask or command  ·  {self.ctrl.llm.name}")
        lay = QVBoxLayout(box)
        self.focus_label = QLabel()
        self.focus_label.setStyleSheet("color: #888;")
        lay.addWidget(self.focus_label)
        row = QHBoxLayout()
        self.question = QLineEdit(placeholderText="start tray for case 4471 · I can't find the Kelly · "
                                                  "can I substitute? · what is this used for? · sign off")
        self.question.returnPressed.connect(self._ask)
        btn = QPushButton("Ask")
        btn.clicked.connect(self._ask)
        talk = QPushButton("🎤 Hold to talk (F2)")
        talk.pressed.connect(self.ctrl.talk_start)
        talk.released.connect(self.ctrl.talk_stop)
        talk.setEnabled(self.ctrl.voice.available)
        row.addWidget(self.question, 1)
        row.addWidget(btn)
        row.addWidget(talk)
        lay.addLayout(row)
        self.answer = QTextEdit(readOnly=True)
        lay.addWidget(self.answer, 1)
        self.ctrl.answer_partial.connect(self._show_answer)
        self.ctrl.agent_reply.connect(self._show_reply)
        self.ctrl.heard.connect(lambda t: (setattr(self, "_q", f"🎤 {t}"), self.answer.setPlainText(f"Q: 🎤 {t}\n\n…")))
        self.ctrl.answer_ready.connect(self._show_answer)
        return box

    # ---- actions ------------------------------------------------------------------
    def open_glasses(self) -> None:
        if self.glasses is None:
            self.glasses = GlassesWindow(self.ctrl)
        self.glasses.show_on_glasses()
        self.glasses.raise_()

    def _ask(self) -> None:
        q = self.question.text().strip()
        if q:
            self._q = q
            self.answer.setPlainText(f"Q: {q}\n\n…")
            self.ctrl.command(q)
            self.question.clear()

    def _show_reply(self, reply) -> None:
        cites = f"\n\nSources: {', '.join(reply.citations)}" if reply.citations else ""
        self._show_answer(reply.text + cites)
        if reply.tool in ("lookup_inventory", "confirm", "sign_off", "start_case", "start_work_order",
                          "damaged", "inspected_ok", "draft_instruction"):
            self._agent_item(reply.text, "#3ec5ff")
        if reply.tool == "draft_instruction" and self.ctrl.agent.last_instruction:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.ctrl.agent.last_instruction)))

    def _show_answer(self, text: str) -> None:
        self.answer.setPlainText(f"Q: {getattr(self, '_q', '')}\n\n{text}")

    def _use_guess(self) -> None:
        st = self.ctrl.state
        if st and st.tray_guess:
            self.tray_combo.setCurrentIndex(self.tray_combo.findData(st.tray_guess["tray_id"]))

    def _toggle_study(self) -> None:
        s, c = self.ctrl.study, self.ctrl
        if not s.running:
            pid = self.participant.text().strip() or "anon"
            s.start(pid, self.condition.currentData(), c.tray.id)
            self.study_btn.setText("Stop trial")
            self.participant.setEnabled(False)
            self.condition.setEnabled(False)
        else:
            row = s.stop(c.state) if c.state else {}
            self.study_btn.setText("Start trial")
            self.participant.setEnabled(True)
            self.condition.setEnabled(True)
            self.study_label.setText(
                f"Trial saved to study_summary.csv: {row.get('duration_s')} s, completed={row.get('completed')}, "
                f"corrections={row.get('corrections')}, questions={row.get('questions_asked')}")

    def _export(self) -> None:
        path = self.ctrl.study.export_events_csv()
        QMessageBox.information(self, "Export", f"Saved {path}" if path else "No events yet.")

    # ---- refresh ------------------------------------------------------------------
    def _refresh_panels(self) -> None:
        a = self.ctrl.agent
        if self.tray_combo.currentData() != self.ctrl.tray.id:  # the Copilot may switch trays
            self.tray_combo.blockSignals(True)
            self.tray_combo.setCurrentIndex(self.tray_combo.findData(self.ctrl.tray.id))
            self.tray_combo.blockSignals(False)
        exc = "".join(f"<br>• {e['kind']}: {e['detail']}" for e in a.exceptions)
        self.stage_label.setText(f"<b>{self.ctrl.case_line() or 'No case loaded'}</b>{exc}"
                                 + (f"<br><span style='color:#ffb020'>Waiting for you: {a.pending.prompt}</span>"
                                    if a.pending else ""))
        self.confirm_btn.setEnabled(a.pending is not None)
        pl = self.ctrl.pipeline
        self.find_label.setText("" if not pl.auto_find else
                                "Tray found ✓" if pl.finder.found else "Looking for the tray…")
        self.cancel_btn.setEnabled(a.pending is not None)
        st = self.ctrl.state
        if st is None:
            return
        for b in self.mode_group.buttons():
            if b.property("mode") == st.mode and not b.isChecked():
                b.setChecked(True)
        s = st.summary
        missing = ", ".join(st.missing_tools) or "none"
        extra = ", ".join(st.extra_tools) or "none"
        done = " - <span style='color:#3ddc84'>COMPLETE</span>" if st.complete else ""
        self.summary_label.setText(
            f"<b>{st.tray_name}</b> - {st.progress[0]}/{st.progress[1]} slots correct{done}<br>"
            f"Wrong zone: {s['misplaced']} · Misaligned: {s['misaligned']}<br>"
            f"<span style='color:#ff4d4d'>Missing:</span> {missing}<br>"
            f"<span style='color:#ff4d4d'>Extra:</span> {extra}")
        sel = self.ctrl.selected_id
        self.tool_list.clear()
        for t in sorted(st.tools, key=lambda t: (t.placement_status == CORRECT, t.id)):
            text, color = STATUS_TEXT.get(t.placement_status, (t.placement_status, "#fff"))
            where = f"{t.current_zone or 'bench'} → {t.target_slot or '-'}"
            it = QListWidgetItem(f"#{t.id} {t.display_name}   {text}   ({where})  {t.hint}")
            it.setForeground(QBrush(QColor(color)))
            it.setData(Qt.UserRole, t.id)
            self.tool_list.addItem(it)
            if t.id == sel:
                it.setSelected(True)
        g = st.tray_guess
        if g:
            self.guess_label.setText(f"Contents suggest: <b>{g['tray_name']}</b> ({g['confidence']:.0%})"
                                     if g["enough_evidence"] else "Tray ID: not enough instruments on the tray yet")
            self.use_guess.setEnabled(g["enough_evidence"] and g["tray_id"] != st.tray_id)
        if self.json_view.isVisible():
            self.json_view.setPlainText(json.dumps(st.to_dict(), indent=2, default=str))
        focus = self.ctrl.pipeline.focus_tool(st, sel)
        ft = st.tool(focus)
        self.focus_label.setText(f'"This tool" = #{ft.id} {ft.display_name}'
                                 f"{' (selected)' if focus == sel else ' (closest to centre)'}" if ft
                                 else '"This tool": none in view')
        if self.ctrl.study.running:
            self.study_label.setText(self.ctrl.recording_label())

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_F2 and not e.isAutoRepeat():
            self.ctrl.talk_start()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e) -> None:
        if e.key() == Qt.Key_F2 and not e.isAutoRepeat():
            self.ctrl.talk_stop()
        else:
            super().keyReleaseEvent(e)

    def closeEvent(self, e) -> None:
        if self.glasses:
            self.glasses.close()
        super().closeEvent(e)
