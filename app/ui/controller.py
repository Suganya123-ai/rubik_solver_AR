"""Glue between camera, pipeline, logging, LLM and the windows.

Owns all app state so the laptop and glasses windows stay in sync.
"""
from __future__ import annotations

import threading
import time

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from app.capture import FileSource, FrameGrabber, SyntheticSource, WebcamSource
from app.config import ROOT, InstrumentDef, TrayDef
from app.defects.base import create_defect_checker
from app.detectors.base import create_detector
from app.detectors.mock import MockDetector
from app.llm.base import build_context, create_llm
from app.llm.mock import MockLLM
from app.agent.audit_log import AuditLog
from app.agent.orchestrator import AgentReply, Orchestrator
from app.logging.session_log import EventTracker, SessionLogger
from app.focus import join_say, spoken
from app.logging.study_mode import BLIND_CONDITIONS, StudyMode, station_report
from app.pipeline import Pipeline
from app.state import TrayState
from app.recorder import SessionRecorder
from app.voice.stt import SpeechInput
from app.voice.tts import Speaker

CALIBRATION_FILE = ROOT / "data" / "calibration.json"
ANSWER_SECONDS = 20  # how long an answer stays on the glasses HUD
ALERT_SECONDS = 7  # how long a proactive alert stays on the HUD
CHECK_SECONDS = 12  # how long a station check (study condition B) stays on screen


class InferenceWorker(QThread):
    """Runs the pipeline on the newest camera frame; older frames are dropped, never queued."""
    result = Signal(object, object)  # frame, TrayState

    def __init__(self, pipeline: Pipeline):
        super().__init__()
        self.pipeline = pipeline
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._running = True

    def submit(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
        self._event.set()

    def run(self) -> None:
        while self._running:
            if not self._event.wait(0.2):
                continue
            with self._lock:
                frame, self._frame = self._frame, None
                self._event.clear()
            if frame is not None:
                self.result.emit(frame, self.pipeline.process(frame))

    def stop(self) -> None:
        self._running = False
        self.wait(2000)


class Controller(QObject):
    updated = Signal()
    answer_ready = Signal(str)  # final answer
    answer_partial = Signal(str)  # the answer so far, while it streams in
    _answer_piece = Signal(int, str, bool)  # request id, text so far, done (worker thread -> UI thread)
    agent_reply = Signal(object)  # AgentReply (commands, policy answers)
    agent_alert = Signal(str)  # proactive alert
    _agent_done = Signal(str, object)  # original text, AgentReply (worker thread -> UI thread)
    heard = Signal(str)  # what push-to-talk understood
    _heard = Signal(str)  # (worker thread -> UI thread)

    def __init__(self, settings: dict, trays: dict[str, TrayDef], instruments: dict[str, InstrumentDef],
                 use_camera: bool = True, camera_index: int | None = None, source: str | None = None,
                 serve: bool = False):
        super().__init__()
        self.settings, self.trays, self.instruments = settings, trays, instruments
        self.detector = create_detector(settings, instruments)
        self.mock = self.detector if isinstance(self.detector, MockDetector) else None
        self.pipeline = Pipeline(settings, trays, instruments, self.detector,
                                 create_defect_checker(settings, self.detector))
        self.llm = create_llm(settings)
        log_dir = ROOT / settings.get("logging", {}).get("dir", "data/sessions")
        from app.privacy import apply_retention
        removed = apply_retention([log_dir, ROOT / "data" / "records", ROOT / "data" / "audit"],
                                  settings.get("privacy", {}).get("retention_days", 30))
        self.logger = SessionLogger(log_dir)
        self.tracker = EventTracker(self.logger, settings.get("logging", {}).get("stable_frames", 8))
        self.study = StudyMode(self.logger, log_dir)
        self.speaker = Speaker()

        self.frame: np.ndarray | None = None
        self.state: TrayState | None = None
        self.selected_id: int | None = None
        self.calibration_points: list[tuple[float, float]] | None = None
        self.notice = ""
        self.last_answer = ""
        self._answer_t = 0.0
        self.fps = 0.0
        self._t_last = time.monotonic()
        self._spoken = ""
        self._ask_id = 0
        self._pending_q: tuple = ()
        self._answer_source = ""
        self._answer_piece.connect(self._on_answer_piece)
        self.alert_text, self._alert_t = "", 0.0
        self.check_lines: list[str] = []  # last station check (study condition B)
        self._check_t = 0.0
        self.agent = Orchestrator(trays=trays, instruments=instruments, llm=self.llm, log=self.logger.log,
                                  audit=AuditLog(ROOT / "data" / "audit", self.logger.session_id),
                                  records_dir=ROOT / "data" / "records", set_tray=self.set_tray,
                                  set_mode=self.set_mode, get_frame=lambda: self.frame,
                                  covered_slots=self.pipeline.covered_slots,
                                  inspected_ok=self.pipeline.inspected_ok,
                                  get_events=lambda: self.logger.events)
        self._agent_done.connect(self._on_agent_done)
        vcfg = settings.get("voice", {})
        self.voice = SpeechInput(vcfg.get("model", "base.en"), enabled=vcfg.get("enabled", True))
        self.voice.preload()
        self.voice_status = ""  # listening | transcribing
        self._heard.connect(self._on_heard)
        self.server = None
        self._published = 0.0
        self.recorder = SessionRecorder()
        if serve:
            from app.server import StateServer
            self.server = StateServer(port=settings.get("server", {}).get("port", 8765))

        if self.pipeline.layout.load_calibration(CALIBRATION_FILE):
            self.notice = ""
        cam = settings.get("camera", {})
        self.use_camera = use_camera
        self.source = source
        self.camera_index = cam.get("index", 0) if camera_index is None else camera_index
        self._cam_size = (cam.get("width", 1280), cam.get("height", 720))
        self._cam_flip = cam.get("flip", "none")
        self.grabber: FrameGrabber | None = None
        self.worker: InferenceWorker | None = None
        if self.mock is None:  # a real model is too slow for the UI thread
            self.worker = InferenceWorker(self.pipeline)
            self.worker.result.connect(self._on_result)
            self.worker.start()
        if removed:
            self.logger.log("retention_cleanup", removed=removed)
        self.logger.log("session_start", tray=self.pipeline.tray.id, detector=type(self.detector).__name__,
                        llm=self.llm.name, camera=self.camera_index if use_camera else "synthetic")

    # ---- camera -------------------------------------------------------------
    def start(self) -> None:
        if self.source == "bridge":  # the glasses' own camera through the Beam Pro (app/bridge.py)
            from app.bridge import BridgeSource, local_addresses
            b = self.settings.get("bridge", {})
            port = int(b.get("port", 8766))
            self.bridge = BridgeSource(port, flip=b.get("flip", "none"))
            self.pipeline.set_moving_camera(True)  # head-mounted: the tray moves in the picture
            self._bridge_addr = " or ".join(local_addresses(port))
            self.notice = f"Glasses camera: open SPD Copilot Bridge on the Beam Pro, laptop address {self._bridge_addr}"
            self._start_grabber(self.bridge)
            return
        if self.source:
            self.notice = f"Replaying {self.source}"
            self._start_grabber(FileSource(self.source))
            return
        source = WebcamSource(self.camera_index, *self._cam_size, flip=self._cam_flip) if self.use_camera else SyntheticSource()
        if not self.use_camera:
            self.notice = "No camera: synthetic bench (use --camera N for a webcam)"
        self._start_grabber(source)

    def _start_grabber(self, source) -> None:
        self.grabber = FrameGrabber(source)
        self.grabber.frame_ready.connect(self.on_frame)
        self.grabber.failed.connect(self._on_camera_failed)
        self.grabber.start()

    def _on_camera_failed(self, msg: str) -> None:
        self.notice = f"{msg} Using a synthetic bench instead."
        self.logger.log("camera_failed", message=msg)
        self._start_grabber(SyntheticSource(*self._cam_size))

    def shutdown(self) -> None:
        if self.grabber:
            self.grabber.stop()
        self.recorder.stop()
        if self.worker:
            self.worker.stop()
        self.logger.log("session_end")
        self.logger.close()

    # ---- per frame ------------------------------------------------------------
    def on_frame(self, frame: np.ndarray) -> None:
        if self.worker is not None:
            self.worker.submit(frame)
            return
        self._on_result(frame, self.pipeline.process(frame))

    def _on_result(self, frame: np.ndarray, state: TrayState) -> None:
        self.frame = frame  # shown together with its own result, so outlines line up
        if not getattr(self, "_size_logged", False):  # which resolution the camera really delivers
            self._size_logged = True
            self.logger.log("camera_frame", width=int(frame.shape[1]), height=int(frame.shape[0]))
        if state.tray_status and time.monotonic() - getattr(self, "_tray_log_t", 0.0) > 5:
            self._tray_log_t = time.monotonic()  # how the tray is being followed, for later diagnosis
            c = self.pipeline.finder.corners
            self.logger.log("tray_status", status=state.tray_status,
                            corners=None if c is None else [[round(float(v)) for v in pt] for pt in c])
        self.state = state
        if self.recorder.active and (self.use_camera or self.source):  # never record the synthetic bench
            self.recorder.add(frame)
        self.tracker.update(self.state)
        blind = self.blind
        if self.server is not None and time.monotonic() - self._published >= 0.1:
            self._published = time.monotonic()
            a = self.agent
            if blind:  # a study trial without guidance: clients get nothing they could guide from
                msg = {"blind": True, "condition": self.study.trial.condition, "check": self.check_lines}
            else:
                msg = {**state.to_dict(), "copilot": {
                    "stage": a.stage, "case": a.case.id if a.case else None, "line": self.case_line(),
                    "pending": a.pending.prompt if a.pending else None, "alert": self.alert_text,
                    "answer": self.last_answer}}
            self.server.publish(msg)
        # One utterance per frame (the speaker cuts off whatever is still playing when a new line starts)
        say = [state.focus_say] if state.focus_say and not blind else []
        alert = self.agent.on_state(state)
        if alert and not blind:
            self.alert_text, self._alert_t = alert, time.monotonic()
            say.append(alert)
            self.agent_alert.emit(alert)
        if state.focus_say and not state.focus_kind:
            self._spoken = ""  # a tool was just placed: say what comes next, even if it was said before
        step = self.state.next_step
        text = step.text.split(": ", 1)[-1] if step else ("Tray complete." if self.state.complete else "")
        if text and text != self._spoken and not state.focus_kind and not blind:  # the tool being placed comes first
            say.append(("Next: " if state.focus_say and step else "") + text)
            self._spoken = text
        if say:
            self.speaker.speak(spoken(join_say(say)))
        now = time.monotonic()
        dt = now - self._t_last
        self._t_last = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1 / dt
        if self.last_answer and now - self._answer_t > ANSWER_SECONDS:
            self.last_answer = ""
        if self.alert_text and now - self._alert_t > ALERT_SECONDS:
            self.alert_text = ""
        if self.check_lines and now - self._check_t > CHECK_SECONDS:
            self.check_lines = []
        if getattr(self, "bridge", None) is not None:
            self._feed_bridge(state, blind)
        self.updated.emit()

    # ---- the Beam Pro bridge: guide pictures and the instruction back to the phone -------------------------
    def _feed_bridge(self, state: TrayState, blind: bool) -> None:
        srv = self.bridge.server
        if srv is None:
            return
        step = state.next_step
        text = "" if blind else (state.focus_text or (step.text if step else "") or self.alert_text)
        srv.info = {"text": text, "progress": f"{state.progress[0]}/{state.progress[1]}"}
        now = time.monotonic()
        if now - getattr(self, "_bridge_t", 0.0) >= 1.0:  # the laptop's notice: is the phone sending?
            self._bridge_t = now
            self.notice = ("" if srv.connected else
                           f"Glasses camera: waiting for SPD Copilot Bridge (laptop address {self._bridge_addr})")
        if now - getattr(self, "_bridge_view_t", 0.0) < 0.1:  # at most 10 guide pictures a second
            return
        self._bridge_view_t = now
        for with_camera in (True, False):
            if srv.wants_view(with_camera):
                srv.publish_view(with_camera, self._render_glasses_view(with_camera))

    def _render_glasses_view(self, with_camera: bool) -> bytes:
        """The glasses view, drawn off-screen exactly as the glasses window draws it, as JPEG."""
        import cv2
        from PySide6.QtGui import QImage
        from app.ui.overlay_painter import HudStyle
        from app.ui.video_view import VideoView
        views = getattr(self, "_bridge_views", None)
        if views is None:
            b = self.settings.get("bridge", {})
            views = self._bridge_views = {}
            for cam in (True, False):
                v = VideoView(self, HudStyle(glasses=True))
                v.resize(int(b.get("view_width", 1280)), int(b.get("view_height", 720)))
                v.show_camera, v.camera_dim = cam, float(b.get("camera_dim", 0.8))
                views[cam] = v
        img = views[with_camera].grab().toImage().convertToFormat(QImage.Format_RGB888)
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
        a = a[:, :img.width() * 3].reshape(img.height(), img.width(), 3)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
        return jpg.tobytes() if ok else b""

    # ---- tray / mode ------------------------------------------------------------
    @property
    def tray(self) -> TrayDef:
        return self.pipeline.tray

    def set_tray(self, tray_id: str) -> None:
        if tray_id == self.pipeline.tray.id:
            return
        self.pipeline.set_tray(tray_id)
        self.tracker.reset()
        self.logger.log("tray_selected", tray=tray_id)

    def set_mode(self, mode: str) -> None:
        self.pipeline.set_mode(mode)
        self.logger.log("mode_changed", mode=mode)

    # ---- calibration ------------------------------------------------------------
    def start_calibration(self) -> None:
        self.calibration_points = []

    def cancel_calibration(self) -> None:
        self.calibration_points = None

    def add_calibration_point(self, x: float, y: float) -> None:
        if self.calibration_points is None:
            return
        self.calibration_points.append((x, y))
        if len(self.calibration_points) == 4:
            self.pipeline.layout.set_corners(self.calibration_points)
            self.pipeline.layout.save_calibration(CALIBRATION_FILE)
            self.logger.log("calibrated", corners=self.calibration_points)
            self.calibration_points = None

    def reset_calibration(self) -> None:
        self.pipeline.layout.reset_calibration()
        self.pipeline.layout.save_calibration(CALIBRATION_FILE)
        self.logger.log("calibration_reset")

    # ---- mock tools -------------------------------------------------------------
    def select(self, tool_id: int | None) -> None:
        self.selected_id = tool_id

    def add_mock_tool(self, name: str) -> None:
        if self.mock:
            tw, th = self.tray.size_mm
            L = self.instruments[name].length_mm
            self.selected_id = self.mock.add(name, tw + L / 2 + 15, th / 2, 0)

    def toggle_damage(self, reason: str = "bent tip") -> None:
        """Demo: mark / unmark the selected mock tool as damaged."""
        if self.mock and self.selected_id is not None:
            tool = self.mock.get(self.selected_id)
            if tool:
                tool.damage = "" if tool.damage else reason
                self.pipeline.inspected_ok.discard(tool.id)
                self.logger.log("mock_damage", tool_id=tool.id, damage=tool.damage)

    def toggle_closed(self) -> None:
        """Demo: close / open the selected mock tool's ratchet."""
        if self.mock and self.selected_id is not None:
            tool = self.mock.get(self.selected_id)
            if tool:
                tool.closed = not tool.closed

    def remove_selected(self) -> None:
        if self.mock and self.selected_id is not None:
            self.mock.remove(self.selected_id)
            self.selected_id = None

    def scene(self, kind: str) -> None:
        if not self.mock:
            return
        if kind == "bench":
            self.mock.lay_out_bench(self.tray)
        elif kind == "correct":
            self.mock.fill_correctly(self.tray)
        elif kind == "messy":
            self.mock.messy_tray(self.tray, list(self.instruments))
        elif kind == "clear":
            self.mock.clear()
        self.selected_id = None
        self.tracker.reset()
        self.logger.log("mock_scene", scene=kind, tray=self.tray.id)

    # ---- Q&A ------------------------------------------------------------------------
    # ---- voice (push-to-talk) -----------------------------------------------------------------
    def talk_start(self) -> None:
        if not self.voice.available:
            self.notice = "Voice input needs: pip install faster-whisper sounddevice"
            return
        try:
            self.voice.start()
            self.voice_status = "listening"
        except Exception as e:  # noqa: BLE001 - e.g. microphone permission denied
            self.notice = f"Microphone unavailable ({type(e).__name__}): allow it in System Settings > Privacy"

    def talk_stop(self) -> None:
        if not self.voice.listening:
            return
        audio = self.voice.stop()
        self.voice_status = "transcribing"

        def work() -> None:
            try:
                text = self.voice.transcribe(audio)
            except Exception:  # noqa: BLE001
                text = ""
            self._heard.emit(text)

        threading.Thread(target=work, daemon=True).start()

    def _on_heard(self, text: str) -> None:
        self.voice_status = ""
        self.logger.log("voice_heard", text=text)
        if text:
            self.heard.emit(text)
            self.command(text, source="voice")

    def command(self, text: str, source: str = "typed") -> None:
        """Everything the technician types or says goes here: the Copilot either acts on it
        (start case, missing instrument, policy, sign-off, confirm) or hands it to grounded Q&A."""
        if not text.strip():
            return
        self.last_answer, self._answer_t = "…", time.monotonic()
        state = self.state
        focus_id = self.pipeline.focus_tool(state, self.selected_id) if state else None
        focus = state.tool(focus_id).name if state and state.tool(focus_id) else None

        def work() -> None:
            try:
                reply = self.agent.handle(text, state, focus, source)
            except Exception as e:  # noqa: BLE001 - never let a command crash the app mid-demo
                reply = AgentReply(f"Sorry, that failed ({type(e).__name__}).")
            self._agent_done.emit(text, reply)

        threading.Thread(target=work, daemon=True).start()

    def _on_agent_done(self, text: str, reply: AgentReply) -> None:
        if reply.kind == "qa":
            self.ask(text)
            return
        self.last_answer, self._answer_t = reply.text, time.monotonic()
        if reply.tool in ("start_case", "start_work_order"):
            self.alert_text = ""  # alerts belong to the previous job
        if not self.blind:
            self.speaker.speak(reply.text.split(" [")[0])
        self.logger.log("agent_command", text=text, tool=reply.tool, reply=reply.text, citations=reply.citations)
        self.agent_reply.emit(reply)

    def ask(self, question: str) -> None:
        """Answers in a worker thread; pieces arrive through answer_partial / answer_ready."""
        if self.state is None or not question.strip():
            return
        focus = self.pipeline.focus_tool(self.state, self.selected_id)
        docs = [{"cite": p.citation, "title": p.title, "text": p.text}
                for p, _ in self.agent.policy.search(question, k=4)]
        ctx = build_context(self.state, self.instruments, focus, documents=docs,
                            allow_general=self.settings.get("llm", {}).get("allow_general", True))
        self._ask_id += 1
        rid, llm = self._ask_id, self.llm
        self._pending_q = (rid, question, ctx.focus_tool, time.monotonic())
        self.last_answer, self._answer_t = "…", time.monotonic()

        def work() -> None:
            text, source = "", llm.name
            try:
                for piece in llm.stream(question, ctx):
                    text += piece
                    self._answer_piece.emit(rid, text, False)
            except Exception as e:  # noqa: BLE001 - any provider failure falls back offline
                # network or provider trouble mid-demo: fall back to the offline answers
                source = f"offline fallback ({type(e).__name__})"
                text = MockLLM()._answer(question.lower(), ctx) + f"\n[{llm.name} unavailable: offline answer]"
            self._answer_source = source
            self._answer_piece.emit(rid, text.strip(), True)

        threading.Thread(target=work, daemon=True).start()

    def _on_answer_piece(self, rid: int, text: str, done: bool) -> None:
        if rid != self._ask_id:
            return  # a newer question replaced this one
        shown = text.split("\n\n[Mock LLM")[0]
        self.last_answer, self._answer_t = shown, time.monotonic()
        if not done:
            self.answer_partial.emit(text)
            return
        _, question, focus, t0 = self._pending_q
        self.logger.log("question", question=question, focus_tool=focus, answer=shown[:800],
                        llm=self._answer_source, latency_s=round(time.monotonic() - t0, 2))
        self.answer_ready.emit(text)

    def case_line(self) -> str:
        a = self.agent
        if a.runner is not None:
            r = a.runner
            return (f"Work order {r.wo.id} · {r.proc.name} · step {min(len(r.records) + 1, len(r.proc.steps))}"
                    f"/{len(r.proc.steps)}")
        if a.stage == "idle":
            return ""
        stage = {"assembling": "assembling", "awaiting_signoff": "awaiting sign-off", "released": "released ✓"}
        case = f"Case {a.case.id} · {a.case.room}" if a.case else "Ad-hoc tray"
        exc = f" · {len(a.exceptions)} exception(s)" if a.exceptions else ""
        return f"{case} · {stage.get(a.stage, a.stage)}{exc}"

    # ---- study --------------------------------------------------------------------
    @property
    def blind(self) -> bool:
        """A study trial in condition A or B is running: show and say nothing that guides."""
        tr = self.study.trial
        return tr is not None and tr.condition in BLIND_CONDITIONS

    def station_check(self) -> list[str]:
        """Condition B: the participant asks the fixed station to verify the tray. Lists problems only."""
        if self.state is None:
            return []
        self.check_lines = station_report(self.state, self.pipeline.engine.display_name)
        self._check_t = time.monotonic()
        self.logger.log("station_check", lines=self.check_lines, **self.state.summary)
        self.updated.emit()
        return self.check_lines

    def toggle_recording(self, on: bool) -> str:
        if on and not self.recorder.active:
            name = self.recorder.start(self.tray.id, self.agent.technician,
                                       self.pipeline.layout.corners_px())
            self.logger.log("dataset_recording_started", session=name)
            return name
        if not on and self.recorder.active:
            self.logger.log("dataset_recording_stopped", frames=self.recorder.saved)
            self.recorder.stop()
        return ""

    def recording_label(self) -> str:
        if self.recorder.active:
            return f"REC dataset · {self.recorder.saved} frames"
        if not self.study.running:
            return ""
        s = int(self.study.elapsed())
        tr = self.study.trial
        return f"REC {s // 60:02d}:{s % 60:02d} · {tr.participant} · {tr.condition}"
